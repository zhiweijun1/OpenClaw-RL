"""
loss.py
=======
Log-probability computation and GRPO-CR loss for GRPO-CR training.

Components
----------
* :func:`get_response_log_probs`  — per-token log-probs under a given model,
  restricted to the response portion of the sequence.
* :func:`compute_grpo_advantages` — within-batch group-relative advantage
  normalisation.
* :func:`overlong_penalty`        — scalar penalty for responses that exceed
  the target length budget.
* :func:`grpo_tcr_loss`           — full GRPO-CR objective combining a
  clip-higher surrogate, a KL divergence penalty, and the overlong penalty.

Sequence layout assumed throughout this module
----------------------------------------------
After the collator in ``data.py``, every sample follows:

    full_ids:  [c0, c1, …, c_{L-1}, r0, r1, …, r_{M-1}, PAD, …]
    full_mask: [ 1,  1, …,       1,  1,  1, …,        1,   0, …]

where ``L = ctx_len`` and ``M`` is the response length.  During next-token
prediction the sequence is shifted by one:

    input:  [c0, …, c_{L-1}, r0, …, r_{M-2}, r_{M-1}]
    target: [c1, …, r0,      r1, …, r_{M-1}, PAD     ]

The response tokens in the *target* start at position ``ctx_len - 1``.
"""

import logging
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Log-probability extraction
# ---------------------------------------------------------------------------

def get_response_log_probs(
    model: nn.Module,
    full_ids: torch.Tensor,    # (B, T)
    full_mask: torch.Tensor,   # (B, T)
    ctx_lens: List[int],       # exact context token count per sample
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Run a forward pass and return per-token log-probs for the response only.

    Parameters
    ----------
    model : nn.Module
        Policy or reference-policy model.
    full_ids : torch.Tensor, shape ``(B, T)``
        Right-padded input token ids.
    full_mask : torch.Tensor, shape ``(B, T)``
        Attention mask (1 = real token, 0 = pad).
    ctx_lens : List[int]
        Number of context tokens for each sample in the batch.  Used to
        build a mask that selects only the response portion of the sequence.

    Returns
    -------
    log_probs : torch.Tensor, shape ``(B, T-1)``
        Per-token log-probabilities for the next-token prediction targets.
    resp_token_mask : torch.Tensor, shape ``(B, T-1)``
        Float mask; ``1.0`` at positions that correspond to response tokens,
        ``0.0`` at context and padding positions.

    Notes
    -----
    Alignment for a sample with ``ctx_len = 3`` (0-indexed):

    .. code-block::

        full_ids:       [c0, c1, c2, r0, r1, r2, r3, PAD]   pos 0–7
        ── shifted ──────────────────────────────────────────────────
        input:          [c0, c1, c2, r0, r1, r2, r3]         pos 0–6
        target:         [c1, c2, r0, r1, r2, r3, PAD]        pos 0–6
        resp_token_mask:[  0,  0,  1,  1,  1,  1,  0]
                                ↑
                        target pos ctx_len-1 = 2 → predicts r0
    """
    B, T = full_ids.size()

    # Shift for next-token prediction
    input_ids_in = full_ids[:, :-1]    # (B, T-1)
    target_ids   = full_ids[:, 1:]     # (B, T-1)
    input_mask   = full_mask[:, :-1]   # (B, T-1)

    outputs = model(input_ids=input_ids_in, attention_mask=input_mask)
    logits = outputs.logits                          # (B, T-1, V)
    log_probs_all = F.log_softmax(logits, dim=-1)   # (B, T-1, V)

    # Gather the log-prob of the actual next token
    log_probs = log_probs_all.gather(
        dim=2,
        index=target_ids.unsqueeze(-1),              # (B, T-1, 1)
    ).squeeze(-1)                                    # (B, T-1)

    # Build the response token mask using each sample's individual ctx_len.
    # This is sample-specific and must not be computed from batch-level padding.
    resp_token_mask = torch.zeros(
        B, T - 1, dtype=torch.float32, device=full_ids.device
    )
    for i, ctx_len in enumerate(ctx_lens):
        # Position ctx_len-1 in the target corresponds to r0 (first response token).
        resp_token_mask[i, ctx_len - 1] = 1.0
        # Positions ctx_len onward mirror full_mask[i, ctx_len+1:] so that
        # PAD positions at the tail of the response remain masked out.
        resp_token_mask[i, ctx_len:] = full_mask[i, ctx_len + 1:].float()

    return log_probs, resp_token_mask


# ---------------------------------------------------------------------------
# Advantage computation
# ---------------------------------------------------------------------------

def compute_grpo_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """
    Compute group-relative advantages via z-score normalisation.

    .. math::

        A_i = \\frac{r_i - \\bar{r}}{\\sigma_r}

    When all rewards in the batch are identical (``σ ≈ 0``) the batch carries
    no discriminative signal, so advantages are set to zero to avoid noisy
    updates.

    Parameters
    ----------
    rewards : torch.Tensor, shape ``(B,)``
        Discrete rewards from the reward model.

    Returns
    -------
    advantages : torch.Tensor, shape ``(B,)``
    """
    r = rewards.float()
    mean = r.mean()
    std = r.std()
    if std < 1e-8:
        return torch.zeros_like(r)
    return (r - mean) / std


# ---------------------------------------------------------------------------
# Overlong penalty
# ---------------------------------------------------------------------------

def overlong_penalty(length: int, L_max: int = 512, L_cache: int = 100) -> float:
    """
    Scalar penalty for response length; values lie in ``[-1, 0]``.

    Three zones:

    * **Safe zone** (``length ≤ L_max - L_cache``): no penalty (``0.0``).
    * **Transition zone** (``L_max - L_cache < length ≤ L_max``): linear
      ramp from ``0.0`` down to ``-1.0``.
    * **Over-limit zone** (``length > L_max``): maximum penalty (``-1.0``).

    Parameters
    ----------
    length : int
        Number of response tokens.
    L_max : int
        Hard length limit.
    L_cache : int
        Width of the linear transition zone before the hard limit.

    Returns
    -------
    float in ``[-1.0, 0.0]``.
    """
    safe = L_max - L_cache
    if length <= safe:
        return 0.0
    elif length <= L_max:
        return (safe - length) / L_cache
    else:
        return -1.0


# ---------------------------------------------------------------------------
# GRPO-CR loss
# ---------------------------------------------------------------------------

def grpo_tcr_loss(
    log_probs_new: torch.Tensor,      # (B, T) new-policy log-probs
    log_probs_ref: torch.Tensor,      # (B, T) reference-policy log-probs
    advantages: torch.Tensor,         # (B,)   group-relative advantages
    response_lengths: torch.Tensor,   # (B,)   real response token counts
    resp_token_mask: torch.Tensor,    # (B, T) 1 at response tokens, 0 elsewhere
    eps_low: float = 0.2,
    eps_high: float = 0.28,
    beta_kl: float = 0.01,
    L_max: int = 512,
    L_cache: int = 100,
) -> Tuple[torch.Tensor, Dict]:
    """
    GRPO-CR objective: clip-higher surrogate + KL penalty + overlong penalty.

    .. math::

        \\mathcal{L} = \\mathcal{L}_{\\text{surrogate}}
                     + \\mathcal{L}_{\\text{KL}}
                     + \\mathcal{L}_{\\text{length}}

    Surrogate (clip-higher)
    ~~~~~~~~~~~~~~~~~~~~~~~
    The probability ratio is defined token-wise:

    .. math::

        \\rho_t = \\frac{\\pi_{\\theta}(a_t \\mid s)}{\\pi_{\\text{ref}}(a_t \\mid s)}

    Asymmetric clipping:

    * Positive advantage (good response): upper bound ``1 + eps_high = 1.28``
      is wider, encouraging larger probability increases for good actions.
    * Negative advantage (bad response): lower bound ``1 - eps_low = 0.8``
      is conservative, preventing policy collapse.

    KL divergence penalty
    ~~~~~~~~~~~~~~~~~~~~~
    Approximate per-token KL:

    .. math::

        \\text{KL}(\\pi_{\\theta} \\| \\pi_{\\text{ref}}) \\approx
        \\mathbb{E}[\\log \\pi_{\\theta} - \\log \\pi_{\\text{ref}}]

    Overlong penalty
    ~~~~~~~~~~~~~~~~
    Adds a negative reward for responses that exceed ``L_max`` tokens,
    discouraging padding or verbosity gaming.

    Parameters
    ----------
    log_probs_new : torch.Tensor, shape ``(B, T)``
    log_probs_ref : torch.Tensor, shape ``(B, T)``
    advantages : torch.Tensor, shape ``(B,)``
    response_lengths : torch.Tensor, shape ``(B,)``
    resp_token_mask : torch.Tensor, shape ``(B, T)``
    eps_low : float
    eps_high : float
    beta_kl : float
    L_max : int
    L_cache : int

    Returns
    -------
    total_loss : torch.Tensor (scalar)
    metrics : Dict[str, float]
        Diagnostic values for logging.
    """
    # Probability ratio (token-level)
    ratio = torch.exp(log_probs_new - log_probs_ref)    # (B, T)

    # Broadcast advantages from (B,) to (B, T)
    adv = advantages.unsqueeze(-1)

    # Clip-higher surrogate
    obj_unclipped = ratio * adv
    ratio_clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    obj_clipped = ratio_clipped * adv

    surrogate = torch.min(obj_unclipped, obj_clipped)   # (B, T)

    n_valid = resp_token_mask.sum().clamp(min=1)
    surrogate_loss = -(surrogate * resp_token_mask).sum() / n_valid

    # KL divergence penalty (approximate, sign-sensitive)
    kl = ((log_probs_new - log_probs_ref) * resp_token_mask).sum() / n_valid
    kl_loss = beta_kl * kl

    # Overlong penalty (averaged over batch)
    penalties = torch.tensor(
        [overlong_penalty(int(l), L_max, L_cache) for l in response_lengths],
        dtype=torch.float32,
        device=log_probs_new.device,
    )
    length_loss = -penalties.mean()

    total = surrogate_loss + kl_loss + length_loss

    metrics = {
        "loss": total.item(),
        "surrogate": surrogate_loss.item(),
        "kl": kl.item(),
        "length_penalty": penalties.mean().item(),
        "mean_advantage": advantages.mean().item(),
        "mean_ratio": (
            ratio[resp_token_mask.bool()].mean().item()
            if resp_token_mask.any()
            else 0.0
        ),
    }

    return total, metrics
