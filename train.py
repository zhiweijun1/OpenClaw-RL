"""
train.py
========
GRPO-TCR main training loop.

Each optimisation step follows this sequence:

1. Sample a mini-batch of (context, response, feedback) triples.
2. **ArmoRM scoring** (rank 0 only) → broadcast discrete rewards to all ranks.
3. Compute **group-relative advantages** within the batch.
4. **Policy forward pass** → per-token log-probs for the response portion.
5. **Reference-policy forward pass** (no-grad) → same log-probs.
6. Compute **GRPO-CR loss** (clip-higher surrogate + KL + overlong penalty).
7. **Backward pass** with gradient accumulation; update LoRA parameters.

Usage
-----
.. code-block:: bash

    # Standard run
    torchrun --nproc_per_node=4 train.py

    # AutoDL with HuggingFace mirror
    HF_ENDPOINT=https://hf-mirror.com torchrun --nproc_per_node=4 train.py
"""

import json
import logging
import os
from typing import Dict, List

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from transformers import get_cosine_schedule_with_warmup

from config import Config
from data import TripleDataset, load_triples, make_collate_fn
from loss import compute_grpo_advantages, grpo_tcr_loss, get_response_log_probs
from model import build_models
from reward import ArmoRMScorer
from utils import cleanup_ddp, is_main, setup_ddp

logger = logging.getLogger(__name__)


def train(config: Config) -> Dict[str, List[float]]:
    """
    Run the full GRPO-CR training procedure.

    Parameters
    ----------
    config : Config
        Hyper-parameters and paths.

    Returns
    -------
    history : Dict[str, List[float]]
        Per-step metrics: ``loss``, ``kl``, ``reward``, ``lr``.
    """
    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------
    local_rank, device = setup_ddp()
    torch.manual_seed(config.seed + dist.get_rank())
    os.makedirs(config.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    if is_main():
        logger.info("Parsing dataset...")
    train_triples, _ = load_triples(config)

    dataset = TripleDataset(train_triples)
    sampler = DistributedSampler(dataset, shuffle=True, seed=config.seed)

    # ------------------------------------------------------------------
    # Models (tokenizer needed by collate_fn, so build before DataLoader)
    # ------------------------------------------------------------------
    policy, ref_policy, tokenizer = build_models(config, device)

    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        sampler=sampler,
        collate_fn=make_collate_fn(tokenizer, config),
        drop_last=True,
        num_workers=2,
        pin_memory=True,
    )

    policy_ddp = DDP(policy, device_ids=[local_rank], find_unused_parameters=False)

    # ArmoRM is loaded on rank 0 only to conserve GPU memory on other ranks.
    armo = ArmoRMScorer(config.reward_model, device) if is_main() else None

    # ------------------------------------------------------------------
    # Optimiser + scheduler
    # ------------------------------------------------------------------
    trainable = [p for p in policy_ddp.parameters() if p.requires_grad]

    if is_main():
        n_train = sum(p.numel() for p in trainable)
        n_total = sum(p.numel() for p in policy_ddp.parameters())
        logger.info(
            "Trainable parameters: %d / %d (%.2f%%)",
            n_train,
            n_total,
            100.0 * n_train / n_total,
        )

    optimizer = torch.optim.AdamW(
        trainable,
        lr=config.lr,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    warmup_steps = int(config.num_steps * config.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=config.num_steps,
    )

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    policy_ddp.train()
    history: Dict[str, List[float]] = {"loss": [], "kl": [], "reward": [], "lr": []}
    data_iter = iter(loader)
    step = 0
    optimizer.zero_grad()

    if is_main():
        logger.info(
            "Starting training | steps=%d | batch/gpu=%d | grad_accum=%d "
            "| effective_total_batch=%d",
            config.num_steps,
            config.batch_size,
            config.grad_accum,
            config.batch_size * dist.get_world_size() * config.grad_accum,
        )

    while step < config.num_steps:

        # ── Fetch batch ───────────────────────────────────────────────
        try:
            batch = next(data_iter)
        except StopIteration:
            sampler.set_epoch(step)
            data_iter = iter(loader)
            batch = next(data_iter)

        full_ids  = batch["full_ids"].to(device)    # (B, T)
        full_mask = batch["full_mask"].to(device)   # (B, T)
        ctx_lens  = batch["ctx_lens"]               # List[int], stays on CPU
        responses = batch["responses"]              # List[str]
        feedbacks = batch["feedbacks"]              # List[str]
        B = full_ids.size(0)

        # Response length = number of real (non-PAD) tokens after ctx_len
        response_lengths = torch.tensor(
            [full_mask[i, ctx_lens[i]:].sum().item() for i in range(B)],
            dtype=torch.float32,
            device=device,
        )

        # ── Step A: Reward scoring ────────────────────────────────────
        rewards_buf = torch.zeros(B, dtype=torch.float32, device=device)
        if is_main() and armo is not None:
            discrete, scores = armo.score_and_discretize(
                responses=responses,
                feedbacks=feedbacks,
                max_length=config.max_reward_len,
            )
            rewards_buf.copy_(discrete.float())
            logger.debug("  scores: %s", scores.tolist())

        # Broadcast from rank 0 so all ranks use identical rewards
        dist.broadcast(rewards_buf, src=0)
        rewards = rewards_buf.long()    # (B,) in {-1, 0, +1}

        # ── Step B: Group-relative advantages ─────────────────────────
        advantages = compute_grpo_advantages(rewards)   # (B,)

        # ── Step C: New-policy log-probs ──────────────────────────────
        log_probs_new, resp_token_mask = get_response_log_probs(
            model=policy_ddp,
            full_ids=full_ids,
            full_mask=full_mask,
            ctx_lens=ctx_lens,
        )

        # ── Step D: Reference-policy log-probs (no gradient) ─────────
        with torch.no_grad():
            log_probs_ref, _ = get_response_log_probs(
                model=ref_policy,
                full_ids=full_ids,
                full_mask=full_mask,
                ctx_lens=ctx_lens,
            )

        # ── Step E: GRPO-CR loss ──────────────────────────────────────
        loss, lm = grpo_tcr_loss(
            log_probs_new=log_probs_new,
            log_probs_ref=log_probs_ref,
            advantages=advantages,
            response_lengths=response_lengths,
            resp_token_mask=resp_token_mask,
            eps_low=config.eps_low,
            eps_high=config.eps_high,
            beta_kl=config.beta_kl,
            L_max=config.L_max,
            L_cache=config.L_cache,
        )

        # Scale loss for gradient accumulation before backward
        (loss / config.grad_accum).backward()

        # ── Step F: Optimiser step (every grad_accum steps) ───────────
        if (step + 1) % config.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        # ── Metrics ───────────────────────────────────────────────────
        history["loss"].append(lm["loss"])
        history["kl"].append(lm["kl"])
        history["reward"].append(rewards.float().mean().item())
        history["lr"].append(scheduler.get_last_lr()[0])

        # ── Logging ───────────────────────────────────────────────────
        if is_main() and (step + 1) % config.log_every == 0:
            w = config.log_every
            logger.info(
                "step %5d/%d | loss=%.4f | kl=%.5f | reward=%.3f | lr=%.2e"
                " | surr=%.4f | len_pen=%.4f | ratio=%.4f",
                step + 1,
                config.num_steps,
                np.mean(history["loss"][-w:]),
                np.mean(history["kl"][-w:]),
                np.mean(history["reward"][-w:]),
                history["lr"][-1],
                lm["surrogate"],
                lm["length_penalty"],
                lm["mean_ratio"],
            )

        # ── Checkpoint ────────────────────────────────────────────────
        if is_main() and (step + 1) % config.save_every == 0:
            ckpt_dir = os.path.join(config.output_dir, f"step_{step + 1}")
            policy_ddp.module.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
            with open(os.path.join(ckpt_dir, "metrics.json"), "w") as f:
                json.dump(history, f, indent=2)
            logger.info("Checkpoint saved: %s", ckpt_dir)

        step += 1

    # ------------------------------------------------------------------
    # Final save
    # ------------------------------------------------------------------
    if is_main():
        final_dir = os.path.join(config.output_dir, "final")
        policy_ddp.module.save_pretrained(final_dir)
        tokenizer.save_pretrained(final_dir)
        with open(os.path.join(config.output_dir, "metrics_full.json"), "w") as f:
            json.dump(history, f, indent=2)
        logger.info("Training complete. LoRA weights saved to: %s", final_dir)

    cleanup_ddp()
    return history
