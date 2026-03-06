"""
model.py
========
Policy and reference-policy model construction for GRPO-CR.

Architecture
------------
* **policy** — Qwen3-4B with a LoRA adapter (only LoRA parameters are trained).
* **ref_policy** — Frozen copy of the original Qwen3-4B weights used solely
  to compute the per-token KL divergence penalty.  Loading a separate
  checkpoint rather than merging/unmerging LoRA adapters avoids gradient-graph
  complications and is simpler to reason about.

Tokeniser
---------
Right-padding is set at construction time so the layout

    [context tokens | response tokens | PAD … PAD]

is consistent across all callers.
"""

import logging
from typing import Tuple

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType

from config import Config
from utils import is_main

logger = logging.getLogger(__name__)


def build_models(
    config: Config,
    device: torch.device,
) -> Tuple[torch.nn.Module, torch.nn.Module, AutoTokenizer]:
    """
    Load the base model, attach a LoRA adapter (policy), and create a frozen
    reference model (ref_policy).

    Parameters
    ----------
    config : Config
        Global configuration object.
    device : torch.device
        Target CUDA device for both models.

    Returns
    -------
    policy : PeftModel
        Qwen3-4B + LoRA.  Only LoRA parameters have ``requires_grad=True``.
    ref_policy : AutoModelForCausalLM
        Frozen Qwen3-4B.  All parameters have ``requires_grad=False``.
    tokenizer : AutoTokenizer
        Tokenizer with ``padding_side="right"`` and ``pad_token`` set.
    """
    dtype = torch.bfloat16 if config.dtype == "bfloat16" else torch.float16

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------
    logger.info("Loading tokenizer: %s", config.policy_model)
    tokenizer = AutoTokenizer.from_pretrained(
        config.policy_model, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Right-padding keeps the sequence layout [context | response | PAD]
    # which is required for the response-mask construction in loss.py.
    tokenizer.padding_side = "right"

    # ------------------------------------------------------------------
    # Policy: base model + LoRA adapter
    # ------------------------------------------------------------------
    logger.info("Loading base model: %s", config.policy_model)
    base = AutoModelForCausalLM.from_pretrained(
        config.policy_model,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map=None,
    )
    # Gradient checkpointing reduces peak activation memory at the cost of
    # one extra forward pass per backward pass.
    base.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.lora_target_modules,
        bias="none",
    )
    policy = get_peft_model(base, lora_cfg).to(device)

    if is_main():
        policy.print_trainable_parameters()

    # ------------------------------------------------------------------
    # Reference policy: frozen base weights
    # ------------------------------------------------------------------
    logger.info("Loading reference policy (frozen)...")
    ref_policy = AutoModelForCausalLM.from_pretrained(
        config.policy_model,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map=None,
    ).to(device)

    for p in ref_policy.parameters():
        p.requires_grad = False
    ref_policy.eval()

    return policy, ref_policy, tokenizer
