# GRPO-TCR

**Group Relative Policy Optimisation with Clip-higher and Reward shaping**

Fine-tunes [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) with LoRA using
the GRPO-CR algorithm on [Anthropic/hh-rlhf](https://huggingface.co/datasets/Anthropic/hh-rlhf).

---

## Project structure

```
grpo_cr/
├── config.py       # All hyper-parameters and paths (single source of truth)
├── data.py         # Dataset loading, conversation parsing, DataLoader collator
├── reward.py       # ArmoRM reward scorer (rank-0 only, broadcast to all ranks)
├── model.py        # Policy (Qwen3-4B + LoRA) and frozen reference policy
├── loss.py         # Log-prob extraction, group-relative advantages, GRPO-CR loss
├── utils.py        # DDP setup / teardown helpers
├── train.py        # Main training loop
├── inference.py    # LoRA merge-and-unload inference
└── main.py         # CLI entry point
```

---

## Requirements

```bash
pip install torch transformers peft datasets accelerate
```

---

## Training

```bash
# 4-GPU DDP
torchrun --nproc_per_node=4 main.py --mode train

# AutoDL: use HuggingFace mirror
HF_ENDPOINT=https://hf-mirror.com torchrun --nproc_per_node=4 main.py --mode train
```

Key defaults (edit `config.py` to override):

| Parameter | Value | Description |
|-----------|-------|-------------|
| `batch_size` | 2 | Per-GPU batch size |
| `grad_accum` | 8 | Gradient accumulation steps |
| `eps_low` / `eps_high` | 0.2 / 0.28 | Clip-higher asymmetric bounds |
| `beta_kl` | 0.01 | KL divergence penalty coefficient |
| `L_max` | 512 | Overlong penalty hard limit (tokens) |
| `num_steps` | 2000 | Total optimisation steps |

---

## Inference

```bash
python main.py --mode inference \
    --lora_path ./output_grpo_tcr/final \
    --prompt "Human: What is RLHF?\n\nAssistant:"
```

LoRA weights are merged into the base model via `merge_and_unload` before
generation, so inference speed is identical to the original Qwen3-4B.

---

## Algorithm overview

### GRPO-TCR loss

```
L_total = L_surrogate + L_KL + L_length
```

**Clip-higher surrogate** — asymmetric clipping of the probability ratio:

- Positive advantage → upper bound `1 + eps_high = 1.28` (wider, encourages learning from good responses)
- Negative advantage → lower bound `1 - eps_low  = 0.80` (conservative, prevents policy collapse)

**KL penalty** — keeps the policy close to the frozen reference:

```
KL ≈ E[log π_θ - log π_ref]   (per response token)
```

**Overlong penalty** — linearly penalises responses approaching `L_max` tokens,
reaching `−1.0` at and beyond the hard limit.

### Reward discretisation

ArmoRM produces a continuous score per (response, feedback) pair.  Within each
batch the scores are mapped to `{−1, 0, +1}` using the 33rd and 67th
within-batch percentiles, making the signal adaptive without a running
normaliser.

### Memory layout

- **rank 0** — policy, reference policy, ArmoRM (8 B)
- **rank 1–3** — policy, reference policy only

ArmoRM scores are computed on rank 0 and broadcast to all ranks via
`dist.broadcast`.
