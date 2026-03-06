"""
main.py
=======
Entry point for GRPO-TCR training and inference.

Usage
-----
.. code-block:: bash

    # Training (4-GPU DDP)
    torchrun --nproc_per_node=4 main.py --mode train

    # Training with HuggingFace mirror (AutoDL)
    HF_ENDPOINT=https://hf-mirror.com torchrun --nproc_per_node=4 main.py --mode train

    # Inference
    python main.py --mode inference \\
        --prompt "Human: Explain RLHF.\\n\\nAssistant:" \\
        --lora_path ./output_grpo_cr/final
"""

import argparse
import logging
import warnings

import torch

from config import Config
from train import train
from inference import inference

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][rank%(process)d][%(levelname)s] %(message)s",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GRPO-CR: Group Relative Policy Optimisation with "
                    "Clip-higher and Reward shaping."
    )
    parser.add_argument(
        "--mode",
        choices=["train", "inference"],
        default="train",
        help="Run mode (default: train).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=(
            "Human: What is reinforcement learning from human feedback?\n\nAssistant:"
        ),
        help="Prompt string used in inference mode.",
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        default="./output_grpo_cr/final",
        help="Path to a saved LoRA adapter directory for inference.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config()

    if args.mode == "train":
        train(cfg)
    else:
        inference(
            base_model_name=cfg.policy_model,
            lora_path=args.lora_path,
            prompt=args.prompt,
            device=torch.device("cuda"),
        )


if __name__ == "__main__":
    main()
