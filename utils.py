"""
utils.py
========
Distributed-training utility helpers for GRPO-CR.

Thin wrappers around ``torch.distributed`` so the rest of the codebase
does not need to import or reason about the distributed backend directly.
"""

import os
import logging
from typing import Tuple

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def setup_ddp() -> Tuple[int, torch.device]:
    """
    Initialise the default NCCL process group and pin each rank to its GPU.

    Returns
    -------
    local_rank : int
        Local rank index (0 … world_size - 1).
    device : torch.device
        The CUDA device assigned to this rank.
    """
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    logger.info(
        "DDP ready | rank=%d/%d | device=%s",
        dist.get_rank(),
        dist.get_world_size(),
        device,
    )
    return local_rank, device


def cleanup_ddp() -> None:
    """Tear down the default process group."""
    dist.destroy_process_group()


def is_main() -> bool:
    """Return ``True`` iff the current process is rank 0 (or not distributed)."""
    return (not dist.is_initialized()) or dist.get_rank() == 0
