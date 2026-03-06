"""
reward.py
=========
ArmoRM-based reward scorer for GRPO-CR.

Memory strategy
---------------
ArmoRM (8 B parameters, ~16 GB in bfloat16) is loaded **only on rank 0**.
After scoring, the discrete reward tensor is broadcast to all ranks via
``dist.broadcast``.  This keeps 3 × A800 80 GB free for the policy and
reference policy models.

Discretisation
--------------
Raw ArmoRM scores are continuous.  Within each batch they are converted to
a three-class reward ``{-1, 0, +1}`` using within-batch percentiles:

* score ≤ 33rd percentile  → **-1** (below average)
* 33rd < score ≤ 67th      →  **0** (average)
* score > 67th percentile  → **+1** (above average)

Using within-batch statistics makes the signal adaptive and avoids the need
to maintain a running normaliser across the training run.
"""

import logging
from typing import List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

logger = logging.getLogger(__name__)


class ArmoRMScorer:
    """
    Wrapper around ``RLHFlow/ArmoRM-Llama3-8B-v0.1`` for reward scoring.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier or local path.
    device : torch.device
        CUDA device on which the model is loaded (rank-0 device).
    """

    def __init__(self, model_name: str, device: torch.device) -> None:
        logger.info("Loading ArmoRM: %s", model_name)
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to(device)
        self.model.eval()

        # Freeze: ArmoRM is used for inference only, never updated.
        for p in self.model.parameters():
            p.requires_grad = False

        logger.info("ArmoRM loaded successfully.")

    @torch.no_grad()
    def score_and_discretize(
        self,
        responses: List[str],
        feedbacks: List[str],
        max_length: int = 1024,
        low_percentile: float = 33.0,
        high_percentile: float = 67.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Score a batch of (response, feedback) pairs and return discrete rewards.

        The model receives the response followed by the user's next turn
        (feedback).  This mirrors the real conversation dynamic: the quality
        of a response is judged by whether it provoked a positive continuation.

        Parameters
        ----------
        responses : List[str]
            Assistant responses to evaluate.
        feedbacks : List[str]
            Corresponding user turns that follow each response.
        max_length : int
            Tokenisation truncation limit.
        low_percentile : float
            Percentile threshold below which a score maps to ``-1``.
        high_percentile : float
            Percentile threshold above which a score maps to ``+1``.

        Returns
        -------
        discrete : torch.Tensor, shape ``(B,)``, dtype ``long``
            Discretised rewards with values in ``{-1, 0, +1}``.
        scores : torch.Tensor, shape ``(B,)``, dtype ``float``
            Raw continuous ArmoRM scores (useful for logging).
        """
        messages_list = [
            [
                {"role": "assistant", "content": resp},
                {"role": "user", "content": fb},
            ]
            for resp, fb in zip(responses, feedbacks)
        ]

        texts = [
            self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            for msgs in messages_list
        ]

        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(self.device)

        scores = self.model(**enc).logits.squeeze(-1).float()

        lo = float(np.percentile(scores.cpu().numpy(), low_percentile))
        hi = float(np.percentile(scores.cpu().numpy(), high_percentile))

        discrete = torch.where(
            scores <= lo,
            torch.tensor(-1, device=self.device),
            torch.where(
                scores >= hi,
                torch.tensor(1, device=self.device),
                torch.tensor(0, device=self.device),
            ),
        ).long()

        return discrete, scores
