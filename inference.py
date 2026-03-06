"""
inference.py
============
Load a trained GRPO-CR LoRA checkpoint and generate responses.

The LoRA adapter weights (ΔW = BA) are merged back into the base model via
``merge_and_unload`` before generation.  The resulting model is numerically
identical to a fully fine-tuned model but avoids the LoRA routing overhead
at inference time.

Example
-------
.. code-block:: bash

    python inference.py \\
        --base_model Qwen/Qwen3-4B \\
        --lora_path  ./output_grpo_cr/final \\
        --prompt     "Human: What is reinforcement learning?\\n\\nAssistant:"
"""

import logging

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


@torch.no_grad()
def inference(
    base_model_name: str,
    lora_path: str,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    device: torch.device = torch.device("cuda"),
) -> str:
    """
    Generate a response from a GRPO-CR fine-tuned model.

    Parameters
    ----------
    base_model_name : str
        HuggingFace model id or local path to the base model.
    lora_path : str
        Path to the saved LoRA adapter directory (output of
        ``policy.save_pretrained``).
    prompt : str
        Input prompt string.
    max_new_tokens : int
        Maximum number of tokens to generate.
    temperature : float
        Sampling temperature.
    top_p : float
        Nucleus sampling probability mass threshold.
    device : torch.device
        Inference device.

    Returns
    -------
    response : str
        Decoded response text (special tokens stripped).
    """
    logger.info("Loading tokenizer from %s", lora_path)
    tokenizer = AutoTokenizer.from_pretrained(lora_path, trust_remote_code=True)

    logger.info("Loading base model %s", base_model_name)
    base = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    logger.info("Attaching LoRA adapter from %s", lora_path)
    model = PeftModel.from_pretrained(base, lora_path)

    # Merge LoRA weights into the base model for zero-overhead inference
    model = model.merge_and_unload().to(device).eval()

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        pad_token_id=tokenizer.eos_token_id,
    )

    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)

    print(f"\nPrompt:\n{prompt}")
    print(f"\nResponse:\n{response}")
    return response
