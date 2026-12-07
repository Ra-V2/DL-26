"""Find a matching short-context baseline and evaluate aligned targets."""

import json
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from .model import GPT


def find_baseline(checkpoint_root: Path, reference: dict) -> Path:
    """Prefer the archived run, then a completed run with the same settings."""
    settings = ("backend", "model", "training", "train_characters", "validation_characters")
    completion = str(reference["training"]["steps"])
    matching = None
    for path in sorted(checkpoint_root.glob("*/results.json"), reverse=True):
        run = json.loads(path.read_text(encoding="utf-8"))
        if any(run.get(key) != reference[key] for key in settings):
            continue
        checkpoint = path.parent / run["checkpoints"].get(completion, "")
        if not checkpoint.is_file():
            continue
        if run == reference:
            return checkpoint
        if matching is None:
            matching = checkpoint
    if matching is None:
        raise FileNotFoundError(
            "The 30,000-update baseline checkpoint is missing. Run 04_training_budget.ipynb "
            "with min_steps set to 30_000 to recreate it."
        )
    return matching


@torch.inference_mode()
def evaluate_targets(
    model: GPT,
    tokens: Tensor,
    targets: Tensor,
    context_length: int,
    batch_size: int = 64,
) -> float:
    """Score each target with exactly that many preceding validation characters."""
    if not 1 <= context_length <= model.config.context_length or batch_size < 1:
        raise ValueError("Use a supported context length and a positive batch size")
    if targets.ndim != 1 or targets.numel() == 0:
        raise ValueError("Provide a non-empty vector of target positions")
    if targets.min().item() < context_length or targets.max().item() >= len(tokens):
        raise ValueError("Each target needs enough preceding characters inside the split")

    model.eval()
    device = next(model.parameters()).device
    offsets = torch.arange(-context_length, 0, device=tokens.device)
    total_loss = torch.zeros((), device=device)
    for positions in targets.split(batch_size):
        positions = positions.to(tokens.device)
        inputs = tokens[positions[:, None] + offsets].to(device)
        expected = tokens[positions].to(device)
        logits = model(inputs)[:, -1]
        total_loss += F.cross_entropy(logits, expected, reduction="sum")
    return total_loss.item() / targets.numel()
