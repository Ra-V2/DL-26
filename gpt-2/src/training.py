"""Train a GPT-2 decoder on Tiny Shakespeare from random initialization."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.optim import AdamW, Optimizer

from .checkpoint import save_checkpoint
from .data import Corpus, random_batch
from .model import GPT, GPTConfig


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 300
    batch_size: int = 32
    learning_rate: float = 3e-4
    eval_every: int = 100
    seed: int = 42

    def __post_init__(self) -> None:
        if min(self.steps, self.batch_size, self.eval_every) < 1:
            raise ValueError("steps, batch_size, and eval_every must be positive")
        if not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")


@dataclass(frozen=True)
class Progress:
    step: int
    train_loss: float
    validation_loss: float
    timed_steps: int = 0
    train_seconds: float = 0.0


def make_optimizer(model: GPT, learning_rate: float) -> AdamW:
    parameters = list(model.parameters())
    return AdamW(
        [
            {"params": [p for p in parameters if p.ndim >= 2], "weight_decay": 0.1},
            {"params": [p for p in parameters if p.ndim < 2], "weight_decay": 0.0},
        ],
        lr=learning_rate,
        betas=(0.9, 0.95),
    )


def batch_loss(model: GPT, inputs: Tensor, targets: Tensor, reduction: str = "mean") -> Tensor:
    logits = model(inputs).flatten(0, 1)
    return F.cross_entropy(logits, targets.flatten(), reduction=reduction)


def train_step(model: GPT, optimizer: Optimizer, inputs: Tensor, targets: Tensor) -> Tensor:
    optimizer.zero_grad(set_to_none=True)
    loss = batch_loss(model, inputs, targets)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.detach()


@torch.inference_mode()
def evaluate(model: GPT, tokens: Tensor, batch_size: int) -> float:
    """Score each next-character target in the held-out split exactly once."""
    if len(tokens) < 2 or batch_size < 1:
        raise ValueError("Evaluation needs at least two tokens and a positive batch size")
    model.eval()
    device = next(model.parameters()).device
    context = model.config.context_length
    target_count = len(tokens) - 1
    full_windows, tail = divmod(target_count, context)
    end = full_windows * context
    inputs = tokens[:end].reshape(full_windows, context)
    targets = tokens[1 : end + 1].reshape(full_windows, context)
    loss_sum = torch.zeros((), device=device)
    for batch_start in range(0, full_windows, batch_size):
        batch_end = batch_start + batch_size
        x = inputs[batch_start:batch_end].to(device)
        y = targets[batch_start:batch_end].to(device)
        loss_sum += batch_loss(model, x, y, reduction="sum")
    if tail:
        x = tokens[end:-1].unsqueeze(0).to(device)
        y = tokens[end + 1 :].unsqueeze(0).to(device)
        loss_sum += batch_loss(model, x, y, reduction="sum")
    return loss_sum.item() / target_count


def train_model(
    model: GPT,
    corpus: Corpus,
    config: TrainingConfig,
    device: torch.device,
    report: Callable[[Progress], None] | None = None,
    *,
    warmup_steps: int | None = None,
    should_stop: Callable[[Progress], bool] | None = None,
) -> list[Progress]:
    """Train with optional timing and an early-stop decision at each evaluation."""
    if len(corpus.train) <= model.config.context_length:
        raise ValueError("The training split must be longer than the context")
    if len(corpus.tokenizer.vocabulary) != model.config.vocab_size:
        raise ValueError("The corpus and model vocabulary sizes must match")
    if warmup_steps is not None and not 0 <= warmup_steps < config.steps:
        raise ValueError("warmup_steps must be non-negative and less than steps")
    timed_after = config.steps if warmup_steps is None else warmup_steps
    torch.manual_seed(config.seed)
    batch_generator = torch.Generator().manual_seed(config.seed)
    model.to(device).train()
    optimizer = make_optimizer(model, config.learning_rate)
    history = []
    interval_loss = torch.zeros((), device=device)
    interval_steps = 0
    started_at = None

    for step in range(1, config.steps + 1):
        if step > timed_after and started_at is None:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started_at = perf_counter()
        x, y = random_batch(
            corpus.train, model.config.context_length, config.batch_size, batch_generator
        )
        interval_loss += train_step(model, optimizer, x.to(device), y.to(device))
        interval_steps += 1

        if step % config.eval_every == 0 or step == config.steps:
            train_seconds = 0.0
            timed_steps = 0
            if started_at is not None:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                train_seconds = perf_counter() - started_at
                timed_steps = min(interval_steps, step - timed_after)
                started_at = None
            progress = Progress(
                step,
                interval_loss.item() / interval_steps,
                evaluate(model, corpus.validation, config.batch_size),
                timed_steps,
                train_seconds,
            )
            history.append(progress)
            if report is not None:
                report(progress)
            model.train()
            if should_stop is not None and should_stop(progress):
                break
            interval_loss.zero_()
            interval_steps = 0
    return history


def print_progress(progress: Progress) -> None:
    print(
        f"Step {progress.step:>4} | train loss {progress.train_loss:.4f} | "
        f"validation loss {progress.validation_loss:.4f}",
        flush=True,
    )


def main() -> None:
    defaults = TrainingConfig()
    model_defaults = GPTConfig(vocab_size=1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/input.txt"))
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path for the final model")
    parser.add_argument("--attention", choices=("manual", "pytorch"), default="manual")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=defaults.steps)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--eval-every", type=int, default=defaults.eval_every)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--context-length", type=int, default=model_defaults.context_length)
    parser.add_argument("--layers", type=int, default=model_defaults.n_layers)
    parser.add_argument("--heads", type=int, default=model_defaults.n_heads)
    parser.add_argument("--embed-dim", type=int, default=model_defaults.embed_dim)
    args = parser.parse_args()

    corpus = Corpus.from_file(args.data)
    model_config = GPTConfig(
        vocab_size=len(corpus.tokenizer.vocabulary),
        context_length=args.context_length,
        n_layers=args.layers,
        n_heads=args.heads,
        embed_dim=args.embed_dim,
    )
    config = TrainingConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        eval_every=args.eval_every,
        seed=args.seed,
    )
    torch.manual_seed(config.seed)
    model = GPT(model_config, args.attention)
    device = torch.device(args.device)
    print(f"Training with {model.backend} attention on {device}", flush=True)
    train_model(model, corpus, config, device, report=print_progress)
    save_checkpoint(args.checkpoint, model, corpus.tokenizer)
    print(f"Saved {args.checkpoint}")


if __name__ == "__main__":
    main()
