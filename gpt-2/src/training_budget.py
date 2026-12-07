"""Compare text quality and validation loss at several training budgets."""

import json
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path

import torch

from .checkpoint import save_checkpoint
from .data import Corpus
from .model import GPT, GPTConfig
from .training import Progress, TrainingConfig, evaluate, print_progress, train_model


@dataclass(frozen=True)
class BudgetResult:
    initial_validation_loss: float
    history: list[Progress]
    best: Progress
    best_checkpoint: Path
    checkpoints: dict[int, Path]


def run_training_budget(
    corpus: Corpus,
    model_config: GPTConfig,
    training: TrainingConfig,
    device: torch.device,
    output_dir: Path,
    *,
    milestones: tuple[int, ...],
    min_steps: int,
    patience: int,
    min_delta: float,
    shared_context_length: int | None = None,
) -> BudgetResult:
    """Train one model from scratch and retain milestone and best checkpoints."""
    if not 0 <= min_steps <= training.steps or patience < 1:
        raise ValueError("min_steps must be within the run and patience must be positive")
    if not isfinite(min_delta) or min_delta < 0:
        raise ValueError("min_delta must be finite and non-negative")
    if shared_context_length is not None and not 0 < shared_context_length < model_config.context_length:
        raise ValueError("shared_context_length must be smaller than the model context")
    if any(
        not 0 < step <= training.steps
        or (step % training.eval_every != 0 and step != training.steps)
        for step in milestones
    ):
        raise ValueError("Milestones must coincide with validation steps")
    output_dir.mkdir(parents=True, exist_ok=False)

    # Match the paired comparison's initialization for this seed.
    torch.manual_seed(training.seed)
    reference_config = model_config
    if shared_context_length is not None:
        reference_config = replace(model_config, context_length=shared_context_length)
    weights = GPT(reference_config, "manual").state_dict()
    model = GPT(model_config, "pytorch")
    if shared_context_length is not None:
        name = "position_embedding.weight"
        positions = model.state_dict()[name].clone()
        positions[:shared_context_length].copy_(weights[name])
        weights[name] = positions
    model.load_state_dict(weights)
    model.to(device)
    initial_loss = evaluate(model, corpus.validation, training.batch_size)
    if not isfinite(initial_loss):
        raise RuntimeError("Initial validation loss must be finite")
    print(f"Initial validation loss: {initial_loss:.4f}", flush=True)

    checkpoints: dict[int, Path] = {}
    best: Progress | None = None
    best_path = output_dir / "best.pt"
    significant_loss = initial_loss
    checks_without_improvement = 0

    def save_and_check_stop(progress: Progress) -> bool:
        nonlocal best, significant_loss, checks_without_improvement
        loss = progress.validation_loss
        if not isfinite(loss):
            raise RuntimeError(f"Non-finite validation loss at step {progress.step}")
        if best is None or loss < best.validation_loss:
            save_checkpoint(best_path, model, corpus.tokenizer)
            best = progress
        if loss < significant_loss - min_delta:
            significant_loss = loss
            checks_without_improvement = 0
        else:
            checks_without_improvement += 1
        stop = progress.step >= min_steps and checks_without_improvement >= patience
        if progress.step in milestones or stop or progress.step == training.steps:
            path = output_dir / f"step-{progress.step}.pt"
            save_checkpoint(path, model, corpus.tokenizer)
            checkpoints[progress.step] = path
        return stop

    history = train_model(
        model, corpus, training, device, report=print_progress, should_stop=save_and_check_stop
    )
    assert best is not None  # The trainer always evaluates at the final step.
    result = BudgetResult(initial_loss, history, best, best_path, checkpoints)
    last_step = history[-1].step
    print(f"Finished at step {last_step:,} | best validation loss at step {best.step:,}", flush=True)

    payload = {
        "pytorch_version": str(torch.__version__),
        "cuda_build": torch.version.cuda,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "dtype": str(model.token_embedding.weight.dtype),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "backend": model.backend,
        "model": asdict(model_config),
        "training": asdict(training),
        "train_characters": len(corpus.train),
        "validation_characters": len(corpus.validation),
        "milestones": milestones,
        "early_stopping": {"min_steps": min_steps, "patience": patience, "min_delta": min_delta},
        "stopped_early": last_step < training.steps,
        "initial_validation_loss": initial_loss,
        "history": [asdict(point) for point in history],
        "best_step": best.step,
        "best_checkpoint": best_path.name,
        "checkpoints": {step: path.name for step, path in checkpoints.items()},
    }
    if shared_context_length is not None:
        payload["shared_context_length"] = shared_context_length
    temporary_path = output_dir / "results.tmp"
    temporary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(output_dir / "results.json")
    return result
