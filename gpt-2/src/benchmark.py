"""Compare training throughput and validation loss for the two attention backends."""

import json
import platform
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from .attention import AttentionBackend
from .checkpoint import save_checkpoint
from .data import Corpus
from .model import GPT, GPTConfig
from .training import Progress, TrainingConfig, evaluate, print_progress, train_model


@dataclass(frozen=True)
class BenchmarkRun:
    seed: int
    backend: AttentionBackend
    initial_validation_loss: float
    history: list[Progress]
    timed_tokens: int
    checkpoint: Path

    @property
    def tokens_per_second(self) -> float:
        return self.timed_tokens / sum(point.train_seconds for point in self.history)


def benchmark_attention(
    corpus: Corpus,
    model_config: GPTConfig,
    training: TrainingConfig,
    seeds: tuple[int, ...],
    warmup_steps: int,
    device: torch.device,
    output_dir: Path,
) -> list[BenchmarkRun]:
    """Train a fresh pair for each seed and save the complete comparison."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least one seed and use each seed only once")
    if not 0 <= warmup_steps < training.steps:
        raise ValueError("warmup_steps must be non-negative and less than steps")
    output_dir.mkdir(parents=True, exist_ok=False)

    runs = []
    backends: tuple[AttentionBackend, ...] = ("manual", "pytorch")
    for pair_index, seed in enumerate(seeds):
        settings = replace(training, seed=seed)
        torch.manual_seed(seed)
        weights = GPT(model_config, "manual").state_dict()
        # Alternate which backend runs first to reduce the effect of run order.
        order = backends if pair_index % 2 == 0 else backends[::-1]
        for backend in order:
            print(f"Seed {seed} | {backend} attention", flush=True)
            model = GPT(model_config, backend)
            model.load_state_dict(weights)
            model.to(device)
            initial_loss = evaluate(model, corpus.validation, settings.batch_size)
            history = train_model(
                model, corpus, settings, device, report=print_progress, warmup_steps=warmup_steps
            )
            path = output_dir / f"{backend}-seed-{seed}.pt"
            save_checkpoint(path, model, corpus.tokenizer)
            tokens_per_step = settings.batch_size * model_config.context_length
            timed_tokens = sum(point.timed_steps for point in history) * tokens_per_step
            runs.append(BenchmarkRun(seed, backend, initial_loss, history, timed_tokens, path))

    _save_results(output_dir, runs, corpus, model_config, training, warmup_steps, device)
    return runs


def _save_results(
    output_dir: Path,
    runs: list[BenchmarkRun],
    corpus: Corpus,
    model_config: GPTConfig,
    training: TrainingConfig,
    warmup_steps: int,
    device: torch.device,
) -> None:
    settings = asdict(training)
    del settings["seed"]
    device_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.processor() or platform.machine()
    )
    payload = {
        "pytorch_version": str(torch.__version__),
        "cuda_build": torch.version.cuda,
        "device": str(device),
        "device_name": device_name,
        "cpu_threads": torch.get_num_threads(),
        "dtype": str(torch.get_default_dtype()),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "train_characters": len(corpus.train),
        "validation_characters": len(corpus.validation),
        "model": asdict(model_config),
        "training": settings,
        "warmup_steps": warmup_steps,
        "runs": [
            {
                **asdict(run),
                "checkpoint": run.checkpoint.name,
                "tokens_per_second": run.tokens_per_second,
            }
            for run in runs
        ],
    }
    temporary_path = output_dir / "results.tmp"
    temporary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(output_dir / "results.json")
