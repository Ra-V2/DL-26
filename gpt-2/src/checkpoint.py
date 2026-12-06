"""Save and reload the model and vocabulary needed for text generation."""

from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .data import CharacterTokenizer
from .model import GPT, GPTConfig


def save_checkpoint(path: Path, model: GPT, tokenizer: CharacterTokenizer) -> None:
    if len(tokenizer.vocabulary) != model.config.vocab_size:
        raise ValueError("The tokenizer and model vocabulary sizes must match")
    payload = {
        "config": asdict(model.config),
        "backend": model.backend,
        "vocabulary": tokenizer.vocabulary,
        "model": model.state_dict(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        temporary_path = Path(file.name)
    try:
        torch.save(payload, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_checkpoint(path: Path, device: torch.device) -> tuple[GPT, CharacterTokenizer]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    tokenizer = CharacterTokenizer(payload["vocabulary"])
    config = GPTConfig(**payload["config"])
    if len(tokenizer.vocabulary) != config.vocab_size:
        raise ValueError("The checkpoint's vocabulary size does not match the model")
    model = GPT(config, payload["backend"])
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), tokenizer
