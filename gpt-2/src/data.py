"""Character tokenization and contiguous language-model data splits."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor


class CharacterTokenizer:
    def __init__(self, vocabulary: str) -> None:
        if not vocabulary or len(set(vocabulary)) != len(vocabulary):
            raise ValueError("The vocabulary must contain unique characters")
        self.vocabulary = vocabulary
        self.token_ids = {character: index for index, character in enumerate(vocabulary)}

    def encode(self, text: str) -> list[int]:
        try:
            return [self.token_ids[character] for character in text]
        except KeyError as error:
            raise ValueError(f"Character {error.args[0]!r} is outside the vocabulary") from error

    def decode(self, tokens: list[int]) -> str:
        return "".join(self.vocabulary[index] for index in tokens)


@dataclass(frozen=True)
class Corpus:
    tokenizer: CharacterTokenizer
    train: Tensor
    validation: Tensor

    @classmethod
    def from_file(cls, path: Path, train_fraction: float = 0.9) -> "Corpus":
        if not 0 < train_fraction < 1:
            raise ValueError("train_fraction must be between 0 and 1")
        text = path.read_text(encoding="utf-8")
        boundary = int(len(text) * train_fraction)
        if min(boundary, len(text) - boundary) < 2:
            raise ValueError("Each split needs at least two characters")
        tokenizer = CharacterTokenizer("".join(sorted(set(text[:boundary]))))
        tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        return cls(tokenizer, tokens[:boundary], tokens[boundary:])


def random_batch(
    tokens: Tensor, context_length: int, batch_size: int, generator: torch.Generator
) -> tuple[Tensor, Tensor]:
    """Sample windows within one split and shift the targets by one token."""
    starts = torch.randint(len(tokens) - context_length, (batch_size,), generator=generator)
    offsets = torch.arange(context_length + 1)
    windows = tokens[starts[:, None] + offsets]
    return windows[:, :-1], windows[:, 1:]
