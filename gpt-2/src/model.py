"""A GPT-2 decoder with interchangeable causal self-attention."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor, nn

from .attention import AttentionBackend, CausalSelfAttention


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    context_length: int = 64
    n_layers: int = 2
    n_heads: int = 4
    embed_dim: int = 128
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if min(self.vocab_size, self.context_length, self.n_layers, self.n_heads, self.embed_dim) < 1:
            raise ValueError("Model dimensions must be positive")
        if self.embed_dim % self.n_heads:
            raise ValueError("embed_dim must be divisible by n_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


class Block(nn.Module):
    def __init__(self, config: GPTConfig, backend: AttentionBackend) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.embed_dim)
        self.attention = CausalSelfAttention(
            config.embed_dim, config.n_heads, config.context_length, backend, config.dropout
        )
        self.mlp_norm = nn.LayerNorm(config.embed_dim)
        self.mlp_up = nn.Linear(config.embed_dim, 4 * config.embed_dim)
        self.mlp_down = nn.Linear(4 * config.embed_dim, config.embed_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.dropout(self.attention(self.attention_norm(x)))
        hidden = nn.functional.gelu(self.mlp_up(self.mlp_norm(x)), approximate="tanh")
        return x + self.dropout(self.mlp_down(hidden))


class GPT(nn.Module):
    def __init__(self, config: GPTConfig, backend: AttentionBackend) -> None:
        super().__init__()
        self.config = config
        self.backend = backend
        self.token_embedding = nn.Embedding(config.vocab_size, config.embed_dim)
        self.position_embedding = nn.Embedding(config.context_length, config.embed_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.Sequential(*(Block(config, backend) for _ in range(config.n_layers)))
        self.final_norm = nn.LayerNorm(config.embed_dim)
        self.output = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        self.output.weight = self.token_embedding.weight

        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)
        residual_std = 0.02 / sqrt(2 * config.n_layers)
        for block in self.blocks:
            projection = block.attention.attention
            nn.init.normal_(projection.in_proj_weight, std=0.02)
            nn.init.normal_(projection.out_proj.weight, std=residual_std)
            nn.init.normal_(block.mlp_up.weight, std=0.02)
            nn.init.normal_(block.mlp_down.weight, std=residual_std)
            nn.init.zeros_(block.mlp_up.bias)
            nn.init.zeros_(block.mlp_down.bias)

    def forward(self, tokens: Tensor) -> Tensor:
        """Return vocabulary logits for each token in a (batch, sequence) tensor."""
        if tokens.ndim != 2 or not 1 <= tokens.size(1) <= self.config.context_length:
            raise ValueError(
                f"Expected shape (batch, sequence) with 1–{self.config.context_length} tokens"
            )
        positions = torch.arange(tokens.size(1), device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)
        x = self.blocks(self.dropout(x))
        return self.output(self.final_norm(x))
