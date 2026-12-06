"""Interchangeable causal self-attention layers with the same weight layout."""

from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

AttentionBackend = Literal["manual", "pytorch"]


class _ManualMultiheadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5

        # Match nn.MultiheadAttention's packed Q, K, V projections.
        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * embed_dim))
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attention_dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        batch, length, channels = x.shape
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)
        qkv = qkv.reshape(batch, length, 3, self.num_heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind()

        scores = (query @ key.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(mask, float("-inf"))
        weights = self.attention_dropout(scores.softmax(dim=-1))
        context = weights @ value
        context = context.transpose(1, 2).reshape(batch, length, channels)
        return self.out_proj(context)


class CausalSelfAttention(nn.Module):
    """Map a (batch, sequence, channels) tensor to an output of the same shape."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        max_seq_len: int,
        backend: AttentionBackend,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_heads < 1 or embed_dim < 1 or embed_dim % num_heads:
            raise ValueError("embed_dim must be positive and divisible by num_heads")
        if max_seq_len < 1:
            raise ValueError("max_seq_len must be positive")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout must be between 0 and 1")

        if backend == "manual":
            self.attention = _ManualMultiheadAttention(embed_dim, num_heads, dropout)
        elif backend == "pytorch":
            self.attention = nn.MultiheadAttention(
                embed_dim, num_heads, dropout=dropout, batch_first=True
            )
        else:
            raise ValueError(f"Unknown attention backend: {backend!r}")

        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        # A True entry blocks the key at that column for the query at that row.
        mask = torch.ones(max_seq_len, max_seq_len, dtype=torch.bool).triu(diagonal=1)
        self.register_buffer("future_mask", mask, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.size(-1) != self.embed_dim:
            raise ValueError(f"Expected shape (batch, sequence, {self.embed_dim})")
        length = x.size(1)
        if not 1 <= length <= self.max_seq_len:
            raise ValueError(f"Sequence length must be between 1 and {self.max_seq_len}")
        mask = self.future_mask[:length, :length]

        if isinstance(self.attention, nn.MultiheadAttention):
            output, _ = self.attention(
                x, x, x, attn_mask=mask, need_weights=False, is_causal=True
            )
            return output
        return self.attention(x, mask)
