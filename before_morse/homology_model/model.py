"""A small set transformer over maximal simplices.

There are no positional encodings: the input is an unordered set of simplices,
so the model is permutation-invariant in the simplices by construction. It is
*not* built to be invariant under relabeling vertices; it has to learn that,
from the random relabeling in the data.
"""

from __future__ import annotations

import torch
from torch import nn


class SimplexSetTransformer(nn.Module):
    def __init__(self, n_vertices: int, n_classes: int, d_model: int = 32,
                 n_layers: int = 2, n_heads: int = 4, d_ff: int = 64):
        super().__init__()
        self.embed = nn.Linear(n_vertices, d_model)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        cls = self.cls.expand(h.shape[0], -1, -1)
        h = torch.cat([cls, h], dim=1)
        pad = torch.cat([torch.zeros_like(pad[:, :1]), pad], dim=1)
        h = self.encoder(h, src_key_padding_mask=pad)
        return self.head(self.norm(h[:, 0]))


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
