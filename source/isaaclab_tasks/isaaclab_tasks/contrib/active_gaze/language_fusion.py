# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Multihead attentive pooling of frozen vision and contextual language tokens."""

import torch
from torch import nn
from torch.nn import functional as F


class FusionLayer(nn.Module):
    """Pre-normalized attention followed by a residual feedforward layer."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, tokens: torch.Tensor, allowed: torch.Tensor, num_queries: int) -> torch.Tensor:
        batch, count, width = tokens.shape
        normalized = self.norm1(tokens)
        # Only queries change. Each layer reads the original context through its own projections.
        query = F.linear(normalized[:, :num_queries], self.qkv.weight[:width], self.qkv.bias[:width])
        query = query.reshape(batch, num_queries, self.heads, width // self.heads).transpose(1, 2)
        kv = F.linear(normalized[:, num_queries:], self.qkv.weight[width:], self.qkv.bias[width:])
        kv = kv.reshape(batch, count - num_queries, 2, self.heads, width // self.heads)
        key, value = kv.permute(2, 0, 3, 1, 4).unbind(0)
        allowed = allowed[..., :num_queries, num_queries:]
        value = F.scaled_dot_product_attention(query, key, value, attn_mask=allowed)
        updated = tokens[:, :num_queries] + self.projection(value.transpose(1, 2).reshape(batch, num_queries, width))
        updated = updated + self.mlp(self.norm2(updated))
        return torch.cat((updated, tokens[:, num_queries:]), dim=1)


class LanguageVisionFusion(nn.Module):
    """Only learned queries update; vision and language remain fixed context in each block.

    Each query attends to valid input tokens, never to other queries. Ordered visual
    patches carry trainable position embeddings; language padding cannot contribute.
    The normalized queries are flattened for the action head.
    """

    def __init__(
        self,
        vision_dim: int,
        language_dim: int,
        vision_tokens: int,
        language_tokens: int,
        width: int = 384,
        heads: int = 4,
        blocks: int = 2,
        num_queries: int = 8,
    ):
        super().__init__()
        if (
            min(
                vision_dim,
                language_dim,
                vision_tokens,
                language_tokens,
                width,
                heads,
                blocks,
                num_queries,
            )
            <= 0
            or width % heads
        ):
            raise ValueError("Fusion dimensions must be positive and width divisible by heads.")
        self.vision_tokens = vision_tokens
        self.num_queries = num_queries
        self.vision_projection = nn.Linear(vision_dim, width)
        self.text_projection = nn.Linear(language_dim, width)
        self.position_embedding = nn.Parameter(torch.empty(vision_tokens, width))
        nn.init.normal_(self.position_embedding)
        # Retain the CLS parameter name and initialization for existing checkpoints.
        self.cls = nn.Parameter(torch.zeros(1, num_queries, width))
        if num_queries > 1:
            nn.init.normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList(FusionLayer(width, heads) for _ in range(blocks))
        self.norm = nn.LayerNorm(width)
        allowed = torch.ones(
            num_queries + vision_tokens + language_tokens,
            num_queries + vision_tokens + language_tokens,
            dtype=torch.bool,
        )
        allowed[num_queries : num_queries + vision_tokens, num_queries : num_queries + vision_tokens] = False
        self.register_buffer("allowed", allowed)

    def forward(self, vision: torch.Tensor, language: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        # TorchScript cannot compile the device-typed autocast query; exports use FP32.
        cast_inputs = True
        if not torch.jit.is_scripting():
            cast_inputs = not torch.is_autocast_enabled(vision.device.type)
        if cast_inputs:
            vision = vision.to(self.vision_projection.weight.dtype)
            language = language.to(self.text_projection.weight.dtype)
        visual = self.vision_projection(vision)
        visual = visual + self.position_embedding.to(visual.dtype)
        text = self.text_projection(language)
        tokens = torch.cat((self.cls.to(visual.dtype).expand(len(vision), -1, -1), visual, text), dim=1)
        valid = torch.cat(
            (
                torch.ones(len(vision), self.num_queries + self.vision_tokens, device=vision.device, dtype=torch.bool),
                ~padding.to(torch.bool),
            ),
            dim=1,
        )
        allowed = self.allowed[None, None] & valid[:, None, None, :]
        for block in self.blocks:
            tokens = block(tokens, allowed, self.num_queries)
        return self.norm(tokens[:, : self.num_queries]).flatten(1)
