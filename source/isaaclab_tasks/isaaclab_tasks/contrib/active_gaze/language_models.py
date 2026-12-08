# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Language-conditioned attentive pooling and portable policy export."""

from __future__ import annotations

import copy

import torch
from rsl_rl.models import MLPModel
from torch import nn

from .kuka_language_observations import LIFT_INSTRUCTIONS, instruction_tokens
from .language_fusion import LanguageVisionFusion


class LiftLanguageMLPActor(MLPModel):
    """Language/vision MAP followed by a feedforward motor/gaze policy."""

    def __init__(
        self,
        obs,
        obs_groups,
        obs_set,
        output_dim,
        *,
        fusion_width=384,
        fusion_heads=4,
        fusion_blocks=2,
        num_queries=8,
        instructions=LIFT_INSTRUCTIONS,
        **kwargs,
    ):
        self.fusion_dim = num_queries * fusion_width
        self.instructions = tuple(instructions)
        features, padding = instruction_tokens(self.instructions)
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self.register_buffer("language_features", features)
        self.register_buffer("language_padding", padding)
        self.register_buffer(
            "instruction_identity", torch.tensor(list("\0".join(self.instructions).encode()), dtype=torch.uint8)
        )
        self.fusion = LanguageVisionFusion(
            384,
            features.shape[-1],
            64,
            features.shape[-2],
            width=fusion_width,
            heads=fusion_heads,
            blocks=fusion_blocks,
            num_queries=num_queries,
        )

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        if set(obs_groups[obs_set]) != {"actor_state", "actor_proprio", "gaze", "vision", "instruction"}:
            raise ValueError("Actor requires state/proprioception, gaze, vision and instruction only.")
        groups = ["actor_state", "actor_proprio", "gaze"]
        if obs["vision"].shape[-1] != 64 * 384 or obs["instruction"].shape[-1] != 1:
            raise ValueError("Expected 64 DINO patch tokens and one instruction index.")
        return groups, sum(obs[key].shape[-1] for key in groups)

    def _input_dim(self):
        return self.obs_dim + self.fusion_dim

    def _inputs(self, obs):
        state = MLPModel.get_latent(self, obs)
        indices = obs["instruction"].reshape(-1).long()
        visual = self.fusion(
            obs["vision"].reshape(-1, 64, 384), self.language_features[indices], self.language_padding[indices]
        )
        return torch.cat((state, visual.reshape(*state.shape[:-1], self.fusion_dim)), dim=-1)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        identity = state_dict.get(prefix + "instruction_identity")
        if identity is not None and not torch.equal(identity.cpu(), self.instruction_identity.cpu()):
            error_msgs.append("Checkpoint instruction vocabulary does not match the task.")
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _get_latent_dim(self):
        return self._input_dim()

    def get_latent(self, obs, masks=None, hidden_state=None):
        return self._inputs(obs)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        # Playback must use the same CUDA BF16 precision as PPO collection and updates.
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=obs["vision"].is_cuda):
            return super().forward(obs, masks, hidden_state, stochastic_output)

    def as_jit(self):
        """Export the action head, including MAP, cached language and state normalization."""
        return _ExportLiftLanguageActor(self)

    def as_onnx(self, verbose=False):
        """Export the same head with separate state, patch-token and instruction inputs."""
        return _ExportLiftLanguageActor(self)


class _ExportLiftLanguageActor(nn.Module):
    """Portable FP32 inference; the frozen DINO image encoder runs outside this head.

    ``state`` concatenates actor_state, actor_proprio and gaze in that order.
    ``vision`` contains 64 ordered 384-dimensional patches; ``instruction`` is
    an integer index into the checkpoint's fixed instruction vocabulary.
    """

    is_recurrent: bool = False

    def __init__(self, actor):
        super().__init__()
        self.obs_dim = actor.obs_dim
        self.obs_normalizer = copy.deepcopy(actor.obs_normalizer).float()
        self.fusion = copy.deepcopy(actor.fusion).float()
        self.mlp = copy.deepcopy(actor.mlp).float()
        self.register_buffer("language_features", actor.language_features.detach().clone().float())
        self.register_buffer("language_padding", actor.language_padding.detach().clone())
        self.deterministic_output = (
            actor.distribution.as_deterministic_output_module() if actor.distribution is not None else nn.Identity()
        )

    def forward(self, state: torch.Tensor, vision: torch.Tensor, instruction: torch.Tensor) -> torch.Tensor:
        indices = instruction.reshape(-1).to(torch.int64)
        pooled = self.fusion(
            vision.reshape(-1, 64, 384), self.language_features[indices], self.language_padding[indices]
        )
        latent = torch.cat((self.obs_normalizer(state), pooled), dim=-1)
        return self.deterministic_output(self.mlp(latent))

    @torch.jit.export
    def reset(self) -> None:
        """No temporal state is retained by the MAP actor."""
        pass

    @torch.jit.ignore
    def get_dummy_inputs(self):
        return (torch.zeros(1, self.obs_dim), torch.zeros(1, 64, 384), torch.zeros(1, 1, dtype=torch.int64))

    @property
    @torch.jit.unused
    def input_names(self):
        return ["state", "vision", "instruction"]

    @property
    @torch.jit.unused
    def output_names(self):
        return ["actions"]
