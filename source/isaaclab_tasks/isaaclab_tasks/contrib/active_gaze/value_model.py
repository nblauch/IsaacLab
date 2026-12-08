# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A critic trained in normalized units that exposes reward-unit values to rollouts."""

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization


class ValueNormalizedMLPModel(MLPModel):
    """Running value normalization; statistics stay fixed throughout each PPO update.

    The inherited network predicts normalized values. The default forward path returns
    reward-unit values for GAE and timeout bootstrapping. Both old values and return
    targets use the same updated statistics when constructing the clipped value loss.
    Statistics are registered model buffers, included in broadcast and checkpoints.
    """

    def __init__(self, *args, value_clip: float = 5.0, **kwargs):
        super().__init__(*args, **kwargs)
        if self.distribution is not None:
            raise ValueError("Value normalization requires a deterministic critic.")
        self.value_clip = value_clip
        self.value_normalizer = EmpiricalNormalization(1, eps=1e-4)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False, *, normalized_output=False):
        values = super().forward(obs, masks, hidden_state, stochastic_output).float()
        return values if normalized_output else self.value_normalizer.inverse(values)

    def normalize_values(self, values):
        """Map reward-unit values into the frozen, clipped training coordinates."""
        return self.value_normalizer(values.float()).clamp(-self.value_clip, self.value_clip)

    @torch.no_grad()
    def update_value_normalization(self, values, returns):
        """Pool rollout values and returns once, with distributed running moments."""
        self.value_normalizer.update(torch.cat((values.reshape(-1, 1), returns.reshape(-1, 1))).float())
