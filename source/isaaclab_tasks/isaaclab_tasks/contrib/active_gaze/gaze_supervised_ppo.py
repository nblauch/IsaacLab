# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO with gaze supervision by a teacher, for RSL-RL.

The update follows :meth:`rsl_rl.algorithms.PPO.update` (BSD-3-Clause) for feedforward models without
symmetry, and adds the teacher's gaze loss, optional state curiosity and value normalization.
"""

from __future__ import annotations

import math

import torch
from rsl_rl.algorithms import PPO
from torch import nn

from .gaze_distribution import GAZE_ACTIONS
from .value_model import ValueNormalizedMLPModel


def gaze_loss(mean: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean distance between the policy's gaze-action means and the teacher's, over valid labels.

    Args:
        mean: The policy's gaze-action means, shape (batch, 2).
        labels: The teacher's gaze actions and their validity, shape (batch, 3).
    """
    valid = labels[:, 2] > 0.5
    # Invalid rows may hold NaN; replacing it keeps their (discarded) residuals finite, so no NaN reaches the gradients.
    residual = torch.where(valid[:, None], mean - torch.nan_to_num(labels[:, :2]), 0.0)
    return residual.norm(dim=-1).sum() / valid.sum().clamp_min(1)


class GazeSupervisedPPO(PPO):
    """PPO whose loss also pulls the policy's gaze toward a teacher's.

    The gaze is the last two actions. The teacher's labels are the observation group ``oracle_group``, as
    :class:`isaaclab_fovi.mdp.gaze_teacher_labels` computes them; they never enter the actor or the critic. Only the
    means of the gaze actions are supervised; pair it with
    :class:`~isaaclab_tasks.contrib.active_gaze.gaze_distribution.GazeGaussianDistribution`, which fixes their noise.

    Args:
        oracle_loss_coef: Weight of the gaze loss. Zero trains plain PPO.
        oracle_group: Observation group of the teacher's labels.
        micro_batch_size: Maximum samples per backward pass; None uses a full optimizer minibatch.
    """

    def __init__(
        self,
        actor,
        critic,
        storage,
        *,
        oracle_loss_coef: float = 1.0,
        oracle_group: str = "oracle",
        micro_batch_size: int | None = None,
        **kwargs,
    ):
        if kwargs.get("symmetry_cfg"):
            raise ValueError("GazeSupervisedPPO does not support symmetry.")
        if actor.is_recurrent or critic.is_recurrent:
            raise ValueError("GazeSupervisedPPO requires feedforward actor and critic.")
        if micro_batch_size is not None:
            if micro_batch_size < 1:
                raise ValueError("micro_batch_size must be positive or None.")
            if kwargs.get("schedule") != "fixed":
                raise ValueError("Microbatch accumulation requires a fixed learning-rate schedule.")
        self.micro_batch_size = micro_batch_size
        if not math.isfinite(oracle_loss_coef) or oracle_loss_coef < 0:
            raise ValueError("oracle_loss_coef must be finite and nonnegative.")
        super().__init__(actor, critic, storage, **kwargs)
        self.normalize_value = isinstance(critic, ValueNormalizedMLPModel)
        if self.rnd:
            # Long distributed runs exceed the upstream 1e8-sample cutoff quickly.
            if self.rnd.state_normalization:
                self.rnd.state_normalizer.until = None
            if self.rnd.reward_normalization:
                self.rnd.reward_normalizer.emp_norm.until = None
        self.oracle_loss_coef = oracle_loss_coef
        self.oracle_group = oracle_group

    def act(self, obs):
        """Use the same precision for collection and PPO likelihood replay."""
        with torch.autocast(
            device_type=torch.device(self.device).type,
            enabled=self.use_mixed_precision,
            dtype=torch.bfloat16,
        ):
            return super().act(obs)

    def compute_returns(self, obs):
        """Bootstrap with the same precision as the collected values."""
        with torch.autocast(
            device_type=torch.device(self.device).type,
            enabled=self.use_mixed_precision,
            dtype=torch.bfloat16,
        ):
            super().compute_returns(obs)
        if self.normalize_value:
            returns, values = self.storage.returns.float(), self.storage.values.float()
            variance = returns.var(unbiased=False)
            self.value_diagnostics = {
                "Value/return_std": variance.sqrt().item(),
                "Value/explained_variance": (
                    1 - (returns - values).var(unbiased=False) / variance.clamp_min(1e-8)
                ).item(),
            }
            self.critic.update_value_normalization(self.storage.values, self.storage.returns)

    def update(self) -> tuple[dict[str, float], dict[str, float]]:
        totals = torch.zeros(5, device=self.device)
        rnd_total = torch.zeros((), device=self.device)
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for batch in generator:
            if self.normalize_advantage_per_mini_batch and batch.advantages.numel() > 1:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)
            count = len(batch.actions)
            micro_size = self.micro_batch_size or count
            valid_count = (
                (batch.observations[self.oracle_group][:, 2] > 0.5).sum() if self.oracle_loss_coef > 0 else None
            )
            self.optimizer.zero_grad()
            if self.rnd:
                self.rnd.optimizer.zero_grad()
            for offset in range(0, count, micro_size):
                selection = slice(offset, min(offset + micro_size, count))
                weight = (selection.stop - offset) / count
                with torch.amp.autocast(
                    device_type=torch.device(self.device).type, enabled=self.use_mixed_precision, dtype=torch.bfloat16
                ):
                    self.actor(batch.observations[selection], stochastic_output=True)
                    log_prob = self.actor.get_output_log_prob(batch.actions[selection])
                    if self.normalize_value:
                        values = self.critic(batch.observations[selection], normalized_output=True)
                        old_values = self.critic.normalize_values(batch.values[selection])
                        returns = self.critic.normalize_values(batch.returns[selection])
                    else:
                        values = self.critic(batch.observations[selection])
                        old_values, returns = batch.values[selection], batch.returns[selection]
                    entropy_loss = -self.actor.output_entropy.mean()
                    if self.desired_kl is not None and self.schedule == "adaptive":
                        self._adapt_learning_rate(
                            tuple(param[selection] for param in batch.old_distribution_params),
                            self.actor.output_distribution_params,
                        )
                    ratio = torch.exp(log_prob - batch.old_actions_log_prob[selection].squeeze(-1))
                    advantages = batch.advantages[selection].squeeze(-1)
                    surrogate = torch.max(
                        -advantages * ratio, -advantages * ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)
                    ).mean()
                    value_error = (values - returns).pow(2)
                    if self.use_clipped_value_loss:
                        clipped = old_values + (values - old_values).clamp(-self.clip_param, self.clip_param)
                        value_error = torch.max(value_error, (clipped - returns).pow(2))
                    value_loss = value_error.mean()
                    loss = weight * (surrogate + self.value_loss_coef * value_loss + self.entropy_coef * entropy_loss)
                    if self.oracle_loss_coef > 0:
                        labels = batch.observations[selection][self.oracle_group].float()
                        oracle = gaze_loss(self.actor.output_mean[:, -GAZE_ACTIONS:].float(), labels)
                        valid = (labels[:, 2] > 0.5).sum()
                        oracle = oracle * (valid / valid_count.clamp_min(1))
                        valid = valid / count
                        loss = loss + self.oracle_loss_coef * oracle
                    else:
                        # Plain PPO: the teacher's labels are neither needed nor read.
                        oracle = valid = torch.zeros((), device=self.device)
                loss.backward()
                if self.rnd:
                    # Keep the small state-only RND predictor and its loss in FP32.
                    rnd_loss = weight * self.rnd.compute_loss(batch.observations[selection])
                    rnd_loss.backward()
                    rnd_total += rnd_loss.detach()
                totals += (
                    torch.stack((weight * value_loss, weight * surrogate, weight * entropy_loss, oracle, valid))
                    .detach()
                    .float()
                )
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if self.rnd:
                self.rnd.optimizer.step()
        obs = self.storage.observations.flatten(0, 1)
        self.actor.update_normalization(obs)
        self.critic.update_normalization(obs)
        if self.rnd:
            self.rnd.update_normalization(obs)
        self.storage.clear()
        num_updates = self.num_learning_epochs * self.num_mini_batches
        value, surrogate, entropy, oracle, oracle_valid = (totals / num_updates).tolist()
        losses = {"value": value, "surrogate": surrogate, "entropy": entropy, "oracle": oracle}
        stats = {
            "Optimizer/learning_rate": self.learning_rate,
            "Model/mean_policy_std": self.actor.output_std.mean().item(),
            "Loss/oracle_valid": oracle_valid,
        }
        if self.rnd:
            losses["rnd"] = (rnd_total / num_updates).item()
        if self.normalize_value:
            stats.update(self.value_diagnostics)
            stats["Value/running_mean"] = self.critic.value_normalizer.mean.item()
            stats["Value/running_std"] = self.critic.value_normalizer.std.item()
        return losses, stats

    def _adapt_learning_rate(self, old_params, new_params):
        """Adapt the learning rate to the policy's KL divergence, as PPO's adaptive schedule does."""
        with torch.inference_mode():
            kl = self.actor.get_kl_divergence(old_params, new_params).mean()
            if self.is_multi_gpu:
                torch.distributed.all_reduce(kl, op=torch.distributed.ReduceOp.SUM)
                kl /= self.gpu_world_size
            if self.gpu_global_rank == 0:
                if kl > self.desired_kl * 2.0:
                    self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                elif 0.0 < kl < self.desired_kl / 2.0:
                    self.learning_rate = min(1e-2, self.learning_rate * 1.5)
            if self.is_multi_gpu:
                rate = torch.tensor(self.learning_rate, device=self.device)
                torch.distributed.broadcast(rate, src=0)
                self.learning_rate = rate.item()
            for group in self.optimizer.param_groups:
                group["lr"] = self.learning_rate
