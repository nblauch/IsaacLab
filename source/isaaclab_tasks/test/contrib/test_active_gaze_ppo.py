# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gaze-supervised PPO and the fixed-noise gaze head of the active-gaze tasks, without a simulator."""

import copy

import pytest
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from isaaclab_tasks.contrib.active_gaze.gaze_distribution import GazeGaussianDistribution
from isaaclab_tasks.contrib.active_gaze.gaze_distribution_cfg import GazeGaussianDistributionCfg
from isaaclab_tasks.contrib.active_gaze.gaze_supervised_ppo import GazeSupervisedPPO, gaze_loss

pytestmark = pytest.mark.kitless

NUM_ENVS = 64
STEPS = 8


def test_gaze_loss_ignores_invalid_labels():
    mean = torch.tensor([[0.0, 0.0], [1.0, 1.0]], requires_grad=True)
    labels = torch.tensor([[0.3, 0.4, 1.0], [float("nan"), float("nan"), 0.0]])
    loss = gaze_loss(mean, labels)
    loss.backward()
    assert float(loss.detach()) == pytest.approx(0.5)
    assert torch.isfinite(mean.grad).all() and not mean.grad[1].any()


def _algorithm(
    oracle_loss_coef: float = 1.0, with_labels: bool = True, stock: bool = False, gaze_head: bool = False
) -> tuple[PPO | GazeSupervisedPPO, TensorDict]:
    torch.manual_seed(0)
    labels = torch.rand(NUM_ENVS, 3) * 2 - 1
    labels[:, 2] = (torch.arange(NUM_ENVS) % 4 != 0).float()
    labels[labels[:, 2] == 0, :2] = float("nan")
    groups = {"policy": torch.randn(NUM_ENVS, 6)} | ({"oracle": labels} if with_labels else {})
    obs = TensorDict(groups, batch_size=[NUM_ENVS])
    model_groups = {"actor": ["policy"], "critic": ["policy"]}
    distribution = {"class_name": "GaussianDistribution", "init_std": 1.0}
    if gaze_head:
        head = GazeGaussianDistributionCfg(init_std=1.0, gaze_std=0.1)
        distribution = {"class_name": head.class_name, "init_std": 1.0, "gaze_std": head.gaze_std}
    actor = MLPModel(obs, model_groups, "actor", 3, hidden_dims=[32], distribution_cfg=distribution)
    critic = MLPModel(obs, model_groups, "critic", 1, hidden_dims=[32])
    storage = RolloutStorage("rl", NUM_ENVS, STEPS, obs, [3], "cpu")
    settings = dict(num_learning_epochs=4, num_mini_batches=4, learning_rate=3e-3, schedule="fixed", device="cpu")
    if stock:
        return PPO(actor, critic, storage, **settings), obs
    return GazeSupervisedPPO(actor, critic, storage, oracle_loss_coef=oracle_loss_coef, **settings), obs


def _train(algorithm: PPO, obs: TensorDict, iterations: int) -> tuple[dict[str, float], dict[str, float]]:
    for _ in range(iterations):
        for _ in range(STEPS):
            with torch.inference_mode():
                algorithm.act(obs)
                algorithm.process_env_step(obs, torch.zeros(NUM_ENVS), torch.zeros(NUM_ENVS), {})
        algorithm.compute_returns(obs)
        result = algorithm.update()
    return result


def test_update_pulls_the_gaze_toward_the_teacher():
    algorithm, obs = _algorithm()
    valid = obs["oracle"][:, 2] > 0.5

    def distance() -> float:
        with torch.no_grad():
            mean = algorithm.actor(obs)[:, -2:]
        return float((mean - obs["oracle"][:, :2])[valid].norm(dim=-1).mean())

    before = distance()
    _, stats = _train(algorithm, obs, 40)
    assert stats["Loss/oracle_valid"] == pytest.approx(0.75)
    assert all(torch.isfinite(p).all() for p in algorithm.actor.parameters())
    assert distance() < 0.7 * before


def test_zero_coefficient_update_matches_stock_ppo_without_labels():
    def updated(stock: bool) -> tuple[list[torch.Tensor], list[torch.Tensor], dict[str, float], dict[str, float]]:
        algorithm, obs = _algorithm(oracle_loss_coef=0.0, with_labels=False, stock=stock)
        modules = (algorithm.actor, algorithm.critic)
        initial = [p.detach().clone() for module in modules for p in module.parameters()]
        torch.manual_seed(1)
        losses, stats = _train(algorithm, obs, 1)
        return initial, [p.detach().clone() for module in modules for p in module.parameters()], losses, stats

    initial, gaze_params, losses, stats = updated(stock=False)
    stock_initial, stock_params, stock_losses, stock_stats = updated(stock=True)
    assert losses == pytest.approx(stock_losses | {"oracle": 0.0}, rel=1e-6, abs=1e-7)
    assert stats == pytest.approx(stock_stats | {"Loss/oracle_valid": 0.0})
    for start, stock_start in zip(initial, stock_initial, strict=True):
        torch.testing.assert_close(start, stock_start, atol=0, rtol=0)
    for param, stock_param in zip(gaze_params, stock_params, strict=True):
        torch.testing.assert_close(param, stock_param, atol=0, rtol=0)
    assert all(not torch.equal(param, start) for param, start in zip(gaze_params, initial, strict=True))


def test_feedforward_microbatches_preserve_update_with_uneven_valid_labels():
    """Splitting a PPO minibatch must preserve its objective, including valid-only gaze supervision."""
    full, obs = _algorithm()
    full.num_learning_epochs = 1
    with torch.inference_mode():
        for _ in range(STEPS):
            full.act(obs)
            full.process_env_step(obs, torch.zeros(NUM_ENVS), torch.zeros(NUM_ENVS), {})
        full.compute_returns(obs)
    small = copy.deepcopy(full)
    small.micro_batch_size = 37  # Uneven final microbatch and uneven valid-label counts.
    torch.manual_seed(5)
    full_losses, full_stats = full.update()
    torch.manual_seed(5)
    small_losses, small_stats = small.update()
    assert small_losses == pytest.approx(full_losses, abs=1e-6, rel=1e-5)
    assert small_stats == pytest.approx(full_stats, abs=1e-6, rel=1e-5)
    for left, right in ((small.actor, full.actor), (small.critic, full.critic)):
        for a, b in zip(left.parameters(), right.parameters(), strict=True):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)


def test_gaze_head_keeps_the_gaze_noise_fixed_while_ppo_learns_the_rest():
    """The entropy bonus and the surrogate move the other actions' noise, never the gaze's."""
    algorithm, obs = _algorithm(gaze_head=True)
    algorithm.entropy_coef = 0.5
    head = algorithm.actor.distribution
    assert isinstance(head, GazeGaussianDistribution)
    assert head.std_param.shape == (1,)
    _train(algorithm, obs, iterations=3)
    with torch.no_grad():
        head.update(torch.zeros(1, 3))
    std = head.std[0]
    torch.testing.assert_close(std[1:], torch.full((2,), 0.1))
    assert abs(float(std[0]) - 1.0) > 1e-3
    # The gaze noise is part of the saved policy, so a checkpoint restores it.
    assert torch.equal(head.state_dict()["gaze_std"], torch.full((2,), 0.1))


def test_gaze_head_fixes_the_last_two_actions_noise_and_rejects_invalid_settings():
    head = GazeGaussianDistribution(5, init_std=2.0, std_type="log", gaze_std=0.05)
    assert head.input_dim == 5
    head.update(torch.zeros(3, 5))
    torch.testing.assert_close(head.std, torch.tensor([[2.0, 2.0, 2.0, 0.05, 0.05]]).expand(3, -1))
    for output_dim, gaze_std in ((5, 0.0), (5, float("inf")), (2, 0.1)):
        with pytest.raises(ValueError, match="gaze"):
            GazeGaussianDistribution(output_dim, gaze_std=gaze_std)


def test_normalized_critic_bootstraps_timeouts_in_reward_units_and_restores_statistics():
    """Normalization must not change terminal/timeout returns or disappear on resume."""
    from isaaclab_tasks.contrib.active_gaze.value_model import ValueNormalizedMLPModel

    obs = TensorDict({"policy": torch.zeros(2, 1)}, batch_size=[2])
    groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = MLPModel(obs, groups, "actor", 3, hidden_dims=[8], distribution_cfg={"class_name": "GaussianDistribution"})
    critic = ValueNormalizedMLPModel(obs, groups, "critic", 1, hidden_dims=[8])
    with torch.no_grad():
        for p in critic.parameters():
            p.zero_()
        critic.value_normalizer.update(torch.tensor([[8.0], [12.0]]))
    storage = RolloutStorage("rl", 2, 1, obs, [3], "cpu")
    algo = GazeSupervisedPPO(actor, critic, storage, gamma=0.9, oracle_loss_coef=0, device="cpu")
    with torch.inference_mode():
        algo.act(obs)
        torch.testing.assert_close(algo.transition.values, torch.full((2, 1), 10.0))
        algo.process_env_step(obs, torch.full((2,), 2.0), torch.ones(2), {"time_outs": torch.tensor([1, 0])})
        algo.compute_returns(obs)
    torch.testing.assert_close(storage.returns[:, :, 0], torch.tensor([[11.0, 2.0]]))
    torch.testing.assert_close(storage.values[:, :, 0], torch.tensor([[10.0, 10.0]]))
    # Both old values and returns are normalized against the same frozen moments.
    predicted = critic(obs)
    torch.testing.assert_close(critic.normalize_values(predicted), critic(obs, normalized_output=True))
    checkpoint = copy.deepcopy(algo.save())
    restored = copy.deepcopy(algo)
    with torch.no_grad():
        restored.critic.value_normalizer.update(torch.full((2, 1), 1000.0))
    restored.load(checkpoint, {"actor": True, "critic": True, "optimizer": True}, strict=True)
    torch.testing.assert_close(restored.critic(obs), predicted)
    assert restored.critic.value_normalizer.count == 6


def test_rnd_predictor_learns_without_changing_target_and_resumes_with_value_normalization():
    """Custom PPO must train its RND predictor, retain its target, and resume both optimizers."""
    from isaaclab_tasks.contrib.active_gaze.value_model import ValueNormalizedMLPModel

    base, obs = _algorithm()
    groups = {"actor": ["policy"], "critic": ["policy"], "rnd_state": ["policy"]}
    critic = ValueNormalizedMLPModel(obs, groups, "critic", 1, hidden_dims=[32])
    algo = GazeSupervisedPPO(
        base.actor,
        critic,
        base.storage,
        oracle_loss_coef=0,
        device="cpu",
        num_learning_epochs=2,
        num_mini_batches=2,
        micro_batch_size=37,
        schedule="fixed",
        rnd_cfg=dict(
            num_states=6,
            obs_groups=groups,
            num_outputs=8,
            predictor_hidden_dims=[32],
            target_hidden_dims=[16],
            learning_rate=3e-3,
            weight=0.01,
            state_normalization=True,
            reward_normalization=True,
        ),
    )
    target = copy.deepcopy(algo.rnd.target.state_dict())
    before = algo.rnd.compute_loss(obs).item()
    losses, stats = _train(algo, obs, 15)
    assert algo.rnd.compute_loss(obs).item() < before * 0.5
    assert losses["rnd"] >= 0 and stats["Value/running_std"] > 0
    for key, value in target.items():
        torch.testing.assert_close(algo.rnd.target.state_dict()[key], value, atol=0, rtol=0)
    assert algo.rnd.optimizer.state
    saved = copy.deepcopy(algo.save())
    _train(algo, obs, 1)
    algo.load(saved, {"actor": True, "critic": True, "optimizer": True, "rnd": True}, strict=True)
    for key, value in saved["rnd_state_dict"].items():
        torch.testing.assert_close(algo.rnd.state_dict()[key], value, atol=0, rtol=0)
    assert algo.rnd.update_counter == saved["rnd_update_counter"]
    assert algo.critic.value_normalizer.count == saved["critic_state_dict"]["value_normalizer.count"]
