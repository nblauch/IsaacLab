# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Language/vision attention semantics and exported policy inference."""

import pytest
import torch
from tensordict import TensorDict

from isaaclab_tasks.contrib.active_gaze.language_fusion import LanguageVisionFusion

pytestmark = pytest.mark.kitless


def test_map_uses_language_and_spatial_tokens_but_ignores_padding():
    """Words and ordered patches affect pooling; padding and other queries cannot affect a query."""
    torch.manual_seed(7)
    fusion = LanguageVisionFusion(
        6,
        8,
        4,
        3,
        width=16,
        heads=4,
        blocks=2,
        num_queries=8,
    )
    vision = torch.randn(2, 4, 6).bfloat16()
    text = torch.randn(2, 3, 8).bfloat16()
    padding = torch.tensor([[False, False, True], [False, False, True]])
    expected = fusion(vision, text, padding)
    assert expected.shape == (2, 8 * 16)
    # Identically initialized queries would collapse to duplicate pooled features.
    queries = expected.reshape(2, 8, 16)
    assert all(not torch.allclose(queries[:, 0], queries[:, index]) for index in range(1, 8))
    changed = text.clone()
    changed[:, -1] = 100
    torch.testing.assert_close(fusion(vision, changed, padding), expected)
    changed[:, 0] = 10
    assert not torch.allclose(fusion(vision, changed, padding), expected)
    assert not torch.allclose(fusion(vision.flip(1), text, padding), expected)
    expected.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in fusion.parameters())
    assert vision.dtype == text.dtype == torch.bfloat16
    # Queries must not become keys or update the context seen by other queries.
    with torch.no_grad():
        fusion.cls[:, 0] += torch.randn_like(fusion.cls[:, 0])
        changed = fusion(vision, text, padding).reshape(2, 8, 16)
    torch.testing.assert_close(changed[:, 1:], queries[:, 1:])
    assert not torch.allclose(changed[:, 0], queries[:, 0])


def test_map_exports_preserve_actions_and_reject_changed_vocabulary(monkeypatch, tmp_path):
    """Standard playback exports must include attention, language lookup and learned normalization."""
    from isaaclab_tasks.contrib.active_gaze import language_models

    torch.manual_seed(17)
    features = torch.randn(2, 3, 512).bfloat16()
    padding = torch.tensor([[False, False, True], [False, False, False]])
    monkeypatch.setattr(language_models, "instruction_tokens", lambda instructions: (features, padding))
    obs = TensorDict(
        {
            "actor_state": torch.randn(2, 3),
            "actor_proprio": torch.randn(2, 2),
            "gaze": torch.randn(2, 4),
            "vision": torch.randn(2, 64 * 384).bfloat16(),
            "instruction": torch.tensor([[1], [0]]),
        },
        [2],
    )
    kwargs = dict(instructions=("first", "second"), hidden_dims=[16], fusion_width=16, obs_normalization=True)
    actor = language_models.LiftLanguageMLPActor(obs, {"actor": list(obs.keys())}, "actor", 25, **kwargs).eval()
    actor.update_normalization(obs)
    inputs = (
        torch.cat([obs[key] for key in ("actor_state", "actor_proprio", "gaze")], -1),
        obs["vision"].reshape(2, 64, 384).float(),
        obs["instruction"],
    )
    with torch.no_grad():
        expected = actor(obs)
        scripted = torch.jit.script(actor.as_jit())
        scripted.save(str(tmp_path / "policy.pt"))
        loaded = torch.jit.load(str(tmp_path / "policy.pt"))
        torch.testing.assert_close(loaded(*inputs), expected)
        loaded.reset()
        exported = actor.as_onnx().eval()
        torch.onnx.export(
            exported,
            exported.get_dummy_inputs(),
            tmp_path / "policy.onnx",
            opset_version=18,
            input_names=exported.input_names,
            output_names=exported.output_names,
        )
    from onnx.reference import ReferenceEvaluator

    session = ReferenceEvaluator(str(tmp_path / "policy.onnx"))
    actual = session.run(
        None, {name: value[:1].numpy() for name, value in zip(exported.input_names, inputs, strict=True)}
    )[0]
    torch.testing.assert_close(torch.from_numpy(actual), expected[:1], rtol=1e-4, atol=1e-5)
    other = language_models.LiftLanguageMLPActor(
        obs, {"actor": list(obs.keys())}, "actor", 25, **{**kwargs, "instructions": ("second", "first")}
    )
    with pytest.raises(RuntimeError, match="vocabulary"):
        other.load_state_dict(actor.state_dict())
    assert obs["vision"].dtype == torch.bfloat16


def test_matched_presets_resolve_complete_training_and_playback_recipes(monkeypatch):
    """The public CLI must select matching optics/agents without hidden reward or controller overrides."""
    import sys

    pytest.importorskip("isaaclab_fovi")
    pytest.importorskip("fovi")
    from isaaclab.utils import to_dict

    from isaaclab_tasks.utils import resolve_task_config

    configs = {}
    for name in ("foveated", "uniform"):
        for play in (False, True):
            monkeypatch.setattr(sys, "argv", ["test", f"presets={name}"])
            env, agent = resolve_task_config(
                "IsaacContrib-Lift-KukaAllegro-Camera-Fovi", "rsl_rl_cfg_entry_point", play_mode=play
            )
            assert env.robot_gravity_compensation == 1
            assert env.rewards.action_l2.weight == 0
            assert env.rewards.early_termination.weight * env.decimation * env.sim.dt == -50
            assert env.scene.base_camera.cmf_a_deg == (10 if name == "foveated" else 1000)
            assert agent.num_steps_per_env == 32 and agent.max_iterations == 10000
            assert agent.algorithm.entropy_coef == 0.0002 and agent.algorithm.rnd_cfg.weight == 0.3
            assert agent.actor.distribution_cfg.std_range[1] == pytest.approx(1.6487212707)
            assert agent.algorithm.use_mixed_precision
            configs[name, play] = (to_dict(env), to_dict(agent))
        # Standard play mode reduces world count and disables observation noise.
        play_env, play_agent = configs[name, True]
        train_env, train_agent = configs[name, False]
        assert play_env["scene"]["num_envs"] == 50
        play_env["scene"]["num_envs"] = train_env["scene"]["num_envs"]
        for group in ("actor_proprio", "proprio"):
            assert not play_env["observations"][group]["enable_corruption"]
            play_env["observations"][group]["enable_corruption"] = train_env["observations"][group]["enable_corruption"]
        assert (play_env, play_agent) == (train_env, train_agent)
    # Apart from optics and the log destination, every resolved setting must match.
    uniform_env, uniform_agent = configs["uniform", False]
    foveated_env, foveated_agent = configs["foveated", False]
    uniform_env["scene"]["base_camera"]["cmf_a_deg"] = 10
    uniform_agent["experiment_name"] = foveated_agent["experiment_name"]
    assert (uniform_env, uniform_agent) == (foveated_env, foveated_agent)
