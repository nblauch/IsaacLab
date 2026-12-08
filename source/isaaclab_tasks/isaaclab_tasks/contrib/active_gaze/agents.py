# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL agents of the active-gaze tasks: the stock PPO with gaze supervision and a fixed gaze noise."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlRndCfg

from isaaclab_tasks.core.cartpole.agents.rsl_rl_ppo_cfg import CartpoleCameraPPORunnerCfg
from isaaclab_tasks.core.lift.config.kuka_allegro.agents.rsl_rl_ppo_cfg import (
    STATE_CRITIC_CFG,
    STATE_POLICY_CFG,
    KukaAllegroSingleCameraPPORunnerCfg,
)
from isaaclab_tasks.utils import PresetCfg

from .gaze_distribution_cfg import GazeGaussianDistributionCfg
from .gaze_supervised_ppo_cfg import GazeSupervisedPPOCfg


def _gaze_actor(actor):
    distribution = actor.distribution_cfg
    return actor.replace(
        distribution_cfg=GazeGaussianDistributionCfg(
            init_std=distribution.init_std,
            std_type=distribution.std_type,
            std_range=distribution.std_range,
        )
    )


def _gaze_algorithm(algorithm):
    return GazeSupervisedPPOCfg(**{name: value for name, value in vars(algorithm).items() if name != "class_name"})


@configclass
class CartpoleCameraFoviPPORunnerCfg(CartpoleCameraPPORunnerCfg):
    """The stock Cartpole camera PPO with gaze supervision; the actor and critic also see the gaze."""

    experiment_name = "cartpole_camera_fovi"
    obs_groups = {"actor": ["policy", "gaze"], "critic": ["critic", "gaze"]}
    actor = _gaze_actor(CartpoleCameraPPORunnerCfg().actor)
    algorithm = _gaze_algorithm(CartpoleCameraPPORunnerCfg().algorithm)


@configclass
class LiftLanguageMAPActorCfg(RslRlMLPModelCfg):
    """Eight learned queries pool frozen DINO patches and CLIP instruction tokens."""

    class_name = "isaaclab_tasks.contrib.active_gaze.language_models:LiftLanguageMLPActor"
    fusion_width: int = 384
    fusion_heads: int = 4
    fusion_blocks: int = 2
    num_queries: int = 8


@configclass
class KukaAllegroLiftFoviPPORunnerCfg(KukaAllegroSingleCameraPPORunnerCfg):
    """Language-conditioned MAP actor with curiosity and a normalized asymmetric critic."""

    experiment_name = "kuka_clutter_foveated_map"
    max_iterations = 10000
    save_interval = 100
    obs_groups = {
        "actor": ["actor_state", "actor_proprio", "vision", "instruction", "gaze"],
        "critic": ["policy", "proprio", "perception", "gaze"],
        "rnd_state": ["rnd"],
    }
    actor = LiftLanguageMAPActorCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=_gaze_actor(STATE_POLICY_CFG).distribution_cfg.replace(
            std_range=(1.670170079024566e-5, 1.6487212707001282),
        ),
    )
    critic = STATE_CRITIC_CFG.replace(
        class_name="isaaclab_tasks.contrib.active_gaze.value_model:ValueNormalizedMLPModel"
    )
    algorithm = _gaze_algorithm(KukaAllegroSingleCameraPPORunnerCfg().algorithm).replace(
        use_mixed_precision=True,
        entropy_coef=0.0002,
        rnd_cfg=RslRlRndCfg(
            # RSL-RL multiplies this by step_dt: 0.01 per control step at 30 Hz.
            weight=0.3,
            state_normalization=True,
            reward_normalization=True,
            learning_rate=1e-4,
            num_outputs=128,
            predictor_hidden_dims=[256, 256],
            target_hidden_dims=[256],
        ),
    )


@configclass
class KukaAllegroLiftAgentPresets(PresetCfg):
    """Matched training recipes; only the camera sampling and experiment names differ."""

    foveated = KukaAllegroLiftFoviPPORunnerCfg()
    uniform = KukaAllegroLiftFoviPPORunnerCfg(experiment_name="kuka_clutter_uniform_map")
    default = foveated
