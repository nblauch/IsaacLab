# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Language-conditioned Kuka lifting with movable, continuously randomized clutter."""

import json
import math
from dataclasses import asdict
from pathlib import Path

from isaaclab_fovi import mdp as gaze_mdp
from isaaclab_fovi.sensors import FoveatedCameraCfg
from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.managers import (
    CommandTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.core.lift.config.kuka_allegro.camera_cfg import (
    BASE_CAMERA_CFG,
    FINGERTIP_LIST,
    SingleCameraObservationsCfg,
)
from isaaclab_tasks.core.lift.config.kuka_allegro.kuka_allegro_camera_env_cfg import SingleCameraSceneCfg
from isaaclab_tasks.core.lift.config.kuka_allegro.kuka_allegro_env_cfg import (
    KukaAllegroPhysicsCfg,
    KukaAllegroRelJointPosActionCfg,
)
from isaaclab_tasks.core.lift.lift_env_cfg import TABLE_SPAWN_CFG
from isaaclab_tasks.utils import PresetCfg, preset

from .active_gaze_cfg import GazeObservationsCfg, OracleObservationsCfg
from .clutter import mdp
from .clutter.catalog import HOUSEHOLD, validate_scene_count
from .clutter.prepare_assets import asset_path, cache_root
from .clutter.scene import configure_arrays
from .kuka_language_observations import FoviDinoFeatures, LiftInstruction

_TABLE_POSITION = SingleCameraSceneCfg().table.init_state.pos
_TABLE_TOP = _TABLE_POSITION[2] + TABLE_SPAWN_CFG.size[2] / 2
_CAMERA_OFFSET = BASE_CAMERA_CFG.offset.replace(
    pos=(_TABLE_POSITION[0] - TABLE_SPAWN_CFG.size[0] / 2 - 0.0676660458, 0.0, _TABLE_TOP + 0.2811535733),
    rot=(0.3863852460, -0.3863852460, -0.5922047295, 0.5922047295),
    convention="opengl",
)
_CAMERA_SPAWN = sim_utils.PinholeCameraCfg(
    clipping_range=(0.01, 5.0),
    distortion=sim_utils.OpenCvFisheyeDistortionCfg(
        image_size=(1920, 1200),
        fx=712.731686803,
        fy=711.969733755,
        cx=965.703518882,
        cy=579.259500623,
        k1=0.000073869126,
        k2=-0.003871958121,
        k3=0.001958585313,
        k4=-0.000450310583,
        max_fov=math.radians(190.0),
    ),
)


@configclass
class SceneCfg(SingleCameraSceneCfg):
    object = None
    base_camera: FoveatedCameraCfg = FoveatedCameraCfg(
        prim_path=BASE_CAMERA_CFG.prim_path,
        offset=_CAMERA_OFFSET,
        spawn=_CAMERA_SPAWN,
        renderer_cfg=BASE_CAMERA_CFG.renderer_cfg,
        data_types=["rgb"],
        foveated_res=128,
        cmf_a_deg=10.0,
        mask_to_sensor_fov=True,
    )


@configclass
class ActionsCfg(KukaAllegroRelJointPosActionCfg):
    gaze = gaze_mdp.GazeActionCfg(asset_name="base_camera")


@configclass
class ClutterCommandCfg(CommandTermCfg):
    class_type = mdp.ClutterCommand
    resampling_time_range = (1.0e9, 1.0e9)
    object_names: tuple[str, ...] = ()
    contact_sensor_names: tuple[str, ...] = ()
    reach_radius: float = 0.85


@configclass
class CommandsCfg:
    clutter: ClutterCommandCfg = ClutterCommandCfg()
    object_pose = base_mdp.UniformPoseCommandCfg(
        class_type=mdp.GoalCommand,
        asset_name="robot",
        body_name="palm_link",
        resampling_time_range=(4.0, 6.0),
        debug_vis=False,
        ranges=base_mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(-0.7, -0.3),
            pos_y=(-0.25, 0.25),
            pos_z=(0.55, 0.95),
            roll=(-3.14, 3.14),
            pitch=(-3.14, 3.14),
            yaw=(0.0, 0.0),
        ),
    )


@configclass
class ObservationsCfg:
    @configclass
    class ActorStateCfg(ObservationGroupCfg):
        actions = ObservationTermCfg(func=mdp.actor_state)
        history_length = 5

    @configclass
    class ActorProprioCfg(SingleCameraObservationsCfg.ProprioObsCfg):
        contact = None

    @configclass
    class VisionCfg(ObservationGroupCfg):
        visual = ObservationTermCfg(func=FoviDinoFeatures)

    @configclass
    class InstructionCfg(ObservationGroupCfg):
        language = ObservationTermCfg(func=LiftInstruction)

    @configclass
    class CriticCfg(ObservationGroupCfg):
        objects = ObservationTermCfg(func=mdp.critic_state)
        history_length = 5

    @configclass
    class RndCfg(ObservationGroupCfg):
        state = ObservationTermCfg(func=mdp.rnd_state)

    actor_state: ActorStateCfg = ActorStateCfg()
    actor_proprio: ActorProprioCfg = ActorProprioCfg()
    vision: VisionCfg = VisionCfg()
    instruction: InstructionCfg = InstructionCfg()
    gaze: GazeObservationsCfg = GazeObservationsCfg()
    oracle: OracleObservationsCfg = OracleObservationsCfg(
        labels=ObservationTermCfg(func=gaze_mdp.gaze_teacher_labels, params={"target_w": mdp.target_position})
    )
    policy: ActorStateCfg = ActorStateCfg()
    proprio: ActorProprioCfg = ActorProprioCfg()
    perception: CriticCfg = CriticCfg()
    rnd: RndCfg = RndCfg()


@configclass
class EventsCfg:
    robot_reset = EventTermCfg(
        func=mdp.reset_robot, mode="reset", params={"position_range": (-0.02, 0.02), "velocity_range": (0.0, 0.0)}
    )


@configclass
class RewardsCfg:
    fingers_to_object = RewardTermCfg(func=mdp.reach_reward, weight=0.05)
    good_finger_contact = RewardTermCfg(func=mdp.grasp_reward, weight=1.0)
    contact_count = RewardTermCfg(func=mdp.contact_count, weight=0.1)
    position_tracking = RewardTermCfg(func=mdp.position_reward, weight=5.0)
    success = RewardTermCfg(func=mdp.success_reward, weight=10.0)
    action_l2 = RewardTermCfg(func=mdp.motor_action_penalty, weight=0.0)
    # RewardManager scales by the 1/30 s control step: -1500 yields -50 per abnormal reset.
    early_termination = RewardTermCfg(
        func=base_mdp.is_terminated_term, weight=-1500.0, params={"term_keys": ["abnormal_robot"]}
    )


@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=base_mdp.time_out, time_out=True)
    object_out_of_bound = TerminationTermCfg(func=mdp.target_out_of_bounds)
    abnormal_robot = TerminationTermCfg(func=base_mdp.joint_vel_out_of_limit)


@configclass
class KukaAllegroLiftFoviEnvCfg(ManagerBasedRLEnvCfg):
    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=3)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    num_clutter: int = 5
    """Distractors in addition to the episode's randomly selected target."""
    asset_cache: str | None = None
    """Portable assets prepared by active_gaze.clutter.prepare_assets."""
    robot_gravity_compensation: float = 1.0
    """Native MuJoCo robot-body gravity compensation: zero disables it, one fully compensates."""

    def __post_init__(self):
        # Keep native MuJoCo gravity compensation explicit and configurable per run.
        self.scene.robot.spawn.rigid_props = [
            self.scene.robot.spawn.rigid_props,
            MujocoRigidBodyCfg(gravcomp=self.robot_gravity_compensation),
        ]
        self.decimation = 4
        self.episode_length_s = 12.0
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation
        self.sim.physics = KukaAllegroPhysicsCfg()
        # Each movable household asset has sixteen convex pieces. The single-box
        # task's constraint capacity overflows even while this clutter settles.
        newton = self.sim.physics.newton_mjwarp
        newton.solver_cfg.nconmax = 1024
        newton.solver_cfg.njmax = 4096
        newton.collision_cfg.broad_phase = "sap"
        self.sim.physics = preset(default=newton, newton_mjwarp=newton)
        renderer = self.scene.base_camera.renderer_cfg.newton_warp
        self.scene.base_camera.renderer_cfg = preset(default=renderer, newton_warp=renderer)
        self.sim.visualizer_cfgs = VisualizerCfg(eye=(-2.25, 0.0, 0.75), lookat=(0.0, 0.0, 0.45))
        for group in (self.observations.actor_proprio, self.observations.proprio):
            group.hand_tips_state_b.params["body_asset_cfg"] = SceneEntityCfg("robot", body_names=FINGERTIP_LIST)
        self.configure_objects()

    def configure_objects(self):
        validate_scene_count(self.num_clutter + 1, HOUSEHOLD)
        for name in self.commands.clutter.object_names:
            delattr(self.scene, name)
        configure_arrays(self, HOUSEHOLD, Path(self.asset_cache or cache_root()).expanduser().resolve())
        names = self.commands.clutter.object_names
        sensors = []
        for link in FINGERTIP_LIST:
            name = f"{link}_object_s"
            sensor = getattr(self.scene, name)
            sensor.filter_prim_paths_expr = [f"{{ENV_REGEX_NS}}/Objects/{name}" for name in names]
            sensors.append(name)
        self.commands.clutter.contact_sensor_names = tuple(sensors)


class KukaAllegroLiftFoviEnv(ManagerBasedRLEnv):
    """Resolve scene object counts after CLI overrides and before scene construction."""

    def __init__(self, cfg, **kwargs):
        for props in cfg.scene.robot.spawn.rigid_props:
            if isinstance(props, MujocoRigidBodyCfg):
                props.gravcomp = cfg.robot_gravity_compensation
        cfg.configure_objects()
        root = Path(cfg.asset_cache or cache_root()).expanduser().resolve()
        for index, obj in enumerate(HOUSEHOLD):
            path = asset_path(root, "household", index, "convex")
            try:
                identity = json.loads((path.parent / "manifest.json").read_text())["identity"]["object"]
            except (OSError, ValueError, KeyError):
                identity = None
            if not path.is_file() or identity != asdict(obj):
                raise FileNotFoundError(
                    f"Missing or mismatched prepared clutter asset for {obj.name}: {path}. Run python -m "
                    "isaaclab_tasks.contrib.active_gaze.clutter.prepare_assets --object_preset household "
                    f"--output {root} before launching this task."
                )
        super().__init__(cfg=cfg, **kwargs)


@configclass
class KukaAllegroLiftUniformEnvCfg(KukaAllegroLiftFoviEnvCfg):
    """Uniform angular sampling with the same optics, model and task as foveated vision."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.base_camera.cmf_a_deg = 1000.0


@configclass
class KukaAllegroLiftPresets(PresetCfg):
    """Complete camera/task presets selected by ``presets=foveated`` or ``presets=uniform``."""

    foveated = KukaAllegroLiftFoviEnvCfg()
    uniform = KukaAllegroLiftUniformEnvCfg()
    default = foveated
