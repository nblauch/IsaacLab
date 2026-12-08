# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Target-aware clutter state, observations and motor-task rewards."""

import itertools

import torch

from isaaclab.envs.mdp.commands.pose_command import UniformPoseCommand
from isaaclab.managers import CommandTerm, ManagerTermBase
from isaaclab.utils.math import combine_frame_transforms, quat_apply, sample_uniform

from isaaclab_tasks.core.lift.mdp.rewards import _ProgressReward
from isaaclab_tasks.core.lift.mdp.utils import collect_body_collision_meshes

from .placement import sample_layouts
from .scene import scene_identities


class reset_robot(ManagerTermBase):
    """Reset Kuka and Allegro joints near their default open-hand posture."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.joint_ids, _ = self.robot.find_joints([".*"])

    def __call__(self, env, env_ids, position_range, velocity_range):
        pos = self.robot.data.default_joint_pos.torch[env_ids].clone()
        vel = self.robot.data.default_joint_vel.torch[env_ids].clone()
        shape = (pos.shape[0], len(self.joint_ids))
        pos[:, self.joint_ids] += sample_uniform(*position_range, shape, pos.device)
        vel[:, self.joint_ids] += sample_uniform(*velocity_range, shape, vel.device)
        limits = self.robot.data.soft_joint_pos_limits.torch[env_ids]
        pos.clamp_(limits[..., 0], limits[..., 1])
        speed = self.robot.data.soft_joint_vel_limits.torch[env_ids]
        vel.clamp_(-speed, speed)
        self.robot.write_joint_position_to_sim_index(position=pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=vel, env_ids=env_ids)


class ClutterCommand(CommandTerm):
    """Own the reset-selected target, instruction, object layout and success state."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.objects = [env.scene[name] for name in cfg.object_names]
        identities, extents, _ = scene_identities(env, cfg.object_names)
        self.catalog_ids = torch.tensor(identities, device=self.device)
        self.extents = torch.tensor(extents, device=self.device)
        self.table_position = torch.tensor(env.cfg.scene.table.init_state.pos, device=self.device)
        self.table_top = env.cfg.scene.table.init_state.pos[2] + env.cfg.scene.table.spawn.size[2] / 2
        self.half_heights = self.extents[..., 2] / 2
        self.rows = torch.arange(self.num_envs, device=self.device)
        self.target = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.initial_positions = torch.zeros(self.num_envs, len(self.objects), 3, device=self.device)
        self.succeeded = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.metrics["success"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["target_height"] = torch.zeros(self.num_envs, device=self.device)
        self.robot = env.scene["robot"]
        self.reach_ids, _ = self.robot.find_bodies(["palm_link", ".*_tip"])
        self.sensor_names = cfg.contact_sensor_names
        meshes, _ = collect_body_collision_meshes(self.robot, ".*")
        self.collision_body_ids = list(meshes)
        self.collision_corners = torch.tensor(
            [list(itertools.product(*zip(*mesh.bounds))) for mesh in meshes.values()],
            device=self.device,
            dtype=torch.float32,
        )

    @property
    def reach_points(self):
        return self.robot.data.body_pos_w.torch[:, self.reach_ids]

    @property
    def command(self):
        return self.catalog_ids[self.rows, self.target, None]

    @property
    def positions(self):
        return torch.stack([obj.data.root_pos_w.torch for obj in self.objects], dim=1)

    @property
    def target_position(self):
        return self.positions[self.rows, self.target]

    @property
    def lift_height(self):
        return self.target_position[:, 2] - self.initial_positions[self.rows, self.target, 2]

    def contacts(self, threshold=0.01):
        """Return four fingertip contact flags for the selected object only."""
        touched = []
        for name in self.sensor_names:
            forces = self._env.scene[name].data.normal_force_matrix_w.torch[:, 0]
            touched.append(forces[self.rows, self.target].norm(dim=-1) > threshold)
        touched = torch.stack(touched, dim=-1)
        return touched

    def contact(self, threshold=0.01):
        touched = self.contacts(threshold)
        return touched[:, 3] & touched[:, :3].any(-1)

    def _resample_command(self, env_ids):
        ids = self.rows[env_ids]
        count, objects = len(ids), len(self.objects)
        corners = self.collision_corners[None].expand(count, -1, -1, -1)
        body_pos = self.robot.data.body_pos_w.torch[ids][:, self.collision_body_ids]
        body_rot = self.robot.data.body_quat_w.torch[ids][:, self.collision_body_ids]
        corners = quat_apply(body_rot[:, :, None].expand(-1, -1, 8, -1), corners) + body_pos[:, :, None]
        corners -= self._env.scene.env_origins[ids, None, None]
        obstacles = torch.stack((corners.amin(-2), corners.amax(-2)), dim=-2)
        positions = torch.zeros(count, objects, 3, device=self.device)
        positions[..., :2], yaw = sample_layouts(
            self.extents[ids],
            self.table_position,
            self._env.cfg.scene.table.spawn.size,
            reach_radius=self.cfg.reach_radius,
            obstacles=obstacles,
        )
        positions += self._env.scene.env_origins[ids, None, :]
        positions[..., 2] = self._env.scene.env_origins[ids, None, 2] + self.table_top + 0.003 + self.half_heights[ids]
        for index, obj in enumerate(self.objects):
            state = obj.data.default_root_state.torch[ids].clone()
            state[:, :3] = positions[:, index]
            state[:, 3:7] = 0
            state[:, 5], state[:, 6] = torch.sin(yaw[:, index] / 2), torch.cos(yaw[:, index] / 2)
            state[:, 7:] = 0
            obj.write_root_pose_to_sim_index(root_pose=state[:, :7], env_ids=ids)
            obj.write_root_velocity_to_sim_index(root_velocity=state[:, 7:], env_ids=ids)
        self.initial_positions[ids] = positions
        self.target[ids] = torch.randint(objects, (count,), device=self.device)
        self.succeeded[ids] = False

    def _update_metrics(self):
        self.metrics["target_height"].copy_(self.lift_height)
        self.metrics["success"].copy_(self.succeeded.float())

    def _update_command(self):
        pass


def command(env) -> ClutterCommand:
    return env.command_manager.get_term("clutter")


def actor_state(env):
    """Commanded destination and action history; no observed target pose."""
    return torch.cat((env.command_manager.get_command("object_pose"), env.action_manager.action), dim=-1)


def critic_state(env):
    """Privileged object poses, velocities, target indicator and lift progress."""
    task = command(env)
    states = torch.stack([obj.data.root_state_w.torch for obj in task.objects], dim=1).clone()
    states[:, :, :3] -= env.scene.env_origins[:, None]
    target = torch.nn.functional.one_hot(task.target, len(task.objects))
    return torch.cat((states.flatten(1), task.extents.flatten(1), target, task.lift_height[:, None]), dim=-1)


def rnd_state(env):
    """State-only curiosity inputs, independent of camera motion and excluded from the actor."""
    task = command(env)
    hand_to_target = task.reach_points - task.target_position[:, None]
    goal = env.command_manager.get_command("object_pose")[:, :3]
    return torch.cat((critic_state(env), goal, hand_to_target.flatten(1)), dim=-1)


class GoalCommand(UniformPoseCommand):
    """The stock goal distribution, measured against the reset-selected object."""

    def _update_metrics(self):
        self.metrics["position_error"].copy_(goal_error(self._env))
        self.metrics["orientation_error"].zero_()


def goal_error(env):
    task = command(env)
    goal = env.command_manager.get_command("object_pose")
    position, _ = combine_frame_transforms(
        task.robot.data.root_pos_w.torch, task.robot.data.root_quat_w.torch, goal[:, :3]
    )
    return (task.target_position - position).norm(dim=-1)


def reach_reward(env):
    task = command(env)
    distance = (task.reach_points - task.target_position[:, None]).norm(dim=-1).max(-1).values
    return (1 - torch.tanh(distance / 0.4)) * task.contact(1.0).float().clamp_min(0.1)


def grasp_reward(env):
    return command(env).contact().float()


def contact_count(env):
    return command(env).contacts().float().mean(-1)


class position_reward(_ProgressReward):
    """Preserve the base task's contact-gated 2.5 mm progress increments."""

    def __call__(self, env):
        return self._progress(
            goal_error(env), command(env).contact(0.1), 0.0025, env.command_manager.get_command("object_pose")
        )


def success_reward(env):
    task = command(env)
    distance = goal_error(env)
    contact = task.contact()
    task.succeeded |= (distance < 0.05) & contact
    # Reset/logging precedes command.compute(), including on a successful final
    # step, so publish the sticky outcome as soon as the reward observes it.
    task.metrics["success"].copy_(task.succeeded.float())
    return (1 - torch.tanh(distance / 0.05)).square() * contact.float()


def motor_action_penalty(env):
    return env.action_manager.get_term("action").raw_actions.square().sum(-1)


def target_out_of_bounds(env):
    p = command(env).target_position - env.scene.env_origins
    return (
        (p[:, 0] < -1.5)
        | (p[:, 0] > 0.5)
        | (p[:, 1].abs() > 2.0)
        | (p[:, 2] < env.cfg.scene.table.init_state.pos[2])
        | (p[:, 2] > 2.0)
    )


def target_position(env):
    """Return the instructed object's world position for the shared gaze teacher."""
    return command(env).target_position
