# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Continuous tabletop sampling with footprint, workspace and separation checks."""

import math

import torch


def sample_layouts(extents, table_center, table_size, *, reach_radius=0.85, gap=0.015, margin=0.02, obstacles=None):
    """Sample fresh upright poses, never a finite set of saved placements.

    The workspace is the table intersected with the configured horizontal reach disk
    around the robot base. Rotated bounding rectangles remain on the table and do not
    intersect. Larger objects are placed first to avoid biasing their feasible area.
    Optional robot collision bounds have shape (environments, bodies, min/max, xyz)
    in the environment frame. Their bounding boxes are conservatively excluded.
    """
    count, objects, _ = extents.shape
    device = extents.device
    half = extents[..., :2] / 2
    order = half.prod(-1).argsort(dim=-1, descending=True)
    rows = torch.arange(count, device=device)
    positions = torch.zeros(count, objects, 2, device=device)
    axes = torch.zeros(count, objects, 2, 2, device=device)
    angles = torch.zeros(count, objects, device=device)
    placed = torch.zeros(count, objects, dtype=torch.bool, device=device)
    center = torch.as_tensor(table_center[:2], device=device)
    table_half = torch.as_tensor(table_size[:2], device=device) / 2
    for rank in range(objects):
        index = order[:, rank]
        selected_half = half[rows, index]
        pending = torch.ones(count, dtype=torch.bool, device=device)
        for _ in range(32):
            ids = pending.nonzero().flatten()
            if not len(ids):
                break
            yaw = torch.rand(len(ids), 64, device=device) * (2 * math.pi) - math.pi
            c, s = yaw.cos(), yaw.sin()
            basis = torch.stack((torch.stack((c, s), -1), torch.stack((-s, c), -1)), -2)
            limits = table_half - (basis.abs() * selected_half[ids, None, :, None]).sum(-2) - margin
            xy = (torch.rand(len(ids), 64, 2, device=device) * 2 - 1) * limits.clamp_min(0) + center
            valid = (limits > 0).all(-1) & (xy.square().sum(-1) <= reach_radius**2)
            if obstacles is not None:
                footprint = table_half - limits - margin
                low, high = obstacles[ids, :, 0], obstacles[ids, :, 1]
                xy_clear = (
                    (xy[:, :, None] - footprint[:, :, None] >= high[:, None, :, :2] + gap)
                    | (xy[:, :, None] + footprint[:, :, None] <= low[:, None, :, :2] - gap)
                ).any(-1)
                bottom = table_center[2] + table_size[2] / 2 + 0.003
                top = bottom + extents[ids, index[ids], 2]
                z_clear = (bottom >= high[..., 2] + gap) | (top[:, None] <= low[..., 2] - gap)
                valid &= (xy_clear | z_clear[:, None]).all(-1)
            delta = xy[:, :, None] - positions[ids, None]
            dot = torch.einsum("ncik,nmjk->ncmij", basis, axes[ids]).abs()
            on_candidate = torch.einsum("ncmk,ncik->ncmi", delta, basis).abs()
            on_previous = torch.einsum("ncmk,nmjk->ncmj", delta, axes[ids]).abs()
            separated = (
                on_candidate >= selected_half[ids, None, None] + torch.einsum("ncmij,nmj->ncmi", dot, half[ids]) + gap
            ).any(-1) | (
                on_previous >= half[ids, None] + torch.einsum("ncmij,ni->ncmj", dot, selected_half[ids]) + gap
            ).any(-1)
            valid &= (separated | ~placed[ids, None]).all(-1)
            choice = valid.int().argmax(-1)
            accepted = valid.any(-1)
            chosen_rows, candidates = ids[accepted], choice[accepted]
            selected = index[chosen_rows]
            positions[chosen_rows, selected] = xy[accepted, candidates]
            axes[chosen_rows, selected] = basis[accepted, candidates]
            angles[chosen_rows, selected] = yaw[accepted, candidates]
            placed[chosen_rows, selected] = True
            pending[chosen_rows] = False
        if pending.any():
            raise RuntimeError("Could not place clutter without overlap inside the configured tabletop workspace.")
    return positions, angles
