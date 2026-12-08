# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Independent polygon checks of continuous clutter reset placements."""

import itertools

import numpy as np
import pytest
import torch
from shapely import affinity
from shapely.geometry import box

from isaaclab_tasks.contrib.active_gaze.clutter.placement import sample_layouts

pytestmark = pytest.mark.kitless


def test_continuous_placements_are_on_table_separated_and_clear_of_robot():
    """Rotated footprints must fit, avoid robot bounds and explore beyond two slots."""
    torch.manual_seed(783)
    sizes = torch.tensor(
        [
            [0.22, 0.16, 0.07],
            [0.06, 0.04, 0.02],
            [0.12, 0.08, 0.05],
            [0.08, 0.19, 0.08],
            [0.07, 0.07, 0.16],
            [0.15, 0.13, 0.09],
        ]
    )
    extents = sizes.repeat(128, 1, 1)
    # An obstacle intersecting object heights and an overhead link that must not
    # exclude otherwise valid placements beneath it.
    obstacles = torch.tensor(
        [[[[-0.4, -0.12, 0.2], [-0.15, 0.12, 0.5]], [[-0.95, -0.75, 1.1], [-0.15, 0.75, 1.2]]]]
    ).repeat(128, 1, 1, 1)
    positions, yaw = sample_layouts(extents, (-0.55, 0, 0.235), (0.8, 1.5, 0.04), obstacles=obstacles)
    table = box(-0.93, -0.73, -0.17, 0.73)
    robot = box(-0.4, -0.12, -0.15, 0.12)
    for centers, angles in zip(positions.numpy(), yaw.numpy(), strict=True):
        footprints = []
        for size, center, angle in zip(sizes.numpy(), centers, angles, strict=True):
            polygon = box(-size[0] / 2, -size[1] / 2, size[0] / 2, size[1] / 2)
            polygon = affinity.rotate(polygon, angle, origin=(0, 0), use_radians=True)
            polygon = affinity.translate(polygon, *center)
            assert table.buffer(1e-6).covers(polygon)
            assert np.linalg.norm(center) <= 0.850001
            assert polygon.distance(robot) >= 0.015 - 1e-6
            footprints.append(polygon)
        for a, b in itertools.combinations(footprints, 2):
            assert a.distance(b) >= 0.015 - 1e-6
    assert positions[..., 0].amin() < -0.75
    assert positions[..., 0].amax() > -0.3
    assert positions[..., 1].amin() < -0.6
    assert positions[..., 1].amax() > 0.6
    assert torch.unique(positions.reshape(-1, 2), dim=0).shape[0] == positions.numel() // 2


def test_impossible_layout_raises_instead_of_returning_overlaps():
    with pytest.raises(RuntimeError, match="Could not place clutter"):
        sample_layouts(torch.ones(1, 2, 3), (-0.55, 0, 0.235), (0.8, 1.5, 0.04))
