# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stable, dependency-free object catalogs and language for standalone clutter tasks."""

from dataclasses import dataclass

PRESETS = ("primitives", "household")


@dataclass(frozen=True)
class Object:
    """One dataset identity, with procedural geometry or an upstream Isaac USD path.

    Household assets retain their native dimensions and authored transforms.
    ``size`` defines procedural primitive dimensions in metres only.
    """

    name: str
    shape: str
    size: float | None = None
    usd_path: str | None = None

    @property
    def instruction(self) -> str:
        return f"Lift the {self.name}."

    @property
    def dimensions(self) -> tuple[float, float, float]:
        if self.size is None:
            raise ValueError("Household dimensions come from the native USD geometry")
        if self.shape == "rectangular block":
            return (self.size / 2, self.size * 0.75, self.size)
        if self.shape == "capsule":
            return (self.size / 2, self.size / 2, self.size)
        return (self.size,) * 3


SIZES = (("small", 0.04), ("medium", 0.06), ("large", 0.08))
PRIMITIVES = tuple(
    Object(f"{name} {shape}", shape, size)
    for name, size in SIZES
    for shape in ("cube", "sphere", "cylinder", "rectangular block", "capsule", "cone")
)
# Documentation-scene identities except the oversized cracker box.
HOUSEHOLD = tuple(
    Object(name, "usd", usd_path=f"Props/YCB/Axis_Aligned/{asset}.usd")
    for name, asset in (
        ("sugar box", "004_sugar_box"),
        ("mustard bottle", "006_mustard_bottle"),
        ("banana", "011_banana"),
        ("mug", "025_mug"),
        ("bowl", "024_bowl"),
        ("power drill", "035_power_drill"),
        ("foam brick", "061_foam_brick"),
        ("pitcher", "019_pitcher_base"),
        ("tuna can", "007_tuna_fish_can"),
        ("coffee can", "002_master_chef_can"),
        ("soup can", "005_tomato_soup_can"),
        ("cleanser bottle", "021_bleach_cleanser"),
        ("marker", "040_large_marker"),
        ("pudding box", "008_pudding_box"),
        ("large clamp", "051_large_clamp"),
    )
) + (Object("toy truck", "usd", usd_path="IsaacLab/Objects/ToyTruck/toy_truck.usd"),)


def get_catalog(preset: str = "primitives", max_num_objects: int | None = None) -> tuple[Object, ...]:
    """Select a stable prefix of identities, independently of the scene's object count."""
    if preset not in PRESETS:
        raise ValueError(f"object_preset must be one of {PRESETS}")
    catalog = PRIMITIVES if preset == "primitives" else HOUSEHOLD
    if max_num_objects is not None:
        if isinstance(max_num_objects, bool) or not isinstance(max_num_objects, int) or max_num_objects < 1:
            raise ValueError("max_num_objects must be a positive integer or None (all identities)")
        catalog = catalog[:max_num_objects]
    return catalog


def validate_scene_count(num_objects: int, catalog: tuple[Object, ...]) -> None:
    if (
        isinstance(num_objects, bool)
        or not isinstance(num_objects, int)
        or not 1 <= num_objects <= min(9, len(catalog))
    ):
        raise ValueError("num_objects must be between 1 and min(9, the selected dataset size)")


INSTRUCTIONS = tuple(obj.instruction for obj in HOUSEHOLD)
