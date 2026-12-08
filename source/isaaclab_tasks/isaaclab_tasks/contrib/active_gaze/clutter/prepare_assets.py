# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Prepare portable convex/SDF clutter assets once, before simulator startup."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

from filelock import FileLock

from .catalog import PRESETS, get_catalog

CONTACT_MODES = ("convex", "sdf")
HULL_COUNT = 16
SDF_RESOLUTION = 64
RECIPE_FILES = ("prepare_assets.py", "mesh_assets.py", "objects.py", "mass_properties.py")


def cache_root() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "isaaclab/fovi-clutter-assets"


def asset_path(root, preset, index, contact_mode):
    return Path(root) / preset / f"{index:02}" / f"{contact_mode}.usdc"


def asset_identity(obj):
    """Invalidate prepared geometry when its recipe or upstream identity changes."""
    recipe = hashlib.sha256()
    for name in RECIPE_FILES:
        recipe.update(Path(__file__).with_name(name).read_bytes())
    return {"object": asdict(obj), "recipe": recipe.hexdigest()}


def cached_asset_matches(directory, identity):
    """Verify portable bundles without writing locks into read-only input datasets."""
    try:
        metadata = json.loads((directory / "manifest.json").read_text())
        if metadata["identity"] != identity or not {f"{m}.usdc" for m in CONTACT_MODES} <= metadata["files"].keys():
            return False
        for name, expected in metadata["files"].items():
            with (directory / name).open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                    return False
        return True
    except (OSError, ValueError, KeyError):
        return False


def validate_asset(path, mode):
    """Check scale, collider count and portability both standalone and referenced."""
    import numpy as np

    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(path))
    if not stage or stage.GetDefaultPrim().GetPath() != "/Object":
        raise ValueError(f"Invalid prepared asset: {path}")
    colliders = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    if len(colliders) != (HULL_COUNT if mode == "convex" else 1):
        raise ValueError(f"Unexpected collider layout: {path}")
    visuals = stage.GetPrimAtPath("/Object/Visual")
    bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(visuals)
    extent = np.array(bound.ComputeAlignedRange().GetSize())
    if not np.isfinite(extent).all() or (extent <= 0).any():
        raise ValueError(f"Invalid asset bounds: {path}")
    parent = Usd.Stage.CreateInMemory()
    parent.DefinePrim("/Reference").GetReferences().AddReference(str(path))
    if not parent.GetPrimAtPath("/Reference/Visual/mesh_00"):
        raise ValueError(f"Asset cannot be referenced: {path}")


def write_asset(path, mode, parts, hulls, identity, properties):
    import numpy as np
    import trimesh
    from isaaclab_newton.sim.schemas import NewtonSDFCollisionCfg
    from isaaclab_ov.sim.schemas import PhysxCollisionCfg, PhysxConvexHullCfg, PhysxRigidBodyCfg
    from PIL import Image

    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    import isaaclab.sim as sim

    from .mesh_assets import author_mesh, combine, material, srgb_to_linear

    source = combine(parts)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Object").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root).CreateRigidBodyEnabledAttr(True)
    extents = np.ptp(source["vertices"], axis=0)
    root.CreateAttribute("isaaceye:halfHeight", Sdf.ValueTypeNames.Float).Set(float(extents[2] / 2))
    from .mass_properties import author_properties

    author_properties(root, properties)
    physmat = UsdShade.Material.Define(stage, "/Object/PhysicsMaterial")
    props = UsdPhysics.MaterialAPI.Apply(physmat.GetPrim())
    props.CreateStaticFrictionAttr(1.0)
    props.CreateDynamicFrictionAttr(0.8)
    geometry = hulls if mode == "convex" else [trimesh.Trimesh(source["vertices"], source["faces"], process=True)]
    for index, hull in enumerate(geometry):
        mesh = author_mesh(stage, f"/Object/Collision/mesh_{index:02}", hull.vertices, hull.faces)
        UsdGeom.Imageable(mesh).CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(physmat, materialPurpose="physics")
        sim.apply_collision_properties(str(mesh.GetPath()), [PhysxCollisionCfg(contact_offset=0.002)], stage=stage)
        cfg = (
            PhysxConvexHullCfg(hull_vertex_limit=64)
            if mode == "convex"
            else NewtonSDFCollisionCfg(
                sdf_max_resolution=SDF_RESOLUTION,
                sdf_narrow_band_inner=-0.02,
                sdf_narrow_band_outer=0.02,
                sdf_texture_format="uint16",
                hydroelastic_enabled=False,
            )
        )
        sim.apply_mesh_collision_properties(str(mesh.GetPath()), [cfg], stage=stage)
    for index, part in enumerate(parts):
        texture = None
        if part["texture"] is not None:
            texture = f"original-{index:02}.png"
            Image.fromarray(part["texture"]).save(path.parent / texture)
        mat = material(
            stage,
            f"/Object/VisualMaterial{index}",
            texture=texture,
            color=srgb_to_linear(part["color"] if part["color"] is not None else (0.7, 0.7, 0.7)),
            roughness=part["roughness"] if part["roughness"] is not None else 0.5,
            metallic=part["metallic"] if part["metallic"] is not None else 0.0,
            opacity=part["opacity"] if part["opacity"] is not None else 1.0,
        )
        uv = np.column_stack((part["uvs"], np.ones(len(part["uvs"])))) @ part["texture_transform"].T
        mesh = author_mesh(
            stage,
            f"/Object/Visual/mesh_{index:02}",
            part["vertices"],
            part["faces"],
            uvs=uv,
            normals=part["normals"],
        )
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    sim.apply_rigid_body_properties(
        "/Object",
        [PhysxRigidBodyCfg(solver_position_iteration_count=16, solver_velocity_iteration_count=1)],
        stage=stage,
    )
    stage.GetRootLayer().customLayerData = {"isaaceye": json.dumps(identity, sort_keys=True)}
    stage.GetRootLayer().Save()
    validate_asset(path, mode)


def prepare_catalog(preset, max_num_objects=None, root=None):
    """Cache complete, validated assets atomically; concurrent ranks share one builder."""
    root = Path(root or cache_root()).expanduser().resolve()
    for index, obj in enumerate(get_catalog(preset, max_num_objects)):
        directory = root / preset / f"{index:02}"
        identity = asset_identity(obj)
        if cached_asset_matches(directory, identity):
            continue
        directory.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(directory) + ".lock"):
            if cached_asset_matches(directory, identity):
                continue
            from .mesh_assets import combine, decompose, source_parts

            with tempfile.TemporaryDirectory(prefix=f".{index:02}-", dir=directory.parent) as tmp:
                staging = Path(tmp)
                from .mass_properties import resolve_properties

                parts, authored = source_parts(obj, with_properties=True)
                properties = resolve_properties(obj, combine(parts), authored)
                # This catalog has one visual mesh per identity. Keep the
                # cloning contract explicit if the upstream assets change.
                if len(parts) != 1:
                    raise ValueError(f"Expected one visual mesh for {obj.name}, got {len(parts)}")
                hulls, stats = decompose(combine(parts), HULL_COUNT)
                for mode in CONTACT_MODES:
                    write_asset(staging / f"{mode}.usdc", mode, parts, hulls, identity, properties)
                metadata = {
                    "identity": identity,
                    "convex": stats,
                    "mass_properties": properties,
                    "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in staging.iterdir()},
                }
                (staging / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
                if directory.exists():
                    shutil.rmtree(directory)
                staging.rename(directory)
            print(f"Prepared {preset}: {obj.name}", flush=True)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object_preset", choices=PRESETS, required=True)
    parser.add_argument("--max_num_objects", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    prepare_catalog(args.object_preset, args.max_num_objects, args.output)


if __name__ == "__main__":
    main()
