# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Load centered household visuals and capture their upstream mass metadata."""

import json
import math

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from isaaclab.utils.assets import retrieve_file_path


def _localize_packaged_textures(prim):
    """Keep upstream USDZ textures readable by file-based renderers such as Warp."""
    from pxr import Ar, Sdf, UsdShade

    if not prim.IsA(UsdShade.Shader):
        return
    for attr in prim.GetAttributes():
        if attr.GetTypeName() != Sdf.ValueTypeNames.Asset:
            continue
        value = attr.Get()
        if value is None:
            continue
        path = value.resolvedPath or value.path
        if Ar.IsPackageRelativePath(path):
            package, member = Ar.SplitPackageRelativePathOuter(path)
            local = retrieve_file_path(package)
            attr.Set(Sdf.AssetPath(Ar.JoinPackageRelativePath(local, member)))


@sim_utils.clone
def spawn_household(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Offline visual conversion; runtime physics is authored by prepare_assets."""
    from pxr import Sdf, Usd, UsdGeom

    from .mass_properties import read_source_properties

    root = sim_utils.create_prim(prim_path, translation=translation, orientation=orientation)
    # Center on a separate parent, retaining every authored upstream transform.
    # Native Isaac Lab assets already encode their intended reference scale.
    geometry = sim_utils.create_prim(prim_path + "/Geometry")
    sim_utils.spawn_from_usd(
        prim_path + "/Geometry/Asset",
        sim_utils.UsdFileCfg(usd_path=cfg.usd_path, make_uninstanceable=True),
    )
    bounds = (
        UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        .ComputeUntransformedBound(geometry)
        .ComputeAlignedRange()
    )
    extent = bounds.GetSize()
    if not all(math.isfinite(x) and x > 0 for x in extent):
        raise ValueError(f"Upstream household asset has invalid bounds: {cfg.usd_path}: {extent}")
    center = bounds.GetMidpoint()
    xform = UsdGeom.Xformable(geometry)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp(opSuffix="isaaceye").Set(-center)
    root.CreateAttribute("isaaceye:halfHeight", Sdf.ValueTypeNames.Float).Set(float(extent[2] / 2))
    root.CreateAttribute("isaaceye:sourceMassProperties", Sdf.ValueTypeNames.String).Set(
        json.dumps(read_source_properties(geometry, root))
    )
    meshes = []
    for prim in Usd.PrimRange(geometry):
        _localize_packaged_textures(prim)
        # Upstream props include rigid bodies, deformables and hidden collision
        # proxies. Rebuild physics from the visible geometry so every identity
        # has exactly one rigid body and the same collision/material settings.
        for api in prim.GetAppliedSchemas():
            if api.startswith(("Physics", "Physx")):
                schema, separator, instance = api.partition(":")
                if separator:
                    prim.RemoveAPI(schema, instance)
                else:
                    prim.RemoveAPI(schema)
        if (
            prim.IsA(UsdGeom.Mesh)
            and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible
            and UsdGeom.Imageable(prim).ComputePurpose() in ("default", "render")
        ):
            meshes.append(prim)
    if not meshes:
        raise ValueError(f"Upstream household asset contains no mesh: {cfg.usd_path}")
    return root


@configclass
class HouseholdUsdCfg(sim_utils.UsdFileCfg):
    func = spawn_household
