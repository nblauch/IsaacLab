# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Bounded native MultiAssetSpawner prototypes for the language clutter catalog."""

import numpy as np

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.utils import configclass

from .prepare_assets import asset_path


def spawn_array(prim_path, cfg, translation=None, orientation=None, **kwargs):
    from pxr import Sdf

    root = sim_utils.create_prim(prim_path, translation=translation, orientation=orientation)
    for slot, (catalog_id, spawn) in enumerate(zip(cfg.catalog_ids, cfg.objects, strict=True)):
        child = spawn.func(f"{prim_path}/object_{slot}", spawn, translation=(0, slot * 0.15, -2.0))
        child.CreateAttribute("isaaceye:catalogId", Sdf.ValueTypeNames.Int).Set(catalog_id)
    return root


@configclass
class ClutterArrayCfg(sim_utils.SpawnerCfg):
    func = spawn_array
    catalog_ids: tuple = ()
    objects: tuple = ()


def configure_arrays(cfg, catalog, root):
    """Only num_objects rigid bodies reside in each environment, even for large catalogs."""
    variants = [
        tuple((start + slot) % len(catalog) for slot in range(cfg.num_clutter + 1)) for start in range(len(catalog))
    ]
    cfg.scene.clutter_arrays = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Objects",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                ClutterArrayCfg(
                    catalog_ids=ids,
                    objects=tuple(
                        sim_utils.UsdFileCfg(usd_path=str(asset_path(root, "household", i, "convex"))) for i in ids
                    ),
                )
                for ids in variants
            ],
            random_choice=False,
        ),
    )
    names = tuple(f"object_{i}" for i in range(cfg.num_clutter + 1))
    cfg.commands.clutter.object_names = names
    for name in names:
        setattr(
            cfg.scene,
            name,
            RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/Objects/{name}", spawn=None),
        )


def visual_geometry(prim):
    """Combine every prepared visual part in object-local coordinates at startup.

    The asset preparer bakes transforms into triangular mesh vertices. Material
    subsets remain separate meshes; all contribute to bounds and surface samples.
    """
    vertices, faces = [], []
    offset = 0
    for mesh in prim.GetChild("Visual").GetChildren():
        points = np.asarray(mesh.GetAttribute("points").Get(), dtype=np.float32)
        indices = np.asarray(mesh.GetAttribute("faceVertexIndices").Get(), dtype=np.int32)
        vertices.append(points)
        faces.append(indices.reshape(-1, 3) + offset)
        offset += len(points)
    return np.concatenate(vertices), np.concatenate(faces)


def scene_identities(env, names, num_points=0):
    """Resolve identities, extents and optional fixed surface clouds at startup."""
    from isaaclab.cloner import path as cloner_path

    plan = env.scene.clone_plan
    topology = plan.topology
    paths = cloner_path.get_asset_prototype_paths(plan)
    catalog_extents = {}
    catalog_clouds = {}
    identities, extents, clouds = [], [], []
    for world in topology.world_prototype_layout:
        start, end = topology.world_prototype_starts[world + 1 : world + 3]
        candidates = [
            int(i)
            for i in topology.world_prototypes[start:end]
            if isinstance(getattr(plan.asset_cfgs[i], "spawn", None), sim_utils.MultiAssetSpawnerCfg)
            and isinstance(plan.asset_cfgs[i].spawn.assets_cfg[0], ClutterArrayCfg)
        ]
        if len(candidates) != 1:
            raise ValueError(f"Expected one clutter-array prototype, found {candidates}")
        path = paths[candidates[0]]
        prims = [env.scene.stage.GetPrimAtPath(f"{path}/{name}") for name in names]
        ids = [p.GetAttribute("isaaceye:catalogId").Get() for p in prims]
        for catalog_id, prim in zip(ids, prims, strict=True):
            if catalog_id not in catalog_extents:
                vertices, faces = visual_geometry(prim)
                catalog_extents[catalog_id] = np.ptp(vertices, axis=0).tolist()
                if num_points:
                    import trimesh

                    surface = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
                    # Independent of rollout/rank RNG and repeated resets. Samples
                    # match across contact modes, seeds, checkpoints and GPUs.
                    points, _ = trimesh.sample.sample_surface(surface, num_points, seed=42)
                    catalog_clouds[catalog_id] = points.astype(np.float32)
        sizes = [catalog_extents[i] for i in ids]
        if len(set(ids)) != len(names) or any(d <= 0 for size in sizes for d in size):
            raise ValueError(f"Invalid clutter prototype {path}")
        identities.append(ids)
        extents.append(sizes)
        if num_points:
            clouds.append([catalog_clouds[i] for i in ids])
    return identities, extents, np.asarray(clouds) if num_points else None
