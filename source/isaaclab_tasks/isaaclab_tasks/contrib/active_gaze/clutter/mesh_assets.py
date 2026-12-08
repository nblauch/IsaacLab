# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Offline geometry conversion for portable clutter assets with native visuals.

All mesh processing runs before simulation. Original vertices, faces, UVs and
normals are retained; upstream materials are translated to UsdPreviewSurface.
"""

import json
import time

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

VERTICES_PER_HULL = 32
SEED = 42


def srgb_to_linear(color):
    value = np.asarray(color)
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(color):
    value = np.asarray(color)
    return np.where(value <= 0.0031308, value * 12.92, 1.055 * value ** (1 / 2.4) - 0.055)


def source_parts(obj, *, with_properties=False):
    """Read native household geometry/materials or procedural primitives."""
    if obj.usd_path is None:
        size = obj.size
        if obj.shape in ("cube", "rectangular block"):
            mesh = trimesh.creation.box(extents=obj.dimensions)
        elif obj.shape == "sphere":
            mesh = trimesh.creation.icosphere(subdivisions=3, radius=size / 2)
        elif obj.shape == "cylinder":
            mesh = trimesh.creation.cylinder(radius=size / 2, height=size, sections=64)
        elif obj.shape == "cone":
            mesh = trimesh.creation.cone(radius=size / 2, height=size, sections=64)
            mesh.vertices[:, 2] -= size / 2
        elif obj.shape == "capsule":
            mesh = trimesh.creation.capsule(radius=size / 4, height=size / 2, count=(32, 32))
            mesh.vertices -= mesh.bounds.mean(0)
        else:
            raise ValueError(obj.shape)
        parts = [
            dict(
                vertices=mesh.vertices,
                faces=mesh.faces,
                uvs=np.zeros((len(mesh.vertices), 2)),
                normals=mesh.vertex_normals,
                texture=None,
                color=linear_to_srgb((0.12, 0.35, 0.8)),
                roughness=0.5,
                metallic=0.0,
                opacity=1.0,
                texture_transform=np.array(((1, 0, 0), (0, 1, 0))),
            )
        ]
        return (parts, {}) if with_properties else parts
    import newton
    import warp as wp

    from pxr import Usd, UsdGeom, UsdShade

    import isaaclab.sim as sim
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

    from .objects import HouseholdUsdCfg

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    with sim.use_stage(stage), wp.ScopedDevice("cpu"):
        cfg = HouseholdUsdCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/{obj.usd_path}")
        root = cfg.func("/Object", cfg)
        authored = json.loads(root.GetAttribute("isaaceye:sourceMassProperties").Get())
        # Resolve material-interface inputs explicitly during offline conversion.
        # Some upstream MDL assets connect diffuse_texture through the Material;
        # the generic importer otherwise falls back to its first texture (AO).
        for prim in stage.Traverse():
            if prim.IsA(UsdShade.Shader):
                shader = UsdShade.Shader(prim)
                for name in ("diffuse_texture", "albedo_texture", "base_color_texture"):
                    inp = shader.GetInput(name)
                    if inp and inp.HasConnectedSource():
                        attrs = UsdShade.Utils.GetValueProducingAttributes(inp)
                        if len(attrs) == 1 and attrs[0].Get() is not None:
                            inp.DisconnectSource()
                            inp.Set(attrs[0].Get())
        # Import the authored visual representation, including per-face material
        # subsets. A collider import can flatten those subsets to one material.
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Mesh):
                for api in prim.GetAppliedSchemas():
                    if api.startswith(("Physics", "Physx")):
                        prim.RemoveAPI(api)
        builder = newton.ModelBuilder()
        builder.add_usd(
            stage,
            root_path="/Object",
            load_visual_shapes=True,
            hide_collision_shapes=True,
            skip_mesh_approximation=True,
        )
        parts = []
        for index, mesh in enumerate(builder.shape_source):
            if mesh is None or not builder.shape_flags[index] & int(newton.ShapeFlags.VISIBLE):
                continue
            transform = np.asarray(builder.shape_transform[index])
            rotation = Rotation.from_quat(transform[3:]).as_matrix()
            scale = np.asarray(builder.shape_scale[index])
            vertices = (mesh.vertices * scale) @ rotation.T + transform[:3]
            normals = mesh.normals
            if normals is None:
                normals = trimesh.Trimesh(mesh.vertices, mesh.indices.reshape(-1, 3), process=False).vertex_normals
            normals = (normals / scale) @ rotation.T
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            texture = mesh.texture
            if isinstance(texture, str):
                from pxr import Ar

                if Ar.IsPackageRelativePath(texture):
                    from zipfile import ZipFile

                    package, member = Ar.SplitPackageRelativePathOuter(texture)
                    with ZipFile(package) as archive, archive.open(member) as handle:
                        texture = np.asarray(Image.open(handle).convert("RGB"))
                else:
                    texture = np.asarray(Image.open(texture).convert("RGB"))
            elif texture is not None:
                texture = np.asarray(texture)
                if texture.dtype != np.uint8:
                    texture = np.clip(texture * 255, 0, 255).astype(np.uint8)
            parts.append(
                dict(
                    vertices=vertices,
                    faces=mesh.indices.reshape(-1, 3),
                    uvs=mesh.uvs if mesh.uvs is not None else np.zeros((len(vertices), 2)),
                    normals=normals,
                    texture=texture,
                    color=mesh.color if mesh.color is not None else builder.shape_color[index],
                    roughness=mesh.roughness,
                    metallic=mesh.metallic,
                    opacity=mesh.opacity,
                    texture_transform=np.asarray(mesh.texture_transform),
                )
            )
    if not parts:
        raise ValueError(f"No visible geometry for {obj.name}")
    return (parts, authored) if with_properties else parts


def combine(parts):
    vertices, faces, face_material, uvs, normals = [], [], [], [], []
    offset = 0
    for index, part in enumerate(parts):
        vertices.append(part["vertices"])
        faces.append(part["faces"] + offset)
        uvs.append(part["uvs"])
        normals.append(part["normals"])
        face_material.extend([index] * len(part["faces"]))
        offset += len(part["vertices"])
    return dict(
        vertices=np.concatenate(vertices),
        faces=np.concatenate(faces),
        face_material=np.asarray(face_material),
        uvs=np.concatenate(uvs),
        normals=np.concatenate(normals),
    )


def convex_mesh(vertices):
    hull = ConvexHull(vertices)
    # Trimesh corrects the QHull simplices' winding while retaining a closed hull.
    mesh = trimesh.Trimesh(vertices=vertices, faces=hull.simplices, process=True).convex_hull
    if not mesh.is_watertight:
        # Repeated partitions can contain tiny triangles at metre scale. Build
        # the same hull in normalized coordinates so absolute area tolerances
        # do not remove a valid face; restore the original geometry afterward.
        center = np.mean(vertices, axis=0)
        scale = np.ptp(vertices, axis=0).max()
        mesh = trimesh.convex.convex_hull((vertices - center) / scale)
        mesh.apply_scale(scale)
        mesh.apply_translation(center)
    return mesh


def split_hull(mesh):
    vertices = mesh.vertices
    axis = int(np.argmax(np.ptp(vertices, axis=0)))
    plane = float(mesh.bounds[:, axis].mean())
    edge = mesh.edges_unique
    a, b = vertices[edge[:, 0]], vertices[edge[:, 1]]
    crossing = (a[:, axis] < plane) != (b[:, axis] < plane)
    a, b = a[crossing], b[crossing]
    t = (plane - a[:, axis]) / (b[:, axis] - a[:, axis])
    intersections = a + t[:, None] * (b - a)
    return [
        convex_mesh(np.concatenate((vertices[vertices[:, axis] <= plane], intersections))),
        convex_mesh(np.concatenate((vertices[vertices[:, axis] >= plane], intersections))),
    ]


def decompose(source, count):
    import coacd

    coacd.set_log_level("error")
    mesh = trimesh.Trimesh(source["vertices"], source["faces"], process=True)
    scale = np.ptp(mesh.vertices, axis=0).max()
    started = time.perf_counter()
    parts = coacd.run_coacd(
        coacd.Mesh(
            np.asarray(mesh.vertices / scale, np.float64),
            np.asarray(mesh.faces, np.int32),
        ),
        threshold=0.05,
        max_convex_hull=count,
        merge=True,
        decimate=True,
        max_ch_vertex=VERTICES_PER_HULL,
        preprocess_mode="auto",
        preprocess_resolution=50,
        resolution=2000,
        mcts_nodes=20,
        mcts_iterations=30,
        mcts_max_depth=2,
        seed=SEED,
    )
    hulls = [convex_mesh(np.asarray(v) * scale) for v, _ in parts]
    generated = len(hulls)
    if not 1 <= generated <= count:
        raise ValueError(f"CoACD returned {generated} hulls for budget {count}")
    # Exact topology without dummy colliders: subdivide existing convex solids.
    # These cuts add interior faces, but do not change the represented union.
    while len(hulls) < count:
        index = int(np.argmax([abs(h.volume) for h in hulls]))
        hulls[index : index + 1] = split_hull(hulls[index])
    hulls.sort(key=lambda h: tuple(np.round(h.centroid, 8)))
    for hull in hulls:
        assert hull.is_watertight and hull.is_convex and hull.volume > 0
        planes = np.column_stack((hull.face_normals, -(hull.face_normals * hull.triangles[:, 0]).sum(1)))
        polygons = len(np.unique(np.round(planes, 6), axis=0))
        if len(hull.vertices) > 64 or polygons > 64:
            raise ValueError(f"PhysX GPU hull limit exceeded: {len(hull.vertices)} vertices, {polygons} planes")
    return hulls, dict(
        coacd_hulls=generated,
        topology_splits=count - generated,
        seconds=time.perf_counter() - started,
        max_vertices=max(len(h.vertices) for h in hulls),
    )


def material(
    stage,
    path,
    texture=None,
    color=(0.6, 0.6, 0.6),
    roughness=0.5,
    metallic=0.0,
    opacity=1.0,
):
    from pxr import Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(tuple(float(c) for c in color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    if texture:
        uv = UsdShade.Shader.Define(stage, path + "/UV")
        uv.CreateIdAttr("UsdPrimvarReader_float2")
        uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/Albedo")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture)
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def author_mesh(stage, path, vertices, faces, uvs=None, normals=None):
    from pxr import Sdf, UsdGeom

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(np.asarray(vertices, np.float32))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(np.asarray(faces, np.int32).ravel())
    mesh.CreateSubdivisionSchemeAttr("none")
    if uvs is not None:
        pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st",
            Sdf.ValueTypeNames.TexCoord2fArray,
            UsdGeom.Tokens.faceVarying if len(uvs) == len(faces) * 3 else UsdGeom.Tokens.vertex,
        )
        pv.Set(np.asarray(uvs, np.float32))
    if normals is not None:
        mesh.CreateNormalsAttr(np.asarray(normals, np.float32))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    return mesh
