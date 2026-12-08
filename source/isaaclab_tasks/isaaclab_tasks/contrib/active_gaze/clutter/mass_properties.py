# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Nominal object physics with explicit provenance, in metres/kilograms.

YCB masses: Calli et al., Table II (2015), including packaged contents and the
plastic banana. https://www.ri.cmu.edu/pub_files/2015/8/ycb_journal_v26.pdf
These are identity-specific measurements, not material densities.
"""

import numpy as np

YCB_SOURCE = "https://www.ri.cmu.edu/pub_files/2015/8/ycb_journal_v26.pdf#page=7"
YCB_MASS_KG = {
    "cracker box": 0.411,
    "soup can": 0.349,
    "mustard bottle": 0.603,
    "banana": 0.066,
    "mug": 0.118,
    "sugar box": 0.514,
    "bowl": 0.147,
    "power drill": 0.895,
    "coffee can": 0.414,
    "tuna can": 0.171,
    "pudding box": 0.187,
    "gelatin box": 0.097,
    "meat can": 0.370,
    "pitcher": 0.178,
    "cleanser bottle": 1.131,
    "wood block": 0.729,
    "scissors": 0.082,
    "marker": 0.0158,
    "large clamp": 0.125,
    "extra large clamp": 0.202,
    "foam brick": 0.028,
}
# Engineering estimates for these specific assets, only when no usable mass is
# authored. They are not measured dataset values. Keep assumptions reviewable.
ESTIMATES = {
    "toy truck": (0.050, "small hollow plastic toy"),
    "apple": (0.200, "whole fruit of the authored size"),
    "plate": (1.000, "large ceramic serving platter"),
    "teddy bear": (0.100, "light stuffed fabric toy"),
    "storage box": (0.100, "empty lightweight cardboard box"),
    "macaroni box": (0.250, "boxed dry pasta including contents"),
    "teapot": (0.350, "empty small teapot"),
    "Rubik's cube": (0.120, "hollow plastic puzzle cube"),
    "beaker": (0.250, "empty glass beaker"),
}
# Synthetic homogeneous solid, not an assertion about an unspecified material.
PRIMITIVE_DENSITY_KG_M3 = 1000.0


def read_source_properties(root, frame):
    """Capture one aggregate USD MassAPI before geometry conversion strips physics.

    An ancestor's explicit mass overrides descendant masses (e.g. the toy truck).
    Disjoint mass owners are ambiguous for this single-body converter, so they
    are reported rather than silently summed. Transforms include recentering and
    authored scale; do not reapply layer length units to pre-scaled references.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    candidates = [
        p
        for p in Usd.PrimRange(root)
        if p.HasAPI(UsdPhysics.MassAPI)
        and p.GetAttribute("physics:mass").HasAuthoredValueOpinion()
        and p.GetAttribute("physics:mass").Get() != 0
    ]
    owners = [p for p in candidates if not any(p != q and p.GetPath().HasPrefix(q.GetPath()) for q in candidates)]
    if len(owners) != 1:
        return {"reason": "no authored mass" if not owners else "multiple disjoint mass owners"}
    prim = owners[0]
    api = UsdPhysics.MassAPI(prim)
    transform = UsdGeom.XformCache().ComputeRelativeTransform(prim, frame)[0]
    linear = np.asarray(transform)[:3, :3].T
    result = {"mass_kg": float(api.GetMassAttr().Get()), "prim": str(prim.GetPath())}
    com = api.GetCenterOfMassAttr()
    if com.HasAuthoredValueOpinion() and np.isfinite(com.Get()).all():
        result["center_of_mass"] = list(transform.Transform(com.Get()))
    inertia = api.GetDiagonalInertiaAttr()
    if inertia.HasAuthoredValueOpinion() and np.isfinite(inertia.Get()).all():
        from scipy.spatial.transform import Rotation

        q = api.GetPrincipalAxesAttr().Get()
        quat = np.array([*q.GetImaginary(), q.GetReal()])
        if np.isfinite(quat).all() and np.linalg.norm(quat) > 0:
            rotation = Rotation.from_quat(quat).as_matrix()
            tensor = rotation @ np.diag(inertia.Get()) @ rotation.T
            # Transform second moments, including nonuniform scale, at fixed mass.
            second = np.trace(tensor) / 2 * np.eye(3) - tensor
            second = linear @ second @ linear.T
            result["inertia"] = (np.trace(second) * np.eye(3) - second).tolist()
    return result


def valid_inertia(tensor):
    tensor = np.asarray(tensor)
    if tensor.shape != (3, 3) or not np.isfinite(tensor).all():
        return False
    if not np.allclose(tensor, tensor.T, atol=1e-12, rtol=1e-6):
        return False
    values = np.linalg.eigvalsh(tensor)
    return bool(values[0] > 0 and values[-1] <= values[:2].sum() * (1 + 1e-6))


def geometry_properties(vertices, faces, mass):
    """Uniform solid for closed volumes; uniform thin surface for open geometry.

    Neither approximation infers unknown internal components or packaged
    contents. Surface integration handles plates without inventing a volume.
    """
    import trimesh

    mesh = trimesh.Trimesh(vertices, faces, process=True)
    if mesh.is_volume and 0 < mesh.volume <= np.prod(mesh.extents) * (1 + 1e-6):
        tensor = mesh.moment_inertia * (mass / mesh.volume)
        if valid_inertia(tensor):
            return mesh.center_mass, tensor, "uniform closed-mesh volume"
    triangles, area = mesh.triangles, mesh.area_faces
    total = area.sum()
    if not np.isfinite(triangles).all() or not np.isfinite(total) or total <= 0:
        raise ValueError("Cannot estimate mass properties from empty/invalid geometry")
    weights = area / total
    sums = triangles.sum(1)
    com = (weights[:, None] * sums / 3).sum(0)
    second = (np.einsum("tvi,tvj->tij", triangles, triangles) + np.einsum("ti,tj->tij", sums, sums)) / 12
    covariance = (weights[:, None, None] * second).sum(0) - np.outer(com, com)
    tensor = mass * (np.trace(covariance) * np.eye(3) - covariance)
    if not valid_inertia(tensor):
        raise ValueError("Geometry does not define a physically valid inertia tensor")
    return com, tensor, "uniform thin-mesh surface (open/invalid volume)"


def resolve_properties(obj, mesh, authored=None):
    """Resolve mass, COM and inertia independently, recording every fallback."""
    import trimesh

    vertices = np.asarray(mesh["vertices"])
    bounds = np.array([vertices.min(0), vertices.max(0)])
    extents = bounds[1] - bounds[0]
    if not np.isfinite(bounds).all() or (extents <= 0).any():
        raise ValueError("Mass properties require finite, nonzero visual bounds")
    authored = authored or {}
    notes = []
    mass = authored.get("mass_kg", 0)
    usable = np.isfinite(mass) and 0 < mass <= 20000 * np.prod(extents)
    ycb = obj.usd_path is not None and obj.usd_path.startswith("Props/YCB/")
    if ycb and usable and not np.isclose(mass, YCB_MASS_KG[obj.name], rtol=0.2):
        usable = False
        notes.append("authored mass differs from measured YCB mass by more than 20%")
    if usable:
        mass_source = "authored USD mass: " + authored["prim"]
    else:
        notes.append(authored.get("reason", "missing or implausible authored mass"))
        if obj.usd_path is None:
            solid = trimesh.Trimesh(vertices, mesh["faces"], process=True)
            if not solid.is_volume:
                raise ValueError("Procedural primitive must enclose a valid volume")
            mass = solid.volume * PRIMITIVE_DENSITY_KG_M3
            mass_source = f"synthetic solid density {PRIMITIVE_DENSITY_KG_M3:g} kg/m^3"
        elif ycb:
            mass = YCB_MASS_KG[obj.name]
            mass_source = "measured YCB mass; " + YCB_SOURCE
        else:
            mass, assumption = ESTIMATES[obj.name]
            mass_source = "engineering estimate: " + assumption
    com, tensor, geometry_source = geometry_properties(vertices, mesh["faces"], mass)
    com_source = inertia_source = geometry_source
    source_com = np.asarray(authored.get("center_of_mass", [np.nan] * 3))
    valid_com = (
        source_com.shape == (3,)
        and np.isfinite(source_com).all()
        and (source_com >= bounds[0] - 1e-6).all()
        and (source_com <= bounds[1] + 1e-6).all()
    )
    if valid_com:
        offset = com - source_com
        tensor += mass * (np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset))
        com = source_com
        com_source = "authored USD COM transformed to centered asset frame"
        inertia_source += "; evaluated about authored COM"
    elif "center_of_mass" in authored:
        notes.append("authored COM is invalid or outside visual bounds")
    source_inertia = authored.get("inertia")
    # A measured/estimated replacement mass must not reuse an old-mass tensor.
    if usable and valid_com and source_inertia is not None and valid_inertia(source_inertia):
        source_inertia = np.asarray(source_inertia)
        radius_squared = np.square(np.maximum(abs(bounds[0] - com), abs(bounds[1] - com))).sum()
        if np.linalg.eigvalsh(source_inertia)[-1] <= mass * radius_squared * (1 + 1e-6):
            tensor = source_inertia
            inertia_source = "authored USD inertia transformed to centered asset frame"
        else:
            notes.append("authored inertia exceeds the visual-bounds physical limit")
    elif source_inertia is not None:
        notes.append("authored inertia unusable without valid mass, COM and physical tensor")
    if not valid_inertia(tensor):
        raise ValueError(f"Invalid resolved inertia for {obj.name}")
    return dict(
        mass_kg=float(mass),
        center_of_mass=com.tolist(),
        inertia=tensor.tolist(),
        mass_source=mass_source,
        com_source=com_source,
        inertia_source=inertia_source,
        source_asset=obj.usd_path,
        notes=notes,
    )


def author_properties(root, properties):
    """Encode a full tensor as USD diagonal inertia and principal axes."""
    import json

    from scipy.spatial.transform import Rotation

    from pxr import Gf, Sdf, UsdPhysics

    tensor = np.asarray(properties["inertia"])
    if not valid_inertia(tensor):
        raise ValueError("Cannot author a nonphysical inertia")
    diagonal, axes = np.linalg.eigh(tensor)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    q = Rotation.from_matrix(axes).as_quat()
    api = UsdPhysics.MassAPI.Apply(root)
    api.CreateMassAttr(properties["mass_kg"])
    api.CreateCenterOfMassAttr(Gf.Vec3f(*properties["center_of_mass"]))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, diagonal)))
    api.CreatePrincipalAxesAttr(Gf.Quatf(float(q[3]), Gf.Vec3f(*map(float, q[:3]))))
    root.CreateAttribute("isaaceye:massProperties", Sdf.ValueTypeNames.String).Set(
        json.dumps(properties, sort_keys=True, allow_nan=False)
    )
