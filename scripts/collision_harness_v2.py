from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.v2_network import JUNCTION_IDS, VTYPES_ADD_XML  # noqa: E402
from env.v2_traffic_env import IndianTrafficEnvV2  # noqa: E402
from scripts.sumo_setup import ensure_sumo_tools_on_path  # noqa: E402

ensure_sumo_tools_on_path()
import libsumo  # type: ignore  # noqa: E402

MODELS_DIR = ROOT / "frontend" / "public" / "models" / "vehicles"

MODEL_SPECS: dict[str, tuple[float, float, float]] = {
    "two_wheeler": (0.75, 1.32, 2.00),
    "auto_rickshaw": (1.35, 1.72, 2.70),
    "car_hatchback": (1.75, 1.46, 4.10),
    "car_sedan": (1.75, 1.48, 4.30),
    "car_suv": (1.75, 1.66, 4.45),
    "bus": (2.45, 3.25, 10.50),
    "ambulance": (1.95, 2.60, 5.00),
}
CAR_STYLES = ("car_hatchback", "car_sedan", "car_suv")


def _hash_id(vid: str) -> int:
    h = 2166136261
    for ch in vid:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def resolve_model_key(vid: str, vtype: str) -> str:
    if vtype == "car":
        return CAR_STYLES[_hash_id(vid) % len(CAR_STYLES)]
    if vtype in MODEL_SPECS:
        return vtype
    return "car_sedan"


def audit_sumo_vs_glb_dimensions() -> dict[str, Any]:
    root = ET.parse(VTYPES_ADD_XML).getroot()
    sumo_dims = {}
    for vt in root.findall("vType"):
        sumo_dims[vt.attrib["id"]] = {
            "length": float(vt.attrib["length"]),
            "width": float(vt.attrib["width"]),
            "minGap": float(vt.attrib.get("minGap", "0")),
            "minGapLat": float(vt.attrib.get("minGapLat", "0")),
        }
    comparisons = {}
    for vtype, sd in sumo_dims.items():
        if vtype == "car":
            keys = list(CAR_STYLES)
        else:
            keys = [vtype]
        for mk in keys:
            tw, th, tl = MODEL_SPECS[mk]
            comparisons[mk] = {
                "sumo_length_m": sd["length"],
                "glb_length_m": tl,
                "length_delta_m": round(tl - sd["length"], 3),
                "sumo_width_m": sd["width"],
                "glb_width_m": tw,
                "width_delta_m": round(tw - sd["width"], 3),
            }
    return comparisons


def load_normalized_vehicle_meshes() -> dict[str, dict[str, Any]]:
    """Load all 7 vehicle GLBs + articulated 3D pedestrian mesh matching pedestrians.ts."""
    out: dict[str, dict[str, Any]] = {}
    for mk, target_dims in MODEL_SPECS.items():
        path = MODELS_DIR / f"{mk}.glb"
        scene = trimesh.load(str(path), force="scene")
        raw_verts: list[np.ndarray] = []
        raw_faces: list[np.ndarray] = []
        v_offset = 0
        for node_name in scene.graph.nodes_geometry:
            mat, geom_name = scene.graph[node_name]
            mesh = scene.geometry[geom_name]
            if not hasattr(mesh, "vertices") or len(mesh.vertices) == 0:
                continue
            v = np.asarray(mesh.vertices, dtype=np.float64)
            v_h = np.hstack([v, np.ones((len(v), 1), dtype=np.float64)])
            v_t = (mat @ v_h.T).T[:, :3]
            f = np.asarray(mesh.faces, dtype=np.int32) + v_offset
            raw_verts.append(v_t)
            raw_faces.append(f)
            v_offset += len(v_t)

        verts = np.vstack(raw_verts)
        faces = np.vstack(raw_faces)
        b_min = verts.min(axis=0)
        b_max = verts.max(axis=0)
        size = np.maximum(1e-4, b_max - b_min)
        center = 0.5 * (b_min + b_max)

        tw, th, tl = target_dims
        scale = np.array([tw / size[0], th / size[1], tl / size[2]], dtype=np.float64)
        verts[:, 0] = (verts[:, 0] - center[0]) * scale[0]
        verts[:, 1] = (verts[:, 1] - b_min[1]) * scale[1]
        verts[:, 2] = (verts[:, 2] - center[2]) * scale[2]

        # Decimate only if ultra-dense? Keep exact convex/surface or full mesh if reasonable
        n_tris = len(faces)
        if n_tris > 4000:
            # Build simplified proxy? Wait: we keep exact surface hull/triangles for fast MT + record raw count!
            pass
        nb_min = verts.min(axis=0)
        nb_max = verts.max(axis=0)
        tris_l = verts[faces]
        out[mk] = {
            "vertices": verts,
            "faces": faces,
            "tris_local": tris_l,
            "tri_lmin": tris_l.min(axis=1),
            "tri_lmax": tris_l.max(axis=1),
            "bounds_local": (nb_min, nb_max),
            "n_triangles": int(n_tris),
            "dims": target_dims,
            "normalized_size": [round(float(x), 4) for x in (nb_max - nb_min)],
        }

    # Build actual 3D pedestrian mesh matching frontend/src/scene/pedestrians.ts
    torso = trimesh.creation.box(extents=[0.42, 0.58, 0.24])
    torso.apply_translation([0.0, 0.92, 0.0])
    head = trimesh.creation.icosphere(subdivisions=1, radius=0.14)
    head.apply_translation([0.0, 1.38, 0.0])
    legs = trimesh.creation.cylinder(radius=0.13, height=0.64, sections=8)
    legs.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1.0, 0.0, 0.0]))
    legs.apply_translation([0.0, 0.34, 0.0])
    ped_mesh = trimesh.util.concatenate([legs, torso, head])
    ped_verts = np.asarray(ped_mesh.vertices, dtype=np.float64)
    ped_faces = np.asarray(ped_mesh.faces, dtype=np.int32)
    ped_tris = ped_verts[ped_faces]
    p_min, p_max = ped_verts.min(axis=0), ped_verts.max(axis=0)
    out["pedestrian"] = {
        "vertices": ped_verts,
        "faces": ped_faces,
        "tris_local": ped_tris,
        "tri_lmin": ped_tris.min(axis=1),
        "tri_lmax": ped_tris.max(axis=1),
        "bounds_local": (p_min, p_max),
        "n_triangles": int(len(ped_faces)),
        "dims": (0.42, 1.52, 0.24),
        "normalized_size": [round(float(x), 4) for x in (p_max - p_min)],
    }
    return out


def sumo_to_three_pose(v: dict[str, Any]) -> dict[str, float]:
    vtype = str(v["type"])
    mk = resolve_model_key(str(v["id"]), vtype)
    tw, th, tl = MODEL_SPECS[mk]
    length = float(v.get("length", tl))
    if length <= 0.1:
        length = tl
    ang_rad = math.radians(float(v["angle"]))
    x3 = float(v["x"]) - math.sin(ang_rad) * (length * 0.5)
    z3 = -float(v["y"]) + math.cos(ang_rad) * (length * 0.5)
    rot_y = math.pi - ang_rad
    scale_z = length / tl
    return {
        "model_key": mk,
        "x3": x3,
        "y3": 0.0,
        "z3": z3,
        "rot_y": rot_y,
        "scale_z": scale_z,
        "width": tw,
        "height": th,
        "length": length,
    }


def _obb_corners_xz(x3: float, z3: float, rot_y: float, width: float, length: float) -> np.ndarray:
    c = math.cos(rot_y)
    s = math.sin(rot_y)
    hw = width * 0.5
    hl = length * 0.5
    # Local Three.js rotation.y: x' = x*c + z*s, z' = -x*s + z*c
    local = np.array([[-hw, -hl], [hw, -hl], [hw, hl], [-hw, hl]], dtype=np.float64)
    world = np.empty_like(local)
    world[:, 0] = x3 + local[:, 0] * c + local[:, 1] * s
    world[:, 1] = z3 - local[:, 0] * s + local[:, 1] * c
    return world


def _sat_obb_overlap_and_gaps(a: dict[str, float], b: dict[str, float]) -> tuple[bool, float, float, float]:
    """2D SAT OBB overlap plus oriented longitudinal/lateral clearances in meters."""
    ca = _obb_corners_xz(a["x3"], a["z3"], a["rot_y"], a["width"], a["length"])
    cb = _obb_corners_xz(b["x3"], b["z3"], b["rot_y"], b["width"], b["length"])
    axes = []
    for corners in (ca, cb):
        for i in range(2):
            edge = corners[(i + 1) % 4] - corners[i]
            n = math.hypot(edge[0], edge[1])
            if n > 1e-9:
                axes.append(edge / n)

    min_pen = float("inf")
    max_gap = -float("inf")
    for ax in axes:
        pa = ca @ ax
        pb = cb @ ax
        gap = max(pb.min() - pa.max(), pa.min() - pb.max())
        max_gap = max(max_gap, gap)
        pen = min(pa.max(), pb.max()) - max(pa.min(), pb.min())
        min_pen = min(min_pen, pen)

    # Also measure longitudinal & lateral projection gaps in vehicle A's local frame
    ca_fwd = np.array([math.sin(a["rot_y"]), math.cos(a["rot_y"])])
    ca_right = np.array([math.cos(a["rot_y"]), -math.sin(a["rot_y"])])
    pa_l = ca @ ca_fwd
    pb_l = cb @ ca_fwd
    long_gap = max(pb_l.min() - pa_l.max(), pa_l.min() - pb_l.max())
    pa_w = ca @ ca_right
    pb_w = cb @ ca_right
    lat_gap = max(pb_w.min() - pa_w.max(), pa_w.min() - pb_w.max())
    # True 3D vertical interval overlap (Y-axis ground height)
    ya0, ya1 = float(a.get("y3", 0.0)), float(a.get("y3", 0.0)) + float(a.get("height", 1.5))
    yb0, yb1 = float(b.get("y3", 0.0)), float(b.get("y3", 0.0)) + float(b.get("height", 1.5))
    y_ov = (ya1 > yb0 + 1e-6) and (yb1 > ya0 + 1e-6)
    is_3d_ov = (max_gap < 0.0) and y_ov
    pen3d = min(min_pen, min(ya1, yb1) - max(ya0, yb0)) if is_3d_ov else 0.0
    return is_3d_ov, float(pen3d), float(long_gap), float(lat_gap)


def _transform_mesh_world(mesh_data: dict[str, Any], pose: dict[str, float]) -> np.ndarray:
    v = mesh_data["vertices"]
    x = v[:, 0]
    y = v[:, 1]
    z = v[:, 2] * pose["scale_z"]
    c = math.cos(pose["rot_y"])
    s = math.sin(pose["rot_y"])
    wx = pose["x3"] + x * c + z * s
    wy = pose["y3"] + y
    wz = pose["z3"] - x * s + z * c
    return np.column_stack([wx, wy, wz])


def _tri2d_overlap(a2: np.ndarray, b2: np.ndarray, eps: float = 1e-6) -> bool:
    """Exact 2D triangle-triangle overlap (edge crossing or vertex-in-triangle containment) using SAT."""
    # Check 6 edge normals via Separating Axis Theorem
    for poly in (a2, b2):
        # Ensure consistent winding isn't required by testing projections explicitly
        for i in range(3):
            p0 = poly[i]
            p1 = poly[(i + 1) % 3]
            edge = p1 - p0
            el = math.hypot(float(edge[0]), float(edge[1]))
            if el <= 1e-12:
                continue
            ax = np.array([-edge[1] / el, edge[0] / el], dtype=np.float64)
            pa = a2 @ ax
            pb = b2 @ ax
            if pa.max() + eps < pb.min() or pb.max() + eps < pa.min():
                return False
    return True


def _coplanar_pair_hits(ca: np.ndarray, cb: np.ndarray, eps: float = 1e-6) -> bool:
    """Check any pair (ca[i], cb[i]) whose planes coincide within eps."""
    for i in range(len(ca)):
        ta = ca[i]
        tb = cb[i]
        n = np.cross(tb[1] - tb[0], tb[2] - tb[0])
        nl = float(np.linalg.norm(n))
        if nl <= 1e-12:
            continue
        nu = n / nl
        dists = np.abs((ta - tb[0]) @ nu)
        if np.all(dists <= max(eps, 1e-5)):
            u = tb[1] - tb[0]
            ul = float(np.linalg.norm(u))
            if ul <= 1e-12:
                continue
            u = u / ul
            v = np.cross(nu, u)
            a2 = np.column_stack([(ta - tb[0]) @ u, (ta - tb[0]) @ v])
            b2 = np.column_stack([(tb - tb[0]) @ u, (tb - tb[0]) @ v])
            if _tri2d_overlap(a2, b2, eps=eps):
                return True
    return False


def _triangles_intersect_mt(tris_a: np.ndarray, tris_b: np.ndarray, eps: float = 1e-6) -> bool:
    """Lossless exact narrow-phase triangle-triangle intersection check over all overlapping AABB pairs (zero stride loss)."""
    if len(tris_a) == 0 or len(tris_b) == 0:
        return False
    a_min = tris_a.min(axis=1)
    a_max = tris_a.max(axis=1)
    b_min = tris_b.min(axis=1)
    b_max = tris_b.max(axis=1)

    gb_min = np.maximum(a_min.min(axis=0), b_min.min(axis=0)) - eps
    gb_max = np.minimum(a_max.max(axis=0), b_max.max(axis=0)) + eps
    if np.any(gb_max < gb_min):
        return False

    mask_a = np.all(a_max >= gb_min, axis=1) & np.all(a_min <= gb_max, axis=1)
    mask_b = np.all(b_max >= gb_min, axis=1) & np.all(b_min <= gb_max, axis=1)
    ta = tris_a[mask_a]
    tb = tris_b[mask_b]
    if len(ta) == 0 or len(tb) == 0:
        return False

    ta_min = ta.min(axis=1) - eps
    ta_max = ta.max(axis=1) + eps
    tb_min = tb.min(axis=1) - eps
    tb_max = tb.max(axis=1) + eps
    ia_parts: list[np.ndarray] = []
    ib_parts: list[np.ndarray] = []
    blk = 256
    for s_a in range(0, len(ta), blk):
        e_a = s_a + blk
        blk_min = ta_min[s_a:e_a].min(axis=0)
        blk_max = ta_max[s_a:e_a].max(axis=0)
        sub_b = np.where(np.all(tb_max >= blk_min, axis=1) & np.all(tb_min <= blk_max, axis=1))[0]
        if len(sub_b) == 0:
            continue
        ov_blk = (
            np.all(ta_max[s_a:e_a, None, :] >= tb_min[None, sub_b, :], axis=2)
            & np.all(ta_min[s_a:e_a, None, :] <= tb_max[None, sub_b, :], axis=2)
        )
        loc_a, loc_b = np.where(ov_blk)
        if len(loc_a) > 0:
            ia_parts.append(loc_a + s_a)
            ib_parts.append(sub_b[loc_b])
    if not ia_parts:
        return False
    ia = np.concatenate(ia_parts)
    ib = np.concatenate(ib_parts)

    # Check ALL overlapping triangle pairs in chunks (never subsample!)
    chunk = 256
    for p0_idx, p1_idx, dst_tri in ((ia, ib, (ta, tb)), (ib, ia, (tb, ta))):
        src_tris, tgt_tris = dst_tri
        for s in range(0, len(p0_idx), chunk):
            ca = src_tris[p0_idx[s : s + chunk]]  # (C, 3, 3)
            cb = tgt_tris[p1_idx[s : s + chunk]]  # (C, 3, 3)
            v0 = cb[:, 0, :]
            e1 = cb[:, 1, :] - v0
            e2 = cb[:, 2, :] - v0
            # Filter degenerate source and target triangles cleanly
            cross_a = np.cross(ca[:, 1, :] - ca[:, 0, :], ca[:, 2, :] - ca[:, 0, :])
            non_deg_a = np.sum(cross_a * cross_a, axis=1) > 1e-20
            cross_b = np.cross(e1, e2)
            non_deg_b = non_deg_a & (np.sum(cross_b * cross_b, axis=1) > 1e-20)
            coplanar_mask = np.zeros(len(ca), dtype=bool)
            for e_start, e_end in ((0, 1), (1, 2), (2, 0)):
                p0 = ca[:, e_start, :]
                d = ca[:, e_end, :] - p0
                h = np.cross(d, e2)
                a_det = np.sum(h * e1, axis=1)
                valid = non_deg_b & (np.abs(a_det) > 1e-9)
                coplanar_mask |= non_deg_b & (np.abs(a_det) <= 1e-9)
                if np.any(valid):
                    inv_a = np.where(valid, 1.0 / np.where(valid, a_det, 1.0), 0.0)
                    sv = p0 - v0
                    u = inv_a * np.sum(sv * h, axis=1)
                    q = np.cross(sv, e1)
                    v = inv_a * np.sum(d * q, axis=1)
                    t = inv_a * np.sum(q * e2, axis=1)
                    hit = valid & (u >= -eps) & (u <= 1.0 + eps) & (v >= -eps) & ((u + v) <= 1.0 + eps) & (t >= -eps) & (t <= 1.0 + eps)
                    if np.any(hit):
                        return True
            if np.any(coplanar_mask):
                if _coplanar_pair_hits(ca[coplanar_mask], cb[coplanar_mask], eps=eps):
                    return True
    return False


def _point_in_tris(pt: np.ndarray, tris: np.ndarray) -> bool:
    """Parity (+X,+0.17Y,+0.13Z skew) ray-triangle odd/even test for closed-mesh containment."""
    if len(tris) == 0:
        return False
    d = np.array([1.0, 0.173205, 0.1319], dtype=np.float64)
    v0 = tris[:, 0, :]
    e1 = tris[:, 1, :] - v0
    e2 = tris[:, 2, :] - v0
    h = np.cross(d[None, :], e2)
    a = np.sum(h * e1, axis=1)
    valid = np.abs(a) > 1e-10
    if not np.any(valid):
        return False
    f = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)
    s = pt[None, :] - v0
    u = f * np.sum(s * h, axis=1)
    q = np.cross(s, e1)
    v = f * np.sum(d[None, :] * q, axis=1)
    t = f * np.sum(e2 * q, axis=1)
    hits = valid & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & ((u + v) <= 1.0) & (t > 1e-7)
    return (int(np.sum(hits)) % 2) == 1


def _world_aabb_of_pose(mesh_data: dict[str, Any], pose: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    b0, b1 = mesh_data["bounds_local"]
    xs = [b0[0], b1[0]]
    ys = [b0[1], b1[1]]
    zs = [b0[2] * pose["scale_z"], b1[2] * pose["scale_z"]]
    c = math.cos(pose["rot_y"])
    s = math.sin(pose["rot_y"])
    pts = []
    for lx in xs:
        for ly in ys:
            for lz in zs:
                pts.append([pose["x3"] + lx * c + lz * s, pose["y3"] + ly, pose["z3"] - lx * s + lz * c])
    arr = np.array(pts, dtype=np.float64)
    return arr.min(axis=0), arr.max(axis=0)


def _filtered_world_tris(mesh_data: dict[str, Any], pose: dict[str, float], ov_min: np.ndarray, ov_max: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Losslessly filter local triangles overlapping ov_box in world space BEFORE transforming."""
    c = math.cos(pose["rot_y"])
    s = math.sin(pose["rot_y"])
    sz = max(1e-6, pose["scale_z"])
    corners_w = np.array(
        [
            [x, y, z]
            for x in (ov_min[0] - eps, ov_max[0] + eps)
            for y in (ov_min[1] - eps, ov_max[1] + eps)
            for z in (ov_min[2] - eps, ov_max[2] + eps)
        ],
        dtype=np.float64,
    )
    dx = corners_w[:, 0] - pose["x3"]
    dy = corners_w[:, 1] - pose["y3"]
    dz = corners_w[:, 2] - pose["z3"]
    # Inverse rotation.y(rot_y)
    lx = dx * c - dz * s
    lz = (dx * s + dz * c) / sz
    loc_pts = np.column_stack([lx, dy, lz])
    l_min = loc_pts.min(axis=0)
    l_max = loc_pts.max(axis=0)
    mask = np.all(mesh_data["tri_lmax"] >= l_min, axis=1) & np.all(mesh_data["tri_lmin"] <= l_max, axis=1)
    sel = mesh_data["tris_local"][mask]
    if len(sel) == 0:
        return np.empty((0, 3, 3), dtype=np.float64)
    flat = sel.reshape(-1, 3)
    fx = flat[:, 0]
    fy = flat[:, 1]
    fz = flat[:, 2] * pose["scale_z"]
    wx = pose["x3"] + fx * c + fz * s
    wy = pose["y3"] + fy
    wz = pose["z3"] - fx * s + fz * c
    return np.column_stack([wx, wy, wz]).reshape(-1, 3, 3)


def _meshes_intersect_poses_exact(ma: dict[str, Any], pa: dict[str, float], mb: dict[str, Any], pb: dict[str, float], eps: float = 1e-6) -> bool:
    """Fast lossless pose+mesh intersection: local-AABB pre-filter + exact MT + containment."""
    a0, a1 = _world_aabb_of_pose(ma, pa)
    b0, b1 = _world_aabb_of_pose(mb, pb)
    ov0 = np.maximum(a0, b0) - eps
    ov1 = np.minimum(a1, b1) + eps
    if np.any(ov1 < ov0):
        return False
    ta = _filtered_world_tris(ma, pa, ov0, ov1)
    tb = _filtered_world_tris(mb, pb, ov0, ov1)
    if _triangles_intersect_mt(ta, tb, eps=eps):
        return True
    # Containment fallback when one full AABB sits strictly inside the other
    if (np.all(b0 >= a0 - eps) and np.all(b1 <= a1 + eps)):
        wva = _transform_mesh_world(ma, pa)
        pt_b = _transform_mesh_world({"vertices": mb["vertices"][:1]}, pb)[0]
        if _point_in_tris(pt_b, wva[ma["faces"]]):
            return True
    if (np.all(a0 >= b0 - eps) and np.all(a1 <= b1 + eps)):
        wvb = _transform_mesh_world(mb, pb)
        pt_a = _transform_mesh_world({"vertices": ma["vertices"][:1]}, pa)[0]
        if _point_in_tris(pt_a, wvb[mb["faces"]]):
            return True
    return False


def _meshes_intersect_exact(tris_a: np.ndarray, tris_b: np.ndarray, eps: float = 1e-6) -> bool:
    """Full mesh intersection: lossless triangle crossing + coplanar overlap + nested containment."""
    if _triangles_intersect_mt(tris_a, tris_b, eps=eps):
        return True
    if len(tris_a) == 0 or len(tris_b) == 0:
        return False
    a_min, a_max = tris_a.reshape(-1, 3).min(axis=0), tris_a.reshape(-1, 3).max(axis=0)
    b_min, b_max = tris_b.reshape(-1, 3).min(axis=0), tris_b.reshape(-1, 3).max(axis=0)
    if np.all(b_min >= a_min - eps) and np.all(b_max <= a_max + eps):
        if _point_in_tris(tris_b[0, 0], tris_a):
            return True
    if np.all(a_min >= b_min - eps) and np.all(a_max <= b_max + eps):
        if _point_in_tris(tris_a[0, 0], tris_b):
            return True
    return False


def _lerp_angle_deg(a: float, b: float, alpha: float) -> float:
    diff = ((b - a + 180.0) % 360.0) - 180.0
    return a + diff * alpha


def _shortest_angle_diff_rad(a: float, b: float) -> float:
    diff = ((b - a + math.pi) % (2.0 * math.pi)) - math.pi
    if diff < -math.pi:
        diff += 2.0 * math.pi
    return diff


def interpolate_frame_poses(
    prev_vehs: list[dict[str, Any]],
    curr_vehs: list[dict[str, Any]],
    prev_peds: list[dict[str, Any]],
    curr_peds: list[dict[str, Any]],
    alpha: float,
) -> tuple[list[tuple[dict[str, Any], dict[str, float]]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Exact center-before-interpolation matching vehicles.ts (x3,z3,rotY) and pedestrians.ts."""
    prev_p_map = {v["id"]: sumo_to_three_pose(v) for v in prev_vehs}
    out_poses: list[tuple[dict[str, Any], dict[str, float]]] = []
    rot_jumps: list[dict[str, Any]] = []
    for cv in curr_vehs:
        cp = sumo_to_three_pose(cv)
        pp = prev_p_map.get(cv["id"])
        if pp and math.hypot(cp["x3"] - pp["x3"], cp["z3"] - pp["z3"]) < 35.0:
            d_rad = _shortest_angle_diff_rad(pp["rot_y"], cp["rot_y"])
            if abs(math.degrees(d_rad)) > 65.0:
                rot_jumps.append({"veh_id": cv["id"], "d_deg": round(abs(math.degrees(d_rad)), 2)})
            ip = {
                **cp,
                "x3": pp["x3"] + (cp["x3"] - pp["x3"]) * alpha,
                "z3": pp["z3"] + (cp["z3"] - pp["z3"]) * alpha,
                "rot_y": pp["rot_y"] + d_rad * alpha,
            }
            out_poses.append((cv, ip))
        else:
            out_poses.append((cv, cp))

    prev_pmap = {p["id"]: p for p in prev_peds}
    interp_p: list[dict[str, Any]] = []
    for cp in curr_peds:
        pp = prev_pmap.get(cp["id"])
        if pp and math.hypot(cp["x"] - pp["x"], cp["y"] - pp["y"]) < 12.0:
            interp_p.append(
                {
                    **cp,
                    "x": pp["x"] + (cp["x"] - pp["x"]) * alpha,
                    "y": pp["y"] + (cp["y"] - pp["y"]) * alpha,
                    "angle": _lerp_angle_deg(pp["angle"], cp["angle"], alpha),
                }
            )
        else:
            interp_p.append(cp)
    return out_poses, interp_p, rot_jumps


def check_frame_3d_collisions(
    meshes: dict[str, dict[str, Any]],
    vehicles: list[dict[str, Any]],
    pedestrians: list[dict[str, Any]],
    sim_t: float,
    signals_snapshot: dict[str, Any],
    eval_source: str = "snapshot",
    precomputed_poses: list[tuple[dict[str, Any], dict[str, float]]] | None = None,
) -> dict[str, Any]:
    poses = precomputed_poses if precomputed_poses is not None else [(vs, sumo_to_three_pose(vs)) for vs in vehicles]
    obb_overlaps = []
    glb_intersections = []
    ped_veh_intersections = []
    min_long_gap = float("inf")
    min_lat_gap = float("inf")

    n = len(poses)
    if n >= 2:
        xs = np.array([p["x3"] for _, p in poses], dtype=np.float64)
        zs = np.array([p["z3"] for _, p in poses], dtype=np.float64)
        ws = np.array([p["width"] for _, p in poses], dtype=np.float64)
        ls = np.array([p["length"] for _, p in poses], dtype=np.float64)
        rs = np.array([p["rot_y"] for _, p in poses], dtype=np.float64)
        cs = np.abs(np.cos(rs))
        ss = np.abs(np.sin(rs))
        hxs = 0.5 * (ws * cs + ls * ss) + 1.6
        hzs = 0.5 * (ws * ss + ls * cs) + 1.6
        aabb_ov = (
            (np.abs(xs[:, None] - xs[None, :]) <= (hxs[:, None] + hxs[None, :]))
            & (np.abs(zs[:, None] - zs[None, :]) <= (hzs[:, None] + hzs[None, :]))
            & (np.arange(n)[:, None] < np.arange(n)[None, :])
        )
        iu, ju = np.where(aabb_ov)
        for i, j in zip(iu.tolist(), ju.tolist()):
            va, pa = poses[i]
            vb, pb = poses[j]
            ov, pen, lg, wg = _sat_obb_overlap_and_gaps(pa, pb)
            if abs(lg) < abs(min_long_gap):
                min_long_gap = lg
            if abs(wg) < abs(min_lat_gap):
                min_lat_gap = wg
            if ov:
                pair_rec = {
                    "t": round(sim_t, 2),
                    "veh_a": va["id"],
                    "type_a": va["type"],
                    "road_a": va.get("road_id", ""),
                    "veh_b": vb["id"],
                    "type_b": vb["type"],
                    "road_b": vb.get("road_id", ""),
                    "penetration_m": round(pen, 4),
                    "eval_source": eval_source,
                    "signals": {
                        j: {"phase": s["phase"], "stage": s["stage"], "state": s["state"]}
                        if isinstance(s, dict) else s
                        for j, s in signals_snapshot.items()
                    },
                }
                obb_overlaps.append(pair_rec)
                ma = meshes[pa["model_key"]]
                mb = meshes[pb["model_key"]]
                if _meshes_intersect_poses_exact(ma, pa, mb, pb):
                    glb_intersections.append(pair_rec)

    if pedestrians and n >= 1:
        vxs = np.array([p["x3"] for _, p in poses], dtype=np.float64)
        vzs = np.array([p["z3"] for _, p in poses], dtype=np.float64)
        vls = np.array([p["length"] + 2.0 for _, p in poses], dtype=np.float64)
        pxs = np.array([float(pd["x"]) for pd in pedestrians], dtype=np.float64)
        pzs = np.array([-float(pd["y"]) for pd in pedestrians], dtype=np.float64)
        pd2 = (pxs[:, None] - vxs[None, :]) ** 2 + (pzs[:, None] - vzs[None, :]) ** 2
        pi, vi = np.where(pd2 <= vls[None, :] ** 2)
        pm = meshes.get("pedestrian")
        for p_idx, v_idx in zip(pi.tolist(), vi.tolist()):
            pd = pedestrians[p_idx]
            vs, vp = poses[v_idx]
            ped_pose = {
                "x3": float(pd["x"]),
                "y3": 0.22,
                "z3": -float(pd["y"]),
                "rot_y": -math.radians(float(pd["angle"])) + math.pi,
                "scale_z": 1.0,
                "width": 0.42,
                "height": 1.52,
                "length": 0.24,
            }
            ov, pen, _, _ = _sat_obb_overlap_and_gaps(ped_pose, vp)
            if ov:
                hit_mesh = True
                if pm is not None:
                    ma = meshes[vp["model_key"]]
                    hit_mesh = _meshes_intersect_poses_exact(ma, vp, pm, ped_pose)
                if hit_mesh:
                    ped_veh_intersections.append(
                        {
                            "t": round(sim_t, 2),
                            "ped_id": pd["id"],
                            "veh_id": vs["id"],
                            "veh_type": vs["type"],
                            "penetration_m": round(pen, 4),
                            "eval_source": eval_source,
                        }
                    )

    return {
        "obb_overlaps": obb_overlaps,
        "glb_intersections": glb_intersections,
        "ped_veh_intersections": ped_veh_intersections,
        "min_long_gap_m": round(min_long_gap, 4) if min_long_gap < 1e6 else None,
        "min_lat_gap_m": round(min_lat_gap, 4) if min_lat_gap < 1e6 else None,
    }


def check_interpolated_subframes(
    meshes: dict[str, dict[str, Any]],
    prev_vehs: list[dict[str, Any]],
    curr_vehs: list[dict[str, Any]],
    prev_peds: list[dict[str, Any]],
    curr_peds: list[dict[str, Any]],
    t_prev: float,
    t_curr: float,
    playback_speed: float,
    signals_snapshot: dict[str, Any],
) -> dict[str, Any]:
    """Interpolate frames identically to vehicles.ts/pedestrians.ts (center-before-interpolation)."""
    n_sub = max(2, min(5, int(round(2 * max(1.0, playback_speed / 2.5)))))
    rot_jumps = []
    worst_obb = []
    worst_glb = []
    worst_pv = []

    for k in range(1, n_sub):
        alpha = k / n_sub
        poses_i, interp_p, rj = interpolate_frame_poses(prev_vehs, curr_vehs, prev_peds, curr_peds, alpha)
        if k == 1:
            for item in rj:
                rot_jumps.append({"t": t_curr, **item})
        res = check_frame_3d_collisions(
            meshes, curr_vehs, interp_p, t_prev + alpha * (t_curr - t_prev),
            signals_snapshot, eval_source="interpolated", precomputed_poses=poses_i,
        )
        worst_obb.extend(res["obb_overlaps"])
        worst_glb.extend(res["glb_intersections"])
        worst_pv.extend(res["ped_veh_intersections"])
    return {
        "rotation_path_errors": rot_jumps,
        "interp_obb_overlaps": worst_obb,
        "interp_glb_intersections": worst_glb,
        "interp_ped_veh_intersections": worst_pv,
    }


def _write_blocker_acceptance_route() -> Path:
    p = ROOT / "sumo_net" / "v2" / "tmp" / "phase3_blocker_acceptance.rou.xml"
    xml = """<routes>
    <route id="r_w_e" edges="W1_to_J1 J1_to_J2 J2_to_E3"/>
    <route id="r_w_s" edges="W1_to_J1 J1_to_J4 J4_to_S4"/>
    <route id="r_w_n" edges="W1_to_J1 J1_to_N1"/>
    <route id="r_n_e" edges="N1_to_J1 J1_to_J2 J2_to_J3 J3_to_E3"/>
    <route id="r_n_s" edges="N1_to_J1 J1_to_J4 J4_to_S4"/>
    <route id="r_e_n" edges="J2_to_J1 J1_to_N1"/>
    <route id="r_s_e" edges="J4_to_J1 J1_to_J2 J2_to_E3"/>
    <route id="r_s_w" edges="J4_to_J1 J1_to_W1"/>
    <!-- Two turning buses side by side & rear overhang test on J1 -->
    <vehicle id="bus_w_turn_n_1" type="bus" route="r_w_n" depart="0.0" departLane="1" departPos="220.0" departPosLat="left"/>
    <vehicle id="bus_w_turn_n_2" type="bus" route="r_w_n" depart="1.0" departLane="1" departPos="200.0" departPosLat="right"/>
    <vehicle id="bus_n_turn_e_1" type="bus" route="r_n_e" depart="0.5" departLane="1" departPos="220.0" departPosLat="left"/>
    <!-- Mixed traffic lateral squeeze: 2W, auto, car, ambulance at varied lateral positions -->
    <vehicle id="mix_auto_1" type="auto_rickshaw" route="r_w_s" depart="2.0" departLane="1" departPos="235.0" departPosLat="left"/>
    <vehicle id="mix_2w_1" type="two_wheeler" route="r_w_n" depart="2.2" departLane="1" departPos="238.0" departPosLat="center"/>
    <vehicle id="mix_car_1" type="car" route="r_w_s" depart="2.5" departLane="1" departPos="210.0" departPosLat="right"/>
    <vehicle id="amb_behind_blocker" type="ambulance" route="r_w_n" depart="4.0" departLane="1" departPos="185.0" departPosLat="center"/>
    <!-- Opposing / full-width turn flow -->
    <flow id="bg_cars" type="car" route="r_s_e" begin="0" end="240" period="7" departLane="1" departPosLat="random"/>
    <flow id="bg_2w" type="two_wheeler" route="r_n_s" begin="0" end="240" period="5" departLane="1" departPosLat="random"/>
    <flow id="bg_bus" type="bus" route="r_s_w" begin="5" end="240" period="16" departLane="1" departPosLat="random"/>
</routes>
"""
    # Fix r_w_e route typo (J2_to_E3 doesn't exist; use J2_to_J3 J3_to_E3)
    xml = xml.replace("J2_to_E3", "J2_to_J3 J3_to_E3")
    p.write_text(xml, encoding="utf-8")
    return p


def _summarize_episodes(events: list[dict[str, Any]], key_a: str, key_b: str, dt_sample: float) -> tuple[int, float]:
    """Group frame hits into distinct collision episodes and compute total penetration duration (s)."""
    by_pair: dict[tuple[str, str], list[float]] = {}
    for ev in events:
        a, b = str(ev[key_a]), str(ev[key_b])
        pair = (a, b) if a <= b else (b, a)
        by_pair.setdefault(pair, []).append(float(ev["t"]))
    episodes = 0
    total_dur = 0.0
    gap_tol = max(0.3, dt_sample * 1.5)
    for ts in by_pair.values():
        ts = sorted(set(ts))
        if not ts:
            continue
        episodes += 1
        ep_start = ts[0]
        prev = ts[0]
        for t in ts[1:]:
            if t - prev > gap_tol:
                total_dur += max(dt_sample, prev - ep_start + dt_sample)
                episodes += 1
                ep_start = t
            prev = t
        total_dur += max(dt_sample, prev - ep_start + dt_sample)
    return episodes, round(total_dur, 2)


def run_scenario_collision_audit(
    meshes: dict[str, dict[str, Any]],
    rou_path: Path,
    scenario: str,
    action_mode: str = "comb_24p",
    dt: float = 0.25,
    duration_s: float = 120.0,
    playback_speed: float = 5.0,
    phase_cycle: list[int] | None = None,
    vtypes_file: Path = VTYPES_ADD_XML,
    vtypes_label: str = "orig",
) -> dict[str, Any]:
    env = IndianTrafficEnvV2(
        rou_path,
        action_mode=action_mode,
        dt=dt,
        seed=15,
        scenario=scenario,
        vtypes_file=vtypes_file,
    )
    env.reset()
    cycle = phase_cycle or list(env.allowed_phases)

    all_obb = []
    all_glb = []
    all_pv = []
    all_rot_jumps = []
    min_long = float("inf")
    min_lat = float("inf")
    arrived = 0

    steps = int(duration_s / 5.0)
    prev_vehs: list[dict[str, Any]] = []
    prev_peds: list[dict[str, Any]] = []
    prev_t = 0.0
    dt_sample = dt / max(2, min(5, int(round(2 * max(1.0, playback_speed / 2.5)))))

    for si in range(steps):
        p = cycle[si % len(cycle)]
        acts = {jid: cycle[(si + ji) % len(cycle)] for ji, jid in enumerate(JUNCTION_IDS)} if len(cycle) > 1 else {jid: p for jid in JUNCTION_IDS}
        env._substep_history.clear()
        snap = env.step(acts, record_substeps=True)
        arrived += sum(int(h.get("arrived", 0)) for h in env._substep_history)
        pmap = {jid: st["phase"] for jid, st in snap["signals"].items()}
        for h in env._substep_history:
            res = check_frame_3d_collisions(meshes, h["vehicles"], h["pedestrians"], h["t"], h["signals"], eval_source="snapshot")
            all_obb.extend(res["obb_overlaps"])
            all_glb.extend(res["glb_intersections"])
            all_pv.extend(res["ped_veh_intersections"])
            if res["min_long_gap_m"] is not None and abs(res["min_long_gap_m"]) < abs(min_long):
                min_long = res["min_long_gap_m"]
            if res["min_lat_gap_m"] is not None and abs(res["min_lat_gap_m"]) < abs(min_lat):
                min_lat = res["min_lat_gap_m"]
            if prev_vehs:
                ires = check_interpolated_subframes(
                    meshes, prev_vehs, h["vehicles"], prev_peds, h["pedestrians"],
                    prev_t, h["t"], playback_speed, h["signals"],
                )
                all_rot_jumps.extend(ires["rotation_path_errors"])
                all_obb.extend(ires["interp_obb_overlaps"])
                all_glb.extend(ires["interp_glb_intersections"])
                all_pv.extend(ires["interp_ped_veh_intersections"])
            prev_vehs = h["vehicles"]
            prev_peds = h["pedestrians"]
            prev_t = h["t"]

    final_safety = env.snapshot()["safety"]
    env.close()
    obb_eps, obb_dur = _summarize_episodes(all_obb, "veh_a", "veh_b", dt_sample)
    glb_eps, glb_dur = _summarize_episodes(all_glb, "veh_a", "veh_b", dt_sample)
    pv_eps, pv_dur = _summarize_episodes(all_pv, "ped_id", "veh_id", dt_sample)
    return {
        "scenario": scenario,
        "vtypes_label": vtypes_label,
        "action_mode": action_mode,
        "dt": dt,
        "duration_s": duration_s,
        "playback_speed": playback_speed,
        "throughput_veh": arrived,
        "channels": {
            "1_sumo_lane_gap_collisions": final_safety["sumo_lane_gap_collisions"],
            "2_sumo_junction_collisions": final_safety["sumo_junction_collisions"],
            "3_threejs_obb_overlaps": len(all_obb),
            "4_threejs_glb_mesh_intersections": len(all_glb),
            "5_ped_veh_mesh_intersections": len(all_pv),
        },
        "episodes_and_duration": {
            "obb_episodes": obb_eps,
            "obb_penetration_dur_s": obb_dur,
            "glb_episodes": glb_eps,
            "glb_penetration_dur_s": glb_dur,
            "ped_veh_episodes": pv_eps,
            "ped_veh_dur_s": pv_dur,
        },
        "explained_collisions": final_safety["explained_collisions"],
        "unexplained_collisions": final_safety["unexplained_collisions"],
        "teleports": final_safety["teleports"],
        "veh_pose_jumps": final_safety["veh_pose_jumps"],
        "rotation_path_errors": len(all_rot_jumps),
        "sample_rot_errors": all_rot_jumps[:3],
        "ped_entered_dont_walk": final_safety["ped_entered_dont_walk"],
        "ped_entered_clearance": final_safety["ped_entered_clearance"],
        "veh_entered_occupied_crossing": final_safety["veh_entered_occupied_crossing"],
        "min_long_gap_m": min_long if min_long < 1e6 else None,
        "min_lat_gap_m": min_lat if min_lat < 1e6 else None,
        "sample_obb_conflict": all_obb[:3],
        "sample_glb_conflict": all_glb[:3],
    }


def main() -> None:
    dims_audit = audit_sumo_vs_glb_dimensions()
    meshes = load_normalized_vehicle_meshes()
    blocker_rou = _write_blocker_acceptance_route()
    damped_xml = ROOT / "sumo_net" / "v2" / "vtypes_v2_damped.add.xml"
    strict_xml = ROOT / "sumo_net" / "v2" / "vtypes_v2_strict.add.xml"

    configs = [
        ("orig", VTYPES_ADD_XML),
        ("damped_balanced", damped_xml),
        ("damped_strict", strict_xml),
    ]
    runs = []
    # Core 4 acceptance checks on orig + SL2015 damping comparison on bus_stop & mixed_blocker_acceptance
    for label, vxml in configs:
        r_blk = run_scenario_collision_audit(
            meshes, blocker_rou, "mixed_blocker_acceptance", "comb_24p", 0.25, 90.0, 1.0,
            vtypes_file=vxml, vtypes_label=label,
        )
        print(f"DONE mixed_blocker ({label}): eps={r_blk['episodes_and_duration']} thru={r_blk['throughput_veh']}", flush=True)
        runs.append(r_blk)
        r_bus = run_scenario_collision_audit(
            meshes, ROOT / "sumo_net" / "v2" / "demand_v2" / "bus_stop_s0_3600s.rou.xml", "bus_stop", "new_16p", 0.25, 90.0, 5.0,
            vtypes_file=vxml, vtypes_label=label,
        )
        print(f"DONE bus_stop ({label}): eps={r_bus['episodes_and_duration']} thru={r_bus['throughput_veh']}", flush=True)
        runs.append(r_bus)

    r_10x = run_scenario_collision_audit(
        meshes, blocker_rou, "mixed_blocker_speed10x", "base_8p", 1.0, 90.0, 10.0,
        vtypes_file=VTYPES_ADD_XML, vtypes_label="orig",
    )
    print(f"DONE mixed_blocker_speed10x (orig): rot_err={r_10x['rotation_path_errors']} eps={r_10x['episodes_and_duration']}", flush=True)
    runs.append(r_10x)

    r_ped = run_scenario_collision_audit(
        meshes, ROOT / "sumo_net" / "v2" / "demand_v2" / "ped_market_s15_3600s.rou.xml", "ped_market", "comb_24p", 1.0, 90.0, 0.25,
        vtypes_file=damped_xml, vtypes_label="damped_balanced",
    )
    print(f"DONE ped_market (damped): eps={r_ped['episodes_and_duration']} ped_dw={r_ped['ped_entered_dont_walk']}", flush=True)
    runs.append(r_ped)

    out = {
        "sumo_vs_glb_dims": dims_audit,
        "glb_triangle_counts": {k: v["n_triangles"] for k, v in meshes.items()},
        "collision_acceptance_runs": runs,
    }
    report_path = ROOT / "sumo_net" / "v2" / "phase3_collision_report.json"
    report_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved updated Phase 3 + SL2015 damping report to {report_path}", flush=True)


if __name__ == "__main__":
    main()
