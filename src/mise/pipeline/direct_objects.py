"""Lean Stage 1 -> Stage 2: extract room objects directly from Stage 1's metric depth + labels.

Bypasses the 2.5-hour Gaussian splat training stage (splat_flow.py) by unprojecting Stage 1's
per-frame metric depth maps (Depth Anything 3 / MapAnything) and semantic labels (Mask2Former)
into a voxel-filtered, labelled 3D point cloud in the scene frame, then running the same
instance clustering, oriented bounding box extraction, and settling logic as ``objects.py``.

Cuts video-to-editable-scene turnaround from ~2.5 hours to a few minutes while keeping full
3DGS training available as an optional reference backdrop.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import objects as obj_mod
from . import ply


def unproject_labelled_points(
    cameras: list[dict],
    depth: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    frames: dict[str, np.ndarray] | None = None,
    *,
    depth_scale: float = 1.0,
    stride: int = 4,
    max_dist: float = 5.5,
    voxel_m: float = 0.03,
) -> tuple[ply.Splat, np.ndarray]:
    """Unproject metric depth maps + per-pixel semantic labels into a deduplicated 3D point set.

    Returns ``(Splat(xyz, f_dc), cls_ids)`` compatible with ``objects.find_objects``.
    """
    pts_all, cols_all, cls_all = [], [], []
    for cam in cameras:
        name = cam["name"]
        if name not in depth or name not in labels:
            continue
        dm = np.asarray(depth[name], np.float32) * float(depth_scale)
        lab = np.asarray(labels[name])
        dh, dw = dm.shape[:2]
        lh, lw = lab.shape[:2]
        W, H = cam["size"]
        K = np.asarray(cam["K"], np.float64)
        w2c = np.asarray(cam["w2c"], np.float64)
        R = w2c[:3, :3]
        t = w2c[:3, 3]

        ys = np.arange(0, dh, stride)
        xs = np.arange(0, dw, stride)
        gx, gy = np.meshgrid(xs, ys)
        z = dm[gy, gx]
        ok = np.isfinite(z) & (z > 0.25) & (z < max_dist)
        if not ok.any():
            continue
        gx, gy, z = gx[ok], gy[ok], z[ok].astype(np.float64)
        u = (gx + 0.5) * (W / dw)
        v = (gy + 0.5) * (H / dh)
        xc = (u - K[0, 2]) * z / K[0, 0]
        yc = (v - K[1, 2]) * z / K[1, 1]
        Pc = np.stack([xc, yc, z], axis=1)
        Pw = (Pc - t) @ R  # R^T (Pc - t)

        li = np.clip((gy * lh / dh).astype(int), 0, lh - 1)
        lj = np.clip((gx * lw / dw).astype(int), 0, lw - 1)
        cl = lab[li, lj].astype(np.int32)

        if frames is not None and name in frames:
            im = frames[name]
            ih, iw = im.shape[:2]
            ii = np.clip((gy * ih / dh).astype(int), 0, ih - 1)
            jj = np.clip((gx * iw / dw).astype(int), 0, iw - 1)
            rgb = im[ii, jj].astype(np.float32)
            if rgb.max() > 1.5:
                rgb = rgb / 255.0
        else:
            rgb = np.full((len(Pw), 3), 0.65, np.float32)

        pts_all.append(Pw.astype(np.float32))
        cols_all.append(rgb)
        cls_all.append(cl)

    if not pts_all:
        return ply.Splat(xyz=np.zeros((0, 3), np.float32)), np.zeros(0, np.int32)

    X = np.concatenate(pts_all, axis=0)
    C = np.concatenate(cols_all, axis=0)
    L = np.concatenate(cls_all, axis=0)

    # Fast 3D voxel deduplication (keeps one representative point per voxel_m cube)
    if voxel_m > 0 and len(X) > 0:
        vox = np.floor(X / voxel_m).astype(np.int64)
        # Pack voxel keys into structured bytes for O(N log N) unique
        _, keep = np.unique(vox, axis=0, return_index=True)
        X, C, L = X[keep], C[keep], L[keep]

    n = len(X)
    sp = ply.Splat(
        xyz=X,
        f_dc=((C - 0.5) / ply.SH_C0).astype(np.float32),
        opacity=np.full(n, 4.0, np.float32),
        scale=np.full((n, 3), np.log(max(voxel_m * 0.7, 0.015)), np.float32),
        rot=np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)).astype(np.float32),
    )
    return sp, L


def extract_direct_objects(
    scene_dir: Path,
    cameras: list[dict],
    depth: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    classes: list[str],
    frames: dict[str, np.ndarray] | None = None,
    *,
    depth_scale: float = 1.0,
    stride: int = 4,
    voxel_m: float = 0.03,
    min_points: int = 40,
) -> dict:
    """Populate a scene's movable objects & fixtures directly from Stage 1 depth + labels (no 3DGS)."""
    from ..scene.models import Dims, Pose, Scene, SceneObject

    scene_dir = Path(scene_dir)
    scene = Scene.model_validate_json((scene_dir / "scene.json").read_text())
    sp, cls = unproject_labelled_points(
        cameras, depth, labels, frames, depth_scale=depth_scale, stride=stride, voxel_m=voxel_m,
    )
    rooms = [np.asarray(s.polygon, float) for s in scene.room.space_list()]
    found = obj_mod.find_objects(sp, cls, classes, rooms, min_gaussians=min_points)

    obj_dir = scene_dir / "objects"
    obj_dir.mkdir(exist_ok=True)
    counts: dict[str, int] = {}
    built: list[SceneObject] = []
    for f in found:
        counts[f.kind] = counts.get(f.kind, 0) + 1
        oid = f"scan_{f.kind}_{counts[f.kind]}"
        _, category, fixture = obj_mod.KINDS[f.kind]
        name = (obj_mod.FIXTURE_NAMES.get(f.main) if fixture else None) or obj_mod.NAMES[f.kind]
        if counts[f.kind] > 1:
            name = f"{name} {counts[f.kind]}"
        sub = sp.subset(np.isin(np.arange(len(sp)), f.members))
        z_base = 0.0 if f.box.z0 < 0.45 else f.box.z0
        cx, cy = float(f.box.center[0]), float(f.box.center[1])
        sub = ply.transform(sub, t=-np.array([cx, cy, z_base]))
        sub = ply.transform(sub, R=ply.rot_z(-f.box.yaw))
        rel = f"objects/{oid}.ply"
        ply.write_ply(scene_dir / rel, sub)
        built.append(SceneObject(
            id=oid,
            name=name,
            category=category,
            asset=rel,
            asset_kind="splat",
            pose=Pose(x=round(cx, 4), y=round(cy, 4), z=round(z_base, 4), yaw=round(f.box.yaw, 1)),
            dims=Dims(w=round(max(f.box.w, 0.05), 3), d=round(max(f.box.d, 0.05), 3),
                      h=round(max(f.box.z0 + f.box.h - z_base, 0.05), 3)),
            support="floor" if z_base == 0.0 else "floor",
            source="scanned",
            locked=fixture,
            fixture=fixture,
            warnings=["direct Stage 1 extraction (no 3DGS training); swap for GLB or Idol mesh for crisp views"],
        ))
    scene.objects = built
    (scene_dir / "scene.json").write_text(scene.model_dump_json(indent=2))
    return {
        "objects": len(built),
        "fixtures": sum(o.fixture for o in built),
        "by_kind": counts,
        "points": len(sp),
    }
