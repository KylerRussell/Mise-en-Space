"""Pure-Python minimal glTF 2.0 binary (.glb) writer for textured PBR meshes.

Produces canonical Mise-en-Space coordinates directly (z up, footprint centered on x/y,
base at z = 0, width along +x, depth along +y, front +y) so both Three.js GLTFLoader and
``products.mesh.read_glb_positions`` read the exact metric extents with no extra transform.
"""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np


def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def write_textured_box_glb(
    path: str | Path,
    dims: tuple[float, float, float],
    top_image: bytes | None = None,
    *,
    mime_type: str = "image/jpeg",
    base_color: tuple[float, float, float, float] = (0.82, 0.80, 0.76, 1.0),
    roughness: float = 0.92,
    metallic: float = 0.0,
) -> Path:
    """Write a canonical z-up PBR box GLB (width w along x, depth d along y, height h along z).

    When ``top_image`` is supplied, the top face (+z) carries the embedded texture (ideal for
    rugs, runners, mats, and flat artworks) while the thin edges use ``base_color``.
    """
    w, d, h = (float(dims[0]), float(dims[1]), float(dims[2]))
    hx, hy = w / 2.0, d / 2.0

    # 6 faces x 4 vertices = 24 vertices (separate normals & UVs per face)
    # Face 0: top (+z), Face 1: bottom (-z), Face 2-5: sides
    pos = np.array([
        # top (+z): u goes -x -> +x, v=0 at far (+y), v=1 at near (-y)
        [-hx,  hy, h], [ hx,  hy, h], [ hx, -hy, h], [-hx, -hy, h],
        # bottom (-z)
        [-hx, -hy, 0], [ hx, -hy, 0], [ hx,  hy, 0], [-hx,  hy, 0],
        # front (+y)
        [-hx,  hy, 0], [ hx,  hy, 0], [ hx,  hy, h], [-hx,  hy, h],
        # back (-y)
        [ hx, -hy, 0], [-hx, -hy, 0], [-hx, -hy, h], [ hx, -hy, h],
        # right (+x)
        [ hx,  hy, 0], [ hx, -hy, 0], [ hx, -hy, h], [ hx,  hy, h],
        # left (-x)
        [-hx, -hy, 0], [-hx,  hy, 0], [-hx,  hy, h], [-hx, -hy, h],
    ], dtype=np.float32)

    nrm = np.array([
        *([[0, 0, 1]] * 4),
        *([[0, 0, -1]] * 4),
        *([[0, 1, 0]] * 4),
        *([[0, -1, 0]] * 4),
        *([[1, 0, 0]] * 4),
        *([[-1, 0, 0]] * 4),
    ], dtype=np.float32)

    uv = np.tile(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32), (6, 1))

    top_idx = np.array([0, 2, 1, 0, 3, 2], dtype=np.uint16)
    side_idx_list = []
    for f in range(1, 6):
        b = f * 4
        side_idx_list.extend([b, b + 1, b + 2, b, b + 2, b + 3])
    side_idx = np.array(side_idx_list, dtype=np.uint16)

    bin_parts: list[bytes] = []
    buffer_views: list[dict] = []

    def add_view(raw: bytes, target: int | None = None) -> int:
        offset = sum(len(p) for p in bin_parts)
        padded = _pad4(raw)
        bin_parts.append(padded)
        bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        buffer_views.append(bv)
        return len(buffer_views) - 1

    bv_pos = add_view(pos.tobytes(), 34962)
    bv_nrm = add_view(nrm.tobytes(), 34962)
    bv_uv = add_view(uv.tobytes(), 34962)
    bv_top = add_view(top_idx.tobytes(), 34963)
    bv_side = add_view(side_idx.tobytes(), 34963)

    accessors = [
        {"bufferView": bv_pos, "componentType": 5126, "count": len(pos), "type": "VEC3",
         "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
        {"bufferView": bv_nrm, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
        {"bufferView": bv_uv, "componentType": 5126, "count": len(uv), "type": "VEC2"},
        {"bufferView": bv_top, "componentType": 5123, "count": len(top_idx), "type": "SCALAR"},
        {"bufferView": bv_side, "componentType": 5123, "count": len(side_idx), "type": "SCALAR"},
    ]

    materials = [{
        "name": "body",
        "pbrMetallicRoughness": {
            "baseColorFactor": list(base_color),
            "roughnessFactor": roughness,
            "metallicFactor": metallic,
        },
        "doubleSided": True,
    }]

    gltf: dict = {
        "asset": {"version": "2.0", "generator": "mise-en-space"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "accessors": accessors,
        "materials": materials,
    }

    top_mat_idx = 0
    if top_image:
        bv_img = add_view(top_image)
        gltf["images"] = [{"bufferView": bv_img, "mimeType": mime_type}]
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
        gltf["textures"] = [{"sampler": 0, "source": 0}]
        materials.append({
            "name": "top_texture",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "roughnessFactor": roughness,
                "metallicFactor": metallic,
            },
            "doubleSided": True,
        })
        top_mat_idx = 1

    gltf["meshes"] = [{
        "primitives": [
            {"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": top_mat_idx},
            {"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 4, "material": 0},
        ]
    }]

    bin_blob = b"".join(bin_parts)
    gltf["buffers"] = [{"byteLength": len(bin_blob)}]
    gltf["bufferViews"] = buffer_views

    json_blob = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    total_len = 12 + 8 + len(json_blob) + 8 + len(bin_blob)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    j_chunk = struct.pack("<II", len(json_blob), 0x4E4F534A) + json_blob
    b_chunk = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(header + j_chunk + b_chunk)
    return out


def flat_glb_from_photo(
    image: bytes,
    listed: tuple[float, float, float],
    out_path: str | Path,
    *,
    max_px: int = 1024,
) -> Path:
    """Turn a top-down rug/mat product photo into a lightweight PBR textured GLB at exact listed dims."""
    from PIL import Image

    im = Image.open(io.BytesIO(image)).convert("RGB")
    a = np.asarray(im, np.float32)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = np.median(border, axis=0)
    mask = np.abs(a - bg).max(axis=2) > 18
    if mask.mean() > 0.05:
        ys, xs = np.nonzero(mask)
        im = im.crop((
            int(np.percentile(xs, 0.5)),
            int(np.percentile(ys, 0.5)),
            int(np.percentile(xs, 99.5)) + 1,
            int(np.percentile(ys, 99.5)) + 1,
        ))
    w, d, h = listed
    if (im.height > im.width) != (d > w):
        im = im.rotate(90, expand=True)
    im.thumbnail((max_px, max_px), Image.LANCZOS)
    edge = np.asarray(im, np.float32).mean(axis=(0, 1)) / 255.0
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return write_textured_box_glb(
        out_path,
        (w, d, max(h, 0.004)),
        buf.getvalue(),
        mime_type="image/jpeg",
        base_color=(float(edge[0]), float(edge[1]), float(edge[2]), 1.0),
        roughness=0.94,
    )


def _box_geom(center: tuple[float, float, float], size: tuple[float, float, float], yaw: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """24-vertex box geometry in canonical Mise Z-up coordinates."""
    import math

    hx, hy, hz = size[0] / 2.0, size[1] / 2.0, size[2] / 2.0
    pos = np.array([
        [-hx,  hy,  hz], [ hx,  hy,  hz], [ hx, -hy,  hz], [-hx, -hy,  hz],  # +z
        [-hx, -hy, -hz], [ hx, -hy, -hz], [ hx,  hy, -hz], [-hx,  hy, -hz],  # -z
        [-hx,  hy, -hz], [ hx,  hy, -hz], [ hx,  hy,  hz], [-hx,  hy,  hz],  # +y
        [ hx, -hy, -hz], [-hx, -hy, -hz], [-hx, -hy,  hz], [ hx, -hy,  hz],  # -y
        [ hx,  hy, -hz], [ hx, -hy, -hz], [ hx, -hy,  hz], [ hx,  hy,  hz],  # +x
        [-hx, -hy, -hz], [-hx,  hy, -hz], [-hx,  hy,  hz], [-hx, -hy,  hz],  # -x
    ], dtype=np.float32)
    nrm = np.array([
        *([[0, 0, 1]] * 4), *([[0, 0, -1]] * 4),
        *([[0, 1, 0]] * 4), *([[0, -1, 0]] * 4),
        *([[1, 0, 0]] * 4), *([[-1, 0, 0]] * 4),
    ], dtype=np.float32)
    uv = np.tile(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32), (6, 1))
    if yaw:
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        pos = pos @ R.T
        nrm = nrm @ R.T
    pos = pos + np.asarray(center, dtype=np.float32)
    idx = []
    for f in range(6):
        b = f * 4
        idx.extend([b, b + 1, b + 2, b, b + 2, b + 3])
    return pos, nrm, uv, np.array(idx, dtype=np.uint16)


def _quad_geom(center: tuple[float, float, float], width: float, height: float, yaw: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single upright display quad facing +local Y (viewer looks from +Y toward -Y, reading left-to-right)."""
    import math

    hw, hh = width / 2.0, height / 2.0
    pos = np.array([
        [ hw, 0.0, -hh],
        [-hw, 0.0, -hh],
        [-hw, 0.0,  hh],
        [ hw, 0.0,  hh],
    ], dtype=np.float32)
    nrm = np.array([[0.0, 1.0, 0.0]] * 4, dtype=np.float32)
    # glTF UV origin is top-left: (0,1)=BL, (1,1)=BR, (1,0)=TR, (0,0)=TL
    uv = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    if yaw:
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        pos = pos @ R.T
        nrm = nrm @ R.T
    pos = pos + np.asarray(center, dtype=np.float32)
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16)
    return pos, nrm, uv, idx


def write_multipart_glb(path: str | Path, parts: list[dict]) -> Path:
    """Write a multi-part canonical Mise Z-up PBR .glb from a list of geometry/material dicts.

    Each part dict has ``pos, nrm, uv, idx`` plus ``color`` (RGBA 0-1), ``roughness``,
    ``metallic``, optional ``emissive`` (RGB 0-1), optional ``image`` (bytes) & ``mime_type``.
    """
    bin_parts: list[bytes] = []
    buffer_views: list[dict] = []
    accessors: list[dict] = []
    materials: list[dict] = []
    images: list[dict] = []
    textures: list[dict] = []
    primitives: list[dict] = []

    def add_view(raw: bytes, target: int | None = None) -> int:
        offset = sum(len(p) for p in bin_parts)
        bin_parts.append(_pad4(raw))
        bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        buffer_views.append(bv)
        return len(buffer_views) - 1

    for i, part in enumerate(parts):
        pos = np.ascontiguousarray(part["pos"], dtype=np.float32)
        nrm = np.ascontiguousarray(part["nrm"], dtype=np.float32)
        uv = np.ascontiguousarray(part["uv"], dtype=np.float32)
        idx = np.ascontiguousarray(part["idx"], dtype=np.uint16)

        bv_p = add_view(pos.tobytes(), 34962)
        bv_n = add_view(nrm.tobytes(), 34962)
        bv_u = add_view(uv.tobytes(), 34962)
        bv_i = add_view(idx.tobytes(), 34963)

        ap = len(accessors)
        accessors.append({"bufferView": bv_p, "componentType": 5126, "count": len(pos), "type": "VEC3",
                          "min": pos.min(0).tolist(), "max": pos.max(0).tolist()})
        an = len(accessors)
        accessors.append({"bufferView": bv_n, "componentType": 5126, "count": len(nrm), "type": "VEC3"})
        au = len(accessors)
        accessors.append({"bufferView": bv_u, "componentType": 5126, "count": len(uv), "type": "VEC2"})
        ai = len(accessors)
        accessors.append({"bufferView": bv_i, "componentType": 5123, "count": len(idx), "type": "SCALAR"})

        mat: dict = {
            "name": f"mat_{i}",
            "pbrMetallicRoughness": {
                "baseColorFactor": list(part.get("color", (0.15, 0.15, 0.17, 1.0))),
                "roughnessFactor": float(part.get("roughness", 0.5)),
                "metallicFactor": float(part.get("metallic", 0.0)),
            },
            "doubleSided": True,
        }
        if part.get("image"):
            bv_im = add_view(part["image"])
            im_idx = len(images)
            images.append({"bufferView": bv_im, "mimeType": part.get("mime_type", "image/png")})
            tex_idx = len(textures)
            textures.append({"sampler": 0, "source": im_idx})
            mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": tex_idx}
            mat["pbrMetallicRoughness"]["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]
            if part.get("emissive_texture"):
                mat["emissiveTexture"] = {"index": tex_idx}
                mat["emissiveFactor"] = list(part.get("emissive", (0.72, 0.72, 0.72)))
        elif part.get("emissive"):
            mat["emissiveFactor"] = list(part["emissive"])

        mat_idx = len(materials)
        materials.append(mat)
        primitives.append({
            "attributes": {"POSITION": ap, "NORMAL": an, "TEXCOORD_0": au},
            "indices": ai,
            "material": mat_idx,
        })

    bin_blob = b"".join(bin_parts)
    gltf: dict = {
        "asset": {"version": "2.0", "generator": "mise-en-space", "extras": {"mise_z_up": True}},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "accessors": accessors,
        "materials": materials,
        "meshes": [{"primitives": primitives}],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": buffer_views,
    }
    if images:
        gltf["images"] = images
        gltf["textures"] = textures
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]

    json_blob = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    total_len = 12 + 8 + len(json_blob) + 8 + len(bin_blob)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(
        header
        + struct.pack("<II", len(json_blob), 0x4E4F534A) + json_blob
        + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
    )
    return out


def write_workstation_glb(
    path: str | Path,
    dims: tuple[float, float, float],
    *,
    screen_images: list[bytes | None] | None = None,
    pc_image: bytes | None = None,
) -> Path:
    """Write a grounded multi-monitor workstation + PC tower + desk peripherals PBR GLB in canonical Z-up."""
    import math

    w_tot, _d_tot, h_tot = float(dims[0]), float(dims[1]), float(dims[2])
    n_mon = 3 if w_tot > 1.4 else (2 if w_tot > 0.9 else 1)
    mw = min(0.55, (w_tot * 0.76) / n_mon)
    mh = min(0.34, h_tot * 0.62)
    gap = 0.020
    span = n_mon * mw + (n_mon - 1) * gap
    x_start = w_tot * 0.09 - span / 2.0 + mw / 2.0
    z_mon = max(0.435, h_tot * 0.77)

    parts: list[dict] = []
    # glTF baseColorFactor is linear RGB (0.012 linear ~= #1b1c20 sRGB)
    bezel = (0.012, 0.013, 0.016, 1.0)
    stand = (0.018, 0.020, 0.024, 1.0)
    pad_c = (0.016, 0.017, 0.020, 1.0)

    def add_box(center, size, color, rough=0.45, metal=0.1, yaw=0.0):
        pos, nrm, uv, idx = _box_geom(center, size, yaw)
        parts.append({"pos": pos, "nrm": nrm, "uv": uv, "idx": idx, "color": color, "roughness": rough, "metallic": metal})

    for idx in range(n_mon):
        mx = x_start + idx * (mw + gap)
        ang = math.radians(-7 if idx == 0 else (7 if idx == n_mon - 1 else 0)) if n_mon == 3 else 0.0
        my = 0.025 if (n_mon == 3 and idx in (0, 2)) else 0.0
        add_box((mx, my, z_mon), (mw, 0.020, mh), bezel, rough=0.32, metal=0.12, yaw=ang)
        add_box((mx, my - 0.038, z_mon / 2.0), (0.030, 0.030, z_mon), stand, rough=0.35, metal=0.55)
        add_box((mx, my - 0.038, 0.008), (0.09, 0.09, 0.016), stand, rough=0.35, metal=0.55)

        vis_idx = n_mon - 1 - idx
        img_bytes = screen_images[vis_idx] if (screen_images and vis_idx < len(screen_images)) else None
        nx_f, ny_f = -math.sin(ang) * 0.0115, math.cos(ang) * 0.0115
        pos, nrm, uv, qidx = _quad_geom((mx + nx_f, my + ny_f, z_mon), mw - 0.018, mh - 0.020, ang)
        if img_bytes:
            parts.append({
                "pos": pos, "nrm": nrm, "uv": uv, "idx": qidx,
                "image": img_bytes, "mime_type": "image/png",
                "emissive_texture": True, "emissive": (0.85, 0.85, 0.85),
                "roughness": 0.16, "metallic": 0.0,
            })
        else:
            parts.append({
                "pos": pos, "nrm": nrm, "uv": uv, "idx": qidx,
                "color": (0.14, 0.17, 0.22, 1.0), "emissive": (0.16, 0.20, 0.26),
                "roughness": 0.18, "metallic": 0.0,
            })

    # Grounded desk mat, keyboard & mouse
    cx_desk = x_start + (n_mon - 1) * (mw + gap) / 2.0
    add_box((cx_desk, 0.16, 0.002), (0.86, 0.34, 0.004), pad_c, rough=0.88, metal=0.0)
    add_box((cx_desk + 0.05, 0.16, 0.013), (0.36, 0.13, 0.018), bezel, rough=0.45, metal=0.05)
    add_box((cx_desk - 0.22, 0.16, 0.015), (0.065, 0.11, 0.026), bezel, rough=0.38, metal=0.05)

    # Grounded PC tower on viewer's right (-local x)
    if w_tot > 1.4:
        pc_x = x_start - mw / 2.0 - 0.155
        pc_h = 0.43
        add_box((pc_x, -0.02, pc_h / 2.0), (0.21, 0.42, pc_h), bezel, rough=0.30, metal=0.22)
        pos, nrm, uv, qidx = _quad_geom((pc_x, 0.192, pc_h * 0.52), 0.18, pc_h * 0.84, 0.0)
        if pc_image:
            parts.append({
                "pos": pos, "nrm": nrm, "uv": uv, "idx": qidx,
                "image": pc_image, "mime_type": "image/png",
                "emissive_texture": True, "emissive": (0.72, 0.72, 0.72),
                "roughness": 0.14, "metallic": 0.0,
            })
        else:
            parts.append({
                "pos": pos, "nrm": nrm, "uv": uv, "idx": qidx,
                "color": (0.12, 0.10, 0.18, 1.0), "emissive": (0.30, 0.22, 0.55),
                "roughness": 0.16, "metallic": 0.0,
            })

    return write_multipart_glb(path, parts)


def write_sideboard_glb(path: str | Path, dims: tuple[float, float, float]) -> Path:
    """Write a walnut credenza/sideboard PBR GLB with solid walnut top, panelled front, and legs."""
    w, dp, h = float(dims[0]), float(dims[1]), float(dims[2])
    leg_h = min(0.14, h * 0.20)
    body_h = h - leg_h - 0.03
    # glTF baseColorFactor is linear RGB (rich dark walnut matching Cycles #3a2518 / #2b1a11)
    walnut_body = (0.044, 0.020, 0.010, 1.0)
    walnut_top = (0.030, 0.014, 0.007, 1.0)
    slat_dark = (0.012, 0.006, 0.004, 1.0)

    parts: list[dict] = []

    def add_box(center, size, color, rough=0.45, metal=0.0):
        pos, nrm, uv, idx = _box_geom(center, size)
        parts.append({"pos": pos, "nrm": nrm, "uv": uv, "idx": idx, "color": color, "roughness": rough, "metallic": metal})

    add_box((0.0, 0.0, leg_h + body_h / 2.0), (w, dp * 0.68, body_h), walnut_body, rough=0.46)
    add_box((0.0, 0.0, h - 0.015), (w + 0.02, dp * 0.74, 0.030), walnut_top, rough=0.34)
    # Subtle vertical wood reed slats along the +Y and -Y cabinet faces
    n_slats = max(6, int(w / 0.085))
    for i in range(n_slats):
        sx = -w / 2.0 + (i + 0.5) * (w / n_slats)
        for side in (-1, 1):
            add_box((sx, side * (dp * 0.34 + 0.004), leg_h + body_h / 2.0), (0.014, 0.008, body_h - 0.04), slat_dark, rough=0.55)
    for sx in (-1, 1):
        for sy in (-1, 1):
            add_box((sx * (w / 2.0 - 0.06), sy * (dp * 0.30), leg_h / 2.0), (0.035, 0.035, leg_h), walnut_top, rough=0.42)

    return write_multipart_glb(path, parts)
