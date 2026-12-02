"""Geometrically exact photorealistic path-traced rendering of a Mise-en-Space scene in Blender Cycles.

Run on Colab (or any machine with Blender 4.x installed):
    blender --background --python scripts/colab/blender_render.py -- \\
        --scene-dir data/eval-scenes/home-v4 --variant main \\
        --cameras cameras.json --out renders/ [--samples 256] [--glb-dir objects_glb]

Features:
- Exact phone camera intrinsics (K, w2c, principal point shift) or {eye, target, fov_deg}.
- Solid architectural walls with window/door cutouts, jambs, sills, mullions, and baseboards.
- Procedural + scanned / rectified HD PBR materials: glossy Fresnel laminate wood planks,
  bumped painted CMU cinder block mortar joints, matte stippled drywall, acoustic wood slats,
  and ArchFeature geometry.
- Translucent backlit sheer curtains, wood blinds, and physical Cycles Area window daylight.
- Full UV-textured PBR GLB support (Hunyuan3D-2 / TRELLIS / product AR meshes) alongside
  vertex-colored Screened Poisson GLB fallback, with automatic Mise Z-up detection.
- Automatic support-surface grounding for desk-top props (monitors, PC tower, desk plants)
  plus crisp emissive monitor screen textures and desk peripherals.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path


def _kelvin_to_rgb(k: float) -> tuple[float, float, float]:
    t = max(1500.0, min(10000.0, float(k))) / 100.0
    if t <= 66.0:
        r = 255.0
        g = 99.4708025861 * math.log(t) - 161.1195681661
        b = 0.0 if t <= 19.0 else 138.5177312231 * math.log(t - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * ((t - 60.0) ** -0.1332047592)
        g = 288.1221695283 * ((t - 60.0) ** -0.0755148492)
        b = 255.0
    return (max(0.0, min(1.0, r / 255.0)), max(0.0, min(1.0, g / 255.0)), max(0.0, min(1.0, b / 255.0)))


def _hex_to_linear(h: str | None, default=(0.55, 0.53, 0.50)) -> tuple[float, float, float]:
    if not h:
        return default
    s = h.lstrip("#")
    if len(s) != 6:
        return default
    out = []
    for i in (0, 2, 4):
        c = int(s[i:i + 2], 16) / 255.0
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return tuple(out)


def _poly_ccw(poly: list[list[float]]) -> bool:
    s = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return s > 0


def _glb_is_mise_zup(path: Path) -> bool:
    """Inspect a GLB's JSON chunk to determine whether vertices are stored in Mise Z-up."""
    try:
        raw = path.read_bytes()
        if len(raw) < 20:
            return True
        magic, _ver, _tot = struct.unpack_from("<III", raw, 0)
        if magic != 0x46546C67:
            return True
        clen, ctype = struct.unpack_from("<II", raw, 12)
        if ctype != 0x4E4F534A:
            return True
        gltf = json.loads(raw[20:20 + clen].decode("utf-8"))
        extras = (gltf.get("asset") or {}).get("extras") or {}
        if "mise_z_up" in extras:
            return bool(extras["mise_z_up"])
        gen = str((gltf.get("asset") or {}).get("generator") or "").lower()
        if "mise" in gen or "trimesh" in gen:
            return True
        # Heuristic: if bounding box Z span is the primary height or matches typical upright furniture,
        # default True for Mise scene objects unless explicitly from a Y-up exporter.
        return True
    except Exception:
        return True


def _resolve_variant(scene: dict, variant: str) -> tuple[dict, list[dict]]:
    room = json.loads(json.dumps(scene["room"]))
    objs = [json.loads(json.dumps(o)) for o in scene.get("objects", [])]
    if variant == "main":
        return room, objs
    v = next(x for x in scene.get("variants", []) if x["id"] == variant)
    hidden = set(v.get("hidden", []))
    objs = [o for o in [*objs, *v.get("added", [])] if o["id"] not in hidden]
    for o in objs:
        if o["id"] in v.get("poses", {}):
            o["pose"] = v["poses"][o["id"]]
        if o["id"] in v.get("lights", {}):
            o["light"] = v["lights"][o["id"]]
    if v.get("lighting"):
        room["lighting"] = v["lighting"]
    for sp_id, parts in v.get("finishes", {}).items():
        sp = next((x for x in room.get("spaces", []) if x["id"] == sp_id), None)
        if not sp:
            continue
        fin = sp.setdefault("finish", {})
        for part, sf in parts.items():
            if part.startswith("wall:"):
                fin.setdefault("wall_overrides", {})[part[5:]] = sf
            else:
                fin[part] = sf
    for op in room.get("openings", []):
        if op["id"] in v.get("treatments", {}):
            op["treatment"] = v["treatments"][op["id"]]
    return room, objs


def _support_z_for_object(o: dict, all_objs: list[dict]) -> float:
    """Ground elevated props (monitors, PC tower, desk plants) cleanly onto their supporting desk/table."""
    p = o["pose"]
    z = float(p.get("z", 0.0))
    if z < 0.35:
        return z
    ox, oy = float(p["x"]), float(p["y"])
    best_z = None
    best_dist = 1e9
    for cand in all_objs:
        if cand["id"] == o["id"]:
            continue
        ccat = (cand.get("category") or "").lower()
        if ccat not in ("desk", "table", "storage", "kitchen"):
            continue
        cp = cand["pose"]
        cd = cand["dims"]
        if float(cp.get("z", 0.0)) > 0.25:
            continue
        # Check if object center falls inside expanded supporter XY footprint
        yaw = math.radians(float(cp.get("yaw", 0.0)))
        dx, dy = ox - float(cp["x"]), oy - float(cp["y"])
        lx = dx * math.cos(-yaw) - dy * math.sin(-yaw)
        ly = dx * math.sin(-yaw) + dy * math.cos(-yaw)
        hw = float(cd["w"]) * 0.58 + 0.12
        hd = float(cd["d"]) * 0.65 + 0.18
        if abs(lx) <= hw and abs(ly) <= hd:
            # Scanned desks sometimes have dims.h > 0.85 when monitors were fused into the desk box;
            # true standard desk height is ~0.75 m.
            raw_h = float(cd["h"])
            top_z = 0.745 if (ccat == "desk" and raw_h > 0.85) else float(cp.get("z", 0.0)) + raw_h
            if abs(z - top_z) < 0.28:
                dist = abs(z - top_z)
                if dist < best_dist:
                    best_dist = dist
                    best_z = top_z
    return best_z if best_z is not None else z


def build_and_render(
    scene_dir: Path,
    variant: str,
    cameras_path: Path,
    out_dir: Path,
    *,
    glb_dir: Path | None = None,
    screen_textures_dir: Path | None = None,
    light_override: str | None = None,
    samples: int = 192,
    width: int = 1280,
    height: int = 720,
    exposure: float = 0.0,
    window_energy: float = 180.0,
    default_curtains: bool = False,
    ground_props: bool = True,
) -> None:
    import bpy
    import mathutils

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.render.engine = "CYCLES"
    scn.cycles.samples = samples
    scn.cycles.use_denoising = True
    scn.cycles.denoiser = "OPENIMAGEDENOISE"
    scn.cycles.max_bounces = 8
    scn.cycles.diffuse_bounces = 4
    scn.cycles.glossy_bounces = 4
    scn.cycles.transmission_bounces = 6
    scn.cycles.transparent_max_bounces = 8
    scn.cycles.sample_clamp_indirect = 8.0
    scn.render.resolution_x = width
    scn.render.resolution_y = height
    scn.render.resolution_percentage = 100
    scn.view_settings.view_transform = "AgX"
    try:
        scn.view_settings.look = "AgX - Medium Contrast"
    except Exception:
        pass
    scn.view_settings.exposure = exposure

    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs:
        prefs.preferences.get_devices()
        for backend in ("OPTIX", "CUDA"):
            try:
                prefs.preferences.compute_device_type = backend
                prefs.preferences.get_devices()
                devs = [d for d in prefs.preferences.devices if d.type == backend]
                if devs:
                    for d in devs:
                        d.use = True
                    scn.cycles.device = "GPU"
                    print(f"[cycles] using GPU backend {backend} ({[d.name for d in devs]})", flush=True)
                    break
            except Exception:
                continue

    raw = json.loads((scene_dir / "scene.json").read_text())
    room, objs = _resolve_variant(raw, variant)
    lighting = room.get("lighting") or {}
    preset = light_override or lighting.get("preset") or "day"

    # World sky (subtle ambient outside windows)
    world = bpy.data.worlds.new("MiseWorld")
    scn.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if preset in ("evening", "night"):
        bg.inputs[0].default_value = (0.012, 0.018, 0.04, 1.0)
        bg.inputs[1].default_value = 0.25 if preset == "evening" else 0.06
    else:
        bg.inputs[0].default_value = (0.82, 0.87, 0.94, 1.0)
        bg.inputs[1].default_value = 2.5

    def add_box(name: str, loc, size, rot_z: float = 0.0, mat=None):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        obj = bpy.context.active_object
        obj.name = name
        obj.scale = size
        obj.rotation_euler = (0.0, 0.0, rot_z)
        if mat is not None:
            obj.data.materials.append(mat)
        return obj

    def make_shell_mat(name: str, surf: dict | None, role: str) -> object:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nodes, links = nt.nodes, nt.links
        bsdf = nodes["Principled BSDF"]
        kind = (surf or {}).get("kind") or "paint"
        default_hex = {"floor": "#a8a29a", "ceiling": "#d8d5cf", "trim": "#908e88"}.get(role, "#cfcbc4")
        base_col = _hex_to_linear((surf or {}).get("color") or default_hex)
        bsdf.inputs["Base Color"].default_value = (*base_col, 1.0)

        tc = nodes.new("ShaderNodeTexCoord")
        mp = nodes.new("ShaderNodeMapping")
        links.new(tc.outputs["Object"], mp.inputs["Vector"])

        tex_rel = (surf or {}).get("texture")
        size_m = float((surf or {}).get("size_m") or 1.0)
        direction = float((surf or {}).get("direction_deg") or 0.0)

        if role == "floor" and kind == "wood":
            # Laminate wood planks with realistic Fresnel sheen catching window daylight
            bsdf.inputs["Roughness"].default_value = 0.34
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.56
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = 0.14
                bsdf.inputs["Coat Roughness"].default_value = 0.24
            if tex_rel and (scene_dir / tex_rel).exists():
                is_hd = "_hd" in tex_rel
                mp.inputs["Scale"].default_value = (1.0 / size_m, 1.0 / size_m, 1.0)
                mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(direction - 90.0))
                img = nodes.new("ShaderNodeTexImage")
                img.image = bpy.data.images.load(str(scene_dir / tex_rel))
                links.new(mp.outputs["Vector"], img.inputs["Vector"])

                hsv = nodes.new("ShaderNodeHueSaturation")
                hsv.inputs["Saturation"].default_value = 0.94 if is_hd else 0.78
                hsv.inputs["Value"].default_value = 0.96 if is_hd else 0.88
                links.new(img.outputs["Color"], hsv.inputs["Color"])
                links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])

                # Combine image grain + low-frequency spatial roughness variation for real laminate feel
                bw = nodes.new("ShaderNodeRGBToBW")
                links.new(img.outputs["Color"], bw.inputs["Color"])
                noise = nodes.new("ShaderNodeTexNoise")
                noise.inputs["Scale"].default_value = 2.8
                noise.inputs["Detail"].default_value = 3.0
                links.new(tc.outputs["Object"], noise.inputs["Vector"])
                mix_r = nodes.new("ShaderNodeMix")
                mix_r.data_type = "FLOAT"
                mix_r.inputs["Factor"].default_value = 0.35
                links.new(bw.outputs["Val"], mix_r.inputs[2])
                links.new(noise.outputs["Fac"], mix_r.inputs[3])

                ramp = nodes.new("ShaderNodeMapRange")
                ramp.inputs["From Min"].default_value = 0.15
                ramp.inputs["From Max"].default_value = 0.78
                ramp.inputs["To Min"].default_value = 0.44
                ramp.inputs["To Max"].default_value = 0.25
                links.new(mix_r.outputs[0], ramp.inputs["Value"])
                links.new(ramp.outputs["Result"], bsdf.inputs["Roughness"])

                bump = nodes.new("ShaderNodeBump")
                bump.inputs["Strength"].default_value = 0.05 if is_hd else 0.045
                bump.inputs["Distance"].default_value = 0.002
                links.new(bw.outputs["Val"], bump.inputs["Height"])
                links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        elif kind == "block":
            # Painted white CMU cinder block: mortar is painted over (reads via subtle shadow relief)
            course = float((surf or {}).get("module_m") or 0.203)
            comb = nodes.new("ShaderNodeCombineXYZ")
            geom = nodes.new("ShaderNodeNewGeometry")
            gsep = nodes.new("ShaderNodeSeparateXYZ")
            add_xy = nodes.new("ShaderNodeMath")
            add_xy.operation = "ADD"
            links.new(geom.outputs["Position"], gsep.inputs["Vector"])
            links.new(gsep.outputs["X"], add_xy.inputs[0])
            links.new(gsep.outputs["Y"], add_xy.inputs[1])
            links.new(add_xy.outputs["Value"], comb.inputs["X"])
            links.new(gsep.outputs["Z"], comb.inputs["Y"])

            brick = nodes.new("ShaderNodeTexBrick")
            brick.offset = 0.5
            brick.inputs["Scale"].default_value = 1.0
            brick.inputs["Brick Width"].default_value = course * 2.0
            brick.inputs["Row Height"].default_value = course
            brick.inputs["Mortar Size"].default_value = 0.008
            brick.inputs["Mortar Smooth"].default_value = 0.45
            brick.inputs["Color1"].default_value = (*base_col, 1.0)
            brick.inputs["Color2"].default_value = (*(c * 0.99 for c in base_col), 1.0)
            brick.inputs["Mortar"].default_value = (*(c * 0.93 for c in base_col), 1.0)
            links.new(comb.outputs["Vector"], brick.inputs["Vector"])
            links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])

            noise = nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 110.0
            noise.inputs["Detail"].default_value = 6.0
            links.new(geom.outputs["Position"], noise.inputs["Vector"])

            mix_h = nodes.new("ShaderNodeMath")
            mix_h.operation = "MULTIPLY_ADD"
            mix_h.inputs[1].default_value = 0.08
            links.new(noise.outputs["Fac"], mix_h.inputs[0])
            links.new(brick.outputs["Fac"], mix_h.inputs[2])

            bump = nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = 0.14
            bump.inputs["Distance"].default_value = 0.006
            links.new(mix_h.outputs["Value"], bump.inputs["Height"])
            links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
            bsdf.inputs["Roughness"].default_value = 0.86
        elif kind == "slats":
            # Acoustic walnut slats over dark felt
            pitch = float((surf or {}).get("module_m") or 0.05)
            geom = nodes.new("ShaderNodeNewGeometry")
            gsep = nodes.new("ShaderNodeSeparateXYZ")
            add_xy = nodes.new("ShaderNodeMath")
            add_xy.operation = "ADD"
            wave = nodes.new("ShaderNodeTexWave")
            wave.wave_type = "BANDS"
            wave.bands_direction = "X"
            wave.inputs["Scale"].default_value = 0.5 / pitch
            comb = nodes.new("ShaderNodeCombineXYZ")
            links.new(geom.outputs["Position"], gsep.inputs["Vector"])
            links.new(gsep.outputs["X"], add_xy.inputs[0])
            links.new(gsep.outputs["Y"], add_xy.inputs[1])
            links.new(add_xy.outputs["Value"], comb.inputs["X"])
            links.new(gsep.outputs["Z"], comb.inputs["Y"])
            links.new(comb.outputs["Vector"], wave.inputs["Vector"])
            ramp = nodes.new("ShaderNodeValToRGB")
            ramp.color_ramp.interpolation = "CONSTANT"
            ramp.color_ramp.elements[0].position = 0.0
            ramp.color_ramp.elements[0].color = (0.015, 0.015, 0.018, 1.0)
            ramp.color_ramp.elements[1].position = 0.30
            ramp.color_ramp.elements[1].color = (*base_col, 1.0)
            links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
            links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
            bump = nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = 0.45
            bump.inputs["Distance"].default_value = 0.015
            links.new(wave.outputs["Fac"], bump.inputs["Height"])
            links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
            bsdf.inputs["Roughness"].default_value = 0.46
        else:
            # Matte painted drywall / plaster ceiling / trim with micro-stipple bump
            geom = nodes.new("ShaderNodeNewGeometry")
            noise = nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 160.0 if role != "ceiling" else 75.0
            noise.inputs["Detail"].default_value = 5.0
            links.new(geom.outputs["Position"], noise.inputs["Vector"])
            bump = nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = 0.025 if role != "ceiling" else 0.07
            bump.inputs["Distance"].default_value = 0.002
            links.new(noise.outputs["Fac"], bump.inputs["Height"])
            links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
            bsdf.inputs["Roughness"].default_value = 0.55 if role == "trim" else 0.88
        return mat

    # Floors & ceilings per space
    spaces = room.get("spaces") or [{"id": "room", "polygon": room["floor_polygon"], "finish": {}}]
    H_default = float(room.get("ceiling_height", 2.5))
    sp_polys = {sp["id"]: sp["polygon"] for sp in spaces}
    sp_fin = {sp["id"]: (sp.get("finish") or {}) for sp in spaces}

    for sp in spaces:
        poly = sp["polygon"]
        fin = sp.get("finish") or {}
        H = float(sp.get("ceiling_height") or H_default)
        for kind, z in (("floor", 0.0), ("ceiling", H)):
            mesh = bpy.data.meshes.new(f"{sp['id']}_{kind}")
            verts = [(p[0], p[1], z) for p in poly]
            faces = [list(range(len(verts)))] if kind == "floor" else [list(reversed(range(len(verts))))]
            mesh.from_pydata(verts, [], faces)
            mesh.update()
            obj = bpy.data.objects.new(mesh.name, mesh)
            obj.data.materials.append(make_shell_mat(mesh.name, fin.get(kind), kind))
            scn.collection.objects.link(obj)

    # Sheer translucent curtain shader
    curtain_mat = bpy.data.materials.new("SheerCurtain")
    curtain_mat.use_nodes = True
    cnt = curtain_mat.node_tree
    cn, cl = cnt.nodes, cnt.links
    c_out = cn["Material Output"]
    c_bsdf = cn["Principled BSDF"]
    c_bsdf.inputs["Base Color"].default_value = (0.90, 0.91, 0.92, 1.0)
    c_bsdf.inputs["Roughness"].default_value = 0.88
    c_trans = cn.new("ShaderNodeBsdfTranslucent")
    c_trans.inputs["Color"].default_value = (0.88, 0.90, 0.93, 1.0)
    c_mix = cn.new("ShaderNodeMixShader")
    c_mix.inputs["Fac"].default_value = 0.46
    cl.new(c_bsdf.outputs["BSDF"], c_mix.inputs[1])
    cl.new(c_trans.outputs["BSDF"], c_mix.inputs[2])
    cl.new(c_mix.outputs["Shader"], c_out.inputs["Surface"])

    openings_by_wall: dict[str, list[dict]] = {}
    for op in room.get("openings", []):
        openings_by_wall.setdefault(op["wall"], []).append(op)

    thick = 0.14
    for w in room.get("walls", []):
        ax, ay = w["a"]
        bx, by = w["b"]
        L = math.hypot(bx - ax, by - ay)
        if L < 0.05:
            continue
        ux, uy = (bx - ax) / L, (by - ay) / L
        poly = sp_polys.get(w.get("space"))
        ccw = _poly_ccw(poly) if poly else True
        nx, ny = (-uy, ux) if ccw else (uy, -ux)
        ang = math.atan2(uy, ux)
        H = float(w.get("height") or H_default)
        fin = sp_fin.get(w.get("space"), {})
        surf = (fin.get("wall_overrides") or {}).get(w["id"]) or fin.get("walls")
        wmat = make_shell_mat(f"wallmat_{w['id']}", surf, "wall")
        tmat = make_shell_mat(f"trim_{w['id']}", fin.get("trim"), "trim")
        bb_h = float(fin.get("baseboard_m") or 0.10)

        ops = sorted(openings_by_wall.get(w["id"], []), key=lambda o: o["center"] - o["width"] / 2)
        s_cur = 0.0
        pieces = []
        for op in ops:
            s0 = max(0.0, op["center"] - op["width"] / 2)
            s1 = min(L, op["center"] + op["width"] / 2)
            z0 = float(op.get("bottom", 0.0))
            z1 = min(H, float(op.get("top", 2.0)))
            if s0 > s_cur + 1e-3:
                pieces.append((s_cur, s0, 0.0, H))
            if z0 > 1e-3:
                pieces.append((s0, s1, 0.0, z0))
            if z1 < H - 1e-3:
                pieces.append((s0, s1, z1, H))
            s_cur = max(s_cur, s1)
        if L > s_cur + 1e-3:
            pieces.append((s_cur, L, 0.0, H))

        for k_i, (s0, s1, z0, z1) in enumerate(pieces):
            mid = (s0 + s1) / 2
            cx = ax + ux * mid - nx * thick / 2
            cy = ay + uy * mid - ny * thick / 2
            add_box(f"wall_{w['id']}_{k_i}", (cx, cy, (z0 + z1) / 2), (s1 - s0, thick, z1 - z0), ang, wmat)
            if z0 < 1e-3 and (s1 - s0) > 0.03:
                bx_c = ax + ux * mid + nx * 0.008
                by_c = ay + uy * mid + ny * 0.008
                add_box(f"bb_{w['id']}_{k_i}", (bx_c, by_c, bb_h / 2), (s1 - s0, 0.016, bb_h), ang, tmat)

        for op in ops:
            if op.get("kind") != "window":
                continue
            mid = float(op["center"])
            ow = float(op["width"])
            z0, z1 = float(op.get("bottom", 0.9)), float(op.get("top", 2.1))
            oh = z1 - z0
            zm = (z0 + z1) / 2
            ox, oy = ax + ux * mid, ay + uy * mid
            cw = 0.065
            add_box(f"cas_top_{op['id']}", (ox + nx * 0.01, oy + ny * 0.01, z1 + cw / 2), (ow + 2 * cw, 0.02, cw), ang, tmat)
            add_box(f"cas_bot_{op['id']}", (ox + nx * 0.02, oy + ny * 0.02, z0 - 0.02), (ow + 2 * cw, 0.05, 0.04), ang, tmat)
            for side in (-1, 1):
                sx = ox + ux * side * (ow / 2 + cw / 2) + nx * 0.01
                sy = oy + uy * side * (ow / 2 + cw / 2) + ny * 0.01
                add_box(f"cas_s_{op['id']}_{side}", (sx, sy, zm), (cw, 0.02, oh), ang, tmat)
            if ow > 1.0:
                add_box(f"mul_{op['id']}", (ox - nx * 0.04, oy - ny * 0.04, zm), (0.04, 0.04, oh), ang, tmat)

            if preset not in ("evening", "night"):
                ld = bpy.data.lights.new(f"winlight_{op['id']}", type="AREA")
                ld.shape = "RECTANGLE"
                ld.size = ow * 1.05
                ld.size_y = oh * 1.05
                ld.energy = window_energy
                ld.color = _kelvin_to_rgb(6100)
                lobj = bpy.data.objects.new(f"winlight_{op['id']}", ld)
                lobj.location = (ox - nx * 0.16, oy - ny * 0.16, zm)
                lobj.rotation_euler = mathutils.Vector((nx, ny, -0.18)).to_track_quat("-Z", "Y").to_euler()
                scn.collection.objects.link(lobj)

            tr = op.get("treatment")
            if tr is None and default_curtains:
                tr = {"kind": "curtains", "material": "fabric", "color": "#f2f2f4", "openness": 0.05}
            if tr and tr.get("kind") == "curtains":
                n_u, n_v = 72, 10
                for p_idx, (u0, u1) in enumerate([(-ow * 0.52, -0.012), (0.012, ow * 0.52)]):
                    verts, faces = [], []
                    for iv in range(n_v + 1):
                        zv = z0 - 0.06 + (oh + 0.14) * (iv / n_v)
                        for iu in range(n_u + 1):
                            t_u = iu / n_u
                            s_off = u0 + (u1 - u0) * t_u
                            pleat = 0.030 * math.sin(t_u * math.pi * 22.0) + 0.008 * math.sin(t_u * math.pi * 7.0)
                            px = ox + ux * s_off + nx * (0.025 + pleat)
                            py = oy + uy * s_off + ny * (0.025 + pleat)
                            verts.append((px, py, zv))
                    for iv in range(n_v):
                        for iu in range(n_u):
                            a = iv * (n_u + 1) + iu
                            faces.append([a, a + 1, a + n_u + 2, a + n_u + 1])
                    cm = bpy.data.meshes.new(f"curtain_{op['id']}_{p_idx}")
                    cm.from_pydata(verts, [], faces)
                    for poly_f in cm.polygons:
                        poly_f.use_smooth = True
                    co = bpy.data.objects.new(cm.name, cm)
                    co.data.materials.append(curtain_mat)
                    scn.collection.objects.link(co)
            elif tr and tr.get("kind") == "blinds":
                bmat = make_shell_mat(f"blinds_{op['id']}", {"kind": "wood", "color": tr.get("color") or "#6b4423"}, "trim")
                openness = float(tr.get("openness", 0.4))
                drop = oh * (1.0 - openness * 0.85)
                sw = float(tr.get("slat_width_m", 0.05))
                for k_s in range(max(2, int(drop / sw))):
                    add_box(f"slat_{op['id']}_{k_s}", (ox + nx * 0.01, oy + ny * 0.01, z1 - 0.04 - k_s * sw),
                            (ow - 0.02, sw * 0.85, 0.005), ang, bmat)

    for f in room.get("features", []):
        fmat = make_shell_mat(f"feat_{f['id']}", {"color": f.get("color") or "#8a8984"}, "trim")
        add_box(f"feat_{f['id']}", (f["x"], f["y"], f.get("z", 0.0) + f["h"] / 2),
                (f["w"], f["d"], f["h"]), math.radians(f.get("yaw", 0.0)), fmat)

    # Category PBR material tuning
    CAT_PBR = {
        "sofa": (0.92, 0.72, 0.0),        # matte fabric + woven sheen
        "bed": (0.90, 0.55, 0.0),
        "chair": (0.56, 0.15, 0.05),      # satin polymer / mesh / metal frame
        "desk": (0.44, 0.0, 0.08),        # satin black desk + metal pulls
        "storage": (0.54, 0.0, 0.02),
        "decor": (0.36, 0.08, 0.0),       # leaves / ceramic pot
        "electronics": (0.28, 0.0, 0.15),
    }

    def _mat_has_image_texture(mat) -> bool:
        if not mat or not mat.use_nodes or not mat.node_tree:
            return False
        return any(n.type == "TEX_IMAGE" and getattr(n, "image", None) is not None for n in mat.node_tree.nodes)

    def tune_textured_pbr(mesh_obj, cat: str) -> None:
        """Preserve UV-mapped PBR textures (e.g. Hunyuan3D-2 / product AR GLBs) while tuning category response."""
        rough, sheen, metal = CAT_PBR.get(cat, (0.65, 0.05, 0.0))
        for mat in mesh_obj.data.materials:
            if not mat or not mat.use_nodes:
                continue
            nt = mat.node_tree
            nodes, links = nt.nodes, nt.links
            bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue
            if not bsdf.inputs["Roughness"].is_linked:
                bsdf.inputs["Roughness"].default_value = rough
            if not bsdf.inputs["Metallic"].is_linked:
                bsdf.inputs["Metallic"].default_value = metal
            if "Sheen Weight" in bsdf.inputs and sheen > 0.0:
                bsdf.inputs["Sheen Weight"].default_value = sheen
            if cat == "decor" and "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = 0.14
                bsdf.inputs["Coat Roughness"].default_value = 0.25
            # Hunyuan3D-2 delighter lifts deep charcoal upholstery slightly; restore rich dark fabric & woven micro-bump
            if cat in ("sofa", "bed") and bsdf.inputs["Base Color"].is_linked:
                src_sock = bsdf.inputs["Base Color"].links[0].from_socket
                gam = nodes.new("ShaderNodeGamma")
                gam.inputs["Gamma"].default_value = 1.55
                hsv = nodes.new("ShaderNodeHueSaturation")
                hsv.inputs["Value"].default_value = 0.68
                hsv.inputs["Saturation"].default_value = 1.05
                links.new(src_sock, gam.inputs["Color"])
                links.new(gam.outputs["Color"], hsv.inputs["Color"])
                links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])
                if not bsdf.inputs["Normal"].is_linked:
                    geom = nodes.new("ShaderNodeNewGeometry")
                    noise = nodes.new("ShaderNodeTexNoise")
                    noise.inputs["Scale"].default_value = 280.0
                    noise.inputs["Detail"].default_value = 8.0
                    bump = nodes.new("ShaderNodeBump")
                    bump.inputs["Strength"].default_value = 0.12
                    bump.inputs["Distance"].default_value = 0.002
                    links.new(geom.outputs["Position"], noise.inputs["Vector"])
                    links.new(noise.outputs["Fac"], bump.inputs["Height"])
                    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        for p_f in mesh_obj.data.polygons:
            p_f.use_smooth = True

    def apply_vcol_pbr(mesh_obj, cat: str) -> None:
        rough, sheen, metal = CAT_PBR.get(cat, (0.68, 0.05, 0.0))
        mat = bpy.data.materials.new(f"pbr_{mesh_obj.name}")
        mat.use_nodes = True
        nt = mat.node_tree
        nodes, links = nt.nodes, nt.links
        bsdf = nodes["Principled BSDF"]
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Metallic"].default_value = metal
        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = sheen
        col_attr = mesh_obj.data.color_attributes[0].name if mesh_obj.data.color_attributes else None
        if col_attr:
            vc = nodes.new("ShaderNodeAttribute")
            vc.attribute_name = col_attr
            gam = nodes.new("ShaderNodeGamma")
            gam.inputs["Gamma"].default_value = 1.65 if cat == "sofa" else (1.22 if cat in ("chair", "desk", "bed") else 1.18)
            bc = nodes.new("ShaderNodeHueSaturation")
            bc.inputs["Value"].default_value = 0.72 if cat == "sofa" else (1.02 if cat in ("chair", "desk") else 1.0)
            bc.inputs["Saturation"].default_value = 1.06
            links.new(vc.outputs["Color"], gam.inputs["Color"])
            links.new(gam.outputs["Color"], bc.inputs["Color"])
            links.new(bc.outputs["Color"], bsdf.inputs["Base Color"])
        mesh_obj.data.materials.clear()
        mesh_obj.data.materials.append(mat)
        for p_f in mesh_obj.data.polygons:
            p_f.use_smooth = True

    def _make_screen_mat(name: str, idx: int, tex_path: Path | None) -> object:
        """Create an emissive display shader from a real screen texture or procedural dark-mode UI."""
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nodes, links = nt.nodes, nt.links
        bsdf = nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (0.02, 0.022, 0.028, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.14
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.65

        if tex_path and tex_path.exists():
            img = nodes.new("ShaderNodeTexImage")
            img.image = bpy.data.images.load(str(tex_path))
            img.extension = "CLIP"
            if "Emission Color" in bsdf.inputs:
                links.new(img.outputs["Color"], bsdf.inputs["Emission Color"])
                bsdf.inputs["Emission Strength"].default_value = 1.15
            links.new(img.outputs["Color"], bsdf.inputs["Base Color"])
            return mat

        # Procedural dark-mode workstation UI (distinct per screen: calendar/clock, editor/docs, dashboard)
        tc = nodes.new("ShaderNodeTexCoord")
        brick = nodes.new("ShaderNodeTexBrick")
        brick.offset = 0.0
        brick.inputs["Scale"].default_value = 3.5 if idx == 1 else 2.2
        brick.inputs["Mortar Size"].default_value = 0.04
        brick.inputs["Brick Width"].default_value = 0.85 if idx == 0 else (0.45 if idx == 1 else 0.65)
        brick.inputs["Row Height"].default_value = 0.35 if idx == 1 else 0.55
        palettes = [
            ((0.05, 0.055, 0.07, 1.0), (0.14, 0.15, 0.17, 1.0), (0.02, 0.022, 0.028, 1.0)),
            ((0.09, 0.11, 0.14, 1.0), (0.28, 0.29, 0.31, 1.0), (0.03, 0.035, 0.045, 1.0)),
            ((0.07, 0.10, 0.14, 1.0), (0.16, 0.21, 0.28, 1.0), (0.025, 0.03, 0.04, 1.0)),
        ]
        c1, c2, cm = palettes[idx % len(palettes)]
        brick.inputs["Color1"].default_value = c1
        brick.inputs["Color2"].default_value = c2
        brick.inputs["Mortar"].default_value = cm
        links.new(tc.outputs["UV"], brick.inputs["Vector"])
        if "Emission Color" in bsdf.inputs:
            links.new(brick.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = 0.95
        links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
        return mat

    def _add_screen_quad(name: str, loc, size_w: float, size_h: float, rot_z: float, mat, parent) -> None:
        """Create a UV-mapped flat display quad facing +local Y (toward camera)."""
        hw, hh = size_w / 2.0, size_h / 2.0
        mesh = bpy.data.meshes.new(name)
        verts = [(-hw, 0.0, -hh), (hw, 0.0, -hh), (hw, 0.0, hh), (-hw, 0.0, hh)]
        mesh.from_pydata(verts, [], [[0, 1, 2, 3]])
        uv_layer = mesh.uv_layers.new(name="UVMap")
        # Flip U so looking from +Y (toward -Y) reads left-to-right naturally
        uv_coords = [(1.0, 0.0), (0.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
        for loop, uv in zip(mesh.loops, uv_coords):
            uv_layer.data[loop.index].uv = uv
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        obj.location = loc
        obj.rotation_euler = (0.0, 0.0, rot_z)
        obj.data.materials.append(mat)
        scn.collection.objects.link(obj)
        obj.parent = parent

    def build_parametric_monitors(o: dict, root) -> None:
        """Clean thin-bezel multi-monitor workstation + grounded PC tower + desk peripherals."""
        d = o["dims"]
        w_tot = float(d["w"])
        h_tot = float(d["h"])
        n_mon = 3 if w_tot > 1.4 else (2 if w_tot > 0.9 else 1)
        bezel_mat = make_shell_mat(f"bezel_{o['id']}", {"color": "#141518"}, "trim")
        bezel_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.30
        stand_mat = make_shell_mat(f"stand_{o['id']}", {"color": "#1c1d20"}, "trim")
        stand_mat.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 0.68
        stand_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.34
        mat_pad = make_shell_mat(f"pad_{o['id']}", {"color": "#1b1c20"}, "trim")
        mat_pad.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.85

        mw = min(0.55, (w_tot * 0.76) / n_mon)
        mh = min(0.34, h_tot * 0.62)
        gap = 0.020
        span = n_mon * mw + (n_mon - 1) * gap
        # Place PC tower on -local x (viewer's right when desk faces camera at yaw ~180 deg)
        x_start = w_tot * 0.09 - span / 2 + mw / 2
        z_mon = max(0.435, h_tot * 0.77)

        for idx in range(n_mon):
            mx = x_start + idx * (mw + gap)
            ang = math.radians(-7 if idx == 0 else (7 if idx == n_mon - 1 else 0)) if n_mon == 3 else 0.0
            my = 0.025 if (n_mon == 3 and idx in (0, 2)) else 0.0
            panel = add_box(f"{o['id']}_mon_{idx}", (mx, my, z_mon), (mw, 0.020, mh), ang, bezel_mat)
            panel.parent = root

            # Optional user/real screen texture (screen_0.png = viewer's left -> idx == n_mon - 1 when yaw ~180)
            tex_p = None
            if screen_textures_dir:
                vis_idx = (n_mon - 1 - idx)
                for cand_name in (f"screen_{vis_idx}.png", f"screen_{vis_idx}.jpg", f"screen_{idx}.png", f"screen_{idx}.jpg"):
                    cp = screen_textures_dir / cand_name
                    if cp.exists():
                        tex_p = cp
                        break
            smat = _make_screen_mat(f"screen_{o['id']}_{idx}", idx, tex_p)
            # Offset display quad slightly in front (+local Y) of bezel
            nx_f, ny_f = -math.sin(ang) * 0.0115, math.cos(ang) * 0.0115
            _add_screen_quad(f"{o['id']}_scr_{idx}", (mx + nx_f, my + ny_f, z_mon), mw - 0.018, mh - 0.020, ang, smat, root)

            # Monitor arm grounded squarely to z=0 (desktop surface)
            pole = add_box(f"{o['id']}_arm_{idx}", (mx, my - 0.038, z_mon / 2), (0.030, 0.030, z_mon), 0.0, stand_mat)
            pole.parent = root
            foot = add_box(f"{o['id']}_foot_{idx}", (mx, my - 0.038, 0.008), (0.09, 0.09, 0.016), 0.0, stand_mat)
            foot.parent = root

        # Subtle desk mat + keyboard + mouse grounded at z=0 on desktop
        mat_obj = add_box(f"{o['id']}_deskmat", (x_start + (n_mon - 1) * (mw + gap) / 2, 0.16, 0.002), (0.86, 0.34, 0.004), 0.0, mat_pad)
        mat_obj.parent = root
        kb = add_box(f"{o['id']}_kb", (x_start + (n_mon - 1) * (mw + gap) / 2 + 0.05, 0.16, 0.013), (0.36, 0.13, 0.018), 0.0, bezel_mat)
        kb.parent = root
        mouse = add_box(f"{o['id']}_mouse", (x_start + (n_mon - 1) * (mw + gap) / 2 - 0.22, 0.16, 0.015), (0.065, 0.11, 0.026), 0.0, bezel_mat)
        mouse.parent = root

        if w_tot > 1.4:
            # Grounded PC tower on viewer's right (-local x), resting squarely at z=0
            pc_x = x_start - mw / 2 - 0.155
            pc_h = 0.43
            tower = add_box(f"{o['id']}_pc", (pc_x, -0.02, pc_h / 2), (0.21, 0.42, pc_h), 0.0, bezel_mat)
            tower.parent = root
            pc_tex = None
            if screen_textures_dir:
                for cn in ("pc_front.png", "pc_front.jpg"):
                    if (screen_textures_dir / cn).exists():
                        pc_tex = screen_textures_dir / cn
                        break
            if pc_tex:
                pmat = _make_screen_mat(f"pc_rgb_{o['id']}", 0, pc_tex)
                _add_screen_quad(f"{o['id']}_pc_glow", (pc_x, 0.192, pc_h * 0.52), 0.18, pc_h * 0.84, 0.0, pmat, root)
            else:
                # Subtle internal RGB fan rings inside dark glass panel
                rgb_mat = bpy.data.materials.new(f"pc_rgb_{o['id']}")
                rgb_mat.use_nodes = True
                rbsdf = rgb_mat.node_tree.nodes["Principled BSDF"]
                rbsdf.inputs["Base Color"].default_value = (0.04, 0.04, 0.06, 1.0)
                rbsdf.inputs["Roughness"].default_value = 0.12
                if "Emission Color" in rbsdf.inputs:
                    rbsdf.inputs["Emission Color"].default_value = (0.32, 0.24, 0.58, 1.0)
                    rbsdf.inputs["Emission Strength"].default_value = 0.75
                glow = add_box(f"{o['id']}_pc_glow", (pc_x, 0.192, pc_h * 0.54), (0.14, 0.004, 0.24), 0.0, rgb_mat)
                glow.parent = root

    def build_parametric_sideboard(o: dict, root) -> None:
        """Clean walnut credenza/sideboard with solid walnut top & panelled doors."""
        d = o["dims"]
        w, dp, h = float(d["w"]), float(d["d"]), float(d["h"])
        wood_mat = make_shell_mat(f"wood_{o['id']}", {"kind": "slats", "color": "#3a2518", "module_m": 0.14}, "wall")
        wood_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.42
        top_mat = make_shell_mat(f"wood_top_{o['id']}", {"kind": "paint", "color": "#2f1d13"}, "trim")
        top_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.34
        leg_h = min(0.14, h * 0.2)
        body_h = h - leg_h - 0.03
        body = add_box(f"{o['id']}_body", (0.0, 0.0, leg_h + body_h / 2), (w, dp * 0.70, body_h), 0.0, wood_mat)
        body.parent = root
        top = add_box(f"{o['id']}_top", (0.0, 0.0, h - 0.015), (w + 0.02, dp * 0.74, 0.03), 0.0, top_mat)
        top.parent = root
        for sx in (-1, 1):
            for sy in (-1, 1):
                leg = add_box(f"{o['id']}_leg_{sx}_{sy}", (sx * (w / 2 - 0.06), sy * (dp * 0.30), leg_h / 2),
                              (0.035, 0.035, leg_h), 0.0, top_mat)
                leg.parent = root

    def _effective_light(o: dict) -> dict | None:
        cat_l = (o.get("category") or "").lower().strip()
        sup = (o.get("support") or "").lower()
        light_cats = {
            "lamp", "floor_lamp", "table_lamp", "desk_lamp", "sconce", "wall_light",
            "pendant", "chandelier", "ceiling_light", "recessed_light", "track_light", "lighting",
        }
        base = dict(o["light"]) if o.get("light") else None
        if base is None and cat_l not in light_cats and not any(k in cat_l for k in ("lamp", "sconce", "pendant", "chandelier", "light")):
            return None
        if base is None:
            base = {"enabled": True}
        d_h = float(o["dims"]["h"])
        if not base.get("mount"):
            if sup == "ceiling" or cat_l in ("ceiling_light", "recessed_light", "pendant", "chandelier", "track_light"):
                base["mount"] = "ceiling"
            elif sup.startswith("wall:") or cat_l in ("sconce", "wall_light"):
                base["mount"] = "wall"
            elif cat_l in ("table_lamp", "desk_lamp") or (sup not in ("floor", "ceiling", "") and not sup.startswith("wall:")):
                base["mount"] = "table"
            else:
                base["mount"] = "floor"
        if not base.get("aim"):
            if cat_l in ("ceiling_light", "recessed_light", "pendant", "track_light") or base["mount"] == "ceiling":
                base["aim"] = "down"
            elif cat_l in ("sconce", "wall_light") or base["mount"] == "wall":
                base["aim"] = "up_down"
            else:
                base["aim"] = "omni"
        if base.get("intensity_lm") is None:
            base["intensity_lm"] = (
                1100.0 if cat_l in ("ceiling_light", "chandelier")
                else 800.0 if cat_l in ("recessed_light", "track_light", "pendant", "floor_lamp")
                else 420.0 if cat_l in ("sconce", "wall_light")
                else 450.0
            )
        if base.get("color_temp_k") is None:
            base["color_temp_k"] = 3000 if cat_l in ("ceiling_light", "recessed_light", "track_light") else 2700
        if base.get("beam_deg") is None:
            base["beam_deg"] = 105.0 if base["aim"] == "down" else (68.0 if base["aim"] == "up_down" else 90.0)
        if base.get("offset_z") is None:
            if base["mount"] == "ceiling":
                base["offset_z"] = max(0.02, d_h * 0.12)
            elif base["mount"] == "wall":
                base["offset_z"] = d_h * 0.5
            else:
                base["offset_z"] = d_h * 0.78
        return base

    def build_parametric_light_fixture(o: dict, lt: dict, root) -> None:
        """Build clean parametric ceiling, wall sconce, pendant, floor lamp, or table lamp mesh for Cycles."""
        d = o["dims"]
        w, dp, h = float(d["w"]), float(d["d"]), float(d["h"])
        cat_l = (o.get("category") or "").lower().strip()
        mount = lt.get("mount") or "floor"
        on = bool(lt.get("enabled", True))
        lcol = _kelvin_to_rgb(lt.get("color_temp_k", 2700))
        em_strength = (float(lt.get("intensity_lm", 450)) / 240.0) * (1.25 if preset in ("evening", "night") else 0.55) * dimmer if on else 0.0

        metal_hex = "#c6a46c" if mount in ("wall", "floor", "table") else "#e4e0d8"
        metal_mat = make_shell_mat(f"lmetal_{o['id']}", {"color": metal_hex}, "trim")
        mbsdf = metal_mat.node_tree.nodes["Principled BSDF"]
        mbsdf.inputs["Metallic"].default_value = 0.78 if mount in ("wall", "floor", "table") else 0.20
        mbsdf.inputs["Roughness"].default_value = 0.30

        diff_mat = bpy.data.materials.new(f"ldiff_{o['id']}")
        diff_mat.use_nodes = True
        dbsdf = diff_mat.node_tree.nodes["Principled BSDF"]
        shade_rgb = _hex_to_linear(lt.get("shade_color"), default=(0.93, 0.90, 0.84))
        dbsdf.inputs["Base Color"].default_value = (*shade_rgb, 1.0)
        dbsdf.inputs["Roughness"].default_value = 0.45
        if "Emission Color" in dbsdf.inputs:
            dbsdf.inputs["Emission Color"].default_value = (*lcol, 1.0)
            dbsdf.inputs["Emission Strength"].default_value = em_strength

        def _add_cyl(name: str, loc, radius: float, depth: float, mat):
            bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=radius, depth=depth, location=loc)
            cobj = bpy.context.active_object
            cobj.name = name
            cobj.data.materials.append(mat)
            cobj.parent = root
            return cobj

        if mount == "ceiling":
            r = max(0.07, min(w, dp) * 0.46)
            if cat_l in ("pendant", "chandelier") or h > 0.25:
                shade_h = min(0.28, h * 0.38)
                _add_cyl(f"{o['id']}_canopy", (0.0, 0.0, h - 0.015), min(0.08, r * 0.45), 0.03, metal_mat)
                rod_h = max(0.05, h - shade_h - 0.03)
                _add_cyl(f"{o['id']}_rod", (0.0, 0.0, shade_h + rod_h / 2), 0.008, rod_h, metal_mat)
                _add_cyl(f"{o['id']}_shade", (0.0, 0.0, shade_h / 2), r, shade_h, diff_mat)
            else:
                trim_h = min(0.035, max(0.015, h * 0.45))
                _add_cyl(f"{o['id']}_trim", (0.0, 0.0, h - trim_h / 2), r, trim_h, metal_mat)
                diff_h = max(0.015, h - trim_h * 0.5)
                _add_cyl(f"{o['id']}_diff", (0.0, 0.0, diff_h / 2), r * 0.86, diff_h, diff_mat)
        elif mount == "wall":
            bp = add_box(f"{o['id']}_backplate", (0.0, -dp * 0.36, h * 0.5), (min(w * 0.72, 0.11), 0.02, min(h * 0.55, 0.14)), 0.0, metal_mat)
            bp.parent = root
            r = max(0.032, min(w, dp) * 0.36)
            _add_cyl(f"{o['id']}_body", (0.0, dp * 0.08, h * 0.5), r, h * 0.86, metal_mat)
            _add_cyl(f"{o['id']}_cap_top", (0.0, dp * 0.08, h * 0.94), r * 0.88, 0.014, diff_mat)
            _add_cyl(f"{o['id']}_cap_bot", (0.0, dp * 0.08, h * 0.06), r * 0.88, 0.014, diff_mat)
        else:
            r_shade = max(0.10, min(w, dp) * 0.46)
            shade_h = min(0.36, max(0.16, h * (0.22 if mount == "floor" else 0.44)))
            base_r = r_shade * (0.68 if mount == "floor" else 0.55)
            base_h = 0.028 if mount == "floor" else max(0.08, h * 0.35)
            _add_cyl(f"{o['id']}_base", (0.0, 0.0, base_h / 2), base_r, base_h, metal_mat)
            stem_h = max(0.08, h - shade_h * 0.7 - base_h)
            _add_cyl(f"{o['id']}_stem", (0.0, 0.0, base_h + stem_h / 2), 0.011, stem_h, metal_mat)
            _add_cyl(f"{o['id']}_shade", (0.0, 0.0, h - shade_h / 2), r_shade, shade_h, diff_mat)

    lamp_mult = 1.35 if preset in ("evening", "night") else 0.25
    dimmer = float(lighting.get("lamp_dimmer", 1.0))

    for o in objs:
        p = o["pose"]
        dims = o["dims"]
        cat = (o.get("category") or "").lower()
        pose_z = _support_z_for_object(o, objs) if ground_props else float(p["z"])
        lt = _effective_light(o)

        # Resolve GLB path: glb_dir/<id>.glb (preferred override), scene_dir/<asset> if mesh, or glb_dir/<stem>.glb
        glb_path = None
        asset_rel = o.get("asset")
        if glb_dir:
            for cand in (glb_dir / f"{o['id']}.glb", glb_dir / (Path(asset_rel).stem + ".glb") if asset_rel else None):
                if cand and cand.exists():
                    glb_path = cand
                    break
        if glb_path is None and o.get("asset_kind") == "mesh" and asset_rel and (scene_dir / asset_rel).exists():
            glb_path = scene_dir / asset_rel

        is_raw_scan = bool(asset_rel and "-idol" not in asset_rel and o.get("source") == "scanned" and o.get("asset_kind") != "mesh")
        if is_raw_scan and cat == "electronics":
            root = bpy.data.objects.new(o["id"], None)
            scn.collection.objects.link(root)
            build_parametric_monitors(o, root)
            root.location = (p["x"], p["y"], pose_z)
            root.rotation_euler = (math.radians(p.get("pitch", 0)), math.radians(p.get("roll", 0)), math.radians(p.get("yaw", 0)))
        elif is_raw_scan and cat == "storage" and dims["w"] > 1.0 and glb_path is None:
            root = bpy.data.objects.new(o["id"], None)
            scn.collection.objects.link(root)
            build_parametric_sideboard(o, root)
            root.location = (p["x"], p["y"], pose_z)
            root.rotation_euler = (math.radians(p.get("pitch", 0)), math.radians(p.get("roll", 0)), math.radians(p.get("yaw", 0)))
        elif glb_path is not None:
            if is_raw_scan and glb_path.stat().st_size < 200_000:
                continue
            mise_zup = _glb_is_mise_zup(glb_path)
            bpy.ops.object.select_all(action="DESELECT")
            bpy.ops.import_scene.gltf(filepath=str(glb_path))
            imported = list(bpy.context.selected_objects)
            root = bpy.data.objects.new(o["id"], None)
            scn.collection.objects.link(root)
            for sel in imported:
                if sel.parent is None:
                    if mise_zup and (abs(sel.rotation_euler.x - math.pi / 2) < 0.05 or abs(sel.rotation_quaternion.x - math.sqrt(0.5)) < 0.05):
                        sel.rotation_mode = "XYZ"
                        sel.rotation_euler = (0.0, 0.0, 0.0)
                    sel.parent = root
                if sel.type == "MESH":
                    if mise_zup and len(sel.data.vertices) > 0:
                        rot_fix = mathutils.Matrix.Rotation(-math.pi / 2, 4, "X")
                        sel.data.transform(rot_fix)
                        sel.data.update()
                    has_tex = any(_mat_has_image_texture(m) for m in sel.data.materials)
                    if has_tex:
                        tune_textured_pbr(sel, cat)
                    elif not sel.data.materials or (sel.data.color_attributes and len(sel.data.materials) <= 1):
                        apply_vcol_pbr(sel, cat)
            root.location = (p["x"], p["y"], pose_z)
            root.rotation_euler = (math.radians(p.get("pitch", 0)), math.radians(p.get("roll", 0)), math.radians(p.get("yaw", 0)))
        elif lt is not None:
            root = bpy.data.objects.new(o["id"], None)
            scn.collection.objects.link(root)
            build_parametric_light_fixture(o, lt, root)
            root.location = (p["x"], p["y"], pose_z)
            root.rotation_euler = (math.radians(p.get("pitch", 0)), math.radians(p.get("roll", 0)), math.radians(p.get("yaw", 0)))
        else:
            continue

        if lt and lt.get("enabled", True):
            aim = lt.get("aim") or "omni"
            mount = lt.get("mount") or "floor"
            l_mult = 0.65 if (mount == "ceiling" and preset == "day") else lamp_mult
            energy = float(lt.get("intensity_lm", 450)) / 9.5 * l_mult * dimmer
            lcol = _kelvin_to_rgb(lt.get("color_temp_k", 2700))
            beam_rad = math.radians(max(20.0, min(165.0, float(lt.get("beam_deg") or 90.0))))
            bz = float(lt["offset_z"])
            yaw_rad = math.radians(float(p.get("yaw", 0.0)))
            fwd_x, fwd_y = -math.sin(yaw_rad), math.cos(yaw_rad)

            def _spawn_spot(suffix: str, loc, rot_euler, e_w: float, soft_r: float = 0.08):
                ld = bpy.data.lights.new(f"light_{o['id']}_{suffix}", type="SPOT")
                ld.energy = e_w
                ld.color = lcol
                ld.spot_size = beam_rad
                ld.spot_blend = 0.65
                ld.shadow_soft_size = soft_r
                lobj = bpy.data.objects.new(f"light_{o['id']}_{suffix}", ld)
                lobj.location = loc
                lobj.rotation_euler = rot_euler
                scn.collection.objects.link(lobj)

            def _spawn_point(suffix: str, loc, e_w: float, soft_r: float = 0.14):
                ld = bpy.data.lights.new(f"light_{o['id']}_{suffix}", type="POINT")
                ld.energy = e_w
                ld.color = lcol
                ld.shadow_soft_size = soft_r
                lobj = bpy.data.objects.new(f"light_{o['id']}_{suffix}", ld)
                lobj.location = loc
                scn.collection.objects.link(lobj)

            if aim == "down":
                # Blender SPOT points down -Z at rotation (0, 0, 0)
                _spawn_spot("down", (p["x"], p["y"], pose_z + bz - 0.02), (0.0, 0.0, 0.0), energy * 1.15, soft_r=0.12)
                _spawn_point("bounce", (p["x"], p["y"], pose_z + bz - 0.06), energy * 0.18, soft_r=0.22)
            elif aim == "up":
                _spawn_spot("up", (p["x"], p["y"], pose_z + bz + 0.03), (math.pi, 0.0, 0.0), energy * 1.05, soft_r=0.09)
            elif aim == "up_down":
                sx = p["x"] + fwd_x * (float(dims["d"]) * 0.25 + 0.04)
                sy = p["y"] + fwd_y * (float(dims["d"]) * 0.25 + 0.04)
                _spawn_spot("up", (sx, sy, pose_z + dims["h"] * 0.90), (math.pi, 0.0, 0.0), energy * 0.65, soft_r=0.05)
                _spawn_spot("down", (sx, sy, pose_z + dims["h"] * 0.10), (0.0, 0.0, 0.0), energy * 0.65, soft_r=0.05)
                _spawn_point("fill", (sx + fwd_x * 0.05, sy + fwd_y * 0.05, pose_z + bz), energy * 0.15, soft_r=0.10)
            elif aim == "forward":
                # Rotate -Z to face local +Y (yaw_rad)
                _spawn_spot("fwd", (p["x"] + fwd_x * 0.08, p["y"] + fwd_y * 0.08, pose_z + bz), (math.pi / 2, 0.0, yaw_rad), energy * 1.05, soft_r=0.08)
            else:
                _spawn_point("omni", (p["x"], p["y"], pose_z + bz), energy, soft_r=0.16)

    cams = json.loads(cameras_path.read_text())
    if isinstance(cams, dict):
        cams = [cams]
    out_dir.mkdir(parents=True, exist_ok=True)
    cam_data = bpy.data.cameras.new("Cam")
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    scn.collection.objects.link(cam_obj)
    scn.camera = cam_obj

    for i, c in enumerate(cams):
        if "w2c" in c and "K" in c:
            W_c, H_c = c.get("size", [width, height])
            scn.render.resolution_x = int(W_c)
            scn.render.resolution_y = int(H_c)
            K = c["K"]
            w2c = mathutils.Matrix(c["w2c"])
            c2w_cv = w2c.inverted()
            cv_to_bl = mathutils.Matrix(((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))
            cam_obj.matrix_world = c2w_cv @ cv_to_bl
            cam_data.sensor_fit = "HORIZONTAL"
            cam_data.sensor_width = 36.0
            cam_data.lens = 36.0 * float(K[0][0]) / float(W_c)
            cam_data.shift_x = -(float(K[0][2]) - float(W_c) / 2.0) / float(W_c)
            cam_data.shift_y = (float(K[1][2]) - float(H_c) / 2.0) / float(W_c)
        else:
            eye = mathutils.Vector(c["eye"])
            tgt = mathutils.Vector(c["target"])
            cam_data.lens_unit = "FOV"
            cam_data.angle = math.radians(float(c.get("fov_deg", 65.0)))
            cam_obj.location = eye
            cam_obj.rotation_euler = (tgt - eye).to_track_quat("-Z", "Y").to_euler()
        name = Path(c.get("name") or f"cam_{i}").stem
        out_path = out_dir / f"{name}.png"
        scn.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        print(f"[cycles] rendered {out_path}", flush=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-dir", type=Path, required=True)
    ap.add_argument("--variant", default="main")
    ap.add_argument("--cameras", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--glb-dir", type=Path, default=None)
    ap.add_argument("--screen-textures-dir", type=Path, default=None)
    ap.add_argument("--light", default=None)
    ap.add_argument("--samples", type=int, default=192)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--exposure", type=float, default=0.0)
    ap.add_argument("--window-energy", type=float, default=180.0)
    ap.add_argument("--default-curtains", action="store_true")
    ap.add_argument("--no-ground-props", action="store_true")
    a = ap.parse_args(argv)
    build_and_render(
        a.scene_dir, a.variant, a.cameras, a.out,
        glb_dir=a.glb_dir, screen_textures_dir=a.screen_textures_dir,
        light_override=a.light, samples=a.samples,
        width=a.width, height=a.height, exposure=a.exposure,
        window_energy=a.window_energy, default_curtains=a.default_curtains,
        ground_props=not a.no_ground_props,
    )


if __name__ == "__main__":
    main()
