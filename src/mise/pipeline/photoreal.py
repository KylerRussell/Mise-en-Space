"""End-to-end photorealistic Cycles + micro-detail polish orchestration for Mise-en-Space scenes.

Provides:
- ``default_room_cameras(scene, variant)``: automatic eye-level corner viewpoints for each room.
- ``extract_screen_crops_from_frame(...)``: optional real monitor screen & PC glow crops from a
  reference video frame for exact-frame photoreal validation.
- ``render_cycles_scene(...)``: packs a scene's JSON, finishes, and GLB meshes, runs Blender 4.3
  Cycles GPU (either locally if ``blender`` is installed or on a managed Colab GPU session with
  guaranteed teardown), optionally chains ``micro_polish.py``, and downloads the renders.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np

COLAB_SCRIPTS = Path(__file__).resolve().parents[3] / "scripts" / "colab"
COLAB_CONFIG = Path.home() / ".config" / "colab-cli" / "mise-sessions.json"
BLENDER_URL = "https://download.blender.org/release/Blender4.3/blender-4.3.2-linux-x64.tar.xz"


def default_room_cameras(scene, variant: str = "main", eye_z: float = 1.48, fov_deg: float = 65.0) -> list[dict]:
    """Generate 2 clean eye-level interior views for the primary space (or each space)."""
    cams: list[dict] = []
    for sp in scene.room.space_list():
        poly = np.asarray(sp.polygon, dtype=float)
        if len(poly) < 3:
            continue
        min_x, min_y = poly.min(axis=0)
        max_x, max_y = poly.max(axis=0)
        cx, cy = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0
        w, d = max_x - min_x, max_y - min_y
        if w < 1.2 or d < 1.2:
            continue
        margin = 0.45
        # Looking north from south-center, and looking diagonally from SW corner
        cams.append({
            "name": f"{sp.id}_{variant}_north.png",
            "eye": [round(cx, 3), round(min_y + margin, 3), eye_z],
            "target": [round(cx, 3), round(max_y - 0.2, 3), 1.05],
            "fov_deg": fov_deg,
        })
        cams.append({
            "name": f"{sp.id}_{variant}_diag.png",
            "eye": [round(min_x + margin, 3), round(min_y + margin, 3), eye_z],
            "target": [round(max_x - margin, 3), round(max_y - margin, 3), 1.0],
            "fov_deg": fov_deg,
        })
        break  # primary room by default
    return cams


def extract_screen_crops_from_frame(
    frame_path: Path,
    camera: dict,
    electronics_obj: dict,
    out_dir: Path,
    *,
    ground_z: float = 0.745,
) -> dict[str, str]:
    """Project parametric monitor quads + PC side window into a real video frame to crop crisp screen textures."""
    import cv2

    img = cv2.imread(str(frame_path))
    if img is None:
        raise FileNotFoundError(frame_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    W, H = camera["size"]
    K = np.asarray(camera["K"], dtype=np.float64)
    w2c = np.asarray(camera["w2c"], dtype=np.float64)
    sx_img, sy_img = img.shape[1] / W, img.shape[0] / H

    p = electronics_obj["pose"]
    d = electronics_obj["dims"]
    w_tot, h_tot = float(d["w"]), float(d["h"])
    n_mon = 3 if w_tot > 1.4 else (2 if w_tot > 0.9 else 1)
    mw = min(0.55, (w_tot * 0.76) / n_mon)
    mh = min(0.34, h_tot * 0.62)
    gap = 0.020
    span = n_mon * mw + (n_mon - 1) * gap
    x_start = w_tot * 0.09 - span / 2 + mw / 2
    z_mon = max(0.435, h_tot * 0.77)

    yaw = math.radians(float(p.get("yaw", 0.0)))
    c_y, s_y = math.cos(yaw), math.sin(yaw)
    R_obj = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]])
    t_obj = np.array([float(p["x"]), float(p["y"]), ground_z])

    def warp_quad(local_corners: np.ndarray, dst_w: int, dst_h: int, out_name: str) -> str | None:
        Pw = local_corners @ R_obj.T + t_obj
        Pc = Pw @ w2c[:3, :3].T + w2c[:3, 3]
        if (Pc[:, 2] < 0.2).any():
            return None
        uv = Pc[:, :2] / Pc[:, 2:] * np.diag(K)[:2] + K[:2, 2]
        uv[:, 0] *= sx_img
        uv[:, 1] *= sy_img
        if (uv[:, 0] < 0).any() or (uv[:, 0] >= img.shape[1]).any() or (uv[:, 1] < 0).any() or (uv[:, 1] >= img.shape[0]).any():
            return None
        # Slight 4% inset to avoid bezel pixels
        src_pts = uv.astype(np.float32)
        dst_pts = np.array([[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]], dtype=np.float32)
        Hm = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(img, Hm, (dst_w, dst_h), flags=cv2.INTER_CUBIC)
        out_p = out_dir / out_name
        cv2.imwrite(str(out_p), warped)
        return str(out_p)

    saved: dict[str, str] = {}
    for idx in range(n_mon):
        mx = x_start + idx * (mw + gap)
        ang = math.radians(-7 if idx == 0 else (7 if idx == n_mon - 1 else 0)) if n_mon == 3 else 0.0
        my = 0.025 if (n_mon == 3 and idx in (0, 2)) else 0.0
        hw, hh = (mw - 0.026) / 2.0, (mh - 0.028) / 2.0
        # TL, TR, BR, BL as seen by viewer looking from +local Y toward -local Y (viewer's left is +local x)
        ca, sa = math.cos(ang), math.sin(ang)
        pts = []
        for sx, sz in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            lx = mx + sx * hw * ca - 0.012 * sa
            ly = my + sx * hw * sa + 0.012 * ca
            lz = z_mon + sz * hh
            pts.append([lx, ly, lz])
        vis_idx = n_mon - 1 - idx
        res = warp_quad(np.array(pts), 512, 320, f"screen_{vis_idx}.png")
        if res:
            saved[f"screen_{vis_idx}"] = res

    if w_tot > 1.4:
        pc_x = x_start - mw / 2 - 0.155
        pc_h = 0.43
        hw, hh = 0.09, pc_h * 0.40
        pts = np.array([
            [pc_x + hw, 0.192, pc_h * 0.52 + hh],
            [pc_x - hw, 0.192, pc_h * 0.52 + hh],
            [pc_x - hw, 0.192, pc_h * 0.52 - hh],
            [pc_x + hw, 0.192, pc_h * 0.52 - hh],
        ])
        res = warp_quad(pts, 256, 448, "pc_front.png")
        if res:
            saved["pc_front"] = res

    return saved


def _colab(*args: str, timeout: float | None = None, check: bool = True, stdin: str | None = None) -> str:
    p = subprocess.run(["colab", "--config", str(COLAB_CONFIG), *args], capture_output=True, text=True,
                       input=stdin, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"colab {' '.join(args)} failed ({p.returncode}): {p.stderr[-1500:]}")
    return p.stdout


def render_cycles_scene(
    scene_dir: Path,
    out_dir: Path,
    *,
    variant: str = "main",
    cameras: list[dict] | Path | None = None,
    glb_dir: Path | None = None,
    screen_textures_dir: Path | None = None,
    light: str | None = None,
    samples: int = 256,
    width: int = 1280,
    height: int = 720,
    exposure: float = 0.0,
    window_energy: float = 180.0,
    default_curtains: bool = False,
    polish: bool = False,
    polish_strength: float = 0.18,
    local: bool = False,
    gpu: str = "A100,L4,G4,H100",
    session_name: str = "mise-cycles",
    say=print,
) -> dict:
    """Render a Mise scene in Blender Cycles (locally or on Colab GPU), with optional micro-detail polish."""
    from ..scene.models import Scene

    scene_dir, out_dir = Path(scene_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = Scene.model_validate_json((scene_dir / "scene.json").read_text())

    tmp = Path(tempfile.mkdtemp(prefix="mise-cycles-"))
    try:
        if cameras is None:
            cam_list = default_room_cameras(scene, variant)
            cam_path = tmp / "cameras.json"
            cam_path.write_text(json.dumps(cam_list, indent=2))
        elif isinstance(cameras, Path):
            cam_path = cameras
        else:
            cam_path = tmp / "cameras.json"
            cam_path.write_text(json.dumps(cameras, indent=2))

        if local:
            blender = shutil.which("blender")
            if not blender:
                raise RuntimeError("local blender binary not found on PATH; omit --local to run on Colab GPU")
            cmd = [
                blender, "--background", "--python", str(COLAB_SCRIPTS / "blender_render.py"), "--",
                "--scene-dir", str(scene_dir), "--variant", variant,
                "--cameras", str(cam_path), "--out", str(out_dir),
                "--samples", str(samples), "--width", str(width), "--height", str(height),
                "--exposure", str(exposure), "--window-energy", str(window_energy),
            ]
            if glb_dir:
                cmd += ["--glb-dir", str(glb_dir)]
            if screen_textures_dir:
                cmd += ["--screen-textures-dir", str(screen_textures_dir)]
            if light:
                cmd += ["--light", light]
            if default_curtains:
                cmd += ["--default-curtains"]
            subprocess.run(cmd, check=True)
            return {"mode": "local", "out": str(out_dir), "files": sorted(p.name for p in out_dir.glob("*.png"))}

        # Pack lightweight scene bundle (scene.json + finishes + GLB meshes + optional screen textures)
        pack = tmp / "cycles_in.tgz"
        with tarfile.open(pack, "w:gz") as tar:
            tar.add(scene_dir / "scene.json", "work/scene/scene.json")
            if (scene_dir / "finishes").exists():
                for f in (scene_dir / "finishes").iterdir():
                    if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                        tar.add(f, f"work/scene/finishes/{f.name}")
            if (scene_dir / "objects").exists():
                for f in (scene_dir / "objects").glob("*.glb"):
                    tar.add(f, f"work/scene/objects/{f.name}")
            if (scene_dir / "assets").exists():
                for f in (scene_dir / "assets").rglob("*.glb"):
                    tar.add(f, f"work/scene/assets/{f.relative_to(scene_dir / 'assets').as_posix()}")
            if glb_dir and Path(glb_dir).exists():
                for f in Path(glb_dir).glob("*.glb"):
                    tar.add(f, f"work/glb/{f.name}")
            if screen_textures_dir and Path(screen_textures_dir).exists():
                for f in Path(screen_textures_dir).iterdir():
                    if f.is_file() and f.suffix.lower() in (".png", ".jpg", ".jpeg"):
                        tar.add(f, f"work/screens/{f.name}")
            tar.add(cam_path, "work/cameras.json")

        got_gpu = None
        for g in gpu.split(","):
            try:
                say(f"[cycles] starting Colab session {session_name} ({g.strip()})")
                _colab("new", "-s", session_name, "--gpu", g.strip(), timeout=600)
                got_gpu = g.strip()
                break
            except Exception as e:
                say(f"[cycles] {g.strip()} unavailable: {str(e).splitlines()[-1][-120:]}")
                _colab("stop", "-s", session_name, check=False, timeout=180)
        if not got_gpu:
            raise RuntimeError(f"could not allocate any Colab GPU from {gpu}")

        try:
            _colab("upload", "-s", session_name, str(pack), "/content/cycles_in.tgz", timeout=600)
            _colab("upload", "-s", session_name, str(COLAB_SCRIPTS / "blender_render.py"), "/content/blender_render.py", timeout=120)
            if polish:
                _colab("upload", "-s", session_name, str(COLAB_SCRIPTS / "micro_polish.py"), "/content/micro_polish.py", timeout=120)

            b_args = [
                "--scene-dir", "/content/work/scene", "--variant", variant,
                "--cameras", "/content/work/cameras.json", "--out", "/content/out",
                "--samples", str(samples), "--width", str(width), "--height", str(height),
                "--exposure", str(exposure), "--window-energy", str(window_energy),
            ]
            if glb_dir:
                b_args += ["--glb-dir", "/content/work/glb"]
            if screen_textures_dir:
                b_args += ["--screen-textures-dir", "/content/work/screens"]
            if light:
                b_args += ["--light", light]
            if default_curtains:
                b_args += ["--default-curtains"]

            setup_and_run = f"""
import os, subprocess, sys
os.makedirs("/content/out", exist_ok=True)
subprocess.run(["tar", "xzf", "/content/cycles_in.tgz", "-C", "/content"], check=True)
if not os.path.exists("/content/blender/blender"):
    print("[cycles] downloading Blender 4.3.2...", flush=True)
    subprocess.run(["wget", "-q", "{BLENDER_URL}", "-O", "/content/blender.tar.xz"], check=True)
    subprocess.run(["mkdir", "-p", "/content/blender"], check=True)
    subprocess.run(["tar", "-xf", "/content/blender.tar.xz", "-C", "/content/blender", "--strip-components=1"], check=True)
cmd = ["/content/blender/blender", "--background", "--python", "/content/blender_render.py", "--", *{b_args!r}]
subprocess.run(cmd, check=True)
"""
            if polish:
                setup_and_run += f"""
subprocess.run([sys.executable, "-u", "/content/micro_polish.py", "--images", "/content/out",
                "--out", "/content/out", "--strength", "{polish_strength}"], check=True)
"""
            setup_and_run += """
subprocess.run(["tar", "czf", "/content/cycles_out.tgz", "-C", "/content", "out"], check=True)
print("[cycles] COMPLETE", flush=True)
"""
            say("[cycles] running Blender Cycles" + (" + micro_polish" if polish else "") + " on Colab...")
            t0 = time.time()
            out_log = _colab("exec", "-s", session_name, "--timeout", "900", stdin=setup_and_run, timeout=960)
            say(out_log[-1000:])
            got = tmp / "cycles_out.tgz"
            _colab("download", "-s", session_name, "/content/cycles_out.tgz", str(got), timeout=300)
            with tarfile.open(got) as tar:
                for m in tar.getmembers():
                    if m.name.startswith("out/") and m.isfile() and ".." not in m.name:
                        m.name = m.name[len("out/"):]
                        tar.extract(m, out_dir, filter="data")
            return {
                "mode": f"colab:{got_gpu}",
                "seconds": round(time.time() - t0, 1),
                "out": str(out_dir),
                "files": sorted(p.name for p in out_dir.glob("*.png")),
            }
        finally:
            _colab("stop", "-s", session_name, check=False, timeout=180)
            say(f"[cycles] stopped {session_name}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
