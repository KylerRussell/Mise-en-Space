"""Mesh-native PBR GLB reconstruction (Hunyuan3D-2 or Screened Poisson) on a Colab GPU.

    python mesh_reconstruct.py --images /content/in/images --out /content/out --backend hunyuan3d
    python mesh_reconstruct.py --ply-dir /content/in/plys --out /content/out --backend poisson

Backends:
- ``hunyuan3d`` (default): Runs Tencent Hunyuan3D-2 (shape diffusion + multi-view PBR UV
  texture painting) on RGBA cutouts or RGB + hint masks from ``images.json``, outputting sharp,
  UV-mapped textured ``.glb`` assets ready for Cycles and Three.js.
- ``poisson``: Converts existing Gaussian splat ``.ply`` files into watertight, smooth-shaded,
  vertex-colored ``.glb`` meshes via Open3D Screened Poisson + K-NN color projection.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def say(msg: str) -> None:
    print(f"[mesh-recon] {msg}", flush=True)


def load_hf_token(path: Path) -> None:
    if path.exists():
        d = Path.home() / ".cache" / "huggingface"
        d.mkdir(parents=True, exist_ok=True)
        tok = path.read_text().strip()
        (d / "token").write_text(tok)
        os.environ["HF_TOKEN"] = tok
        path.unlink()


def install_poisson() -> None:
    try:
        import open3d  # noqa: F401
        import trimesh  # noqa: F401
        return
    except ImportError:
        pass
    say("installing open3d + trimesh + scipy")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open3d", "trimesh", "scipy"], check=True)


def run_poisson(ply_dir: Path, out_dir: Path, target_tris: int = 45000, depth: int = 9, density_q: float = 0.014) -> dict:
    import numpy as np
    import open3d as o3d
    import trimesh

    SH_C0 = 0.28209479177387814
    out_dir.mkdir(parents=True, exist_ok=True)
    items = []

    for ply_path in sorted(ply_dir.glob("*.ply")):
        t0 = time.time()
        with open(ply_path, "rb") as fh:
            head = b""
            while not head.endswith(b"end_header\n"):
                head += fh.readline()
            lines = head.decode("ascii", errors="replace").splitlines()
            props = [ln.split()[-1] for ln in lines if ln.startswith("property ")]
            n = int(next(ln for ln in lines if ln.startswith("element vertex")).split()[-1])
            arr = np.frombuffer(fh.read(), dtype=np.float32, count=n * len(props)).reshape(n, len(props))
        idx_map = {name: i for i, name in enumerate(props)}
        xyz = arr[:, [idx_map["x"], idx_map["y"], idx_map["z"]]]
        op = arr[:, idx_map["opacity"]] if "opacity" in idx_map else np.full(n, 4.0, np.float32)
        alpha = 1.0 / (1.0 + np.exp(-op))
        keep = alpha > 0.18
        if keep.sum() < 400:
            keep = alpha > 0.05
        if keep.sum() < 100:
            say(f"skip {ply_path.name}: only {int(keep.sum())} points")
            continue
        pts = xyz[keep].astype(np.float64)
        if "f_dc_0" in idx_map:
            fdc = arr[keep][:, [idx_map["f_dc_0"], idx_map["f_dc_1"], idx_map["f_dc_2"]]]
            rgb = np.clip(0.5 + SH_C0 * fdc, 0.0, 1.0).astype(np.float64)
        else:
            rgb = np.full((len(pts), 3), 0.65, dtype=np.float64)

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd.colors = o3d.utility.Vector3dVector(rgb)
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=16, std_ratio=2.4)
        rgb = np.asarray(pcd.colors)
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.06, max_nn=30))
        pcd.orient_normals_consistent_tangent_plane(20)
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
        dens = np.asarray(densities)
        if density_q > 0 and len(dens) > 0:
            mesh.remove_vertices_by_mask(dens < float(np.quantile(dens, density_q)))
        mesh.remove_unreferenced_vertices()
        mesh.remove_degenerate_triangles()
        tris = target_tris if "sofa" not in ply_path.stem else max(target_tris, 55000)
        if len(mesh.triangles) > tris:
            mesh = mesh.simplify_quadric_decimation(tris)
        mesh = mesh.filter_smooth_taubin(number_of_iterations=4)
        mesh.compute_vertex_normals()

        v_arr = np.asarray(mesh.vertices)
        kdtree = o3d.geometry.KDTreeFlann(pcd)
        v_cols = np.empty((len(v_arr), 3), dtype=np.float64)
        for i, pt in enumerate(v_arr):
            k, idx, d2 = kdtree.search_knn_vector_3d(pt, 6)
            if k > 0:
                w = 1.0 / (np.asarray(d2[:k]) + 1e-6)
                v_cols[i] = (rgb[idx[:k]] * w[:, None]).sum(axis=0) / w.sum()
            else:
                v_cols[i] = 0.5
        rgba = np.concatenate([np.clip(v_cols * 255.0, 0, 255), np.full((len(v_cols), 1), 255.0)], axis=1).astype(np.uint8)
        tm = trimesh.Trimesh(vertices=v_arr, faces=np.asarray(mesh.triangles), vertex_colors=rgba, process=False)
        out_glb = out_dir / f"{ply_path.stem}.glb"
        tm.export(str(out_glb))
        dt = time.time() - t0
        say(f"{ply_path.name} -> {out_glb.name} ({len(mesh.triangles)} tris, {out_glb.stat().st_size / 1e6:.2f} MB, {dt:.1f}s)")
        items.append({"name": out_glb.name, "triangles": int(len(mesh.triangles)), "seconds": round(dt, 1)})
    return {"backend": "poisson", "items": items}


def install_hunyuan3d(with_paint: bool = True) -> bool:
    """Install Hunyuan3D-2 and (optionally) compile its texture-painting CUDA extensions."""
    repo = Path("/content/Hunyuan3D-2")
    if not repo.exists():
        say("cloning Tencent-Hunyuan/Hunyuan3D-2")
        subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git", str(repo)], check=True)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    say("installing core Hunyuan3D-2 Python deps")
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-q",
        "diffusers>=0.30,<0.34", "transformers==4.48.3", "accelerate", "einops", "omegaconf",
        "trimesh", "pymeshlab", "xatlas", "rembg", "onnxruntime", "scikit-image", "opencv-python-headless",
        "timm", "huggingface_hub", "pybind11", "pygltflib",
    ], check=True)

    paint_ready = False
    if with_paint:
        try:
            cr_dir = repo / "hy3dgen" / "texgen" / "custom_rasterizer"
            if cr_dir.exists():
                say("building Hunyuan3D-2 custom_rasterizer")
                subprocess.run([sys.executable, "setup.py", "install"], cwd=str(cr_dir), check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            dr_dir = repo / "hy3dgen" / "texgen" / "differentiable_renderer"
            if dr_dir.exists():
                say("building Hunyuan3D-2 differentiable_renderer")
                subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=str(dr_dir), check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            import torch  # noqa: F401  (loads libc10.so before custom_rasterizer)
            import custom_rasterizer  # noqa: F401
            paint_ready = True
            say("Hunyuan3D-2 paint extensions ready!")
        except Exception as e:
            say(f"warning: paint C++ ext build failed ({e}); will try pure-shape or fallback")
            paint_ready = False
    return paint_ready


def _prepare_rgba(src_path: Path, hint_path: Path | None = None):
    import numpy as np
    from PIL import Image, ImageFilter

    im = Image.open(src_path)
    if im.mode == "RGBA":
        rgba = im
    else:
        rgb = im.convert("RGB")
        if hint_path and hint_path.exists():
            h = Image.open(hint_path).convert("L").resize(rgb.size).filter(ImageFilter.GaussianBlur(2))
            rgba = rgb.copy()
            rgba.putalpha(h)
        else:
            from rembg import remove
            rgba = remove(rgb).convert("RGBA")

    # Tightly center object in a clean 1024x1024 RGBA frame with ~12% margin (optimal for Hunyuan3D-2)
    arr = np.asarray(rgba)
    alpha = arr[:, :, 3]
    ys, xs = np.nonzero(alpha > 20)
    if len(xs) > 50:
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        crop = rgba.crop((x0, y0, x1 + 1, y1 + 1))
        cw, ch = crop.size
        side = int(max(cw, ch) * 1.24)
        canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        canvas.paste(crop, ((side - cw) // 2, (side - ch) // 2))
        return canvas.resize((1024, 1024), Image.LANCZOS)
    return rgba.resize((1024, 1024), Image.LANCZOS)


def run_hunyuan3d(
    images_dir: Path,
    out_dir: Path,
    *,
    model_id: str = "tencent/Hunyuan3D-2",
    steps: int = 35,
    octree_resolution: int = 320,
    with_paint: bool = True,
    seed: int = 42,
) -> dict:
    t0 = time.time()
    paint_ready = install_hunyuan3d(with_paint=with_paint)
    import torch
    from hy3dgen.shapegen import FaceReducer, FloaterRemover, DegenerateFaceRemover, Hunyuan3DDiTFlowMatchingPipeline

    say(f"loading shape pipeline from {model_id} on {torch.cuda.get_device_name(0)}")
    shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_id)
    cleaner_floater = FloaterRemover()
    cleaner_degen = DegenerateFaceRemover()
    reducer = FaceReducer()

    out_dir.mkdir(parents=True, exist_ok=True)
    jobs_file = images_dir.parent / "images.json"
    if jobs_file.exists():
        jobs = json.loads(jobs_file.read_text())
    else:
        jobs = [{"name": p.name} for p in sorted(images_dir.glob("*.png")) + sorted(images_dir.glob("*.jpg"))]

    # Phase 1: Shape generation for all items (then free GPU VRAM before loading paint pipeline!)
    staged: list[tuple[str, object, object, float]] = []
    for j in jobs:
        src = images_dir / j["name"]
        if not src.exists():
            continue
        stem = j.get("id") or Path(j["name"]).stem.removesuffix("_cut")
        hint = (images_dir / j["hint"]) if j.get("hint") else None
        t_item = time.time()
        rgba = _prepare_rgba(src, hint)
        gen = torch.Generator(device="cuda").manual_seed(seed)
        mesh = shape_pipe(
            image=rgba,
            num_inference_steps=steps,
            octree_resolution=octree_resolution,
            generator=gen,
        )[0]
        mesh = cleaner_floater(mesh)
        mesh = cleaner_degen(mesh)
        mesh = reducer(mesh, max_facenum=40000)
        say(f"[shape] {stem} done in {time.time() - t_item:.1f}s ({len(mesh.faces)} faces)")
        staged.append((stem, mesh, rgba, time.time() - t_item))

    del shape_pipe
    torch.cuda.empty_cache()

    # Phase 2: PBR UV Texture painting for all generated shapes
    paint_pipe = None
    if with_paint and paint_ready and staged:
        try:
            from hy3dgen.texgen import Hunyuan3DPaintPipeline
            say(f"loading PBR paint pipeline from {model_id}")
            paint_pipe = Hunyuan3DPaintPipeline.from_pretrained(model_id)
        except Exception as e:
            say(f"warning: paint pipeline failed to load ({e}); outputting untextured meshes")
            paint_pipe = None

    items = []
    for stem, mesh, rgba, shape_s in staged:
        t_p = time.time()
        textured = False
        if paint_pipe is not None:
            try:
                mesh = paint_pipe(mesh, image=rgba)
                textured = True
            except Exception as e:
                say(f"warning: paint failed on {stem} ({e}); saving shape-only GLB")

        out_glb = out_dir / f"{stem}.glb"
        mesh.export(str(out_glb))
        dt = shape_s + (time.time() - t_p)
        say(f"{stem} -> {out_glb.name} (textured={textured}, {out_glb.stat().st_size / 1e6:.2f} MB, {dt:.1f}s)")
        items.append({
            "id": stem,
            "name": out_glb.name,
            "textured": textured,
            "bytes": int(out_glb.stat().st_size),
            "seconds": round(dt, 1),
        })
    if paint_pipe is not None:
        del paint_pipe
        torch.cuda.empty_cache()
    return {
        "backend": "hunyuan3d",
        "model": model_id,
        "textured_count": sum(1 for it in items if it["textured"]),
        "items": items,
        "total_seconds": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["hunyuan3d", "poisson"], default="hunyuan3d")
    ap.add_argument("--images", type=Path, help="folder with RGBA cutouts or RGB images + images.json in parent")
    ap.add_argument("--ply-dir", type=Path, help="folder with .ply splats (for --backend poisson)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="tencent/Hunyuan3D-2")
    ap.add_argument("--steps", type=int, default=35)
    ap.add_argument("--octree", type=int, default=320)
    ap.add_argument("--no-paint", action="store_true")
    ap.add_argument("--target-tris", type=int, default=45000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if a.images:
        load_hf_token(a.images.parent / "hf_token")

    if a.backend == "poisson":
        if not a.ply_dir:
            raise SystemExit("--ply-dir is required for --backend poisson")
        install_poisson()
        meta = run_poisson(a.ply_dir, a.out, target_tris=a.target_tris)
    else:
        if not a.images:
            raise SystemExit("--images is required for --backend hunyuan3d")
        meta = run_hunyuan3d(
            a.images, a.out, model_id=a.model, steps=a.steps,
            octree_resolution=a.octree, with_paint=not a.no_paint, seed=a.seed,
        )

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2))
    say(f"done: {len(meta['items'])} meshes written to {a.out}")


if __name__ == "__main__":
    main()
