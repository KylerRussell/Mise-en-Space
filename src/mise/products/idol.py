"""Client for Idol image-to-3D (base: Gaussian-splat `.ply`; Max: GLB mesh).

What the project plan states about the API, and what this code relies on:
  * base Idol returns a centered Gaussian-splat `.ply` with no stated up
    axis or units, and its splats carry base color only (no higher-order SH);
  * input takes an ``image_type`` of ``real`` (photos) or ``synthetic`` (renders);
  * Idol Max returns ``model_glb``, upright in +Y-up coordinates, at $0.20/generation.

NOT VERIFIED here (the docs hosts were unreachable when this was written):
the exact endpoint ids, the input field name for the image URL and the
output field names for the `.ply`. They are settings (`IdolConfig`) and
the response is searched for the first `.ply`/`.glb` URL, so a mismatch
shows up as a clear error rather than a silent bad asset. Check them
against the docs before first use:
  https://fal.ai/models/speridlabs/idol/max/llms.txt
  https://www.pixazo.ai/models/idol.md

The transport is fal's generic queue API (submit, poll status, fetch result).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx


@dataclass
class IdolConfig:
    base_model: str = os.environ.get("IDOL_MODEL", "speridlabs/idol")
    max_model: str = os.environ.get("IDOL_MAX_MODEL", "speridlabs/idol/max")
    queue_url: str = os.environ.get("FAL_QUEUE_URL", "https://queue.fal.run")
    image_field: str = os.environ.get("IDOL_IMAGE_FIELD", "image_url")
    api_key: str | None = field(default_factory=lambda: os.environ.get("FAL_KEY"))
    poll_s: float = 2.0
    timeout_s: float = 600.0


@dataclass
class IdolResult:
    kind: Literal["splat", "mesh"]
    path: Path
    up_axis: tuple[float, float, float] | None  # declared up in asset frame, if known
    raw: dict
    cost_usd: float | None = None
    camera_dir: tuple[float, float, float] | None = None  # from the input camera toward the object, asset frame
    up_certain: bool = False  # up_axis is the generator's convention, not a guess


class IdolError(RuntimeError):
    pass


def find_asset_url(obj: Any, exts: tuple[str, ...]) -> str | None:
    """Depth-first search of a response for the first URL ending in one of `exts`."""
    if isinstance(obj, str):
        base = obj.split("?")[0].lower()
        return obj if obj.startswith("http") and base.endswith(exts) else None
    if isinstance(obj, dict):
        # prefer conventional keys first
        for k in ("model_glb", "ply", "splat", "model", "file", "output"):
            if k in obj:
                u = find_asset_url(obj[k], exts)
                if u:
                    return u
        for v in obj.values():
            u = find_asset_url(v, exts)
            if u:
                return u
    if isinstance(obj, list):
        for v in obj:
            u = find_asset_url(v, exts)
            if u:
                return u
    return None


class IdolClient:
    def __init__(self, cfg: IdolConfig | None = None, http: httpx.Client | None = None):
        self.cfg = cfg or IdolConfig()
        self.http = http or httpx.Client(timeout=60)

    def _headers(self) -> dict:
        if not self.cfg.api_key:
            raise IdolError("FAL_KEY is not set")
        return {"Authorization": f"Key {self.cfg.api_key}", "Content-Type": "application/json"}

    def _run(self, model: str, payload: dict) -> dict:
        r = self.http.post(f"{self.cfg.queue_url}/{model}", json=payload, headers=self._headers())
        r.raise_for_status()
        sub = r.json()
        status_url = sub.get("status_url") or f"{self.cfg.queue_url}/{model}/requests/{sub['request_id']}/status"
        result_url = sub.get("response_url") or f"{self.cfg.queue_url}/{model}/requests/{sub['request_id']}"
        t0 = time.time()
        while True:
            s = self.http.get(status_url, headers=self._headers())
            s.raise_for_status()
            st = s.json().get("status")
            if st == "COMPLETED":
                break
            if st in ("FAILED", "ERROR", "CANCELLED"):
                raise IdolError(f"generation {st}: {s.json()}")
            if time.time() - t0 > self.cfg.timeout_s:
                raise IdolError("generation timed out")
            time.sleep(self.cfg.poll_s)
        res = self.http.get(result_url, headers=self._headers())
        res.raise_for_status()
        return res.json()

    def generate(self, image_url: str, out_dir: Path, image_type: Literal["real", "synthetic"] = "real",
                 mesh: bool = False) -> IdolResult:
        model = self.cfg.max_model if mesh else self.cfg.base_model
        payload = {self.cfg.image_field: image_url, "image_type": image_type}
        raw = self._run(model, payload)
        exts = (".glb",) if mesh else (".ply", ".splat")
        url = find_asset_url(raw, exts)
        if not url:
            raise IdolError(f"no {'/'.join(exts)} URL in response keys {list(raw)}; check IdolConfig against the docs")
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / ("model.glb" if mesh else "model.ply")
        with self.http.stream("GET", url) as r:
            r.raise_for_status()
            with open(path, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        return IdolResult(kind="mesh" if mesh else "splat", path=path,
                          up_axis=(0.0, 1.0, 0.0) if mesh else None, raw=raw, cost_usd=0.20 if mesh else None)


class IdolColab:
    """Idol (speridlabs/idol, open weights) run on the owner's Colab GPU instead of a hosted API.

    Each call packs the product image, runs scripts/colab/idol_run.py on a fresh `mise-idol-*`
    session through run_learned_recon.py --idol, and fetches the splat. A few minutes per call,
    most of it starting the VM and installing Idol. Needs a Hugging Face login on this machine
    whose account has accepted the terms of Idol's gated encoders (DINOv3, FLUX.2-dev).

    Results are kept in `cache_dir` by image URL. `prefetch` runs many images on one VM (about a
    minute each after the VM is up), so the imports that follow find their splats there at once.
    """

    accepts_paths = True  # generate() also reads a local image file (a cleaned copy of a listing photo)

    def __init__(self, repo: Path | None = None, gpu: str = "L4,G4,A100,H100", num_gaussians: int = 262144,
                 runner=None, http: httpx.Client | None = None, cache_dir: Path | None = None):
        self.repo = Path(repo) if repo else Path(__file__).resolve().parents[3]
        self.gpu, self.num_gaussians = gpu, num_gaussians
        self.http = http or httpx.Client(timeout=60, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
        self.run = runner or self._run
        self.cache_dir = Path(cache_dir) if cache_dir else self.repo / "data" / "products" / "idol-cache"

    def _run(self, cmd: list[str], log: Path) -> int:
        import subprocess

        with open(log, "w") as fh:
            return subprocess.run(cmd, cwd=self.repo, stdout=fh, stderr=subprocess.STDOUT).returncode

    @staticmethod
    def key(image_url: str) -> str:
        import hashlib

        return hashlib.sha1(image_url.encode()).hexdigest()[:16]

    def _fetch_image(self, image_url: str, dest_stem: Path) -> Path:
        suf = Path(image_url.split("?")[0]).suffix.lower()
        dest = dest_stem.with_suffix(suf if suf in (".jpg", ".jpeg", ".png", ".webp") else ".jpg")
        if image_url.startswith(("http://", "https://")):
            r = self.http.get(image_url)
            r.raise_for_status()
            data = r.content
        else:
            data = Path(image_url).read_bytes()
        try:  # a cut-out with a drop shadow in its alpha: Idol would keep the shadow as part of the object
            import io

            from PIL import Image

            im = Image.open(io.BytesIO(data))
            if im.mode in ("RGBA", "LA", "P") and (im.mode != "P" or "transparency" in im.info):
                flat = Image.new("RGB", im.size, (255, 255, 255))
                flat.paste(im.convert("RGBA"), mask=im.convert("RGBA").getchannel(3))
                dest = dest.with_suffix(".png")
                flat.save(dest)
                return dest
        except Exception:  # not an image PIL reads: pass it on as it came
            pass
        dest.write_bytes(data)
        return dest

    def _launch(self, inp: Path, run_out: Path, log: Path) -> int:
        import sys
        import uuid

        cmd = [sys.executable, str(self.repo / "scripts" / "colab" / "run_learned_recon.py"),
               f"idol-{uuid.uuid4().hex[:6]}", "--idol", str(inp), "--gpu", self.gpu, "--out", str(run_out),
               "--num-gaussians", str(self.num_gaussians)]
        return self.run(cmd, log)

    def _store(self, run_out: Path, stem: str, image_url: str) -> None:
        import json
        import shutil

        d = self.cache_dir / self.key(image_url)
        d.mkdir(parents=True, exist_ok=True)
        for suffix in (".ply", "_camera.json", "_input.png"):
            if (run_out / f"{stem}{suffix}").exists():
                shutil.copy(run_out / f"{stem}{suffix}", d / f"product{suffix}")
        (d / "source.json").write_text(json.dumps({"image_url": image_url}))

    def prefetch(self, items: list[tuple[str, str]], work_dir: Path) -> dict[str, bool]:
        """Run Idol once for many (image_url, image_type) pairs and cache each splat. Returns url -> cached."""
        import json

        work_dir = Path(work_dir)
        inp = work_dir / "idol-in"
        inp.mkdir(parents=True, exist_ok=True)
        jobs, todo = [], {}
        for url, image_type in items:
            if (self.cache_dir / self.key(url) / "product.ply").exists() or url in todo:
                continue
            f = self._fetch_image(url, inp / self.key(url))
            jobs.append({"name": f.name, "mode": image_type})
            todo[url] = self.key(url)
        if jobs:
            (inp / "images.json").write_text(json.dumps(jobs))
            run_out = work_dir / "idol-out"
            self._launch(inp, run_out, work_dir / "idol.log")
            for url, stem in todo.items():
                if (run_out / f"{stem}.ply").exists():
                    self._store(run_out, stem, url)
        return {url: (self.cache_dir / self.key(url) / "product.ply").exists() for url, _ in items}

    def generate(self, image_url: str, out_dir: Path, image_type: Literal["real", "synthetic"] = "real",
                 mesh: bool = False) -> IdolResult:
        import json
        import shutil

        if mesh:
            raise IdolError("Idol on Colab makes splats only (Idol Max meshes are the hosted API)")
        out_dir = Path(out_dir)
        run_out = out_dir / "idol-out"
        cached = self.cache_dir / self.key(image_url)
        if (cached / "product.ply").exists():  # made earlier, e.g. by prefetch
            run_out.mkdir(parents=True, exist_ok=True)
            for f in cached.iterdir():
                shutil.copy(f, run_out / f.name)
        else:
            inp = out_dir / "idol-in"
            inp.mkdir(parents=True, exist_ok=True)
            f = self._fetch_image(image_url, inp / "product")
            (inp / "images.json").write_text(json.dumps([{"name": f.name, "mode": image_type}]))
            code = self._launch(inp, run_out, out_dir / "idol.log")
            if code != 0 or not (run_out / "product.ply").exists():
                tail = (out_dir / "idol.log").read_text()[-600:] if (out_dir / "idol.log").exists() else ""
                raise IdolError(f"Idol on Colab failed (exit {code}): {tail}")
            self._store(run_out, "product", image_url)
        dest = out_dir / "model.ply"
        dest.write_bytes((run_out / "product.ply").read_bytes())
        meta = json.loads((run_out / "meta.json").read_text()) if (run_out / "meta.json").exists() else {}
        cam = run_out / "product_camera.json"
        return IdolResult(kind="splat", path=dest, up_axis=IDOL_PLY_UP, raw=meta, up_certain=True,
                          camera_dir=idol_camera_dir(json.loads(cam.read_text())) if cam.exists() else None)


# Idol works z-up; its save_ply turns that +90 degrees about x "to y-up", which sends +z to -y: in the saved
# .ply up is -y (checked on real photos and product shots: +y up puts every object on its head).
IDOL_PLY_UP = (0.0, -1.0, 0.0)


def idol_camera_dir(cam: dict) -> tuple[float, float, float]:
    """Idol's predicted input camera (yaw, pitch about its z-up object) as the direction from the camera
    toward the object in the saved .ply's y-up frame (save_ply maps (x, y, z) -> (x, -z, y))."""
    import math

    yaw, pitch = float(cam["yaw"]), float(cam.get("pitch", 0.0))
    d = (math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch))  # toward the camera, z-up
    return (-d[0], d[2], -d[1])
