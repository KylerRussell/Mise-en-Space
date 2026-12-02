"""Geometry-locked low-denoise photographic micro-detail polish on top of Blender Cycles renders.

    python micro_polish.py --images /content/in/images --out /content/out --strength 0.18

Unlike full-resynthesis image editors that can drift geometry or hallucinate furniture, this script
runs SDXL / RealVisXL img2img at very low denoising strength (0.14–0.22) starting directly from
the path-traced Cycles render's VAE latent, followed by gentle LAB luminance/color anchoring back
to the Cycles render so lighting, layout, and object positions stay 100% locked while surface
micro-textures (fabric weave, wood grain, foliage, subtle sensor grain) become photographic.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_MODEL = "SG161222/RealVisXL_V4.0"
DEFAULT_PROMPT = (
    "raw candid handheld smartphone interior photograph, natural window daylight, realistic fabric "
    "upholstery weave, authentic wood laminate grain, crisp painted cinder block texture, fine "
    "plant foliage, realistic subtle shadows and natural camera grain, 28mm wide angle lens"
)
DEFAULT_NEG = (
    "3d render, cgi, plastic, smooth clay, cartoon, painting, extra furniture, distorted geometry, "
    "oversaturated, hdr halo, blurry, artifacts, watermark, text"
)


def install() -> None:
    try:
        import diffusers  # noqa: F401
        import transformers  # noqa: F401
        return
    except ImportError:
        pass
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-q", "-U",
        "diffusers>=0.30", "transformers>=4.45", "accelerate", "safetensors", "opencv-python-headless",
    ], check=True)


def anchor_color(polished_rgb, base_rgb, keep_ratio: float = 0.45):
    """Anchor low-frequency color/exposure to the Cycles render while keeping high-frequency micro-detail."""
    import cv2
    import numpy as np

    p = cv2.cvtColor(np.asarray(polished_rgb, dtype=np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    b = cv2.cvtColor(np.asarray(base_rgb, dtype=np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    # Match low-frequency mean & std per channel gently so exposure/white-balance stay locked to Cycles
    for ch in range(3):
        p_blur = cv2.GaussianBlur(p[:, :, ch], (0, 0), 28.0)
        b_blur = cv2.GaussianBlur(b[:, :, ch], (0, 0), 28.0)
        p[:, :, ch] = p[:, :, ch] + keep_ratio * (b_blur - p_blur)
    p = np.clip(p, 0, 255).astype(np.uint8)
    return cv2.cvtColor(p, cv2.COLOR_LAB2RGB)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--strength", type=float, default=0.18, help="denoising strength (0.12-0.24 keeps geometry locked)")
    ap.add_argument("--steps", type=int, default=35)
    ap.add_argument("--cfg", type=float, default=4.5)
    ap.add_argument("--color-anchor", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    t0 = time.time()
    tok = a.images.parent / "hf_token"
    if tok.exists():
        os.makedirs(os.path.expanduser("~/.cache/huggingface"), exist_ok=True)
        os.replace(tok, os.path.expanduser("~/.cache/huggingface/token"))
    install()

    import torch
    from diffusers import AutoPipelineForImage2Image, DPMSolverMultistepScheduler
    from PIL import Image

    pipe = AutoPipelineForImage2Image.from_pretrained(
        a.model,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    pipe.enable_vae_tiling()
    pipe.enable_attention_slicing()
    pipe.to("cuda")
    print(f"[polish] loaded {a.model} on {torch.cuda.get_device_name(0)} in {time.time() - t0:.1f} s", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    jobs_file = a.images.parent / "images.json"
    if jobs_file.exists():
        jobs = json.loads(jobs_file.read_text())
    else:
        jobs = [{"name": p.name} for p in sorted(a.images.glob("*.png")) + sorted(a.images.glob("*.jpg"))]

    done = []
    for j in jobs:
        src_path = a.images / j["name"]
        if not src_path.exists():
            continue
        src = Image.open(src_path).convert("RGB")
        # Round to multiple of 8 for SDXL VAE
        w8 = max(512, (src.width // 8) * 8)
        h8 = max(512, (src.height // 8) * 8)
        inp = src.resize((w8, h8), Image.LANCZOS)
        prompt = j.get("prompt") or DEFAULT_PROMPT
        neg = j.get("negative_prompt") or DEFAULT_NEG
        strength = float(j.get("strength", a.strength))
        t_i = time.time()
        with torch.inference_mode():
            out_img = pipe(
                prompt=prompt,
                negative_prompt=neg,
                image=inp,
                strength=strength,
                num_inference_steps=a.steps,
                guidance_scale=a.cfg,
                generator=torch.Generator("cuda").manual_seed(a.seed),
            ).images[0]
        out_img = out_img.resize(src.size, Image.LANCZOS)
        if a.color_anchor > 0:
            out_img = Image.fromarray(anchor_color(out_img, src, keep_ratio=a.color_anchor))
        out_name = f"{Path(j['name']).stem}_polished.png"
        out_img.save(a.out / out_name)
        done.append(out_name)
        print(f"[polish] {out_name} (strength={strength}) in {time.time() - t_i:.1f} s", flush=True)

    (a.out / "meta.json").write_text(json.dumps({
        "model": a.model,
        "strength": a.strength,
        "steps": a.steps,
        "cfg": a.cfg,
        "images": done,
        "seconds": round(time.time() - t0, 1),
    }, indent=2))


if __name__ == "__main__":
    main()
