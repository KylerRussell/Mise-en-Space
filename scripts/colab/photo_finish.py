"""Turn rough renders of a layout into photo-like images on a Colab GPU, with an image-editing model.

    python photo_finish.py --images /content/in/images --out /content/out

images.json: [{"name": "north_vb6b9b9.png", "prompt": "...", "light": "...", "reference": "ref.jpg"}].
`prompt` names what the camera sees. `light` is the light the picture should show (time of day, sources,
warm or cool); without it the model is asked for plain daylight. `reference` (optional) is a photo in the
same folder whose light, colour grading and mood are carried over, but not its furniture or layout; check
the results for pieces copied from it. The splat render keeps the room, the
camera and every object where the layout puts them; the editing model (Qwen-Image-Edit-2509, Apache
2.0, ungated) is asked to change only the look: real materials, light and lens, not what stands where.
It can still invent small things (a cushion, a lamp's shade), so its pictures are an impression of the
layout, not a measurement of it; the splat render beside each one is the faithful view.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

MODEL = "Qwen/Qwen-Image-Edit-2509"

BASE = ("Turn this rough 3D scan render into a real interior photograph. Keep the composition identical: the same "
        "camera position, angle and framing, and every wall, window, door and object at the same place in the image, "
        "at the same size, with the same shape and colour. Only the realism changes: replace the speckled, blurry and "
        "smeared surfaces with real materials (smooth painted walls, real floor boards, fabric, leather, wood grain), "
        "crisp edges, contact shadows under furniture. Do not add, remove, move or duplicate any furniture, and do not "
        "add any furniture that is not already in the render. ")
DAYLIGHT = "soft natural daylight from the window"
REF = ("Picture 1 is the render to turn into a photograph; Picture 2 is a reference photo of a different room. "
       "Take only the lighting, colour grading and mood from Picture 2. Do not copy its furniture, objects, walls, "
       "windows or layout: everything in the result comes from Picture 1. ")


def prompt_for(job: dict, with_reference: bool) -> str:
    """The edit prompt for one job: the base rules, the light, then what the camera sees."""
    light = job.get("light") or DAYLIGHT
    return ((REF if with_reference else "") + BASE + f"Light: {light}. " + "What the render shows: "
            + job.get("prompt", ""))


def install() -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "diffusers>=0.36", "transformers>=4.57",
                    "accelerate", "safetensors", "sentencepiece"], check=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--cfg", type=float, default=4.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    a = ap.parse_args(argv)
    t0 = time.time()
    tok = a.images.parent / "hf_token"
    if tok.exists():  # faster downloads; moved into the VM's own HF cache, not kept beside the inputs
        os.makedirs(os.path.expanduser("~/.cache/huggingface"), exist_ok=True)
        os.replace(tok, os.path.expanduser("~/.cache/huggingface/token"))
    install()
    import torch
    from diffusers import QwenImageEditPlusPipeline
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
        calculate_dimensions,
    )
    from PIL import Image

    pipe = QwenImageEditPlusPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
    free = torch.cuda.get_device_properties(0).total_memory / 2**30
    if free < 70:  # ~58 GB in bf16; model offload still puts the whole 40 GB transformer on the GPU
        raise SystemExit(f"[finish] needs a GPU with 70+ GB (an H100, G4, or 80 GB A100); got {free:.0f} GB")
    pipe.to("cuda")
    print(f"[finish] {MODEL} loaded on {torch.cuda.get_device_name(0)} ({free:.0f} GB) in {time.time() - t0:.0f} s",
          flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = json.loads((a.images.parent / "images.json").read_text())
    done = []
    for j in jobs:
        src = Image.open(a.images / j["name"]).convert("RGB")
        ref = Image.open(a.images / j["reference"]).convert("RGB") if j.get("reference") else None
        w, h = calculate_dimensions(1024 * 1024, src.width / src.height)  # the render's shape, not the reference's
        for seed in a.seeds:
            t = time.time()
            with torch.inference_mode():
                img = pipe(image=[src, ref] if ref else [src], prompt=prompt_for(j, ref is not None),
                           negative_prompt=" ", width=w, height=h,
                           true_cfg_scale=a.cfg, num_inference_steps=a.steps,
                           generator=torch.Generator("cuda").manual_seed(seed)).images[0]
            img = img.resize(src.size, Image.LANCZOS)
            name = f"{Path(j['name']).stem}_s{seed}.jpg"
            img.save(a.out / name, quality=92)
            done.append(name)
            print(f"[finish] {name} in {time.time() - t:.0f} s", flush=True)
    (a.out / "meta.json").write_text(json.dumps({"model": MODEL, "images": done, "steps": a.steps, "cfg": a.cfg,
                                                 "seconds": round(time.time() - t0, 1)}))
    print(f"[finish] {len(done)} images in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
