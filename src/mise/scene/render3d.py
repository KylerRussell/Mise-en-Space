"""Headless 3D PBR capture of the Three.js editor viewport via Chrome DevTools Protocol + CPU SwiftShader.

Gives the AI agent (via MCP ``render_view(..., style="3d")``) and scripts real 3D views of
materials, finishes, window treatments, and dynamic day/evening lamp lighting—without touching
local GPUs (forces SwiftShader WebGL) and waiting deterministically until every SplatMesh,
GLB model, and texture finishes loading before capturing an exact-size PNG.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from urllib.parse import urlencode


def find_chrome() -> str | None:
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome"):
        hit = shutil.which(name)
        if hit:
            return hit
    return None


async def _cdp_capture(ws_url: str, target_url: str, width: int, height: int, timeout_s: float) -> bytes:
    import httpx
    import websockets

    # Grab the first page target WebSocket from Chrome's DevTools HTTP endpoint
    m = re.match(r"ws://([^/]+)/", ws_url)
    host = m.group(1) if m else "127.0.0.1:9222"
    page_ws = None
    deadline = time.monotonic() + min(10.0, timeout_s)
    while time.monotonic() < deadline and not page_ws:
        try:
            tabs = httpx.get(f"http://{host}/json/list", timeout=2.0).json()
            for t in tabs:
                if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                    page_ws = t["webSocketDebuggerUrl"]
                    break
        except Exception:
            pass
        if not page_ws:
            await asyncio.sleep(0.15)
    if not page_ws:
        raise RuntimeError("could not connect to headless Chrome DevTools page target")

    async with websockets.connect(page_ws, max_size=32 * 1024 * 1024) as ws:
        mid = 0

        async def send(method: str, params: dict | None = None) -> dict:
            nonlocal mid
            mid += 1
            req_id = mid
            await ws.send(json.dumps({"id": req_id, "method": method, "params": params or {}}))
            while True:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=timeout_s))
                if msg.get("id") == req_id:
                    if "error" in msg:
                        raise RuntimeError(f"CDP {method} failed: {msg['error']}")
                    return msg.get("result", {})

        await send("Page.enable")
        await send("Runtime.enable")
        await send("Emulation.setDeviceMetricsOverride", {
            "width": width, "height": height, "deviceScaleFactor": 1, "mobile": False,
        })
        await send("Page.navigate", {"url": target_url})

        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            r = await send("Runtime.evaluate", {"expression": "window.__MISE_READY__ === true", "returnByValue": True})
            if r.get("result", {}).get("value") is True:
                break
            await asyncio.sleep(0.25)
        # Brief settle so final Spark/WebGL swap completes
        await asyncio.sleep(0.35)
        if "pathtrace=1" in target_url:
            r = await send("Runtime.evaluate", {
                "expression": "document.querySelector('#viewport canvas')?.toDataURL('image/png') || ''",
                "returnByValue": True,
            })
            val = r.get("result", {}).get("value") or ""
            if val.startswith("data:image/png;base64,"):
                return base64.b64decode(val.split(",", 1)[1])
        shot = await send("Page.captureScreenshot", {"format": "png", "fromSurface": True})
        return base64.b64decode(shot["data"])


def capture_editor_3d(
    base_url: str,
    scene_id: str,
    variant: str = "main",
    *,
    view: str = "eye",
    eye: tuple[float, float, float] | None = None,
    target: tuple[float, float, float] | None = None,
    space: str | None = None,
    light: str | None = None,
    shell: str = "pbr",
    fixtures: bool = True,
    labels: bool = True,
    pathtrace: bool = False,
    pt_samples: int = 16,
    pt_scale: float = 0.75,
    width: int = 1280,
    height: int = 720,
    wait_ms: int = 20000,
    timeout_s: float = 45.0,
) -> bytes:
    """Render a 3D PBR PNG from the live editor using headless Chrome CDP on CPU SwiftShader."""
    chrome = find_chrome()
    if not chrome:
        raise RuntimeError("headless 3D rendering requires google-chrome or chromium on PATH")

    q: dict[str, str] = {
        "scene": scene_id,
        "variant": variant,
        "capture": "1",
        "view": view,
        "shell": shell,
        "labels": "1" if labels else "0",
        "wait": str(wait_ms),
    }
    if pathtrace:
        q["pathtrace"] = "1"
        q["samples"] = str(pt_samples)
        q["pt_scale"] = f"{pt_scale:.2f}"
    if not fixtures:
        q["fixtures"] = "0"
    if space:
        q["space"] = space
    if light:
        q["light"] = light
    if eye is not None:
        q["eye"] = ",".join(f"{v:.4f}" for v in eye)
    if target is not None:
        q["target"] = ",".join(f"{v:.4f}" for v in target)

    url = f"{base_url.rstrip('/')}/?{urlencode(q)}"
    with tempfile.TemporaryDirectory(prefix="mise-3d-") as td:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        cmd = [
            chrome,
            "--headless=new",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
            "--ignore-gpu-blocklist",
            "--remote-debugging-port=0",
            f"--user-data-dir={td}",
            f"--window-size={width},{height}",
            "about:blank",
        ]
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        try:
            ws_url = None
            deadline = time.monotonic() + 12.0
            assert proc.stderr is not None
            while time.monotonic() < deadline:
                line = proc.stderr.readline()
                if not line:
                    if proc.poll() is not None:
                        break
                    continue
                m = re.search(r"DevTools listening on (ws://\S+)", line)
                if m:
                    ws_url = m.group(1)
                    break
            if not ws_url:
                raise RuntimeError("headless Chrome did not expose DevTools WebSocket")
            return asyncio.run(_cdp_capture(ws_url, url, width, height, timeout_s))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
