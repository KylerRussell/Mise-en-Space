// Procedural PBR maps (albedo, bump, roughness) and Kelvin color conversion for the Three.js shell.
import * as THREE from "three";

const cache = new Map();

/** Physically plausible Kelvin (1500-10000 K) to THREE.Color. */
export function kelvinToColor(k = 2700) {
  const t = Math.max(1500, Math.min(10000, k)) / 100;
  let r, g, b;
  if (t <= 66) {
    r = 255;
    g = 99.4708025861 * Math.log(t) - 161.1195681661;
    b = t <= 19 ? 0 : 138.5177312231 * Math.log(t - 10) - 305.0447927307;
  } else {
    r = 329.698727446 * Math.pow(t - 60, -0.1332047592);
    g = 288.1221695283 * Math.pow(t - 60, -0.0755148492);
    b = 255;
  }
  const c = (v) => Math.max(0, Math.min(255, v)) / 255;
  return new THREE.Color(c(r), c(g), c(b));
}

function hash2(x, y) {
  const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
  return n - Math.floor(n);
}

function makeCanvas(size) {
  const cv = document.createElement("canvas");
  cv.width = cv.height = size;
  return [cv, cv.getContext("2d")];
}

function hexRgb(hex) {
  const s = (hex || "#cccccc").replace("#", "");
  return [parseInt(s.slice(0, 2), 16) || 200, parseInt(s.slice(2, 4), 16) || 200, parseInt(s.slice(4, 6), 16) || 200];
}

function toTexture(cv, sizeM, isColor, rotDeg = 0) {
  const t = new THREE.CanvasTexture(cv);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  t.anisotropy = 8;
  t.repeat.set(1 / (sizeM || 1), 1 / (sizeM || 1));
  if (rotDeg) t.rotation = (rotDeg * Math.PI) / 180;
  t.needsUpdate = true;
  return t;
}

/**
 * Returns { map, bumpMap, bumpScale, roughness, metalness } for a surface finish.
 * If `externalMap` is provided (from a scanned finish texture), it is used as `map` while
 * still attaching a matching procedural bumpMap and physically sensible roughness.
 */
export function pbrProps(surf, fallbackColor, externalMap = null) {
  const kind = surf?.kind || "paint";
  const color = surf?.color || fallbackColor || "#d8d4cc";
  const mod = surf?.module_m || null;
  const rot = surf?.direction_deg || 0;
  const key = `${kind}|${externalMap ? "ext" : color}|${mod || ""}|${rot}`;
  if (cache.has(key)) {
    const c = cache.get(key);
    return externalMap ? { ...c, map: externalMap, color: 0xffffff } : c;
  }

  const [r0, g0, b0] = hexRgb(color);
  let sizeM = surf?.size_m || 1.0;
  let roughness = 0.88;
  let metalness = 0.0;
  let bumpScale = 0.004;
  let map = null;
  let bumpMap = null;

  if (kind === "wood") {
    const plankW = Math.max(0.08, Math.min(0.32, mod || 0.18));
    const nPlanks = Math.max(4, Math.round(1.0 / plankW));
    sizeM = nPlanks * plankW;
    const S = 512;
    const [cv, ctx] = makeCanvas(S);
    const [bv, bctx] = makeCanvas(S);
    const pw = S / nPlanks;
    for (let i = 0; i < nPlanks; i++) {
      const shade = 0.92 + 0.16 * hash2(i, 3.1);
      const x0 = Math.round(i * pw);
      const x1 = Math.round((i + 1) * pw);
      ctx.fillStyle = `rgb(${Math.min(255, Math.round(r0 * shade))},${Math.min(255, Math.round(g0 * shade))},${Math.min(255, Math.round(b0 * shade))})`;
      ctx.fillRect(x0, 0, x1 - x0, S);
      bctx.fillStyle = "rgb(205,205,205)";
      bctx.fillRect(x0, 0, x1 - x0, S);
      // subtle wood grain streaks
      for (let s = 0; s < 14; s++) {
        const gx = x0 + hash2(i, s + 10) * (x1 - x0);
        const alpha = 0.05 + 0.06 * hash2(s, i + 20);
        ctx.fillStyle = hash2(s, i) > 0.5 ? `rgba(0,0,0,${alpha})` : `rgba(255,255,255,${alpha * 0.6})`;
        ctx.fillRect(gx, 0, 1.5, S);
      }
      // plank side seam
      ctx.fillStyle = "rgba(25,18,12,0.34)";
      ctx.fillRect(x0, 0, 2, S);
      bctx.fillStyle = "rgb(70,70,70)";
      bctx.fillRect(x0, 0, 2, S);
      // staggered butt joint
      const jy = Math.round(((i * 0.37 + 0.19) % 1) * S);
      ctx.fillStyle = "rgba(25,18,12,0.28)";
      ctx.fillRect(x0, jy, x1 - x0, 2);
      bctx.fillStyle = "rgb(85,85,85)";
      bctx.fillRect(x0, jy, x1 - x0, 2);
    }
    map = toTexture(cv, sizeM, true, rot);
    bumpMap = toTexture(bv, sizeM, false, rot);
    roughness = 0.34;
    bumpScale = 0.005;
  } else if (kind === "slats") {
    const pitch = Math.max(0.025, Math.min(0.12, mod || 0.048));
    const count = Math.max(6, Math.round(0.48 / pitch));
    sizeM = count * pitch;
    const S = 512;
    const [cv, ctx] = makeCanvas(S);
    const [bv, bctx] = makeCanvas(S);
    const sw = S / count;
    for (let i = 0; i < count; i++) {
      const x0 = i * sw;
      const gap = sw * 0.30;
      const shade = 0.90 + 0.18 * hash2(i, 7.3);
      // dark recessed acoustic felt
      ctx.fillStyle = "#161618";
      ctx.fillRect(x0, 0, gap, S);
      bctx.fillStyle = "rgb(18,18,18)";
      bctx.fillRect(x0, 0, gap, S);
      // raised walnut slat
      ctx.fillStyle = `rgb(${Math.min(255, Math.round(r0 * shade))},${Math.min(255, Math.round(g0 * shade))},${Math.min(255, Math.round(b0 * shade))})`;
      ctx.fillRect(x0 + gap, 0, sw - gap, S);
      // bevel highlight & shadow
      ctx.fillStyle = "rgba(0,0,0,0.22)";
      ctx.fillRect(x0 + gap, 0, 2, S);
      ctx.fillStyle = "rgba(255,255,255,0.08)";
      ctx.fillRect(x0 + sw - 2, 0, 2, S);
      bctx.fillStyle = "rgb(235,235,235)";
      bctx.fillRect(x0 + gap, 0, sw - gap, S);
    }
    map = toTexture(cv, sizeM, true, 0);
    bumpMap = toTexture(bv, sizeM, false, 0);
    roughness = 0.52;
    bumpScale = 0.022;
  } else if (kind === "block") {
    const course = Math.max(0.14, Math.min(0.30, mod || 0.203));
    const rows = 4;
    sizeM = rows * course;
    const S = 512;
    const [cv, ctx] = makeCanvas(S);
    const [bv, bctx] = makeCanvas(S);
    const rh = S / rows;
    const bw = rh * 2;
    ctx.fillStyle = `rgb(${r0},${g0},${b0})`;
    ctx.fillRect(0, 0, S, S);
    bctx.fillStyle = "rgb(210,210,210)";
    bctx.fillRect(0, 0, S, S);
    // subtle porous concrete grain
    for (let k = 0; k < 2200; k++) {
      const px = hash2(k, 1.3) * S, py = hash2(k, 5.7) * S;
      const d = hash2(k, 9.1) > 0.5 ? 255 : 0;
      ctx.fillStyle = `rgba(${d},${d},${d},0.035)`;
      ctx.fillRect(px, py, 2, 2);
      bctx.fillStyle = d ? "rgb(225,225,225)" : "rgb(185,185,185)";
      bctx.fillRect(px, py, 2, 2);
    }
    // subtle painted-over running-bond mortar joints (reads via shadow relief, not dark stripes)
    ctx.strokeStyle = "rgba(0,0,0,0.065)";
    ctx.lineWidth = 3;
    bctx.strokeStyle = "rgb(110,110,110)";
    bctx.lineWidth = 4;
    for (let r = 0; r < rows; r++) {
      const y = r * rh;
      for (const c of [ctx, bctx]) {
        c.beginPath(); c.moveTo(0, y); c.lineTo(S, y); c.stroke();
      }
      const off = (r % 2) * (bw / 2);
      for (let x = off; x < S + bw; x += bw) {
        const xm = x % S;
        for (const c of [ctx, bctx]) {
          c.beginPath(); c.moveTo(xm, y); c.lineTo(xm, y + rh); c.stroke();
        }
      }
    }
    map = toTexture(cv, sizeM, true, 0);
    bumpMap = toTexture(bv, sizeM, false, 0);
    roughness = 0.88;
    bumpScale = 0.009;
  } else if (kind === "tile") {
    const tile = Math.max(0.08, Math.min(1.0, mod || 0.3));
    const n = tile >= 0.25 ? 2 : 4;
    sizeM = n * tile;
    const S = 256;
    const [cv, ctx] = makeCanvas(S);
    const [bv, bctx] = makeCanvas(S);
    ctx.fillStyle = `rgb(${r0},${g0},${b0})`;
    ctx.fillRect(0, 0, S, S);
    bctx.fillStyle = "rgb(220,220,220)";
    bctx.fillRect(0, 0, S, S);
    const step = S / n;
    ctx.strokeStyle = "rgba(0,0,0,0.20)";
    ctx.lineWidth = 3;
    bctx.strokeStyle = "rgb(70,70,70)";
    bctx.lineWidth = 4;
    for (let i = 0; i < n; i++) {
      const p = i * step;
      for (const c of [ctx, bctx]) {
        c.beginPath(); c.moveTo(0, p); c.lineTo(S, p); c.stroke();
        c.beginPath(); c.moveTo(p, 0); c.lineTo(p, S); c.stroke();
      }
    }
    map = toTexture(cv, sizeM, true, rot);
    bumpMap = toTexture(bv, sizeM, false, rot);
    roughness = 0.36;
    bumpScale = 0.009;
  } else if (kind === "carpet" || kind === "popcorn" || kind === "stone") {
    const S = 256;
    const [cv, ctx] = makeCanvas(S);
    const [bv, bctx] = makeCanvas(S);
    ctx.fillStyle = `rgb(${r0},${g0},${b0})`;
    ctx.fillRect(0, 0, S, S);
    bctx.fillStyle = "rgb(180,180,180)";
    bctx.fillRect(0, 0, S, S);
    const count = kind === "carpet" ? 4000 : 2400;
    for (let k = 0; k < count; k++) {
      const px = hash2(k, 2.7) * S, py = hash2(k, 8.3) * S;
      const hi = hash2(k, 4.1) > 0.5;
      ctx.fillStyle = hi ? "rgba(255,255,255,0.055)" : "rgba(0,0,0,0.055)";
      ctx.fillRect(px, py, 2, 2);
      bctx.fillStyle = hi ? "rgb(235,235,235)" : "rgb(115,115,115)";
      bctx.fillRect(px, py, 2, 2);
    }
    map = toTexture(cv, 0.75, true, 0);
    bumpMap = toTexture(bv, 0.75, false, 0);
    roughness = kind === "stone" ? 0.65 : 0.95;
    bumpScale = kind === "carpet" ? 0.012 : 0.008;
  } else {
    // Matte drywall / paint: subtle micro-stipple bump
    const S = 128;
    const [bv, bctx] = makeCanvas(S);
    bctx.fillStyle = "rgb(200,200,200)";
    bctx.fillRect(0, 0, S, S);
    for (let k = 0; k < 900; k++) {
      const px = hash2(k, 1.9) * S, py = hash2(k, 6.2) * S;
      bctx.fillStyle = hash2(k, 3.7) > 0.5 ? "rgb(212,212,212)" : "rgb(188,188,188)";
      bctx.fillRect(px, py, 2, 2);
    }
    bumpMap = toTexture(bv, 0.6, false, 0);
    roughness = 0.88;
    bumpScale = 0.002;
  }

  const out = {
    color: map ? 0xffffff : color,
    map,
    bumpMap,
    bumpScale,
    roughness,
    metalness,
    clearcoat: kind === "wood" ? 0.24 : (kind === "tile" ? 0.28 : 0.0),
    clearcoatRoughness: kind === "wood" ? 0.24 : 0.18,
  };
  cache.set(key, out);
  return externalMap
    ? { ...out, map: externalMap, color: kind === "wood" ? 0xa9a399 : 0xffffff }
    : out;
}
