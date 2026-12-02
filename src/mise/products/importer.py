"""Stage 4 end to end: product URL -> sized, oriented, gated library asset."""

from __future__ import annotations

import io
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from ..pipeline import ply
from ..scene.models import Dims, LibraryAsset, Product, upright_required
from . import color, dimensions, glb, orient, scale_fit
from .cutout import LAMP_CATEGORIES, cutouts_first, lamp_source
from .idol import IdolResult
from .listing import Listing, ListingUnavailable, fetch_listing, retailer_of
from .mesh import read_glb_positions


class Generator(Protocol):
    def generate(self, image_url: str, out_dir: Path, image_type: Literal["real", "synthetic"] = "real",
                 mesh: bool = False) -> IdolResult: ...


class NeedsInput(Exception):
    """The import cannot continue without the user (e.g. implausible dimensions)."""

    def __init__(self, question: str, listing: Listing | None = None):
        super().__init__(question)
        self.question = question
        self.listing = listing


@dataclass
class ImportRequest:
    url: str
    category: str = "furniture"
    name: str | None = None
    dims_override: str | None = None  # typed dims, e.g. '84"W x 38"D x 34"H'
    image_urls: list[str] | None = None  # override listing images (or an uploaded photo)
    image_type: Literal["real", "synthetic", "auto"] = "auto"
    mesh: bool = False  # GLB mesh instead of splat (Idol Max, flat PBR GLB rug)
    prefer_ar_glb: bool = True  # use official retailer AR .glb if embedded on the product page
    camera_dir: tuple[float, float, float] | None = None  # input camera viewing direction, asset frame
    max_attempts: int = 2
    upright_only: bool | None = None  # None = category default (see scene.models.UPRIGHT_CATEGORIES)
    accept: float = scale_fit.ACCEPT
    warn: float = scale_fit.WARN


@dataclass
class ImportResult:
    asset: LibraryAsset
    attempts: list[dict] = field(default_factory=list)
    listing: Listing | None = None


def guess_image_type(image_bytes: bytes) -> Literal["real", "synthetic"]:
    """Heuristic: product renders and cut-outs sit on a flat white/uniform border."""
    try:
        from PIL import Image
    except ImportError:
        return "real"
    im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    im.thumbnail((128, 128))
    a = np.asarray(im, dtype=float)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    uniform = (border.std(axis=0) < 6).all()
    return "synthetic" if uniform and border.mean() > 225 else "real"


def axis_permutation(perm: tuple[int, int, int]) -> np.ndarray:
    """Rotation whose output axis i is input axis perm[i] (a proper rotation: det = +1)."""
    P = np.zeros((3, 3))
    for i, j in enumerate(perm):
        P[i, j] = 1.0
    if np.linalg.det(P) < 0:
        P[0] *= -1  # mirror-free: flip one axis instead of reflecting the object
    return P


def _points_from_result(res: IdolResult) -> tuple[np.ndarray, np.ndarray | None]:
    if res.kind == "mesh":
        return read_glb_positions(res.path), None
    s = ply.read_ply(res.path)
    a = s.alpha()
    keep = a > 0.1
    return s.xyz[keep].astype(np.float64), a[keep]


FLAT_CATEGORIES = {"rug", "carpet", "mat", "runner", "doormat"}


def straight_on(R_canon: np.ndarray, camera_dir, max_yaw: float = 20.0, max_pitch: float = 15.0) -> bool:
    """Whether the photo looks straight at the object's front (canonical front is +y, so the camera
    looks along -y): then the model can only guess its depth."""
    c = np.asarray(R_canon, float) @ np.asarray(camera_dir, float)
    c = c / (np.linalg.norm(c) or 1.0)
    h = float(np.hypot(c[0], c[1]))
    if h < 1e-6:
        return False
    yaw = np.degrees(np.arctan2(abs(c[0]), -c[1]))
    pitch = np.degrees(np.arctan2(abs(c[2]), h))
    return bool(yaw < max_yaw and pitch < max_pitch)


def depth_from_listing(listed, measured, accept: float, warn: float, fit: "scale_fit.ScaleFit"):
    """A straight-on photo shows width and height but not depth: scale on those two, then set depth to
    the listing's. Returns (fit, depth stretch) or the original fit and None if width/height disagree too."""
    L, M = np.asarray(listed, float), np.asarray(measured, float)
    rw, rh = L[0] / M[0], L[2] / M[2]
    s = float(np.sqrt(rw * rh))
    aniso = float(max(rw, rh) / min(rw, rh))
    gate = scale_fit.gate_for(aniso, accept, warn)
    if gate == "reject":
        return fit, None
    k = float(L[1] / (M[1] * s))
    note = (f"straight-on photo: the model had to guess the depth ({M[1] * s:.2f} m); set to the listing's "
            f"{L[1]:.2f} m")
    fitted = (float(M[0] * s), float(L[1]), float(M[2] * s))
    err = tuple(float((f - l) / l) for f, l in zip(fitted, L))
    return scale_fit.ScaleFit(scale=s, ratios=(float(rw), float(L[1] / M[1]), float(rh)), anisotropy=aniso, gate=gate,
                              fitted_dims=fitted, per_axis_error=err, notes=[note]), k


def _get_bytes(url: str) -> bytes:
    p = Path(url)
    if not url.startswith(("http://", "https://")) and p.is_file():
        return p.read_bytes()
    import httpx

    r = httpx.get(url, timeout=30, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return r.content


def flat_splat_from_photo(image: bytes, listed: tuple[float, float, float], spacing: float = 0.01) -> "ply.Splat":
    """A rug as one layer of Gaussians colored from its top-down product photo: the rug is cut from
    the plain background, turned so its long side runs along the listed long side, and laid out at
    the listed W x D, footprint centered, `listed` thickness, in the asset frame (z up, front +y)."""
    import io

    from PIL import Image

    im = Image.open(io.BytesIO(image)).convert("RGB")
    a = np.asarray(im, np.float32)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = np.median(border, axis=0)
    mask = np.abs(a - bg).max(axis=2) > 18
    if mask.mean() > 0.05:
        ys, xs = np.nonzero(mask)
        im = im.crop((int(np.percentile(xs, 0.5)), int(np.percentile(ys, 0.5)),
                      int(np.percentile(xs, 99.5)) + 1, int(np.percentile(ys, 99.5)) + 1))
    w, d, h = listed
    if (im.height > im.width) != (d > w):
        im = im.rotate(90, expand=True)
    nx, ny = max(2, int(round(w / spacing))), max(2, int(round(d / spacing)))
    rgb = np.asarray(im.resize((nx, ny), Image.LANCZOS), np.float32).reshape(-1, 3) / 255
    gx = (np.arange(nx) + 0.5) * (w / nx) - w / 2
    gy = d / 2 - (np.arange(ny) + 0.5) * (d / ny)  # image row 0 is the far (+y) edge
    X, Y = np.meshgrid(gx, gy)
    n = X.size
    xyz = np.stack([X.ravel(), Y.ravel(), np.full(n, h / 2)], 1).astype(np.float32)
    sx, sy = w / nx * 0.7, d / ny * 0.7
    return ply.Splat(xyz=xyz, f_dc=((rgb - 0.5) / ply.SH_C0).astype(np.float32), f_rest=None,
                     opacity=np.full(n, 4.6, np.float32),
                     scale=np.log(np.tile([sx, sy, max(h / 2, 0.003)], (n, 1))).astype(np.float32),
                     rot=np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)).astype(np.float32))


def run_import(req: ImportRequest, out_dir: Path, generator: Generator | None,
               listing: Listing | None = None, fetch_image=None) -> ImportResult:
    """Run Stage 4. `out_dir` is the scene's asset directory; files go in out_dir/<asset id>/."""
    page_note = None
    if listing is None:
        try:
            listing = fetch_listing(req.url, snapshot_dir=out_dir / "_snapshots")
        except ListingUnavailable as e:
            if not (req.dims_override and req.image_urls):
                raise NeedsInput(f"{e}. Give the product's W x D x H and a photo URL, and I'll import it from "
                                 "those.", Listing(url=req.url, retailer=retailer_of(req.url))) from e
            listing = Listing(url=req.url, retailer=retailer_of(req.url), title=req.name)
            page_note = f"{e}: sized from the dimensions and photo given; price and stock not checked"
    raw = req.dims_override or listing.raw_dims
    if not raw:
        raise NeedsInput("The listing has no dimensions I can find. What are its width, depth and height?", listing)
    try:
        parsed = dimensions.parse_dimensions(raw, req.category)
    except dimensions.DimensionParseError as e:
        raise NeedsInput(f"I could not read the dimensions {raw!r} ({e}). What are its W x D x H?", listing) from e
    if not parsed.plausible:
        raise NeedsInput(f"The listed dimensions look wrong for a {req.category}: {'; '.join(parsed.notes)}. "
                         "Please confirm W x D x H.", listing)
    listed = parsed.as_tuple()
    asset_id = f"prod_{uuid.uuid4().hex[:8]}"
    adir = out_dir / asset_id
    adir.mkdir(parents=True, exist_ok=True)
    product = Product(retailer=listing.retailer, url=listing.url, title=listing.title, price=listing.price,
                      currency=listing.currency, listed_dims=Dims(w=listed[0], d=listed[1], h=listed[2]),
                      raw_dims=parsed.raw, image_url=None, fetched_at=listing.fetched_at, in_stock=listing.in_stock)
    name = req.name or (listing.title or "Product")[:60]
    warnings = list(parsed.notes) + ([page_note] if page_note else [])
    attempts: list[dict] = []
    images = req.image_urls or listing.images
    upright = upright_required(req.category, req.upright_only)

    # Priority 1: Official retailer AR 3D model (.glb) embedded on the product page — crisp PBR mesh, zero GPU wait.
    if req.prefer_ar_glb and listing.models_3d and req.category.strip().lower() not in FLAT_CATEGORIES:
        for glb_url in listing.models_3d[:2]:
            try:
                raw_glb = fetch_image(glb_url) if fetch_image else _get_bytes(glb_url)
                tmp_glb = adir / "ar_source.glb"
                tmp_glb.write_bytes(raw_glb)
                pts = read_glb_positions(tmp_glb)
                o = orient.orient(pts, None, up_hint=np.array([0.0, 1.0, 0.0]), upright_only=upright, up_certain=True)
                fit = scale_fit.fit_scale(listed, o.dims, req.accept, req.warn, allow_tipping=not upright)
                attempts.append({"ar_glb": glb_url, "anisotropy": round(fit.anisotropy, 4), "gate": fit.gate, "scale": fit.scale})
                if fit.gate != "reject":
                    R = axis_permutation(fit.perm) @ o.R
                    p2 = (pts @ R.T) * fit.scale
                    lo, hi = p2.min(axis=0), p2.max(axis=0)
                    shift = -np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
                    M = np.eye(4)
                    M[:3, :3] = R * fit.scale
                    M[:3, 3] = shift
                    path = tmp_glb.rename(adir / "asset.glb")
                    dims_m = tuple((hi - lo).tolist())
                    product.image_url = images[0] if images else glb_url
                    if fit.gate == "warn":
                        warnings.append(f"size mismatch: anisotropy {fit.anisotropy:.2f} (accepted with warning)")
                    asset = LibraryAsset(
                        id=asset_id, name=name, category=req.category, asset=str(path.relative_to(out_dir.parent)),
                        asset_kind="mesh", asset_transform=M.tolist(), dims=Dims(w=dims_m[0], d=dims_m[1], h=dims_m[2]),
                        source="product", product=product, anisotropy=round(fit.anisotropy, 4),
                        warnings=warnings + ["imported official retailer AR .glb model"],
                        status="warning" if fit.gate == "warn" else "ready", upright_only=req.upright_only,
                    )
                    return ImportResult(asset=asset, attempts=attempts, listing=listing)
            except Exception as e:
                attempts.append({"ar_glb": glb_url, "error": str(e)})

    if req.category.strip().lower() in FLAT_CATEGORIES and images:
        # A rug: its listing photo is a top-down picture of it already, and an image-to-3D model reads
        # it as an upright panel. Lay the photo out flat at the listed size (PBR GLB when mesh=True, else splat).
        try:
            data = fetch_image(images[0]) if fetch_image else _get_bytes(images[0])
            if req.mesh:
                path = glb.flat_glb_from_photo(data, listed, adir / "asset.glb")
                kind = "mesh"
            else:
                path = adir / "asset.ply"
                ply.write_ply(path, flat_splat_from_photo(data, listed))
                kind = "splat"
            product.image_url = images[0]
            asset = LibraryAsset(
                id=asset_id, name=name, category=req.category, asset=str(path.relative_to(out_dir.parent)),
                asset_kind=kind, dims=Dims(w=listed[0], d=listed[1], h=listed[2]), source="product",
                product=product, anisotropy=1.0, status="ready", upright_only=True,
                warnings=warnings + ["made flat from the listing's top-down photo at the listed size"])
            return ImportResult(asset=asset, attempts=[{"image": images[0], "flat": True, "kind": kind}], listing=listing)
        except Exception as e:  # fall through to the generator
            attempts.append({"image": images[0], "flat": True, "error": str(e)})

    fetch = fetch_image  # None in offline use: photos are then taken as listed
    if fetch and not req.image_urls and len(images) > 1:  # a styled room shot first in the gallery: try the cut-outs before it
        images = cutouts_first(images, fetch)
    for img in images[: max(1, req.max_attempts)]:
        source = img  # what the generator reads; a cleaned copy for a lamp
        if fetch and req.category.strip().lower() in LAMP_CATEGORIES and getattr(generator, "accepts_paths", False):
            try:
                cleaned = lamp_source(img, fetch, generator.cache_dir.parent / "cleaned")
            except Exception:
                cleaned = None
            if cleaned:
                source = cleaned
                warnings.append("the lamp's cord was taken out of its photo before 3D generation")
        if generator is None:
            attempts.append({"image": img, "error": "no generator configured (set FAL_KEY)"})
            break
        image_type = req.image_type
        if image_type == "auto":
            try:
                image_type = guess_image_type(fetch(img)) if fetch else "real"
            except Exception:
                image_type = "real"
        try:
            res = generator.generate(source, adir / f"gen{len(attempts)}", image_type=image_type, mesh=req.mesh)
            pts, w = _points_from_result(res)
            o = orient.orient(pts, w, up_hint=np.array(res.up_axis) if res.up_axis else None, upright_only=upright,
                              up_certain=bool(getattr(res, "up_certain", False)),
                              camera_dir=np.array(req.camera_dir) if req.camera_dir else
                              (np.array(res.camera_dir) if getattr(res, "camera_dir", None) else None))
            fit = scale_fit.fit_scale(listed, o.dims, req.accept, req.warn, allow_tipping=not upright)
            cam = req.camera_dir or getattr(res, "camera_dir", None)
            depth_k = None
            if fit.gate != "accept" and cam is not None and straight_on(o.R, cam):
                alt, k = depth_from_listing(listed, o.dims, req.accept, req.warn, fit)
                if k is not None and alt.anisotropy < fit.anisotropy:
                    fit, depth_k = alt, k
        except Exception as e:  # keep going with the next image
            attempts.append({"image": img, "image_type": image_type, "error": str(e)})
            continue
        attempt = {"image": img, "image_type": image_type, "anisotropy": round(fit.anisotropy, 4), "gate": fit.gate,
                   "scale": fit.scale, "notes": o.notes + fit.notes, "orientation_ambiguous": o.ambiguous}
        attempts.append(attempt)
        if fit.gate == "reject":
            continue
        # Build the canonical, metric asset.
        R = axis_permutation(fit.perm) @ o.R
        t_after = None
        if res.kind == "splat":
            s = ply.read_ply(res.path)
            s = ply.transform(s, R=R, scale=fit.scale, drop_sh_rest=True)
            if depth_k is not None:
                s = ply.scale_axes(s, (1.0, depth_k, 1.0))
            c = s.xyz.astype(np.float64)
            lo, hi = np.percentile(c, 0.2, axis=0), np.percentile(c, 99.8, axis=0)
            shift = -np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
            s = ply.transform(s, t=shift)
            path = adir / "asset.ply"
            ply.write_ply(path, s)
            kind = "splat"
            dims_m = orient.robust_dims(s.xyz.astype(np.float64), 0.2)
        else:
            p2 = (pts @ R.T) * fit.scale
            lo, hi = p2.min(axis=0), p2.max(axis=0)
            shift = -np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
            M = np.eye(4)
            M[:3, :3] = np.diag([1.0, depth_k or 1.0, 1.0]) @ R * fit.scale
            M[:3, 3] = shift
            t_after = M.tolist()
            path = res.path.rename(adir / "asset.glb")
            kind = "mesh"
            dims_m = tuple((hi - lo).tolist())
        if depth_k is not None:
            warnings += fit.notes
        if fit.gate == "warn":
            warnings.append(f"size mismatch: anisotropy {fit.anisotropy:.2f} (accepted with warning)")
        if o.ambiguous:
            warnings += o.notes
        if res.kind == "splat":
            warnings.append("Idol splats carry base color only; may look flatter than the room")
        product.image_url = img
        asset = LibraryAsset(
            id=asset_id, name=name, category=req.category, asset=str(path.relative_to(out_dir.parent)),
            asset_kind=kind, asset_transform=t_after, dims=Dims(w=dims_m[0], d=dims_m[1], h=dims_m[2]),
            source="product", product=product, anisotropy=round(fit.anisotropy, 4), warnings=warnings,
            status="warning" if fit.gate == "warn" else "ready", upright_only=req.upright_only,
        )
        return ImportResult(asset=asset, attempts=attempts, listing=listing)

    # Fallback: a labeled box at the listed size.
    warnings.append("3D generation failed the size gate or was unavailable; showing a labeled box at the listed size")
    asset = LibraryAsset(id=asset_id, name=name, category=req.category, asset=None, asset_kind="box",
                         dims=Dims(w=listed[0], d=listed[1], h=listed[2]), source="product", product=product,
                         warnings=warnings, status="fallback_box", upright_only=req.upright_only)
    return ImportResult(asset=asset, attempts=attempts, listing=listing)


__all__ = ["ImportRequest", "ImportResult", "NeedsInput", "run_import", "guess_image_type", "color"]
