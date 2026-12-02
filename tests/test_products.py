from pathlib import Path
import json

import numpy as np
import pytest

from mise.products.dimensions import DimensionParseError, parse_dimensions
from mise.products.importer import ImportRequest, NeedsInput, run_import
from mise.products.listing import parse_listing
from mise.products.orient import orient
from mise.products.scale_fit import fit_scale, gate_for

from .conftest import FakeGenerator, fake_listing


@pytest.mark.parametrize("raw,cat,expect", [
    ('84"W x 38"D x 34"H', "sofa", (2.1336, 0.9652, 0.8636)),
    ("W 220 x D 95 x H 80 cm", "sofa", (2.2, 0.95, 0.8)),
    ("Width: 84 in, Depth: 38 in, Height: 34 in", "sofa", (2.1336, 0.9652, 0.8636)),
    ('Overall: 33.5" H x 84" W x 37.75" D', "sofa", (2.1336, 0.9589, 0.8509)),
    ("7' 2\" W x 3' 2\" D x 2' 10\" H", "sofa", (2.1844, 0.9652, 0.8636)),
    ('35 1/2"W x 20"D x 30"H', "desk", (0.9017, 0.508, 0.762)),
    ("Assembled: 31.5 in L x 15.75 in W x 29.5 in H", "desk", (0.8001, 0.4001, 0.7493)),
    ("2200 x 950 x 800 mm", "sofa", (2.2, 0.95, 0.8)),
])
def test_parse_dimensions(raw, cat, expect):
    p = parse_dimensions(raw, cat)
    assert np.allclose(p.as_tuple(), expect, atol=2e-3), p
    assert p.plausible


def test_unlabeled_is_flagged_and_implausible_rejected():
    p = parse_dimensions("220 x 95 x 80 cm", "sofa")
    assert p.assumed_order
    bad = parse_dimensions("Height 2.5 m, width 0.8 m, depth 0.5 m", "sofa")
    assert not bad.plausible
    with pytest.raises(DimensionParseError):
        parse_dimensions("Free shipping on orders over $50", "sofa")


def test_gate_thresholds():
    assert gate_for(1.05) == "accept" and gate_for(1.10) == "accept"
    assert gate_for(1.2) == "warn" and gate_for(1.3) == "reject"


def test_fit_scale_uses_median_and_reports_anisotropy():
    f = fit_scale((2.2, 0.95, 0.8), (1.0, 0.45, 0.4))
    assert np.isclose(f.scale, np.median([2.2, 0.95 / 0.45, 2.0]))
    assert np.isclose(f.anisotropy, 2.2 / 2.0) and f.gate == "accept"


def test_fit_scale_detects_swapped_front():
    f = fit_scale((2.2, 0.95, 0.8), (0.45, 1.0, 0.4))
    assert f.swapped_wd and f.gate == "accept"


def test_orient_with_up_hint_gives_canonical_dims():
    rng = np.random.default_rng(1)
    pts = np.c_[rng.uniform(-1, 1, 5000), rng.uniform(0, 0.8, 5000), rng.uniform(-0.45, 0.45, 5000)]
    o = orient(pts, up_hint=np.array([0, 1.0, 0]), camera_dir=np.array([0, 0, -1.0]))
    assert np.allclose(o.dims, (2.0, 0.9, 0.8), atol=0.02)
    c = pts @ o.R.T + o.t
    assert abs(c[:, 2].min()) < 0.01  # footprint on z = 0


def test_parse_listing_jsonld():
    html = """<html><head><script type="application/ld+json">{"@context":"https://schema.org","@type":"Product",
    "name":"Linen sofa","image":["/a.jpg"],"offers":{"@type":"Offer","price":"1,299.00","priceCurrency":"USD",
    "availability":"https://schema.org/InStock"},"width":{"value":84,"unitCode":"INH"},
    "depth":{"value":38,"unitCode":"INH"},"height":{"value":34,"unitCode":"INH"}}</script></head>
    <body>Dimensions: 84"W x 38"D x 34"H</body></html>"""
    lst = parse_listing(html, "https://www.shop.example/p/1")
    assert lst.title == "Linen sofa" and lst.price == 1299.0 and lst.currency == "USD" and lst.in_stock
    assert lst.images == ["https://www.shop.example/a.jpg"] and lst.retailer == "shop.example"
    p = parse_dimensions(lst.raw_dims, "sofa")
    assert np.allclose(p.as_tuple(), (2.1336, 0.9652, 0.8636), atol=1e-3)


def test_import_accepts_and_writes_canonical_metric_splat(tmp_path):
    gen = FakeGenerator([(1.0, 0.44, 0.395)])
    res = run_import(ImportRequest(url="u", category="sofa"), tmp_path / "assets", gen, listing=fake_listing())
    a = res.asset
    assert a.status == "ready" and a.asset_kind == "splat" and a.anisotropy <= 1.10
    assert np.allclose(a.dims.as_tuple(), (2.18, 0.965, 0.864), rtol=0.10)  # within 10% per axis
    from mise.pipeline.ply import read_ply
    s = read_ply(tmp_path / a.asset)
    assert abs(s.xyz[:, 2].min()) < 0.03 and abs(s.xyz[:, 0].mean()) < 0.1


def test_import_retries_then_falls_back_to_box(tmp_path):
    gen = FakeGenerator([(1.0, 0.9, 0.2), (1.0, 0.9, 0.2)])  # wrong proportions, anisotropy >> 1.25
    res = run_import(ImportRequest(url="u", category="sofa"), tmp_path / "assets", gen, listing=fake_listing())
    assert len(gen.calls) == 2 and res.asset.status == "fallback_box" and res.asset.asset_kind == "box"
    assert np.allclose(res.asset.dims.as_tuple(), (2.1844, 0.9652, 0.8636), atol=1e-3)


def test_import_asks_when_dimensions_missing(tmp_path):
    with pytest.raises(NeedsInput):
        run_import(ImportRequest(url="u", category="sofa"), tmp_path, FakeGenerator([(1, 1, 1)]),
                   listing=fake_listing(dims=None))


def test_idol_on_colab_runs_the_launcher_and_returns_the_splat(tmp_path):

    from mise.products.idol import IdolColab

    from .conftest import synthetic_sofa_splat

    img = tmp_path / "chair.jpg"
    img.write_bytes(b"\xff\xd8fake")
    seen = {}

    def runner(cmd, log):
        seen["cmd"] = cmd
        inp = cmd[cmd.index("--idol") + 1]
        seen["jobs"] = json.loads((tmp_path / "gen" / "idol-in" / "images.json").read_text())
        out = tmp_path / "gen" / "idol-out"
        out.mkdir(parents=True)
        synthetic_sofa_splat(out / "product.ply")
        (out / "meta.json").write_text(json.dumps({"items": [{"seconds": 50}]}))
        log.write_text("ok")
        return 0 if inp else 1

    res = IdolColab(repo=tmp_path, runner=runner).generate(str(img), tmp_path / "gen", image_type="synthetic")
    assert res.kind == "splat" and res.path.exists() and res.up_axis == (0.0, -1.0, 0.0) and res.up_certain
    assert seen["jobs"] == [{"name": "product.jpg", "mode": "synthetic"}]
    assert "--num-gaussians" in seen["cmd"] and seen["cmd"][2].startswith("idol-")


def test_idol_camera_is_turned_into_the_saved_frame():
    import math

    from mise.products.idol import idol_camera_dir

    # camera straight in front along Idol's +y (yaw 0), level: it looks along -y in Idol's z-up frame,
    # which save_ply writes as +z... toward the object = -(0, 0, 1) in the y-up file
    d = idol_camera_dir({"yaw": 0.0, "pitch": 0.0})
    assert all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(d, (0.0, 0.0, -1.0)))
    d = idol_camera_dir({"yaw": math.pi / 2, "pitch": 0.0})  # from +x
    assert all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(d, (-1.0, 0.0, 0.0)))


def test_idol_object_is_placed_upright_headed_and_scaled(tmp_path):
    """A box-shaped Idol splat (saved the way Idol saves: up = -y) lands in the scanned box's frame:
    base on the floor, width along +x, scaled to the scanned size."""
    import math

    import numpy as np

    from mise.pipeline import object_views as ov
    from mise.pipeline import ply
    from mise.scene.models import Dims, Pose, SceneObject

    rng = np.random.default_rng(0)
    # Idol's own frame (z up): 2 wide (x), 1 deep (y), 0.5 high, sitting on z = 0
    P = rng.uniform([-1, -0.5, 0], [1, 0.5, 0.5], (4000, 3))
    saved = np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)  # Idol's save_ply
    n = len(saved)
    s = ply.Splat(xyz=saved.astype(np.float32), f_dc=np.zeros((n, 3), np.float32), f_rest=None,
                  opacity=np.full(n, 5.0, np.float32), scale=np.full((n, 3), -5.0, np.float32),
                  rot=np.tile([1.0, 0, 0, 0], (n, 1)).astype(np.float32))
    ply.write_ply(tmp_path / "o.ply", s)
    o = SceneObject(id="scan_sofa_1", name="Sofa", dims=Dims(w=1.0, d=0.5, h=0.25), pose=Pose(x=3, y=2, z=0, yaw=30))
    # the camera saw it from Idol's +y side (yaw 0); in the room that side faces the object's local +y
    a = math.radians(30 + 90)
    view = ov.View(o.id, "f.jpg", (0, 0, 10, 10), 1.0, 1.0, (-math.cos(a), -math.sin(a), 0.0))
    out, fit = ov.place(o, view, tmp_path / "o.ply", {"yaw": 0.0, "pitch": 0.0})
    lo, hi = np.percentile(out.xyz, 1, 0), np.percentile(out.xyz, 99, 0)
    assert abs(lo[2]) < 0.02 and abs(hi[2] - 0.25) < 0.02  # upright, base at 0
    assert abs((hi - lo)[0] - 1.0) < 0.05 and abs((hi - lo)[1] - 0.5) < 0.05  # width along x, scaled by 0.5
    assert fit["anisotropy"] < 1.05


def test_idol_prefetch_runs_once_and_imports_hit_the_cache(tmp_path):

    from mise.products.idol import IdolColab

    from .conftest import synthetic_sofa_splat

    imgs = []
    for n in ("a", "b"):
        imgs.append(tmp_path / f"{n}.jpg")
        imgs[-1].write_bytes(b"\xff\xd8fake")
    calls = []

    def runner(cmd, log):
        inp = Path(cmd[cmd.index("--idol") + 1])
        out = Path(cmd[cmd.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        jobs = json.loads((inp / "images.json").read_text())
        calls.append(jobs)
        for j in jobs:
            stem = Path(j["name"]).stem
            synthetic_sofa_splat(out / f"{stem}.ply")
            (out / f"{stem}_camera.json").write_text(json.dumps({"yaw": 0.0, "pitch": 0.0}))
        log.write_text("ok")
        return 0

    g = IdolColab(repo=tmp_path, runner=runner, cache_dir=tmp_path / "cache")
    got = g.prefetch([(str(i), "synthetic") for i in imgs], tmp_path / "batch")
    assert all(got.values()) and len(calls) == 1 and len(calls[0]) == 2
    res = g.generate(str(imgs[1]), tmp_path / "gen", image_type="synthetic")
    assert len(calls) == 1 and res.path.exists() and res.camera_dir is not None  # from the cache, no new run
    assert g.prefetch([(str(imgs[0]), "synthetic")], tmp_path / "batch2") == {str(imgs[0]): True} and len(calls) == 1


def test_rug_is_laid_flat_from_its_photo(tmp_path):
    import io

    from PIL import Image

    from mise.pipeline import ply
    from mise.products.importer import ImportRequest, run_import
    from mise.products.listing import Listing

    im = Image.new("RGB", (400, 300), (255, 255, 255))  # white backdrop, a 300 x 200 red rug, wider than deep
    im.paste((200, 40, 40), (50, 50, 350, 250))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    li = Listing(url="https://x/rug", retailer="x", title="Rug", price=99.0, currency="USD",
                 raw_dims='79"W x 118"D x 0.75"H', images=["img"])

    class NoGen:
        def generate(self, *a, **k):
            raise AssertionError("rugs don't go to the generator")

    r = run_import(ImportRequest(url=li.url, category="rug"), tmp_path / "assets", NoGen(), listing=li,
                   fetch_image=lambda url: buf.getvalue())
    assert r.asset.asset_kind == "splat" and r.asset.status == "ready"
    s = ply.read_ply(tmp_path / r.asset.asset)
    ext = s.xyz.max(0) - s.xyz.min(0)
    assert abs(ext[0] - 2.0) < 0.03 and abs(ext[1] - 3.0) < 0.03 and ext[2] < 0.01  # turned to W x D, flat
    assert (s.rgb()[:, 0] > 0.6).mean() > 0.95  # the rug, not the white backdrop


def test_straight_on_photo_takes_depth_from_the_listing(tmp_path):
    """Width and height agree with the listing, depth is the model's guess (+50%): a straight-on photo
    is accepted with the listed depth; the same model seen from an angle is rejected."""

    import numpy as np

    from mise.pipeline import ply
    from mise.products.idol import IdolResult, idol_camera_dir
    from mise.products.importer import ImportRequest, run_import
    from mise.products.listing import Listing

    rng = np.random.default_rng(1)
    # Idol's frame (z up), front toward +y: 2.0 wide, 1.5 deep (listed 1.0), 0.8 high; saved with up = -y
    P = rng.uniform([-1, -0.75, 0], [1, 0.75, 0.8], (6000, 3))
    saved = np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1).astype(np.float32)
    n = len(saved)
    ply.write_ply(tmp_path / "m.ply", ply.Splat(xyz=saved, f_dc=np.zeros((n, 3), np.float32), f_rest=None,
                  opacity=np.full(n, 5.0, np.float32), scale=np.full((n, 3), -5.0, np.float32),
                  rot=np.tile([1.0, 0, 0, 0], (n, 1)).astype(np.float32)))
    li = Listing(url="https://x/sofa", retailer="x", title="Sofa", price=1.0, currency="USD",
                 raw_dims='78.7"W x 39.4"D x 31.5"H', images=["img"])

    def gen(yaw):
        class G:
            def generate(self, image_url, out_dir, image_type="real", mesh=False):
                return IdolResult(kind="splat", path=tmp_path / "m.ply", up_axis=(0.0, -1.0, 0.0), raw={},
                                  up_certain=True, camera_dir=idol_camera_dir({"yaw": yaw, "pitch": 0.05}))
        return G()

    r = run_import(ImportRequest(url=li.url, category="sofa"), tmp_path / "a", gen(0.0), listing=li)
    assert r.asset.status == "ready" and abs(r.asset.dims.d - 1.0) < 0.05 and abs(r.asset.dims.w - 2.0) < 0.05
    assert any("straight-on" in w for w in r.asset.warnings)
    r2 = run_import(ImportRequest(url=li.url, category="sofa"), tmp_path / "b", gen(0.8), listing=li)
    assert r2.asset.status == "fallback_box"


def _png(a):
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return buf.getvalue()


def _lamp_photo(cord=True):
    """A lamp cut-out on white: a wide shade, a stem, a round base, and a cord trailing right."""
    a = np.full((400, 400, 3), 255, np.uint8)
    for y in range(60, 160):  # shade, widening downwards
        half = 50 + (y - 60) // 2
        a[y, 200 - half:200 + half] = (200, 200, 190)
    a[160:340, 195:206] = (110, 70, 40)  # stem
    a[340:352, 160:241] = (110, 70, 40)  # base disc
    if cord:
        a[346:349, 241:380] = (20, 20, 20)
    return a


def test_lamp_cord_is_taken_out_and_the_lamp_kept():
    import io

    from PIL import Image

    from mise.products.cutout import strip_lamp_cord

    out = strip_lamp_cord(_png(_lamp_photo()))
    a = np.asarray(Image.open(io.BytesIO(out)).convert("RGB"))
    assert (a[346:349, 250:380] == 255).all()  # cord gone
    assert (a[340:352, 165:236] != 255).any(axis=2).all()  # base kept
    assert (a[100, 160:240] != 255).any(axis=1).all()  # shade kept
    assert strip_lamp_cord(_png(_lamp_photo(cord=False))) is None  # nothing to take out


def test_cutouts_come_before_room_shots():
    from mise.products.cutout import cutouts_first

    room = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    photos = {"room.jpg": _png(room), "cut.png": _png(_lamp_photo()), "gone.jpg": None}

    def fetch(u):
        if photos[u] is None:
            raise OSError("404")
        return photos[u]

    assert cutouts_first(["room.jpg", "gone.jpg", "cut.png"], fetch) == ["cut.png", "room.jpg", "gone.jpg"]


def test_lamp_import_uses_the_cutout_without_its_cord(tmp_path):
    photos = {"https://shop.example/room.jpg": _png(np.random.default_rng(1).integers(0, 255, (64, 64, 3),
                                                                                       dtype=np.uint8)),
              "https://shop.example/cut.png": _png(_lamp_photo())}
    gen = FakeGenerator([(0.37, 0.37, 0.54)])
    gen.accepts_paths, gen.cache_dir = True, tmp_path / "idol-cache"
    li = fake_listing(dims='14.5"W x 14.5"D x 21.25"H')
    li.images = list(photos)
    res = run_import(ImportRequest(url=li.url, category="lamp"), tmp_path / "assets", gen, listing=li,
                     fetch_image=photos.__getitem__)
    used = gen.calls[0][0]
    assert used.endswith("-nocord.png") and Path(used).parent == tmp_path / "cleaned"
    assert res.asset.product.image_url == "https://shop.example/cut.png"
    assert any("cord" in w for w in res.asset.warnings)


def test_empty_page_from_a_bot_screen_is_reported(monkeypatch, tmp_path):
    import httpx

    from mise.products import listing as L

    monkeypatch.setattr(httpx, "get", lambda *a, **k: httpx.Response(202, content=b"",
                                                                      request=httpx.Request("GET", a[0])))
    monkeypatch.setattr("time.sleep", lambda s: None)
    with pytest.raises(L.ListingUnavailable, match="HTTP 202"):
        L.fetch_listing("https://www.article.com/product/1/x")
    with pytest.raises(NeedsInput, match="W x D x H"):  # nothing to go on: ask
        run_import(ImportRequest(url="https://www.article.com/product/1/x", category="lamp"), tmp_path,
                   FakeGenerator([(1, 1, 1)]))
    res = run_import(ImportRequest(url="https://www.article.com/product/1/x", category="sofa", name="Sofa",
                                   dims_override='86"W x 38"D x 34"H', image_urls=["https://x/1.jpg"]),
                     tmp_path / "a", FakeGenerator([(2.18, 0.97, 0.86)]))
    assert res.asset.name == "Sofa" and any("price and stock not checked" in w for w in res.asset.warnings)
