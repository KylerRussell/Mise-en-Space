"""Tests for the v2 architecture upgrades (docs/UPGRADE_PLAN.md)."""

from __future__ import annotations

import asyncio
import io
import json
import numpy as np
import pytest
from PIL import Image

from mise.agent.solver import Constraint, solve_layout
from mise.mcp_server.server import build_server
from mise.pipeline.direct_objects import extract_direct_objects
from mise.products import glb
from mise.products.importer import ImportRequest, run_import
from mise.products.listing import Listing, parse_listing
from mise.products.mesh import read_glb_positions
from mise.scene import placement
from mise.scene.models import Dims, LightingState, Pose, Room, Scene, SceneObject, Space

S = "demo-bedroom"


def test_surface_height_seats_items_on_desktop_not_monitor_top():
    desk = SceneObject(id="desk_1", name="Desk", category="desk", dims=Dims(w=2.3, d=0.62, h=1.2),
                       surface_height=0.74, pose=Pose(x=1.0, y=1.0, z=0.0))
    lamp = SceneObject(id="lamp_1", name="Lamp", category="lamp", dims=Dims(w=0.25, d=0.25, h=0.42),
                       support="desk_1")
    placement.apply_support(lamp, {"desk_1": desk, "lamp_1": lamp})
    assert lamp.pose.z == pytest.approx(0.74)
    assert lamp.effective_light() is not None and lamp.effective_light().enabled is True


def test_lighting_and_window_treatments_variant_diff_promote_undo(store):
    v = store.create_variant(S, "evening mood", actor="agent")
    out_l = store.set_lighting(S, v.id, {"preset": "evening", "lamp_dimmer": 1.3}, actor="agent")
    assert out_l["lighting"]["preset"] == "evening"
    assert store.load(S).resolve_room(v.id).lighting.preset == "evening"
    assert store.load(S).room.lighting.preset == "day"  # main untouched

    win_id = next(o.id for o in store.load(S).room.openings if o.kind == "window")
    out_t = store.set_treatment(S, v.id, win_id, {"kind": "blinds", "material": "wood", "color": "#6b4423", "openness": 0.4}, actor="agent")
    assert out_t["treatment"]["kind"] == "blinds"
    assert store.load(S).resolve_room(v.id).openings[1].treatment.kind == "blinds"

    d = store.diff(S, "main", v.id)
    assert {"lighting", "treatment"} <= {c.kind for c in d.changes}

    store.promote(S, v.id)
    assert store.load(S).room.lighting.preset == "evening"
    assert next(o for o in store.load(S).room.openings if o.id == win_id).treatment.kind == "blinds"

    store.undo(S, "main")
    assert store.load(S).room.lighting.preset == "day"
    assert next(o for o in store.load(S).room.openings if o.id == win_id).treatment is None


def test_slats_finish_retexture_and_features_api(client):
    vid = client.post(f"/api/scenes/{S}/variants", json={"name": "slats"}, headers={"X-Actor": "agent"}).json()["variant_id"]
    r = client.post(f"/api/scenes/{S}/variants/{vid}/finishes", headers={"X-Actor": "agent"},
                    json={"space": "room", "part": "wall:1", "kind": "slats", "color": "#6c4327"})
    assert r.status_code == 200
    assert r.json()["surface"]["kind"] == "slats"

    feat = client.post(f"/api/scenes/{S}/features", json={
        "name": "HVAC Bulkhead", "kind": "bulkhead", "x": 1.0, "y": 0.3, "z": 2.15, "w": 2.0, "d": 0.4, "h": 0.35,
    })
    assert feat.status_code == 200
    fid = feat.json()["feature_id"]
    room = client.get(f"/api/scenes/{S}/room").json()
    assert any(f["id"] == fid for f in room["features"])
    assert client.delete(f"/api/scenes/{S}/features/{fid}").status_code == 200


def test_listing_discovers_ar_glb_and_importer_uses_it_without_generator(tmp_path):
    html = """
    <html><head><title>Walnut Sideboard</title></head>
    <body>
      <model-viewer src="https://cdn.shop.example/models/sideboard.glb"></model-viewer>
      <p>Dimensions: 60"W x 18"D x 30"H</p>
    </body></html>
    """
    lst = parse_listing(html, "https://shop.example/sideboard")
    assert lst.models_3d == ["https://cdn.shop.example/models/sideboard.glb"]

    # Build a synthetic Y-up GLB matching 60" x 18" x 30" (1.524 x 0.457 x 0.762 m)
    # Note: write_textured_box_glb writes z-up; swap y/z via dims to simulate a Y-up AR GLB (w, h, d)
    ar_path = tmp_path / "ar_sideboard.glb"
    glb.write_textured_box_glb(ar_path, (1.524, 0.762, 0.457))

    class MustNotRun:
        def generate(self, *a, **k):
            raise AssertionError("AR GLB should bypass image-to-3D generation")

    res = run_import(
        ImportRequest(url=lst.url, category="dresser"),
        tmp_path / "assets",
        MustNotRun(),
        listing=lst,
        fetch_image=lambda url: ar_path.read_bytes(),
    )
    assert res.asset.asset_kind == "mesh" and res.asset.status == "ready"
    assert res.asset.anisotropy is not None and res.asset.anisotropy <= 1.05
    assert (tmp_path / res.asset.asset).exists()


def test_flat_glb_rug_from_local_photo_file(tmp_path):
    im = Image.new("RGB", (300, 200), (255, 255, 255))
    im.paste((180, 120, 70), (30, 20, 270, 180))
    photo = tmp_path / "rug.png"
    im.save(photo)

    li = Listing(url="https://shop.example/rug", retailer="shop.example", title="Wool Rug",
                 raw_dims='80"W x 120"D x 0.5"H', images=[str(photo)])

    class MustNotRun:
        def generate(self, *a, **k):
            raise AssertionError("rugs don't go to generator")

    res = run_import(ImportRequest(url=li.url, category="rug", mesh=True), tmp_path / "assets", MustNotRun(), listing=li)
    assert res.asset.asset_kind == "mesh" and res.asset.status == "ready"
    pts = read_glb_positions(tmp_path / res.asset.asset)
    ext = pts.max(0) - pts.min(0)
    assert abs(ext[0] - 2.032) < 0.02 and abs(ext[1] - 3.048) < 0.02 and ext[2] < 0.02


def test_ergonomic_solver_constraints(scene):
    res = solve_layout(scene, "main", [
        Constraint(kind="against_wall", obj="desk_1", target="2"),
        Constraint(kind="front_clearance", obj="desk_1", min=0.75),
        Constraint(kind="rug_under", obj="rug_1", target="bed_1"),
    ], movable=["desk_1", "chair_1", "rug_1"], iterations=1800)
    assert res.hard_energy == 0
    rug_c = next(c for c in res.constraints if c.constraint.kind == "rug_under")
    assert rug_c.cost < 0.15


def test_direct_objects_from_depth_without_splat_training(tmp_path):
    sc_dir = tmp_path / "scene"
    sc_dir.mkdir()
    room = Room(spaces=[Space(id="living", name="Living", kind="living",
                              polygon=[(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)])], ceiling_height=2.5)
    sc = Scene(id="direct-test", name="Direct", room=room)
    (sc_dir / "scene.json").write_text(sc.model_dump_json(indent=2))

    # Synthetic camera at (2.0, 0.2, 1.4) looking toward +y (z_cam = +y_world, x_cam = +x_world, y_cam = -z_world)
    W, H = 160, 120
    K = np.array([[140.0, 0.0, W / 2], [0.0, 140.0, H / 2], [0.0, 0.0, 1.0]])
    R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # world -> cam
    C = np.array([2.0, 0.2, 1.4])
    w2c = np.eye(4)
    w2c[:3, :3] = R
    w2c[:3, 3] = -R @ C

    # 3D sofa volume (seat front at depth 2.1 m sloping back to backrest at 2.9 m)
    dm = np.full((H, W), 3.8, np.float32)  # far wall
    lab = np.zeros((H, W), np.int32)       # 0 = wall
    rows = np.linspace(2.9, 2.1, 41)[:, None]  # backrest farther, front seat edge closer
    dm[75:116, 30:130] = rows
    lab[75:116, 30:130] = 1                # 1 = sofa

    cams = [{"name": "f0.jpg", "size": [W, H], "K": K.tolist(), "w2c": w2c.tolist()}]
    rep = extract_direct_objects(sc_dir, cams, {"f0.jpg": dm}, {"f0.jpg": lab}, ["wall", "sofa"], stride=1, min_points=30)
    assert rep["objects"] == 1 and rep["by_kind"] == {"sofa": 1}
    loaded = Scene.model_validate_json((sc_dir / "scene.json").read_text())
    assert len(loaded.objects) == 1 and loaded.objects[0].category == "sofa"
    assert (sc_dir / loaded.objects[0].asset).exists()


def test_mcp_v2_tools(client):
    mcp = build_server(client=client)

    async def run():
        names = {t.name for t in await mcp.list_tools()}
        assert {"set_lighting", "set_window_treatment", "render_view"} <= names
        vid = json.loads((await mcp.call_tool("create_variant", {"scene": S, "name": "v2"})).content[0].text)["variant_id"]
        lt = json.loads((await mcp.call_tool("set_lighting", {"scene": S, "variant": vid, "preset": "evening"})).content[0].text)
        assert lt["lighting"]["preset"] == "evening"
        tr = json.loads((await mcp.call_tool("set_window_treatment", {
            "scene": S, "variant": vid, "opening_id": "window_1", "kind": "blinds", "material": "wood", "color": "#6d482d",
        })).content[0].text)
        assert tr["treatment"]["kind"] == "blinds"
        img = await mcp.call_tool("render_view", {"scene": S, "variant": vid, "view": "eye", "style": "3d", "light": "evening"})
        assert img.content[0].type == "image"

    asyncio.run(run())
