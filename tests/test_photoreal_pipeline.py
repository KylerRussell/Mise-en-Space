"""Tests for meshify (GLB alignment/adoption, floor extraction), photoreal helpers, and CLI commands."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from mise.pipeline import meshify, photoreal, ply
from mise.products.glb import write_textured_box_glb
from mise.scene.models import Dims, Finish, Pose, Room, Scene, SceneObject, Space, Surface


def test_parse_pack_glb_roundtrip(tmp_path: Path):
    p = tmp_path / "box.glb"
    write_textured_box_glb(p, (1.2, 0.6, 0.8))
    raw = p.read_bytes()
    gltf, buf = meshify.parse_glb(raw)
    repacked = meshify.pack_glb(gltf, buf)
    gltf2, _ = meshify.parse_glb(repacked)
    assert gltf2["asset"]["version"] == "2.0"
    verts = meshify.read_glb_vertices(p)
    assert verts.shape == (24, 3)
    lo, hi = verts.min(0), verts.max(0)
    assert np.allclose(hi - lo, [1.2, 0.6, 0.8], atol=1e-4)


def test_align_glb_yup_and_chamfer_yaw(tmp_path: Path):
    # Create an asymmetric sofa-like box in Y-up coordinates (length along Z in Y-up -> Y in Z-up)
    src = tmp_path / "src_yup.glb"
    # Width=0.8 along X, Height=0.9 along Y (Y-up), Depth=2.0 along Z (Y-up)
    write_textured_box_glb(src, (0.8, 0.9, 2.0))
    # Reference PLY in canonical Z-up: width=2.0 along X, depth=0.8 along Y, height=0.9 along Z
    rng = np.random.default_rng(7)
    pts = np.column_stack([
        rng.uniform(-1.0, 1.0, 600),
        rng.uniform(-0.4, 0.4, 600),
        rng.uniform(0.0, 0.9, 600),
    ]).astype(np.float32)
    ref_ply = tmp_path / "ref.ply"
    ply.write_ply(ref_ply, ply.Splat(xyz=pts, opacity=np.full(len(pts), 4.0, np.float32)))

    out = tmp_path / "aligned.glb"
    rep = meshify.align_glb_to_reference(src, out, target_dims=(2.0, 0.8, 0.9), reference_ply=ref_ply, y_up_input=True)
    assert out.exists()
    verts = meshify.read_glb_vertices(out)
    lo, hi = verts.min(0), verts.max(0)
    assert abs(lo[2]) < 1e-4  # base sits squarely at z = 0
    assert abs((lo[0] + hi[0]) / 2.0) < 1e-3  # centered X
    assert abs((lo[1] + hi[1]) / 2.0) < 1e-3  # centered Y
    assert np.allclose(hi - lo, [2.0, 0.8, 0.9], atol=0.05)
    assert rep["yaw_deg"] % 180.0 == 90.0 or abs((rep["yaw_deg"] % 180.0) - 90.0) <= 5.0
    gltf, _ = meshify.parse_glb(out.read_bytes())
    assert gltf["asset"]["extras"]["mise_z_up"] is True


def test_adopt_glb_meshes_updates_scene(tmp_path: Path):
    scene_dir = tmp_path / "scene"
    scene_dir.mkdir()
    glb_in = tmp_path / "gen_glbs"
    glb_in.mkdir()
    write_textured_box_glb(glb_in / "scan_sofa_1.glb", (1.6, 0.9, 0.8))

    scene = Scene(
        id="test",
        name="Test",
        room=Room(floor_polygon=[[0, 0], [4, 0], [4, 4], [0, 4]], ceiling_height=2.5),
        objects=[
            SceneObject(
                id="scan_sofa_1",
                name="Sofa",
                category="sofa",
                asset="objects/scan_sofa_1-idol.ply",
                asset_kind="splat",
                pose=Pose(x=1.5, y=2.0, z=0.0, yaw=0.0),
                dims=Dims(w=1.6, d=0.9, h=0.8),
            )
        ],
    )
    (scene_dir / "scene.json").write_text(scene.model_dump_json(indent=2))

    rep = meshify.adopt_glb_meshes(scene_dir, glb_in, align=True, y_up_input=False)
    assert "scan_sofa_1" in rep
    assert (scene_dir / "objects" / "scan_sofa_1.glb").exists()
    updated = Scene.model_validate_json((scene_dir / "scene.json").read_text())
    assert updated.objects[0].asset == "objects/scan_sofa_1.glb"
    assert updated.objects[0].asset_kind == "mesh"


def test_default_room_cameras():
    scene = Scene(
        id="t",
        name="T",
        room=Room(
            floor_polygon=[[0, 0], [4, 0], [4, 5], [0, 5]],
            ceiling_height=2.5,
            spaces=[Space(id="room_1", name="Study", polygon=[[0, 0], [4, 0], [4, 5], [0, 5]],
                          finish=Finish(floor=Surface(kind="wood")))],
        ),
    )
    cams = photoreal.default_room_cameras(scene, variant="v1")
    assert len(cams) == 2
    assert cams[0]["name"].startswith("room_1_v1_")
    assert len(cams[0]["eye"]) == 3 and len(cams[0]["target"]) == 3


def test_blender_render_support_grounding():
    import importlib.util

    spec = importlib.util.spec_from_file_location("blender_render", Path("scripts/colab/blender_render.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    desk = {"id": "scan_desk_1", "category": "desk", "pose": {"x": -1.83, "y": 6.24, "z": 0.0, "yaw": 179.0},
            "dims": {"w": 2.31, "d": 0.62, "h": 1.20}}
    mon = {"id": "scan_electronics_1", "category": "electronics", "pose": {"x": -1.83, "y": 6.16, "z": 0.816, "yaw": 177.6},
           "dims": {"w": 1.88, "d": 1.04, "h": 0.56}}
    z = mod._support_z_for_object(mon, [desk, mon])
    assert abs(z - 0.745) < 1e-4


def test_light_spec_inference_and_ceiling_wall_placement(tmp_path):
    from mise.scene.models import Dims, LightSpec, Pose, SceneObject, Wall
    from mise.scene.placement import Relation, resolve_relation
    from mise.scene.store import SceneStore

    room = Room(
        floor_polygon=[[0, 0], [4, 0], [4, 5], [0, 5]],
        ceiling_height=2.6,
        walls=[
            Wall(id="w0", a=[0, 0], b=[4, 0], height=2.6, space="room_1"),
            Wall(id="w1", a=[4, 0], b=[4, 5], height=2.6, space="room_1"),
        ],
        spaces=[Space(id="room_1", name="Study", polygon=[[0, 0], [4, 0], [4, 5], [0, 5]])],
    )
    scene = Scene(id="ltest", name="LTest", room=room)
    store = SceneStore(tmp_path)
    store.create(scene)

    # 1. Ceiling fixture placement & LightSpec inference
    ceil_obj = SceneObject(id="real_ceil", name="Ceiling Light", category="ceiling_light",
                           dims=Dims(w=0.38, d=0.38, h=0.07), pose=Pose(), fixture=True)
    pl_c = resolve_relation(ceil_obj, Relation(relation="on_ceiling", at=(2.0, 2.5)), room, {})
    assert pl_c.support == "ceiling"
    assert abs(pl_c.pose.z - (2.6 - 0.07)) < 1e-4
    ceil_obj.pose, ceil_obj.support = pl_c.pose, pl_c.support

    eff_c = ceil_obj.effective_light()
    assert eff_c is not None and eff_c.mount == "ceiling" and eff_c.aim == "down" and eff_c.intensity_lm >= 1000

    # 2. Wall sconce placement & LightSpec inference
    sc_obj = SceneObject(id="prop_sconce", name="Wall Sconce", category="sconce",
                         dims=Dims(w=0.14, d=0.12, h=0.30), pose=Pose())
    pl_w = resolve_relation(sc_obj, Relation(relation="on_wall", target="w1", along=2.5, height_m=1.65), room, {})
    assert pl_w.support == "wall:w1"
    assert abs(pl_w.pose.z - 1.65) < 1e-4
    sc_obj.pose, sc_obj.support = pl_w.pose, pl_w.support
    eff_w = sc_obj.effective_light()
    assert eff_w is not None and eff_w.mount == "wall" and eff_w.aim == "up_down"

    # 3. Store: add real ceiling light in main, create variant, override light off, undo/redo
    store.add_object("ltest", "main", ceil_obj)
    v = store.create_variant("ltest", "Evening")
    store.update_object("ltest", v.id, "real_ceil", {"light": LightSpec(enabled=False, mount="ceiling", aim="down", intensity_lm=1200, color_temp_k=3000)})
    resolved = store.load("ltest").resolve(v.id)
    assert resolved[0].effective_light().enabled is False
    # Main remains ON
    assert store.load("ltest").resolve("main")[0].effective_light().enabled is True
    # Undo restores ON in variant, Redo turns it OFF again
    store.undo("ltest", v.id)
    assert store.load("ltest").resolve(v.id)[0].effective_light().enabled is True
    store.redo("ltest", v.id)
    assert store.load("ltest").resolve(v.id)[0].effective_light().enabled is False


def test_backend_add_light_fixture_and_cycles_override(tmp_path):
    import importlib.util
    from fastapi.testclient import TestClient
    from mise.backend.app import create_app
    from mise.scene.models import Wall
    from mise.scene.store import SceneStore

    room = Room(
        floor_polygon=[[0, 0], [4, 0], [4, 5], [0, 5]],
        ceiling_height=2.5,
        walls=[Wall(id="w1", a=[4, 0], b=[4, 5], height=2.5, space="room_1")],
        spaces=[Space(id="room_1", name="Study", polygon=[[0, 0], [4, 0], [4, 5], [0, 5]])],
    )
    store = SceneStore(tmp_path)
    store.create(Scene(id="s1", name="S1", room=room))
    client = TestClient(create_app(tmp_path))

    # Add real ceiling light to main
    r1 = client.post("/api/scenes/s1/variants/main/lights", json={"kind": "ceiling_light", "fixture": True, "x": 2.0, "y": 2.5})
    assert r1.status_code == 200, r1.text
    cid = r1.json()["object_id"]
    assert r1.json()["support"] == "ceiling"
    assert r1.json()["fixture"] is True

    # Create variant, add proposed wall sconce & floor lamp, and dim/disable real ceiling light
    vid = client.post("/api/scenes/s1/variants", json={"name": "Cozy"}).json()["variant_id"]
    r2 = client.post(f"/api/scenes/s1/variants/{vid}/lights", json={"kind": "sconce", "wall": "w1", "along": 2.5, "height_m": 1.65})
    assert r2.status_code == 200, r2.text
    assert r2.json()["support"] == "wall:w1"
    assert r2.json()["fixture"] is False

    r3 = client.patch(f"/api/scenes/s1/variants/{vid}/objects/{cid}", json={
        "fields": {"light": {"enabled": False, "mount": "ceiling", "aim": "down", "intensity_lm": 1200, "color_temp_k": 3000}}
    })
    assert r3.status_code == 200, r3.text

    # Verify Cycles _resolve_variant applies the variant light override
    spec = importlib.util.spec_from_file_location("blender_render", Path("scripts/colab/blender_render.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    raw = json.loads((tmp_path / "s1" / "scene.json").read_text())
    _, objs_v = mod._resolve_variant(raw, vid)
    ceil_v = next(o for o in objs_v if o["id"] == cid)
    assert ceil_v["light"]["enabled"] is False

