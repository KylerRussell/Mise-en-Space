# Mise-en-Space v2 Upgrade Plan

*Created 2026-12-02 · Companion to [PLAN.md](PLAN.md) and [HANDOFF.md](HANDOFF.md)*

This document maps out how to move Mise-en-Space from the working v1 prototype to an architecture that matches the project's ideals: fast video-to-scene capture, crisp relightable 3D visuals in the editor and renders, real lighting and architectural details, GLB-first products, and an AI design agent that can actually *see* the room it is designing.

---

## 1. Diagnosis: Why v1 Feels Bolted Together

The core concepts in v1 are right—a single `scene.json` source of truth, op-logged undo/redo, variant-sandboxed AI edits with per-change promote, metric scale verification, and the "taste belongs to the user" design workflow. Five implementation choices created most of the friction:

1. **Everything forced into unlit Gaussian splats.** `shell.py` and `materials.py` already extract a clean parametric shell (polygons, walls, openings, baseboards, textures), then bake it back into a 47 MB grid of flat Gaussian discs (`empty-<variant>.ply`). Products are 18 MB unlit 262k-Gaussian `.ply` files; rugs are flat grids of Gaussians; room exports hit 735 MB – 1.02 GB. Because splats cannot be relit or cast real shadows, v1 had to rely on a 70+ GB Colab diffusion pass (`photo_finish.py`) just to get warm lamp light—introducing hallucinations, reference leakage, and slow GPU waits.
2. **Stage 2's 2.5-hour splat training is mostly discarded.** `splat_flow.py` spends ~2.5 hours training four room Gaussian splats (`home.ply`, 349 MB), even though `empty.ply` is projected directly from video frames + Depth Anything 3 + Mask2Former and most scanned furniture is replaced by Idol anyway. What isn't replaced (e.g., monitors) looks smeared from novel angles.
3. **Missing scene primitives for real interior design.** `scene.json` cannot represent window treatments (blinds, curtains), light sources (lamp bulbs, color temperature, day/evening lighting), architectural protrusions (bulkheads, soffits, columns), or a desk/table's usable `surface_height` separate from its bounding box height.
4. **The AI agent is half-blind and operational glue leaks out.** MCP `render_view` draws flat Pillow boxes instead of the real 3D room. Product scraping breaks on bot-protected retailers (`search_products` has zero adapters), and the layout solver runs basic 2D box simulated annealing without ergonomic clearances or in-loop walkway checks.
5. **Missing daily-driver editor polish.** There is no real-time day/evening lighting preview, no inline way to add missed windows/blinds or fix a mislabelled scanned object, and no side-by-side / quick-flip variant comparison inside the editor.

---

## 2. Target Architecture (v2)

```mermaid
flowchart LR
    Video["Walkthrough Video"] --> S1["Stage 1: DA3 Metric Depth + Poses + Labels"]
    S1 --> Direct["Lean Stage 2: Parametric Shell + Direct Object Boxes + VLM Verify"]
    Direct --> Scene["scene.json (PBR Shell + Lights + Window Treatments + GLB/Splat Assets)"]
    Retail["Product URL / Photo"] --> AR["GLB-First Import (AR .glb -> Mesh Gen -> Flat PBR Rug)"]
    AR --> Scene
    Scene <--> Editor["Three.js PBR Editor (Real-time Day/Evening Lights, Inline Fixups, Variant Compare)"]
    Scene <--> MCP["MCP Server (Real 3D render_view + Ergonomic Solver)"]
    Scene --> Render["Photoreal Export (Headless Chrome 3D / Blender Cycles)"]
```

### Core Design Principles

- **PBR meshes by default, splats optional.** The architectural shell (walls, floors, ceilings, trim, doors, windows, blinds, bulkheads) renders natively as crisp, UV-mapped Three.js PBR meshes with albedo, bump/roughness, and real-time shadows. Existing `.ply` splats remain supported as an optional toggle or per-object asset so `home-v4` and older scenes stay 100% backward compatible.
- **First-class lighting.** Lighting state (`day`, `evening`, `night`, ambient, sun, and per-lamp emission) lives in `scene.json` and variants. Lamps actually emit warm light pools in the editor and in headless renders—no 70 GB diffusion model required for basic mood lighting.
- **GLB-first products.** Prefer official retailer AR `.glb` embeds when present on a product page, generate lightweight textured `.glb` meshes for flat items (rugs) and mesh-capable 3D generators, and keep `.ply` support seamless.
- **Fast local eyes for the AI agent.** Give MCP `render_view` real 3D rendering (headless Chrome against the editor viewport, plus optional Blender Cycles export) so the agent critiques actual finishes, silhouettes, and lighting.
- **Lean scan path.** Make full 3DGS training optional (`--splat-backdrop`); extract objects directly from Stage 1's metric depth + poses + segmentation in minutes instead of hours.

---

## 3. Phased Implementation Plan

### Phase 1: Scene Schema v2 — Lighting, Window Treatments, Architecture & Support Surfaces
**Goal:** Give `scene.json` the primitives needed to model real rooms without workarounds, while remaining 100% backward compatible with existing scene files.

- **`src/mise/scene/models.py`**
  - Add `WindowTreatment` on `Opening` (`kind`: `"none" | "blinds" | "curtains" | "roman_shade"`, `color`, `material`: `"wood" | "fabric" | "metal"`, `openness`: `0..1`, `slat_width_m`).
  - Add `LightSpec` on `SceneObject` (`enabled`, `intensity_lm`, `color_temp_k`, `kind`: `"point" | "spot" | "area"`, `offset_z` — with sensible category defaults for `lamp`, `floor_lamp`, `lighting`).
  - Add `LightingState` (`preset`: `"day" | "evening" | "night" | "bright"`, `sun_azimuth_deg`, `sun_elevation_deg`, `ambient_intensity`, `lamp_dimmer`) on `Room` and overridable per `Variant`.
  - Add `ArchFeature` on `Room` for non-wall architectural details (`kind`: `"bulkhead" | "column" | "pipe" | "shelf" | "niche"`, `x`, `y`, `z`, `w`, `d`, `h`, `yaw`, `color`, `space`).
  - Add `surface_height: float | None` on `SceneObject` (and `LibraryAsset`) so a desk with monitors or a table with an overhang reports its true resting surface height to `placement.py` and `store.py` instead of using `dims.h`.
  - Add `"slats"` to `Surface.kind` / `MATERIALS` so wood slat accent walls are first-class materials with proper normal/groove geometry instead of flat brown textures.
- **`src/mise/scene/placement.py` & `src/mise/scene/store.py`**
  - Use `support_obj.surface_height or support_obj.extent().h` when seating objects `on_top_of` another object.
  - Add undoable `set_lighting` operation per variant (and include lighting changes in `diff` and `promote`).
  - Support updating `treatment` on openings and CRUD for `ArchFeature` in `edit_room`.
  - Avoid rewriting 47 MB `empty-*.ply` files on every `set_finish` when the scene uses the PBR mesh shell (keep `rebuild_shell` opt-in / only when explicitly requested or splat shell is active).
- **`src/mise/backend/app.py` & `src/mise/mcp_server/server.py`**
  - Expose lighting state endpoints (`GET/POST /api/scenes/{id}/variants/{v}/lighting`) and MCP `set_lighting` tool.
  - Expose opening treatment fields on `POST/PATCH /api/scenes/{id}/openings` and architectural features on `POST/DELETE /api/scenes/{id}/features`.
  - Expose `update_object` (rename, category, fixture flag, `surface_height`, `light`) in MCP/editor so mislabels like `scan_bath_2` are fixable in one click.

### Phase 2: PBR Mesh Shell, Real-Time Lighting & Editor UX
**Goal:** Make the web editor look genuinely crisp, dynamically lit, and pleasant to design in—eliminating the flat baked splat look by default.

- **`editor/src/pbr.js` (new)**
  - Procedural canvas normal + roughness + albedo maps for `paint`, `wood`, `block`, `slats`, `tile`, `carpet`, `popcorn`, `stone` (works seamlessly with or without scanned `.jpg` textures, with per-wall overrides respected!).
  - Kelvin-to-RGB helper for physically plausible warm lamp light (2200 K – 6500 K).
- **`editor/src/viewport.js` & `editor/src/walls3d.js`**
  - **PBR mesh shell by default**: render solid textured walls (respecting `wall_overrides` per wall!), baseboards, door/window casings, window glass panes with sky/night backdrop, wood/fabric blinds and curtains (`Opening.treatment`), door leaves, ceilings, and `ArchFeature` geometry (bulkheads/columns).
  - Keep the room `.ply` splat behind an explicit **"Room: PBR Mesh / Raw Splat"** toggle (`?shell=splat` or topbar button) rather than covering crisp meshes with a 47 MB disc grid.
  - **Real-time lighting engine**: enable `PCFSoftShadowMap`, `ACESFilmicToneMapping`, environment hemisphere + directional sun (for `day`) vs. dim cool moonlight + real warm `PointLight`s + emissive glow spheres on every enabled lamp (`evening` / `night`).
  - **Clean orbit cutaway**: hide/fade front-facing mesh walls cleanly in orbit mode without Spark SDF hacks.
  - **Headless capture hooks**: support `?capture=1&view=eye&eye=x,y,z&target=x,y,z&light=evening&labels=1` so the editor itself can serve as a deterministic 3D renderer for MCP `render_view`.
- **`editor/index.html`, `editor/src/main.js`, `editor/src/api.js`, `editor/src/style.css`**
  - Topbar controls for **Lighting preset** (`Day` / `Evening` / `Night`) and **Shell mode** (`PBR` / `Splat`).
  - **Inline Object Inspector** enhancements: edit name, category, `surface_height`, fixture toggle, and lamp light on/off + warmth.
  - **Openings / Room Fixups panel**: click to add a missed window or set blinds/curtains on any existing window.
  - **Quick variant switcher** (keyboard shortcut / compare toggle) to flip cleanly between proposals in place.

### Phase 3: GLB-First Product Pipeline & Retailer AR Model Discovery
**Goal:** Replace 18 MB unlit splat products with lightweight, relightable PBR `.glb` meshes wherever possible, and eliminate brittle scraping workarounds.

- **`src/mise/products/listing.py`**
  - Parse embedded 3D/AR model URLs from product HTML (`schema.org` `3DModel` / `subjectOf`, `<model-viewer src=...>`, `<link rel="ar">`, and `.glb` URLs in embedded JSON/scripts). Store them in `Listing.models_3d`.
- **`src/mise/products/glb.py` (new)**
  - Pure-Python minimal glTF 2.0 binary (`.glb`) writer (zero heavy dependencies!) for generating clean, UV-mapped, textured PBR `.glb` meshes for flat products (rugs, runners, wall art, framed posters) and clean parametric stand-ins (monitors, blinds) — ~50 KB instead of multi-MB splats.
- **`src/mise/products/importer.py` & `src/mise/products/mesh.py`**
  - **Priority 1 (AR GLB):** If the listing exposes a `.glb` AR model, download it, orient/measure it with `read_glb_positions`, run the exact same uniform scale + anisotropy gate, and save as `asset_kind="mesh"`.
  - **Priority 2 (Flat PBR GLB):** For `FLAT_CATEGORIES` (rugs/mats/runners), generate a crisp textured PBR `.glb` mesh via `glb.flat_glb_from_photo` instead of `flat_splat_from_photo` (keeping the splat helper for legacy callers).
  - **Priority 3 (Image-to-3D):** Support `mesh=True` (GLB) as a first-class path alongside Idol splats, plus local file-path / data-URL image inputs so users/agents never need a temporary `python -m http.server` to pass cleaned images.

### Phase 4: Real 3D Eyes for the AI Agent & Photoreal Render Export
**Goal:** Let the AI agent see actual 3D PBR renders directly through MCP `render_view`, and provide a clean Blender Cycles export path for geometrically exact photorealistic renders.

- **`src/mise/scene/render3d.py` (new)**
  - Headless Chrome (`/usr/bin/google-chrome --headless=new`) renderer that loads the backend's own Three.js PBR editor URL with `?capture=1&view=...&eye=...&target=...&light=...`, waits for `window.__MISE_READY__`, and captures a crisp PNG (with optional numbered object label badges). Falls back gracefully to the Pillow renderer if Chrome is unavailable or in unit tests.
- **`src/mise/backend/app.py` & `src/mise/mcp_server/server.py`**
  - Add `style: Literal["box", "3d"] = "box"` and `light: Literal["day", "evening", "night"] | None = None` to `/render` and MCP `render_view` (defaulting to `"box"` for fast unit tests / schematic plans, and `"3d"` whenever the agent wants to inspect aesthetics, colors, finishes, and lighting).
- **`scripts/colab/blender_render.py` (new)**
  - Export/render any `scene.json` variant directly in headless Blender Cycles (walls, PBR materials, windows with sky portals, real IES/point lamp lights, `.glb` furniture) for 100% geometrically faithful photoreal images without diffusion drift.

### Phase 5: Ergonomic Layout Solver
**Goal:** Upgrade `solver.py` from basic 2D box annealing to an interior-design-aware layout optimizer.

- **`src/mise/agent/solver.py` & `src/mise/scene/checks.py`**
  - Add **ergonomic clearance zones** (`ERGONOMIC_FRONT_CLEARANCE`: chair pull-out behind desks/tables, seating knee room, dresser/cabinet drawer pull-out) as soft/configurable constraints.
  - Add **design-native constraints**: `rug_under` (anchor rug under front legs of sofa/bed), `flanking` (symmetric lamps/nightstands on both sides of a sofa/bed), `aligned_with` (align backs/centers of two pieces).
  - Add **fast incremental walkway penalty** inside the main optimization loop (evaluated periodically on a coarse 0.15 m grid rather than only in post-hoc random repair).
  - Support optional **90° tipping exploration** for non-`upright_required` objects during solving.

### Phase 6: Lean Stage 1→2 Scan Pipeline
**Goal:** Cut video-to-editable-scene time from ~2.5 hours to ~5–10 minutes by removing mandatory 3DGS training from the default scan path.

- **`src/mise/pipeline/direct_objects.py` (new)**
  - Project Stage 1's metric DA3 depth maps + refined camera poses + Mask2Former labels directly into a voxel-filtered labelled 3D point cloud to extract room objects, fixtures, and oriented boxes—without training 4 Gaussian splats first.
- **`src/mise/pipeline/object_views.py`**
  - Support selecting top-K diverse views per object (not just 1 frame) and adding an optional VLM label-verification hook so misclassified items (e.g., air purifier labelled as toilet, curtained window missed) are caught before scene creation.
- **`src/mise/cli.py` & `src/mise/pipeline/learned_flow.py`**
  - Add `--direct` (and make it the fast path) to go `learned-scan -> parametric PBR shell + direct objects` in minutes, keeping full 3DGS (`--splat`) as an optional high-fidelity reference backdrop.

---

## 4. Verification & Compatibility Strategy

- **Zero breaking changes to existing scenes:** Every new field in `scene.json` (`treatment`, `light`, `lighting`, `features`, `surface_height`) has safe defaults so `home-v4` and all test fixtures load cleanly without migration.
- **Test coverage:** Keep all existing pytest suites green and add dedicated unit/integration tests for:
  - Schema v2 fields, `surface_height` support seating, `set_lighting` undo/redo/diff/promote, `ArchFeature` & opening treatments.
  - Retailer AR `.glb` extraction in `listing.py`, pure-Python textured `.glb` rug generation in `glb.py`, and GLB-first import gating in `importer.py`.
  - New solver constraints (`rug_under`, `flanking`, `aligned_with`, ergonomic front clearance, in-loop walkway optimization).
  - Direct depth-to-object extraction in `direct_objects.py`.
- **Visual & build verification:** Build the Three.js editor (`npm run build`), serve `home-v4`, and capture real headless Chrome screenshots in both Day and Evening lighting to verify the PBR shell, lighting, and UI end-to-end.
