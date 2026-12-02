# Mise-en-Space

One walkthrough video of a home becomes a to-scale 3D model you can redesign: an empty shell
(walls, floors, ceilings, doors, windows, built-ins) plus every piece of furniture as a separate,
movable object. You, or an AI agent, rearrange it, repaint it and add real products, each sized
from its listing and linked to where it can be bought.

```
walkthrough video ─▶ 1 cameras, scale, rooms ─▶ 2 splats, empty home, objects ─┐
                                                                               ▼
       you ─▶ 3 web editor ◀──────────────▶ scene backend ◀──▶ 5 MCP server ◀──▶ 6 AI design agent
                                     (scene.json, op log,            │
                                      variants, WebSocket)           ▼
                                                         4 product import (listing ─▶ Idol 3D)
```

The plan behind it (goals, stages, hypotheses, risks) is in [docs/PLAN.md](docs/PLAN.md); the
running engineering log, with what was tried and measured, is [docs/HANDOFF.md](docs/HANDOFF.md).

## Status

| Stage | Main code | State |
| --- | --- | --- |
| 1 Video to measured layout | `pipeline/learned_flow.py`, `scan.py`, `room_outline.py`, `scale.py`, `eval/floorplan.py` | Works on a real walkthrough: cameras from a learned model on Colab, scale from one object of known size, rooms, doorways, walls |
| 2 Splats, empty home, objects | `pipeline/splat_flow.py`, `shell.py`, `materials.py`, `trim.py`, `objects.py`, `object_views.py` | Works: room splats on Colab, the empty home painted from the photos, things as movable objects |
| 3 Scene model and editor | `scene/`, `backend/app.py`, `editor/` (three.js + Spark) | Works: orbit, walk and plan views over the splats; drag, rotate, snap, live warnings, undo, layouts (variants), per-change accept, finishes |
| 4 Products at true scale | `products/` | Works: listings parse on real retailer pages; Idol makes the 3D model on Colab; one uniform scale, gated on how well it fits |
| 5 MCP server | `mcp_server/server.py` | Works over stdio and Streamable HTTP |
| 6 AI design agent | `.claude/skills/redesign-room/`, `agent/solver.py`, `agent/shopping.py` | Run end to end on a scanned home from a reference photo: three layouts, shopping list, renders |
| Evaluation | `eval/hypotheses.py`, `eval/floorplan.py` | Floor-plan scoring in use; the H1-H6 studies in [docs/EVALUATION.md](docs/EVALUATION.md) are not run yet |

## Quick start (no scan needed)

```bash
pip install -e '.[dev]'
(cd editor && npm install && npm run build)
mise demo      # a demo bedroom and a small demo apartment, drawn as labelled boxes
mise serve     # http://127.0.0.1:8765
```

For editor work with hot reload, run `npm run dev` in `editor/`; it proxies `/api`, `/files` and
`/ws` to the backend on port 8765.

## Scan a home

The GPU steps run on Google Colab through the `colab` command-line client (logged in on this
machine); nothing needs a local GPU. Sessions are named `mise-*`. CPU steps need the `poses` extra
(`pip install -e '.[poses]'`).

```bash
mise learned-scan tour.mp4 --scene my-home --box box.json --splat
```

That one command takes the video to a finished scene:

1. **Cameras and layout.** It picks sharp frames and solves the cameras room by room with a
   learned model (Depth Anything 3 by default; `--model` takes others), three overlapping runs
   per room on concurrent Colab sessions, keeping the solve the others agree with. It then
   traces rooms, doorways, walls and built-ins.
2. **Scale.** The scale comes from an object of known size: `--box` gives its corners, clicked
   in a few frames. It is checked against every doorway (a standard door opening is about
   2.06 m tall), and the estimates and error bars are written to `learned-run/scale.json`.
3. **Splats and the empty home.** With `--splat`, it bundle-adjusts the cameras, trains one
   Gaussian splat per room visit on Colab, and joins them. It then builds the empty home: the
   traced walls, floors and ceilings, painted from the photos where nothing stood in front of
   them, with materials recorded (paint colour, plank direction, tile...). The furniture comes
   back as movable objects.

Steps already done in the work folder are reused. Each step also runs on its own: `mise
splat-home`, `refine-poses`, `splat-merge`, `empty-room`, `scan-objects` and `join-poses`, plus
`scripts/colab/run_learned_recon.py` for a single stretch. `mise scan VIDEO` is the CPU-only
path (COLMAP), useful for checking footage before spending GPU time.

**Coaching while you film.** With `mise serve` running, http://127.0.0.1:8765/scan.html takes a
video upload and shows each stage live. A timeline colours every frame by footage quality, the
plan fills in, and each problem comes with a frame and advice (turning on the spot, lost
track, plain walls). The *Live coach* tab checks the phone camera's view while you film; it
needs https on a phone.

**Checking accuracy.** If you have a floor plan, `python -m mise.eval.floorplan PLAN --room R
LABEL=SOLVE [--box CLICKS]` scores a solve against it.

## Edit a layout

The editor shows the empty home with its objects:

- **Moving things.** Drag, rotate and snap objects; the checks flag collisions, blocked doors and
  windows, walkways under 0.9 m and furniture through walls, in metres.
- **Layouts.** A layout (variant) is a copy you can change freely. You accept changes into
  `main` one at a time from the *Proposal vs main* panel. Every edit is an undoable operation in
  `ops.jsonl`.
- **Finishes.** The *Finishes* panel repaints walls (or one wall), changes floors, ceilings and
  trim, per layout. The empty home is rebuilt in about a second.
- **Spaces.** The *Spaces* panel names rooms, splits an open-plan area with a zone line, and
  merges zones.
- **Built-ins.** *Empty home / With built-ins* shows the bare shell or the home as it is.
  Fixtures (cabinets, appliances, plumbing, light fixtures) stay locked.

## Add real products

```bash
MISE_IDOL=colab mise serve                     # product imports make their 3D on Colab
mise idol-prefetch URL [URL...] [--category lamp]  # optional: one Colab run for many products
mise import-product my-home URL --category sofa
```

The importer reads the product page: schema.org JSON-LD first, then meta tags, then text. It
parses the dimensions and rejects implausible ones.
[Idol](https://huggingface.co/speridlabs/idol) turns the product photo into a 3D splat. The
importer then finds up and front and fits **one** uniform scale to the listed size, gating on
anisotropy: up to 1.10 is accepted, up to 1.25 is accepted with a warning, and anything else
retries with another photo, then falls back to a labelled box at the listed size. Each axis is
never stretched on its own, with two exceptions:

- **Front-view photos.** A straight-on photo can't show depth, so when Idol's predicted camera
  is straight on, the depth comes from the listing.
- **Rugs** are laid flat from their top-down photo.

Idol results are cached by image URL in `data/products/idol-cache`.

Objects that work more than one way up (shelves, cube storage) may be tipped in 90° steps to
match a listing; sofas, beds, chairs, tables and the like are upright only.

**Idol's requirements.** Idol downloads two gated encoders, so the Hugging Face account logged
in here needs access to [DINOv3](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m)
and [FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev). The token travels only
inside the run's own Colab input bundle. Without DINOv3 access, `idol_run.py` falls back to
timm's ungated port of the same weights. Check Idol's output license
before any non-personal use.

A hosted Idol (fal) client also exists (`FAL_KEY`, `IDOL_MODEL`, `IDOL_IMAGE_FIELD`) but has not
been tested against the live API.

## Let an AI redesign it

Keep `mise serve` running and open this repo in Claude Code: `.mcp.json` registers the MCP
server (`mise mcp`, stdio), and `/redesign-room` runs the design workflow. It writes a brief and
a style card, sources real products, makes two or three layouts, checks and renders them, and
presents a shopping list with prices and links. For Claude Desktop, add the same `mcpServers`
entry to its config; `mise mcp --http --port 8766` serves Streamable HTTP instead.

The agent (header `X-Actor: agent`) can write only to layouts it creates. It never moves
locked objects or fixtures, and only you can promote its changes into `main`.

## Pictures of a layout

```bash
mise scene-splat my-home --variant V --out layout.ply   # the empty home with that layout's objects
python scripts/colab/run_learned_recon.py views --frames VIEWS --render layout.ply \
    --cameras VIEWS/cameras.json --width 1280 --depth   # GPU renders from cameras you choose
python scripts/colab/run_learned_recon.py photos --finish DIR --gpu G4,H100
```

The second command renders the splat on a Colab GPU, as the editor draws it. The third
(`photo_finish.py`, Qwen-Image-Edit-2509) turns those renders into photo-like images. It
needs a GPU with 70 GB or more. Each job in `images.json` is `{name, prompt, light, reference}`:
`prompt` names only what that camera sees (the model adds what it is told is in the room),
`light` the light the picture should show (time of day, sources; plain daylight if left out),
and `reference` an optional photo in the folder whose light and mood are carried over, not its
furniture. Treat the result as an impression of the layout; the splat render is the faithful view.

## Scene conventions

- **Units.** Metres, z up, floor at z = 0. An object's canonical frame is centred on x/y with
  its footprint on z = 0, and **its front faces local +y**. `pose.yaw` turns it
  counter-clockwise.
- **Tipping.** `pose.roll` and `pose.pitch` tip an object in 90° steps. `dims` is the object as
  modelled; `extent()` is its size as placed, and every check, snap and render uses the extent.
- **Support.** `support` is `floor`, `wall:<id>`, `ceiling` or another object's id. Things
  resting on an object move with it and keep their height on it.
- **Spaces.** A home has `spaces` (living, kitchen, bedroom...), each with an outline. Every edge
  is a wall unless it borders a space it is open to. Doors join rooms for the walkway check.
- **Finishes.** Each space, or a single wall, has a `finish`: material, colour and an optional
  texture with its real size. Finishes belong to a layout.

## Data and privacy

Everything under `data/` (videos, frames, solves, scenes, floor plans, product caches) is
git-ignored and stays on your machine. Scenes live in `data/scenes` by default (`--data` or
`MISE_DATA`), and scans live in `scans/` next to them (`MISE_SCANS`). Only product photos are
sent to Idol. The walkthrough frames go to your own Colab VMs, which are stopped after each
run.

## Commands

| Command | Does |
| --- | --- |
| `mise demo` / `serve` / `mcp` | demo scenes / backend and editor / MCP server |
| `mise learned-scan VIDEO --scene S [--box B] [--splat]` | video to scene (Stages 1-2, Colab) |
| `mise scan VIDEO --scene S` | CPU-only scan (COLMAP), for checking footage |
| `mise splat-home S` | Stage 2 on its own, after a learned scan |
| `mise shell-render S` | rebuild the empty home after changing finishes |
| `mise scene-splat S [--variant V]` | one splat of a layout, for renders |
| `mise import-product S URL` / `idol-prefetch URL...` | add a product / batch its 3D on Colab |
| `mise check S [--variant V]` / `render S out.png` | layout warnings / plan or eye render |
| `mise normalize` / `package` | bring in a splat made with another tool |
| `mise calibrate`, `join-poses`, `refine-poses`, `splat-merge`, `empty-room`, `scan-objects`, `splat-attach` | the pipeline's parts, one at a time |

## Tests

```bash
python -m pytest -q
```
