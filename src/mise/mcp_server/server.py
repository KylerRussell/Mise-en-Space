"""MCP server: a thin, stateless layer over the scene backend.

Eyes (labeled renders), hands (pose edits in a sandboxed variant) and a
referee (layout checks). Every call names its scene and variant; all state
lives in the backend. Every request is sent as ``X-Actor: agent`` so the
backend refuses writes to the main layout and moves of locked objects.

Run:  mise mcp                      (stdio, for Claude Desktop / Claude Code)
      mise mcp --http --port 8766   (Streamable HTTP, if it runs elsewhere)
Backend URL: MISE_BACKEND (default http://127.0.0.1:8765).
"""

from __future__ import annotations

import json
import os
import time
from typing import Annotated, Any, Literal

import httpx
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

INSTRUCTIONS = """\
Tools for redesigning a real, to-scale 3D room. Units are meters, yaw is degrees
counter-clockwise about +z, z is up and the floor is z = 0. An object's front faces
its local +y. Objects are numbered in renders; the label map ties numbers to ids.

Orientation: objects can be tipped in 90° steps (roll about the front axis, pitch about
the width axis) unless upright_required is true. `dims` is the object as modeled; `extent`
is its size as placed. Many things work more than one way up: a cube shelf listed lying
down often stands well on its end. When an object may tip, consider both ways and keep the
one that fits the room and the brief better. Never tip an upright_required object.

A home can have several spaces (living room, kitchen, bedroom...): get_room lists them
with their outline, area, ceiling and objects. Open-plan spaces (e.g. living room and
kitchen) share a floor with no wall; others are behind walls and joined by doors. When the
brief is about one room, pass `space` to list_objects, render_view, check_layout and
solve_layout. Spaces are the user's to define; you can't change them.

Taste is the user's. A model's taste is not a person's, so ask whenever a choice changes how
the room looks or feels (what they like in a reference photo, colors, which product, what to
keep or drop, how full the room is) instead of guessing; ask as many questions as you need.
Fit, clearances and physics are yours to settle. When you have to choose without an answer,
take the conservative option and list it as an assumption when you present. Never stand in a
look-alike for something you can't model (a reference photo's wood blinds are not a slat wall).
If the user says to use your judgment, ask less and list your assumptions.

Rules:
- You can only edit variants. Start with create_variant; the user's own layout ("main")
  is read-only to you. The user promotes your changes from the editor, item by item.
- Locked objects never move. Fixtures (fixture=true: cabinets, counters, appliances, plumbing,
  light fixtures) are part of the home: work around them, never move or remove them.
- After each edit, read the returned violations (numeric, in meters) and fix them.
  Run check_layout before presenting a variant: aim for zero hard violations.
- Use render_view(plan) to see the layout and render_view(eye) to judge it as a person would.
- For new furniture: search the web yourself for products with listed dimensions, then
  import_product(url) and add_object(asset_id). Drop products that fail the size gate.
- For several objects at once, propose relations with solve_layout and let the solver
  resolve collisions and clearances.
- Finishes are part of a layout too: get_finishes shows each space's floor, walls, ceiling and
  trim (material and color, as scanned); set_finish repaints walls, changes a floor, etc. in
  your variant. Renders show the new colors; the user sees the repainted room in the editor.
  Painted block walls stay block when repainted. Suggest colors as #rrggbb, with the paint's
  name in your notes if you found it in a real paint range.
"""

Scene = Annotated[str, Field(description="scene id (see list_scenes)")]
Variant = Annotated[str, Field(description="variant id; 'main' is the user's layout (read-only for you)")]
SpaceId = Annotated[str | None, Field(description="space id from get_room (e.g. 'living', 'bedroom'); omit for the whole home")]


def build_server(client: httpx.Client | None = None, backend: str | None = None) -> MCPServer:
    http = client or httpx.Client(base_url=backend or os.environ.get("MISE_BACKEND", "http://127.0.0.1:8765"),
                                  timeout=120)
    headers = {"X-Actor": "agent"}

    def call(method: str, path: str, **kw) -> Any:
        r = http.request(method, path, headers=headers, **kw)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except (json.JSONDecodeError, AttributeError):
                detail = r.text
            raise ToolError(f"{r.status_code}: {detail}")
        if r.headers.get("content-type", "").startswith("image/"):
            return r
        return r.json()

    mcp = MCPServer(name="mise-en-space", instructions=INSTRUCTIONS, version="0.1.0")

    @mcp.tool()
    def list_scenes() -> list[dict]:
        """List scenes in the backend."""
        return call("GET", "/api/scenes")

    @mcp.tool()
    def get_room(scene: Scene, variant: Variant = "main") -> dict:
        """The home: spaces (id, name, kind, outline, area, free area, ceiling, open_to, objects), walls (with
        inward normals and the space they bound), doors, windows, total and free floor area, and layout rules."""
        return call("GET", f"/api/scenes/{scene}/room", params={"variant": variant})

    @mcp.tool()
    def list_variants(scene: Scene) -> list[dict]:
        """List layouts: 'main' plus named variants."""
        return call("GET", f"/api/scenes/{scene}/variants")

    @mcp.tool()
    def list_objects(scene: Scene, variant: Variant = "main", include_hidden: bool = False,
                     space: SpaceId = None) -> list[dict]:
        """Every object in a variant (or one space): render label, space, dims as modeled, extent as placed
        (after tipping), pose, support, lock flag, whether it must stay upright, and product info."""
        params: dict[str, Any] = {"include_hidden": include_hidden}
        if space:
            params["space"] = space
        objs = call("GET", f"/api/scenes/{scene}/variants/{variant}/objects", params=params)
        keep = ("label", "id", "name", "category", "space", "dims", "extent", "pose", "support", "locked", "upright_required",
                "source", "hidden", "warnings", "anisotropy")
        out = []
        for o in objs:
            row = {k: o.get(k) for k in keep}
            if o.get("product"):
                p = o["product"]
                row["product"] = {k: p.get(k) for k in ("title", "retailer", "price", "currency", "url")}
            out.append(row)
        return out

    @mcp.tool(structured_output=False)
    def render_view(scene: Scene, variant: Variant = "main",
                    view: Literal["plan", "eye", "object"] = "plan",
                    object_id: str | None = None,
                    eye: Annotated[list[float] | None, Field(description="[x, y, z] camera position for view='eye'")] = None,
                    target: Annotated[list[float] | None, Field(description="[x, y, z] look-at point for view='eye'")] = None,
                    space: SpaceId = None,
                    fixtures: Annotated[bool, Field(description="False shows the blank slate: no built-ins")] = True,
                    style: Annotated[Literal["box", "3d"], Field(description="'box' for fast schematic layout, '3d' for real PBR finishes, furniture and day/evening lighting")] = "box",
                    light: Annotated[Literal["day", "evening", "night", "bright"] | None, Field(description="lighting mood override for style='3d'")] = None) -> list:
        """Render a plan, eye-level or object close-up view with numbered labels. Returns the image and a label map.
        Use style='3d' to inspect real materials, silhouettes, window treatments and lamp lighting; use style='box' for
        fast spatial checks. With `space`, the plan zooms to that space and the default eye view stands in its doorway."""
        params: dict[str, Any] = {"view": view, "style": style}
        if not fixtures:
            params["fixtures"] = "false"
        if space:
            params["space"] = space
        if light:
            params["light"] = light
        if object_id:
            params["object_id"] = object_id
        if eye:
            params["eye"] = ",".join(map(str, eye))
        if target:
            params["target"] = ",".join(map(str, target))
        r = call("GET", f"/api/scenes/{scene}/variants/{variant}/render", params=params)
        labels = json.loads(r.headers.get("X-Label-Map", "{}"))
        return [Image(data=r.content, format="png"),
                "label map (number -> object id): " + json.dumps(labels)]

    @mcp.tool()
    def check_layout(scene: Scene, variant: Variant, space: SpaceId = None) -> dict:
        """Collisions, walkway clearance (through doors between rooms), blocked doors and windows, objects outside
        the floor or cutting through walls, ceiling height per space. Distances in meters."""
        return call("GET", f"/api/scenes/{scene}/variants/{variant}/check", params={"space": space} if space else None)

    @mcp.tool()
    def get_finishes(scene: Scene, variant: Variant = "main") -> dict:
        """Each space's floor, walls, ceiling and trim in this layout: material (paint, wood, tile, carpet, block,
        popcorn...), color (#rrggbb), pattern (plank direction, plank/tile/course size), single walls that differ
        (wall_overrides: painted block, an accent wall) and which parts this variant changed."""
        return call("GET", f"/api/scenes/{scene}/variants/{variant}/finishes")

    @mcp.tool()
    def set_finish(scene: Scene, variant: Variant, space: Annotated[str, Field(description="space id from get_room")],
                   part: Annotated[str, Field(description=(
                       "floor, walls (every wall of the space, block and accent walls included), ceiling, trim "
                       "(baseboards and casings) or wall:<wall id> for one wall (an accent wall)"))] = "walls",
                   color: Annotated[str | None, Field(description="#rrggbb")] = None,
                   kind: Annotated[Literal["paint", "wood", "slats", "tile", "carpet", "block", "popcorn", "stone", "other"] | None,
                                   Field(description="a new material; omit to keep it")] = None,
                   direction_deg: Annotated[float | None, Field(description="planks/rows run this way (deg from +x)")] = None,
                   module_m: Annotated[float | None, Field(description="plank width or tile size, m")] = None) -> dict:
        """Repaint walls, change a floor, ceiling or trim in your variant. Fields you omit stay as they are.
        A new material with a pattern gets one made for it in your color. The editor updates live."""
        return call("POST", f"/api/scenes/{scene}/variants/{variant}/finishes",
                    json={"space": space, "part": part, "color": color, "kind": kind,
                          "direction_deg": direction_deg, "module_m": module_m})

    @mcp.tool()
    def set_lighting(scene: Scene, variant: Variant,
                     preset: Literal["day", "evening", "night", "bright"] | None = None,
                     sun_azimuth_deg: float | None = None,
                     sun_elevation_deg: float | None = None,
                     lamp_dimmer: Annotated[float | None, Field(description="0..2 multiplier on lamp brightness")] = None) -> dict:
        """Set the room's lighting mood (day, evening, night, bright) and lamp brightness in a variant."""
        body = {k: v for k, v in dict(preset=preset, sun_azimuth_deg=sun_azimuth_deg,
                                      sun_elevation_deg=sun_elevation_deg, lamp_dimmer=lamp_dimmer).items() if v is not None}
        return call("POST", f"/api/scenes/{scene}/variants/{variant}/lighting", json=body)

    @mcp.tool()
    def add_light_fixture(
        scene: Scene,
        variant: Variant,
        kind: Literal["ceiling_light", "recessed_light", "pendant", "sconce", "floor_lamp", "table_lamp"] = "floor_lamp",
        name: str | None = None,
        x: float | None = None,
        y: float | None = None,
        wall: Annotated[str | None, Field(description="wall id for wall sconces (e.g. room_1.7)")] = None,
        along: Annotated[float | None, Field(description="distance along the wall (m) for sconces")] = None,
        height_m: Annotated[float | None, Field(description="mounting height (m) for sconces, default 1.65")] = None,
        support: Annotated[str | None, Field(description="floor, ceiling, wall:<id>, or object id (e.g. desk/sideboard)")] = None,
        intensity_lm: float | None = None,
        color_temp_k: int | None = None,
        aim: Literal["omni", "down", "up", "up_down", "forward"] | None = None,
        beam_deg: float | None = None,
        fixture: Annotated[bool | None, Field(description="True for real built-in fixtures, False for proposed additions")] = None,
    ) -> dict:
        """Place a physical light source (ceiling light, recessed downlight, pendant, wall sconce, floor or table lamp) that illuminates the room in real time and in Cycles."""
        body = {k: v for k, v in dict(
            kind=kind, name=name, x=x, y=y, wall=wall, along=along, height_m=height_m,
            support=support, intensity_lm=intensity_lm, color_temp_k=color_temp_k,
            aim=aim, beam_deg=beam_deg, fixture=fixture,
        ).items() if v is not None}
        return call("POST", f"/api/scenes/{scene}/variants/{variant}/lights", json=body)

    @mcp.tool()
    def set_object_light(
        scene: Scene,
        variant: Variant,
        object_id: str,
        enabled: bool | None = None,
        intensity_lm: float | None = None,
        color_temp_k: int | None = None,
        aim: Literal["omni", "down", "up", "up_down", "forward"] | None = None,
        beam_deg: float | None = None,
    ) -> dict:
        """Turn on/off, dim, re-Kelvin, or re-aim any real or proposed light fixture (including overriding an existing main ceiling light in a variant)."""
        lt = {k: v for k, v in dict(enabled=enabled, intensity_lm=intensity_lm, color_temp_k=color_temp_k,
                                    aim=aim, beam_deg=beam_deg).items() if v is not None}
        return call("PATCH", f"/api/scenes/{scene}/variants/{variant}/objects/{object_id}", json={"fields": {"light": lt}})

    @mcp.tool()
    def set_window_treatment(scene: Scene, variant: Variant, opening_id: str,
                             kind: Literal["none", "blinds", "curtains", "roman_shade"] = "blinds",
                             color: Annotated[str | None, Field(description="#rrggbb")] = None,
                             material: Literal["wood", "fabric", "metal"] = "wood",
                             openness: Annotated[float, Field(description="0 = closed, 1 = open")] = 0.5) -> dict:
        """Add or update real blinds, curtains or shades on a window opening in a variant (never substitute a slat wall for blinds)."""
        body = {k: v for k, v in dict(kind=kind, color=color, material=material, openness=openness).items() if v is not None}
        return call("POST", f"/api/scenes/{scene}/variants/{variant}/openings/{opening_id}/treatment", json=body)

    @mcp.tool()
    def create_variant(scene: Scene, name: str, base: Variant = "main", notes: str = "") -> dict:
        """Copy a layout into a new variant you can edit. You never edit 'main' directly."""
        return call("POST", f"/api/scenes/{scene}/variants", json={"name": name, "base": base, "notes": notes})

    @mcp.tool()
    def move_object(scene: Scene, variant: Variant, object_id: str,
                    x: float | None = None, y: float | None = None, yaw: float | None = None,
                    roll: Annotated[float | None, Field(description=(
                        "tip about the object's front axis in 90° steps (0, 90, 180, 270): 90 stands a wide, "
                        "low shelf on its end. Refused for upright_required objects"))] = None,
                    pitch: Annotated[float | None, Field(description="tip about the width axis in 90° steps")] = None,
                    snap: Annotated[bool, Field(description="snap yaw to 15° and backs to nearby walls")] = True,
                    support: Annotated[str | None, Field(description=(
                        "what it rests on: 'floor', another object's id (a lamp on a sideboard) or 'wall:<id>'; "
                        "omit to keep it on what it stands on now"))] = None) -> dict:
        """Set x, y, yaw (deg) and optionally tip it (roll/pitch). Keeps the object on its support unless
        `support` names a new one. Returns the new pose and violations this move caused."""
        return call("POST", f"/api/scenes/{scene}/variants/{variant}/objects/{object_id}/move",
                    json={"x": x, "y": y, "yaw": yaw, "roll": roll, "pitch": pitch, "snap": snap, "support": support})

    @mcp.tool()
    def place_relative(scene: Scene, variant: Variant, object_id: str,
                       relation: Literal["against_wall", "facing", "in_front_of", "behind", "left_of", "right_of", "on_top_of", "center"],
                       target: Annotated[str | None, Field(description="wall id for against_wall (e.g. '2'), else an object id")] = None,
                       distance: Annotated[float, Field(description="gap in meters")] = 0.0,
                       along: Annotated[float | None, Field(description="against_wall: meters from the wall's start")] = None,
                       face_target: bool = False,
                       apply: bool = True) -> dict:
        """Place by relation: "against wall 2", "facing bed_1", "0.1 m left of bed_1". Returns the resolved pose (and applies it)."""
        return call("POST", f"/api/scenes/{scene}/variants/{variant}/objects/{object_id}/place",
                    params={"apply": apply},
                    json={"relation": relation, "target": target, "distance": distance, "along": along,
                          "face_target": face_target})

    @mcp.tool()
    def hide_object(scene: Scene, variant: Variant, object_id: str) -> dict:
        """Remove an existing item from a variant (restorable with show_object)."""
        return call("POST", f"/api/scenes/{scene}/variants/{variant}/objects/{object_id}/hide")

    @mcp.tool()
    def show_object(scene: Scene, variant: Variant, object_id: str) -> dict:
        """Restore an item hidden in a variant."""
        return call("POST", f"/api/scenes/{scene}/variants/{variant}/objects/{object_id}/show")

    @mcp.tool()
    def search_products(query: str, max_width: float | None = None, max_depth: float | None = None,
                        max_height: float | None = None, max_price: float | None = None) -> dict:
        """Retailer search filtered by footprint and budget. Only retailer APIs that are configured are searched;
        otherwise use your own web search, then import_product on a product URL."""
        from ..products.search import search
        return search(query, max_width, max_depth, max_height, max_price)

    @mcp.tool()
    def import_product(scene: Scene, url: str,
                       category: Annotated[str, Field(description="e.g. sofa, armchair, desk, lamp, rug, bookshelf")] = "furniture",
                       name: str | None = None,
                       dims: Annotated[str | None, Field(description="dimension string if the page lacks one, e.g. '84\"W x 38\"D x 34\"H'")] = None,
                       image_urls: list[str] | None = None,
                       image_type: Literal["real", "synthetic", "auto"] = "auto",
                       mesh: Annotated[bool, Field(description="prefer relightable PBR .glb mesh (flat GLB for rugs, mesh gen if supported)")] = False,
                       upright_only: Annotated[bool | None, Field(description=(
                           "true if it only works one way up, false if it may stand on any side; "
                           "omit to use the category default (sofas, beds, lamps... are upright-only)"))] = None,
                       wait_seconds: Annotated[int, Field(description="how long to wait for the job (0 = return the job id)")] = 240) -> dict:
        """Turn a product URL into a 3D asset sized to its listed dimensions (async job).
        Automatically uses an embedded retailer AR .glb if available on the page.
        Returns asset id, dims, anisotropy and warnings. status 'fallback_box' means generation failed the size gate."""
        job = call("POST", f"/api/scenes/{scene}/imports",
                   json={"url": url, "category": category, "name": name, "dims": dims, "image_urls": image_urls,
                         "image_type": image_type, "mesh": mesh, "upright_only": upright_only})
        deadline = time.time() + max(0, wait_seconds)
        while job["status"] in ("queued", "running") and time.time() < deadline:
            time.sleep(1.0)
            job = call("GET", f"/api/jobs/{job['id']}")
        return job

    @mcp.tool()
    def get_job(job_id: str) -> dict:
        """Status of an import job."""
        return call("GET", f"/api/jobs/{job_id}")

    @mcp.tool()
    def add_object(scene: Scene, variant: Variant, asset_id: str,
                   x: float | None = None, y: float | None = None, yaw: float = 0.0,
                   relation: Literal["against_wall", "facing", "in_front_of", "behind", "left_of", "right_of", "on_top_of", "center"] | None = None,
                   target: str | None = None, distance: float = 0.0, along: float | None = None) -> dict:
        """Place an imported asset by pose (x, y, yaw) or by relation. Returns the object id and violations caused."""
        body: dict[str, Any] = {"asset_id": asset_id}
        if relation:
            body["relation"] = {"relation": relation, "target": target, "distance": distance, "along": along}
        elif x is not None and y is not None:
            body["pose"] = {"x": x, "y": y, "yaw": yaw}
        else:
            raise ToolError("give x and y, or a relation")
        return call("POST", f"/api/scenes/{scene}/variants/{variant}/objects", json=body)

    @mcp.tool()
    def solve_layout(scene: Scene, variant: Variant,
                     constraints: Annotated[list[dict], Field(description=(
                         "relational constraints, each {kind, obj, target?, min?, max?, at?, weight?}; kinds: against_wall, "
                         "centered_on_wall, near, far_from, distance, facing, in_front_of, beside, parallel, "
                         "away_from_window, at"))],
                     movable: list[str] | None = None, iterations: int = 1500, seed: int = 0,
                     space: Annotated[str | None, Field(description=(
                         "keep the movable objects inside this space (use it to furnish a room with newly added "
                         "objects). Without it each object stays in the space it is in now"))] = None) -> dict:
        """Resolve poses for several objects from relations plus physics (no overlaps, inside the room,
        no cutting through walls, door swings and walkways clear). Applies the result to the variant."""
        res = call("POST", f"/api/scenes/{scene}/variants/{variant}/solve",
                   json={"constraints": constraints, "movable": movable, "iterations": iterations, "seed": seed,
                         "space": space})
        res["constraints"] = [{"kind": c["constraint"]["kind"], "obj": c["constraint"]["obj"],
                               "target": c["constraint"].get("target"), "cost": c["cost"], "satisfied": c["satisfied"]}
                              for c in res["constraints"]]
        return res

    @mcp.tool()
    def diff_variants(scene: Scene, a: Variant, b: Variant) -> dict:
        """Change list from layout a to layout b: moves, adds, removals, finish changes (paint, floors) and the cost delta."""
        return call("GET", f"/api/scenes/{scene}/diff", params={"a": a, "b": b})

    @mcp.tool()
    def shopping_list(scene: Scene, variant: Variant) -> dict:
        """Items to buy for a variant: item, retailer, price, listed W x D x H, link, date checked, and the total."""
        return call("GET", f"/api/scenes/{scene}/variants/{variant}/shopping")

    @mcp.tool()
    def undo(scene: Scene, variant: Variant) -> dict:
        """Undo your last change in a variant."""
        return call("POST", f"/api/scenes/{scene}/variants/{variant}/undo")

    return mcp


def main(http: bool = False, host: str = "127.0.0.1", port: int = 8766) -> None:
    server = build_server()
    if http:
        server.run("streamable-http", host=host, port=port)
    else:
        server.run("stdio")
