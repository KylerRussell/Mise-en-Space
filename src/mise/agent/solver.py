"""Layout solver: the model proposes relations, the solver enforces physics.

Following Holodeck (LLM-written relational constraints satisfied by an
optimizer) and LayoutVLM (VLM-proposed poses optimized jointly with physics
objectives). Hard terms: overlaps, staying inside the room, door swing
zones. Soft terms: the agent's constraints. Simulated annealing over
(x, y, yaw) of the movable objects, starting from their current poses.
The full layout check (including walkway connectivity) runs on the result.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from ..scene import checks
from ..scene import geometry as g
from ..scene.models import Pose, Room, Scene, SceneObject

HARD_W = 50.0

# Functional clearance needed in front of furniture (+local y): chair pull-out, drawers, knee space
ERGONOMIC_FRONT_CLEARANCE: dict[str, float] = {
    "desk": 0.75,
    "dresser": 0.55,
    "wardrobe": 0.65,
    "sofa": 0.45,
    "armchair": 0.45,
    "dining_table": 0.75,
}


class Constraint(BaseModel):
    kind: Literal["against_wall", "near", "far_from", "distance", "facing", "in_front_of", "beside", "parallel",
                  "centered_on_wall", "away_from_window", "at", "rug_under", "aligned_with", "flanking",
                  "front_clearance"]
    obj: str
    target: str | None = Field(None, description="object id, or wall id ('wall:2' / '2') for wall constraints")
    min: float | None = None
    max: float | None = None
    at: tuple[float, float] | None = None
    weight: float = 1.0


class ConstraintReport(BaseModel):
    constraint: Constraint
    cost: float
    satisfied: bool


class SolveResult(BaseModel):
    poses: dict[str, Pose]
    energy: float
    hard_energy: float
    constraints: list[ConstraintReport]
    violations: list[checks.Violation]
    iterations: int


def _wall(room: Room, target: str | None, pt: np.ndarray):
    if target:
        return room.wall(target)
    return g.nearest_wall(pt, room)[0]


def constraint_cost(c: Constraint, objs: dict[str, SceneObject], room: Room) -> float:
    o = objs.get(c.obj)
    if o is None:
        return 0.0
    center = np.array([o.pose.x, o.pose.y])
    right, front = g.local_axes(o.pose.yaw)
    fp = g.object_footprint(o)
    t = objs.get(c.target or "") if c.target and not c.target.startswith("wall") else None

    if c.kind in ("against_wall", "centered_on_wall"):
        back = center - front * o.extent().d / 2
        w = _wall(room, c.target, back)
        n = g.wall_inward_normal(w, room)
        dist = g.point_segment_distance(back, np.array(w.a), np.array(w.b))
        ang = math.acos(float(np.clip(front @ n, -1, 1)))
        cost = dist + ang / (math.pi / 4) * 0.5
        if c.kind == "centered_on_wall":
            along = float((center - np.array(w.a)) @ g.wall_direction(w))
            cost += abs(along - w.length / 2)
        return cost
    if c.kind == "at":
        return float(np.linalg.norm(center - np.array(c.at))) if c.at else 0.0
    if c.kind == "away_from_window":
        worst = 0.0
        for op in room.openings:
            if op.kind == "window":
                depth = c.min if c.min is not None else 0.8
                worst = max(worst, g.penetration_depth(g.opening_zone(op, room, depth), fp))
        return worst
    if c.kind == "front_clearance":
        depth = c.min if c.min is not None else ERGONOMIC_FRONT_CLEARANCE.get(o.category.lower(), 0.65)
        e = o.extent()
        c_zone = center + front * (e.d / 2 + depth / 2)
        hw, hd = e.w * 0.45, depth / 2
        zone = np.array([
            c_zone - right * hw - front * hd,
            c_zone + right * hw - front * hd,
            c_zone + right * hw + front * hd,
            c_zone - right * hw + front * hd,
        ])
        pen = g.outside_amount_multi(zone, room.polygons())
        for other in objs.values():
            if other.id == o.id or other.support == o.id or other.category in checks.FLOOR_IGNORED:
                continue
            # Chairs tucked in front of a desk/table are expected in the desk's front zone
            if o.category.lower() in ("desk", "dining_table", "table") and "chair" in other.category.lower():
                continue
            pen += g.penetration_depth(zone, g.object_footprint(other))
        return pen
    if t is None:
        return 0.0
    tc = np.array([t.pose.x, t.pose.y])
    tfp = g.object_footprint(t)
    gap = g.polygon_distance(fp, tfp)
    if c.kind == "rug_under":
        # Anchor rug (obj) centered laterally with target (sofa/bed), tucked under its front legs (~0.25-0.45 m)
        t_right, t_front = g.local_axes(t.pose.yaw)
        rel = center - tc
        lat = abs(float(rel @ t_right))
        tuck = c.min if c.min is not None else min(0.35, t.extent().d * 0.35)
        want_ahead = t.extent().d / 2 - tuck + o.extent().d / 2
        ahead = float(rel @ t_front)
        par = min(abs(g.wrap_deg(o.pose.yaw - t.pose.yaw)) % 180, 180 - (abs(g.wrap_deg(o.pose.yaw - t.pose.yaw)) % 180)) / 90
        return lat + abs(ahead - want_ahead) + 0.5 * par
    if c.kind == "aligned_with":
        t_right, t_front = g.local_axes(t.pose.yaw)
        rel = center - tc
        back_diff = abs(float(rel @ t_front) - (t.extent().d - o.extent().d) / 2)
        par = min(abs(g.wrap_deg(o.pose.yaw - t.pose.yaw)) % 180, 180 - (abs(g.wrap_deg(o.pose.yaw - t.pose.yaw)) % 180)) / 90
        return back_diff + 0.4 * par
    if c.kind == "flanking":
        t_right, t_front = g.local_axes(t.pose.yaw)
        rel = center - tc
        lat_gap = abs(float(rel @ t_right)) - t.extent().w / 2 - o.extent().w / 2
        lo, hi = c.min if c.min is not None else 0.05, c.max if c.max is not None else 0.35
        front_off = abs(float(rel @ t_front))
        return max(0.0, lo - lat_gap) + max(0.0, lat_gap - hi) + 0.6 * front_off
    if c.kind == "near":
        return max(0.0, gap - (c.max if c.max is not None else 0.5))
    if c.kind == "far_from":
        return max(0.0, (c.min if c.min is not None else 1.0) - gap)
    if c.kind == "distance":
        lo, hi = c.min or 0.0, c.max if c.max is not None else math.inf
        return max(0.0, lo - gap) + max(0.0, gap - hi)
    if c.kind == "facing":
        v = tc - center
        if np.linalg.norm(v) < 1e-6:
            return 0.0
        v /= np.linalg.norm(v)
        return math.acos(float(np.clip(front @ v, -1, 1))) / math.pi
    if c.kind == "parallel":
        d = abs(g.wrap_deg(o.pose.yaw - t.pose.yaw)) % 180
        return min(d, 180 - d) / 90
    if c.kind == "in_front_of":
        t_right, t_front = g.local_axes(t.pose.yaw)
        rel = center - tc
        ahead = float(rel @ t_front) - t.extent().d / 2 - o.extent().d / 2
        lateral = abs(float(rel @ t_right))
        lo, hi = c.min if c.min is not None else 0.3, c.max if c.max is not None else 1.5
        return max(0.0, lo - ahead) + max(0.0, ahead - hi) + 0.5 * max(0.0, lateral - t.extent().w / 2)
    if c.kind == "beside":
        t_right, t_front = g.local_axes(t.pose.yaw)
        rel = center - tc
        offset_front = abs(float(rel @ t_front) - (t.extent().d - o.extent().d) / 2)  # align backs
        side = abs(float(rel @ t_right)) - t.extent().w / 2 - o.extent().w / 2
        hi = c.max if c.max is not None else 0.1
        return max(0.0, side - hi) + max(0.0, -side) + 0.5 * offset_front
    return 0.0


def hard_energy(objs: dict[str, SceneObject], room: Room, rules, movable: set[str],
                regions: dict | None = None) -> float:
    """Collisions, leaving the floor (or the object's space), cutting through walls, door zones."""
    e = 0.0
    items = [o for o in objs.values() if o.category not in checks.FLOOR_IGNORED]
    fps = {o.id: g.object_footprint(o) for o in items}
    for i, a in enumerate(items):
        for b in items[i + 1:]:
            if a.id not in movable and b.id not in movable:
                continue
            if a.support == b.id or b.support == a.id:
                continue
            za, zb = g.z_interval(a), g.z_interval(b)
            if min(za[1], zb[1]) - max(za[0], zb[0]) <= rules.collision_tolerance:
                continue
            d = g.penetration_depth(fps[a.id], fps[b.id])
            if d > 0:
                e += d + 0.05
    for oid in movable:
        o = objs[oid]
        if o.category in checks.FLOOR_IGNORED:
            continue
        region = (regions or {}).get(oid)
        out = g.outside_amount_multi(fps[oid], [region.polygon] if region else room.polygons())
        if out > 0:
            e += out + 0.05
        if len(room.space_list()) > 1:
            cross = max((g.wall_crossing(fps[oid], w) for w in room.walls), default=0.0)
            if cross > 0:
                e += cross + 0.05
        if o.support == "floor":
            for op in room.openings:
                if op.kind != "door":
                    continue
                depth = max(rules.door_clearance, op.width if op.swing == "in" else 0)
                d = g.penetration_depth(g.opening_zone(op, room, depth), fps[oid])
                if d > 0:
                    e += d + 0.05
    return e


def solve_layout(scene: Scene, variant: str, constraints: list[Constraint], movable: list[str] | None = None,
                 iterations: int = 1500, seed: int = 0, repair_iterations: int = 120,
                 space: str | None = None) -> SolveResult:
    """Place the movable objects to satisfy the constraints.

    space: keep every movable object inside this space. Without it, each object stays
    in the space it stands in now (so nothing wanders through a wall into another room).
    """
    rng = np.random.default_rng(seed)
    objs = {o.id: o for o in scene.resolve(variant)}
    for c in constraints:
        if c.obj not in objs:
            raise KeyError(f"constraint refers to unknown object {c.obj!r}")
    if movable is None:
        movable = sorted({c.obj for c in constraints})
    mov = [m for m in movable if m in objs and not objs[m].locked and objs[m].support == "floor"]
    if not mov:
        raise ValueError("no movable floor objects (locked or supported objects stay put)")
    room, rules = scene.room, scene.rules
    fixed = room.space(space) if space else None
    regions = {m: fixed or room.space_at(objs[m].pose.x, objs[m].pose.y) for m in mov}
    boxes = {}
    for m in mov:
        pl = np.asarray(regions[m].polygon if regions[m] else [p for poly in room.polygons() for p in poly], float)
        boxes[m] = (pl.min(0), pl.max(0))
    span = float(max(np.max(hi - lo) for lo, hi in boxes.values()))
    if fixed:  # start objects that are elsewhere at the space's center
        c = np.asarray(fixed.polygon, float).mean(0)
        for m in mov:
            if room.space_at(objs[m].pose.x, objs[m].pose.y) is not fixed:
                objs[m].pose.x, objs[m].pose.y = float(c[0]), float(c[1])

    def energy() -> tuple[float, float]:
        h = hard_energy(objs, room, rules, set(mov), regions)
        s = sum(c.weight * constraint_cost(c, objs, room) for c in constraints)
        return HARD_W * h + s, h

    def wall_proposal(o: SceneObject) -> tuple[float, float, float]:
        region = regions.get(o.id)
        walls = [w for w in room.walls if region is None or w.space in (None, region.id)] or room.walls
        w = walls[rng.integers(len(walls))]
        n = g.wall_inward_normal(w, room)
        half = o.extent().w / 2
        along = rng.uniform(half, max(half, w.length - half))
        p = g.wall_point(w, along) + n * o.extent().d / 2
        return float(p[0]), float(p[1]), g.yaw_facing(n)

    E, H = energy()
    best = (E, H, {m: objs[m].pose.model_copy() for m in mov})
    T0, T1 = 0.5, 0.002
    for it in range(iterations):
        T = T0 * (T1 / T0) ** (it / max(1, iterations - 1))
        sigma = max(0.02, span * 0.25 * (1 - it / iterations))
        m = mov[rng.integers(len(mov))]
        o = objs[m]
        saved = {k: objs[k].pose.model_copy() for k in mov}
        r = rng.random()
        if r < 0.6:
            o.pose.x += rng.normal(0, sigma)
            o.pose.y += rng.normal(0, sigma)
        elif r < 0.8:
            o.pose.yaw = g.wrap_deg(o.pose.yaw + rng.choice([-90, 90, 180, -15, 15]))
        elif r < 0.9 and o.category not in checks.FLOOR_IGNORED:
            o.pose.x, o.pose.y, o.pose.yaw = wall_proposal(o)
        elif r < 0.9:
            o.pose.x += rng.normal(0, sigma * 0.5)
            o.pose.y += rng.normal(0, sigma * 0.5)
        else:  # swap two movable objects
            m2 = mov[rng.integers(len(mov))]
            if m2 != m:
                o2 = objs[m2]
                o.pose.x, o.pose.y, o2.pose.x, o2.pose.y = o2.pose.x, o2.pose.y, o.pose.x, o.pose.y
        for k in (m, *([m2] if r >= 0.9 and m2 != m else [])):
            lo, hi = boxes[k]
            objs[k].pose.x = float(np.clip(objs[k].pose.x, lo[0], hi[0]))
            objs[k].pose.y = float(np.clip(objs[k].pose.y, lo[1], hi[1]))
        E2, H2 = energy()
        if E2 <= E or rng.random() < math.exp(-(E2 - E) / T):
            E, H = E2, H2
            if E < best[0]:
                best = (E, H, {k: objs[k].pose.model_copy() for k in mov})
        else:  # reject: restore (a swap touches two objects)
            for k, p in saved.items():
                objs[k].pose = p
    # restore the best state found
    E, H, poses = best
    for k, p in poses.items():
        objs[k].pose = p

    # Repair: walkway connectivity is too slow for every step, so nudge until it holds.
    def walk_pen() -> float:
        vs = [v for v in checks.check_objects(room, list(objs.values()), rules) if v.kind == "walkway"]
        return 0.3 * len(vs)

    W = walk_pen()
    if W > 0 and repair_iterations:
        Er = E + HARD_W * W
        for _ in range(repair_iterations):
            m = mov[rng.integers(len(mov))]
            saved = objs[m].pose.model_copy()
            objs[m].pose.x += rng.normal(0, 0.08)
            objs[m].pose.y += rng.normal(0, 0.08)
            E2, H2 = energy()
            if H2 > H + 1e-9:  # never trade walkway for a collision
                objs[m].pose = saved
                continue
            W2 = walk_pen()
            if E2 + HARD_W * W2 < Er:
                E, H, W, Er = E2, H2, W2, E2 + HARD_W * W2
                if W == 0:
                    break
            else:
                objs[m].pose = saved
        poses = {k: objs[k].pose.model_copy() for k in mov}
    reports = []
    for c in constraints:
        cost = constraint_cost(c, objs, room)
        reports.append(ConstraintReport(constraint=c, cost=round(cost, 4), satisfied=cost < 0.05))
    vio = checks.check_objects(room, list(objs.values()), rules)
    return SolveResult(poses={k: Pose(x=round(p.x, 4), y=round(p.y, 4), z=p.z, yaw=round(p.yaw, 2)) for k, p in poses.items()},
                       energy=round(E, 4), hard_energy=round(H, 4), constraints=reports, violations=vio, iterations=iterations)
