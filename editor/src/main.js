import { api, connect } from "./api.js";
import { Viewport } from "./viewport.js";
import { snapYaw } from "./geometry.js";

const $ = (s) => document.querySelector(s);
const params = new URLSearchParams(location.search);
const CAPTURE = params.get("capture") === "1";
if (CAPTURE) document.body.classList.add("capture");
const state = {
  scene: null,
  variant: params.get("variant") || "main",
  objects: [],
  room: null,
  variants: [],
  selected: null,
  space: params.get("space") || null,
  fixtures: params.get("fixtures") !== "0",
  shell: params.get("shell") === "splat" ? "splat" : "pbr",
  render: params.get("pathtrace") === "1" ? "pathtrace" : "raster",
  lightOverride: params.get("light") || null,
};
// what the viewport and the list show: on the empty-home view, built-ins (fixture objects) are hidden;
// when focused on a single space, hide objects from other closed rooms (click "whole home" to show all).
const visible = () => state.objects.filter((o) => (state.fixtures || !o.fixture) && (!state.space || o.space === state.space));
const SPACE_KINDS = ["living", "kitchen", "dining", "bedroom", "bathroom", "office", "hallway", "entry", "closet", "laundry", "storage", "balcony", "other"];

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function toast(msg, kind = "info") {
  const t = $("#toast");
  t.textContent = msg;
  t.className = `toast ${kind}`;
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.hidden = true), 3500);
}

async function guarded(fn) {
  try { return await fn(); } catch (e) { toast(e.message, "error"); }
}

const vp = new Viewport($("#viewport"), {
  fileUrl: api.fileUrl,
  capture: CAPTURE,
  onFloorPick: ({ x, y, axis }) => splitAt(axis, Math.round((axis === "x" ? x : y) * 20) / 20),
  onSelect: (id) => select(id),
  onPathTraceStatus: ({ active, building, samples, maxSamples, done }) => {
    const b = $("#pt-badge");
    if (!b || CAPTURE) return;
    b.hidden = !active;
    b.classList.toggle("done", !!done);
    if (building) b.textContent = "Path-Trace · Building BVH…";
    else if (done) b.textContent = `Path-Traced · ${samples} spp`;
    else b.textContent = `Path-Tracing · ${samples} / ${maxSamples} spp`;
  },
  onMoveEnd: (id, { x, y }) => guarded(async () => {
    const r = await api.move(state.scene, state.variant, id, { x, y, snap: true });
    if (r.notes?.length) toast(r.notes.join("; "));
    if (r.violations_caused?.length) toast(r.violations_caused[0].message, "warn");
    await refresh();
  }),
});

// ---- loading ----------------------------------------------------------------
async function loadScenes() {
  const scenes = await api.scenes();
  const sel = $("#scene-select");
  sel.innerHTML = scenes.map((s) => `<option value="${esc(s.id)}">${esc(s.name)}</option>`).join("");
  if (!scenes.length) {
    toast("No scenes yet. Run `mise demo` to create one.", "warn");
    return;
  }
  const want = params.get("scene");
  state.scene = scenes.some((s) => s.id === want) ? want : scenes[0].id;
  sel.value = state.scene;
  await openScene();
}

let disconnect = null;
async function openScene() {
  disconnect?.();
  disconnect = connect(state.scene, onEvent);
  await loadVariants();
  await refresh({ room: true });
}

async function loadVariants() {
  state.variants = await api.variants(state.scene);
  if (!state.variants.some((v) => v.id === state.variant)) state.variant = "main";
  $("#variant-select").innerHTML = state.variants
    .map((v) => `<option value="${esc(v.id)}">${esc(v.name)}${v.created_by === "agent" ? " · AI" : ""}</option>`).join("");
  $("#variant-select").value = state.variant;
}

async function refresh({ room = false } = {}) {
  const s = state.scene, v = state.variant;
  const [objects, check, library, ops] = await Promise.all([api.objects(s, v), api.check(s, v), api.library(s), api.ops(s, v)]);
  if (room || !state.room) {
    state.room = await api.room(s, v);
    vp.shellMode = state.shell;
    vp.setRoom(s, state.room);
    if (state.lightOverride) vp.applyLighting({ preset: state.lightOverride });
    syncLightUI(state.lightOverride || state.room.lighting?.preset || "day");
    syncShellUI();
    await renderFinishes();
    renderOpenings();
  }
  state.objects = objects;
  vp.setObjects(visible());
  renderSpaces();
  renderLights();
  renderObjectList();
  renderWarnings(check);
  renderLibrary(library);
  renderHistory(ops);
  await renderProposal();
  if (state.selected && !objects.some((o) => o.id === state.selected)) select(null);
  else renderSelection();
}

// ---- live updates ------------------------------------------------------------
let pending = null;
function onEvent(evt) {
  if (evt.type === "op" && evt.op?.kind === "create_variant") loadVariants();
  const roomChanged = ["room", "finish", "lighting", "treatment", "promote"].includes(evt.op?.kind);
  // Coalesce bursts (the AI can make many edits quickly).
  clearTimeout(pending);
  pending = setTimeout(() => {
    if (!vp.drag) refresh({ room: roomChanged });
    if (evt.op && evt.op.actor === "agent" && evt.op.variant === state.variant) toast(`AI: ${evt.op.kind} ${evt.op.object_id ?? ""}`);
  }, 120);
}

// ---- lighting & shell toggles -------------------------------------------------
function syncLightUI(preset) {
  for (const b of document.querySelectorAll("#light-seg button")) b.classList.toggle("on", b.dataset.light === preset);
}
function syncShellUI() {
  const hasSplat = !!state.room?.splat;
  for (const b of document.querySelectorAll("#shell-seg button")) {
    b.classList.toggle("on", b.dataset.shell === state.shell);
    if (b.dataset.shell === "splat") b.disabled = !hasSplat;
  }
}
for (const b of document.querySelectorAll("#light-seg button")) {
  b.onclick = () => guarded(async () => {
    const preset = b.dataset.light;
    state.lightOverride = null;
    syncLightUI(preset);
    vp.applyLighting({ preset });
    if (state.scene) await api.setLighting(state.scene, state.variant, { preset });
    await refresh();
  });
}
function syncRenderUI() {
  for (const b of document.querySelectorAll("#render-seg button")) b.classList.toggle("on", b.dataset.render === state.render);
}
for (const b of document.querySelectorAll("#render-seg button")) {
  b.onclick = () => {
    state.render = b.dataset.render;
    syncRenderUI();
    vp.setRenderMode(state.render);
    if (state.render === "pathtrace") {
      state.shell = "pbr";
      syncShellUI();
      toast("Progressive GPU path-tracing active (pauses automatically when moving)");
    }
  };
}
for (const b of document.querySelectorAll("#shell-seg button")) {
  b.onclick = () => {
    state.shell = b.dataset.shell;
    if (state.shell === "splat" && state.render === "pathtrace") {
      state.render = "raster";
      syncRenderUI();
    }
    syncShellUI();
    vp.setShellMode(state.shell);
  };
}

// ---- openings & window treatments ---------------------------------------------
const TREATMENT_KINDS = ["none", "blinds", "curtains", "roman_shade"];
function renderOpenings() {
  const box = $("#opening-list");
  if (!box) return;
  const wins = (state.room?.openings || []).filter((o) => o.kind === "window");
  if (!wins.length) {
    box.innerHTML = '<div class="muted">No windows detected yet.</div>';
    return;
  }
  box.innerHTML = wins.map((op) => {
    const tr = op.treatment || { kind: "none", color: "#6d482d" };
    const opts = TREATMENT_KINDS.map((k) => `<option value="${k}" ${k === (tr.kind || "none") ? "selected" : ""}>${k.replace("_", " ")}</option>`).join("");
    return `<div class="row opening-row" data-opening="${esc(op.id)}">
      <span class="grow">${esc(op.id)} <span class="dim">${op.width.toFixed(2)} m</span></span>
      <select class="tr-kind">${opts}</select>
      <input class="tr-color finish-color" type="color" value="${esc(tr.color || "#6d482d")}" title="Treatment color" />
    </div>`;
  }).join("");
  for (const row of box.querySelectorAll(".opening-row")) {
    const send = (body) => guarded(async () => {
      await api.setTreatment(state.scene, state.variant, row.dataset.opening, body);
      toast(`${row.dataset.opening} treatment updated`);
      await refresh({ room: true });
    });
    row.querySelector(".tr-kind").onchange = (e) => send({
      kind: e.target.value,
      material: e.target.value === "blinds" ? "wood" : "fabric",
      color: row.querySelector(".tr-color").value,
    });
    row.querySelector(".tr-color").onchange = (e) => send({ color: e.target.value });
  }
}

// ---- finishes: paint, floors, ceilings, trim (per layout) ----------------------
const FINISH_PARTS = [["floor", "Floor"], ["walls", "Walls"], ["ceiling", "Ceiling"], ["trim", "Trim"]];
async function renderFinishes() {
  const box = $("#finish-list");
  if (!box) return;
  let f;
  try { f = await api.finishes(state.scene, state.variant); } catch { box.innerHTML = ""; return; }
  const spaces = f.spaces.filter((sp) => !state.space || sp.space === state.space);
  box.innerHTML = spaces.map((sp) => `
    <div class="finish-space"><div class="dim">${esc(sp.name)}</div>
    ${FINISH_PARTS.map(([part, label]) => {
      const sf = sp[part] || {};
      const changed = sp.changed.includes(part) ? `<span class="pill" title="changed in this layout">new</span>` : "";
      const kinds = f.kinds.map((k) => `<option ${k === (sf.kind || "") ? "selected" : ""}>${k}</option>`).join("");
      return `<div class="row finish-row" data-space="${esc(sp.space)}" data-part="${part}">
        <span class="grow">${label} ${changed}</span>
        <select class="finish-kind" title="material"><option value="">—</option>${kinds}</select>
        <input class="finish-color" type="color" value="${esc(sf.color || "#cccccc")}" title="color" /></div>`;
    }).join("")}
    ${Object.keys(sp.wall_overrides).length ? `<div class="muted">${Object.entries(sp.wall_overrides).map(([w, s]) => `wall ${esc(w)}: ${esc(s.kind || "")}`).join(" · ")}</div>` : ""}
    </div>`).join("");
  for (const row of box.querySelectorAll(".finish-row")) {
    const send = (body) => guarded(async () => {
      await api.setFinish(state.scene, state.variant, { space: row.dataset.space, part: row.dataset.part, ...body });
      toast(`${row.dataset.part} updated`);
      await refresh({ room: true });
    });
    row.querySelector(".finish-color").onchange = (e) => send({ color: e.target.value });
    row.querySelector(".finish-kind").onchange = (e) => e.target.value && send({ kind: e.target.value });
  }
}

// ---- panels ------------------------------------------------------------------
const spaceName = (id) => state.room?.spaces?.find((s) => s.id === id)?.name ?? "outside any space";

function renderSpaces() {
  const spaces = state.room?.spaces || [];
  if (state.space && !spaces.some((s) => s.id === state.space)) state.space = null;
  $("#space-list").innerHTML = spaces.map((sp) => `
    <li data-space="${esc(sp.id)}" class="${sp.id === state.space ? "sel" : ""}">
      <span class="grow">${esc(sp.name)} <span class="dim">${esc(sp.kind)} · ${sp.area_m2.toFixed(1)} m² · ${sp.objects.length} items</span></span>
      ${sp.open_with.length ? `<span class="pill" title="open to ${esc(sp.open_with.map(spaceName).join(", "))}">open</span>` : ""}
    </li>`).join("");
  for (const li of $("#space-list").children) li.onclick = () => selectSpace(li.dataset.space === state.space ? null : li.dataset.space);
  const sp = spaces.find((s) => s.id === state.space);
  $("#space-edit").hidden = !sp;
  syncOutlineEdit(sp);
  if (!sp) return;
  $("#space-name").value = sp.name;
  $("#space-kind").innerHTML = SPACE_KINDS.map((k) => `<option ${k === sp.kind ? "selected" : ""}>${k}</option>`).join("");
  $("#space-ceiling").value = sp.ceiling_height ?? "";
  $("#space-ceiling").placeholder = `${state.room.ceiling_height}`;
  $("#space-merge-with").innerHTML = spaces.filter((s) => s.id !== sp.id).map((s) => `<option value="${esc(s.id)}">${esc(s.name)}</option>`).join("");
  const editable = state.variant === "main";
  for (const el of $("#space-edit").querySelectorAll("input, select, button")) el.disabled = !editable;
  if (spaces.length < 2) $("#space-merge").disabled = $("#space-delete").disabled = $("#space-merge-with").disabled = true;
  $("#space-hint").textContent = editable ? "" : "Spaces are edited in the main layout.";
}

function syncOutlineEdit(sp) {
  const on = !!sp && $("#space-outline").checked && state.variant === "main";
  vp.editOutline(on ? sp : null, (polygon) => roomEdit(() => api.updateSpace(state.scene, sp.id, { polygon }), `${sp.name}: outline updated`));
}

$("#space-outline").onchange = (e) => {
  if (e.target.checked) setView("plan");
  syncOutlineEdit(state.room?.spaces?.find((s) => s.id === state.space));
};

function selectSpace(id) {
  state.space = id;
  vp.focusSpace(state.room.spaces.find((s) => s.id === id) || null);
  vp.setObjects(visible());
  renderSpaces();
  renderLights();
  renderObjectList();
  renderFinishes();
}

async function roomEdit(fn, msg) {
  await guarded(async () => {
    const r = await fn();
    if (msg) toast(msg);
    const hard = (r?.violations || []).filter((v) => v.severity === "hard");
    if (hard.length) toast(hard[0].message, "warn");
    await refresh({ room: true });
    return r;
  });
}

function splitAt(axis, at) {
  const sp = state.room.spaces.find((s) => s.id === state.space);
  if (!sp) return;
  const name = prompt(`Name for the new part of ${sp.name} (${axis === "x" ? "right of" : "above"} ${axis} = ${at.toFixed(2)} m)`, "Dining area");
  if (!name) return;
  const kind = SPACE_KINDS.find((k) => name.toLowerCase().includes(k.slice(0, 4))) || "other";
  roomEdit(async () => {
    const r = await api.splitSpace(state.scene, sp.id, { axis, at, new_name: name, new_kind: kind });
    state.space = r.space_id;
    return r;
  }, `Split ${sp.name}: ${name} is a zone of the same open floor`);
}

$("#space-all").onclick = () => selectSpace(null);
$("#space-save").onclick = () => roomEdit(() => api.updateSpace(state.scene, state.space, {
  name: $("#space-name").value.trim() || undefined, kind: $("#space-kind").value,
  ceiling_height: $("#space-ceiling").value ? +$("#space-ceiling").value : null,
}), "Saved");
for (const axis of ["x", "y"]) {
  $(`#space-split-${axis}`).onclick = () => {
    setView("plan");
    vp.startPick(axis);
    $("#space-hint").textContent = `Click the plan where the ${axis === "x" ? "vertical" : "horizontal"} zone line goes (Esc cancels).`;
  };
}
$("#space-merge").onclick = () => {
  const other = $("#space-merge-with").value;
  if (!other) return;
  roomEdit(() => api.mergeSpace(state.scene, state.space, other), `Merged ${spaceName(other)} into ${spaceName(state.space)}`);
};
$("#space-delete").onclick = () => {
  if (!confirm(`Delete the space ${spaceName(state.space)}? Its floor leaves the model (undo restores it).`)) return;
  const id = state.space;
  state.space = null;
  roomEdit(() => api.deleteSpace(state.scene, id), "Space deleted");
};

function renderLights() {
  const ul = $("#light-list");
  if (!ul) return;
  const lights = visible().filter((o) => o.effective_light && (!state.space || o.space === state.space));
  if (!lights.length) {
    ul.innerHTML = '<li class="muted">No light fixtures yet — add ceiling, sconce, or lamp below.</li>';
    return;
  }
  ul.innerHTML = lights.map((o) => {
    const lt = o.effective_light;
    const on = !!lt.enabled;
    const tag = o.fixture
      ? '<span class="pill fixture" title="Real built-in fixture">real</span>'
      : '<span class="pill add" title="Proposed / added light">proposed</span>';
    const mountTag = lt.mount ? `${lt.mount}` : "";
    return `<li data-id="${esc(o.id)}" class="${o.id === state.selected ? "sel" : ""}">
      <input type="checkbox" class="light-toggle" data-id="${esc(o.id)}" ${on ? "checked" : ""} title="Switch light on/off in this layout" />
      <span class="light-dot ${on ? "on" : ""}"></span>
      <span class="grow">${esc(o.name)} <span class="dim">${mountTag} · ${Math.round(lt.color_temp_k || 2700)}K · ${Math.round(lt.intensity_lm || 450)}lm</span></span>
      ${tag}
    </li>`;
  }).join("");
  for (const li of ul.querySelectorAll("li[data-id]")) {
    li.onclick = (e) => {
      if (e.target.matches("input")) return;
      select(li.dataset.id);
      vp.focus(li.dataset.id);
    };
  }
  for (const cb of ul.querySelectorAll("input.light-toggle")) {
    cb.onchange = () => guarded(async () => {
      const o = state.objects.find((x) => x.id === cb.dataset.id);
      if (!o || !o.effective_light) return;
      const nextLight = { ...o.effective_light, enabled: cb.checked };
      await api.update(state.scene, state.variant, o.id, { light: nextLight });
      toast(`${o.name} ${cb.checked ? "on" : "off"}`);
      await refresh();
    });
  }
}

function _pickSconceWall() {
  const walls = (state.room?.walls || []).filter((w) => !state.space || w.space === state.space);
  if (!walls.length) return null;
  const sp = (state.room?.spaces || []).find((s) => s.id === (state.space || walls[0].space));
  const overrides = Object.keys(sp?.finish?.wall_overrides || {});
  const accent = walls.find((w) => overrides.includes(w.id));
  if (accent) return accent.id;
  const winWalls = new Set((state.room?.openings || []).filter((op) => op.kind === "window").map((op) => op.wall));
  return (walls.find((w) => !winWalls.has(w.id)) || walls[0]).id;
}

for (const b of document.querySelectorAll("[data-add-light]")) {
  b.onclick = () => guarded(async () => {
    const kind = b.dataset.addLight;
    const isBuiltin = !!$("#add-light-builtin")?.checked;
    const body = { kind, fixture: isBuiltin };
    if (state.space) body.space = state.space;
    if (kind === "sconce") {
      const wid = _pickSconceWall();
      if (!wid) return toast("No wall available for sconce", "warn");
      body.wall = wid;
      body.height_m = 1.65;
    } else if (kind === "table_lamp" && state.selected) {
      const selObj = state.objects.find((x) => x.id === state.selected);
      if (selObj && ["desk", "table", "storage", "nightstand", "sideboard"].includes((selObj.category || "").toLowerCase())) {
        body.relation = { relation: "on", target: selObj.id };
      }
    }
    const r = await api.addLightFixture(state.scene, state.variant, body);
    select(r.object_id);
    toast(`Added ${r.name}`);
    await refresh();
  });
}

function renderObjectList() {
  const multi = (state.room?.spaces || []).length > 1;
  const shown = visible().filter((o) => !state.space || o.space === state.space);
  const groups = multi && !state.space
    ? [...new Set(shown.map((o) => o.space))].map((sid) => [sid, shown.filter((o) => o.space === sid)])
    : [[null, shown]];
  $("#object-list").innerHTML = groups.map(([sid, objs]) =>
    (multi && !state.space ? `<li class="group">${esc(spaceName(sid))}</li>` : "") + objs.map((o) => `
    <li data-id="${esc(o.id)}" class="${o.id === state.selected ? "sel" : ""}">
      <span class="num">${o.label}</span>
      <span class="grow">${esc(o.name)}</span>
      ${o.fixture ? '<span class="pill fixture" title="Built in: part of the home">built-in</span>' : o.locked ? '<span class="pill">locked</span>' : ""}
      ${o.source === "product" ? '<span class="pill prod">product</span>' : ""}
      ${o.anisotropy && o.anisotropy > 1.1 ? '<span class="pill warn" title="size mismatch vs listing">size ±</span>' : ""}
    </li>`).join("")).join("");
  for (const li of $("#object-list").querySelectorAll("li[data-id]")) li.onclick = () => { select(li.dataset.id); vp.focus(li.dataset.id); };
}

function renderWarnings(check) {
  const vs = check.violations;
  $("#warn-count").textContent = vs.length ? `${check.hard} hard · ${check.soft} soft` : "none";
  $("#warn-count").className = `badge ${check.hard ? "bad" : check.soft ? "warn" : "ok"}`;
  $("#warnings").innerHTML = vs.length
    ? vs.map((v, i) => `<li data-i="${i}" class="${v.severity}"><span class="kind">${v.kind.replace("_", " ")}</span>${esc(v.message)}</li>`).join("")
    : '<li class="ok">No collisions, clear walkways, doors unblocked.</li>';
  for (const li of $("#warnings").children) {
    const v = vs[li.dataset.i];
    if (v?.objects?.length) li.onclick = () => select(v.objects[0]);
  }
  vp.setFlagged(vs.filter((v) => v.severity === "hard").flatMap((v) => v.objects));
}

function renderLibrary(lib) {
  $("#library").innerHTML = lib.length ? lib.map((a) => `
    <li>
      <span class="grow" title="${esc(a.warnings.join("\n"))}">${esc(a.name)}
        <span class="dim">${a.dims.w.toFixed(2)}×${a.dims.d.toFixed(2)}×${a.dims.h.toFixed(2)} m</span>
        ${a.product?.price != null ? `<span class="dim">${a.product.price} ${esc(a.product.currency ?? "")}</span>` : ""}
      </span>
      ${a.status === "warning" ? '<span class="pill warn">size ±</span>' : a.status === "fallback_box" ? '<span class="pill">box</span>' : ""}
      <button data-asset="${esc(a.id)}">Place</button>
    </li>`).join("") : '<li class="muted">Imported products appear here.</li>';
  for (const b of $("#library").querySelectorAll("button[data-asset]")) {
    b.onclick = () => guarded(async () => {
      const r = await api.add(state.scene, state.variant, { asset_id: b.dataset.asset, relation: { relation: "center" } });
      select(r.object_id);
      if (r.violations_caused?.length) toast(r.violations_caused[0].message, "warn");
      await refresh();
    });
  }
}

function renderHistory(ops) {
  $("#history").innerHTML = ops.slice().reverse().map((o) =>
    `<li class="${o.undone ? "undone" : ""}"><span class="pill ${o.actor === "agent" ? "ai" : ""}">${o.actor}</span> ${esc(o.kind)} ${esc(o.object_id ?? "")} <span class="dim">${esc(o.note)}</span></li>`).join("");
}

async function renderProposal() {
  const box = $("#proposal");
  if (state.variant === "main") { box.hidden = true; return; }
  box.hidden = false;
  const [d, shop] = await Promise.all([api.diff(state.scene, "main", state.variant), api.shopping(state.scene, state.variant)]);
  $("#changes").innerHTML = d.changes.length ? d.changes.map((c) => `
    <li>
      <span class="pill ${c.kind}">${c.kind}</span>
      <span class="grow">${esc(c.name)}
        ${c.kind === "move" ? `<span class="dim">${c.distance_m.toFixed(2)} m, ${c.rotation_deg.toFixed(0)}°</span>` : ""}
        ${c.cost ? `<span class="dim">${c.cost > 0 ? "+" : ""}${c.cost} ${esc(c.currency ?? "")}</span>` : ""}
      </span>
      <button data-accept="${esc(c.object_id)}" title="Copy this change into your main layout">Accept</button>
    </li>`).join("") : '<li class="muted">Same as main.</li>';
  for (const b of $("#changes").querySelectorAll("button[data-accept]")) {
    b.onclick = () => guarded(async () => { await api.promote(state.scene, state.variant, [b.dataset.accept]); toast("Accepted into main"); await refresh(); });
  }
  $("#shopping").innerHTML = shop.rows.length ? `
    <table><thead><tr><th>Item</th><th>Price</th><th>W×D×H</th></tr></thead><tbody>
    ${shop.rows.map((r) => `<tr><td><a href="${esc(r.link)}" target="_blank" rel="noopener">${esc(r.item)}</a><div class="dim">${esc(r.retailer)} · checked ${esc((r.date_checked || "").slice(0, 10))}</div></td>
      <td>${r.price ?? "?"} ${esc(r.currency ?? "")}</td><td>${esc(r.listed_w_d_h_m ?? "?")}</td></tr>`).join("")}
    </tbody><tfoot><tr><td>Total</td><td colspan="2">${shop.total} ${esc(shop.currency ?? "")}</td></tr></tfoot></table>`
    : '<p class="muted">Nothing to buy in this layout.</p>';
}

function select(id) {
  state.selected = id;
  vp.select(id);
  renderSelection();
  for (const li of $("#object-list").querySelectorAll("li[data-id]")) li.classList.toggle("sel", li.dataset.id === id);
  for (const li of document.querySelectorAll("#light-list li[data-id]")) li.classList.toggle("sel", li.dataset.id === id);
}

function renderSelection() {
  const o = state.objects.find((x) => x.id === state.selected);
  $("#selection").hidden = !o;
  if (!o) return;
  $("#sel-info").innerHTML = `
    <div class="title">${esc(o.name)} <span class="dim">${esc(o.id)}</span></div>
    <div class="dim">${o.extent.w.toFixed(2)} × ${o.extent.d.toFixed(2)} × ${o.extent.h.toFixed(2)} m as placed · on ${esc(o.support)}${(state.room?.spaces || []).length > 1 ? ` · in ${esc(spaceName(o.space))}` : ""}</div>
    <div class="dim">x ${o.pose.x.toFixed(2)} · y ${o.pose.y.toFixed(2)} · yaw ${o.pose.yaw.toFixed(0)}°${o.pose.roll || o.pose.pitch ? ` · tipped ${o.pose.roll ? `roll ${o.pose.roll}°` : ""}${o.pose.pitch ? ` pitch ${o.pose.pitch}°` : ""}` : ""}</div>
    ${o.product ? `<div><a href="${esc(o.product.url)}" target="_blank" rel="noopener">${esc(o.product.retailer || "product")}</a> ${o.product.price ?? ""} ${esc(o.product.currency ?? "")}</div>` : ""}
    ${o.moved_from_scan ? '<div class="pill warn">moved from scan: lighting is baked from its old spot</div>' : ""}
    ${(o.warnings || []).map((w) => `<div class="warnline">${esc(w)}</div>`).join("")}`;
  $("#toggle-lock").textContent = o.locked ? "Unlock" : "Lock";
  $("#tip").hidden = o.upright_required;
  $("#upright-only").checked = o.upright_required;
  $("#upright-only").disabled = state.variant !== "main";
  $("#delete").textContent = state.variant === "main" ? "Delete" : "Hide";
  // inline details editor
  const canEdit = state.variant === "main" || o.source === "product" || o.source === "upload";
  $("#edit-name").value = o.name || "";
  $("#edit-category").value = o.category || "";
  $("#edit-surface-h").value = o.surface_height ?? "";
  $("#edit-fixture").checked = !!o.fixture;
  const lt = o.effective_light;
  $("#edit-light-on").checked = !!lt?.enabled;
  $("#edit-light-k").value = lt?.color_temp_k ?? 2700;
  $("#edit-light-lm").value = lt?.intensity_lm ?? 450;
  $("#edit-light-aim").value = lt?.aim ?? "omni";
  $("#edit-light-beam").value = lt?.beam_deg ?? 90;
  for (const el of $("#sel-edit-details").querySelectorAll("input, select, button")) el.disabled = !canEdit;
  // Light properties can always be overridden per-variant even on real main fixtures
  for (const selId of ["#edit-light-on", "#edit-light-k", "#edit-light-lm", "#edit-light-aim", "#edit-light-beam", "#edit-save"]) {
    const el = $(selId);
    if (el) el.disabled = false;
  }
}

$("#edit-save").onclick = () => guarded(async () => {
  const o = state.objects.find((x) => x.id === state.selected);
  if (!o) return;
  const canEdit = state.variant === "main" || o.source === "product" || o.source === "upload";
  const fields = {};
  if (canEdit) {
    fields.name = $("#edit-name").value.trim() || o.name;
    fields.category = $("#edit-category").value.trim() || o.category;
    fields.surface_height = $("#edit-surface-h").value ? +$("#edit-surface-h").value : null;
    fields.fixture = $("#edit-fixture").checked;
  }
  if ($("#edit-light-on").checked || o.light || o.effective_light) {
    const base = o.effective_light || o.light || {};
    fields.light = {
      ...base,
      enabled: $("#edit-light-on").checked,
      color_temp_k: +$("#edit-light-k").value || 2700,
      intensity_lm: +$("#edit-light-lm").value || 450,
      aim: $("#edit-light-aim").value || base.aim || "omni",
      beam_deg: +$("#edit-light-beam").value || base.beam_deg || 90,
      kind: base.kind || ($("#edit-light-aim").value && $("#edit-light-aim").value !== "omni" ? "spot" : "point"),
    };
  }
  if (!Object.keys(fields).length) return;
  await api.update(state.scene, state.variant, o.id, fields);
  toast(canEdit ? "Details updated" : "Light settings updated for this layout");
  await refresh();
});

// ---- actions ---------------------------------------------------------------------
async function rotate(delta) {
  const o = state.objects.find((x) => x.id === state.selected);
  if (!o) return;
  await guarded(async () => {
    const r = await api.move(state.scene, state.variant, o.id, { yaw: snapYaw(o.pose.yaw + delta), snap: true });
    if (r.violations_caused?.length) toast(r.violations_caused[0].message, "warn");
    await refresh();
  });
}

async function removeSelected() {
  const o = state.objects.find((x) => x.id === state.selected);
  if (!o) return;
  await guarded(async () => {
    if (state.variant === "main") {
      if (!confirm(`Delete ${o.name} from your main layout? (Undo restores it.)`)) return;
      await api.remove(state.scene, state.variant, o.id);
    } else {
      await api.hide(state.scene, state.variant, o.id);
    }
    select(null);
    await refresh();
  });
}

async function tip() {
  const o = state.objects.find((x) => x.id === state.selected);
  if (!o) return;
  if (o.upright_required) return toast(`${o.name} is set to upright only`, "warn");
  await guarded(async () => {
    const r = await api.move(state.scene, state.variant, o.id, { roll: ((o.pose.roll || 0) + 90) % 180, snap: true });
    if (r.violations_caused?.length) toast(r.violations_caused[0].message, "warn");
    await refresh();
  });
}

$("#tip").onclick = tip;
$("#upright-only").onchange = (e) => guarded(async () => {
  const o = state.objects.find((x) => x.id === state.selected);
  if (e.target.checked && (o.pose.roll || o.pose.pitch)) await api.move(state.scene, "main", o.id, { roll: 0, pitch: 0, snap: true });
  await api.update(state.scene, "main", o.id, { upright_only: e.target.checked });
  await refresh();
});
$("#rot-left").onclick = () => rotate(-15);
$("#rot-right").onclick = () => rotate(15);
$("#rot-90").onclick = () => rotate(90);
$("#delete").onclick = removeSelected;
$("#toggle-lock").onclick = () => guarded(async () => {
  const o = state.objects.find((x) => x.id === state.selected);
  if (state.variant !== "main") return toast("Lock objects in the main layout", "warn");
  await api.update(state.scene, "main", o.id, { locked: !o.locked });
  await refresh();
});
$("#undo").onclick = () => guarded(async () => { const r = await api.undo(state.scene, state.variant); if (!r.undone) toast("Nothing to undo"); await refresh({ room: true }); });
$("#redo").onclick = () => guarded(async () => { const r = await api.redo(state.scene, state.variant); if (!r.redone) toast("Nothing to redo"); await refresh({ room: true }); });

$("#scene-select").onchange = (e) => { state.scene = e.target.value; state.variant = "main"; state.room = null; state.space = null; openScene(); };
$("#variant-select").onchange = (e) => { state.variant = e.target.value; select(null); refresh({ room: true }); };
$("#new-variant").onclick = () => guarded(async () => {
  const name = prompt("Name for the new layout", `Layout ${state.variants.length}`);
  if (!name) return;
  const r = await api.createVariant(state.scene, name, state.variant);
  state.variant = r.variant_id;
  await loadVariants();
  await refresh({ room: true });
});
$("#accept-all").onclick = () => guarded(async () => {
  if (!confirm("Copy every change in this layout into your main layout?")) return;
  await api.promote(state.scene, state.variant, null);
  toast("All changes accepted into main");
  await refresh({ room: true });
});
$("#discard-variant").onclick = () => guarded(async () => {
  if (!confirm("Delete this layout? Your main layout is not affected.")) return;
  await api.deleteVariant(state.scene, state.variant);
  state.variant = "main";
  await loadVariants();
  await refresh({ room: true });
});

for (const b of document.querySelectorAll("#view-seg button")) {
  b.onclick = () => setView(b.dataset.view);
}
function setView(view) {
  for (const x of document.querySelectorAll("#view-seg button")) x.classList.toggle("on", x.dataset.view === view);
  vp.fixedCamera = false;
  vp.setMode(view);
  $("#walk-hint").hidden = view !== "walk";
  $("#hint").hidden = view === "walk";
}

$("#import-form").onsubmit = (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  const status = $("#import-status");
  guarded(async () => {
    let job = await api.startImport(state.scene, {
      url: f.get("url"), category: f.get("category") || "furniture", dims: f.get("dims") || null,
    });
    status.textContent = "Importing… fetching listing, generating 3D, fitting scale";
    while (job.status === "queued" || job.status === "running") {
      await new Promise((r) => setTimeout(r, 1500));
      job = await api.job(job.id);
    }
    if (job.status === "done") {
      const r = job.result;
      status.textContent = `${r.name}: ${r.status === "fallback_box" ? "shown as a sized box" : `anisotropy ${r.anisotropy}`}`;
      e.target.reset();
    } else if (job.status === "needs_input") {
      status.textContent = job.question;
    } else {
      status.textContent = `Failed: ${job.error}`;
    }
    await refresh();
  });
};

$("#upload-form").onsubmit = (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  guarded(async () => {
    await api.upload(state.scene, { name: f.get("name"), category: f.get("category") || "furniture", w: +f.get("w"), d: +f.get("d"), h: +f.get("h") });
    e.target.reset();
    await refresh();
  });
};

window.addEventListener("keydown", (e) => {
  if (e.target.matches("input, select, textarea")) return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); (e.shiftKey ? $("#redo") : $("#undo")).click(); return; }
  if (vp.mode === "walk") return;
  if (e.key === "q" || e.key === "Q") rotate(-15);
  else if (e.key === "e" || e.key === "E") rotate(15);
  else if (e.key === "r" || e.key === "R") rotate(90);
  else if (e.key === "t" || e.key === "T") tip();
  else if (e.key === "Delete" || e.key === "Backspace") removeSelected();
  else if (e.key === "Escape") { if (vp.pickMode) { vp.cancelPick(); $("#space-hint").textContent = ""; } else select(null); }
  else if (e.key === "1") setView("orbit");
  else if (e.key === "2") setView("walk");
  else if (e.key === "3") setView("plan");
  else if ((e.key === "[" || e.key === "]") && state.variants.length > 1) {
    const idx = state.variants.findIndex((v) => v.id === state.variant);
    const next = state.variants[(idx + (e.key === "]" ? 1 : -1) + state.variants.length) % state.variants.length];
    state.variant = next.id;
    $("#variant-select").value = next.id;
    select(null);
    refresh({ room: true });
    toast(`Layout: ${next.name}`);
  }
});

loadScenes().then(() => {
  const sp = params.get("space");
  if (sp) selectSpace(sp);
  const view = params.get("view");
  if (view === "eye" || (params.get("eye") && params.get("target"))) {
    const eye = (params.get("eye") || "").split(",").map(Number);
    const tgt = (params.get("target") || "").split(",").map(Number);
    if (eye.length === 3 && tgt.length === 3 && eye.every(Number.isFinite) && tgt.every(Number.isFinite)) {
      vp.setCaptureCamera(eye, tgt, { showLabels: params.get("labels") === "1" });
    } else {
      setView("walk");
    }
  } else if (view) {
    setView(view);
  }
  if (CAPTURE) {
    vp.showLabels = params.get("labels") === "1";
    vp._restyle();
    vp.waitUntilReady(Number(params.get("wait") || 18000)).then(async () => {
      if (params.get("pathtrace") === "1") {
        const spp = Number(params.get("samples") || 16);
        const scale = Number(params.get("pt_scale") || 0.75);
        await vp.renderPathTraceSamples(spp, { renderScale: scale, maxMs: Number(params.get("pt_ms") || 55000) });
      } else {
        vp.freezeFrame();
      }
      window.__MISE_READY__ = true;
    });
  } else if (state.render === "pathtrace") {
    syncRenderUI();
    vp.waitUntilReady(12000).then(() => vp.setRenderMode("pathtrace"));
  }
}).catch((e) => {
  toast(e.message, "error");
  if (CAPTURE) window.__MISE_READY__ = true;
});
if (params.has("debug")) window.__mise = { vp, state }; // for scripted screenshots and poking from the console

// ---- empty home vs with built-ins ---------------------------------------------------
function setFixtures(on) {
  state.fixtures = on;
  for (const b of document.querySelectorAll("#fixtures-seg button")) b.classList.toggle("on", (b.dataset.fixtures === "1") === on);
  const url = new URL(location.href);
  if (on) url.searchParams.delete("fixtures"); else url.searchParams.set("fixtures", "0");
  history.replaceState(null, "", url);
  const sel = state.objects.find((o) => o.id === state.selected);
  if (sel?.fixture && !on) select(null);
  vp.setObjects(visible());
  renderLights();
  renderObjectList();
}
for (const b of document.querySelectorAll("#fixtures-seg button")) b.onclick = () => setFixtures(b.dataset.fixtures === "1");
setFixtures(state.fixtures);
