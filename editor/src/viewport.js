// three.js + Spark viewport. World is z-up, meters, matching scene.json.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CSS2DRenderer, CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { RectAreaLightUniformsLib } from "three/addons/lights/RectAreaLightUniformsLib.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { GTAOPass } from "three/addons/postprocessing/GTAOPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { WebGLPathTracer, GradientEquirectTexture } from "three-gpu-pathtracer";
import { SparkRenderer, SplatMesh, SplatEdit, SplatEditSdf } from "@sparkjsdev/spark";
import { extentOf, footprint, inAny, liveConflicts } from "./geometry.js";
import { kelvinToColor, pbrProps } from "./pbr.js";
import { EXTERIOR, doorLeaves, entryDoor, wallPieces } from "./walls3d.js";

RectAreaLightUniformsLib.init();
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const EYE = 1.6;
const PALETTE = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2", "#edc948", "#b07aa1", "#ff9da7", "#9c755f"];

const LIGHT_PRESETS = {
  day:     { bg: "#d9d6cf", hemiSky: 0xd6dfec, hemiGround: 0x7a7268, hemi: 0.50, sun: 0.16, sunColor: 0xfff8eb, lamp: 0.20, glass: 0xe6eff7, glassEmissive: 0xd8e6f4, glassEmissiveI: 0.62, exposure: 0.94, env: 0.40, winArea: 4.2, winSpot: 9.0, curtainGlow: 0.72 },
  bright:  { bg: "#ebe8e1", hemiSky: 0xffffff, hemiGround: 0xb8b0a4, hemi: 0.85, sun: 0.32, sunColor: 0xffffff, lamp: 0.15, glass: 0xeef5fb, glassEmissive: 0xe2eef8, glassEmissiveI: 0.75, exposure: 0.98, env: 0.48, winArea: 5.5, winSpot: 11.0, curtainGlow: 0.82 },
  evening: { bg: "#141720", hemiSky: 0x3b4a6b, hemiGround: 0x241b15, hemi: 0.18, sun: 0.03, sunColor: 0x6b85b8, lamp: 1.40, glass: 0x0c1322, glassEmissive: 0x09101f, glassEmissiveI: 0.10, exposure: 1.12, env: 0.12, winArea: 0.25, winSpot: 0.20, curtainGlow: 0.03 },
  night:   { bg: "#090b10", hemiSky: 0x202840, hemiGround: 0x16110e, hemi: 0.08, sun: 0.02, sunColor: 0x455a8a, lamp: 1.55, glass: 0x05080f, glassEmissive: 0x04070d, glassEmissiveI: 0.05, exposure: 1.18, env: 0.06, winArea: 0.06, winSpot: 0.05, curtainGlow: 0.01 },
};

export class Viewport {
  constructor(el, { onSelect, onMoveEnd, fileUrl, onFloorPick, onPathTraceStatus, capture = false }) {
    this.el = el;
    this.capture = capture;
    this.onFloorPick = onFloorPick;
    this.onPathTraceStatus = onPathTraceStatus;
    this.pickMode = null; // { axis: "x" | "y" } while choosing where to split a space
    this.onSelect = onSelect;
    this.onMoveEnd = onMoveEnd;
    this.fileUrl = fileUrl;
    this.objects = new Map(); // id -> { data, group, box, edges, label, light, bulb }
    this.room = null;
    this.flagged = new Set();
    this.mode = "orbit";
    this.shellMode = "pbr"; // "pbr" (native Three.js PBR meshes) or "splat" (legacy room .ply)
    this.renderMode = "raster"; // "raster" (60 fps GTAO) or "pathtrace" (progressive WebGLPathTracer)
    this.pathTracer = null;
    this._ptDirty = false;
    this._ptReady = false;
    this._ptMaxSamples = 128;
    this._ptLastReported = -1;
    this._ptRebuildTimer = null;
    this.lighting = { preset: "day", sun_azimuth_deg: 135, sun_elevation_deg: 42, ambient_intensity: null, lamp_dimmer: 1.0 };
    this.showLabels = true;
    this.fixedCamera = false;
    this.glassMats = [];
    this.curtainMats = [];
    this.windowLights = [];
    this._pendingAssets = [];

    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.04;
    el.appendChild(this.renderer.domElement);
    this.labels = new CSS2DRenderer();
    this.labels.domElement.className = "labels";
    el.appendChild(this.labels.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(getComputedStyle(document.body).getPropertyValue("--canvas").trim() || "#ece9e2");
    this._pmremEnv = null;
    this._ptEnv = null;
    try {
      const pmrem = new THREE.PMREMGenerator(this.renderer);
      this._pmremEnv = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
      this.scene.environment = this._pmremEnv;
      this.scene.environmentIntensity = 0.6;
      pmrem.dispose();
    } catch { /* fallback if headless context lacks PMREM support */ }
    this.spark = new SparkRenderer({ renderer: this.renderer });
    this.spark.onAfterRender = () => this.renderer.resetState();
    this.scene.add(this.spark);
    this.hemi = new THREE.HemisphereLight(0xffffff, 0xd9d2c5, 1.9);
    this.scene.add(this.hemi);
    this.sun = new THREE.DirectionalLight(0xfff8eb, 1.4);
    this.sun.position.set(4, -3, 7);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.camera.near = 0.5;
    this.sun.shadow.camera.far = 35;
    const sc = 10;
    Object.assign(this.sun.shadow.camera, { left: -sc, right: sc, top: sc, bottom: -sc });
    this.sun.shadow.bias = -0.0005;
    this.scene.add(this.sun, this.sun.target);

    this.persp = new THREE.PerspectiveCamera(60, 1, 0.02, 200);
    this.persp.position.set(-2, -3, 4);
    this.ortho = new THREE.OrthographicCamera(-5, 5, 5, -5, 0.1, 100);
    this.ortho.position.set(0, 0, 30);
    this.ortho.up.set(0, 1, 0);
    this.camera = this.persp;
    this.controls = new OrbitControls(this.persp, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.addEventListener("change", () => {
      if (this.renderMode === "pathtrace" && this.pathTracer && this._ptReady) {
        this.pathTracer.updateCamera();
      }
    });

    this.roomGroup = new THREE.Group();
    this.objGroup = new THREE.Group();
    this.scene.add(this.roomGroup, this.objGroup);

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    this.drag = null;
    this.walk = { yaw: 0, pitch: 0, keys: new Set(), locked: false };
    this.gltf = new GLTFLoader();

    // Post-processing pipeline: Ground Truth Ambient Occlusion (GTAO) + ACES Filmic output
    this.composer = null;
    this.gtaoPass = null;
    try {
      const w0 = Math.max(1, el.clientWidth || 1280);
      const h0 = Math.max(1, el.clientHeight || 720);
      this.composer = new EffectComposer(this.renderer);
      this.renderPass = new RenderPass(this.scene, this.persp);
      this.gtaoPass = new GTAOPass(this.scene, this.persp, w0, h0);
      this.gtaoPass.output = GTAOPass.OUTPUT.Default;
      this.gtaoPass.blendIntensity = 0.78;
      this.gtaoPass.updateGtaoMaterial({
        radius: 0.42,
        distanceExponent: 1.7,
        thickness: 1.1,
        scale: 1.2,
        samples: 16,
      });
      this.gtaoPass.updatePdMaterial({
        lumaPhi: 10,
        depthPhi: 2,
        normalPhi: 3,
        radius: 4,
        rings: 2,
        samples: 16,
      });
      this.outputPass = new OutputPass();
      this.composer.addPass(this.renderPass);
      this.composer.addPass(this.gtaoPass);
      this.composer.addPass(this.outputPass);
    } catch {
      this.composer = null;
    }

    const dom = this.renderer.domElement;
    dom.addEventListener("pointerdown", (e) => this._down(e));
    dom.addEventListener("pointermove", (e) => this._move(e));
    window.addEventListener("pointerup", (e) => this._up(e));
    dom.addEventListener("click", () => { if (this.mode === "walk" && !this.walk.locked) dom.requestPointerLock(); });
    document.addEventListener("pointerlockchange", () => { this.walk.locked = document.pointerLockElement === dom; });
    document.addEventListener("mousemove", (e) => {
      if (this.mode !== "walk" || !this.walk.locked) return;
      this.walk.yaw -= e.movementX * 0.0025;
      this.walk.pitch = Math.max(-1.3, Math.min(1.3, this.walk.pitch - e.movementY * 0.0025));
    });
    window.addEventListener("keydown", (e) => { if (this.mode === "walk") this.walk.keys.add(e.code); });
    window.addEventListener("keyup", (e) => this.walk.keys.delete(e.code));
    new ResizeObserver(() => this.resize()).observe(el);
    this.resize();
    this.timer = new THREE.Timer();
    if (!this.capture) {
      this.renderer.setAnimationLoop(() => this._tick());
    }
  }

  resize() {
    const w = this.el.clientWidth || 1, h = this.el.clientHeight || 1;
    this.renderer.setSize(w, h);
    if (this.composer) this.composer.setSize(w, h);
    this.labels.setSize(w, h);
    this.persp.aspect = w / h;
    this.persp.updateProjectionMatrix();
    if (this.pathTracer && this._ptReady) this.pathTracer.updateCamera();
    this._fitOrtho();
  }

  setShellMode(mode) {
    this.shellMode = mode === "splat" ? "splat" : "pbr";
    if (this.shellMode === "splat" && this.renderMode === "pathtrace") this.setRenderMode("raster");
    if (this.room && this.sceneId) this.setRoom(this.sceneId, this.room);
  }

  /** Switch between fast 60 fps PBR+GTAO rasterization and progressive GPU path-tracing. */
  setRenderMode(mode, { maxSamples = 128, renderScale = 1.0 } = {}) {
    const next = mode === "pathtrace" ? "pathtrace" : "raster";
    this.renderMode = next;
    this._ptMaxSamples = maxSamples;
    if (next === "raster") {
      this._restoreSceneAfterPathTrace();
      this.onPathTraceStatus?.({ active: false, samples: 0, maxSamples });
      return;
    }
    if (this.shellMode === "splat") this.setShellMode("pbr");
    if (!this.pathTracer) {
      const pt = new WebGLPathTracer(this.renderer);
      pt.bounces = 5;
      pt.transmissiveBounces = 4;
      pt.filterGlossyFactor = 0.5;
      pt.multipleImportanceSampling = true;
      pt.renderDelay = this.capture ? 0 : 140;
      pt.minSamples = this.capture ? 1 : 3;
      pt.fadeDuration = this.capture ? 0 : 320;
      pt.renderScale = renderScale;
      pt.textureSize.set(1024, 1024);
      pt.rasterizeSceneCallback = (scene, camera) => {
        if (this.composer && camera === this.persp) {
          this.renderPass.camera = camera;
          if (this.gtaoPass) this.gtaoPass.camera = camera;
          this.composer.render();
        } else {
          this.renderer.render(scene, camera);
        }
      };
      this.pathTracer = pt;
    } else {
      this.pathTracer.renderScale = renderScale;
    }
    this._markPathTracerDirty(true);
  }

  _markPathTracerDirty(immediate = false) {
    if (this.renderMode !== "pathtrace") return;
    this._ptDirty = true;
    this._ptLastReported = -1;
    clearTimeout(this._ptRebuildTimer);
    if (immediate) {
      this._rebuildPathTracer();
    } else {
      this._ptRebuildTimer = setTimeout(() => this._rebuildPathTracer(), 180);
    }
  }

  _prepareSceneForPathTrace() {
    // Hide non-triangle Spark splat objects and raster-only shadow spotlights (RectAreaLight handles physical window light!)
    if (this.spark) this.spark.visible = false;
    if (this.splitLine) this.splitLine.visible = false;
    this._ptHidden = [];
    this.objGroup.traverse((n) => {
      if (n instanceof SplatMesh && n.visible) {
        n.visible = false;
        this._ptHidden.push(n);
      }
    });
    const p = LIGHT_PRESETS[this.lighting.preset] || LIGHT_PRESETS.day;
    const isDark = this.lighting.preset === "evening" || this.lighting.preset === "night";
    for (const wl of this.windowLights) {
      if (wl.isSpotLight) wl.visible = false;
      else if (wl.isRectAreaLight) wl.intensity = isDark ? 0.3 : (p.winArea ?? 4.2) * 2.4;
    }
    // Make sheer curtains glow as a physically bright backlit softbox in path-tracing
    for (const cm of this.curtainMats) {
      cm.emissiveIntensity = isDark ? 0.04 : 2.8;
    }
    // WebGLPathTracer requires an Equirectangular environment texture (not PMREM CubeUV)
    if (!this._ptEnv) {
      this._ptEnv = new GradientEquirectTexture();
      this._ptEnv.mapping = THREE.EquirectangularReflectionMapping;
    }
    this._ptEnv.topColor.set(isDark ? 0x0a1020 : 0xdce6f5);
    this._ptEnv.bottomColor.set(isDark ? 0x09080c : 0x7b756b);
    this._ptEnv.update();
    this.scene.environment = this._ptEnv;
    this.sun.intensity = isDark ? 0.01 : 0.06;
    if ("environmentIntensity" in this.scene) this.scene.environmentIntensity = isDark ? 0.08 : 0.55;
    this._syncLampLights();
  }

  _restoreSceneAfterPathTrace() {
    if (this.spark) this.spark.visible = true;
    if (this._ptHidden) {
      for (const n of this._ptHidden) n.visible = true;
      this._ptHidden = [];
    }
    if (this._pmremEnv) this.scene.environment = this._pmremEnv;
    this.applyLighting(this.lighting);
  }

  _rebuildPathTracer() {
    if (this.renderMode !== "pathtrace" || !this.pathTracer || this.camera !== this.persp) return;
    this._ptDirty = false;
    this.onPathTraceStatus?.({ active: true, building: true, samples: 0, maxSamples: this._ptMaxSamples });
    this._syncVisibilityForMode();
    this._prepareSceneForPathTrace();
    this.scene.updateMatrixWorld(true);
    this.persp.updateMatrixWorld(true);
    try {
      this.pathTracer.setScene(this.scene, this.persp);
      this.pathTracer.reset();
      this._ptReady = true;
      this.onPathTraceStatus?.({ active: true, building: false, samples: 0, maxSamples: this._ptMaxSamples });
    } catch (err) {
      console.error("[pathtrace] BVH build failed, falling back to raster:", err);
      this._ptReady = false;
      this.setRenderMode("raster");
    }
  }

  /** Deterministically accumulate N path-traced samples (for headless captures or snapshotting). */
  async renderPathTraceSamples(n = 20, { renderScale = 0.85, maxMs = 45000 } = {}) {
    this.setRenderMode("pathtrace", { maxSamples: n, renderScale });
    this._rebuildPathTracer();
    if (!this._ptReady || !this.pathTracer) {
      this.freezeFrame();
      return 0;
    }
    const deadline = Date.now() + maxMs;
    this.pathTracer.rasterizeScene = false;
    this.pathTracer.pausePathTracing = false;
    const gl = this.renderer.getContext();
    while (this.pathTracer.samples < n && Date.now() < deadline) {
      this.pathTracer.renderSample();
      gl.finish(); // ensure SwiftShader completes each sample before checking deadline
      await new Promise((r) => setTimeout(r, 0));
    }
    this.labels.render(this.scene, this.camera);
    this.renderer.setAnimationLoop(null);
    return Math.floor(this.pathTracer.samples);
  }

  applyLighting(lighting) {
    this.lighting = { ...this.lighting, ...(lighting || {}) };
    const p = LIGHT_PRESETS[this.lighting.preset] || LIGHT_PRESETS.day;
    this.scene.background = new THREE.Color(p.bg);
    this.hemi.color.setHex(p.hemiSky);
    this.hemi.groundColor.setHex(p.hemiGround);
    this.hemi.intensity = this.lighting.ambient_intensity ?? p.hemi;
    this.sun.color.setHex(p.sunColor);
    this.sun.intensity = p.sun;
    const az = ((this.lighting.sun_azimuth_deg ?? 135) * Math.PI) / 180;
    const el = ((this.lighting.sun_elevation_deg ?? 42) * Math.PI) / 180;
    const cx = this.homeBounds ? (this.homeBounds.minX + this.homeBounds.maxX) / 2 : 0;
    const cy = this.homeBounds ? (this.homeBounds.minY + this.homeBounds.maxY) / 2 : 0;
    const R = 14;
    this.sun.position.set(cx + R * Math.cos(el) * Math.cos(az), cy + R * Math.cos(el) * Math.sin(az), Math.max(1.5, R * Math.sin(el)));
    this.sun.target.position.set(cx, cy, 0);
    this.renderer.toneMappingExposure = p.exposure;
    if ("environmentIntensity" in this.scene) this.scene.environmentIntensity = p.env ?? 0.55;
    for (const gm of this.glassMats) {
      gm.color.setHex(p.glass);
      gm.emissive.setHex(p.glassEmissive);
      gm.emissiveIntensity = p.glassEmissiveI;
    }
    for (const cm of this.curtainMats) {
      cm.emissiveIntensity = p.curtainGlow ?? 0.55;
    }
    for (const wl of this.windowLights) {
      if (wl.isRectAreaLight) wl.intensity = p.winArea ?? 5.5;
      else if (wl.isSpotLight) {
        wl.intensity = p.winSpot ?? 10.0;
        wl.visible = wl.intensity > 0.1;
        wl.castShadow = wl.intensity >= 1.5;
      }
    }
    this._syncLampLights();
    if (this.renderMode === "pathtrace" && this._ptReady) this._markPathTracerDirty();
  }

  _syncLampLights() {
    const p = LIGHT_PRESETS[this.lighting.preset] || LIGHT_PRESETS.day;
    const dimmer = this.lighting.lamp_dimmer ?? 1.0;
    const isPT = this.renderMode === "pathtrace";
    // Cap shadow-casting fixture lights to 2 brightest enabled fixtures so WebGL never exceeds MAX_TEXTURE_IMAGE_UNITS (16)
    const shadowCandidates = [];
    for (const rec of this.objects.values()) {
      const lt = rec.data.effective_light;
      if (!lt || (!rec.lights?.length && !rec.lampLight)) continue;
      const on = !!lt.enabled;
      const lm = lt.intensity_lm ?? 450;
      const col = kelvinToColor(lt.color_temp_k ?? 2700);
      // Ceiling fixtures stay gently visible in Day mode too if enabled; evening/night bring full warm output
      const presetMult = lt.mount === "ceiling"
        ? (this.lighting.preset === "day" ? 0.55 : p.lamp)
        : p.lamp;
      const baseIntensity = on ? (lm / 105) * presetMult * dimmer * (isPT ? 1.65 : 1.0) : 0;
      for (const entry of rec.lights || []) {
        entry.light.intensity = baseIntensity * (entry.weight ?? 1.0);
        entry.light.color.copy(col);
        entry.light.visible = on && entry.light.intensity > 0.01;
        entry.light.castShadow = false;
        if (entry.canShadow && entry.light.visible) {
          shadowCandidates.push({ light: entry.light, score: lm * (entry.weight ?? 1.0) });
        }
      }
      for (const em of rec.emissiveMats || []) {
        em.emissive.copy(col);
        em.emissiveIntensity = on ? Math.min(4.5, Math.max(0.35, (lm / 320) * (isPT ? 2.4 : 1.15) * dimmer)) : 0.0;
      }
      if (rec.lampBulb) {
        rec.lampBulb.visible = on && baseIntensity > 0.01;
        rec.lampBulb.material.color.copy(col);
      }
    }
    shadowCandidates.sort((a, b) => b.score - a.score);
    for (let i = 0; i < Math.min(2, shadowCandidates.length); i++) {
      shadowCandidates[i].light.castShadow = true;
    }
  }

  /** Wait until all queued SplatMesh / GLB loads finish and render final frames cleanly. */
  async waitUntilReady(timeoutMs = 20000) {
    const deadline = Date.now() + timeoutMs;
    while (this._pendingAssets.length && Date.now() < deadline) {
      const batch = this._pendingAssets.splice(0);
      await Promise.race([
        Promise.allSettled(batch),
        new Promise((r) => setTimeout(r, Math.max(50, deadline - Date.now()))),
      ]);
    }
    this.scene.updateMatrixWorld(true);
    this.camera.updateMatrixWorld(true);
    // On hardware WebGL, await Spark's splat sort; on CPU SwiftShader, skip blocking sort on multi-million-Gaussian splats
    const gl = this.renderer.getContext();
    const dbg = gl.getExtension("WEBGL_debug_renderer_info");
    const rendererName = dbg ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || "") : "";
    const isSwiftShader = /swiftshader/i.test(rendererName);
    if (!isSwiftShader && this.spark?.update) {
      await Promise.race([
        this.spark.update({ scene: this.scene, camera: this.camera }),
        new Promise((r) => setTimeout(r, Math.max(500, deadline - Date.now()))),
      ]);
    }
    this._tick();
  }

  /** Render one clean frame and pause the continuous loop (prevents CPU SwiftShader from starving headless screenshots). */
  freezeFrame() {
    this._tick();
    this.renderer.setAnimationLoop(null);
  }

  /** Point the perspective camera at an exact (eye, target) for headless 3D captures. */
  setCaptureCamera(eye, target, { showLabels = false } = {}) {
    this.fixedCamera = true;
    this.showLabels = showLabels;
    this.mode = "walk"; // render ceilings & full walls, no orbit cutaway
    this.camera = this.persp;
    this.controls.enabled = false;
    this.persp.position.set(eye[0], eye[1], eye[2]);
    this.persp.lookAt(target[0], target[1], target[2]);
    this.persp.updateProjectionMatrix();
  }

  // ---- room -------------------------------------------------------------------
  setRoom(sceneId, room) {
    this.sceneId = sceneId;
    this.room = room;
    this.roomGroup.traverse((o) => { if (o.isCSS2DObject) o.element.remove(); });
    this.roomGroup.clear();
    this.outlineEdit = null;
    this.glassMats = [];
    this.curtainMats = [];
    this.windowLights = [];
    const useSplat = this.shellMode === "splat" && !!room.splat;
    const polys = room.floor_polygons || [room.floor_polygon];
    this.polys = polys;
    this.floors = [];
    this.wallMeshes = [];
    const spaces = room.spaces || [];
    const finishOf = (id) => (spaces.find((s) => s.id === id) || {}).finish || {};
    // floors: one per space, in its PBR finish (texture UVs are meters: the shape is in world x, y)
    const floorShapes = spaces.length ? spaces.map((s) => [s.polygon, s.finish?.floor]) : polys.map((p) => [p, null]);
    for (const [poly, surf] of floorShapes) {
      const shape = new THREE.Shape(poly.map(([x, y]) => new THREE.Vector2(x, y)));
      const floor = new THREE.Mesh(new THREE.ShapeGeometry(shape), this._surface(surf, "#d8ccb6", { transparent: useSplat, opacity: useSplat ? 0 : 1 }));
      floor.name = "floor";
      floor.receiveShadow = true;
      this.roomGroup.add(floor);
      this.floors.push(floor);
      // space outline, dashed: it reads as a zone line wherever no wall covers it
      const pts = [...poly, poly[0]].map(([x, y]) => new THREE.Vector3(x, y, 0.003));
      const dash = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineDashedMaterial({ color: 0x8a8070, dashSize: 0.12, gapSize: 0.08 }));
      dash.computeLineDistances();
      dash.userData.planOnly = true;
      this.roomGroup.add(dash);
    }
    if (spaces.length > 1) {
      for (const sp of spaces) {
        const xs = sp.polygon.map((p) => p[0]), ys = sp.polygon.map((p) => p[1]);
        const tag = this._label(`${sp.name} · ${sp.area_m2.toFixed(1)} m²`, "space-label");
        tag.element.dataset.space = sp.id;
        tag.position.set((Math.min(...xs) + Math.max(...xs)) / 2, Math.max(...ys) - 0.35, 0.02); // top edge, clear of most furniture
        tag.userData.notWalk = true;
        this.roomGroup.add(tag);
      }
    }
    // ceilings for every space (single or multi-room), visible in walk / eye capture views
    const ceilShapes = spaces.length ? spaces.map((s) => [s.polygon, s.finish?.ceiling, s.ceiling || room.ceiling_height]) : polys.map((p) => [p, null, room.ceiling_height]);
    for (const [poly, surf, H] of ceilShapes) {
      const shape = new THREE.Shape(poly.map(([x, y]) => new THREE.Vector2(x, y)));
      const ceil = new THREE.Mesh(new THREE.ShapeGeometry(shape), this._surface(surf, "#f2f0eb", { side: THREE.DoubleSide }));
      ceil.position.z = H;
      ceil.receiveShadow = true;
      ceil.userData.walkOnly = true;
      if (!useSplat) this.roomGroup.add(ceil);
    }
    // solid walls with openings cut through, respecting per-wall overrides (block, slat accent wall, paint)
    const wallMats = new Map();
    const matsFor = (spaceId, wallId, fullHeight) => {
      const fin = finishOf(spaceId);
      const wallSurf = fin.wall_overrides?.[wallId] || fin.walls;
      const key = `${spaceId}|${wallId}|${fullHeight}`;
      if (!wallMats.has(key)) {
        const face = this._surface(wallSurf, "#ece8e0", { isWall: true });
        const top = fullHeight ? new THREE.MeshStandardMaterial({ color: 0x6b665e, roughness: 1 }) : face;
        const solid = [face, face, face, face, top, face];
        const faded = solid.map((m) => Object.assign(m.clone(), { transparent: true, opacity: 0.12, depthWrite: false }));
        wallMats.set(key, { solid, faded });
      }
      return wallMats.get(key);
    };
    const trimMatFor = (spaceId) => {
      const fin = finishOf(spaceId);
      return new THREE.MeshStandardMaterial({ color: fin.trim?.color || "#e8e5de", roughness: 0.55 });
    };
    for (const pc of wallPieces(room)) {
      const len = pc.s1 - pc.s0, h = pc.z1 - pc.z0;
      if (len < 0.005 || h < 0.005) continue;
      const geo = new THREE.BoxGeometry(len, pc.thick, h);
      // UVs in meters (so textures keep their real size) and continuous along the wall
      const uv = geo.attributes.uv, dims = [[h, pc.thick], [h, pc.thick], [len, h], [len, h], [len, pc.thick], [len, pc.thick]];
      dims.forEach(([du, dv], f) => {
        for (let k = f * 4; k < f * 4 + 4; k++) {
          const off = f === 2 || f === 3 ? [pc.s0, pc.z0] : [0, 0];
          uv.setXY(k, uv.getX(k) * du + off[0], uv.getY(k) * dv + off[1]);
        }
      });
      const mats = matsFor(pc.space, pc.wall, pc.z1 >= (room.walls.find((w) => w.id === pc.wall)?.height || room.ceiling_height) - 1e-3);
      const mesh = new THREE.Mesh(geo, useSplat ? mats.faded : mats.solid);
      const mid = (pc.s0 + pc.s1) / 2;
      const cx = pc.a[0] + pc.u[0] * mid - pc.n[0] * pc.thick / 2, cy = pc.a[1] + pc.u[1] * mid - pc.n[1] * pc.thick / 2;
      mesh.position.set(cx, cy, (pc.z0 + pc.z1) / 2);
      mesh.rotation.z = Math.atan2(pc.u[1], pc.u[0]);
      mesh.castShadow = !useSplat;
      mesh.receiveShadow = !useSplat;
      mesh.userData.wall = { out: [-pc.n[0], -pc.n[1]], c: [cx, cy], mats };
      mesh.userData.notPlan = pc.z0 > 1e-3; // plans are cut below door height: openings show as gaps
      this.roomGroup.add(mesh);
      this.wallMeshes.push(mesh);
      // baseboard along the room-side face
      const b0 = Math.max(pc.s0, 0), b1 = Math.min(pc.s1, pc.wallLen);
      const bbH = finishOf(pc.space).baseboard_m || 0.095;
      if (pc.z0 < 1e-3 && b1 - b0 > 0.02 && !useSplat) {
        const bb = new THREE.Mesh(new THREE.BoxGeometry(b1 - b0, 0.014, bbH), trimMatFor(pc.space));
        const bm = (b0 + b1) / 2;
        bb.position.set(pc.a[0] + pc.u[0] * bm + pc.n[0] * 0.007, pc.a[1] + pc.u[1] * bm + pc.n[1] * 0.007, bbH / 2);
        bb.rotation.z = mesh.rotation.z;
        bb.receiveShadow = true;
        bb.userData.notPlan = true;
        this.roomGroup.add(bb);
      }
    }
    for (const w of room.walls) {
      const [ax, ay] = w.a, [bx, by] = w.b;
      const len = Math.hypot(bx - ax, by - ay);
      const edge = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(ax, ay, 0.004), new THREE.Vector3(bx, by, 0.004)]),
        new THREE.LineBasicMaterial({ color: 0x333333 }));
      this.roomGroup.add(edge);
      const tag = this._label(`W${w.id} · ${len.toFixed(2)} m`, "wall-label");
      const n = w.inward_normal || [0, 0];
      tag.position.set((ax + bx) / 2 - n[0] * 0.25, (ay + by) / 2 - n[1] * 0.25, 0.01);
      tag.userData.planOnly = true;
      this.roomGroup.add(tag);
    }
    // door leaves, open, and the doorways you can walk through between rooms
    for (const lf of doorLeaves(room)) {
      const leaf = new THREE.Mesh(new THREE.BoxGeometry(lf.width, lf.thick, lf.height),
        new THREE.MeshStandardMaterial({ color: lf.kind === "slide" ? 0x5d5953 : 0xeceae4, roughness: 0.55 }));
      leaf.position.set(lf.cx, lf.cy, lf.height / 2);
      leaf.rotation.z = lf.angle;
      leaf.castShadow = true;
      leaf.receiveShadow = true;
      leaf.userData.notPlan = true;
      this.roomGroup.add(leaf);
    }
    this.doorways = [];
    for (const op of room.openings) {
      const pts = op.polygon.map(([x, y, z]) => new THREE.Vector3(x, y, z));
      const color = op.kind === "window" ? 0x3c82c8 : 0xb46e28;
      const loop = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color }));
      loop.userData.planOnly = true;
      this.roomGroup.add(loop);
      const base = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(pts[0].x, pts[0].y, 0.004), new THREE.Vector3(pts[1].x, pts[1].y, 0.004)]),
        new THREE.LineBasicMaterial({ color, linewidth: 3 }));
      base.userData.planOnly = true;
      this.roomGroup.add(base);
      const tag = this._label(op.id.replace("_", " "), "op-label");
      tag.position.set((pts[0].x + pts[1].x) / 2, (pts[0].y + pts[1].y) / 2, op.kind === "window" ? op.top : 0.05);
      tag.userData.planOnly = true;
      this.roomGroup.add(tag);
      const w = room.walls.find((x) => x.id === op.wall);
      if (w && !useSplat) {
        this._buildOpening3D(op, w, trimMatFor(w.space));
      }
      if (op.kind === "door" && w) {
        const n = w.inward_normal || [0, 0];
        const [x0, y0] = [pts[0].x, pts[0].y], [x1, y1] = [pts[1].x, pts[1].y], d = 0.4;
        // into the next room, or (outside doors) only across the wall's thickness
        const mid = [(x0 + x1) / 2 - n[0] * d, (y0 + y1) / 2 - n[1] * d];
        const dOut = inAny(mid, polys) ? d : EXTERIOR;
        const rect = [[x0 - n[0] * dOut, y0 - n[1] * dOut], [x1 - n[0] * dOut, y1 - n[1] * dOut], [x1 + n[0] * d, y1 + n[1] * d], [x0 + n[0] * d, y0 + n[1] * d]];
        this.doorways.push(rect);
        // threshold: floor across the wall's thickness, under the room floors elsewhere
        const sill = new THREE.Mesh(new THREE.ShapeGeometry(new THREE.Shape(rect.map(([x, y]) => new THREE.Vector2(x, y)))),
          this._surface(finishOf(w.space).floor, "#d8ccb6"));
        sill.position.z = -0.002;
        sill.receiveShadow = true;
        this.roomGroup.add(sill);
      }
    }
    // Architectural features (bulkheads, columns, pipes, built-in shelves)
    for (const f of room.features || []) {
      const mat = new THREE.MeshStandardMaterial({ color: f.color || (f.kind === "pipe" ? "#55585e" : "#e2dfd8"), roughness: f.kind === "pipe" ? 0.4 : 0.85, metalness: f.kind === "pipe" ? 0.6 : 0.0 });
      const geo = f.kind === "pipe" ? new THREE.CylinderGeometry(Math.min(f.w, f.d) / 2, Math.min(f.w, f.d) / 2, f.h, 16) : new THREE.BoxGeometry(f.w, f.d, f.h);
      if (f.kind === "pipe") geo.rotateX(Math.PI / 2);
      const m = new THREE.Mesh(geo, mat);
      m.position.set(f.x, f.y, f.z + f.h / 2);
      m.rotation.z = ((f.yaw || 0) * Math.PI) / 180;
      m.castShadow = true;
      m.receiveShadow = true;
      m.userData.notPlan = f.z > 1.2;
      this.roomGroup.add(m);
    }
    this.wallCuts = [];
    if (useSplat) {
      const splat = new SplatMesh({ url: this.fileUrl(sceneId, room.splat) });
      if (splat.initialized) this._pendingAssets.push(splat.initialized);
      // dollhouse for the splat: from outside, a wall between you and its room is cut away
      const edit = new SplatEdit({ rgbaBlendMode: "multiply" });
      for (const w of room.walls || []) {
        const [ax, ay] = w.a, [bx, by] = w.b;
        const len = Math.hypot(bx - ax, by - ay);
        if (len < 0.05) continue;
        const h = w.height || room.ceiling_height;
        const box = new SplatEditSdf({ type: "box", opacity: 0 });
        box.position.set((ax + bx) / 2, (ay + by) / 2, h / 2);
        box.rotation.z = Math.atan2(by - ay, bx - ax);
        box.scale.set(len / 2 - 0.01, 0.07, h / 2 + 0.1); // half sizes
        box.visible = false;
        edit.add(box);
        const n = w.inward_normal || [0, 0];
        this.wallCuts.push({ box, out: [-n[0], -n[1]], c: [(ax + bx) / 2, (ay + by) / 2] });
      }
      splat.add(edit);
      this.roomGroup.add(splat);
      if (room.ceiling_splat) {  // ceilings only when walking through: from above they'd hide the rooms
        const ceil = new SplatMesh({ url: this.fileUrl(sceneId, room.ceiling_splat) });
        if (ceil.initialized) this._pendingAssets.push(ceil.initialized);
        ceil.userData.walkOnly = true;
        this.roomGroup.add(ceil);
      }
    }
    const [[minX, minY], [maxX, maxY]] = [room.bounds.min, room.bounds.max];
    this.bounds = { minX, maxX, minY, maxY };
    this.homeBounds = { ...this.bounds };
    this.splitLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      new THREE.LineBasicMaterial({ color: 0x1f6feb }));
    this.splitLine.visible = false;
    this.roomGroup.add(this.splitLine);
    const cx = (this.bounds.minX + this.bounds.maxX) / 2, cy = (this.bounds.minY + this.bounds.maxY) / 2;
    this.controls.target.set(cx, cy, 0.8);
    if (!this._placedCamera) {
      this.persp.position.set(cx - 0.2 * (this.bounds.maxX - this.bounds.minX), this.bounds.minY - 2.5, 4.2);
      this._placedCamera = true;
    }
    this.walkPos = new THREE.Vector3(cx, cy, EYE);
    this._fitOrtho();
    this.applyLighting(room.lighting);
  }

  /** Casings, closed door leaves, window glass + mullions, and blinds/curtains/shades. */
  _buildOpening3D(op, w, trimMat) {
    const dx = w.b[0] - w.a[0], dy = w.b[1] - w.a[1], len = Math.hypot(dx, dy) || 1;
    const ux = dx / len, uy = dy / len;
    const [nx, ny] = w.inward_normal || [0, 0];
    const cx = w.a[0] + ux * op.center, cy = w.a[1] + uy * op.center;
    const g = new THREE.Group();
    g.position.set(cx, cy, 0);
    g.rotation.z = Math.atan2(uy, ux);
    g.userData.notPlan = true;
    const cw = 0.065, ct = 0.018;
    const h = op.top - op.bottom;
    const zMid = (op.bottom + op.top) / 2;
    // Left, right, and head casings on the room face (+local y is inward normal? check sign)
    const cross = ux * ny - uy * nx;
    const inY = cross >= 0 ? 1 : -1;
    const casingParts = [
      [op.width + 2 * cw, ct, cw, 0, inY * ct / 2, op.top + cw / 2],
      [cw, ct, h, -op.width / 2 - cw / 2, inY * ct / 2, zMid],
      [cw, ct, h, op.width / 2 + cw / 2, inY * ct / 2, zMid],
    ];
    if (op.kind === "window") {
      casingParts.push([op.width + 2 * cw, ct + 0.025, 0.035, 0, inY * (ct + 0.025) / 2, op.bottom - 0.017]);
    }
    for (const [bw, bd, bh, px, py, pz] of casingParts) {
      const m = new THREE.Mesh(new THREE.BoxGeometry(bw, bd, bh), trimMat);
      m.position.set(px, py, pz);
      m.receiveShadow = true;
      g.add(m);
    }
    if (op.kind === "window") {
      const gm = new THREE.MeshStandardMaterial({ color: 0xe6eff7, emissive: 0xd8e6f4, emissiveIntensity: 0.65, roughness: 0.12, metalness: 0.05 });
      this.glassMats.push(gm);
      const pane = new THREE.Mesh(new THREE.BoxGeometry(op.width - 0.02, 0.012, h - 0.02), gm);
      pane.position.set(0, -inY * 0.035, zMid);
      g.add(pane);
      // Center mullion for wide windows
      if (op.width > 1.0) {
        const mul = new THREE.Mesh(new THREE.BoxGeometry(0.035, 0.025, h), trimMat);
        mul.position.set(0, -inY * 0.025, zMid);
        g.add(mul);
      }
      // Physical window portal RectAreaLight (softbox daylight gradient + grazing Fresnel floor reflection!)
      const p = LIGHT_PRESETS[this.lighting.preset] || LIGHT_PRESETS.day;
      const area = new THREE.RectAreaLight(0xf6f9ff, p.winArea ?? 5.8, op.width * 1.04, h * 1.04);
      area.position.set(0, inY * 0.12, zMid);
      area.lookAt(0, inY * 2.5, zMid - 0.35);
      g.add(area);
      this.windowLights.push(area);
      // Directional shadow-casting key light streaming inward through the window
      const spot = new THREE.SpotLight(0xfffaf2, p.winSpot ?? 11.5, 11.0, Math.PI * 0.44, 0.78, 1.3);
      spot.position.set(0, inY * 0.18, op.top - 0.08);
      spot.target.position.set(0, inY * 3.4, 0.25);
      spot.castShadow = true;
      spot.shadow.mapSize.set(2048, 2048);
      spot.shadow.bias = -0.0004;
      spot.shadow.normalBias = 0.025;
      spot.shadow.radius = 4;
      spot.visible = spot.intensity > 0.1;
      g.add(spot, spot.target);
      this.windowLights.push(spot);
    } else if (op.leaf) {
      const leafMat = new THREE.MeshStandardMaterial({ color: op.color || "#e6e2da", roughness: 0.65 });
      const leaf = new THREE.Mesh(new THREE.BoxGeometry(op.width - 0.02, 0.035, h - 0.01), leafMat);
      leaf.position.set(0, -inY * 0.03, zMid);
      leaf.receiveShadow = true;
      g.add(leaf);
    }
    // Window treatments: blinds, curtains, roman shade
    const tr = op.treatment;
    if (tr && tr.kind !== "none") {
      const trMat = new THREE.MeshStandardMaterial({
        color: tr.color || (tr.material === "wood" ? "#6d482d" : "#dcd6cc"),
        roughness: tr.material === "metal" ? 0.35 : tr.material === "wood" ? 0.55 : 0.92,
        metalness: tr.material === "metal" ? 0.6 : 0.0,
      });
      const open = Math.max(0, Math.min(1, tr.openness ?? 0.5));
      if (tr.kind === "blinds") {
        const drop = h * (1 - open * 0.85);
        const sw = Math.max(0.025, tr.slat_width_m || 0.05);
        const count = Math.max(2, Math.floor(drop / sw));
        const headrail = new THREE.Mesh(new THREE.BoxGeometry(op.width, 0.045, 0.04), trMat);
        headrail.position.set(0, inY * 0.01, op.top - 0.02);
        g.add(headrail);
        for (let i = 0; i < count; i++) {
          const slat = new THREE.Mesh(new THREE.BoxGeometry(op.width - 0.02, sw * 0.85, 0.005), trMat);
          slat.position.set(0, inY * 0.01, op.top - 0.05 - i * sw);
          slat.rotation.x = 0.25 + open * 0.9;
          slat.castShadow = true;
          g.add(slat);
        }
      } else if (tr.kind === "curtains") {
        // Pleated wavy backlit translucent sheer curtain panels (matches Cycles blender_render.py)
        const p = LIGHT_PRESETS[this.lighting.preset] || LIGHT_PRESETS.day;
        const cMat = new THREE.MeshStandardMaterial({
          color: tr.color || "#f2f3f5",
          emissive: new THREE.Color(0xeef3fa),
          emissiveIntensity: p.curtainGlow ?? 0.62,
          roughness: 0.90,
          metalness: 0.0,
          side: THREE.DoubleSide,
        });
        this.curtainMats.push(cMat);
        const spanW = op.width * 1.04;
        const closedSheer = open < 0.20;
        const zBot = closedSheer ? (op.bottom - 0.02) : 0.02;
        const zTop = op.top + 0.04;
        const nU = 64, nV = 6;
        const halfGap = closedSheer ? 0.010 : (spanW * 0.5 * open * 0.72);
        const panels = [[-spanW / 2, -halfGap], [halfGap, spanW / 2]];
        for (const [u0, u1] of panels) {
          if (u1 - u0 < 0.08) continue;
          const pos = [];
          const idx = [];
          for (let iv = 0; iv <= nV; iv++) {
            const zv = zBot + (zTop - zBot) * (iv / nV);
            for (let iu = 0; iu <= nU; iu++) {
              const t = iu / nU;
              const x = u0 + (u1 - u0) * t;
              const pleat = 0.024 * Math.sin(t * Math.PI * 22.0) + 0.006 * Math.sin(t * Math.PI * 6.0);
              const y = inY * (0.060 + pleat);
              pos.push(x, y, zv);
            }
          }
          for (let iv = 0; iv < nV; iv++) {
            for (let iu = 0; iu < nU; iu++) {
              const a = iv * (nU + 1) + iu;
              // Orient front-face normals inward toward the room (inY) so WebGLPathTracer emits from front faces
              if (inY > 0) idx.push(a, a + nU + 2, a + 1, a, a + nU + 1, a + nU + 2);
              else idx.push(a, a + 1, a + nU + 2, a, a + nU + 2, a + nU + 1);
            }
          }
          const geo = new THREE.BufferGeometry();
          geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
          geo.setIndex(idx);
          geo.computeVertexNormals();
          const mesh = new THREE.Mesh(geo, cMat);
          mesh.receiveShadow = true;
          g.add(mesh);
        }
      } else if (tr.kind === "roman_shade") {
        const drop = Math.max(0.18, h * (1 - open * 0.8));
        const shade = new THREE.Mesh(new THREE.BoxGeometry(op.width, 0.03, drop), trMat);
        shade.position.set(0, inY * 0.015, op.top - drop / 2);
        shade.castShadow = true;
        g.add(shade);
      }
    }
    this.roomGroup.add(g);
  }

  _fitOrtho() {
    if (!this.bounds) return;
    const { minX, maxX, minY, maxY } = this.bounds;
    const w = this.el.clientWidth || 1, h = this.el.clientHeight || 1;
    const pad = 0.8, rw = maxX - minX + 2 * pad, rh = maxY - minY + 2 * pad;
    const scale = Math.max(rw / w, rh / h);
    const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
    Object.assign(this.ortho, { left: -w * scale / 2, right: w * scale / 2, top: h * scale / 2, bottom: -h * scale / 2 });
    this.ortho.position.set(cx, cy, 30);
    this.ortho.lookAt(cx, cy, 0);
    this.ortho.updateProjectionMatrix();
  }

  /** A PBR material for a floor, wall or ceiling finish: { kind, color, texture, size_m, direction_deg, module_m }. */
  _surface(surf, fallback, extra = {}) {
    const { isWall = false, ...matExtra } = extra;
    let extMap = null;
    if (surf?.texture && this.sceneId && surf.kind !== "slats") {
      this._textures = this._textures || new Map();
      // floor_room_*.jpg draws planks vertically along V; direction_deg=90 means along world +Y (rot=0)
      const rot = isWall ? (surf.direction_deg === 0 ? 90 : 0) : ((surf.direction_deg || 0) - 90);
      const key = `${this.sceneId}/${surf.texture}@${surf.size_m || 1}@${rot}`;
      if (!this._textures.has(key)) {
        const p = new Promise((resolve) => {
          const t = new THREE.TextureLoader().load(this.fileUrl(this.sceneId, surf.texture), () => resolve(), undefined, () => resolve());
          t.wrapS = t.wrapT = THREE.RepeatWrapping;
          t.colorSpace = THREE.SRGBColorSpace;
          t.anisotropy = 8;
          t.repeat.set(1 / (surf.size_m || 1), 1 / (surf.size_m || 1));
          if (rot) t.rotation = (rot * Math.PI) / 180;
          this._textures.set(key, t);
        });
        this._pendingAssets.push(p);
      }
      extMap = this._textures.get(key);
    }
    const props = pbrProps(surf, fallback, extMap);
    if (!isWall && (surf?.kind === "wood" || surf?.kind === "tile")) {
      return new THREE.MeshPhysicalMaterial({ ...props, ...matExtra });
    }
    const { clearcoat, clearcoatRoughness, ...stdProps } = props;
    return new THREE.MeshStandardMaterial({ ...stdProps, ...matExtra });
  }

  _label(text, cls) {
    const div = document.createElement("div");
    div.className = cls;
    div.textContent = text;
    return new CSS2DObject(div);
  }

  // ---- objects ----------------------------------------------------------------
  setObjects(list) {
    const seen = new Set();
    list.forEach((o, i) => {
      seen.add(o.id);
      let rec = this.objects.get(o.id);
      const lt = o.effective_light;
      const key = JSON.stringify([o.asset, o.asset_kind, o.dims, o.asset_transform, o.color,
        lt ? [lt.mount, lt.aim, lt.kind, lt.beam_deg, lt.offset_z, lt.shade_color] : null]);
      if (rec && rec.key !== key) { this._dispose(rec); rec = null; }
      if (!rec) rec = this._build(o, i, key);
      rec.data = o;
      rec.index = i;
      this._applyPose(rec);
      const ext = extentOf(o);
      rec.label.element.innerHTML = `<b>${o.label ?? i + 1}</b> ${o.name}<span class="dim">${ext.w.toFixed(2)}×${ext.d.toFixed(2)}×${ext.h.toFixed(2)} m</span>`
        + (o.warnings?.some((w) => w.startsWith("size mismatch")) ? `<span class="warnbadge" title="${o.warnings.join("\n")}">size ±</span>` : "")
        + (o.locked ? `<span class="lockbadge">locked</span>` : "");
    });
    for (const [id, rec] of this.objects) if (!seen.has(id)) { this._dispose(rec); this.objects.delete(id); }
    this._syncLampLights();
    this._restyle();
    if (this.renderMode === "pathtrace") this._markPathTracerDirty();
  }

  _dispose(rec) {
    // CSS2D label elements live outside the WebGL scene; remove them explicitly.
    rec.group.traverse((o) => { if (o.isCSS2DObject) o.element.remove(); });
    this.objGroup.remove(rec.group);
  }

  _build(o, i, key) {
    // group: position + yaw.  tip: roll/pitch about the box center.  body: the canonical-frame object.
    const group = new THREE.Group();
    const tip = new THREE.Group();
    const body = new THREE.Group();
    body.position.z = -o.dims.h / 2;
    tip.add(body);
    group.add(tip);
    const geo = new THREE.BoxGeometry(o.dims.w, o.dims.d, o.dims.h);
    geo.translate(0, 0, o.dims.h / 2);
    const isBox = o.asset_kind === "box" || !o.asset;
    const color = new THREE.Color(o.color || PALETTE[i % PALETTE.length]);
    const isParamLight = isBox && !!o.effective_light;
    const box = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
      color, roughness: 0.8, transparent: true, opacity: (isBox && !isParamLight) ? (o.category === "rug" ? 0.6 : 0.92) : 0.0, depthWrite: isBox && !isParamLight,
    }));
    box.castShadow = isBox && !isParamLight && o.category !== "rug";
    box.receiveShadow = isBox && !isParamLight;
    box.visible = isBox && !isParamLight; // keep hidden for GLB/splat/parametric-light objects so GTAOPass doesn't occlude invisible hit-boxes!
    box.userData.id = o.id;
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineBasicMaterial({ color: 0x222222, transparent: true, opacity: (isBox && !isParamLight) ? 0.6 : 0.0 }));
    edges.visible = isBox && !isParamLight;
    // front marker: a thin bar on the +y face
    const front = new THREE.Mesh(new THREE.BoxGeometry(o.dims.w * 0.6, 0.02, 0.02), new THREE.MeshBasicMaterial({ color: 0x111111 }));
    front.position.set(0, o.dims.d / 2, 0.012);
    front.userData.planOnly = true;
    body.add(box, edges, front);
    if (o.asset_kind === "splat" && o.asset) {
      const sm = new SplatMesh({ url: this.fileUrl(this.sceneId, o.asset) });
      if (sm.initialized) this._pendingAssets.push(sm.initialized);
      body.add(sm);
    } else if (o.asset_kind === "mesh" && o.asset) {
      const p = new Promise((resolve) => {
        this.gltf.load(this.fileUrl(this.sceneId, o.asset), (g) => {
          const holder = new THREE.Group();
          if (o.asset_transform) {
            const m = new THREE.Matrix4();
            m.set(...o.asset_transform.flat()); // row-major
            holder.applyMatrix4(m);
          }
          const cat = (o.category || "").toLowerCase();
          const nonMetal = ["sofa", "bed", "chair", "desk", "storage", "decor", "table", "rug", "furniture"].includes(cat);
          g.scene.traverse((n) => {
            if (n.isMesh) {
              n.castShadow = o.category !== "rug";
              n.receiveShadow = true;
              const mats = Array.isArray(n.material) ? n.material : (n.material ? [n.material] : []);
              for (const m of mats) {
                if (nonMetal && !m.metalnessMap && (m.metalness ?? 0) > 0.35) {
                  m.metalness = 0.04;
                  m.roughness = Math.max(m.roughness ?? 0.72, cat === "decor" ? 0.40 : 0.68);
                }
                if ((cat === "sofa" || cat === "bed") && m.color) {
                  m.color.multiplyScalar(0.76);
                  m.roughness = Math.max(m.roughness ?? 0.9, 0.92);
                }
                m.needsUpdate = true;
              }
            }
          });
          holder.add(g.scene);
          body.add(holder);
          resolve();
        }, undefined, () => resolve());
      });
      this._pendingAssets.push(p);
    }
    const lights = [];
    const emissiveMats = [];
    let lampLight = null, lampBulb = null;
    if (o.effective_light) {
      const lt = o.effective_light;
      const cat = (o.category || "").toLowerCase();
      const mount = lt.mount || (o.support === "ceiling" ? "ceiling" : o.support?.startsWith("wall:") ? "wall" : "floor");
      const aim = lt.aim || (mount === "ceiling" ? "down" : mount === "wall" ? "up_down" : "omni");
      const col = kelvinToColor(lt.color_temp_k ?? 2700);
      const w = o.dims.w, d = o.dims.d, h = o.dims.h;
      const rMax = Math.min(w, d) / 2;

      // 1. Sleek parametric PBR fixture mesh when no GLB/splat asset is attached
      if (isParamLight) {
        const metalMat = new THREE.MeshStandardMaterial({ color: mount === "ceiling" && cat === "recessed_light" ? 0xf0eee8 : 0x2b2927, roughness: 0.35, metalness: 0.65 });
        const brassMat = new THREE.MeshStandardMaterial({ color: 0xb69358, roughness: 0.32, metalness: 0.78 });
        const shadeMat = new THREE.MeshStandardMaterial({
          color: lt.shade_color || "#f5ecd8",
          emissive: col.clone(),
          emissiveIntensity: 1.2,
          roughness: 0.78,
          metalness: 0.0,
          side: THREE.DoubleSide,
        });
        emissiveMats.push(shadeMat);

        if (mount === "ceiling" && (cat === "recessed_light" || cat === "ceiling_light" || h <= 0.18)) {
          // Flush-mount drum or recessed ceiling downlight trim + glowing frosted diffuser
          const rim = new THREE.Mesh(new THREE.CylinderGeometry(rMax, rMax, Math.max(0.02, h * 0.7), 24), metalMat);
          rim.rotation.x = Math.PI / 2;
          rim.position.z = h - Math.max(0.02, h * 0.7) / 2;
          const diff = new THREE.Mesh(new THREE.CylinderGeometry(rMax * 0.86, rMax * 0.86, Math.max(0.015, h * 0.5), 24), shadeMat);
          diff.rotation.x = Math.PI / 2;
          diff.position.z = Math.max(0.01, h * 0.25);
          body.add(rim, diff);
        } else if (mount === "ceiling") {
          // Hanging pendant: canopy + downrod + warm dome/drum shade
          const canopy = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 0.025, 16), metalMat);
          canopy.rotation.x = Math.PI / 2;
          canopy.position.z = h - 0.012;
          const shadeH = Math.min(0.28, h * 0.45);
          const rodH = Math.max(0.05, h - shadeH - 0.02);
          const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, rodH, 10), metalMat);
          rod.rotation.x = Math.PI / 2;
          rod.position.z = shadeH + rodH / 2;
          const shade = new THREE.Mesh(new THREE.CylinderGeometry(rMax * 0.75, rMax, shadeH, 24, 1, true), shadeMat);
          shade.rotation.x = Math.PI / 2;
          shade.position.z = shadeH / 2;
          const bulb = new THREE.Mesh(new THREE.SphereGeometry(Math.min(0.04, rMax * 0.3), 12, 12), shadeMat);
          bulb.position.z = shadeH * 0.45;
          body.add(canopy, rod, shade, bulb);
        } else if (mount === "wall") {
          // Architectural wall sconce: matte backplate + brass stand-off arm + vertical brass tube + glowing top/bottom caps
          const plate = new THREE.Mesh(new THREE.BoxGeometry(Math.min(0.08, w * 0.72), 0.016, Math.min(0.14, h * 0.44)), metalMat);
          plate.position.set(0, -d / 2 + 0.008, h / 2);
          const arm = new THREE.Mesh(new THREE.BoxGeometry(0.028, Math.max(0.04, d * 0.52), 0.028), brassMat);
          arm.position.set(0, -d * 0.14, h / 2);
          const tubeR = Math.min(0.042, w * 0.38);
          const tube = new THREE.Mesh(new THREE.CylinderGeometry(tubeR, tubeR, h * 0.88, 18), brassMat);
          tube.rotation.x = Math.PI / 2;
          tube.position.set(0, d * 0.12, h / 2);
          const capTop = new THREE.Mesh(new THREE.CylinderGeometry(tubeR * 0.92, tubeR * 0.92, 0.035, 16), shadeMat);
          capTop.rotation.x = Math.PI / 2;
          capTop.position.set(0, d * 0.12, h * 0.94);
          const capBot = new THREE.Mesh(new THREE.CylinderGeometry(tubeR * 0.92, tubeR * 0.92, 0.035, 16), shadeMat);
          capBot.rotation.x = Math.PI / 2;
          capBot.position.set(0, d * 0.12, h * 0.06);
          body.add(plate, arm, tube, capTop, capBot);
        } else if (cat === "floor_lamp" || h > 0.95) {
          // Floor lamp: weighted circular base + slender stem + glowing linen drum shade
          const base = new THREE.Mesh(new THREE.CylinderGeometry(rMax * 0.72, rMax * 0.78, 0.028, 24), metalMat);
          base.rotation.x = Math.PI / 2;
          base.position.z = 0.014;
          const shadeH = Math.min(0.36, h * 0.24);
          const stemH = Math.max(0.2, h - shadeH * 0.7);
          const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.011, 0.013, stemH, 12), brassMat);
          stem.rotation.x = Math.PI / 2;
          stem.position.z = stemH / 2 + 0.02;
          const shade = new THREE.Mesh(new THREE.CylinderGeometry(rMax * 0.88, rMax, shadeH, 24, 1, true), shadeMat);
          shade.rotation.x = Math.PI / 2;
          shade.position.z = h - shadeH / 2;
          shade.castShadow = false;
          body.add(base, stem, shade);
        } else {
          // Table / desk lamp: ceramic/brass base + warm linen shade
          const baseH = h * 0.48;
          const base = new THREE.Mesh(new THREE.CylinderGeometry(rMax * 0.42, rMax * 0.56, baseH, 20), brassMat);
          base.rotation.x = Math.PI / 2;
          base.position.z = baseH / 2;
          const shadeH = h * 0.52;
          const shade = new THREE.Mesh(new THREE.CylinderGeometry(rMax * 0.78, rMax, shadeH, 22, 1, true), shadeMat);
          shade.rotation.x = Math.PI / 2;
          shade.position.z = h - shadeH / 2;
          body.add(base, shade);
        }
      }

      // 2. Physical light emitter(s) matched to fixture mount & aim
      const bz = lt.offset_z ?? (mount === "ceiling" ? Math.max(0.01, h * 0.15) : mount === "wall" ? h * 0.5 : h * 0.78);
      const beamRad = Math.min(Math.PI / 2.08, ((lt.beam_deg ?? 110) * Math.PI) / 360);

      if (aim === "down") {
        const sp = new THREE.SpotLight(col, 0, 9.5, beamRad, 0.72, 1.55);
        sp.position.set(0, 0, Math.max(-0.02, bz - 0.02));
        sp.target.position.set(0, 0, -2.5);
        sp.castShadow = false;
        sp.shadow.mapSize.set(1024, 1024);
        sp.shadow.bias = -0.0005;
        sp.shadow.normalBias = 0.03;
        body.add(sp, sp.target);
        lights.push({ light: sp, weight: 1.45, canShadow: true });
        // Soft local fill right below the diffuser so upper walls & ceiling near fixture catch natural scatter
        const fill = new THREE.PointLight(col, 0, 5.5, 1.8);
        fill.position.set(0, 0, Math.max(-0.04, bz - 0.05));
        body.add(fill);
        lights.push({ light: fill, weight: 0.28, canShadow: false });
        lampLight = sp;
      } else if (aim === "up_down") {
        // Architectural wall sconce: dual opposing cones grazing up & down the wall!
        const spUp = new THREE.SpotLight(col, 0, 5.5, beamRad, 0.88, 1.6);
        spUp.position.set(0, d * 0.15, h * 0.92);
        spUp.target.position.set(0, d * 0.15 + 0.08, h + 1.8);
        const spDn = new THREE.SpotLight(col, 0, 5.5, beamRad, 0.88, 1.6);
        spDn.position.set(0, d * 0.15, h * 0.08);
        spDn.target.position.set(0, d * 0.15 + 0.08, -1.8);
        spDn.castShadow = false;
        const fill = new THREE.PointLight(col, 0, 4.5, 1.8);
        fill.position.set(0, d * 0.25, h * 0.5);
        body.add(spUp, spUp.target, spDn, spDn.target, fill);
        lights.push({ light: spUp, weight: 0.95, canShadow: false }, { light: spDn, weight: 0.95, canShadow: false }, { light: fill, weight: 0.22, canShadow: false });
        lampLight = spDn;
      } else if (aim === "up") {
        const sp = new THREE.SpotLight(col, 0, 7.0, beamRad, 0.82, 1.5);
        sp.position.set(0, 0, bz);
        sp.target.position.set(0, 0, bz + 2.2);
        body.add(sp, sp.target);
        lights.push({ light: sp, weight: 1.3, canShadow: false });
        lampLight = sp;
      } else if (aim === "forward") {
        const sp = new THREE.SpotLight(col, 0, 7.0, beamRad, 0.78, 1.55);
        sp.position.set(0, d * 0.2, bz);
        sp.target.position.set(0, 2.4, bz - 0.7);
        sp.castShadow = false;
        sp.shadow.mapSize.set(512, 512);
        body.add(sp, sp.target);
        lights.push({ light: sp, weight: 1.35, canShadow: true });
        lampLight = sp;
      } else {
        // Omnidirectional floor / table lamp inside shade
        const pt = new THREE.PointLight(col, 0, 8.5, 1.55);
        pt.position.set(0, 0, bz);
        pt.castShadow = false;
        pt.shadow.mapSize.set(512, 512);
        pt.shadow.bias = -0.001;
        pt.shadow.normalBias = 0.035;
        body.add(pt);
        lights.push({ light: pt, weight: 1.0, canShadow: mount === "floor" });
        lampLight = pt;
      }

      if (!isParamLight) {
        lampBulb = new THREE.Mesh(
          new THREE.SphereGeometry(Math.min(0.042, Math.max(0.02, rMax * 0.22)), 12, 12),
          new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.65 }),
        );
        lampBulb.position.set(0, 0, bz);
        body.add(lampBulb);
      }
    }
    const label = this._label("", "obj-label");
    label.position.set(0, 0, o.dims.h + 0.08);
    group.add(label);
    this.objGroup.add(group);
    const rec = { data: o, group, tip, box, edges, label, lampLight, lampBulb, lights, emissiveMats, key, isBox: isBox && !isParamLight };
    this.objects.set(o.id, rec);
    return rec;
  }

  _applyPose(rec) {
    const p = rec.data.pose;
    rec.group.position.set(p.x, p.y, p.z);
    rec.group.rotation.set(0, 0, (p.yaw * Math.PI) / 180);
    const ext = extentOf(rec.data);
    rec.tip.position.z = ext.h / 2;
    rec.tip.rotation.set(((p.pitch || 0) * Math.PI) / 180, ((p.roll || 0) * Math.PI) / 180, 0, "XYZ");
    rec.label.position.z = ext.h + 0.08;
  }

  setFlagged(ids) { this.flagged = new Set(ids); this._restyle(); }

  select(id) { this.selected = id; this._restyle(); }

  _restyle(live = new Set()) {
    for (const [id, rec] of this.objects) {
      const sel = id === this.selected, bad = this.showLabels && (this.flagged.has(id) || live.has(id));
      rec.edges.material.color.set(bad ? 0xd62828 : sel ? 0x1f6feb : 0x222222);
      rec.edges.material.opacity = sel || bad ? 1 : rec.isBox ? 0.6 : 0.0;
      rec.edges.visible = sel || bad || rec.isBox;
      rec.label.element.classList.toggle("sel", sel);
      rec.label.element.classList.toggle("bad", bad);
    }
  }

  // ---- views ------------------------------------------------------------------
  setMode(mode) {
    this.mode = mode;
    if (document.pointerLockElement) document.exitPointerLock();
    this.camera = mode === "plan" ? this.ortho : this.persp;
    this.controls.enabled = mode === "orbit";
    if (mode === "walk") {
      // Start in the first doorway looking at the room's center, as you would walk in.
      const { minX, maxX, minY, maxY } = this.bounds;
      const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
      const entry = entryDoor(this.room, (p) => inAny(p, this.polys));
      if (entry) {
        this.walkPos.set(entry.c[0] + entry.n[0] * 0.6, entry.c[1] + entry.n[1] * 0.6, EYE);
        this.walk.yaw = Math.atan2(entry.n[1], entry.n[0]);
      } else {
        this.walkPos.set(cx, cy, EYE);
        this.walk.yaw = 0;
      }
      this.walk.pitch = -0.25;
    }
    if (mode === "orbit") {
      this.persp.position.set(this.persp.position.x, this.persp.position.y, Math.max(this.persp.position.z, 2.5));
    }
    this.el.classList.toggle("plan", mode === "plan");
    if (this.renderMode === "pathtrace" && mode !== "plan") this._markPathTracerDirty();
  }

  _insideRoom(v) {
    return inAny([v.x, v.y], this.polys) || inAny([v.x, v.y], this.doorways || []);
  }

  /** Frame one space (or the whole home with null) in plan and orbit views. */
  focusSpace(space) {
    if (!space) this.bounds = { ...this.homeBounds };
    else {
      const xs = space.polygon.map((p) => p[0]), ys = space.polygon.map((p) => p[1]);
      this.bounds = { minX: Math.min(...xs), maxX: Math.max(...xs), minY: Math.min(...ys), maxY: Math.max(...ys) };
    }
    const { minX, maxX, minY, maxY } = this.bounds;
    const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2, size = Math.max(maxX - minX, maxY - minY);
    this.controls.target.set(cx, cy, 0.8);
    if (this.mode === "orbit") this.persp.position.set(cx - 0.3 * size, cy - 1.1 * size - 1, Math.max(3, size * 1.1));
    this._fitOrtho();
    for (const el of this.el.querySelectorAll(".space-label")) el.classList.toggle("sel", !!space && el.dataset.space === space.id);
  }

  /** Show draggable corner and edge handles for one space's outline (plan view). */
  editOutline(space, onChange) {
    if (this.outlineDrag) return; // a live update arrived mid-drag: keep the handles you hold
    if (this.outlineEdit) { this.roomGroup.remove(this.outlineEdit.group); this.outlineEdit = null; }
    if (!space) return;
    const group = new THREE.Group();
    const poly = space.polygon.map((p) => [...p]);
    const handles = [];
    const mk = (color, size) => new THREE.Mesh(new THREE.BoxGeometry(size, size, 0.02), new THREE.MeshBasicMaterial({ color }));
    poly.forEach((p, i) => {
      const h = mk(0x1f6feb, 0.16);
      h.userData = { kind: "vertex", i };
      handles.push(h);
      group.add(h);
      const e = mk(0xffffff, 0.12);
      e.material.color.set(0x1f6feb); e.material.transparent = true; e.material.opacity = 0.55;
      e.userData = { kind: "edge", i };
      handles.push(e);
      group.add(e);
    });
    const line = new THREE.LineLoop(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x1f6feb }));
    group.add(line);
    this.roomGroup.add(group);
    this.outlineEdit = { space, poly, handles, line, group, onChange };
    this._layoutOutline();
  }

  _layoutOutline() {
    const { poly, handles, line } = this.outlineEdit;
    for (const h of handles) {
      const { kind, i } = h.userData;
      const a = poly[i], b = poly[(i + 1) % poly.length];
      if (kind === "vertex") h.position.set(a[0], a[1], 0.05);
      else h.position.set((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 0.05);
    }
    line.geometry.setFromPoints(poly.map(([x, y]) => new THREE.Vector3(x, y, 0.04)));
  }

  _outlineDown(e) {
    if (!this.outlineEdit) return false;
    this._ray(e);
    const hit = this.raycaster.intersectObjects(this.outlineEdit.handles, false)[0];
    if (!hit) return false;
    const p = this._floorPoint(e);
    this.outlineDrag = { ...hit.object.userData, start: p, poly0: this.outlineEdit.poly.map((q) => [...q]) };
    this.controls.enabled = false;
    this.renderer.domElement.setPointerCapture(e.pointerId);
    return true;
  }

  _outlineMove(e) {
    const d = this.outlineDrag;
    const p = this._floorPoint(e);
    if (!p) return;
    const snap = (v) => Math.round(v * 20) / 20;
    const poly = this.outlineEdit.poly, n = poly.length;
    const dx = p.x - d.start.x, dy = p.y - d.start.y;
    if (d.kind === "vertex") {
      poly[d.i] = [snap(d.poly0[d.i][0] + dx), snap(d.poly0[d.i][1] + dy)];
    } else {
      // slide the edge along its normal, keeping its direction (walls stay square)
      const a = d.poly0[d.i], b = d.poly0[(d.i + 1) % n];
      const len = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
      const nx = -(b[1] - a[1]) / len, ny = (b[0] - a[0]) / len;
      let t = dx * nx + dy * ny;
      if (Math.abs(nx) < 1e-6 || Math.abs(ny) < 1e-6) t = Math.round(t * 20) / 20;
      poly[d.i] = [a[0] + nx * t, a[1] + ny * t];
      poly[(d.i + 1) % n] = [b[0] + nx * t, b[1] + ny * t];
    }
    this._layoutOutline();
  }

  _outlineUp() {
    const d = this.outlineDrag;
    this.outlineDrag = null;
    this.controls.enabled = this.mode === "orbit";
    const poly = this.outlineEdit.poly;
    const changed = poly.some((q, i) => q[0] !== d.poly0[i][0] || q[1] !== d.poly0[i][1]);
    if (changed) this.outlineEdit.onChange(poly.map(([x, y]) => [Math.round(x * 1000) / 1000, Math.round(y * 1000) / 1000]));
  }

  /** Next click on the floor reports a point; a guide line shows where an x/y split would go. */
  startPick(axis) { this.pickMode = { axis }; this.el.classList.add("picking"); }
  cancelPick() { this.pickMode = null; this.splitLine.visible = false; this.el.classList.remove("picking"); }

  _syncVisibilityForMode() {
    for (const rec of this.objects.values()) {
      rec.label.visible = this.showLabels;
      rec.group.traverse((o) => { if (o.userData.planOnly) o.visible = this.mode === "plan"; });
    }
    this.roomGroup.traverse((o) => {
      if (o.userData.planOnly) o.visible = this.mode === "plan" && this.showLabels;
      else if (o.userData.walkOnly) o.visible = this.mode === "walk";
      else if (o.userData.notPlan) o.visible = this.mode !== "plan";
      else if (o.userData.notWalk) o.visible = this.mode !== "walk" && this.showLabels;
    });
    const cam = this.camera.position;
    const useSplat = this.shellMode === "splat" && !!this.room?.splat;
    if (this.spark) this.spark.visible = useSplat;
    for (const { box, out, c } of this.wallCuts || []) {
      box.visible = this.mode === "orbit" && out[0] * (cam.x - c[0]) + out[1] * (cam.y - c[1]) > 0;
    }
    for (const m of this.wallMeshes || []) {
      const { out, c, mats } = m.userData.wall;
      const near = this.mode === "orbit" && out[0] * (cam.x - c[0]) + out[1] * (cam.y - c[1]) > 0;
      const want = near || useSplat ? mats.faded : mats.solid;
      if (m.material !== want) m.material = want;
    }
    return useSplat;
  }

  _tick() {
    this.timer.update();
    const dt = Math.min(this.timer.getDelta(), 0.05);
    let walkMoved = false;
    if (this.mode === "walk" && !this.fixedCamera) {
      const k = this.walk.keys, sp = 1.4 * dt;
      const f = new THREE.Vector3(Math.cos(this.walk.yaw), Math.sin(this.walk.yaw), 0);
      const r = new THREE.Vector3(Math.sin(this.walk.yaw), -Math.cos(this.walk.yaw), 0);
      const next = this.walkPos.clone();
      if (k.has("KeyW") || k.has("ArrowUp")) { next.addScaledVector(f, sp); walkMoved = true; }
      if (k.has("KeyS") || k.has("ArrowDown")) { next.addScaledVector(f, -sp); walkMoved = true; }
      if (k.has("KeyD") || k.has("ArrowRight")) { next.addScaledVector(r, sp); walkMoved = true; }
      if (k.has("KeyA") || k.has("ArrowLeft")) { next.addScaledVector(r, -sp); walkMoved = true; }
      if (!this.room || this._insideRoom(next)) this.walkPos.copy(next);
      this.persp.position.copy(this.walkPos);
      const look = new THREE.Vector3(Math.cos(this.walk.yaw) * Math.cos(this.walk.pitch), Math.sin(this.walk.yaw) * Math.cos(this.walk.pitch), Math.sin(this.walk.pitch));
      this.persp.lookAt(this.walkPos.clone().add(look));
      if (walkMoved && this.renderMode === "pathtrace" && this.pathTracer && this._ptReady) {
        this.pathTracer.updateCamera();
      }
    } else if (this.mode === "orbit" && !this.fixedCamera) {
      this.controls.update();
    }
    const useSplat = this._syncVisibilityForMode();
    if (this.renderMode === "pathtrace" && this.pathTracer && this._ptReady && this.camera === this.persp && !useSplat && !this.drag) {
      const spp = Math.floor(this.pathTracer.samples);
      if (spp < this._ptMaxSamples) {
        this.pathTracer.renderSample();
        const nextSpp = Math.floor(this.pathTracer.samples);
        if (nextSpp !== this._ptLastReported) {
          this._ptLastReported = nextSpp;
          this.onPathTraceStatus?.({
            active: true,
            building: false,
            samples: nextSpp,
            maxSamples: this._ptMaxSamples,
            done: nextSpp >= this._ptMaxSamples,
          });
        }
      }
    } else if (this.composer && this.camera === this.persp && !useSplat) {
      this.renderer.resetState();
      this.renderPass.camera = this.camera;
      if (this.gtaoPass) this.gtaoPass.camera = this.camera;
      this.composer.render();
      this.renderer.resetState();
    } else {
      this.renderer.render(this.scene, this.camera);
    }
    this.labels.render(this.scene, this.camera);
  }

  // ---- picking and dragging -----------------------------------------------------
  _ray(e) {
    const r = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(this.pointer, this.camera);
  }

  _pick(e) {
    this._ray(e);
    const recs = [...this.objects.values()];
    for (const r of recs) r.box.visible = true;
    const hits = this.raycaster.intersectObjects(recs.map((r) => r.box), false);
    for (const r of recs) r.box.visible = r.isBox;
    // prefer things that are not rugs when stacked
    hits.sort((a, b) => (this.objects.get(a.object.userData.id).data.category === "rug") - (this.objects.get(b.object.userData.id).data.category === "rug") || a.distance - b.distance);
    return hits[0]?.object.userData.id ?? null;
  }

  _floorPoint(e, z = 0) {
    this._ray(e);
    const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -z);
    const p = new THREE.Vector3();
    return this.raycaster.ray.intersectPlane(plane, p) ? p : null;
  }

  _down(e) {
    if (this.mode === "walk" || e.button !== 0) return;
    if (this.pickMode) {
      const p = this._floorPoint(e);
      const axis = this.pickMode.axis;
      this.cancelPick();
      if (p) this.onFloorPick?.({ x: p.x, y: p.y, axis });
      return;
    }
    if (this._outlineDown(e)) return;
    const id = this._pick(e);
    this.onSelect(id);
    if (!id) return;
    const rec = this.objects.get(id);
    if (rec.data.support !== "floor" && !rec.data.support.startsWith("wall")) {
      // stacked objects move with their support; still allow nudging on it
    }
    const p = this._floorPoint(e, rec.data.pose.z);
    if (!p) return;
    this.drag = { id, start: p, pose0: { ...rec.data.pose }, moved: false };
    this.controls.enabled = false;
    this.renderer.domElement.setPointerCapture(e.pointerId);
  }

  _move(e) {
    if (this.outlineDrag) { this._outlineMove(e); return; }
    if (this.pickMode) {
      const p = this._floorPoint(e);
      if (!p) return;
      const { minX, maxX, minY, maxY } = this.homeBounds;
      const at = Math.round((this.pickMode.axis === "x" ? p.x : p.y) * 20) / 20; // 5 cm steps
      const a = this.pickMode.axis === "x" ? [at, minY - 0.3] : [minX - 0.3, at];
      const b = this.pickMode.axis === "x" ? [at, maxY + 0.3] : [maxX + 0.3, at];
      this.splitLine.geometry.setFromPoints([new THREE.Vector3(a[0], a[1], 0.02), new THREE.Vector3(b[0], b[1], 0.02)]);
      this.splitLine.visible = true;
      this.pickMode.at = at;
      return;
    }
    if (!this.drag) return;
    const rec = this.objects.get(this.drag.id);
    const p = this._floorPoint(e, this.drag.pose0.z);
    if (!p) return;
    rec.data.pose.x = this.drag.pose0.x + (p.x - this.drag.start.x);
    rec.data.pose.y = this.drag.pose0.y + (p.y - this.drag.start.y);
    this.drag.moved = Math.hypot(p.x - this.drag.start.x, p.y - this.drag.start.y) > 0.005;
    this._applyPose(rec);
    // carry dependents visually
    for (const dep of this.objects.values()) {
      if (dep.data.support === rec.data.id) {
        dep.group.position.x = dep.data.pose.x + (rec.data.pose.x - this.drag.pose0.x);
        dep.group.position.y = dep.data.pose.y + (rec.data.pose.y - this.drag.pose0.y);
      }
    }
    const others = [...this.objects.values()].map((r) => r.data);
    const hits = liveConflicts(rec.data, others, this.polys);
    this._restyle(new Set(hits.length ? [rec.data.id, ...hits.map((h) => h.id)] : []));
  }

  _up() {
    if (this.outlineDrag) { this._outlineUp(); return; }
    if (!this.drag) return;
    const d = this.drag;
    this.drag = null;
    this.controls.enabled = this.mode === "orbit";
    if (d.moved) {
      const rec = this.objects.get(d.id);
      this.onMoveEnd(d.id, { x: rec.data.pose.x, y: rec.data.pose.y });
      if (this.renderMode === "pathtrace") this._markPathTracerDirty();
    }
  }

  focus(id) {
    const rec = this.objects.get(id);
    if (!rec || this.mode !== "orbit") return;
    this.controls.target.set(rec.data.pose.x, rec.data.pose.y, rec.data.pose.z + extentOf(rec.data).h / 2);
  }

  footprintOf(id) {
    const rec = this.objects.get(id);
    return rec ? footprint(rec.data.pose, extentOf(rec.data)) : null;
  }
}
