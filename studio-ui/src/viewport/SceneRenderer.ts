// WebGL view of the simulated world. The daemon describes the bodies once
// (sim.scene.get) and then streams link poses; this file only draws them.
// Nothing here is animated by hand: the fingers, like everything else, are
// where the physics says they are. The sim is Z-up and in metres, and so is
// this scene.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { holedPrismGeometry, latheGeometry, threadGeometry, washerGeometry, wireGeometry } from "./hardwareGeometry";
import { ManualGizmo } from "./ManualGizmo";
import type { DragPhase, GizmoColors, GizmoHint, GizmoPose, SnapTarget } from "./ManualGizmo";
import type { Poses, SceneBody, SceneDesc, SceneShape, Welds } from "../types";

export type { DragPhase, GizmoHint, GizmoPose, SnapTarget };
export type ViewPreset = "orbit" | "top" | "side" | "front";
export type ViewportTheme = "dark" | "light";

export type FrameMeta = {
  target: number[] | null;
  success: boolean;
  /** Where the welding arc lands right now, if it is lit. */
  arc?: number[] | null;
};

/** A thing in the world the pointer can rest on or pick. */
type Pickable = { body: SceneBody; groups: THREE.Group[] };

type Sample = { at: number; poses: Poses };

type ThemeColors = {
  background: number;
  grid: number;
  gridOpacity: number;
  marker: number;
  exposure: number;
  gizmo: GizmoColors;
};

const THEMES: Record<ViewportTheme, ThemeColors> = {
  dark: {
    background: 0x141414,
    grid: 0xffffff,
    gridOpacity: 0.055,
    marker: 0x8d8d8a,
    exposure: 1.0,
    gizmo: { rest: 0xededec, active: 0xf26a1f, limit: 0xe0a030 },
  },
  light: {
    background: 0xeeeeec,
    grid: 0x000000,
    gridOpacity: 0.07,
    marker: 0x7a7a76,
    exposure: 1.05,
    gizmo: { rest: 0x1c1c1b, active: 0xe8590c, limit: 0xb97a0a },
  },
};

const SUCCESS = 0x3fb97f;
const BEAD_RADIUS = 0.0026; // a weld bead, as drawn
const BEAD_COOLING = 1400; // ms a fresh bead glows for
const CLICK_SLOP = 4; // px the pointer may wander and still count as a click
// The views look at the middle of the working volume, close enough that the
// gripper and what it holds are the subject and the table edge is context.
const FOCUS = new THREE.Vector3(0.42, 0, 0.6);

const PRESETS: Record<ViewPreset, THREE.Vector3> = {
  orbit: new THREE.Vector3(2.175, -1.833, 1.762),
  top: new THREE.Vector3(0.42, -0.003, 3.5),
  side: new THREE.Vector3(0.42, -3.3, 0.88),
  front: new THREE.Vector3(3.7, 0, 0.96),
};

const BASE_FOV = 32;
// The wrist camera's optical frame looks along +Z with +Y down; a three.js
// camera looks along -Z with +Y up. Half a turn about X converts one to the other.
const OPTICAL_TO_CAMERA = new THREE.Quaternion(1, 0, 0, 0);

function ease(t: number) {
  return 1 - Math.pow(1 - t, 3);
}

/** A capped cylinder along Z with softened rims, so edges catch the light. */
function cylinderGeometry(radius: number, length: number) {
  const bevel = Math.min(0.004, radius * 0.25, length * 0.25);
  const half = length / 2;
  const pts: THREE.Vector2[] = [new THREE.Vector2(0, -half), new THREE.Vector2(radius - bevel, -half)];
  const arc = 5;
  for (let i = 1; i <= arc; i++) {
    const a = (i / arc) * (Math.PI / 2);
    pts.push(new THREE.Vector2(radius - bevel + Math.sin(a) * bevel, -half + bevel - Math.cos(a) * bevel));
  }
  for (let i = 1; i <= arc; i++) {
    const a = (i / arc) * (Math.PI / 2);
    pts.push(new THREE.Vector2(radius - bevel + Math.cos(a) * bevel, half - bevel + Math.sin(a) * bevel));
  }
  pts.push(new THREE.Vector2(0, half));
  const geo = new THREE.LatheGeometry(pts, 56);
  geo.rotateX(Math.PI / 2);
  return geo;
}

function boxGeometry(extents: number[]) {
  const [x, y, z] = extents;
  const smallest = Math.min(x, y, z);
  if (smallest < 0.008) return new THREE.BoxGeometry(x, y, z);
  return new RoundedBoxGeometry(x, y, z, 3, Math.min(0.005, smallest * 0.12));
}

/** A round wall along Z: what a cup, a pipe or a washer is drawn as. */
function tubeGeometry(outer: number, inner: number, length: number) {
  const half = length / 2;
  const bevel = Math.min(0.0015, (outer - inner) * 0.3, length * 0.25);
  const pts = [
    new THREE.Vector2(inner, -half + bevel),
    new THREE.Vector2(inner + bevel, -half),
    new THREE.Vector2(outer - bevel, -half),
    new THREE.Vector2(outer, -half + bevel),
    new THREE.Vector2(outer, half - bevel),
    new THREE.Vector2(outer - bevel, half),
    new THREE.Vector2(inner + bevel, half),
    new THREE.Vector2(inner, half - bevel),
    new THREE.Vector2(inner, -half + bevel),
  ];
  const geo = new THREE.LatheGeometry(pts, 64);
  geo.rotateX(Math.PI / 2);
  // A lathe shades its profile as one smooth curve; a tube has hard edges.
  const flat = geo.toNonIndexed();
  geo.dispose();
  flat.computeVertexNormals();
  return flat;
}

/**
 * A prism (the same outline top and bottom) or a cone (to a point) along Z.
 * The simulator puts the first corner of an even prism half a side round from
 * +X, so that two flats face along X, and of an odd one on +Y.
 */
function facetedGeometry(top: number, bottom: number, length: number, sides: number, firstCorner: number) {
  const geo = new THREE.CylinderGeometry(top, bottom, length, sides, 1, false, firstCorner + Math.PI / 2);
  geo.rotateX(Math.PI / 2);
  const flat = geo.toNonIndexed();
  geo.dispose();
  flat.computeVertexNormals();
  return flat;
}

function meshGeometry(vertices: number[], indices: number[]) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
  geo.setIndex(indices);
  const flat = geo.toNonIndexed();
  geo.dispose();
  flat.computeVertexNormals();
  return flat;
}

/** A soft round glow, for the welding arc. */
function glowTexture() {
  const size = 128;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    const g = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
    g.addColorStop(0, "rgba(255,255,255,1)");
    g.addColorStop(0.12, "rgba(214,232,255,0.95)");
    g.addColorStop(0.35, "rgba(120,170,255,0.32)");
    g.addColorStop(1, "rgba(80,120,255,0)");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, size, size);
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

export class SceneRenderer {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(BASE_FOV, 1, 0.02, 40);
  private wristCamera = new THREE.PerspectiveCamera(62, 4 / 3, 0.01, 10);
  private controls: OrbitControls;
  private ground: THREE.Mesh;
  private grid: THREE.GridHelper;
  private world = new THREE.Group();
  private marker: THREE.Mesh;

  private links = new Map<string, THREE.Group[]>();
  private pickables = new Map<string, Pickable>();
  private toolLink: THREE.Group | null = null;
  private cameraLink: THREE.Group | null = null;
  private materials = new Map<string, THREE.Material>();
  private geometries: THREE.BufferGeometry[] = [];

  private samples: Sample[] = [];
  private meta: FrameMeta = { target: null, success: false };
  private theme: ViewportTheme = "dark";

  // Manual control: the handle, where it should be, and a plumb line under the tool.
  private gizmo: ManualGizmo;
  private manualGoal: GizmoPose | null = null;
  private plumb: THREE.Line;
  private footprint: THREE.Mesh;
  private tableTop = 0.42;
  private tableLink: THREE.Group | null = null;
  private tableBox: THREE.Box2 | null = null;

  // Welding: the seam to follow, the beads laid so far and the arc itself.
  private weldParts: THREE.Object3D[] = [];
  private weldGeometries: THREE.BufferGeometry[] = [];
  private beadBorn: number[] = [];
  private hotBeads: { mesh: THREE.InstancedMesh; first: number; count: number }[] = [];
  private arcGlow: THREE.Sprite;
  private arcLight: THREE.PointLight;
  private beadMaterial = new THREE.MeshStandardMaterial({ color: 0x8e9096, roughness: 0.42, metalness: 1 });
  private hotMaterial = new THREE.MeshBasicMaterial({
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    toneMapped: false,
  });
  private seamMaterial = new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, toneMapped: false });

  // Pointing at things in the world.
  private hovered: string | null = null;
  private selected: string | null = null;
  private brackets: THREE.LineSegments | null = null;
  private bracketMaterial = new THREE.LineBasicMaterial({ transparent: true, opacity: 0.9, depthTest: false, toneMapped: false });
  private pointerAt: { x: number; y: number } | null = null;
  private pointerMoved = false;
  private press: { x: number; y: number; id: number } | null = null;
  private raycaster = new THREE.Raycaster();

  private wristCanvas: HTMLCanvasElement | null = null;
  private raf = 0;
  private lastFrame = performance.now();
  private flight: { from: THREE.Vector3; to: THREE.Vector3; start: number } | null = null;
  private resizeObserver: ResizeObserver;
  private disposed = false;
  private host: HTMLElement;

  /** Called when the user starts orbiting by hand. */
  onUserOrbit: (() => void) | null = null;
  /** The pointer rests on a thing in the world (or on nothing). */
  onObjectHover: ((body: SceneBody | null, x: number, y: number) => void) | null = null;
  /** A thing was clicked, or empty space was (null). */
  onObjectPick: ((name: string | null) => void) | null = null;
  /** Building: a thing was dragged across the table and let go at (x, y), where its middle now is. */
  onBuildDrop: ((name: string, x: number, y: number) => void) | null = null;

  // Building a scenario: things are dragged about by hand, and the arm's reach is drawn on the table.
  private building = false;
  private reachMark: THREE.LineLoop | null = null;
  private carry: {
    name: string;
    id: string;
    pointerId: number;
    /** Height of the plane the pointer slides on, and where on it the thing was taken. */
    z: number;
    from: THREE.Vector3;
    /** Where the thing's middle was, and how far it has been carried since. */
    origin: THREE.Vector3;
    shift: THREE.Vector3;
    moved: boolean;
    /** Let go: it stays where it was put until the world is built again. */
    dropped: number | null;
  } | null = null;

  constructor(host: HTMLElement) {
    this.host = host;
    THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
    this.camera.up.set(0, 0, 1);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    // Filtered shadows. (three.js has dropped PCFSoftShadowMap and warns on every load if it is asked for.)
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.domElement.className = "viewport-canvas";
    host.appendChild(this.renderer.domElement);

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.55;
    pmrem.dispose();

    const key = new THREE.DirectionalLight(0xffffff, 2.0);
    key.position.set(1.6, -1.4, 3.2);
    key.target.position.set(0.5, 0, 0.4);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.camera.left = -1.5;
    key.shadow.camera.right = 1.5;
    key.shadow.camera.top = 1.5;
    key.shadow.camera.bottom = -1.5;
    key.shadow.camera.near = 0.5;
    key.shadow.camera.far = 8;
    key.shadow.bias = -0.0002;
    key.shadow.normalBias = 0.012;
    key.shadow.radius = 5;
    this.scene.add(key, key.target);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x444444, 0.35));

    this.ground = new THREE.Mesh(
      new THREE.CircleGeometry(14, 64),
      new THREE.MeshStandardMaterial({ roughness: 1, metalness: 0 }),
    );
    this.ground.receiveShadow = true;
    this.scene.add(this.ground);

    this.grid = new THREE.GridHelper(12, 48);
    this.grid.rotation.x = Math.PI / 2;
    this.grid.position.z = 0.001;
    const gridMat = this.grid.material as THREE.LineBasicMaterial;
    gridMat.transparent = true;
    gridMat.depthWrite = false;
    gridMat.vertexColors = false;
    this.scene.add(this.grid);

    this.scene.add(this.world);

    this.marker = new THREE.Mesh(
      new THREE.RingGeometry(0.05, 0.054, 72),
      new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.9, depthWrite: false, toneMapped: false }),
    );
    this.marker.visible = false;
    this.marker.renderOrder = 2;
    this.scene.add(this.marker);

    // A plumb line from the tool to whatever is under it, and a small ring
    // where it lands: in a perspective view that is the only honest way to
    // see what the gripper is above.
    const guide = new THREE.LineBasicMaterial({ transparent: true, opacity: 0.4, depthWrite: false, toneMapped: false });
    this.plumb = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, -1)]),
      guide,
    );
    this.plumb.visible = false;
    this.plumb.renderOrder = 3;
    this.footprint = new THREE.Mesh(
      new THREE.RingGeometry(0.009, 0.0115, 40),
      new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.5, depthWrite: false, toneMapped: false }),
    );
    this.footprint.visible = false;
    this.footprint.renderOrder = 3;
    this.scene.add(this.plumb, this.footprint);

    this.camera.position.copy(PRESETS.orbit);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.copy(FOCUS);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.09;
    this.controls.minDistance = 0.12; // close enough to read the thread on an M6 screw
    this.controls.maxDistance = 8;
    this.controls.minPolarAngle = 0.001;
    this.controls.maxPolarAngle = Math.PI / 2 - 0.02;
    this.controls.zoomSpeed = 0.7;
    this.controls.zoomToCursor = true; // zoom in on what you point at
    this.controls.addEventListener("start", () => {
      this.flight = null;
      this.onUserOrbit?.();
    });
    this.controls.update();

    this.gizmo = new ManualGizmo(host, this.renderer.domElement, this.camera);
    this.scene.add(this.gizmo.root);

    // The arc: a small hard light with a glow around it. Both are in the
    // world, so the wrist camera sees them too.
    this.arcGlow = new THREE.Sprite(
      new THREE.SpriteMaterial({ map: glowTexture(), blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false }),
    );
    this.arcGlow.visible = false;
    this.arcGlow.renderOrder = 6;
    this.arcLight = new THREE.PointLight(0xcfe0ff, 0, 0.45, 2);
    this.scene.add(this.arcGlow, this.arcLight);

    const canvas = this.renderer.domElement;
    canvas.addEventListener("pointermove", this.onPointerMove);
    canvas.addEventListener("pointerleave", this.onPointerLeave);
    canvas.addEventListener("pointerdown", this.onPointerDown);
    canvas.addEventListener("pointerup", this.onPointerUp);
    // Capture phase on the host: a press on a thing that is being built never reaches the orbit controls.
    host.addEventListener("pointerdown", this.onBuildDown, true);
    canvas.addEventListener("pointercancel", this.onBuildCancel);

    this.setTheme("dark");
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(host);
    this.resize();
    this.raf = requestAnimationFrame(this.frame);
  }

  // ---- inputs ----

  setTheme(theme: ViewportTheme) {
    this.theme = theme;
    const c = THEMES[theme];
    this.scene.background = new THREE.Color(c.background);
    this.scene.fog = new THREE.Fog(c.background, 6, 14);
    (this.ground.material as THREE.MeshStandardMaterial).color.set(c.background);
    const gridMat = this.grid.material as THREE.LineBasicMaterial;
    gridMat.color.set(c.grid);
    gridMat.opacity = c.gridOpacity;
    this.renderer.toneMappingExposure = c.exposure;
    this.gizmo.setColors(c.gizmo);
    (this.plumb.material as THREE.LineBasicMaterial).color.set(c.gizmo.rest);
    (this.footprint.material as THREE.MeshBasicMaterial).color.set(c.gizmo.rest);
    this.bracketMaterial.color.set(c.gizmo.rest);
    if (this.reachMark) (this.reachMark.material as THREE.LineDashedMaterial).color.set(c.gizmo.rest);
    this.paintSeams();
  }

  setWristCanvas(canvas: HTMLCanvasElement | null) {
    this.wristCanvas = canvas;
  }

  setView(preset: ViewPreset) {
    this.flight = { from: this.camera.position.clone(), to: PRESETS[preset].clone(), start: performance.now() };
    this.controls.target.copy(FOCUS);
  }

  setScene(desc: SceneDesc | null) {
    this.clearWorld();
    this.carry = null;
    if (!desc) return;

    this.tableTop = desc.table_top ?? 0.42;
    this.gizmo.tableTop = this.tableTop;
    this.wristCamera.fov = desc.camera_fov ?? 62;
    this.wristCamera.updateProjectionMatrix();

    // Only the gripper's fingers hang below the tool centre point.
    this.gizmo.fingertip = (desc.head?.type ?? "gripper") === "gripper" ? 0.025 : 0;
    this.gizmo.toolName = (desc.head?.title ?? "gripper").toLowerCase();

    const toolLinks = new Set(desc.tool_links ?? []);
    const toolParts: THREE.Object3D[] = [];
    for (const body of desc.bodies) {
      const groups: THREE.Group[] = [];
      const zone = body.category === "zone";
      for (const link of body.links) {
        const group = new THREE.Group();
        group.name = link.name;
        for (const shape of link.shapes) {
          const mesh = zone ? this.buildZone(shape) : this.buildShape(shape, body.kind);
          if (mesh) group.add(mesh);
        }
        this.world.add(group);
        groups.push(group);
        if (body.kind === "robot") {
          if (link.name === desc.ee_link) this.toolLink = group;
          if (link.name === desc.camera_link) this.cameraLink = group;
          if (toolLinks.has(link.name)) toolParts.push(group);
        }
      }
      this.links.set(String(body.id), groups);
      if (body.kind === "object" && !zone) this.pickables.set(body.name, { body, groups });
      if (body.kind === "table") {
        this.tableLink = groups[0] ?? null;
        this.tableBox = this.tableExtent(body.links[0]?.shapes[0]);
      }
    }
    this.gizmo.bodies = toolParts;
    this.setSelected(this.selected);
  }

  /** The seams of the scene and the beads on them (sim.welds.get), or null where nothing welds. */
  setWelds(welds: Welds | null) {
    const now = performance.now();
    const before = this.beadBorn.length;
    for (const part of this.weldParts) part.removeFromParent();
    for (const g of this.weldGeometries) g.dispose();
    this.weldParts = [];
    this.weldGeometries = [];
    this.hotBeads = [];
    if (!welds) {
      this.beadBorn = [];
      return;
    }

    // The seam: one short stitch per piece that can fuse. Faint until it has.
    for (const seam of welds.seams) {
      const parent = this.links.get(String(seam.body))?.[0];
      if (!parent || seam.cells.length === 0) continue;
      const stitch = new THREE.BoxGeometry(0.0042, 0.0016, 0.0006);
      this.weldGeometries.push(stitch);
      const mesh = new THREE.InstancedMesh(stitch, this.seamMaterial, seam.cells.length);
      mesh.userData.fused = seam.fused;
      const m = new THREE.Matrix4();
      const q = new THREE.Quaternion();
      const along = new THREE.Vector3();
      const one = new THREE.Vector3(1, 1, 1);
      const xAxis = new THREE.Vector3(1, 0, 0);
      seam.cells.forEach((cell, i) => {
        const next = seam.cells[Math.min(i + 1, seam.cells.length - 1)];
        const prev = seam.cells[Math.max(i - 1, 0)];
        along.set(next[0] - prev[0], next[1] - prev[1], next[2] - prev[2]);
        if (along.lengthSq() < 1e-12) along.set(1, 0, 0);
        q.setFromUnitVectors(xAxis, along.normalize());
        m.compose(new THREE.Vector3(cell[0], cell[1], cell[2] + 0.0005), q, one);
        mesh.setMatrixAt(i, m);
      });
      mesh.renderOrder = 4;
      parent.add(mesh);
      this.weldParts.push(mesh);
    }
    this.paintSeams();

    // The beads, on whichever part each was laid.
    const byParent = new Map<THREE.Group, number[]>();
    welds.beads.forEach((bead, i) => {
      const parent = this.links.get(String(bead.body))?.[bead.link + 1];
      if (!parent) return;
      const list = byParent.get(parent) ?? [];
      list.push(i);
      byParent.set(parent, list);
    });
    if (welds.beads.length < before) this.beadBorn = [];
    while (this.beadBorn.length < welds.beads.length) this.beadBorn.push(before === 0 && this.beadBorn.length === 0 && welds.beads.length > 4 ? 0 : now);
    const bead = new THREE.SphereGeometry(BEAD_RADIUS, 12, 8);
    bead.scale(1, 1, 0.62);
    this.weldGeometries.push(bead);
    const m = new THREE.Matrix4();
    for (const [parent, indices] of byParent) {
      const cold = new THREE.InstancedMesh(bead, this.beadMaterial, indices.length);
      const hot = new THREE.InstancedMesh(bead, this.hotMaterial, indices.length);
      indices.forEach((index, slot) => {
        const p = welds.beads[index].p;
        m.makeTranslation(p[0], p[1], p[2] + BEAD_RADIUS * 0.3);
        cold.setMatrixAt(slot, m);
        m.makeScale(1.25, 1.25, 1.25).setPosition(p[0], p[1], p[2] + BEAD_RADIUS * 0.3);
        hot.setMatrixAt(slot, m);
        hot.setColorAt(slot, new THREE.Color(0, 0, 0));
      });
      cold.castShadow = false;
      cold.receiveShadow = true;
      hot.renderOrder = 5;
      hot.userData.indices = indices;
      parent.add(cold, hot);
      this.weldParts.push(cold, hot);
      this.hotBeads.push({ mesh: hot, first: 0, count: indices.length });
    }
  }

  /** Mark a thing as the one the inspector is about (or none). */
  setSelected(name: string | null) {
    this.selected = name;
    if (this.brackets) {
      this.brackets.removeFromParent();
      this.brackets.geometry.dispose();
      this.brackets = null;
    }
    const picked = name ? this.pickables.get(name) : undefined;
    const base = picked?.groups[0];
    if (!picked || !base) return;
    // Corner marks around the thing's own box, which then ride along with it.
    const box = new THREE.Box3();
    const point = new THREE.Vector3();
    for (const mesh of base.children) {
      const geo = (mesh as THREE.Mesh).geometry;
      if (!geo) continue;
      if (!geo.boundingBox) geo.computeBoundingBox();
      const b = geo.boundingBox;
      if (!b) continue;
      mesh.updateMatrix();
      for (let i = 0; i < 8; i++) {
        point.set(i & 1 ? b.max.x : b.min.x, i & 2 ? b.max.y : b.min.y, i & 4 ? b.max.z : b.min.z).applyMatrix4(mesh.matrix);
        box.expandByPoint(point);
      }
    }
    if (box.isEmpty()) return;
    box.expandByScalar(0.004);
    const size = box.getSize(new THREE.Vector3());
    const tick = Math.max(0.006, Math.min(0.018, Math.min(size.x, size.y, size.z) * 0.3));
    const pts: number[] = [];
    for (let i = 0; i < 8; i++) {
      const corner = [i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z];
      for (let axis = 0; axis < 3; axis++) {
        const inward = (i >> axis) & 1 ? -tick : tick;
        const end = corner.slice();
        end[axis] += inward;
        pts.push(...corner, ...end);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
    this.brackets = new THREE.LineSegments(geo, this.bracketMaterial);
    this.brackets.renderOrder = 18;
    base.add(this.brackets);
  }

  /** Feed the latest link poses. Rendering interpolates between the last two. */
  pushFrame(poses: Poses, meta: FrameMeta) {
    this.meta = meta;
    this.samples.push({ at: performance.now(), poses });
    if (this.samples.length > 2) this.samples.shift();
  }

  /** Forget motion history, for example after a reset teleports everything. */
  snap() {
    this.samples = this.samples.slice(-1);
  }

  dispose() {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.resizeObserver.disconnect();
    const canvas = this.renderer.domElement;
    canvas.removeEventListener("pointermove", this.onPointerMove);
    canvas.removeEventListener("pointerleave", this.onPointerLeave);
    canvas.removeEventListener("pointerdown", this.onPointerDown);
    canvas.removeEventListener("pointerup", this.onPointerUp);
    this.host.removeEventListener("pointerdown", this.onBuildDown, true);
    canvas.removeEventListener("pointercancel", this.onBuildCancel);
    this.gizmo.dispose();
    this.controls.dispose();
    this.clearWorld();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }

  // ---- building a scenario ----

  /**
   * Building: things can be dragged across the table, and the part of the table the arm
   * reaches is outlined (`reach` as {x: [lo, hi], y: [lo, hi]}, or null for no outline).
   */
  setBuilding(enabled: boolean, reach: { x: number[]; y: number[] } | null = null) {
    this.building = enabled;
    if (!enabled) this.carry = null;
    if (this.reachMark) {
      this.reachMark.removeFromParent();
      this.reachMark.geometry.dispose();
      this.reachMark = null;
    }
    if (!enabled || !reach) return;
    const z = this.tableTop + 0.0012;
    const [x0, x1] = reach.x;
    const [y0, y1] = reach.y;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute([x0, y0, z, x1, y0, z, x1, y1, z, x0, y1, z], 3));
    const mat = new THREE.LineDashedMaterial({
      color: THEMES[this.theme].gizmo.rest,
      transparent: true,
      opacity: 0.34,
      dashSize: 0.012,
      gapSize: 0.01,
      depthWrite: false,
      toneMapped: false,
    });
    this.reachMark = new THREE.LineLoop(geo, mat);
    this.reachMark.computeLineDistances();
    this.reachMark.renderOrder = 4;
    this.scene.add(this.reachMark);
  }

  /** Is a thing being dragged right now? */
  get buildDragging() {
    return this.carry !== null && this.carry.dropped === null;
  }

  private pointerRay(e: PointerEvent) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const point = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(point, this.camera);
    return this.raycaster.ray;
  }

  /** Where the pointer's line of sight meets the level plane at height z. */
  private onLevel(e: PointerEvent, z: number): THREE.Vector3 | null {
    const ray = this.pointerRay(e);
    if (Math.abs(ray.direction.z) < 1e-4) return null;
    const t = (z - ray.origin.z) / ray.direction.z;
    if (t <= 0 || t > 30) return null;
    return ray.origin.clone().addScaledVector(ray.direction, t);
  }

  private onBuildDown = (e: PointerEvent) => {
    if (!this.building || e.button !== 0 || e.target !== this.renderer.domElement) return;
    const thing = this.thingAt(e.clientX, e.clientY);
    const base = thing?.groups[0];
    if (!thing || !base) return;
    // Take it where it was pressed: it slides at that height, so it stays under the pointer.
    const hit = this.raycaster.intersectObjects(thing.groups, true)[0];
    const z = hit ? hit.point.z : base.position.z;
    const from = this.onLevel(e, z);
    if (!from) return;
    e.stopPropagation();
    this.carry = {
      name: thing.body.name,
      id: String(thing.body.id),
      pointerId: e.pointerId,
      z,
      from,
      origin: base.position.clone(),
      shift: new THREE.Vector3(),
      moved: false,
      dropped: null,
    };
    this.press = { x: e.clientX, y: e.clientY, id: e.pointerId };
    this.renderer.domElement.setPointerCapture(e.pointerId);
    this.setHovered(null, 0, 0);
  };

  private onBuildCancel = (e: PointerEvent) => {
    if (this.carry && this.carry.pointerId === e.pointerId && this.carry.dropped === null) this.carry = null;
  };

  /** While a thing is carried: follow the pointer. True if the event was the carry's. */
  private buildMove(e: PointerEvent) {
    const carry = this.carry;
    if (!carry || carry.dropped !== null || carry.pointerId !== e.pointerId) return false;
    const at = this.onLevel(e, carry.z);
    if (!at) return true;
    carry.shift.set(at.x - carry.from.x, at.y - carry.from.y, 0);
    if (!this.press) carry.moved = true;
    return true;
  }

  /** The pointer came up: a press that did not move is a click, anything else a drop. */
  private buildUp(e: PointerEvent) {
    const carry = this.carry;
    if (!carry || carry.dropped !== null || carry.pointerId !== e.pointerId) return false;
    const canvas = this.renderer.domElement;
    if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    if (!carry.moved) {
      this.carry = null;
      this.press = null;
      this.onObjectPick?.(carry.name);
      return true;
    }
    carry.dropped = performance.now();
    this.onBuildDrop?.(carry.name, carry.origin.x + carry.shift.x, carry.origin.y + carry.shift.y);
    return true;
  }

  /** After the poses of a frame are in place: the carried thing is where the hand has it. */
  private applyCarry(now: number) {
    const carry = this.carry;
    if (!carry) return;
    // Nothing came of the drop (the change was refused): let it go back.
    if (carry.dropped !== null && now - carry.dropped > 2500) {
      this.carry = null;
      return;
    }
    const groups = this.links.get(carry.id);
    const base = groups?.[0];
    if (!groups || !base) return;
    // Every link moves by what the base moved, so a drawer keeps its cabinet.
    const dx = carry.origin.x + carry.shift.x - base.position.x;
    const dy = carry.origin.y + carry.shift.y - base.position.y;
    const dz = carry.dropped === null ? 0.004 : 0;
    for (const group of groups) {
      group.position.x += dx;
      group.position.y += dy;
      group.position.z += dz;
    }
  }

  // ---- manual control ----

  /** Show or hide the handle on the gripper. */
  setManual(enabled: boolean) {
    this.gizmo.enabled = enabled;
    if (!enabled) this.manualGoal = null;
  }

  /** Where the handle should sit: the pose being asked for, or null to ride on the gripper. */
  setManualGoal(goal: GizmoPose | null) {
    this.manualGoal = goal;
  }

  /** Colour the handle as "cannot go there". */
  setManualLimit(limited: boolean) {
    this.gizmo.limit = limited;
  }

  setManualRange(floor: number, ceiling: number) {
    this.gizmo.floor = floor;
    this.gizmo.ceiling = ceiling;
  }

  setSnapTargets(targets: SnapTarget[]) {
    this.gizmo.snapTargets = targets;
  }

  set onManualGoal(handler: ((pose: GizmoPose, phase: DragPhase) => void) | null) {
    this.gizmo.onGoal = handler;
  }

  set onManualHint(handler: ((hint: GizmoHint | null) => void) | null) {
    this.gizmo.onHint = handler;
  }

  get manualDragging() {
    return this.gizmo.dragging;
  }

  /** Where the handle is right now. */
  get manualPose(): GizmoPose {
    return this.gizmo.current;
  }

  /** Where the tool centre point is drawn right now, with the heading of the finger axis. */
  toolPose(): GizmoPose | null {
    const tool = this.toolLink;
    if (!tool) return null;
    const x = new THREE.Vector3(1, 0, 0).applyQuaternion(tool.quaternion);
    return { x: tool.position.x, y: tool.position.y, z: tool.position.z, yaw: Math.atan2(x.y, x.x) };
  }

  /** "Away from the camera" and "to the right" on the table, for camera-relative jogging. */
  jogBasis(): { forward: [number, number]; right: [number, number] } {
    const view = this.camera.getWorldDirection(new THREE.Vector3());
    const up = new THREE.Vector3(0, 1, 0).applyQuaternion(this.camera.quaternion);
    // Looking across the table the view direction says which way is away;
    // looking straight down the camera's "up" does. They never disagree.
    const f = new THREE.Vector2(view.x + up.x, view.y + up.y);
    if (f.lengthSq() < 1e-8) f.set(1, 0);
    f.normalize();
    return { forward: [f.x, f.y], right: [f.y, -f.x] };
  }

  // ---- internals ----

  private clearWorld() {
    this.setWelds(null);
    if (this.brackets) {
      this.brackets.geometry.dispose();
      this.brackets = null;
    }
    this.world.clear();
    for (const g of this.geometries) g.dispose();
    this.geometries = [];
    this.links.clear();
    this.pickables.clear();
    this.hovered = null;
    this.toolLink = null;
    this.cameraLink = null;
    this.tableLink = null;
    this.gizmo.bodies = [];
    this.tableBox = null;
    this.samples = [];
  }

  /** The table top's outline around its own origin, from the first shape of the table body. */
  private tableExtent(shape: SceneShape | undefined) {
    if (!shape || shape.type !== "box" || !shape.extents) return null;
    return new THREE.Box2(
      new THREE.Vector2(-shape.extents[0] / 2, -shape.extents[1] / 2),
      new THREE.Vector2(shape.extents[0] / 2, shape.extents[1] / 2),
    );
  }

  private material(shape: SceneShape, kind: string) {
    const rgba = shape.rgba;
    const look = shape.look;
    const keyName = `${kind}:${rgba.map((v) => v.toFixed(3)).join(",")}:${look ? `${look.roughness},${look.metalness},${look.opacity}` : ""}`;
    const cached = this.materials.get(keyName);
    if (cached) return cached;

    const color = new THREE.Color().setRGB(rgba[0], rgba[1], rgba[2], THREE.SRGBColorSpace);
    const luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2];
    const spread = Math.max(rgba[0], rgba[1], rgba[2]) - Math.min(rgba[0], rgba[1], rgba[2]);
    let mat: THREE.Material;
    if (look) {
      // A thing from the catalog says what it is made of.
      if (look.metalness > 0.5) {
        mat = new THREE.MeshStandardMaterial({ color, roughness: look.roughness, metalness: look.metalness });
      } else if (look.opacity < 1) {
        // Glass and ice: clear, with a sharp highlight.
        mat = new THREE.MeshPhysicalMaterial({
          color,
          roughness: look.roughness,
          metalness: 0,
          transparent: true,
          opacity: look.opacity * 0.75,
          clearcoat: 1,
          clearcoatRoughness: 0.06,
          side: THREE.DoubleSide,
        });
      } else if (look.roughness < 0.65) {
        // Plastic and paint keep a soft sheen.
        mat = new THREE.MeshPhysicalMaterial({ color, roughness: look.roughness, metalness: 0, clearcoat: 0.25, clearcoatRoughness: 0.5 });
      } else {
        // Wood, cardboard, rubber: matt.
        mat = new THREE.MeshStandardMaterial({ color, roughness: look.roughness, metalness: 0 });
      }
    } else if (kind === "robot") {
      if (spread > 0.25 && rgba[0] > 0.9) {
        // The accent band on a powered head: paint.
        mat = new THREE.MeshPhysicalMaterial({ color, roughness: 0.4, metalness: 0, clearcoat: 0.6, clearcoatRoughness: 0.3 });
      } else if (spread > 0.25) {
        // The torch nozzle: copper.
        mat = new THREE.MeshStandardMaterial({ color, roughness: 0.32, metalness: 1 });
      } else if (luminance > 0.55 && luminance < 0.72) {
        // Bare machined faces: the magnet's pole, the cup's stem, the wire.
        mat = new THREE.MeshStandardMaterial({ color, roughness: 0.3, metalness: 1 });
      } else if (luminance > 0.5) {
        // Painted shells: glossy.
        mat = new THREE.MeshPhysicalMaterial({ color, roughness: 0.38, metalness: 0, clearcoat: 0.55, clearcoatRoughness: 0.3 });
      } else if (luminance > 0.1) {
        // Joint housings: anodised metal.
        mat = new THREE.MeshPhysicalMaterial({ color, roughness: 0.48, metalness: 0.55 });
      } else if (luminance > 0.05) {
        // Finger pads: rubber.
        mat = new THREE.MeshStandardMaterial({ color, roughness: 0.95, metalness: 0 });
      } else {
        // The camera lens: glass.
        mat = new THREE.MeshPhysicalMaterial({ color, roughness: 0.08, metalness: 0, clearcoat: 1, clearcoatRoughness: 0.05 });
      }
    } else if (kind === "table") {
      mat = new THREE.MeshStandardMaterial({ color, roughness: 0.82, metalness: 0 });
    } else if (kind === "target") {
      mat = new THREE.MeshStandardMaterial({ color, roughness: 0.9, metalness: 0 });
    } else {
      mat = new THREE.MeshPhysicalMaterial({ color, roughness: 0.5, metalness: 0, clearcoat: 0.25, clearcoatRoughness: 0.5 });
    }
    this.materials.set(keyName, mat);
    return mat;
  }

  private buildShape(shape: SceneShape, kind: string) {
    let geo: THREE.BufferGeometry;
    const { radius, length } = shape;
    if (shape.type === "box" && shape.extents) geo = boxGeometry(shape.extents);
    else if (shape.type === "cylinder" && radius && length) geo = cylinderGeometry(radius, length);
    else if (shape.type === "sphere" && radius) geo = new THREE.SphereGeometry(radius, 48, 32);
    else if (shape.type === "capsule" && radius && length !== undefined) {
      geo = new THREE.CapsuleGeometry(radius, length, 12, 40);
      geo.rotateX(Math.PI / 2);
    } else if (shape.type === "tube" && radius && shape.inner_radius && length) geo = tubeGeometry(radius, shape.inner_radius, length);
    else if (shape.type === "cone" && radius && length) {
      if (shape.sides && shape.sides >= 3) geo = facetedGeometry(0, radius, length, shape.sides, 0);
      else {
        geo = new THREE.ConeGeometry(radius, length, 64);
        geo.rotateX(Math.PI / 2);
      }
    } else if (shape.type === "prism" && radius && length && shape.sides && shape.sides >= 3) {
      const n = shape.sides;
      if (shape.hole && shape.hole > 0) geo = holedPrismGeometry(radius, length, n, shape.hole);
      else geo = facetedGeometry(radius, radius, length, n, n % 2 === 0 ? Math.PI / n : Math.PI / 2);
    } else if (shape.type === "lathe" && shape.profile && shape.profile.length >= 3) geo = latheGeometry(shape.profile);
    else if (shape.type === "thread" && radius && length && shape.pitch) {
      geo = threadGeometry({ radius, length, pitch: shape.pitch, minor: shape.minor ?? radius * 0.8, tip: shape.tip, point: shape.point, starts: shape.starts });
    } else if (shape.type === "wire" && shape.wire && shape.points && shape.points.length >= 2) {
      geo = wireGeometry(shape.points, shape.wire, !!shape.closed);
    } else if (shape.type === "washer" && radius && shape.inner_radius && length) {
      geo = washerGeometry(radius, shape.inner_radius, length, shape.teeth ?? 0, shape.teeth_on ?? "outside", !!shape.split);
    } else if (shape.type === "mesh" && shape.vertices && shape.indices) geo = meshGeometry(shape.vertices, shape.indices);
    else return null;
    this.geometries.push(geo);

    const mesh = new THREE.Mesh(geo, this.material(shape, kind));
    mesh.position.fromArray(shape.position);
    mesh.quaternion.fromArray(shape.orientation);
    mesh.castShadow = kind !== "target";
    mesh.receiveShadow = true;
    return mesh;
  }

  /** A marked patch on a surface: only its top is drawn, as a tint with a crisp edge. */
  private buildZone(shape: SceneShape) {
    const round = shape.type === "cylinder" && shape.radius;
    const top = (shape.type === "box" && shape.extents ? shape.extents[2] : (shape.length ?? 0.002)) / 2 + 0.0004;
    let fill: THREE.BufferGeometry;
    let edge: THREE.BufferGeometry;
    if (round && shape.radius) {
      fill = new THREE.CircleGeometry(shape.radius, 72);
      edge = new THREE.RingGeometry(shape.radius - 0.0022, shape.radius, 72);
    } else if (shape.type === "box" && shape.extents) {
      const [w, d] = shape.extents;
      fill = new THREE.PlaneGeometry(w, d);
      const outline = new THREE.Shape();
      outline.moveTo(-w / 2, -d / 2).lineTo(w / 2, -d / 2).lineTo(w / 2, d / 2).lineTo(-w / 2, d / 2).closePath();
      const inner = new THREE.Path();
      const inset = 0.0022;
      inner
        .moveTo(-w / 2 + inset, -d / 2 + inset)
        .lineTo(-w / 2 + inset, d / 2 - inset)
        .lineTo(w / 2 - inset, d / 2 - inset)
        .lineTo(w / 2 - inset, -d / 2 + inset)
        .closePath();
      outline.holes.push(inner);
      edge = new THREE.ShapeGeometry(outline);
    } else {
      return null;
    }
    this.geometries.push(fill, edge);
    const color = new THREE.Color().setRGB(shape.rgba[0], shape.rgba[1], shape.rgba[2], THREE.SRGBColorSpace);
    const tint = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.16, depthWrite: false, toneMapped: false });
    const line = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.85, depthWrite: false, toneMapped: false });
    const group = new THREE.Group();
    const a = new THREE.Mesh(fill, tint);
    const b = new THREE.Mesh(edge, line);
    a.renderOrder = 1;
    b.renderOrder = 1;
    group.add(a, b);
    group.position.set(shape.position[0], shape.position[1], shape.position[2] + top);
    group.quaternion.fromArray(shape.orientation);
    return group;
  }

  private paintSeams() {
    const colors = THEMES[this.theme];
    const open = new THREE.Color(colors.gizmo.rest).multiplyScalar(0.42);
    const fused = new THREE.Color(SUCCESS);
    for (const part of this.weldParts) {
      const mesh = part as THREE.InstancedMesh;
      const state = mesh.userData.fused as string | undefined;
      if (state === undefined) continue;
      for (let i = 0; i < mesh.count; i++) mesh.setColorAt(i, state[i] === "1" ? fused : open);
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    }
  }

  /** Fresh beads glow and cool; the arc flickers where it lands. */
  private updateWelding(now: number) {
    const heat = new THREE.Color();
    for (const { mesh } of this.hotBeads) {
      const indices = mesh.userData.indices as number[];
      let any = false;
      // Beads are laid in order, so only the tail of the list can still be warm.
      for (let slot = indices.length - 1; slot >= 0; slot--) {
        const age = now - (this.beadBorn[indices[slot]] ?? 0);
        if (age > BEAD_COOLING) {
          mesh.setColorAt(slot, heat.setRGB(0, 0, 0));       // this one has just gone cold; those before it already are
          break;
        }
        const k = 1 - age / BEAD_COOLING;
        mesh.setColorAt(slot, heat.setRGB(1.0 * k * k, 0.42 * k * k * k, 0.08 * k * k * k * k));
        any = true;
      }
      mesh.visible = any;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    }

    const arc = this.meta.arc;
    if (!arc) {
      this.arcGlow.visible = false;
      this.arcLight.intensity = 0;
      return;
    }
    const flicker = 0.82 + 0.18 * Math.sin(now * 0.09) * Math.sin(now * 0.031 + 1.3);
    this.arcGlow.visible = true;
    this.arcGlow.position.set(arc[0], arc[1], arc[2] + 0.002);
    this.arcGlow.scale.setScalar(0.05 * flicker);
    this.arcLight.position.set(arc[0], arc[1], arc[2] + 0.012);
    this.arcLight.intensity = 0.55 * flicker;
  }

  // ---- pointing at things ----

  private onPointerMove = (e: PointerEvent) => {
    this.pointerAt = { x: e.clientX, y: e.clientY };
    this.pointerMoved = true;
    if (this.press && Math.hypot(e.clientX - this.press.x, e.clientY - this.press.y) > CLICK_SLOP) this.press = null;
    this.buildMove(e);
  };

  private onPointerLeave = () => {
    this.pointerAt = null;
    if (this.buildDragging) return; // the pointer is captured: the drag goes on outside the view
    this.press = null;
    this.setHovered(null, 0, 0);
  };

  private onPointerDown = (e: PointerEvent) => {
    this.press = e.button === 0 ? { x: e.clientX, y: e.clientY, id: e.pointerId } : null;
  };

  private onPointerUp = (e: PointerEvent) => {
    if (this.buildUp(e)) return;
    const press = this.press;
    this.press = null;
    if (!press || press.id !== e.pointerId || this.gizmo.dragging) return;
    this.onObjectPick?.(this.thingAt(e.clientX, e.clientY)?.body.name ?? null);
  };

  private thingAt(clientX: number, clientY: number): Pickable | null {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const point = new THREE.Vector2(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(point, this.camera);
    let best: Pickable | null = null;
    let nearest = Infinity;
    for (const pickable of this.pickables.values()) {
      const hit = this.raycaster.intersectObjects(pickable.groups, true).find((h) => (h.object as THREE.Mesh).isMesh && !(h.object as THREE.InstancedMesh).isInstancedMesh);
      if (hit && hit.distance < nearest) {
        nearest = hit.distance;
        best = pickable;
      }
    }
    if (!best) return null;
    // Something of the robot in front of it wins: you are pointing at the arm.
    const arm = this.raycaster.intersectObjects(this.gizmo.bodies, true)[0];
    return arm && arm.distance < nearest ? null : best;
  }

  private setHovered(body: SceneBody | null, x: number, y: number) {
    const name = body?.name ?? null;
    if (name === this.hovered && !body) return;
    this.hovered = name;
    this.onObjectHover?.(body, x, y);
  }

  /** Once a frame at most: what is under the resting pointer? */
  private updateHover() {
    if (!this.pointerMoved) return;
    this.pointerMoved = false;
    const at = this.pointerAt;
    if (!at || this.gizmo.dragging || this.gizmo.hovering || this.press || this.buildDragging) {
      this.setHovered(null, 0, 0);
      return;
    }
    const thing = this.thingAt(at.x, at.y);
    this.setHovered(thing?.body ?? null, at.x, at.y);
  }

  private resize() {
    const w = Math.max(1, this.host.clientWidth);
    const h = Math.max(1, this.host.clientHeight);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    // Keep the whole table in frame when the view is taller than it is wide.
    const half = THREE.MathUtils.degToRad(BASE_FOV / 2);
    this.camera.fov = Math.max(BASE_FOV, THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(half) / Math.max(0.4, w / h))));
    this.camera.updateProjectionMatrix();
  }

  private applyPoses(now: number) {
    const n = this.samples.length;
    if (n === 0) return;
    const last = this.samples[n - 1];
    const prev = n > 1 ? this.samples[0] : last;
    const span = last.at - prev.at;
    const alpha = span > 0 ? Math.min(1, Math.max(0, (now - last.at) / span)) : 1;

    const p0 = new THREE.Vector3();
    const p1 = new THREE.Vector3();
    const q0 = new THREE.Quaternion();
    const q1 = new THREE.Quaternion();

    for (const [id, groups] of this.links) {
      const a = prev.poses[id];
      const b = last.poses[id];
      if (!b) continue;
      for (let i = 0; i < groups.length && i < b.length; i++) {
        const to = b[i];
        const from = a && a[i] ? a[i] : to;
        p0.set(from[0], from[1], from[2]);
        p1.set(to[0], to[1], to[2]);
        q0.set(from[3], from[4], from[5], from[6]);
        q1.set(to[3], to[4], to[5], to[6]);
        groups[i].position.lerpVectors(p0, p1, alpha);
        groups[i].quaternion.slerpQuaternions(q0, q1, alpha);
      }
    }
  }

  private updateMarker() {
    const t = this.meta.target;
    if (!t) {
      this.marker.visible = false;
      return;
    }
    this.marker.visible = true;
    // The target is the resting centre of the 8 cm cube; draw the ring on the surface under it.
    this.marker.position.set(t[0], t[1], t[2] - 0.04 + 0.003);
    const mat = this.marker.material as THREE.MeshBasicMaterial;
    mat.color.set(this.meta.success ? SUCCESS : THEMES[this.theme].marker);
  }

  private updateManual(dt: number) {
    const tool = this.gizmo.enabled ? this.toolPose() : null;
    this.plumb.visible = tool !== null;
    this.footprint.visible = tool !== null;
    if (!tool) return;

    this.gizmo.setPose(this.manualGoal ?? tool);
    this.gizmo.update(dt);

    // The plumb line ends on the table, or on the floor beyond the table's edge.
    let surface = 0;
    if (this.tableBox && this.tableLink) {
      const local = new THREE.Vector2(tool.x - this.tableLink.position.x, tool.y - this.tableLink.position.y);
      if (this.tableBox.containsPoint(local)) surface = this.tableTop;
    }
    const drop = Math.max(0, tool.z - surface);
    this.plumb.position.set(tool.x, tool.y, tool.z);
    this.plumb.scale.set(1, 1, drop);
    this.footprint.position.set(tool.x, tool.y, surface + 0.0015);
  }

  private renderWrist() {
    const canvas = this.wristCanvas;
    const link = this.cameraLink ?? this.toolLink;
    if (!canvas || !link) return;
    // Keep the picture as sharp as it is shown, whatever size the layout gives it.
    const ratio = this.renderer.getPixelRatio();
    const pxW = Math.round(canvas.clientWidth * ratio);
    const pxH = Math.round(canvas.clientHeight * ratio);
    if (pxW === 0 || pxH === 0) return;
    if (canvas.width !== pxW || canvas.height !== pxH) {
      canvas.width = pxW;
      canvas.height = pxH;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    this.wristCamera.position.copy(link.position);
    this.wristCamera.quaternion.copy(link.quaternion).multiply(OPTICAL_TO_CAMERA);
    this.wristCamera.aspect = pxW / pxH;
    this.wristCamera.updateProjectionMatrix();

    const w = Math.min(canvas.width / ratio, this.host.clientWidth);
    const h = Math.min(canvas.height / ratio, this.host.clientHeight);
    // The camera sees the world, not the interface drawn over it.
    const overlays: THREE.Object3D[] = [this.marker, this.plumb, this.footprint, this.gizmo.root];
    if (this.brackets) overlays.push(this.brackets);
    const shown = overlays.map((o) => o.visible);
    for (const o of overlays) o.visible = false;
    this.renderer.setViewport(0, 0, w, h);
    this.renderer.setScissor(0, 0, w, h);
    this.renderer.setScissorTest(true);
    this.renderer.render(this.scene, this.wristCamera);
    this.renderer.setScissorTest(false);
    overlays.forEach((o, i) => (o.visible = shown[i]));

    const src = this.renderer.domElement;
    ctx.drawImage(src, 0, src.height - h * ratio, w * ratio, h * ratio, 0, 0, canvas.width, canvas.height);
    this.renderer.setViewport(0, 0, this.host.clientWidth, this.host.clientHeight);
  }

  private frame = (now: number) => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.frame);
    const dt = Math.min(0.1, (now - this.lastFrame) / 1000);
    this.lastFrame = now;

    if (this.flight) {
      const t = Math.min(1, (now - this.flight.start) / 520);
      this.camera.position.lerpVectors(this.flight.from, this.flight.to, ease(t));
      if (t >= 1) this.flight = null;
    }
    this.controls.update();

    this.applyPoses(now);
    this.applyCarry(now);
    this.updateMarker();
    this.updateManual(dt);
    this.updateWelding(now);
    this.updateHover();
    this.renderWrist();
    this.renderer.render(this.scene, this.camera);
  };
}
