// The handle you drive the tool with in manual mode.
//
// The tool works top-down, so its pose is four numbers: where it is over the
// table (x, y), how high (z) and which way it is turned (yaw, the line a
// gripper's fingers close along). Each has its own gesture: drag the tool
// itself (or the pad around it) to slide it, the arrow to lift it and the
// ring to turn it. The handle sits at the pose being asked for; the tool
// follows.

import * as THREE from "three";

export type GizmoPart = "slide" | "lift" | "turn";
export type GizmoPose = { x: number; y: number; z: number; yaw: number };
export type DragPhase = "start" | "move" | "end";
export type GizmoHint = { text: string; x: number; y: number };
export type GizmoColors = { rest: number; active: number; limit: number };

/** Something the fingers can be squared up with while turning. */
export type SnapTarget = { name: string; x: number; y: number; yaw: number };

const RING = 0.108; // ring radius: just clear of the open gripper
const TUBE = 0.003;
const KNOB = 0.0085;
const ARROW_OUT = 0.05; // the lift arrow stands this far outside the ring
const ARROW_LOW = -0.03;
const ARROW_HIGH = 0.125;
const CONE = 0.028;
const GHOST = 0.28; // strength of the parts hidden behind something
const SNAP = THREE.MathUtils.degToRad(5);
const SNAP_RANGE = 0.14;
const QUARTER = Math.PI / 2;
const MAX_REACH = 1.4; // metres from the robot's axis a drag may ask for

const HINTS: Record<GizmoPart, string> = {
  slide: "Slide over the table",
  lift: "Raise or lower",
  turn: "Turn the tool",
};

const CURSORS: Record<GizmoPart, string> = { slide: "move", lift: "ns-resize", turn: "ew-resize" };

type Paint = { material: THREE.MeshBasicMaterial; part: GizmoPart; rest: number; lit: number };

/** What a press landed on, and where on the gripper if it was the gripper itself. */
type Picked = { part: GizmoPart; point: THREE.Vector3 | null };

type Drag = {
  part: GizmoPart;
  pointerId: number;
  start: GizmoPose;
  plane: THREE.Plane;
  grab: THREE.Vector3;
  grabHeight: number;
  angle: number;
  yaw: number;
  startX: number;
  edgeOn: boolean;
  moved: boolean;
};

function wrap(a: number) {
  return Math.atan2(Math.sin(a), Math.cos(a));
}

export class ManualGizmo {
  readonly root = new THREE.Group();

  /** Lowest and highest the tool centre point may be asked to go (metres). */
  floor = 0.451;
  ceiling = 1.3;
  tableTop = 0.42;
  /** How far the head reaches below the tool centre point (a gripper's fingertips do). */
  fingertip = 0.025;
  /** What the head is called in a sentence: "gripper", "suction cup". */
  toolName = "gripper";
  snapTargets: SnapTarget[] = [];
  /** The gripper's own parts. A press on one takes hold of the gripper there. */
  bodies: THREE.Object3D[] = [];

  onGoal: ((pose: GizmoPose, phase: DragPhase) => void) | null = null;
  onHint: ((hint: GizmoHint | null) => void) | null = null;

  private pose: GizmoPose = { x: 0, y: 0, z: 0, yaw: 0 };
  private spin = new THREE.Group();
  private lift = new THREE.Group();
  private paints: Paint[] = [];
  private pickers: THREE.Mesh[] = [];
  private geometries: THREE.BufferGeometry[] = [];
  private colors: GizmoColors = { rest: 0xededec, active: 0xf26a1f, limit: 0xe0a030 };

  private on = false;
  private hinted = false;
  private limited = false;
  private fade = 0;
  private hover: GizmoPart | null = null;
  private drag: Drag | null = null;
  private topDown = false;

  private raycaster = new THREE.Raycaster();
  private pointer = new THREE.Vector2();
  private host: HTMLElement;
  private canvas: HTMLCanvasElement;
  private camera: THREE.PerspectiveCamera;

  constructor(host: HTMLElement, canvas: HTMLCanvasElement, camera: THREE.PerspectiveCamera) {
    this.host = host;
    this.canvas = canvas;
    this.camera = camera;
    this.root.visible = false;
    this.root.add(this.spin, this.lift);
    this.build();

    // Capture phase on the host: a press on the handle never reaches the orbit controls.
    host.addEventListener("pointerdown", this.onDown, true);
    canvas.addEventListener("pointermove", this.onMove);
    canvas.addEventListener("pointerup", this.onUp);
    canvas.addEventListener("pointercancel", this.onUp);
    canvas.addEventListener("pointerleave", this.onLeave);
  }

  // ---- inputs ----

  get enabled() {
    return this.on;
  }

  set enabled(value: boolean) {
    if (value === this.on) return;
    this.on = value;
    this.root.visible = value;
    this.fade = 0;
    if (!value) {
      this.endDrag(false);
      this.setHover(null);
    }
  }

  set limit(value: boolean) {
    this.limited = value;
  }

  get dragging() {
    return this.drag !== null;
  }

  /** The pointer rests on a part of the handle. */
  get hovering() {
    return this.hover !== null;
  }

  get current(): GizmoPose {
    return { ...this.pose };
  }

  setColors(colors: GizmoColors) {
    this.colors = colors;
  }

  /** Put the handle somewhere. Ignored while it is being dragged. */
  setPose(pose: GizmoPose) {
    if (this.drag) return;
    this.place(pose);
  }

  /** Call once per frame, before rendering. */
  update(dt: number) {
    if (!this.on) return;
    this.fade = Math.min(1, this.fade + dt / 0.18);

    // The lift arrow stands to the right of the ring as seen on screen, so the arm never hides it.
    const view = this.camera.getWorldDirection(new THREE.Vector3());
    const right = new THREE.Vector3(view.y, -view.x, 0);
    if (right.lengthSq() < 1e-6) right.set(1, 0, 0).applyQuaternion(this.camera.quaternion).setZ(0);
    right.normalize().multiplyScalar(RING + ARROW_OUT);
    this.lift.position.copy(right);
    // Seen from straight above the arrow is a dot: nothing to drag.
    this.topDown = Math.abs(view.z) > 0.96;
    this.lift.visible = !this.topDown;

    this.paint();
  }

  dispose() {
    this.host.removeEventListener("pointerdown", this.onDown, true);
    this.canvas.removeEventListener("pointermove", this.onMove);
    this.canvas.removeEventListener("pointerup", this.onUp);
    this.canvas.removeEventListener("pointercancel", this.onUp);
    this.canvas.removeEventListener("pointerleave", this.onLeave);
    for (const g of this.geometries) g.dispose();
    for (const p of this.paints) p.material.dispose();
  }

  // ---- construction ----

  private material(part: GizmoPart, rest: number, lit: number, depth: boolean) {
    const material = new THREE.MeshBasicMaterial({
      transparent: true,
      depthTest: depth,
      depthWrite: false,
      toneMapped: false,
      side: THREE.DoubleSide,
    });
    this.paints.push({ material, part, rest, lit });
    return material;
  }

  /** A visible piece: drawn solid where it is in view and faint where something hides it. */
  private piece(parent: THREE.Object3D, geometry: THREE.BufferGeometry, part: GizmoPart) {
    this.geometries.push(geometry);
    const ghost = new THREE.Mesh(geometry, this.material(part, 0.85 * GHOST, GHOST, false));
    ghost.renderOrder = 20;
    const solid = new THREE.Mesh(geometry, this.material(part, 0.85, 1, true));
    solid.renderOrder = 21;
    const group = new THREE.Group();
    group.add(ghost, solid);
    parent.add(group);
    return group;
  }

  private picker(parent: THREE.Object3D, geometry: THREE.BufferGeometry, part: GizmoPart) {
    this.geometries.push(geometry);
    const mesh = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ visible: false, side: THREE.DoubleSide }));
    mesh.userData.part = part;
    parent.add(mesh);
    this.pickers.push(mesh);
    return mesh;
  }

  private build() {
    // Slide: a faint pad inside the ring, with a dot at the exact point being asked for.
    const padGeometry = new THREE.CircleGeometry(RING - 0.012, 72);
    this.geometries.push(padGeometry);
    const pad = new THREE.Mesh(padGeometry, this.material("slide", 0.07, 0.2, false));
    pad.renderOrder = 19;
    this.root.add(pad);
    this.piece(this.root, new THREE.CircleGeometry(0.0038, 24), "slide");
    this.picker(this.root, new THREE.CircleGeometry(RING - 0.012, 32), "slide");

    // Turn: the ring, with a knob at each end of the line the fingers close along.
    this.piece(this.spin, new THREE.TorusGeometry(RING, TUBE, 10, 144), "turn");
    for (const side of [-1, 1]) {
      const knob = this.piece(this.spin, new THREE.SphereGeometry(KNOB, 24, 16), "turn");
      knob.position.set(side * RING, 0, 0);
    }
    this.picker(this.spin, new THREE.TorusGeometry(RING, 0.017, 8, 56), "turn");

    // Lift: a double-headed arrow beside the ring.
    const length = ARROW_HIGH - ARROW_LOW - 2 * CONE;
    const stem = new THREE.CylinderGeometry(TUBE, TUBE, length, 12);
    stem.rotateX(Math.PI / 2);
    this.piece(this.lift, stem, "lift").position.z = (ARROW_HIGH + ARROW_LOW) / 2;
    const up = new THREE.ConeGeometry(0.0105, CONE, 28);
    up.rotateX(Math.PI / 2);
    this.piece(this.lift, up, "lift").position.z = ARROW_HIGH - CONE / 2;
    const down = new THREE.ConeGeometry(0.0105, CONE, 28);
    down.rotateX(-Math.PI / 2);
    this.piece(this.lift, down, "lift").position.z = ARROW_LOW + CONE / 2;
    const grip = new THREE.CylinderGeometry(0.022, 0.022, ARROW_HIGH - ARROW_LOW + 0.02, 12);
    grip.rotateX(Math.PI / 2);
    this.picker(this.lift, grip, "lift").position.z = (ARROW_HIGH + ARROW_LOW) / 2;
  }

  // ---- drawing ----

  private place(pose: GizmoPose) {
    this.pose = { ...pose };
    this.root.position.set(pose.x, pose.y, pose.z);
    this.spin.rotation.z = pose.yaw;
  }

  private paint() {
    const active = this.drag?.part ?? this.hover;
    for (const p of this.paints) {
      const lit = p.part === active;
      const hush = this.drag && !lit ? 0.3 : 1;
      p.material.color.set(this.limited ? this.colors.limit : lit ? this.colors.active : this.colors.rest);
      p.material.opacity = (lit ? p.lit : p.rest) * hush * this.fade;
    }
  }

  private setHover(part: GizmoPart | null) {
    if (part === this.hover) return;
    this.hover = part;
    this.canvas.style.cursor = part ? CURSORS[part] : "";
  }

  // ---- pointer ----

  private aim(e: PointerEvent) {
    const rect = this.canvas.getBoundingClientRect();
    this.pointer.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    return this.raycaster.ray;
  }

  private pick(e: PointerEvent): Picked | null {
    this.aim(e);
    this.root.updateMatrixWorld(true);
    const hits = this.raycaster.intersectObjects(this.pickers, false);
    // Thin targets win over the gripper and the pad they sit on.
    for (const part of ["lift", "turn"] as const) {
      if (part === "lift" && this.topDown) continue;
      if (hits.some((h) => h.object.userData.part === part)) return { part, point: null };
    }
    const body = this.raycaster.intersectObjects(this.bodies, true)[0];
    if (body) return { part: "slide", point: body.point.clone() };
    if (hits.some((h) => h.object.userData.part === "slide")) return { part: "slide", point: null };
    return null;
  }

  /** Height on the vertical line through (x, y) that passes closest to the pointer ray. */
  private heightAt(ray: THREE.Ray, x: number, y: number): number | null {
    const d = ray.direction;
    const denom = 1 - d.z * d.z;
    if (denom < 1e-4) return null;
    const wx = x - ray.origin.x;
    const wy = y - ray.origin.y;
    const wz = -ray.origin.z;
    const e = d.x * wx + d.y * wy + d.z * wz;
    return (d.z * e - wz) / denom;
  }

  private onDown = (e: PointerEvent) => {
    if (!this.on || e.button !== 0 || e.target !== this.canvas) return;
    const picked = this.pick(e);
    if (!picked) return;
    const { part } = picked;
    // The press is ours: keep it from starting an orbit.
    e.stopPropagation();
    e.preventDefault();

    const ray = this.aim(e);
    const start = { ...this.pose };
    const view = this.camera.getWorldDirection(new THREE.Vector3());
    const edgeOn = Math.abs(view.z) < 0.2;
    const centre = new THREE.Vector3(start.x, start.y, start.z);

    // Slide and turn work on a horizontal plane: through the handle, or through
    // the point of the gripper that was pressed, so that point stays under the
    // pointer. Seen edge-on such a plane is a line, so slide falls back to the
    // plane facing the camera.
    const anchor = part === "slide" && picked.point ? picked.point : centre;
    const plane = new THREE.Plane();
    if (part === "slide" && edgeOn) plane.setFromNormalAndCoplanarPoint(new THREE.Vector3(view.x, view.y, 0).normalize(), anchor);
    else plane.setFromNormalAndCoplanarPoint(new THREE.Vector3(0, 0, 1), anchor);
    const grab = ray.intersectPlane(plane, new THREE.Vector3()) ?? anchor.clone();

    this.drag = {
      part,
      pointerId: e.pointerId,
      start,
      plane,
      grab,
      grabHeight: this.heightAt(ray, start.x, start.y) ?? start.z,
      angle: Math.atan2(grab.y - start.y, grab.x - start.x),
      yaw: start.yaw,
      startX: e.clientX,
      edgeOn,
      moved: false,
    };
    this.canvas.setPointerCapture(e.pointerId);
    this.canvas.style.cursor = part === "slide" ? "grabbing" : CURSORS[part];
    this.onHint?.(null);
    this.onGoal?.(start, "start");
  };

  private onMove = (e: PointerEvent) => {
    if (!this.on) return;
    const drag = this.drag;
    if (!drag) {
      if (e.buttons !== 0) return; // orbiting
      const part = this.pick(e)?.part ?? null;
      this.setHover(part);
      const text = part === "turn" ? `Turn the ${this.toolName}` : part ? HINTS[part] : "";
      if (part || this.hinted) this.onHint?.(part ? { text, x: e.clientX, y: e.clientY } : null);
      this.hinted = part !== null;
      return;
    }
    if (e.pointerId !== drag.pointerId) return;

    const ray = this.aim(e);
    const next = { ...this.pose };
    let hint: string | null = null;

    if (drag.part === "slide") {
      const hit = ray.intersectPlane(drag.plane, new THREE.Vector3());
      if (!hit) return;
      const delta = hit.sub(drag.grab);
      if (drag.edgeOn) {
        // Only sideways across the screen; depth cannot be judged from here.
        const view = this.camera.getWorldDirection(new THREE.Vector3());
        const right = new THREE.Vector3(view.y, -view.x, 0).normalize();
        delta.copy(right.multiplyScalar(delta.dot(right)));
      }
      next.x = drag.start.x + delta.x;
      next.y = drag.start.y + delta.y;
      const reach = Math.hypot(next.x, next.y);
      if (reach > MAX_REACH) {
        next.x *= MAX_REACH / reach;
        next.y *= MAX_REACH / reach;
      }
    } else if (drag.part === "lift") {
      const height = this.heightAt(ray, drag.start.x, drag.start.y);
      if (height === null) return;
      next.z = Math.min(this.ceiling, Math.max(this.floor, drag.start.z + height - drag.grabHeight));
      const clearance = (next.z - this.fingertip - this.tableTop) * 100;
      hint = `${clearance.toFixed(1)} cm above the table`;
    } else {
      if (drag.edgeOn) {
        drag.yaw = drag.start.yaw - (e.clientX - drag.startX) * 0.01;
      } else {
        const hit = ray.intersectPlane(drag.plane, new THREE.Vector3());
        if (!hit) return;
        const angle = Math.atan2(hit.y - drag.start.y, hit.x - drag.start.x);
        drag.yaw += wrap(angle - drag.angle);
        drag.angle = angle;
      }
      const snapped = this.snap(drag.yaw, next);
      next.yaw = snapped.yaw;
      const shown = THREE.MathUtils.radToDeg(wrap(2 * next.yaw) / 2);
      hint = snapped.name ? `Squared with the ${snapped.name}` : `${shown.toFixed(0)}°`;
    }

    drag.moved = true;
    this.place(next);
    this.onHint?.(hint ? { text: hint, x: e.clientX, y: e.clientY } : null);
    this.onGoal?.(next, "move");
  };

  private onUp = (e: PointerEvent) => {
    if (this.drag && e.pointerId === this.drag.pointerId) this.endDrag(true);
  };

  private onLeave = () => {
    if (this.drag) return;
    this.setHover(null);
    this.hinted = false;
    this.onHint?.(null);
  };

  private endDrag(notify: boolean) {
    const drag = this.drag;
    if (!drag) return;
    this.drag = null;
    if (this.canvas.hasPointerCapture(drag.pointerId)) this.canvas.releasePointerCapture(drag.pointerId);
    this.canvas.style.cursor = this.hover ? CURSORS[this.hover] : "";
    this.onHint?.(null);
    if (notify) this.onGoal?.({ ...this.pose }, "end");
  }

  /** Square the fingers with a nearby object when they are almost there already. */
  private snap(yaw: number, pose: GizmoPose): { yaw: number; name: string | null } {
    let best: { yaw: number; name: string; error: number } | null = null;
    for (const target of this.snapTargets) {
      if (Math.hypot(target.x - pose.x, target.y - pose.y) > SNAP_RANGE) continue;
      const candidate = target.yaw + Math.round((yaw - target.yaw) / QUARTER) * QUARTER;
      const error = Math.abs(yaw - candidate);
      if (error < SNAP && (!best || error < best.error)) best = { yaw: candidate, name: target.name, error };
    }
    return best ? { yaw: best.yaw, name: best.name } : { yaw, name: null };
  }
}
