/**
 * How fasteners are drawn: turned profiles, screw threads, bent wire, toothed washers and
 * prisms with a hole. The simulator collides these parts as a few plain shapes and sends
 * a description of the real one for the picture (see robotsim/hardware.py).
 */
import * as THREE from "three";

/** Faces shaded one by one, so that a hard edge looks hard. */
function faceted(geo: THREE.BufferGeometry) {
  const flat = geo.index ? geo.toNonIndexed() : geo;
  if (flat !== geo) geo.dispose();
  flat.computeVertexNormals();
  return flat;
}

/**
 * A profile [[r, z], ...] turned round Z. The outline has to run anticlockwise seen with r to the
 * right and z up (out along the bottom, up the outside), or its faces would point inward: one
 * that runs the other way is turned round first.
 */
export function latheGeometry(profile: number[][], segments = 48) {
  let pts = profile.map(([r, z]) => new THREE.Vector2(Math.max(r, 0), z));
  let area = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    area += a.x * b.y - b.x * a.y;
  }
  if (area < 0) pts = pts.reverse();
  const geo = new THREE.LatheGeometry(pts, segments);
  geo.rotateX(Math.PI / 2);
  return faceted(geo);
}

export type ThreadShape = {
  radius: number;
  minor: number;
  pitch: number;
  length: number;
  tip?: number;
  point?: string;
  starts?: number;
};

/** How much of its width a thread keeps, `t` of the way along its point (0 where it starts, 1 at the end). */
function taper(point: string, t: number) {
  if (point === "gimlet" || point === "cone") return 1 - 0.94 * t;
  if (point === "drill") return t < 0.55 ? 0.8 : 0.8 * (1 - (t - 0.55) / 0.45) + 0.04;
  if (point === "cutting" || point === "dog") return 1 - 0.2 * Math.min(1, t * 3);
  return 1;
}

/**
 * A threaded shank along Z: a real helix, the ridge climbing one pitch per turn. The point, if
 * it has one, is at +Z. A very long thread is drawn coarser than it is, to keep the mesh small.
 */
export function threadGeometry(shape: ThreadShape) {
  const { radius, length } = shape;
  const starts = Math.max(1, Math.round(shape.starts ?? 1));
  const tip = Math.min(Math.max(shape.tip ?? 0, 0), length);
  const point = shape.point ?? "flat";
  let pitch = Math.max(shape.pitch, length / 2000);
  const turns = (length / pitch) * starts;
  if (turns > 120) pitch *= Math.ceil(turns / 120);
  const minor = Math.min(Math.max(shape.minor, radius * 0.4), radius);
  const around = 28;
  const perTurn = 6;
  const rows = Math.max(2, Math.ceil(((length / pitch) * starts) * perTurn)) + 1;
  const positions: number[] = [];
  const indices: number[] = [];
  for (let i = 0; i < rows; i++) {
    const z = -length / 2 + (length * i) / (rows - 1);
    const fromEnd = length / 2 - z;
    const scale = tip > 0 && fromEnd < tip ? taper(point, 1 - fromEnd / tip) : 1;
    // The thread runs out over the first and the last half turn, as a cut thread does.
    const fade = Math.min(1, (z + length / 2) / (pitch / 2), point === "flat" ? fromEnd / (pitch / 2) : 1);
    for (let j = 0; j <= around; j++) {
      const turn = j / around;
      const phase = starts * (z / pitch - turn);
      const u = phase - Math.floor(phase);
      const ridge = 1 - Math.abs(2 * u - 1);
      const r = (minor + (radius - minor) * ridge * Math.max(fade, 0)) * scale;
      const angle = turn * Math.PI * 2;
      positions.push(r * Math.cos(angle), r * Math.sin(angle), z);
    }
  }
  const row = around + 1;
  for (let i = 0; i < rows - 1; i++) {
    for (let j = 0; j < around; j++) {
      const a = i * row + j;
      const b = a + 1;
      const c = a + row;
      const d = c + 1;
      indices.push(a, b, d, a, d, c);
    }
  }
  // Close both ends.
  const bottom = positions.length / 3;
  positions.push(0, 0, -length / 2);
  const top = bottom + 1;
  positions.push(0, 0, length / 2);
  const last = (rows - 1) * row;
  for (let j = 0; j < around; j++) {
    indices.push(bottom, j + 1, j);
    indices.push(top, last + j, last + j + 1);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/** A round wire through the points, bent smoothly, with its ends closed. */
export function wireGeometry(points: number[][], radius: number, closed: boolean) {
  const path = points.map(([x, y, z]) => new THREE.Vector3(x, y, z));
  const curve = new THREE.CatmullRomCurve3(path, closed, "centripetal");
  const along = Math.max(12, path.length * 8);
  const around = 12;
  const tube = new THREE.TubeGeometry(curve, along, radius, around, closed);
  if (closed) return tube;
  // A tube is open at its ends: put a rounded cap on each.
  const position = tube.getAttribute("position");
  const positions = Array.from(position.array as Float32Array);
  const indices = Array.from((tube.index as THREE.BufferAttribute).array as ArrayLike<number>);
  const ring = around + 1;
  const cap = (first: number, centre: THREE.Vector3, outward: THREE.Vector3, flip: boolean) => {
    const apex = positions.length / 3;
    const tipPoint = centre.clone().addScaledVector(outward, radius * 0.6);
    positions.push(tipPoint.x, tipPoint.y, tipPoint.z);
    for (let j = 0; j < around; j++) {
      if (flip) indices.push(apex, first + j + 1, first + j);
      else indices.push(apex, first + j, first + j + 1);
    }
  };
  cap(0, curve.getPoint(0), curve.getTangent(0).negate(), false);
  cap(along * ring, curve.getPoint(1), curve.getTangent(1), true);
  tube.dispose();
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

function circlePath(radius: number, clockwise: boolean) {
  const path = new THREE.Path();
  path.absarc(0, 0, radius, 0, Math.PI * 2, clockwise);
  return path;
}

/** An outline that goes in and out `teeth` times between two radii. */
function toothed(target: THREE.Path, tipRadius: number, rootRadius: number, teeth: number, clockwise: boolean) {
  const steps = teeth * 4;
  for (let i = 0; i <= steps; i++) {
    const k = clockwise ? steps - i : i;
    const angle = (k / steps) * Math.PI * 2;
    const r = k % 4 === 1 || k % 4 === 2 ? tipRadius : rootRadius;
    if (i === 0) target.moveTo(r * Math.cos(angle), r * Math.sin(angle));
    else target.lineTo(r * Math.cos(angle), r * Math.sin(angle));
  }
}

function extruded(outline: THREE.Shape, length: number) {
  const geo = new THREE.ExtrudeGeometry(outline, { depth: length, bevelEnabled: false, curveSegments: 40 });
  geo.translate(0, 0, -length / 2);
  return geo;
}

/** A flat ring along Z: plain, split like a spring washer, or with teeth on one edge. */
export function washerGeometry(outer: number, inner: number, length: number, teeth: number, teethOn: string, split: boolean) {
  const outline = new THREE.Shape();
  if (split) {
    // One turn of a flat spring: a ring with a narrow cut through it.
    const gap = Math.min(0.14, (0.0012 / outer) * 2 + 0.05);
    outline.absarc(0, 0, outer, gap, Math.PI * 2 - gap, false);
    outline.absarc(0, 0, inner, Math.PI * 2 - gap, gap, true);
    outline.closePath();
    return extruded(outline, length);
  }
  const depth = (outer - inner) * 0.42;
  if (teeth > 0 && teethOn === "outside") toothed(outline, outer, outer - depth, teeth, false);
  else outline.absarc(0, 0, outer, 0, Math.PI * 2, false);
  const hole = new THREE.Path();
  if (teeth > 0 && teethOn !== "outside") toothed(hole, inner, inner + depth, teeth, true);
  else hole.absarc(0, 0, inner, 0, Math.PI * 2, true);
  outline.holes.push(hole);
  return extruded(outline, length);
}

/** A prism along Z with a round hole through it: a nut. `radius` reaches the corners. */
export function holedPrismGeometry(radius: number, length: number, sides: number, hole: number) {
  const first = sides % 2 === 0 ? Math.PI / sides : Math.PI / 2;
  const outline = new THREE.Shape();
  for (let i = 0; i < sides; i++) {
    const angle = first + (i / sides) * Math.PI * 2;
    if (i === 0) outline.moveTo(radius * Math.cos(angle), radius * Math.sin(angle));
    else outline.lineTo(radius * Math.cos(angle), radius * Math.sin(angle));
  }
  outline.closePath();
  outline.holes.push(circlePath(Math.min(hole, radius * 0.8), true));
  return extruded(outline, length);
}
