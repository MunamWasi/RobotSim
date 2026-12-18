// The little geometry manual control needs. These mirror the helpers in
// robotsim/controllers.py; quaternions are (x, y, z, w) as the daemon sends them.

export function wrapAngle(a: number) {
  return Math.atan2(Math.sin(a), Math.cos(a));
}

/** Heading of the finger axis (tool +X) about world +Z. */
export function toolYaw(q: number[]) {
  const [x, y, z, w] = q;
  return Math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z));
}

/** Heading of a box resting on one of its faces: the direction of its most level side. */
export function flatYaw(q: number[]) {
  const [x, y, z, w] = q;
  const columns = [
    [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
    [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
    [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)],
  ];
  let level = columns[0];
  for (const c of columns) if (Math.abs(c[2]) < Math.abs(level[2])) level = c;
  return Math.atan2(level[1], level[0]);
}

/**
 * The finger heading that lines up with a box and needs the least turning.
 * A cube can be held across either pair of faces, so every quarter turn is as good.
 */
export function nearestGraspYaw(objectYaw: number, referenceYaw: number) {
  const quarter = Math.PI / 2;
  return objectYaw + Math.round((referenceYaw - objectYaw) / quarter) * quarter;
}
