// What the builder does to a draft when something is added, moved or taken away.

import { addObject, entryAt, freeName, freeSpot, objectsOf, patchEntry, round } from "./draft";
import type { Catalog, Draft, Entry, Json, OutlineRow, PartType } from "./draft";

/** Where things are right now, from the simulator: name to [x, y, z], and to a quaternion. */
export type Poses = { at: Record<string, number[]>; turn: Record<string, number[]> };

function yawOf(quat: number[] | undefined) {
  if (!quat) return 0;
  const [x, y, z, w] = quat;
  return Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
}

export function rowOf(outline: OutlineRow[], name: string | null) {
  return name ? (outline.find((r) => r.name === name) ?? null) : null;
}

/** Does this entry make more than one object? Then one of them cannot be edited alone. */
export function isMany(outline: OutlineRow[], path: string) {
  return outline.filter((r) => r.path === path).length > 1;
}

export function isNested(path: string) {
  return path.includes(".contents");
}

/** Sized hardware picks up the size that was last chosen, when it comes in that size. */
const SIZED = new Set(["fastener"]);

/**
 * Put a new part of this type on the table, at a free place, with a name of its own.
 * `lastSize` is the thread size chosen last; `sizes` the sizes this type comes in.
 */
export function addPart(
  draft: Draft,
  type: PartType,
  catalog: Catalog,
  outline: OutlineRow[],
  poses: Poses,
  lastSize: string | null,
  sizes: Record<string, string[]>,
): { draft: Draft; path: string; name: string } {
  const names = new Set(outline.map((r) => r.name));
  for (const o of objectsOf(draft)) if (typeof o.name === "string") names.add(o.name);
  const name = freeName(type.type, names);
  const taken = Object.values(poses.at).map((p) => [p[0], p[1]]);
  // What has been added since the world was last built is not in the poses yet.
  for (const o of objectsOf(draft)) if (Array.isArray(o.at) && typeof o.at[0] === "number") taken.push(o.at as number[]);
  const entry: Entry = { type: type.type, name };
  const sized = type.params.find((p) => p.name === "size" && p.kind === "size");
  if (sized && SIZED.has(type.group) && lastSize && sizes.size?.includes(lastSize)) entry.size = lastSize;
  entry.at = freeSpot(taken, catalog.workspace);
  const added = addObject(draft, entry);
  return { ...added, name };
}

/** A second one beside the first. */
export function duplicate(draft: Draft, row: OutlineRow, outline: OutlineRow[], poses: Poses): { draft: Draft; name: string } | null {
  const entry = entryAt(draft, row.path);
  if (!entry || isNested(row.path)) return null;
  const names = new Set(outline.map((r) => r.name));
  const stem = (typeof entry.name === "string" ? entry.name : row.type).replace(/_\d+$/, "");
  const name = freeName(stem, names);
  const here = poses.at[row.name];
  const copy: Entry = { ...entry, name };
  delete copy.count;
  delete copy.step;
  if (!copy.on && !copy.in) {
    const from = Array.isArray(entry.at) ? (entry.at as number[]) : here;
    if (from) copy.at = [round(from[0] + 0.04), round(from[1] + 0.04)];
  } else if (Array.isArray(copy.offset)) {
    copy.offset = [round((copy.offset[0] as number) + 0.03), round((copy.offset[1] as number) + 0.03)];
  }
  return { draft: addObject(draft, copy).draft, name };
}

/**
 * The part was put down at (x, y). Something that stands on another thing, or in it,
 * keeps doing so: its place is written relative to that thing.
 */
export function moveTo(draft: Draft, row: OutlineRow, x: number, y: number, poses: Poses): Draft | null {
  const entry = entryAt(draft, row.path);
  if (!entry) return null;
  const parent = typeof entry.on === "string" ? entry.on : typeof entry.in === "string" ? entry.in : null;
  if (parent) {
    const base = poses.at[parent];
    if (!base) return null;
    const turn = yawOf(poses.turn[parent]);
    const dx = x - base[0];
    const dy = y - base[1];
    const c = Math.cos(-turn);
    const s = Math.sin(-turn);
    return patchEntry(draft, row.path, { offset: [round(dx * c - dy * s), round(dx * s + dy * c)] });
  }
  const at: Json = Array.isArray(entry.at) && entry.at.length === 3 ? [round(x), round(y), entry.at[2]] : [round(x), round(y)];
  return patchEntry(draft, row.path, { at });
}

/** Turn it about the vertical, in degrees. */
export function turnBy(draft: Draft, row: OutlineRow, degrees: number): Draft | null {
  const entry = entryAt(draft, row.path);
  if (!entry || entry.rotation !== undefined) return null;
  const now = typeof entry.yaw === "number" ? entry.yaw : 0;
  let next = (now + degrees) % 360;
  if (next > 180) next -= 360;
  if (next <= -180) next += 360;
  return patchEntry(draft, row.path, { yaw: next === 0 ? undefined : round(next, 1) });
}

/** What goals can speak of: every object by name, and `bolt*` for an entry that makes several. */
export function goalNames(draft: Draft, outline: OutlineRow[], catalog: Catalog) {
  const group = new Map(catalog.types.map((t) => [t.type, t]));
  const all: string[] = [];
  const movable: string[] = [];
  const holders: string[] = [];
  const zones: string[] = [];
  const seen = new Set<string>();
  for (const row of outline) {
    const entry = entryAt(draft, row.path);
    const type = group.get(row.type);
    const many = isMany(outline, row.path);
    const label = many && typeof entry?.name === "string" ? `${entry.name}*` : row.name;
    if (seen.has(label)) continue;
    seen.add(label);
    all.push(label);
    const fixed = typeof entry?.fixed === "boolean" ? entry.fixed : (type?.fixed ?? false);
    if (type?.group === "zone") zones.push(label);
    else if (!fixed) movable.push(label);
    if (type && ["container", "surface", "fixture"].includes(type.group)) holders.push(label);
  }
  return { all, movable, holders: [...holders, ...all.filter((n) => !holders.includes(n))], zones };
}
