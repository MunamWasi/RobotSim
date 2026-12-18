// A scenario being built is the same JSON an agent or a text editor would write.
// Everything here takes a draft and returns a new one; nothing is changed in place.

export type Json = string | number | boolean | null | Json[] | { [key: string]: Json };
export type Entry = { [key: string]: Json };
export type Draft = { [key: string]: Json };

/** One setting of an object type, as the catalog describes it. */
export type Param = {
  name: string;
  kind: string;
  default: Json;
  help?: string;
  min?: number;
  max?: number;
  unit?: string;
  choices?: string[];
  examples?: string[];
};

export type PartType = {
  type: string;
  title: string;
  group: string;
  summary: string;
  material: string;
  color: Json;
  fixed: boolean;
  params: Param[];
  notes?: string;
  example?: Entry;
};

export type GoalField = { name: string; kind: string; required?: boolean; help?: string };
export type GoalType = { type: string; summary: string; fields: GoalField[]; example?: Entry };

export type Catalog = {
  format: string;
  table: { top: number; x: number[]; y: number[] };
  reach: { x: number[]; y: number[]; note?: string };
  workspace: { x: number[]; y: number[] };
  objects: { group: string; title: string; types: { type: string; title: string; summary: string }[] }[];
  materials: { key: string; title: string; note?: string; magnetic?: boolean }[];
  heads: { type: string; title: string; summary: string }[];
  goals: GoalType[];
  arms: { arm: string; title: string }[];
  gravity: string[];
  colors: string[];
  types: PartType[];
};

/** Where an object of the loaded scenario is written in its file. */
export type OutlineRow = { name: string; type: string; path: string };

export type Problem = { path: string; level: string; message: string; hint?: string };

const STEP = /^([a-z_]+)\[(\d+)\]$/;

/** "objects[2].contents[0]" as the keys to follow. */
function steps(path: string): (string | number)[] {
  const out: (string | number)[] = [];
  for (const part of path.split(".")) {
    const m = STEP.exec(part);
    if (m) out.push(m[1], Number(m[2]));
    else out.push(part);
  }
  return out;
}

export function entryAt(draft: Draft, path: string): Entry | null {
  let at: Json = draft;
  for (const key of steps(path)) {
    if (at === null || typeof at !== "object") return null;
    at = (at as Record<string, Json>)[key as string] ?? null;
  }
  return at !== null && typeof at === "object" && !Array.isArray(at) ? (at as Entry) : null;
}

function setIn(node: Json, keys: (string | number)[], change: (old: Json) => Json | undefined): Json {
  if (keys.length === 0) return change(node) as Json;
  const [key, ...rest] = keys;
  if (Array.isArray(node)) {
    const copy = node.slice();
    if (rest.length === 0) {
      const next = change(copy[key as number]);
      if (next === undefined) copy.splice(key as number, 1);
      else copy[key as number] = next;
    } else copy[key as number] = setIn(copy[key as number], rest, change);
    return copy;
  }
  const copy: Record<string, Json> = { ...((node as Record<string, Json>) ?? {}) };
  if (rest.length === 0) {
    const next = change(copy[key as string] ?? null);
    if (next === undefined) delete copy[key as string];
    else copy[key as string] = next;
  } else copy[key as string] = setIn(copy[key as string] ?? (typeof rest[0] === "number" ? [] : {}), rest, change);
  return copy;
}

/** Change the entry written at `path`. Keys set to undefined are taken out of the file. */
export function patchEntry(draft: Draft, path: string, patch: Record<string, Json | undefined>): Draft {
  return setIn(draft, steps(path), (old) => {
    const next: Record<string, Json> = { ...((old as Entry) ?? {}) };
    for (const [k, v] of Object.entries(patch)) {
      if (v === undefined) delete next[k];
      else next[k] = v;
    }
    return next;
  }) as Draft;
}

export function removeAt(draft: Draft, path: string): Draft {
  return setIn(draft, steps(path), () => undefined) as Draft;
}

/** Set or take out a value anywhere: `setValue(draft, "robot.head", "magnet")`. */
export function setValue(draft: Draft, path: string, value: Json | undefined): Draft {
  return setIn(draft, steps(path), () => value) as Draft;
}

export function objectsOf(draft: Draft): Entry[] {
  return Array.isArray(draft.objects) ? (draft.objects as Entry[]) : [];
}

export function goalsOf(draft: Draft): Entry[] {
  return Array.isArray(draft.goals) ? (draft.goals as Entry[]) : [];
}

export function addObject(draft: Draft, entry: Entry): { draft: Draft; path: string } {
  const list = objectsOf(draft);
  return { draft: { ...draft, objects: [...list, entry] }, path: `objects[${list.length}]` };
}

const NAME = /^[a-z][a-z0-9_]{0,31}$/;

export function validName(name: string) {
  return NAME.test(name);
}

/** `bolt`, then `bolt_2`, `bolt_3`: a name nothing in the scenario has yet. */
export function freeName(base: string, taken: Iterable<string>) {
  const used = new Set(taken);
  const stem = base.replace(/[^a-z0-9_]/g, "_").replace(/^[^a-z]+/, "").slice(0, 26) || "part";
  if (!used.has(stem)) return stem;
  for (let n = 2; ; n += 1) if (!used.has(`${stem}_${n}`)) return `${stem}_${n}`;
}

const REFERS = ["object", "container", "support", "zone"];

function renameInGoal(goal: Json, from: string, to: string): Json {
  if (goal === null || typeof goal !== "object" || Array.isArray(goal)) return goal;
  const out: Record<string, Json> = { ...goal };
  for (const key of REFERS) if (out[key] === from) out[key] = to;
  if (Array.isArray(out.objects)) out.objects = out.objects.map((n) => (n === from ? to : n));
  if (Array.isArray(out.of)) out.of = out.of.map((g) => renameInGoal(g, from, to));
  if (out.goal) out.goal = renameInGoal(out.goal, from, to);
  return out;
}

function renameInObjects(list: Json, from: string, to: string): Json {
  if (!Array.isArray(list)) return list;
  return list.map((raw) => {
    if (raw === null || typeof raw !== "object" || Array.isArray(raw)) return raw;
    const out: Record<string, Json> = { ...raw };
    if (out.on === from) out.on = to;
    if (out.in === from) out.in = to;
    if (out.contents) out.contents = renameInObjects(out.contents, from, to);
    return out;
  });
}

/** Give an object another name, everywhere the scenario speaks of it. */
export function renameObject(draft: Draft, path: string, from: string, to: string): Draft {
  let next = patchEntry(draft, path, { name: to });
  next = { ...next, objects: renameInObjects(next.objects ?? [], from, to) };
  for (const key of ["goals", "keep"]) {
    if (Array.isArray(next[key])) next = { ...next, [key]: (next[key] as Json[]).map((g) => renameInGoal(g, from, to)) };
  }
  if (next.focus === from) next = { ...next, focus: to };
  return next;
}

/**
 * Make an entry stand for several of its kind, or for one again. Several are called
 * `nut1`, `nut2`, and goals speak of them all as `nut*`, so what the goals name follows.
 */
export function setCount(draft: Draft, path: string, base: string, n: number): Draft {
  const entry = entryAt(draft, path);
  if (!entry) return draft;
  const was = typeof entry.count === "number" && entry.count > 1;
  const many = n > 1;
  let next = patchEntry(draft, path, { name: base, count: many ? n : undefined, ...(many ? {} : { step: undefined }) });
  if (was === many) return next;
  const from = was ? `${base}*` : base;
  const to = many ? `${base}*` : base;
  for (const key of ["goals", "keep"]) {
    if (Array.isArray(next[key])) next = { ...next, [key]: (next[key] as Json[]).map((g) => renameInGoal(g, from, to)) };
  }
  return next;
}

function mentions(goal: Json, name: string): boolean {
  if (goal === null || typeof goal !== "object" || Array.isArray(goal)) return false;
  const g = goal as Record<string, Json>;
  if (REFERS.some((key) => g[key] === name)) return true;
  if (Array.isArray(g.objects) && g.objects.includes(name)) return true;
  if (Array.isArray(g.of) && g.of.some((x) => mentions(x, name))) return true;
  return g.goal ? mentions(g.goal, name) : false;
}

/**
 * Take an object out, with what could not stand without it: goals that name it, and
 * the "on" or "in" of things that were placed on it (they go back to the table where they are).
 */
export function deleteObject(draft: Draft, path: string, name: string, where: Record<string, number[]>): Draft {
  let next = removeAt(draft, path);
  for (const key of ["goals", "keep"]) {
    if (Array.isArray(next[key])) next = { ...next, [key]: (next[key] as Json[]).filter((g) => !mentions(g, name)) };
  }
  next = {
    ...next,
    objects: objectsOf(next).map((o) => {
      if (o.on !== name && o.in !== name) return o;
      const { on: _on, in: _in, offset: _offset, ...rest } = o;
      void _on;
      void _in;
      void _offset;
      const at = typeof o.name === "string" ? where[o.name] : undefined;
      return at ? { ...rest, at: [round(at[0]), round(at[1])] } : rest;
    }),
  };
  if (next.focus === name) {
    const { focus: _focus, ...rest } = next;
    void _focus;
    next = rest;
  }
  return next;
}

export function round(value: number, places = 3) {
  const k = 10 ** places;
  return Math.round(value * k) / k;
}

/**
 * A place on the table for a new part: inside the part of the table things are put on
 * by default, as far as it can be from everything that is there already.
 */
export function freeSpot(taken: number[][], area: { x: number[]; y: number[] }): [number, number] {
  let best: [number, number] = [(area.x[0] + area.x[1]) / 2, (area.y[0] + area.y[1]) / 2];
  if (taken.length === 0) return [round(best[0], 2), round(best[1], 2)];
  let far = -1;
  const nx = 7;
  const ny = 11;
  for (let i = 0; i < nx; i += 1) {
    for (let j = 0; j < ny; j += 1) {
      const x = area.x[0] + ((area.x[1] - area.x[0]) * i) / (nx - 1);
      const y = area.y[0] + ((area.y[1] - area.y[0]) * j) / (ny - 1);
      let near = Infinity;
      for (const p of taken) near = Math.min(near, Math.hypot(p[0] - x, p[1] - y));
      // Of two places as free as each other, the one nearer the middle.
      const score = Math.min(near, 0.16) - 0.02 * Math.hypot(x - best[0], y - best[1]);
      if (score > far) {
        far = score;
        best = [x, y];
      }
    }
  }
  return [round(best[0], 2), round(best[1], 2)];
}

/** A file name for a scenario called this: "Sort the bolts" gives sort_the_bolts. */
export function fileName(title: string, taken: Iterable<string>) {
  const used = new Set(taken);
  const stem =
    title
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_+|_+$/g, "")
      .slice(0, 40) || "scenario";
  if (!used.has(stem)) return stem;
  for (let n = 2; ; n += 1) if (!used.has(`${stem}_${n}`)) return `${stem}_${n}`;
}

export function blankScenario(title: string, format: string): Draft {
  return { robotsim: format, name: title, robot: { head: "gripper" }, objects: [], goals: [] };
}

/** What a goal is made of when it is first added: the first things of the right kind. */
export function starterGoal(type: GoalType, names: { movable: string[]; holders: string[]; all: string[] }): Entry {
  const goal: Entry = { type: type.type };
  for (const field of type.fields) {
    if (!field.required) continue;
    if (field.kind === "object") goal[field.name] = names.movable[0] ?? names.all[0] ?? "";
    else if (field.kind === "container" || field.kind === "support" || field.kind === "zone") {
      goal[field.name] = names.holders.find((n) => n !== goal.object) ?? names.all.find((n) => n !== goal.object) ?? "";
    } else if (field.kind === "objects") goal[field.name] = names.movable.slice(0, 2);
    else if (field.kind === "position") goal[field.name] = [0.5, 0, 0.5];
    else if (type.example && field.name in type.example) goal[field.name] = type.example[field.name];
  }
  return goal;
}
