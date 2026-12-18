export function errorText(e: unknown) {
  if (e instanceof Error) return e.message;
  return typeof e === "string" ? e : JSON.stringify(e);
}

export function clockTime() {
  return new Date().toLocaleTimeString([], { hour12: false });
}

/** A signed number with a real minus sign and a fixed number of decimals. */
export function signed(value: number | undefined | null, digits = 3) {
  if (value === undefined || value === null || !Number.isFinite(value)) return "–";
  const text = Math.abs(value).toFixed(digits);
  return value < 0 && Number(text) !== 0 ? `−${text}` : text;
}

export function degrees(radians: number) {
  return `${signed((radians * 180) / Math.PI, 1)}°`;
}

/** Simulated seconds for a step count at the daemon's 240 Hz tick. */
export function simSeconds(steps: number) {
  return `${(steps / 240).toFixed(2)} s`;
}

/** Scenario and controller keys such as "pick_place_v0" as plain words. */
export function plainName(key: string) {
  const words = key.replace(/_v\d+$/, "").replace(/\.py$/, "").replace(/_/g, " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/** True when the keyboard belongs to a text field, so shortcuts should stay out of the way. */
export function isTyping(target: EventTarget | null) {
  if (!(target instanceof HTMLElement)) return false;
  if (target.tagName === "TEXTAREA" || target.tagName === "SELECT" || target.isContentEditable) return true;
  if (!(target instanceof HTMLInputElement)) return false;
  return !["range", "checkbox", "radio", "button"].includes(target.type);
}

/** Centimetres with one decimal, for lengths given in metres. */
export function centimetres(metres: number | undefined | null) {
  if (metres === undefined || metres === null || !Number.isFinite(metres)) return "–";
  return `${signed(metres * 100, 1)} cm`;
}

// What the things in the loaded world are called. In the simulator their
// names are identifiers ("steel_bin", "bolt2"); a person reads words.
const labels = new Map<string, string>();
const fixtures = new Set<string>();
// Any of those names where it stands as a word of its own, the longest first: "steel_bin" before "bin".
let anyName: RegExp | null = null;

/** Tell the formatters what is in the world that was just loaded. */
export function setWorldNames(bodies: { name: string; label?: string; handle?: boolean }[]) {
  labels.clear();
  fixtures.clear();
  for (const body of bodies) {
    if (body.label) labels.set(body.name, body.label);
    if (body.handle) fixtures.add(body.name);
  }
  const names = bodies
    .map((b) => b.name)
    .filter(Boolean)
    .sort((a, b) => b.length - a.length)
    .map((n) => n.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  anyName = names.length > 0 ? new RegExp(`(^|[^A-Za-z0-9_])(${names.join("|")})(?![A-Za-z0-9_])`, "g") : null;
}

/** A drawer, a door: something that is taken by its handle. A hand on it is a hand on the handle. */
export function isFixture(name: string | null | undefined) {
  return !!name && fixtures.has(name);
}

/** What to call a body from the simulator in a sentence: "steel_bin" is "steel bin", "bolt2" is "bolt 2". */
export function bodyName(name: string) {
  return labels.get(name) ?? name.replace(/_/g, " ").replace(/([A-Za-z])(\d+)$/, "$1 $2");
}

/** A body in the middle of a sentence: "the hammer", but "bolt 2", which is called by its number. */
export function theBody(name: string) {
  const spoken = bodyName(name);
  return /\d$/.test(spoken) ? spoken : `the ${spoken}`;
}

/**
 * A sentence from the simulator (a goal, what the autopilot is doing) with each thing called by its spoken name.
 * With `articles` a thing is named as the middle of a sentence names it: "Carrying hammer to tray" becomes
 * "Carrying the hammer to the tray", while "bolt2" stays "bolt 2" and a thing that already has its article keeps it.
 */
export function inWords(text: string | null | undefined, articles = false) {
  const out = text ?? "";
  if (!out || !anyName) return out;
  // One pass over the sentence, so that the words put in for one thing are never read as the name of another.
  return out.replace(anyName, (_all, before: string, name: string, at: number, whole: string) => {
    const led = /(^|[^A-Za-z])(the|its|a|an|this|that|each|every|another) $/i.test(whole.slice(0, at) + before);
    return before + (articles && !led ? theBody(name) : bodyName(name));
  });
}

/**
 * How far the task is from done, as one distance in metres: the cube's centre
 * to where it has to end up, in a straight line, or the tool to the cube for a
 * task with no goal position. Measured from the positions themselves, so a
 * cube held in the air above its goal is not "0 cm away".
 */
export function goalDistance(state: {
  obs: { cube_position: number[]; target_position: number[] | null };
  info: { dist_to_cube?: number };
}): { value: number | undefined; label: string } {
  const goal = state.obs.target_position;
  if (!goal) return { value: state.info.dist_to_cube, label: "Tool to cube" };
  const cube = state.obs.cube_position;
  return { value: Math.hypot(cube[0] - goal[0], cube[1] - goal[1], cube[2] - goal[2]), label: "Cube to goal" };
}

/** A sentence, a goal or a name with its first letter in upper case. */
export function capital(text: string) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** A reason the simulator gives as a clause ("it weighs 5 kg and ..."), set as a sentence of its own. */
export function sentence(text: string) {
  const s = text.trim();
  if (!s) return s;
  return capital(s) + (/[.!?]$/.test(s) ? "" : ".");
}

/** A mass given in kilograms, in the unit a person would say it in. */
export function massText(kg: number | undefined | null) {
  if (kg === undefined || kg === null || !Number.isFinite(kg)) return "–";
  if (kg <= 0) return "Fixed";
  if (kg < 0.9995) return `${(kg * 1000).toFixed(kg < 0.001 ? 2 : kg < 0.01 ? 1 : 0)} g`;
  return `${kg.toFixed(kg < 10 ? 2 : 1)} kg`;
}

/** Width, depth and height in centimetres, or in millimetres for something small (a screw, a nut). */
export function sizeText(size: number[] | undefined | null) {
  if (!size || size.length < 3) return "–";
  if (Math.max(...size) < 0.05) return `${size.map((v) => (v * 1000).toFixed(1)).join(" × ")} mm`;
  return `${size.map((v) => (v * 100).toFixed(1)).join(" × ")} cm`;
}

/** Simulated seconds as a clock reading. */
export function seconds(value: number | undefined | null, digits = 1) {
  if (value === undefined || value === null || !Number.isFinite(value)) return "–";
  return `${value.toFixed(digits)} s`;
}

/** How far a fixture's moving part has travelled: centimetres for a slide, degrees for a hinge. */
export function travelText(kind: "slide" | "hinge", value: number, upper: number) {
  if (kind === "hinge") return `${signed((value * 180) / Math.PI, 0)}° of ${signed((upper * 180) / Math.PI, 0)}°`;
  return `${signed(value * 100, 1)} of ${signed(upper * 100, 1)} cm`;
}

/**
 * What kind of thing it is. The simulator puts the material in front when the scenario names
 * one ("Steel plate"); the material is shown beside it here, so it is said once.
 */
export function kindTitle(body: { title?: string; type?: string; material_title?: string }) {
  const title = body.title ?? body.type ?? "";
  const made = body.material_title ?? "";
  if (made && title.length > made.length + 1 && title.toLowerCase().startsWith(`${made.toLowerCase()} `)) {
    return capital(title.slice(made.length + 1));
  }
  return title;
}

/** One line about a thing in the world: what it is called, what it is, how heavy. */
export function thingSummary(body: { name: string; title?: string; type?: string; material?: string; material_title?: string; mass?: number; static?: boolean }) {
  const name = bodyName(body.name);
  const kind = kindTitle(body).toLowerCase();
  const made = body.material && body.material !== "plain" ? (body.material_title ?? body.material).toLowerCase() : "";
  const what = [made, kind === name.toLowerCase() && !made ? "" : kind].filter(Boolean).join(" ");
  const weight = body.static ? "fixed in place" : massText(body.mass);
  return [name, [what, weight].filter(Boolean).join(", ")].filter(Boolean).join(" · ");
}
