// Shapes of the daemon's JSON-RPC payloads (see docs/PROTOCOL.md).

export type HeadType = "gripper" | "suction" | "magnet" | "welder" | "pusher";

/** One seam between two parts, as the torch's observation reports it. */
export type SeamState = {
  between: [string, string];
  kind: string;
  /** Where it runs in the world now: start and end of each straight piece. */
  path: number[][][];
  length: number;
  fused_length: number;
  /** Fused share of the seam, 0 to 1. */
  coverage: number;
};

/** What the head on the flange is doing. Everything in it is measured. */
export type ToolState = {
  type: HeadType;
  /** The command: closed, vacuum on, magnet powered, arc struck. */
  on: boolean;
  /** What it actually holds, by name. */
  holding: string | null;
  /** Why it is not doing what it was told, in the simulator's words ("No seal: cardboard is too porous"). */
  note: string;
  // gripper: the gap between the pads and the gap it was asked for (metres), the squeeze (newtons),
  // and which way the fingers are travelling: "" once they are still or where they were asked to be
  opening?: number;
  max_opening?: number;
  asked_opening?: number;
  force?: number;
  moving?: "closing" | "opening" | "";
  // suction: the seal, what it can hold and what hangs on it (newtons)
  sealed?: boolean;
  capacity?: number;
  load?: number;
  touching?: boolean;
  // magnet: how far it is powered (0 to 1) and how hard it pulls on what is nearest (newtons)
  power?: number;
  pull?: number;
  holding_all?: string[];
  // welder
  arc?: boolean;
  arc_on?: string | null;
  arc_point?: number[] | null;
  seam?: [string, string] | null;
  seams?: SeamState[];
};

/** One goal of a scenario, checked against the world on every step. */
export type GoalState = {
  type: string;
  text: string;
  met: boolean;
  detail?: string;
};

export type Obs = {
  t: number;
  /** Simulated seconds since the reset. */
  time?: number;
  joint_positions: number[];
  joint_velocities: number[];
  /** Pose of the tool centre point: the middle of the grasp, the lip of the cup, the end of the wire. */
  ee_position: number[];
  ee_orientation: number[];
  /** The object the task is about (the stock cube, or a scenario's focus). */
  cube_position: number[];
  cube_orientation?: number[];
  /** What the tool was told: 1 = open or off, 0 = closed or on. */
  gripper: number;
  /** Measured gap between the finger pads, metres. */
  gripper_opening?: number;
  /** True only while the head really holds something: a pinch, a seal, steel on the magnet. */
  grasped: boolean;
  grasped_object?: string | null;
  /** How hard the head holds it, newtons. */
  grip_force?: number;
  tool?: ToolState;
  objects?: Record<string, number[]>;
  object_orientations?: Record<string, number[]>;
  /** Moving parts of fixtures: metres for a slide, radians for a hinge. */
  joints?: Record<string, Record<string, number>>;
  goals?: GoalState[];
  target_position: number[] | null;
  target_yaw?: number;
};

export type StepInfo = {
  t?: number;
  phase?: string;
  success?: boolean;
  error?: string;
  table_contact?: boolean;
  dist_to_cube?: number;
  dist_cube_target?: number;
  height_error?: number;
  goals_met?: number;
  goals_total?: number;
  [key: string]: unknown;
};

export type SimState = {
  obs: Obs;
  reward: number;
  done: boolean;
  info: StepInfo;
};

export type Hello = {
  protocol_version: string;
  engine: string;
  capabilities: {
    camera?: boolean;
    agents?: boolean;
    camera_views?: string[];
    modes?: string[];
    scenarios?: string[];
    heads?: string[];
    [key: string]: unknown;
  };
};

/** The head as the robot carries it: what it is called and how it is set up. */
export type HeadInfo = {
  type: HeadType;
  title: string;
  /** Can it carry things? */
  holds: boolean;
  /** Does it have an on/off command? A pusher has none. */
  switch: boolean;
  /** How close to a surface the tool centre point may be taken, metres. */
  floor: number;
  [key: string]: unknown;
};

export type HeadChoice = { type: HeadType; title: string; summary: string };

/** What the design can carry, worked out from its motors and its head. */
export type Payload = {
  kg: number | null;
  limited_by: "arm" | "head" | string;
  /** What the arm's joints can hold up at this reach. */
  arm_kg: number | null;
  head_kg: number | null;
  weakest_joint?: string;
  head_basis?: string;
  /** The force the head is built with: per finger for a gripper, the pull of a cup or a magnet (N). */
  head_force?: number | null;
  /** What that force holds, for a surface or two worth naming. */
  examples?: { of: string; kg: number }[];
  holds: boolean;
};

export type Problem = { path: string; message: string; hint?: string; level?: string };

export type ScenarioEntry = {
  key: string;
  display_name: string;
  uses_gripper: boolean;
  instruction?: string;
  description?: string;
  group?: string;
  /** The head the task is written for. None for a file that did not load. */
  head?: HeadType | null;
  arm?: string | null;
  max_steps?: number;
  autopilot?: boolean;
  goals?: string[];
  rules?: string[];
  objects?: number;
  time_limit?: number;
  file?: string | null;
  /** Where it comes from: the three original tasks, the library, or a file in the scenarios folder. */
  source?: "built-in" | "library" | "file";
  /** False for a file that does not load; `problems` says why. */
  ok?: boolean;
  problems?: Problem[];
  modified?: number;
};

export type ScenarioList = {
  scenarios: ScenarioEntry[];
  groups: string[];
  user_group: string;
  user_dir: string;
};

export type RobotInfo = {
  robot_key: string;
  robot_name: string;
  dof: number;
  joint_names?: string[];
  joint_lower: number[];
  joint_upper: number[];
  home_joint_positions?: number[];
  ee_link_name: string;
  gripper_max_opening?: number;
  table_top?: number;
  /** Lowest the tool centre point may be driven by hand over the bare table. */
  tool_floor?: number;
  head?: HeadInfo;
  /** The head that was swapped in, if it is not the task's own. */
  head_override?: HeadType | null;
  heads?: HeadChoice[];
  payload?: Payload;
  task?: ScenarioEntry;
  scenario: string;
  /** The head has an on/off command. */
  uses_gripper: boolean;
  has_autopilot?: boolean;
  /** Why there is no autopilot, when there is none. */
  autopilot_note?: string;
  gravity?: number[];
  table_material?: string;
};

export type RobotEntry = { key: string; display_name: string };

/** Who drives the arm: the task's own controller, an agent file, or you. */
export type Mode = "auto" | "agent" | "manual";

export type LogLevel = "info" | "ok" | "warn" | "error";
export type LogEntry = { id: number; time: string; level: LogLevel; text: string };

// ---- scene description (sim.scene.get) and poses (sim.state.get {poses: true}) ----

/** How a surface takes the light. */
export type Look = { roughness: number; metalness: number; opacity: number };

export type SceneShape = {
  type:
    | "box" | "cylinder" | "sphere" | "capsule" | "tube" | "cone" | "prism" | "mesh"
    // Fasteners: a turned profile, a screw thread, a bent wire, a flat ring with teeth or a split.
    | "lathe" | "thread" | "wire" | "washer";
  extents?: number[];
  radius?: number;
  inner_radius?: number;
  /** Along local Z. A capsule's length leaves out its round ends. */
  length?: number;
  /** Cone and prism: how many flat sides. 0 is a round cone. */
  sides?: number;
  /** Prism: the radius of a round hole through it (a nut). */
  hole?: number;
  /** Lathe: the outline [[r, z], ...] that is turned round Z. */
  profile?: number[][];
  /** Thread: the radius at the root, the distance from ridge to ridge, how long the point is and its kind. */
  minor?: number;
  pitch?: number;
  tip?: number;
  point?: string;
  starts?: number;
  /** Wire: its radius and the points it runs through. */
  wire?: number;
  points?: number[][];
  closed?: boolean;
  /** Washer: how many teeth, on which edge ("outside" | "inside"), or one cut through it. */
  teeth?: number;
  teeth_on?: string;
  split?: boolean;
  /** Mesh: x, y, z of every corner, then three corners per triangle. */
  vertices?: number[];
  indices?: number[];
  position: number[];
  orientation: number[];
  rgba: number[];
  look?: Look;
  /** What the piece is: "wall", "handle", "head", ... */
  role?: string;
};

export type SceneLink = { index: number; name: string; shapes: SceneShape[] };

export type SceneBody = {
  id: number;
  name: string;
  kind: "robot" | "table" | "object" | "target";
  /** For things from the catalog: object, container, surface, fixture, tool, part or zone. */
  category?: string;
  /** A drawer, a door: a hand takes it by its handle. */
  handle?: boolean;
  type?: string;
  title?: string;
  material?: string;
  material_title?: string;
  /** What a part made to a standard says about itself: [["Thread", "M8x1.25"], ["Wrench", "13 mm"]]. */
  details?: [string, string][];
  /** What to call it, when its name alone would mislead. */
  label?: string;
  /**
   * Can the head that is mounted pick it up, and if not, why. Absent where the question does not apply.
   * `share` is its weight as a part of what the head holds at rest, `carry` whether that leaves enough
   * in hand to carry it about, and `doubt` says why it may be dropped although it can be picked up.
   */
  hold?: { ok: boolean; why: string; share?: number; carry?: boolean; doubt?: string };
  /** Kilograms. */
  mass?: number;
  /** Width, depth and height of its bounding box, metres. */
  size?: number[] | null;
  /** Fixed in place. */
  static?: boolean;
  links: SceneLink[];
};

export type SceneDesc = {
  up: string;
  units: string;
  /** Link whose frame is the tool centre point. */
  ee_link: string;
  /** Link whose frame is the wrist camera (+Z forward, +Y down). */
  camera_link?: string | null;
  camera_fov?: number;
  /** The flange and everything mounted on it: pressing on these in manual mode takes hold of the tool. */
  tool_links?: string[];
  table_top?: number;
  gripper_max_opening?: number;
  head?: HeadInfo;
  scene_version: number;
  bodies: SceneBody[];
};

/** Body id to one `[x, y, z, qx, qy, qz, qw]` per link, base first. */
export type Poses = Record<string, number[][]>;

/** sim.welds.get: every seam and every bead the torch has laid. */
export type WeldSeam = {
  between: [string, string];
  kind: string;
  /** Body id of the part the seam is measured on. */
  body: number;
  /** Straight pieces of the seam, in that part's frame. */
  segments: number[][][];
  /** The points the seam fuses at, in that part's frame, and which have fused ("0011100"). */
  cells: number[][];
  fused: string;
  length: number;
  fused_length: number;
  coverage: number;
};

export type WeldBead = { body: number; link: number; p: number[] };

export type Welds = {
  version: number;
  seams: WeldSeam[];
  beads: WeldBead[];
  /** A comfortable travel speed for a sound weld, and the fastest that still fuses (m/s). */
  good_speed: number;
  max_speed: number;
};

export type RunResult = { success: boolean; steps: number; message?: string };

export type ControlState = {
  /** A controller is driving right now. */
  enabled: boolean;
  mode: string;
  agent: string | null;
  /** An attempt is under way; it stays true while paused. */
  run_active?: boolean;
  phase?: string | null;
  phases?: string[];
  /** What the autopilot is doing for the current phase, in words. */
  activity?: string | null;
};

/** A handle the hand is leading along its own path: a drawer on its slide, a door on its hinge. */
export type Guided = {
  object: string;
  part: string;
  kind: "slide" | "hinge";
  /** Metres for a slide, radians for a hinge. */
  value: number;
  lower: number;
  upper: number;
};

export type ManualState = {
  engaged: boolean;
  reachable: boolean;
  goal_position: number[] | null;
  goal_yaw: number | null;
  joint_goal: number[] | null;
  /** What the arm was stopped against, if anything. */
  blocked: string | null;
  /** The stop was a part reaching the end of its travel (a button pressed home), not a collision. */
  blocked_at_end?: boolean;
  /** The object the head carries, once the arm has set it down on something. */
  resting?: string | null;
  /** What it was set down on. */
  resting_on?: string | null;
  /** What a cup or a magnet has taken hold of while it still stands on its support. */
  held_on?: string | null;
  guided?: Guided | null;
  /** The drawer or door whose handle the open fingers have come down to. */
  at_handle?: string | null;
  gripper: number;
  tool_on?: boolean;
};

/** What the simulator was last reset to. */
export type SessionInfo = {
  seed: number;
  robot_key: string;
  scenario: string;
  head: HeadType;
  head_override: HeadType | null;
};

export type LiveState = SimState & {
  control?: ControlState;
  manual?: ManualState;
  result?: RunResult | null;
  session?: SessionInfo;
  scene_version?: number;
  /** Changes whenever a bead is laid or a piece of seam fuses. Null in a scene with nothing to weld. */
  welds_version?: number | null;
  /** Changes whenever a file in the scenarios folder is added, edited or removed. */
  scenarios_version?: string;
  /** The file of the scenario that is loaded has been edited since. */
  scenario_changed?: boolean;
  poses?: Poses;
};

/** Reply to sim.reset. */
export type ResetReply = { obs: Obs; info: SessionInfo };

/** Reply to sim.target.set: the joint angles the arm will actually go to. */
export type JointReply = {
  ok: boolean;
  clamped: boolean;
  joint_positions: number[];
};

/** Reply to sim.target.pose: what the arm can actually do with the request. */
export type PoseReply = {
  ok: boolean;
  reachable: boolean;
  clamped: boolean;
  /** What held a clamped goal back. Only "ceiling" and "column" are limits of reach. */
  limit?: "floor" | "ceiling" | "column" | "resting" | "blocked" | null;
  /** The simulator moved the request on purpose: onto a handle's path, or to within a moment's travel. */
  adjusted?: boolean;
  guided?: Guided | null;
  position: number[];
  yaw: number;
  joint_positions: number[];
};

/** Reply to sim.target.above: where the move ends, the place it is for, and how many legs it takes. */
export type AboveReply = PoseReply & { spot: Approach; legs: number };

/** Reply to sim.tool.set. */
export type ToolReply = { ok: boolean; on: boolean; switch: boolean; head: HeadType };

/** Where the mounted head takes hold of a thing from above (sim.approach.get). */
export interface Approach {
  name: string;
  /** Where the tool centre is when the head takes hold. */
  position: [number, number, number];
  /** How high the thing stands. */
  top: number;
  /** The heading to turn the tool to; null when the head does not care. */
  yaw: number | null;
  /** The place on the thing, when it is not simply its middle: "handle", "seam". */
  grip: string;
  /** How far what the head carries reaches below the tool centre (0 with an empty hand). */
  hang?: number;
}
