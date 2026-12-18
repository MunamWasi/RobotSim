import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowCounterClockwiseIcon,
  ArrowUUpLeftIcon,
  ArrowUUpRightIcon,
  ArrowsInLineHorizontalIcon,
  ArrowsOutLineHorizontalIcon,
  CaretUpDownIcon,
  CheckCircleIcon,
  CopyIcon,
  MoonIcon,
  PauseIcon,
  PlayIcon,
  PowerIcon,
  ShuffleIcon,
  SkipForwardIcon,
  SunIcon,
  VideoCameraIcon,
  WarningCircleIcon,
  XIcon,
} from "@phosphor-icons/react";
import { RpcError, SimClient } from "./simClient";
import { ChoiceList, EventLog, GoalList, Group, IconButton, KeyLegend, Notice, PhaseTrack, Segmented, Select, Sparkline, Stat } from "./components";
import {
  bodyName,
  capital,
  centimetres,
  clockTime,
  degrees,
  errorText,
  goalDistance,
  inWords,
  isTyping,
  kindTitle,
  massText,
  plainName,
  sentence,
  setWorldNames,
  signed,
  simSeconds,
  sizeText,
  theBody,
  travelText,
} from "./format";
import { flatYaw, nearestGraspYaw, toolYaw } from "./pose";
import { addPart, duplicate, isMany, isNested, moveTo as movePart, rowOf, turnBy } from "./builder/actions";
import { deleteObject, goalsOf } from "./builder/draft";
import type { PartType } from "./builder/draft";
import { BuildInspector, PartsPanel } from "./builder/Panels";
import type { BuildTab } from "./builder/Panels";
import { useBuilder } from "./builder/useBuilder";
import { ScenarioBrowser } from "./ScenarioBrowser";
import { HEAD_TITLES, headWords, heldWords, holdNote, seamProgress, toolReading } from "./tool";
import { PAD_LABELS, useGamepad } from "./useGamepad";
import type { PadAction } from "./useGamepad";
import { NO_JOG, useManualDrive } from "./useManualDrive";
import type { JogInput } from "./useManualDrive";
import { Viewport3D } from "./viewport/Viewport3D";
import type { SceneRenderer, SnapTarget, ViewPreset } from "./viewport/SceneRenderer";
import type {
  AboveReply,
  HeadType,
  Hello,
  JointReply,
  LiveState,
  LogEntry,
  LogLevel,
  Mode,
  Obs,
  Problem,
  ResetReply,
  RobotEntry,
  RobotInfo,
  SceneDesc,
  ScenarioList,
  ToolReply,
  Welds,
} from "./types";
import "./App.css";

type Status = "offline" | "connecting" | "live";
type Workspace = "run" | "build";
type Theme = "dark" | "light";
type RightTab = "overview" | "raw";
type RawTab = "obs" | "step" | "hello";
type ResetOptions = { robot?: string; scenario?: string; seed?: number; head?: HeadType | null; quiet?: boolean };

const HISTORY = 160;
const LOG_LIMIT = 200;
const DAEMON_COMMAND = "./run";
/** The daemon protocol this build of Studio speaks (docs/PROTOCOL.md). */
const PROTOCOL = "0.5";
const TOOL_CEILING = 1.3;
/** The simulator's code for a scenario that does not load; the reply says what is wrong with it. */
const BAD_SCENARIO = -32010;

const VIEW_OPTIONS: { value: ViewPreset; label: string }[] = [
  { value: "orbit", label: "Perspective" },
  { value: "top", label: "Top" },
  { value: "side", label: "Side" },
  { value: "front", label: "Front" },
];

const NOTHING_SEEN = {
  enabled: false,
  runActive: false,
  result: false,
  grasped: false,
  blocked: null as string | null,
  resting: null as string | null,
  guided: null as string | null,
  goals: "",
  error: "",
  t: -1,
};

function initialTheme(): Theme {
  const saved = window.localStorage.getItem("robotsim-theme");
  if (saved === "dark" || saved === "light") return saved;
  return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

/** The scenario a first visit opens on. Later visits open on the one that was open last. */
const FIRST_SCENARIO = "tidy_the_bench";

function initialScenario(): string {
  return window.localStorage.getItem("robotsim-scenario") || FIRST_SCENARIO;
}

/** What a scenario file's problems say, one line each. */
function problemLines(problems: Problem[]) {
  return problems.slice(0, 4).map((p) => [p.path ? `${p.path}: ${p.message}` : p.message, p.hint].filter(Boolean).join(" "));
}

export default function App() {
  const client = useMemo(() => new SimClient(), []);

  // connection
  const [url, setUrl] = useState("ws://127.0.0.1:8765");
  const [status, setStatus] = useState<Status>("offline");
  const [connectError, setConnectError] = useState<string | null>(null);
  const [hello, setHello] = useState<Hello | null>(null);

  // catalog
  const [robots, setRobots] = useState<RobotEntry[]>([]);
  const [library, setLibrary] = useState<ScenarioList | null>(null);
  const [agents, setAgents] = useState<string[]>([]);

  // episode setup: what the simulator was last reset to
  const [robotKey, setRobotKey] = useState("six_axis_arm");
  const [scenarioKey, setScenarioKey] = useState(initialScenario);
  const [headChoice, setHeadChoice] = useState<HeadType | null>(null);
  const [seed, setSeed] = useState(0);
  const [robotInfo, setRobotInfo] = useState<RobotInfo | null>(null);

  // live state
  const [sim, setSim] = useState<LiveState | null>(null);
  const [scene, setScene] = useState<SceneDesc | null>(null);
  const [welds, setWelds] = useState<Welds | null>(null);
  const [history, setHistory] = useState<number[]>([]);
  const [toolSpeed, setToolSpeed] = useState(0);

  // controller
  const [mode, setMode] = useState<Mode>("auto");
  const [agentName, setAgentName] = useState("");
  const [controlHz, setControlHz] = useState(120);
  const [toolOn, setToolOn] = useState(false);
  const [jointDraft, setJointDraft] = useState<number[] | null>(null);
  const [device, setDevice] = useState<"keys" | "pad">("keys");

  // view
  const [theme, setTheme] = useState<Theme>(initialTheme);
  const [view, setView] = useState<ViewPreset | null>("orbit");
  const [wristCam, setWristCam] = useState(true);
  const [rightTab, setRightTab] = useState<RightTab>("overview");
  const [rawTab, setRawTab] = useState<RawTab>("obs");
  const [log, setLog] = useState<LogEntry[]>([]);
  const [copied, setCopied] = useState(false);
  const [browsing, setBrowsing] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);
  const [loadProblem, setLoadProblem] = useState<{ name: string; lines: string[] } | null>(null);
  const [fileChanged, setFileChanged] = useState(false);

  // building a scenario
  const [workspace, setWorkspace] = useState<Workspace>("run");
  const [buildTab, setBuildTab] = useState<BuildTab>("part");
  const [naming, setNaming] = useState<string | null>(null);
  const lastSize = useRef<string | null>(null);
  const rereading = useRef(false);
  /** Manual was switched on for want of an autopilot, not by a choice. */
  const fellBack = useRef(false);

  const logId = useRef(0);
  const rendererRef = useRef<SceneRenderer | null>(null);
  const wristCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const sceneVersion = useRef(-1);
  const weldsVersion = useRef<number | null>(-1);
  const weldsBusy = useRef(false);
  const listVersion = useRef("");
  const reloadRefused = useRef("");
  const autoConnect = useRef(false);
  const attempt = useRef(0);
  const leaving = useRef(false);
  const toolBusy = useRef(false);
  const toolOnRef = useRef(false);
  const toggleQueue = useRef<Promise<void>>(Promise.resolve());
  const jointSentAt = useRef(0);
  const jointRequest = useRef(0);
  const analog = useRef<JogInput>(NO_JOG);
  const speedFrom = useRef<{ time: number; at: number[] } | null>(null);
  // What the last poll looked like, to notice changes worth showing at once or logging.
  const seen = useRef({ ...NOTHING_SEEN });

  const live = status === "live";
  const building = workspace === "build";
  const obs: Obs | null = sim?.obs ?? null;
  const ready = live && obs !== null;
  const info = sim?.info;
  const control = sim?.control;
  const running = control?.enabled ?? false;
  const runActive = control?.run_active ?? false;
  const result = sim?.result ?? null;
  const blocked = sim?.manual?.blocked ?? null;
  const atEnd = sim?.manual?.blocked_at_end ?? false;
  const guided = sim?.manual?.guided ?? null;
  const atHandle = sim?.manual?.at_handle ?? null;
  // What the head carries has been set down on something: news, not a warning.
  const resting = sim?.manual?.resting ?? null;
  const restingOn = sim?.manual?.resting_on ?? null;
  const scenarios = useMemo(() => library?.scenarios ?? [], [library]);
  const task = robotInfo?.task ?? scenarios.find((s) => s.key === scenarioKey);
  const manual = mode === "manual";
  const head: HeadType = robotInfo?.head?.type ?? scene?.head?.type ?? "gripper";
  const words = headWords(head);
  const hasSwitch = robotInfo?.head?.switch ?? true;
  const tableTop = robotInfo?.table_top ?? 0.42;
  const toolFloor = robotInfo?.tool_floor ?? 0.451;
  const fingertip = head === "gripper" ? 0.025 : 0;
  const things = useMemo(() => (scene?.bodies ?? []).filter((b) => b.kind === "object" && b.category !== "zone"), [scene]);
  const movable = useMemo(() => things.filter((b) => !b.static), [things]);

  const pushLog = useCallback((level: LogLevel, text: string) => {
    logId.current += 1;
    const entry: LogEntry = { id: logId.current, time: clockTime(), level, text };
    setLog((prev) => [entry, ...prev].slice(0, LOG_LIMIT));
  }, []);

  const reportError = useCallback((text: string) => pushLog("error", text), [pushLog]);
  const usingKeys = useCallback(() => setDevice("keys"), []);
  const usingPad = useCallback(() => setDevice("pad"), []);

  const drive = useManualDrive({
    client,
    renderer: rendererRef,
    active: ready && manual && !building,
    floor: toolFloor,
    ceiling: TOOL_CEILING,
    analog,
    onKeys: usingKeys,
    onError: reportError,
  });
  const { limit, moveTo, adopt, release, sync, bind } = drive;

  const goOffline = useCallback(() => {
    setStatus("offline");
    setHello(null);
    setSim(null);
    setScene(null);
    setWelds(null);
    setRobotInfo(null);
    setJointDraft(null);
    setHistory([]);
    setBrowsing(false);
    setSelected(null);
    setLoadProblem(null);
    setFileChanged(false);
    sceneVersion.current = -1;
    weldsVersion.current = -1;
  }, []);

  useEffect(() => {
    client.onClose = () => {
      goOffline();
      if (!leaving.current) setConnectError("The simulator closed the connection.");
      leaving.current = false;
    };
    return () => {
      client.onClose = null;
      client.close();
    };
  }, [client, goOffline]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    window.localStorage.setItem("robotsim-theme", theme);
  }, [theme]);

  useEffect(() => {
    window.localStorage.setItem("robotsim-scenario", scenarioKey);
  }, [scenarioKey]);

  // ---- actions ----
  const controlParams = useCallback(
    (over: { mode?: Mode; agent?: string } = {}) => {
      const m = over.mode ?? mode;
      const a = over.agent ?? agentName;
      const params: Record<string, unknown> = { mode: m, control_hz: controlHz };
      if (m === "agent" && a) params.agent = a;
      return params;
    },
    [mode, agentName, controlHz],
  );

  const refreshScenarios = useCallback(async () => {
    try {
      setLibrary(await client.call<ScenarioList>("sim.scenarios.list"));
    } catch {
      // the list on screen stays as it was
    }
  }, [client]);

  /**
   * Reset the world, to another arm, scenario, head or layout if asked. What
   * the screen says is loaded is always what the simulator answered: a
   * scenario that does not load leaves everything as it was and says why.
   */
  const reset = useCallback(
    async (over: ResetOptions = {}) => {
      const scn = over.scenario ?? scenarioKey;
      // A different scenario starts with its own head unless one is asked for.
      const wantedHead = over.head !== undefined ? over.head : scn === scenarioKey ? headChoice : null;
      try {
        const r = await client.call<ResetReply>("sim.reset", {
          seed: over.seed ?? seed,
          robot_key: over.robot ?? robotKey,
          scenario: scn,
          head: wantedHead,
        });
        seen.current = { ...NOTHING_SEEN };
        speedFrom.current = null;
        release();
        setSim({ obs: r.obs, reward: 0, done: false, info: {} });
        setHistory([]);
        setToolSpeed(0);
        toolOnRef.current = false;
        setToolOn(false);
        setJointDraft(null);
        setLoadProblem(null);
        setFileChanged(false);
        reloadRefused.current = "";
        if (r.info.scenario !== scenarioKey) setSelected(null);
        setRobotKey(r.info.robot_key);
        setScenarioKey(r.info.scenario);
        setHeadChoice(r.info.head_override);
        setSeed(r.info.seed);

        const robot = await client.call<RobotInfo>("sim.robot.info");
        setRobotInfo(robot);
        // No autopilot for this task with this head: drive it yourself.
        let m = mode;
        if (m === "auto" && robot.has_autopilot === false) {
          m = "manual";
          setMode("manual");
          fellBack.current = true;
        } else if (m === "manual" && fellBack.current && robot.has_autopilot) {
          // Manual was our doing, not a choice: with an autopilot again, it is the autopilot again.
          m = "auto";
          setMode("auto");
          fellBack.current = false;
        }
        await client.call("sim.control.set", controlParams({ mode: m }));
        if (!over.quiet) pushLog("info", `Reset ${(robot.task?.display_name ?? plainName(r.info.scenario)).toLowerCase()}, layout ${r.info.seed}`);
        return true;
      } catch (e) {
        if (e instanceof RpcError && e.code === BAD_SCENARIO) {
          const data = e.data as { problems?: Problem[] } | undefined;
          const name = scenarios.find((s) => s.key === scn)?.display_name ?? scn;
          setLoadProblem({ name, lines: problemLines(data?.problems ?? []) });
          pushLog("error", `${name} did not load: ${errorText(e)}`);
        } else {
          pushLog("error", `Reset failed: ${errorText(e)}`);
        }
        return false;
      }
    },
    [client, robotKey, scenarioKey, headChoice, seed, mode, scenarios, controlParams, pushLog, release],
  );

  const connect = useCallback(
    async (quiet = false) => {
      const mine = ++attempt.current;
      setStatus("connecting");
      setConnectError(null);
      let mismatch = false;
      try {
        await client.connect(url);
        const h = await client.call<Hello>("sim.hello");
        if (h.protocol_version !== PROTOCOL) {
          // Usually a simulator left running from before an update.
          mismatch = true;
          throw new Error(
            `The simulator at this address is a different version (protocol ${h.protocol_version ?? "unknown"}, ` +
              `Studio needs ${PROTOCOL}). Stop it with Ctrl+C in its terminal, then start it again with ./run.`,
          );
        }
        setHello(h);

        const rl = (await client.call<{ robots: RobotEntry[] }>("sim.robots.list")).robots;
        const list = await client.call<ScenarioList>("sim.scenarios.list");
        setRobots(rl);
        setLibrary(list);

        let al: string[] = [];
        if (h.capabilities.agents) {
          al = (await client.call<{ agents: string[] }>("sim.agents.list")).agents;
        }
        setAgents(al);
        const agent = al.includes(agentName) ? agentName : (al.find((a) => a.startsWith("autopilot")) ?? al[0] ?? "");
        setAgentName(agent);

        const robot = rl.some((r) => r.key === robotKey) ? robotKey : (rl[0]?.key ?? robotKey);
        const usable = list.scenarios.filter((s) => s.ok !== false);
        // The scenario that was open last, if it is still there and still loads.
        const pick = [scenarioKey, FIRST_SCENARIO].find((key) => usable.some((s) => s.key === key));
        const scn = pick ?? usable[0]?.key ?? scenarioKey;

        setStatus("live");
        pushLog("ok", `Connected to ${url.replace(/^wss?:\/\//, "")}`);
        await reset({ robot, scenario: scn, quiet: true });
      } catch (e) {
        // An attempt that a newer one has replaced ends quietly: the newer one owns the socket now.
        if (mine !== attempt.current) return;
        // Hanging up ourselves: keep the real reason on screen instead of "closed the connection".
        leaving.current = client.isConnected();
        client.close();
        goOffline();
        if (!quiet || mismatch) setConnectError(errorText(e));
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [client, url, agentName, robotKey, scenarioKey, goOffline, pushLog],
  );

  // Try the default address once on load, without complaining if nothing is there.
  // It starts a moment after mounting, and a mount that is undone before then leaves the try to the
  // next one: React's development build, which is what ./run serves, mounts everything twice.
  useEffect(() => {
    if (autoConnect.current) return;
    autoConnect.current = true;
    let started = false;
    const timer = window.setTimeout(() => {
      started = true;
      void connect(true);
    }, 0);
    return () => {
      if (started) return;
      window.clearTimeout(timer);
      autoConnect.current = false;
    };
  }, [connect]);

  async function disconnect() {
    try {
      await client.call("sim.close", {}, 1500);
    } catch {
      // the daemon may already be gone
    }
    leaving.current = true;
    client.close();
  }

  const driverName = mode === "agent" ? agentName || "the agent" : "the autopilot";

  // ---- building a scenario ----
  const loadBuilt = useCallback((key: string) => reset({ scenario: key, head: null, quiet: true }), [reset]);
  const noteBuild = useCallback((text: string) => pushLog("ok", text), [pushLog]);
  const builder = useBuilder({
    client,
    active: live && building,
    scenarioKey,
    robotKey,
    library,
    load: loadBuilt,
    refreshList: refreshScenarios,
    onError: reportError,
    onNote: noteBuild,
  });
  const { catalog, draft, outline, change: changeDraft } = builder;
  const editing = building && draft !== null && catalog !== null;
  const poses = useMemo(() => ({ at: obs?.objects ?? {}, turn: obs?.object_orientations ?? {} }), [obs]);
  const reach = editing ? (catalog?.reach ?? null) : null;

  /** Into Build and back. Building starts from the world as the file describes it, with nothing running. */
  const changeWorkspace = useCallback(
    (next: Workspace) => {
      setWorkspace(next);
      setNaming(null);
      release();
      if (next === "build" && live && (seen.current.enabled || seen.current.runActive || seen.current.result)) void reset({ quiet: true });
    },
    [live, reset, release],
  );

  const addPartOfType = useCallback(
    async (type: PartType) => {
      if (!draft || !catalog) return;
      const sizes = type.params.some((q) => q.kind === "size") ? await builder.sizesNow(type.type) : {};
      const added = addPart(draft, type, catalog, outline, poses, lastSize.current, sizes);
      changeDraft(added.draft);
      setBuildTab("part");
      setSelected(added.name);
    },
    [draft, catalog, outline, poses, builder, changeDraft],
  );

  const removePart = useCallback(
    (name: string) => {
      const row = rowOf(outline, name);
      if (!draft || !row) return;
      changeDraft(deleteObject(draft, row.path, name, poses.at));
      setSelected(null);
    },
    [draft, outline, poses, changeDraft],
  );

  const duplicatePart = useCallback(
    (name: string) => {
      const row = rowOf(outline, name);
      if (!draft || !row) return;
      const made = duplicate(draft, row, outline, poses);
      if (!made) return;
      changeDraft(made.draft);
      setSelected(made.name);
    },
    [draft, outline, poses, changeDraft],
  );

  /** A part was dragged across the table and let go. */
  const onBuildDrop = useCallback(
    (name: string, x: number, y: number) => {
      const row = rowOf(outline, name);
      if (!draft || !row) return;
      setBuildTab("part");
      setSelected(name);
      if (isNested(row.path)) {
        pushLog("info", `${capital(theBody(name))} is packed inside its container: move the container`);
        return;
      }
      // One of several made by one entry: they move together, and the one in hand lands under the pointer.
      const first = outline.find((r) => r.path === row.path)?.name ?? name;
      const mine = poses.at[name];
      const lead = poses.at[first];
      if (first !== name && mine && lead) {
        x -= mine[0] - lead[0];
        y -= mine[1] - lead[1];
      }
      const next = movePart(draft, row, x, y, poses);
      if (next) changeDraft(next);
    },
    [draft, outline, poses, changeDraft, pushLog],
  );

  /** Move the picked part a step across the table, or turn it. */
  const nudge = useCallback(
    (dx: number, dy: number, degrees: number) => {
      const row = rowOf(outline, selected);
      if (!draft || !row || isNested(row.path) || isMany(outline, row.path)) return;
      if (degrees) {
        const turned = turnBy(draft, row, degrees);
        if (turned) changeDraft(turned, true);
        return;
      }
      const at = poses.at[row.name];
      if (!at) return;
      const next = movePart(draft, row, at[0] + dx, at[1] + dy, poses);
      if (next) changeDraft(next, true);
    },
    [draft, outline, selected, poses, changeDraft],
  );

  const startNew = useCallback(
    async (title: string) => {
      setNaming(null);
      setSelected(null);
      if (await builder.create(title)) setBuildTab("part");
    },
    [builder],
  );

  const copyLoaded = useCallback(async () => {
    const name = scenarios.find((q) => q.key === scenarioKey)?.display_name ?? plainName(scenarioKey);
    setSelected(null);
    if (await builder.copy(scenarioKey, name)) setBuildTab("part");
  }, [builder, scenarios, scenarioKey]);

  /**
   * Run, pause, resume or run again: whatever the big button says.
   * Presses are handled one after another against the newest state from the
   * simulator, so two quick presses always mean start then pause, even when
   * the screen is a frame or two behind.
   */
  const toggleRun = useCallback(() => {
    if (!ready || manual) return;
    const once = async () => {
      const now = seen.current;
      try {
        if (now.enabled) {
          await client.call("sim.control.set", { enabled: false });
          seen.current = { ...seen.current, enabled: false };
          pushLog("info", "Paused");
          return;
        }
        const again = now.result;
        // A finished run starts over from the same layout.
        if (again && !(await reset({ quiet: true }))) return;
        const resuming = now.runActive && !again;
        await client.call("sim.control.set", { ...controlParams(), enabled: true });
        seen.current = { ...seen.current, enabled: true, runActive: true };
        if (!resuming) setHistory([]);
        pushLog("info", resuming ? "Resumed" : `Started ${driverName}`);
      } catch (e) {
        pushLog("error", errorText(e));
      }
    };
    toggleQueue.current = toggleQueue.current.then(once);
  }, [ready, manual, client, controlParams, reset, pushLog, driverName]);

  const stepOnce = useCallback(async () => {
    if (!ready || manual || running || result) return;
    try {
      await client.call("sim.control.set", controlParams());
      await client.call("sim.control.step_once");
    } catch (e) {
      pushLog("error", errorText(e));
    }
  }, [ready, manual, running, result, client, controlParams, pushLog]);

  /** Switch the head on or off: close the gripper, draw a vacuum, power the magnet, strike the arc. */
  const setTool = useCallback(
    async (on: boolean) => {
      if (!ready || !hasSwitch || toolBusy.current) return;
      toolBusy.current = true;
      toolOnRef.current = on;
      setToolOn(on);
      try {
        await client.call<ToolReply>("sim.tool.set", { on });
      } catch (e) {
        pushLog("error", errorText(e));
      } finally {
        toolBusy.current = false;
      }
    },
    [ready, hasSwitch, client, pushLog],
  );

  /** The orange button, and the space bar. */
  const primary = useCallback(() => {
    if (manual) void setTool(!toolOnRef.current);
    else toggleRun();
  }, [manual, setTool, toggleRun]);

  /** Move the arm joint by joint (the sliders, and Home). */
  const sendJoints = useCallback(
    async (joints: number[], fromSlider = true) => {
      // Stopped against something, the simulator may refuse part of the move: wait for its answer.
      if (fromSlider && !seen.current.blocked) setJointDraft(joints);
      jointSentAt.current = performance.now();
      const request = (jointRequest.current += 1);
      release();
      try {
        const reply = await client.call<JointReply>("sim.target.set", { joint_positions: joints });
        // The slider shows where the joint will go, which is not always where it was dragged.
        if (fromSlider && request === jointRequest.current) setJointDraft(reply.joint_positions);
      } catch (e) {
        pushLog("error", errorText(e));
      }
    },
    [client, release, pushLog],
  );

  const goHome = useCallback(() => {
    const home = robotInfo?.home_joint_positions;
    setJointDraft(null);
    if (home) void sendJoints(home, false);
  }, [robotInfo, sendJoints]);

  // The thing the "above" quick move goes to: the one picked, else the one the task is about.
  const focus = useMemo(() => {
    if (selected && things.some((b) => b.name === selected)) return selected;
    if (obs?.objects && "cube" in obs.objects) return "cube";
    return movable[0]?.name ?? things[0]?.name ?? null;
  }, [selected, things, movable, obs]);

  /**
   * Hover above the place where this head takes hold of a thing: the handle of a hammer or a
   * drawer, the steel of a tool under the magnet, the start of a seam. The simulator works the
   * place out, the same way its autopilot does, turns a gripper's fingers to close across it,
   * and flies the tool there over whatever stands in between: up, across and down.
   */
  const aboveThing = useCallback(
    async (name: string | null) => {
      if (!name) return;
      try {
        setJointDraft(null);
        adopt(await client.call<AboveReply>("sim.target.above", { name }));
      } catch (err) {
        pushLog("error", err instanceof Error ? err.message : String(err));
      }
    },
    [client, adopt, pushLog],
  );

  /** Hover above the goal, turned so that whatever is held would sit square on it. */
  function aboveGoal() {
    const goal = obs?.target_position;
    if (!obs || !goal) return;
    const now = rendererRef.current?.manualPose.yaw ?? toolYaw(obs.ee_orientation);
    const square = obs.target_yaw ?? 0;
    const heldTurn = obs.grasped && obs.grasped_object ? obs.object_orientations?.[obs.grasped_object] : undefined;
    // Holding something: turn by however far it is from square. Empty: square the fingers themselves.
    const yaw = heldTurn ? now + (nearestGraspYaw(square, flatYaw(heldTurn)) - flatYaw(heldTurn)) : nearestGraspYaw(square, now);
    setJointDraft(null);
    moveTo({ x: goal[0], y: goal[1], z: goal[2] + 0.12, yaw });
  }

  const pickNext = useCallback(() => {
    // What can be picked up first, then what things are put on, into or worked at.
    const names = [...movable, ...things.filter((b) => b.static)].map((b) => b.name);
    if (names.length === 0) return;
    // From the thing the "above" move points at now, whether it was picked or is just the first one.
    const at = names.indexOf(selected ?? focus ?? "");
    setSelected(names[(at + 1) % names.length]);
  }, [movable, things, selected, focus]);

  function changeMode(next: Mode) {
    fellBack.current = false;
    setMode(next);
    setJointDraft(null);
    release();
  }

  function changeScenario(key: string) {
    setBrowsing(false);
    if (live) void reset({ scenario: key, head: null });
  }

  function changeHead(type: string) {
    const own = task?.head ?? "gripper";
    if (live) void reset({ head: type === own ? null : (type as HeadType) });
  }

  function changeSeed(value: number) {
    const sd = Number.isFinite(value) ? Math.max(0, Math.floor(value)) : 0;
    setSeed(sd);
    if (live) void reset({ seed: sd });
  }

  function chooseView(preset: ViewPreset) {
    setView(preset);
    rendererRef.current?.setView(preset);
  }

  async function copyCommand() {
    try {
      await navigator.clipboard.writeText(DAEMON_COMMAND);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // clipboard access is optional
    }
  }

  const onRendererReady = useCallback(
    (renderer: SceneRenderer | null) => {
      rendererRef.current = renderer;
      renderer?.setWristCanvas(wristCanvasRef.current);
      bind(renderer);
    },
    [bind],
  );

  const onUserOrbit = useCallback(() => setView(null), []);
  const onPick = useCallback((name: string | null) => setSelected(name), []);

  const attachWristCanvas = useCallback((canvas: HTMLCanvasElement | null) => {
    wristCanvasRef.current = canvas;
    rendererRef.current?.setWristCanvas(canvas);
  }, []);

  // ---- a controller, if one is plugged in ----
  const onPadAction = useCallback(
    (action: PadAction) => {
      if (!ready || browsing || building) return;
      if (action === "reset") void reset();
      else if (action === "primary") primary();
      else if (!manual) return;
      else if (action === "home") goHome();
      else if (action === "above") aboveThing(focus);
      else if (action === "next") pickNext();
    },
    [ready, browsing, building, manual, reset, primary, goHome, aboveThing, focus, pickNext],
  );
  const onSticks = useCallback((input: JogInput) => {
    analog.current = input;
  }, []);
  const { pad, rumble } = useGamepad({ enabled: live, onSticks, onAction: onPadAction, onUse: usingPad });
  const padName = pad?.name ?? null;
  const hadPad = useRef(false);

  useEffect(() => {
    if (padName) {
      pushLog("ok", `Controller connected: ${padName}`);
      hadPad.current = true;
    } else {
      if (hadPad.current) pushLog("info", "Controller disconnected");
      hadPad.current = false;
      setDevice("keys");
    }
  }, [padName, pushLog]);

  // ---- the live loop: poses to the 3D view every frame, numbers to React a few times a second ----
  useEffect(() => {
    if (!live) return;
    let cancelled = false;
    let busy = false;
    let count = 0;

    const tick = async () => {
      if (busy) return;
      busy = true;
      try {
        const s = await client.call<LiveState>("sim.state.get", { poses: true });
        if (cancelled) return;

        if (s.scene_version !== undefined && s.scene_version !== sceneVersion.current) {
          sceneVersion.current = s.scene_version;
          weldsVersion.current = -1;
          const desc = await client.call<SceneDesc>("sim.scene.get");
          if (cancelled) return;
          setWorldNames(desc.bodies);
          setScene(desc);
        }

        // Seams and beads change only while welding: fetch them when they do.
        const wv = s.welds_version ?? null;
        if (wv !== weldsVersion.current && !weldsBusy.current) {
          weldsVersion.current = wv;
          if (wv === null) setWelds(null);
          else {
            weldsBusy.current = true;
            client
              .call<Welds>("sim.welds.get")
              .then((w) => !cancelled && setWelds(w))
              .catch(() => undefined)
              .finally(() => {
                weldsBusy.current = false;
              });
          }
        }

        const renderer = rendererRef.current;
        if (s.poses) {
          renderer?.pushFrame(s.poses, {
            target: s.obs.target_position,
            success: s.result?.success ?? false,
            arc: s.obs.tool?.arc ? (s.obs.tool.arc_point ?? null) : null,
          });
        }
        sync(s.manual);

        // Things the fingers can be squared up with while turning the handle.
        const turns = s.obs.object_orientations ?? {};
        const targets: SnapTarget[] = Object.entries(s.obs.objects ?? {}).map(([name, p]) => ({
          name: bodyName(name),
          x: p[0],
          y: p[1],
          yaw: turns[name] ? flatYaw(turns[name]) : 0,
        }));
        if (s.obs.target_position) {
          targets.push({ name: "goal", x: s.obs.target_position[0], y: s.obs.target_position[1], yaw: s.obs.target_yaw ?? 0 });
        }
        renderer?.setSnapTargets(targets);

        // The scenarios folder changed: list it again.
        if (s.scenarios_version !== undefined && s.scenarios_version !== listVersion.current) {
          const first = listVersion.current === "";
          listVersion.current = s.scenarios_version;
          if (!first) void refreshScenarios();
        }

        const was = seen.current;
        const goals = s.obs.goals ?? [];
        const now = {
          enabled: s.control?.enabled ?? false,
          runActive: s.control?.run_active ?? false,
          result: s.result != null,
          grasped: s.obs.grasped,
          blocked: s.manual?.blocked ?? null,
          resting: s.manual?.resting ?? null,
          guided: s.manual?.guided ? `${s.manual.guided.object}:${s.manual.guided.part}` : null,
          goals: goals.map((g) => (g.met ? "1" : "0")).join(""),
          error: s.info.error ?? "",
          t: s.obs.t,
        };
        seen.current = now;

        // The loaded scenario's file was edited: show the new world, unless that would throw away
        // a run, or what someone has done by hand since the last reset.
        const stamp = `${s.session?.scenario ?? ""}:${s.scenarios_version ?? ""}`;
        if (buildRef.current.building) {
          // Building: the file is the draft. Written by someone else, it is taken over; our own saves load themselves.
          if (s.scenario_changed && !rereading.current && !renderer?.buildDragging) {
            rereading.current = true;
            void buildRef.current
              .reread()
              .then((changed) => (changed ? reloadFile() : undefined))
              .finally(() => {
                rereading.current = false;
              });
          }
        } else if (s.scenario_changed && reloadRefused.current !== stamp) {
          const byHand = s.control?.mode === "manual" && (s.manual?.engaged ?? false);
          if (now.enabled || now.runActive || byHand || renderer?.manualDragging) setFileChanged(true);
          else {
            reloadRefused.current = stamp;
            window.setTimeout(() => void reloadFile(), 0);
          }
        } else if (!s.scenario_changed) setFileChanged(false);

        const changed =
          now.enabled !== was.enabled ||
          now.runActive !== was.runActive ||
          now.result !== was.result ||
          now.grasped !== was.grasped ||
          now.blocked !== was.blocked ||
          now.resting !== was.resting ||
          now.guided !== was.guided ||
          now.goals !== was.goals;
        count += 1;
        if (!changed && count % 3 !== 0) return;

        const { poses: _poses, ...rest } = s;
        void _poses;
        setSim(rest);
        if (!toolBusy.current && s.manual) {
          toolOnRef.current = s.manual.tool_on ?? s.manual.gripper < 0.5;
          setToolOn(toolOnRef.current);
        }
        // A slider's goal is gone (reached and replaced, or the arm was stopped): show the real angles again.
        if (!s.manual?.joint_goal && performance.now() - jointSentAt.current > 400) setJointDraft(null);

        // How fast the tool is travelling, from where it was a moment ago: a welder's pass has a speed limit.
        const time = s.obs.time ?? 0;
        const from = speedFrom.current;
        if (from && time - from.time > 0.04) {
          const d = Math.hypot(s.obs.ee_position[0] - from.at[0], s.obs.ee_position[1] - from.at[1], s.obs.ee_position[2] - from.at[2]);
          setToolSpeed(d / (time - from.time));
          speedFrom.current = { time, at: s.obs.ee_position };
        } else if (!from || time < from.time) {
          speedFrom.current = { time, at: s.obs.ee_position };
        }

        // The trend line follows the attempt: a run, or driving by hand.
        const distance = goalDistance(s).value;
        if (typeof distance === "number" && now.t !== was.t && now.t > 0) {
          setHistory((prev) => [...prev, distance].slice(-HISTORY));
        }

        const tool = headWords(s.obs.tool?.type);
        if (now.error && now.error !== was.error) pushLog("error", now.error);
        if (now.grasped !== was.grasped) {
          const what = heldWords(s.obs.grasped_object);
          const gripper = (s.obs.tool?.type ?? "gripper") === "gripper";
          // Gripped while the fingers were told to stay open: it jammed between them.
          if (now.grasped && gripper && s.obs.gripper >= 0.5) pushLog("warn", `${capital(what)} is wedged between the open fingers`);
          else pushLog("info", now.grasped ? `The ${tool.name} is holding ${what}` : `The ${tool.name} let go`);
          if (now.grasped) rumble("tap");
        }
        if (now.blocked && now.blocked !== was.blocked) {
          if (s.manual?.blocked_at_end) pushLog("info", `${capital(theBody(now.blocked))} is at the end of its travel`);
          else {
            pushLog("warn", `Stopped: the arm pressed against ${theBody(now.blocked)}`);
            rumble("stop");
          }
        }
        if (now.resting && now.resting !== was.resting) {
          pushLog("info", `Set ${theBody(now.resting)} down on ${theBody(s.manual?.resting_on ?? "surface")}`);
        }
        if (now.goals !== was.goals && now.goals.length === was.goals.length) {
          goals.forEach((g, i) => {
            if (g.met && was.goals[i] === "0") pushLog("ok", `Done: ${inWords(g.text, true)}`);
            else if (!g.met && was.goals[i] === "1") pushLog("info", `No longer true: ${inWords(g.text, true)}`);
          });
        }
        if (s.result && !was.result) {
          if (s.result.success) {
            pushLog("ok", `Task complete in ${simSeconds(s.result.steps)}`);
            rumble("done");
          } else pushLog("warn", capital(inWords(s.result.message, true)) || "Stopped before finishing");
        }
      } catch {
        // nothing to show until the first reset; a dropped socket is handled by onClose
      } finally {
        busy = false;
      }
    };

    const id = window.setInterval(() => void tick(), 33);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
    // `reloadFile` is read through a ref below, so the loop is not restarted by every reset.
  }, [live, client, pushLog, sync, refreshScenarios, rumble]);

  // What the loop needs to know about building, without starting over when it changes.
  const buildRef = useRef({ building: false, reread: async () => false });
  useEffect(() => {
    buildRef.current = { building, reread: builder.reread };
  }, [building, builder.reread]);

  /** Load the scenario's file again after it was edited. */
  const reloadRef = useRef<() => Promise<void>>(async () => undefined);
  useEffect(() => {
    reloadRef.current = async () => {
      if (await reset({ quiet: true })) pushLog("info", `Loaded ${(task?.display_name ?? "the scenario").toLowerCase()} again: its file changed`);
    };
  }, [reset, pushLog, task]);
  function reloadFile() {
    return reloadRef.current();
  }

  // ---- keep the daemon's controller settings in sync ----
  useEffect(() => {
    if (!ready) return;
    client.call("sim.control.set", controlParams()).catch(() => undefined);
    // `ready` flips on reset, which already pushes the settings.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [controlParams]);

  // ---- the handle shows when the arm cannot do what was asked ----
  useEffect(() => {
    // Asking a resting object to go lower, or a button to go further in, is not a fault:
    // only a stop against something or the edge of reach is.
    rendererRef.current?.setManualLimit((blocked !== null && !atEnd) || (!resting && limit === "reach"));
  }, [limit, blocked, atEnd, resting]);

  useEffect(() => {
    rendererRef.current?.setManualRange(toolFloor, TOOL_CEILING);
  }, [toolFloor]);

  // ---- keyboard shortcuts (the jog keys live in useManualDrive) ----
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTyping(e.target) || e.metaKey || e.ctrlKey || e.altKey || browsing) return;
      // Building has keys of its own (below); only the scenario list and Escape are shared.
      if (building && e.code !== "Slash" && e.code !== "Escape") return;
      if (e.code === "Space") {
        e.preventDefault();
        if (e.repeat) return;
        // Space is the orange button; it should not also press whichever button was clicked last.
        if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
        setDevice("keys");
        primary();
      } else if (e.code === "KeyR" && e.shiftKey) {
        if (document.activeElement instanceof HTMLButtonElement) document.activeElement.blur();
        if (live) void reset();
      } else if (e.code === "Period") {
        if (document.activeElement instanceof HTMLButtonElement) document.activeElement.blur();
        void stepOnce();
      } else if (e.code === "Slash") {
        e.preventDefault();
        if (live && library) setBrowsing(true);
      } else if (e.code === "Escape") {
        setSelected(null);
      } else if (manual && ready && !e.repeat && !e.shiftKey && (e.code === "KeyH" || e.code === "KeyF" || e.code === "KeyN")) {
        // The quick moves, for a hand that stays on the keyboard.
        if (document.activeElement instanceof HTMLButtonElement) document.activeElement.blur();
        setDevice("keys");
        if (e.code === "KeyH") goHome();
        else if (e.code === "KeyF") void aboveThing(focus);
        else pickNext();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [primary, reset, stepOnce, live, library, browsing, building, manual, ready, goHome, aboveThing, focus, pickNext]);

  // ---- keys while building: undo, redo, delete, duplicate, nudge, turn ----
  useEffect(() => {
    if (!editing) return;
    const onKey = (e: KeyboardEvent) => {
      if (isTyping(e.target) || browsing || e.altKey) return;
      const command = e.metaKey || e.ctrlKey;
      if (command && e.code === "KeyZ") {
        e.preventDefault();
        if (e.shiftKey) builder.redo();
        else builder.undo();
      } else if (command && e.code === "KeyY") {
        e.preventDefault();
        builder.redo();
      } else if (command && e.code === "KeyD") {
        e.preventDefault();
        if (selected) duplicatePart(selected);
      } else if (command) {
        return;
      } else if ((e.code === "Delete" || e.code === "Backspace") && selected) {
        e.preventDefault();
        removePart(selected);
      } else if (e.code === "BracketLeft" || e.code === "BracketRight") {
        e.preventDefault();
        nudge(0, 0, (e.code === "BracketLeft" ? 15 : -15) * (e.shiftKey ? 1 / 3 : 1));
      } else if (e.code.startsWith("Arrow") && selected) {
        e.preventDefault();
        // A centimetre at a time, a millimetre with Shift, the way the view is turned.
        const step = e.shiftKey ? 0.001 : 0.01;
        const basis = rendererRef.current?.jogBasis() ?? { forward: [1, 0], right: [0, -1] };
        const along = e.code === "ArrowUp" ? 1 : e.code === "ArrowDown" ? -1 : 0;
        const across = e.code === "ArrowRight" ? 1 : e.code === "ArrowLeft" ? -1 : 0;
        const dx = basis.forward[0] * along + basis.right[0] * across;
        const dy = basis.forward[1] * along + basis.right[1] * across;
        // Along the table's own axes: whichever the view's direction is nearer to.
        if (Math.abs(dx) >= Math.abs(dy)) nudge(Math.sign(dx) * step, 0, 0);
        else nudge(0, Math.sign(dy) * step, 0);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [editing, browsing, builder, selected, duplicatePart, removePart, nudge]);

  // ---- derived display values ----
  const { value: distance, label: distanceLabel } = sim ? goalDistance(sim) : { value: undefined, label: "Cube to goal" };
  const goals = obs?.goals ?? [];
  const goalsMet = goals.filter((g) => g.met).length;
  const held = obs?.grasped ? bodyName(obs.grasped_object ?? "object") : null;
  // Held without closing: the object is jammed between the open fingers.
  const wedged =
    head === "gripper" &&
    held !== null &&
    obs !== null &&
    obs.gripper >= 0.5 &&
    (obs.gripper_opening ?? 0) > (robotInfo?.gripper_max_opening ?? 0.124) - 0.004;
  const reading = obs ? toolReading(obs, head, wedged) : null;
  // Measured, not asked for: the tool centre has arrived at its lowest point.
  const atFloor = obs !== null && obs.ee_position[2] <= toolFloor + 0.002;
  const steps = result ? result.steps : (info?.t ?? 0);
  const rawPayload = rawTab === "obs" ? obs : rawTab === "step" ? sim : hello;
  const address = url.replace(/^wss?:\/\//, "");
  const jointGoal = jointDraft ?? sim?.manual?.joint_goal ?? null;
  const phases = (control?.phases ?? []).filter((p) => p !== "done");
  const picked = selected ? things.find((b) => b.name === selected) : undefined;
  const pickedAt = picked ? obs?.objects?.[picked.name] : undefined;
  const pickedJoints = picked ? obs?.joints?.[picked.name] : undefined;
  const seamShare = seamProgress(obs?.tool);
  const seamLength = (obs?.tool?.seams ?? []).reduce((sum, s) => sum + s.length, 0);
  // One line under the head's name: what it can carry, or how it behaves in the hand.
  const headNote =
    head === "welder"
      ? `With the arc on a seam the torch keeps to the seam, at ${((welds?.good_speed ?? 0.02) * 100).toFixed(0)} cm/s. Switch the arc off to move away.`
      : holdNote(robotInfo?.payload, head);
  const usePad = pad !== null && device === "pad";
  const padLabels = pad ? PAD_LABELS[pad.kind] : null;
  const handleName = head === "gripper" ? "Gripper" : "Tool";
  const focusName = focus ? bodyName(focus) : null;

  const legend = useMemo(() => {
    const rows: { action: string; handle?: string; keys: string[] }[] = usePad
      ? [
          { action: "Slide", handle: handleName, keys: ["L stick"] },
          { action: "Lift", handle: "Arrow", keys: ["R stick ↕"] },
          { action: "Turn", handle: "Ring", keys: ["R stick ↔"] },
        ]
      : [
          { action: "Slide", handle: handleName, keys: ["W", "A", "S", "D"] },
          { action: "Lift", handle: "Arrow", keys: ["Q", "E"] },
          { action: "Turn", handle: "Ring", keys: ["Z", "C"] },
        ];
    if (hasSwitch) rows.push({ action: words.action, keys: [usePad && padLabels ? padLabels.primary : "Space"] });
    rows.push({ action: "Fine moves", keys: usePad && padLabels ? [padLabels.fine, "D-pad"] : ["Shift"] });
    rows.push({ action: "Next object", keys: [usePad && padLabels ? padLabels.next : "N"] });
    return rows;
  }, [usePad, padLabels, handleName, hasSwitch, words.action]);

  const modeOptions: { value: Mode; label: string; hint: string; disabled?: boolean }[] = [
    {
      value: "auto",
      label: "Autopilot",
      hint: robotInfo?.has_autopilot === false ? capital(robotInfo.autopilot_note || "this task has no autopilot") : "The built-in controller for this task",
      disabled: robotInfo?.has_autopilot === false,
    },
    { value: "agent", label: "Agent file", hint: "A Python agent from the daemon's agents folder" },
    { value: "manual", label: "Manual", hint: `Drive the ${words.name} yourself` },
  ];

  let runLabel = "Run";
  if (running) runLabel = "Pause";
  else if (result) runLabel = "Run again";
  else if (runActive) runLabel = "Resume";

  const warn = (text: string) => (
    <span className="run-status" title={text}>
      <WarningCircleIcon className="tone-warning" size={16} weight="fill" aria-hidden="true" />
      <span>{text}</span>
    </span>
  );
  const plain = (text: string) => (
    <span className="run-status" title={text}>
      <span>{text}</span>
    </span>
  );
  const quiet = (text: string) => <span className="run-status quiet">{text}</span>;

  let runStatus: React.ReactNode;
  if (info?.error) {
    runStatus = (
      <span className="run-status tone-danger" title={info.error}>
        <WarningCircleIcon size={16} weight="fill" aria-hidden="true" />
        <span>Stopped on an error</span>
      </span>
    );
  } else if (manual && blocked && atEnd) {
    runStatus = plain(`${capital(theBody(blocked))} is at the end of its travel`);
  } else if (manual && blocked) {
    runStatus = warn(`Stopped against ${theBody(blocked)}`);
  } else if (manual && guided) {
    runStatus = plain(`Leading ${theBody(guided.object)}: ${travelText(guided.kind, guided.value, guided.upper)}`);
  } else if (manual && resting) {
    runStatus = plain(`${capital(theBody(resting))} is resting on ${theBody(restingOn ?? "surface")}`);
  } else if (manual && limit === "reach") {
    runStatus = warn("Out of reach");
  } else if (result?.success) {
    runStatus = (
      <span className="run-status">
        <CheckCircleIcon className="tone-success" size={16} weight="fill" aria-hidden="true" />
        <span>Complete in {simSeconds(result.steps)}</span>
      </span>
    );
  } else if (result) {
    runStatus = warn(capital(inWords(result.message, true)) || "Stopped before finishing");
  } else if (manual) {
    if (reading && reading.tone === "warn") runStatus = warn(reading.text);
    else if (reading && reading.tone === "plain") runStatus = plain(reading.text);
    else if (reading && hasSwitch && toolOn) runStatus = quiet(reading.text);
    else if (atHandle) runStatus = plain(`At the handle of ${theBody(atHandle)}`);
    else if (limit === "floor" && atFloor) runStatus = quiet("As low as it goes");
    else runStatus = quiet(usePad ? `Steer the ${words.name} with the sticks` : `Drag the ${words.name} or use the keys`);
  } else if (mode === "auto" && phases.length > 0 && (running || runActive)) {
    runStatus = <PhaseTrack phases={phases} current={control?.phase} label={capital(inWords(control?.activity, true))} paused={!running} />;
  } else {
    runStatus = quiet(running ? "Running" : runActive ? "Paused" : "Ready");
  }

  let buildStatus: React.ReactNode = null;
  if (building) {
    const parts = new Set(outline.map((r) => r.path)).size;
    const goalCount = draft ? goalsOf(draft).length : 0;
    if (!draft) buildStatus = quiet("Start a new scenario, or edit a copy of this one");
    else if (builder.saving === "unsaved" || builder.broken) buildStatus = warn(builder.problems[0]?.message ?? loadProblem?.lines[0] ?? "Not saved");
    else if (builder.saving === "saving") buildStatus = quiet("Saving");
    else buildStatus = quiet(`Saved · ${parts} ${parts === 1 ? "part" : "parts"}, ${goalCount} ${goalCount === 1 ? "goal" : "goals"}`);
  }

  const headOptions = robotInfo?.heads ?? [];
  const ownHead = task?.head ?? "gripper";

  return (
    <div className="app" data-live={live}>
      {/* ---------- left rail: what to run ---------- */}
      <aside className="rail">
        <header className="rail-head">
          <div className="wordmark">
            RobotSim <span>Studio</span>
          </div>
          <IconButton label={theme === "dark" ? "Switch to light" : "Switch to dark"} onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>
            {theme === "dark" ? <SunIcon size={16} /> : <MoonIcon size={16} />}
          </IconButton>
        </header>

        <div className="rail-mode">
          <Segmented
            label="Workspace"
            options={[
              { value: "run", label: "Run", hint: "Run a scenario: the autopilot, an agent, or by hand" },
              { value: "build", label: "Build", hint: "Make a scenario: put parts on the table, set goals" },
            ]}
            value={workspace}
            onChange={changeWorkspace}
            disabled={!live}
          />
        </div>

        {building ? (
          <div className="rail-body">
            <Group label="Scenario">
              <button
                type="button"
                className="picker"
                onClick={() => setBrowsing(true)}
                disabled={!live || !library}
                aria-haspopup="dialog"
                title="Browse scenarios (/)"
              >
                <span className="picker-name">{task?.display_name ?? plainName(scenarioKey)}</span>
                <CaretUpDownIcon size={14} weight="bold" aria-hidden="true" />
              </button>
              {naming !== null ? (
                <form
                  className="naming"
                  onSubmit={(e) => {
                    e.preventDefault();
                    void startNew(naming);
                  }}
                >
                  <input
                    className="field"
                    aria-label="Name of the new scenario"
                    value={naming}
                    autoFocus
                    onFocus={(e) => e.currentTarget.select()}
                    onChange={(e) => setNaming(e.target.value)}
                    onKeyDown={(e) => e.key === "Escape" && setNaming(null)}
                    spellCheck={false}
                  />
                  <button type="submit" className="primary" disabled={naming.trim() === ""}>
                    Create
                  </button>
                </form>
              ) : (
                <div className="quick">
                  <button type="button" className="quiet-button" onClick={() => setNaming("My scenario")} disabled={!live}>
                    New scenario
                  </button>
                  {!draft && task?.source === "library" ? (
                    <button type="button" className="quiet-button" onClick={() => void copyLoaded()} disabled={!live}>
                      Edit a copy
                    </button>
                  ) : null}
                </div>
              )}
              {!draft && naming === null ? (
                <p className="rail-note">
                  {task?.source === "library"
                    ? "A bundled scenario is not changed. Start a new one, or edit a copy of this one."
                    : "This one is written as code. Start a new scenario, or pick one of your own."}
                </p>
              ) : null}
            </Group>
            {editing && catalog ? (
              <Group label="Add a part">
                <PartsPanel catalog={catalog} onAdd={(type) => void addPartOfType(type)} />
              </Group>
            ) : null}
          </div>
        ) : (
        <div className="rail-body">
          <Group label="Scenario">
            <button
              type="button"
              className="picker"
              onClick={() => setBrowsing(true)}
              disabled={!live || !library}
              aria-haspopup="dialog"
              title="Browse scenarios (/)"
            >
              <span className="picker-name">{task?.display_name ?? plainName(scenarioKey)}</span>
              <CaretUpDownIcon size={14} weight="bold" aria-hidden="true" />
            </button>
            <div className="seed">
              <span className="seed-label">Layout</span>
              <input
                className="field num"
                aria-label="Layout number"
                type="number"
                min={0}
                value={seed}
                onChange={(e) => changeSeed(e.target.valueAsNumber)}
                disabled={!live}
              />
              <IconButton label="Next layout" onClick={() => changeSeed(seed + 1)} disabled={!live}>
                <ShuffleIcon size={16} />
              </IconButton>
            </div>
          </Group>

          <Group label="Robot">
            <Select label="Arm" value={robotKey} onChange={(key) => live && void reset({ robot: key })} disabled={!live}>
              {robots.length === 0 ? <option value={robotKey}>Six-axis arm</option> : null}
              {robots.map((r) => (
                <option key={r.key} value={r.key}>
                  {r.display_name}
                </option>
              ))}
            </Select>
            <Select label="Tool head" value={head} onChange={changeHead} disabled={!ready || headOptions.length === 0}>
              {headOptions.length === 0 ? <option value={head}>{HEAD_TITLES[head]}</option> : null}
              {headOptions.map((h) => (
                <option key={h.type} value={h.type} title={h.summary}>
                  {h.type === ownHead || headOptions.length === 0 ? h.title : `${h.title} (swapped in)`}
                </option>
              ))}
            </Select>
            {headNote ? <p className="rail-note num">{headNote}</p> : null}
          </Group>

          <Group label="Control">
            <ChoiceList label="Control" options={modeOptions} value={mode} onChange={changeMode} disabled={!ready} />
            {mode === "agent" ? (
              <Select label="Agent file" mono value={agentName} onChange={setAgentName} disabled={!ready || agents.length === 0}>
                {agents.length === 0 ? <option value="">No agent files found</option> : null}
                {agents.map((a) => (
                  <option key={a} value={a}>
                    {a}
                  </option>
                ))}
              </Select>
            ) : null}
            {manual ? (
              <div className="manual">
                <KeyLegend head={{ handle: "Drag", keys: usePad ? "Controller" : "Keys" }} rows={legend} />
                <div className="quick">
                  <button type="button" className="quiet-button" onClick={goHome} disabled={!ready}>
                    Home
                    <kbd>{usePad && padLabels ? padLabels.home : "H"}</kbd>
                  </button>
                  {focus ? (
                    <button type="button" className="quiet-button" onClick={() => aboveThing(focus)} disabled={!ready}>
                      Above {focusName}
                      <kbd>{usePad && padLabels ? padLabels.above : "F"}</kbd>
                    </button>
                  ) : null}
                  {obs?.target_position ? (
                    <button type="button" className="quiet-button" onClick={aboveGoal}>
                      Above goal
                    </button>
                  ) : null}
                </div>
                {pad ? (
                  <p className="rail-note" data-pad="true">
                    {usePad ? `Driving with the ${pad.name}.` : `${pad.name} connected: move a stick to drive with it.`}
                  </p>
                ) : null}
              </div>
            ) : null}
          </Group>

          {/* The rate is how often the autopilot thinks. An agent file is called on every step, as the
              benchmark calls it, and driving by hand has a rate of its own. */}
          {mode !== "auto" ? null : (
            <details className="more">
              <summary>Advanced</summary>
              <div className="more-body">
                <label className="slider">
                  <span>Control rate</span>
                  <span className="num">{controlHz} Hz</span>
                  <input type="range" min={15} max={240} step={5} value={controlHz} onChange={(e) => setControlHz(e.target.valueAsNumber)} disabled={!ready} />
                </label>
              </div>
            </details>
          )}
        </div>
        )}

        <footer className="rail-foot">
          <span className="link-dot" data-status={status} aria-hidden="true" />
          {live ? (
            <>
              <span className="link-text num" title={`${hello?.engine ?? "sim"}, protocol ${hello?.protocol_version ?? "?"}`}>
                {address}
              </span>
              <IconButton label="Disconnect" onClick={() => void disconnect()}>
                <XIcon size={16} />
              </IconButton>
            </>
          ) : (
            <span className="link-text">{status === "connecting" ? "Connecting" : "Not connected"}</span>
          )}
        </footer>
      </aside>

      {/* ---------- stage: the simulated world ---------- */}
      <main className="stage">
        {live ? (
          <>
            <Viewport3D
              scene={scene}
              welds={welds}
              selected={selected}
              theme={theme}
              manual={ready && manual && !building}
              onReady={onRendererReady}
              onUserOrbit={onUserOrbit}
              onPick={onPick}
              building={editing}
              reach={reach}
              onBuildDrop={onBuildDrop}
            />

            <div className="hud hud-task">
              <div className="task-card">
                <div className="task-name">{task?.display_name ?? plainName(scenarioKey)}</div>
                {task?.description || task?.instruction ? <p className="task-brief">{task.description || task.instruction}</p> : null}
              </div>
              {loadProblem ? (
                <Notice
                  tone="warning"
                  title={`${loadProblem.name} did not load`}
                  lines={loadProblem.lines}
                  onDismiss={() => setLoadProblem(null)}
                />
              ) : null}
              {fileChanged && !loadProblem ? (
                <Notice tone="info" title="This scenario's file has changed" action="Load it" onAction={() => void reloadFile()} />
              ) : null}
            </div>

            <div className="hud hud-view">
              <Segmented floating label="Camera" options={VIEW_OPTIONS} value={view} onChange={chooseView} />
              <div className="floating-button">
                <IconButton label={wristCam ? "Hide wrist camera" : "Show wrist camera"} pressed={wristCam} onClick={() => setWristCam(!wristCam)}>
                  <VideoCameraIcon size={16} weight={wristCam ? "fill" : "regular"} />
                </IconButton>
              </div>
            </div>

            {wristCam && !building ? (
              <figure className="hud wrist">
                <canvas ref={attachWristCanvas} aria-label="View from the wrist camera" />
                <figcaption>Wrist camera</figcaption>
              </figure>
            ) : null}

            {building ? (
              <div className="hud transport" role="toolbar" aria-label="Build controls">
                <IconButton label="Undo (Ctrl Z)" onClick={builder.undo} disabled={!builder.canUndo}>
                  <ArrowUUpLeftIcon size={16} />
                </IconButton>
                <IconButton label="Redo (Shift Ctrl Z)" onClick={builder.redo} disabled={!builder.canRedo}>
                  <ArrowUUpRightIcon size={16} />
                </IconButton>
                <span className="transport-rule" aria-hidden="true" />
                {buildStatus}
                <span className="transport-rule" aria-hidden="true" />
                <button type="button" className="run" onClick={() => changeWorkspace("run")} disabled={!ready} title="Go to Run with this scenario">
                  <PlayIcon size={14} weight="fill" aria-hidden="true" />
                  <span>Try it</span>
                </button>
              </div>
            ) : (
            <div className="hud transport" role="toolbar" aria-label={manual ? "Manual controls" : "Run controls"}>
              <IconButton label="Reset (Shift R)" onClick={() => void reset()} disabled={!ready}>
                <ArrowCounterClockwiseIcon size={16} />
              </IconButton>
              {manual ? (
                !hasSwitch ? null : head === "gripper" ? (
                  <button type="button" className="run" onClick={primary} disabled={!ready} title="Space">
                    {toolOn ? (
                      <ArrowsOutLineHorizontalIcon size={16} weight="bold" aria-hidden="true" />
                    ) : (
                      <ArrowsInLineHorizontalIcon size={16} weight="bold" aria-hidden="true" />
                    )}
                    <span>{toolOn ? words.off : words.on}</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    className="run"
                    onClick={primary}
                    disabled={!ready}
                    title={`${toolOn ? words.off : words.on} (Space)`}
                    aria-pressed={toolOn}
                  >
                    <PowerIcon size={15} weight="bold" aria-hidden="true" />
                    <span>{words.action}</span>
                  </button>
                )
              ) : (
                <>
                  <button type="button" className="run" onClick={primary} disabled={!ready} title="Space">
                    {running ? <PauseIcon size={14} weight="fill" aria-hidden="true" /> : <PlayIcon size={14} weight="fill" aria-hidden="true" />}
                    <span>{runLabel}</span>
                  </button>
                  <IconButton label="Single step (.)" onClick={() => void stepOnce()} disabled={!ready || running || result !== null}>
                    <SkipForwardIcon size={16} />
                  </IconButton>
                </>
              )}
              <span className="transport-rule" aria-hidden="true" />
              <span className="steps num">
                {manual ? (
                  simSeconds(steps)
                ) : (
                  <>
                    {steps.toLocaleString("en-US")}
                    {task?.max_steps ? <span> / {task.max_steps.toLocaleString("en-US")}</span> : null}
                  </>
                )}
              </span>
              <span className="transport-rule" aria-hidden="true" />
              {runStatus}
            </div>
            )}

            {browsing && library ? (
              <ScenarioBrowser list={library} current={scenarioKey} onPick={changeScenario} onClose={() => setBrowsing(false)} />
            ) : null}
          </>
        ) : (
          <form
            className="connect"
            onSubmit={(e) => {
              e.preventDefault();
              void connect();
            }}
          >
            <div className="connect-title">Connect to a simulator</div>
            <p>Start RobotSim from its folder in a terminal, then connect.</p>
            <div className="command">
              <code>{DAEMON_COMMAND}</code>
              <IconButton label={copied ? "Copied" : "Copy command"} onClick={() => void copyCommand()}>
                {copied ? <CheckCircleIcon size={16} weight="fill" /> : <CopyIcon size={16} />}
              </IconButton>
            </div>
            <div className="connect-row">
              <input
                className="field mono"
                aria-label="Simulator address"
                value={url}
                onChange={(e) => setUrl(e.target.value)}
                disabled={status === "connecting"}
                spellCheck={false}
              />
              <button type="submit" className="primary" disabled={status === "connecting"}>
                {status === "connecting" ? "Connecting" : "Connect"}
              </button>
            </div>
            {connectError ? (
              <p className="connect-error" role="alert">
                {connectError}
              </p>
            ) : null}
          </form>
        )}
      </main>

      {/* ---------- inspector: what the robot is doing ---------- */}
      <aside className="inspector">
        {building ? (
          <BuildInspector
            builder={builder}
            tab={buildTab}
            onTab={setBuildTab}
            selected={selected}
            onSelect={setSelected}
            bodies={scene?.bodies ?? []}
            poses={poses}
            headName={words.name}
            onDelete={removePart}
            onDuplicate={duplicatePart}
            onSize={(size) => {
              lastSize.current = size;
            }}
          />
        ) : (
        <>
        <header className="inspector-head">
          <Segmented
            label="Inspector"
            options={[
              { value: "overview", label: "Overview" },
              { value: "raw", label: "Raw state" },
            ]}
            value={rightTab}
            onChange={setRightTab}
          />
        </header>

        {rightTab === "overview" ? (
          <div className="inspector-body">
            {picked ? (
              <section className="block">
                <div className="block-head">
                  <div className="block-label">Object</div>
                  <button type="button" className="link-button" onClick={() => setSelected(null)}>
                    Clear
                  </button>
                </div>
                <div className="thing-name">{bodyName(picked.name)}</div>
                <Stat label="Type">{capital(kindTitle(picked) || "–")}</Stat>
                <Stat label="Material">{picked.material_title ?? "–"}</Stat>
                <Stat label="Mass">{picked.static ? "Fixed in place" : massText(picked.mass)}</Stat>
                {picked.hold ? (
                  <>
                    <Stat label={`The ${words.name}`} tone={picked.hold.ok && picked.hold.doubt ? "warning" : undefined}>
                      {!picked.hold.ok ? "Cannot pick it up" : picked.hold.doubt ? "May drop it" : "Can pick it up"}
                    </Stat>
                    {!picked.hold.ok || picked.hold.doubt ? (
                      <p className="stat-note">{sentence(picked.hold.ok ? (picked.hold.doubt ?? "") : picked.hold.why)}</p>
                    ) : null}
                  </>
                ) : null}
                <Stat label="Size">{sizeText(picked.size)}</Stat>
                {(picked.details ?? []).slice(0, 6).map(([label, text]) => (
                  <Stat key={label} label={label}>
                    {text}
                  </Stat>
                ))}
                {pickedAt ? <Stat label="Position">{pickedAt.map((v) => signed(v, 3)).join("  ")}</Stat> : null}
                {Object.entries(pickedJoints ?? {}).map(([joint, value]) => (
                  <Stat key={joint} label={capital(joint)}>
                    {joint === "hinge" || joint === "tilt" ? degrees(value) : centimetres(value)}
                  </Stat>
                ))}
              </section>
            ) : null}

            {goals.length > 0 ? (
              <section className="block">
                <div className="block-label">Goals</div>
                <div className="hero num">
                  {goalsMet}
                  <span>of {goals.length} done</span>
                </div>
                <GoalList goals={goals} rules={task?.rules} broken={typeof info?.broken_rule === "string" ? info.broken_rule : null} />
                <Stat label="Table contact" tone={info?.table_contact ? "danger" : undefined}>
                  {info?.table_contact === undefined ? "–" : info.table_contact ? "Arm touching" : "Clear"}
                </Stat>
              </section>
            ) : (
              <section className="block">
                <div className="block-label">{distanceLabel}</div>
                <div className="hero num">
                  {typeof distance === "number" ? (distance * 100).toFixed(1) : "–"}
                  <span>cm</span>
                </div>
                <Sparkline values={history} label={`${distanceLabel} over the attempt`} />
                <Stat label="Reward">{sim ? signed(sim.reward) : "–"}</Stat>
                <Stat label="Table contact" tone={info?.table_contact ? "danger" : undefined}>
                  {info?.table_contact === undefined ? "–" : info.table_contact ? "Arm touching" : "Clear"}
                </Stat>
              </section>
            )}

            <section className="block">
              <div className="block-label">{HEAD_TITLES[head]}</div>
              <Stat label="State">{reading ? reading.text : "–"}</Stat>
              {head === "gripper" ? (
                <>
                  <Stat label="Finger gap">{centimetres(obs?.gripper_opening)}</Stat>
                  <Stat label="Grip force">{obs?.grip_force ? `${obs.grip_force.toFixed(1)} N` : "–"}</Stat>
                </>
              ) : null}
              {head === "suction" ? (
                <>
                  <Stat label="Seal holds">{obs?.tool?.sealed ? `${(obs.tool.capacity ?? 0).toFixed(1)} N` : "–"}</Stat>
                  <Stat label="Load on it">{obs?.tool?.sealed ? `${(obs.tool.load ?? 0).toFixed(1)} N` : "–"}</Stat>
                </>
              ) : null}
              {head === "magnet" ? <Stat label="Pull">{obs?.tool?.on ? `${(obs.tool.pull ?? 0).toFixed(1)} N` : "–"}</Stat> : null}
              {head === "welder" ? (
                <>
                  <Stat label="Seam fused">
                    {seamShare === null ? "No seam here" : `${Math.round(seamShare * 100)}% of ${(seamLength * 100).toFixed(1)} cm`}
                  </Stat>
                  <Stat label="Travel speed" tone={welds && obs?.tool?.arc && toolSpeed > welds.max_speed ? "danger" : undefined}>
                    {`${(toolSpeed * 100).toFixed(1)} cm/s`}
                    {welds ? <span className="stat-aside">, {(welds.max_speed * 100).toFixed(0)} at most</span> : null}
                  </Stat>
                </>
              ) : null}
            </section>

            <section className="block">
              <div className="block-label">Tool position</div>
              <div className="xyz num">
                {["X", "Y", "Z"].map((axis, i) => (
                  <div key={axis}>
                    <span>{axis}</span>
                    {signed(obs?.ee_position[i])}
                  </div>
                ))}
              </div>
              <Stat label="Above the table">{obs ? centimetres(obs.ee_position[2] - fingertip - tableTop) : "–"}</Stat>
            </section>

            <section className="block">
              <div className="block-label">Joints</div>
              {!ready || !robotInfo || !obs ? (
                <p className="quiet">Joint angles appear once a simulator is connected.</p>
              ) : (
                <div className="joints">
                  {obs.joint_positions.map((actual, i) => {
                    const lo = robotInfo.joint_lower[i];
                    const hi = robotInfo.joint_upper[i];
                    const pct = Math.max(0, Math.min(100, ((actual - lo) / (hi - lo || 1)) * 100));
                    return (
                      <div className="joint" key={i}>
                        <span className="joint-name">J{i + 1}</span>
                        {manual ? (
                          <input
                            type="range"
                            aria-label={`Joint ${i + 1}`}
                            min={lo}
                            max={hi}
                            step={0.005}
                            value={jointGoal?.[i] ?? actual}
                            onChange={(e) => {
                              const next = (jointGoal ?? obs.joint_positions).slice();
                              next[i] = e.target.valueAsNumber;
                              void sendJoints(next);
                            }}
                            onPointerUp={(e) => e.currentTarget.blur()}
                          />
                        ) : (
                          <span className="joint-track" aria-hidden="true">
                            <span style={{ left: `${pct}%` }} />
                          </span>
                        )}
                        <span className="joint-value num">{degrees(actual)}</span>
                      </div>
                    );
                  })}
                </div>
              )}
            </section>

            <section className="block block-log">
              <div className="block-label">Activity</div>
              <EventLog entries={log} />
            </section>
          </div>
        ) : (
          <div className="inspector-body">
            <section className="block block-log">
              <Segmented
                label="Payload"
                options={[
                  { value: "obs", label: "Observation" },
                  { value: "step", label: "Step" },
                  { value: "hello", label: "Daemon" },
                ]}
                value={rawTab}
                onChange={setRawTab}
              />
              <pre className="json mono">{rawPayload ? JSON.stringify(rawPayload, null, 2) : "Nothing to show yet."}</pre>
            </section>
          </div>
        )}
        </>
        )}
      </aside>
    </div>
  );
}
