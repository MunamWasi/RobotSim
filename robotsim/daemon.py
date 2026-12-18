from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import os
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import websockets
from websockets.server import WebSocketServerProtocol

from . import build as scenario_files
from .autopilot import approach, hang_below, put_down
from .env import RobotEnv, EnvConfig, TABLE_TOP
from .heads import HEAD_TYPES, make_head
from .protocol import PROTOCOL_VERSION, parse_rpc, make_result, make_error, RPCError
from .robots import list_robot_specs, get_robot_spec
from .runner import load_agent_from_path
from .scenarios import Scenario, all_scenarios, describe_scenario, list_scenarios, make_scenario, scenario_key
from .spec import SpecError
from .utils import encode_png
from .weld import GOOD_TRAVEL_SPEED
from .controllers import (
    FINGERTIP_BELOW_TCP,
    FINGERTIP_CLEARANCE,
    PoseServo,
    aim_quat,
    normalize,
    rotmat_to_quat,
    tool_yaw,
    top_down_quat,
)
from .geometry import quat_to_matrix


# Backwards-compatible aliases (tests and older agents import these from here).
_normalize = normalize
_rotmat_to_quat = rotmat_to_quat
_aim_quat = aim_quat


# manual: you drive the gripper (always live, no "run" needed)
# auto:   the task's scripted controller (its autopilot)
# agent:  an agent file from the agents dir
# follow_cube_aim: hover over the cube and keep pointing at it
MODES = ("manual", "auto", "agent", "follow_cube_aim")
# Older clients called the autopilot "pick_place".
MODE_ALIASES = {"pick_place": "auto"}

DEFAULT_AGENTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "agents"
)

# Manual jogging limits: how low the tool may go, how close to the robot's own
# column, and how fast it follows the goal. MANUAL_FLOOR is the stock gripper's
# floor; a session asks the head that is mounted (Session.tool_floor).
MANUAL_FLOOR = TABLE_TOP + FINGERTIP_BELOW_TCP + FINGERTIP_CLEARANCE
MANUAL_CEILING = 1.30
MANUAL_KEEP_OUT = 0.20          # metres from the base axis
MANUAL_HZ = 120                 # commands a second while driving by hand: what the limits below are tuned at
MANUAL_SPEED = 0.45             # m/s
MANUAL_JOINT_SPEED = 1.2        # rad/s
# Protective stop: when the arm is driven by hand into the table or onto an
# object and the world pushes back this hard, it stops instead of straining.
MANUAL_PUSH_LIMIT = 40.0        # newtons
MANUAL_PUSH_TICKS = 6           # sim ticks in a row over the limit (25 ms)
MANUAL_SHOCK_LIMIT = 160.0      # newtons: a hard hit stops the arm sooner,
MANUAL_SHOCK_TICKS = 2          # after this many ticks in a row (8 ms)
# A push that arrives through what the gripper holds stops the arm sooner
# still: the grip is only friction, and the object would be ground up in it.
MANUAL_HELD_LIMIT = 10.0        # newtons, for MANUAL_SHOCK_TICKS in a row
MANUAL_BACK_OFF_TICKS = 12      # after a stop, return to where the arm was this long before it touched
MANUAL_BACK_OFF_TIME = 60       # sim ticks the arm is given to get there before it listens again
MANUAL_BACK_OFF_STEP = 0.01     # metres to give way when there is no such place on record
MANUAL_CLEAR_DISTANCE = 0.03    # metres the tool must move away before the stop is forgotten
MANUAL_HANDLE_REACH = 0.02      # metres from a handle within which the open hand is "over" it
MANUAL_HOVER = 0.07             # metres the head stops above a thing for an "above" move
MANUAL_TRAVEL_CEILING = 0.80    # every bundled arm reaches this high over the whole work area
# Setting down something the gripper carries. The simulator knows how far the
# object is from what lies under it, so the arm brings it to rest on its
# support instead of finding the support by pressing on it.
MANUAL_TOUCH_GAP = 0.0003       # metres: this close to its support, a carried object rests on it
MANUAL_REST_GAP = 0.0001        # metres: where the arm leaves it, so that it is placed and not pressed
MANUAL_LIFT_GAP = 0.002         # metres clear of everything before a held object counts as carried
MANUAL_SET_DOWN_AHEAD = 2       # sim ticks of descent to look ahead, so the arm slows before contact
MANUAL_SET_DOWN_REACH = 0.02    # metres below the object in which a support is looked for
MANUAL_SETTLE_REACH = 0.006     # metres of gap the arm will still close once it has stopped
MANUAL_FLOOR_GIVE = 0.001       # metres the tool may dip under its floor to finish a set-down
# Coming down, the tool slows as it nears whatever lies under it, and meets it gently.
MANUAL_LAND_REACH = 0.02        # metres of clearance at which it starts to slow
MANUAL_LAND_RATE = 8.0          # per second: metres a second of descent allowed per metre of clearance
MANUAL_TOUCH_SPEED = 0.012      # m/s at which it meets a surface
MANUAL_TOUCH_GIVE = 0.0005      # metres a head may still be pressed onto what it has just taken hold of
# A held key or stick sends a stream of small steps. The goal is kept no
# further ahead of the tool than it travels in this time, so that the tool
# stops about that long after the key is let go, however slowly it is moving.
MANUAL_JOG_TIME = 0.15          # seconds
MANUAL_JOG_LEAD = 0.004         # metres: the least the goal may be ahead
# Holding the handle of a drawer or a door, the hand follows the path the
# handle can take: a line for a slide, an arc for a hinge.
# The speed is what the grip allows: the arm trails its command by some
# milliseconds, and across a path it cannot leave that lag turns into a push
# on the handle. At 0.15 m/s the weaker finger keeps 12 N of its 20 on both
# arms through a whole door swing; at 0.25 m/s one of them lets go.
MANUAL_TRACK_SPEED = 0.15       # m/s along that path: a handle is led, not yanked
MANUAL_TRACK_ACCEL = 1.0        # m/s^2
MANUAL_TRACK_LEAD = 0.02        # metres the hand may be ahead of a mechanism that does not follow
MANUAL_TRACK_COAST = 0.03       # metres it still travels once a held key is let go


def _turn(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation matrix for a turn of ``angle`` radians about a unit ``axis``."""
    x, y, z = (float(v) for v in axis)
    c, s = math.cos(angle), math.sin(angle)
    k = 1.0 - c
    return np.array([
        [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
        [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
        [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
    ])


def list_agent_files(agents_dir: str) -> list:
    """Agent files the daemon is allowed to run: ``*.py`` directly inside ``agents_dir``."""
    if not os.path.isdir(agents_dir):
        return []
    return sorted(f for f in os.listdir(agents_dir) if f.endswith(".py") and not f.startswith("_"))


# A direction counts when it holds at least this share of the whole.
_BLOCK_SHARE = 0.3


def _blocked_directions(travel: np.ndarray, push: np.ndarray) -> List[np.ndarray]:
    """Which ways the tool may not carry on after a protective stop.

    ``travel`` is how the tool moved into the contact and ``push`` the unit
    direction the obstacle pushed the arm in. The tool moves in two ways, up
    or down and across the table, so the answer is at most one of each: the
    parts of the travel that the obstacle pushed back against. Trimming a goal
    by these never adds a movement that was not asked for, which a slide along
    the contact plane would when the contact is on an edge or a corner and
    its direction is tilted.
    """
    def split(v: np.ndarray) -> List[np.ndarray]:
        size = float(np.linalg.norm(v))
        if size < 1e-3:
            return []
        unit = v / size
        parts = []
        if abs(unit[2]) >= _BLOCK_SHARE:
            parts.append(np.array([0.0, 0.0, 1.0 if unit[2] > 0 else -1.0]))
        across = float(np.linalg.norm(unit[:2]))
        if across >= _BLOCK_SHARE:
            parts.append(np.array([unit[0] / across, unit[1] / across, 0.0]))
        return parts

    moved = split(travel)
    opposed = [d for d in moved if float(np.dot(d, push)) <= -_BLOCK_SHARE]
    # Touching before the move began, or pushed from an odd side: fall back on
    # the whole travel, then on the push alone.
    return opposed or moved or split(-push)


KEEP = object()      # "leave this setting as it is"


def _file_stamp(path: Optional[str]) -> Optional[Tuple[int, int]]:
    if not path:
        return None
    try:
        stat = os.stat(path)
    except OSError:
        return (-1, -1)
    return (int(stat.st_mtime_ns), int(stat.st_size))


class Session:
    def __init__(self, gui: bool, agents_dir: str = DEFAULT_AGENTS_DIR, speed: float = 1.0):
        cfg = EnvConfig(
            gui=gui,
            realtime=False,
            timestep=1.0 / 240.0,
            sim_substeps=1,
            use_self_collision=False,
            enable_single_step_render=False,
            robot_key="six_axis_arm",
        )
        self.env = RobotEnv(cfg)

        self._lock: Optional[asyncio.Lock] = None
        self.closed = False

        # mode "agent": run a user agent file (from agents_dir) inside the sim loop
        self.agents_dir = agents_dir
        self.agent_name: Optional[str] = None
        self.agent: Any = None

        self.sim_hz = 240
        # Wall-clock pacing: 1.0 runs in real time, 2.0 twice as fast. The
        # physics is the same either way; only the waiting between steps changes.
        self.speed = max(0.05, float(speed))

        self.mode: str = "manual"
        self.control_enabled = False      # a controller (auto/agent/follow) is driving
        self.apply_once = False
        # A run is one attempt at the task. It stays "active" across pause and
        # resume and ends with a result, a reset or a change of controller.
        self.run_active = False
        self.control_hz = 120
        self.follow_z = 0.12

        self.elbow: str = "auto"   # auto|down|up
        self.wrist: str = "auto"   # auto|normal|flip

        self.seed = 0
        self.controller: Any = None
        self.prev_x: Optional[np.ndarray] = None

        # What is sent to the motors on every tick.
        self.target_joints: Optional[np.ndarray] = None
        self.gripper_cmd: float = 1.0     # 1 = open, 0 = closed

        # Manual mode: a pose goal for the tool (followed in a straight line),
        # or a joint goal (followed joint by joint). Neither means "hold still".
        self.manual_goal: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.manual_joints: Optional[np.ndarray] = None
        self.manual_reachable = True
        self.manual_engaged = False       # has the user moved anything since the reset?
        # Protective stop: what the arm was stopped against, where it came to
        # rest after backing off, and which ways it may not carry on from there
        # (directions of the tool, and for each joint the way it was turning).
        self.manual_blocked: Optional[str] = None
        self._block_point = np.zeros(3)
        self._block_dirs: List[np.ndarray] = []
        self._block_joints: Optional[np.ndarray] = None
        self._block_joint_sign: Optional[np.ndarray] = None
        self._free_history: Deque[Tuple[int, np.ndarray]] = deque(maxlen=120)
        self._push_ticks = 0
        self._shock_ticks = 0
        self._held_ticks = 0
        self._clear_ticks = 0
        self._back_off_until: Optional[int] = None   # backing off after a stop until this tick
        self.stop_count = 0               # protective stops since the last reset
        # Setting down: the object the gripper carries once it has come to
        # rest on something, what that is, and how low the tool may go while
        # it stays there.
        self.manual_resting: Optional[str] = None
        self.manual_resting_on: Optional[str] = None
        self._rest_floor: Optional[float] = None
        self._carried: Optional[str] = None          # the held object, once it has been lifted clear
        self._loose_ticks = 0                        # sim ticks since the gripper held anything
        self._last_gap: Optional[float] = None       # how far it was from its support a tick ago
        self._placing = False                        # the arm is on its way to setting it down
        self._settles = 0
        # A suction cup or a magnet takes hold by touching. While what it has
        # taken still stands on its support the hand goes no lower.
        self._held_before: Optional[str] = None
        self._touch_floor: Optional[float] = None
        self.manual_held_on: Optional[str] = None
        # True when the stop in force is a part at the end of its travel (a
        # button pressed home), which is the job done and not a collision.
        self.manual_at_end = False
        # A handle in the hand: what it belongs to, where on that part the
        # hand took hold, and how far along its travel it is being led.
        self._track: Optional[Dict[str, Any]] = None
        self.manual_guided: Optional[Dict[str, Any]] = None
        # A move that goes over things instead of through them: the legs still to come, and where it ends.
        self._manual_path: List[Tuple[np.ndarray, np.ndarray]] = []
        self._manual_dest: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._manual_over: Optional[Tuple[str, float, int]] = None    # what a move over things is for
        self._planner: Any = None                                     # the scenario's autopilot, for its arithmetic
        # The file the loaded scenario came from, and what it looked like then.
        self._file: Optional[str] = None
        self._file_stamp: Optional[Tuple[int, int]] = None
        self._file_checked = 0.0
        self._file_changed = False
        self.servo = PoseServo(speed=MANUAL_SPEED, accel=2.5, turn_speed=3.0)

        self.last_state: Optional[Dict[str, Any]] = None
        self.last_error: Optional[str] = None
        # Control runs every N sim ticks (not on wall-clock time) so a run is
        # deterministic no matter how fast the host steps the sim.
        self._tick = 0
        self._force_control = False
        # Outcome of the current run, latched once:
        # {"success": bool, "steps": int, "message": str}. Cleared by a reset or a new run.
        self.result: Optional[Dict[str, Any]] = None
        self._wrap_up_ticks = 0
        # Bumped whenever the set of bodies changes (every reset), so a renderer
        # knows to fetch sim.scene.get again.
        self.scene_version = 0

        self._task: Optional[asyncio.Task] = None

    @property
    def lock(self) -> asyncio.Lock:
        """Serialises the sim loop and the request handlers.

        Made on first use, inside the running event loop: on Python 3.9 an
        asyncio lock belongs to the loop that is current when it is created,
        and a Session can also be built and stepped with no loop at all.
        """
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def start(self):
        if self._task is None:
            self._task = asyncio.create_task(self._sim_loop())

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self._task is not None:
                self._task.cancel()
        except Exception:
            pass
        try:
            self.env.close()
        except Exception:
            pass

    def require_ready(self):
        if getattr(self.env, "robot_id", None) is None:
            raise RPCError(-32001, "Robot not loaded. Call sim.reset first.")

    @property
    def tool_floor(self) -> float:
        """How low the tool centre point may be taken with the head that is mounted (m).

        A gripper's fingertips hang below it, a suction cup may be pressed
        onto a surface, a torch stops with its wire at the surface.
        """
        return TABLE_TOP + float(self.env.head.floor)

    @property
    def tool_on(self) -> bool:
        """The tool command: closed, vacuum on, magnet on, arc on."""
        return self.gripper_cmd < 0.5

    # ---- state changes shared by the RPC handlers ----
    def reset(self, seed: int = 0, robot_key: Optional[str] = None, scenario: Any = None,
              head: Any = KEEP) -> Dict[str, Any]:
        """Build the world again: another layout, arm, task or tool head.

        ``head`` mounts that head whatever the task calls for; ``None`` goes
        back to the task's own. Left out, a head that was chosen stays for as
        long as the task does. If the new world cannot be built (a scenario
        file that has been broken since it was listed, a design that cannot
        be made) the one before is put back and the error is raised.
        """
        cfg = self.env.config
        before = (cfg.robot_key, cfg.scenario, cfg.head, self.seed)
        if robot_key:
            cfg.robot_key = robot_key
        if scenario is not None:
            if head is KEEP and scenario_key(scenario) != scenario_key(cfg.scenario):
                cfg.head = None
            cfg.scenario = scenario
        if head is not KEEP:
            cfg.head = make_head(head).key if head else None
        try:
            obs = self.env.reset(seed=seed)
        except Exception:
            cfg.robot_key, cfg.scenario, cfg.head, old_seed = before
            if self.env.rebuilding:
                # The world was half built when it failed: put the one before back.
                try:
                    self._after_reset(old_seed, self.env.reset(seed=old_seed))
                except Exception:
                    pass            # that one cannot be built either; the first error is the one to report
            raise
        self._after_reset(seed, obs)
        return obs

    def _after_reset(self, seed: int, obs: Dict[str, Any]) -> None:
        """A reset keeps the chosen controller but stops everything."""
        self.control_enabled = False
        self.apply_once = False
        self.end_run()
        self.hold_here()
        self.gripper_cmd = 1.0
        self.manual_reachable = True
        self.manual_engaged = False
        self.forget_manual()
        self._planner = None            # the scenario, the arm or the head may be another now
        self.stop_count = 0
        self.prev_x = None
        self.seed = seed
        self.last_error = None
        self.result = None
        self.scene_version += 1
        self._file = getattr(self.env.scenario, "path", None)
        self._file_stamp = _file_stamp(self._file)
        self._file_checked = time.monotonic()
        self._file_changed = False
        self.last_state = {"obs": obs, "reward": 0.0, "done": False, "info": {"t": 0, **self.reset_info()}}

    def file_changed(self) -> bool:
        """Has the loaded scenario's file been edited since it was loaded? Looked at once a second at most."""
        if self._file is None or self._file_changed:
            return self._file_changed
        now = time.monotonic()
        if now - self._file_checked >= 1.0:
            self._file_checked = now
            self._file_changed = _file_stamp(self._file) != self._file_stamp
            if self._file_changed:
                # The list of scenarios is looked at on a timer of its own: have it see this edit now,
                # so one state never says "your file changed" next to a list that says nothing did.
                scenario_files.user_scenarios_stamp(max_age=0.0)
        return self._file_changed

    def autopilot(self) -> Tuple[bool, str]:
        """Can the task's autopilot run with the head that is mounted? ``(yes or no, why not)``."""
        try:
            return self.env.autopilot()
        except Exception as exc:        # a scenario whose plan cannot even be made
            return False, str(exc)

    def reset_info(self) -> Dict[str, Any]:
        cfg = self.env.config
        return {
            "seed": self.seed,
            "robot_key": cfg.robot_key,
            "scenario": scenario_key(cfg.scenario),
            "head": self.env.head.key,
            "head_override": cfg.head,
        }

    def hold_here(self) -> None:
        """Stop where the arm is now (not where it was last told to go)."""
        self.target_joints = np.array(self.env._get_joint_positions(), dtype=np.float32)
        self.manual_goal = None
        self.manual_joints = None
        self._manual_path, self._manual_dest = [], None
        self.servo = PoseServo(speed=MANUAL_SPEED, accel=2.5, turn_speed=3.0)
        if self._track is not None:
            self._track["goal"] = None        # a handle in the hand stays where it is
            self._track["rate"] = 0.0

    def end_run(self) -> None:
        self.run_active = False
        self.controller = None
        self.agent = None

    def start_run(self) -> None:
        """Begin a fresh attempt: zero the step counter and forget the last result."""
        self.env.begin_episode()
        self.last_error = None
        self.result = None
        self.controller = None
        self.agent = None
        self.prev_x = None
        self._wrap_up_ticks = 0
        self.run_active = True

    def set_manual_pose(self, position, quat, jog: bool = False, leg: bool = False) -> Dict[str, Any]:
        """Aim the tool at a pose (manual mode). Returns what the arm can actually do.

        ``jog`` says the request is one of a stream from a held key or stick,
        so the hand should stop soon after the stream does. It matters while
        the hand leads a handle, which travels slower than a key asks for.
        ``leg`` marks one leg of a move that goes over things (:meth:`go_above`);
        any other request replaces such a move.
        """
        if not leg:
            self._manual_path = []
            self._manual_dest = None
        pos = np.asarray(position, dtype=np.float64).reshape(3).copy()
        floor = self.tool_floor
        # Why the goal was held back, if it was: the last reason that moved it.
        limit: Optional[str] = None
        if pos[2] > MANUAL_CEILING or pos[2] < floor:
            limit = "ceiling" if pos[2] > MANUAL_CEILING else "floor"
        pos[2] = min(MANUAL_CEILING, max(floor, float(pos[2])))
        if self._rest_floor is not None:
            # What the tool carries rests on something: no lower than that.
            # Asking for the lowest point there is means "stay down".
            low = self._rest_floor if pos[2] <= floor else max(float(pos[2]), self._rest_floor)
            if abs(low - float(pos[2])) > 1e-6 or (limit == "floor" and low > floor + 1e-6):
                limit = "resting"
            pos[2] = low
        base = np.asarray(self.env.spec.base_position, dtype=np.float64)
        radial = pos[:2] - base[:2]
        r = float(np.linalg.norm(radial))
        if r < MANUAL_KEEP_OUT:
            radial = radial / r if r > 1e-6 else np.array([1.0, 0.0])
            pos[:2] = base[:2] + radial * MANUAL_KEEP_OUT
            limit = "column"
        if self.manual_blocked is not None:
            # Stopped against something: the tool may leave or slide along it,
            # but not carry on the way it was going. Measured from where it
            # rests, so asking again and again changes nothing.
            ahead = pos - self._block_point
            for direction in self._block_dirs:
                along = float(np.dot(ahead, direction))
                if along > 0.0:
                    ahead = ahead - along * direction
                    limit = "blocked"
            pos = self._block_point + ahead
        clamped = bool(np.linalg.norm(pos - np.asarray(position, dtype=np.float64).reshape(3)) > 1e-6)
        # Changes that are no limit of the arm: the request is answered with
        # where the tool will go, and nothing is wrong.
        adjusted = False
        if self._touch_floor is not None and pos[2] < self._touch_floor:
            # The head has hold of something that stands on its support.
            pos[2] = self._touch_floor
            adjusted = True
        grip_height = self._handle_floor(pos)
        if grip_height is not None and pos[2] < grip_height:
            # Over a handle the fingers go down to where they grip it: lower, the palm would land on it.
            pos[2] = grip_height
            adjusted = True
        guided = self._aim_along_track(pos, jog)
        if self.manual_goal is None or not self.servo.ready:
            ee_pos, ee_orn = self.env._get_ee_pose()
            self.servo.reset(ee_pos, ee_orn)
        on_seam = self._aim_along_seam(pos) if guided is None else None
        if guided is not None:
            # The hand has a handle: it goes where the handle can go.
            pos, quat = guided
            clamped = False
            adjusted = True
            limit = None
        elif on_seam is not None:
            # The torch is welding: it keeps to the seam.
            pos = on_seam
            adjusted = True
        elif jog:
            ahead = pos - self.servo.pos
            distance = float(np.linalg.norm(ahead))
            lead = max(MANUAL_JOG_LEAD, (self._landing_speed(pos) or MANUAL_SPEED) * MANUAL_JOG_TIME)
            if distance > lead:
                pos = self.servo.pos + ahead * (lead / distance)
                adjusted = True

        # Start the search from where the arm is heading, so dragging stays on
        # one branch; no retries from other postures (they would make it jump).
        start = self.target_joints if self.target_joints is not None else None
        result = self.env.solve_ik(pos, quat, start=start, retry=False)
        reachable = bool(result.reachable)
        if not reachable and guided is None:
            # Out of reach: go to the closest pose instead of straining toward it.
            pos, quat = self.env.fk(result.joints)
        self.manual_goal = (np.asarray(pos, dtype=np.float64), np.asarray(quat, dtype=np.float64))
        self.manual_joints = None
        self.manual_reachable = reachable and not clamped
        self.manual_engaged = True
        return {
            "ok": True,
            "reachable": reachable,
            "clamped": clamped,
            # What held a clamped goal back: "floor", "ceiling", "column" (the robot's own),
            # "resting" (what it carries is set down there) or "blocked" (stopped against something).
            "limit": limit if clamped else None,
            # The goal was moved for a reason that is no limit of the arm: onto
            # the path of a handle it holds (``guided``), no lower than what it
            # has just picked up stands, or no further ahead than a held key allows.
            "adjusted": adjusted,
            "guided": guided is not None,
            "position": [float(v) for v in pos],
            "yaw": tool_yaw(quat),
            "joint_positions": [float(v) for v in result.joints],
        }

    # ---- over things, not through them ----
    def _travel_height(self, hang: float) -> float:
        """How high the tool centre has to be to cross the table without touching anything on it."""
        env = self.env
        tallest = env.tallest_point(ignore=env.grasped_object if env.grasped else None)
        drop = 0.025 if env.head.key == "gripper" else 0.0       # the fingertips, below the tool centre
        height = tallest + 0.05 + max(drop, hang)
        return float(min(max(height, TABLE_TOP + 0.16), MANUAL_TRAVEL_CEILING))

    def go_above(self, name: str, replans: int = 3) -> Dict[str, Any]:
        """Send the tool to hover over the place where the head takes hold of a thing (manual mode).

        The spot is the one the autopilot would use (:func:`robotsim.autopilot.approach`):
        the handle of a hammer or a drawer, the steel under a magnet, the
        start of a seam, with a gripper's fingers turned to close across it.
        The tool goes there the way a careful operator would take it:
        straight up until it is clear of everything on the table, across,
        and down to a hand's width above the thing (or above it by whatever
        the head is carrying). In a straight line it would sweep through
        whatever stands in between.

        The heights allow for how far the load hangs below the tool. That is
        measured again at the end of each leg: a thing taken off balance
        swings down in the fingers as it leaves the table, and the rest of
        the move is planned again for the way it hangs then.
        """
        env = self.env
        if self.manual_goal is not None and not self._manual_path:
            hand = tool_yaw(self.manual_goal[1])
        else:
            hand = tool_yaw(env._get_ee_pose()[1])
        spot = approach(env, name, float(hand))
        drop = 0.025 if env.head.key == "gripper" else 0.0
        top = float(spot["top"])
        yaw = float(spot["yaw"]) if spot["yaw"] is not None else float(hand)
        place = self._place_for_load(name, float(hand))
        if place is not None:
            # Something is in the hand and this is where such things are put: go above a free place
            # for it there, turned to lie along it, and clear of whatever already stands under it.
            spot["position"][0], spot["position"][1] = place["xy"]
            spot["placing"] = env.grasped_object
            yaw = float(place["yaw"])
            reach = env.things[env.grasped_object].plan.footprint()
            top = max(top, env.tallest_point(ignore=env.grasped_object, within=(place["place"], reach)))
        hover = min(MANUAL_CEILING, top + MANUAL_HOVER + max(drop, float(spot["hang"])))
        quat = top_down_quat(yaw).astype(np.float64)
        goal = np.array([spot["position"][0], spot["position"][1], hover], dtype=np.float64)

        here = np.asarray(env._get_ee_pose()[0], dtype=np.float64)
        upright = top_down_quat(float(hand)).astype(np.float64)
        travel = max(self._travel_height(float(spot["hang"])), min(hover, MANUAL_TRAVEL_CEILING))
        legs: List[Tuple[np.ndarray, np.ndarray]] = []
        if float(np.linalg.norm(goal[:2] - here[:2])) > 0.01 and self._track is None:
            if here[2] < travel - 0.005:
                legs.append((np.array([here[0], here[1], travel]), upright))          # straight up
            if here[2] < travel - 0.005 or goal[2] < travel - 0.005:
                legs.append((np.array([goal[0], goal[1], max(travel, goal[2])]), quat))   # across, turning on the way
        legs.append((goal, quat))

        first_pos, first_quat = legs[0]
        reply = self.set_manual_pose(first_pos, first_quat)
        if reply["reachable"] and not reply["guided"]:
            self._manual_path = legs[1:]
            self._manual_dest = (goal, quat)
            self._manual_over = (name, float(spot["hang"]), int(replans))
            reply["position"] = [float(v) for v in goal]
            reply["yaw"] = yaw
        reply["spot"] = spot
        reply["legs"] = len(legs)
        return reply

    def _place_for_load(self, over: str, hand: float) -> Optional[Dict[str, Any]]:
        """Where the tool goes to put what it holds down in or on ``over``, or None when that is not a place for it."""
        env = self.env
        held = env.grasped_object if env.grasped else None
        thing = env.things.get(held) if held else None
        if thing is None or not thing.movable or held == over or not hasattr(env.scenario, "spec"):
            return None
        if self._planner is None:
            self._planner = env.scenario.make_controller(head=env.head)
        return put_down(self._planner, env._get_obs(), held, over, hand)

    def _next_leg(self) -> None:
        """A leg of a move over things has been flown: start the next one."""
        over = self._manual_over
        if over is not None and over[2] > 0 and over[0] in self.env.objects:
            if abs(hang_below(self.env, over[0]) - over[1]) > 0.01:
                # The load hangs lower (or higher) than when this was planned: plan the rest for how it hangs now.
                self.go_above(over[0], replans=over[2] - 1)
                return
        pos, quat = self._manual_path[0]
        rest = self._manual_path[1:]
        dest = self._manual_dest
        reply = self.set_manual_pose(pos, quat, leg=True)
        if reply["reachable"] and not reply["clamped"]:
            self._manual_path, self._manual_dest = rest, (dest if rest else None)
        else:
            # It cannot get there after all: stay where this leg ends.
            self._manual_path, self._manual_dest = [], None

    # ---- a handle under the open hand ----
    def _handle_floor(self, pos: np.ndarray) -> Optional[float]:
        """How low the open gripper may come over the handle of a drawer or a door, or None when it is not over one.

        The fingers pass either side of the bar and the palm follows them
        down. The place to close them is the middle of the bar, which is
        where the autopilot takes it; a little lower the palm lands on the
        end of the bar and the arm stops as for any collision. Coming down
        from above, the hand is stopped at the grip instead.
        """
        env = self.env
        if env.head.key != "gripper" or env.grasped or not self.servo.ready:
            return None
        for thing in env._fixtures:
            grasp = next((g for g in thing.plan.grasps if g.part), None)
            if grasp is None:
                continue
            part_pos, part_orn = env.part_pose(thing.name, grasp.part)
            handle = np.asarray(part_pos, dtype=np.float64) + quat_to_matrix(part_orn) @ np.asarray(grasp.position)
            over = float(np.linalg.norm(pos[:2] - handle[:2])) < MANUAL_HANDLE_REACH
            here = float(np.linalg.norm(self.servo.pos[:2] - handle[:2])) < MANUAL_HANDLE_REACH
            if over and here and self.servo.pos[2] >= handle[2] - 0.002:
                return float(max(handle[2], self.tool_floor))
        return None

    def at_handle(self) -> Optional[str]:
        """The drawer or door whose handle the open fingers are at right now (measured), or None."""
        env = self.env
        if env.head.key != "gripper" or env.grasped:
            return None
        here = np.asarray(env._get_ee_pose()[0], dtype=np.float64)
        for thing in env._fixtures:
            grasp = next((g for g in thing.plan.grasps if g.part), None)
            if grasp is None:
                continue
            part_pos, part_orn = env.part_pose(thing.name, grasp.part)
            handle = np.asarray(part_pos, dtype=np.float64) + quat_to_matrix(part_orn) @ np.asarray(grasp.position)
            grip = max(float(handle[2]), self.tool_floor)
            if float(np.linalg.norm(here[:2] - handle[:2])) < MANUAL_HANDLE_REACH and abs(float(here[2]) - grip) < 0.003:
                return thing.name
        return None

    # ---- a seam under the arc ----
    def _welding_run(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """The straight run of seam the arc is on right now (its two ends), or None when it is not welding a seam."""
        head = self.env.head
        arc = getattr(head, "arc", None) if head.key == "welder" else None
        if not arc or not arc.get("lit") or not arc.get("seam"):
            return None
        between = set(arc["seam"])
        here = self.servo.pos if self.servo.ready else np.asarray(self.env._get_ee_pose()[0], dtype=np.float64)
        best: Optional[Tuple[np.ndarray, np.ndarray]] = None
        nearest = float("inf")
        for seam in self.env.welds.summary(self.env):
            if set(seam["between"]) != between:
                continue
            for start, end in seam["path"]:
                a, b = np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)
                run = b - a
                length = float(np.linalg.norm(run))
                if length < 1e-6:
                    continue
                t = min(1.0, max(0.0, float(np.dot(here - a, run)) / length ** 2))
                gap = float(np.linalg.norm((here - (a + t * run))[:2]))
                if gap < nearest:
                    nearest, best = gap, (a, b)
        return best

    def _aim_along_seam(self, pos: np.ndarray) -> Optional[np.ndarray]:
        """What a request means while the torch is welding a seam.

        A weld is a steady pass along the seam, which is hard to steer by
        eye from an angle. While the arc is on a seam the part of a request
        that points along the seam is kept and the rest is dropped, so a held
        key or a drag runs the torch down the seam (at welding speed, see
        :meth:`_manual_command`). The height stays the driver's: lifting off
        breaks the arc, and with the arc off the torch goes anywhere.
        """
        run = self._welding_run()
        if run is None:
            return None
        start, end = run
        along = end - start
        length = float(np.linalg.norm(along))
        along = along / length
        t = min(length, max(0.0, float(np.dot(pos - start, along))))
        spot = start + along * t
        return np.array([spot[0], spot[1], pos[2]], dtype=np.float64)

    def _landing_speed(self, goal_pos) -> Optional[float]:
        """How fast the tool may travel to a goal below it: slower the nearer it is to what lies under it.

        None when it is not coming down or nothing is near. The limit is on
        the descent, so a move that is mostly sideways is slowed less.
        """
        if not self.servo.ready:
            return None
        to_goal = np.asarray(goal_pos, dtype=np.float64) - self.servo.pos
        drop = -float(to_goal[2])
        if drop <= 1e-4:
            return None
        held = self.env.grasped_object if self.env.grasped else None
        gap = self.env.clearance_below(ignore=held, reach=MANUAL_LAND_REACH)
        if gap is None:
            return None
        descent = max(MANUAL_TOUCH_SPEED, MANUAL_LAND_RATE * max(0.0, gap))
        return min(MANUAL_SPEED, descent * float(np.linalg.norm(to_goal)) / drop)

    # ---- a handle in the hand ----
    def _held_track(self) -> Optional[Dict[str, Any]]:
        """The joint of the drawer or door whose handle the hand holds, and where on it the hand took hold."""
        track = self.env.held_track() if self.env.grasped else None
        if track is None:
            return None
        if self.manual_blocked == track["object"]:
            # The hand stopped against it and has now taken hold of it: it is no longer in the way.
            self._clear_block()
        grip = self._track
        if grip is None or (grip["object"], grip["part"]) != (track["object"], track["part"]):
            part_pos, part_orn = self.env.part_pose(track["object"], track["part"])
            part_rot = quat_to_matrix(part_orn)
            here, here_quat = self.env._get_ee_pose()
            self._track = {
                "object": track["object"], "part": track["part"],
                # Where on the part the hand is, and how it is turned, in the part's own frame.
                "at": part_rot.T @ (np.asarray(here, dtype=np.float64) - np.asarray(part_pos, dtype=np.float64)),
                "attitude": part_rot.T @ quat_to_matrix(here_quat),
                "goal": None,                       # the joint value asked for
                "set": float(track["value"]),       # the joint value the hand is being led to right now
                "rate": 0.0,
            }
        return track

    def _track_pose(self, track: Dict[str, Any], value: float) -> Tuple[np.ndarray, np.ndarray, float]:
        """Where the hand has to be for the joint to stand at ``value``: position, rotation, and its lever arm.

        Worked out from where the part is now and where on it the hand took
        hold, so the hand stays on the handle however far it has come.
        """
        part_pos, part_orn = self.env.part_pose(track["object"], track["part"])
        part_rot = quat_to_matrix(part_orn)
        handle = np.asarray(part_pos, dtype=np.float64) + part_rot @ self._track["at"]
        attitude = part_rot @ self._track["attitude"]
        axis, now = track["axis"], float(track["value"])
        if track["kind"] == "slide":
            return handle + axis * (value - now), attitude, 1.0
        arm = handle - track["origin"]
        along = float(np.dot(arm, axis))
        arm = arm - along * axis
        swing = _turn(axis, value - now)
        return track["origin"] + along * axis + swing @ arm, swing @ attitude, max(0.02, float(np.linalg.norm(arm)))

    def _aim_along_track(self, pos: np.ndarray, jog: bool = False) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """What a request means while the hand holds the handle of a drawer or a door.

        The handle can only go where its joint lets it: along the slide, or
        around the hinge, and no further than the ends of its travel. The
        part of the request that points along that path is kept, the rest is
        dropped, and the tool turns with a door as it swings. Pulling against
        the mechanism would only strain the grip, which is friction and
        nothing else. Returns the pose the hand will be led to, or None when
        it holds no handle.
        """
        track = self._held_track()
        if track is None:
            if self._track is not None:
                # It has let go of the handle: carry on from where the hand is.
                self._drop_track()
                self.hold_here()
            return None
        axis, now = track["axis"], float(track["value"])
        handle, _attitude, lever = self._track_pose(track, now)
        if track["kind"] == "slide":
            wanted = now + float(np.dot(pos - handle, axis))
        else:
            arm = handle - track["origin"]
            arm = arm - float(np.dot(arm, axis)) * axis
            asked = pos - track["origin"]
            asked = asked - float(np.dot(asked, axis)) * axis
            turn = 0.0
            if float(np.linalg.norm(asked)) > 1e-6 and float(np.linalg.norm(arm)) > 1e-6:
                turn = math.atan2(float(np.dot(np.cross(arm, asked), axis)), float(np.dot(arm, asked)))
            wanted = now + turn
        if jog:
            # A held key: never far ahead of the hand, so letting go stops it.
            coast = MANUAL_TRACK_COAST * (1.0 if track["kind"] == "slide" else 1.0 / lever)
            led = float(self._track["set"])
            wanted = min(led + coast, max(led - coast, wanted))
        wanted = min(track["upper"], max(track["lower"], wanted))
        self._track["goal"] = wanted
        self.manual_guided = {
            "object": track["object"], "part": track["part"], "kind": track["kind"],
            "value": now, "lower": track["lower"], "upper": track["upper"],
        }
        goal, attitude, _arm = self._track_pose(track, wanted)
        return goal, np.asarray(rotmat_to_quat(attitude), dtype=np.float64)

    def _lead_handle(self, dt: float) -> np.ndarray:
        """One control tick with a handle in the hand: lead it a little further along its path.

        The hand is commanded along the path itself (a line for a slide, an
        arc for a hinge, turning as the door turns), at a limited speed, and
        it brakes before the end of the travel.
        """
        track = self._held_track()
        grip = self._track
        if track is None or grip is None:
            self._drop_track()
            self.hold_here()
            return self.target_joints
        now = float(track["value"])
        if self.manual_guided is not None:
            self.manual_guided["value"] = now
        if grip["goal"] is None:
            return self.target_joints
        _pos, _rot, arm = self._track_pose(track, now)
        per_metre = 1.0 if track["kind"] == "slide" else 1.0 / arm
        gap = float(grip["goal"]) - float(grip["set"])
        speed = min(MANUAL_TRACK_SPEED * per_metre,
                    math.sqrt(2.0 * MANUAL_TRACK_ACCEL * per_metre * abs(gap)),
                    float(grip["rate"]) + MANUAL_TRACK_ACCEL * per_metre * dt)
        step = min(abs(gap), speed * dt)
        target = float(grip["set"]) + math.copysign(step, gap)
        # If the mechanism does not come along (something is in its way), the
        # hand does not run on ahead of it.
        lead = MANUAL_TRACK_LEAD * per_metre
        target = min(now + lead, max(now - lead, target))
        pos, rot, _arm = self._track_pose(track, target)
        result = self.env.solve_ik(pos, rotmat_to_quat(rot), start=self.target_joints, retry=False)
        if not result.reachable:
            # The arm cannot follow the handle any further (the wrist is at
            # the end of its turn, or the handle is out of reach): stay.
            grip["goal"] = None
            grip["rate"] = 0.0
            self.manual_reachable = False
            return self.target_joints
        grip["set"] = target
        grip["rate"] = speed if step < abs(gap) else 0.0
        self.target_joints = result.joints.astype(np.float32)
        return self.target_joints

    def _drop_track(self) -> None:
        self._track = None
        self.manual_guided = None

    def set_manual_joints(self, joints) -> Dict[str, Any]:
        """Aim the arm at joint angles (manual mode). Returns what it will actually do."""
        lo = np.asarray(self.env.joint_lower, dtype=np.float64)
        hi = np.asarray(self.env.joint_upper, dtype=np.float64)
        wanted = np.asarray(joints, dtype=np.float64).reshape(len(lo))
        goal = np.clip(wanted, lo, hi)
        if self.manual_blocked is not None and self._block_joints is not None:
            # Stopped against something: a joint may back away, not turn
            # further the way it was turning when the arm was stopped.
            ahead = (goal - self._block_joints) * self._block_joint_sign > 1e-4
            goal = np.where(ahead, self._block_joints, goal)
        if self._rest_floor is not None:
            goal = self._above_rest(goal)
        self._drop_track()        # joint by joint, the arm goes where it is told
        self.manual_joints = goal.astype(np.float32)
        self.manual_goal = None
        self._manual_path, self._manual_dest = [], None
        self.manual_engaged = True
        return {
            "ok": True,
            "clamped": bool(np.max(np.abs(goal - wanted)) > 1e-6),
            "joint_positions": [float(v) for v in goal],
        }

    async def _sim_loop(self):
        period = 1.0 / (float(self.sim_hz) * self.speed)
        while not self.closed:
            t0 = time.perf_counter()
            try:
                async with self.lock:
                    if getattr(self.env, "robot_id", None) is not None:
                        self._step_once()
            except asyncio.CancelledError:
                break
            except Exception as e:  # keep the loop alive, but don't hide the failure
                self.last_error = f"{type(e).__name__}: {e}"
                if self.mode != "manual":
                    # A broken controller or agent would otherwise fail again on every tick.
                    self.control_enabled = False
                    self.apply_once = False
                    self.end_run()

            dt = time.perf_counter() - t0
            await asyncio.sleep(max(0.0, period - dt))

    def _step_once(self) -> None:
        self._tick += 1
        manual = self.mode == "manual"
        # A run is a controller driving the arm. Holding still before or after
        # a run steps physics without counting steps; manual driving counts
        # from the first move.
        running = (self.control_enabled or self.apply_once) and not manual
        if self.run_active and not running and not manual:
            # A paused run is frozen: nothing moves and no time passes, so the
            # screen keeps showing the moment it was paused at. (Before a run
            # and after it the world is live: things settle, the arm holds.)
            return
        counting = running or (manual and self.manual_engaged and self.result is None)

        cmd, gripper = self._compute_command(running)
        obs, reward, done, info = self.env.step(
            {"joint_positions": cmd, "gripper": gripper}, advance_clock=counting
        )
        if self.mode == "auto" and self.controller is not None:
            info = {**info, "phase": self.controller.phase}
        self.last_state = {"obs": obs, "reward": reward, "done": done, "info": info}
        if running:
            self.last_error = None

        success = bool(info.get("success", False))
        if running:
            gave_up = self.mode == "auto" and self.controller is not None and self.controller.failed
            if (done or gave_up) and self.result is None:
                self.result = {"success": success, "steps": int(info.get("t", 0)), "message": ""}
                if not success:
                    self.result["message"] = (
                        self.controller.message if gave_up else "Ran out of steps before finishing"
                    )
            if self.result is not None:
                # The run is over. The autopilot may finish its own move first
                # (backing away from what it just put down), within three seconds.
                self._wrap_up_ticks += 1
                wrapping_up = (
                    self.mode == "auto"
                    and self.controller is not None
                    and self.controller.phase != "done"
                    and self._wrap_up_ticks < 3 * self.sim_hz
                )
                if not wrapping_up:
                    self.control_enabled = False
                    self.apply_once = False
                    self.run_active = False
                    self.target_joints = np.array(obs["joint_positions"], dtype=np.float32)
        elif manual and counting and success:
            # Finishing the task by hand counts too.
            self.result = {"success": True, "steps": int(info.get("t", 0)), "message": ""}

        if manual:
            self._guard_manual()

        if self.apply_once:
            self.apply_once = False
            if not self.control_enabled:
                self.target_joints = np.array(obs["joint_positions"], dtype=np.float32)

    def _guard_manual(self) -> None:
        """Protective stop for manual driving.

        Hand-driven goals can point straight through the table or an object.
        A real arm stops when it meets that much resistance and backs off; so
        does this one. Until it has been taken clear again it will not carry
        on the way it was going (see :meth:`set_manual_pose` and
        :meth:`set_manual_joints`), so holding a key down against the table
        leaves it resting just above the table instead of hammering on it.

        Something the gripper carries is brought to rest on what is under it
        before it can be pressed at all (see :meth:`_watch_held`).
        """
        held = self.env.grasped_object if self.env.grasped else None
        # A handle is not carried anywhere: only what can be lifted is set down.
        fixed = held is not None and self.env._body_mass(self.env.objects.get(held, -1)) <= 0.0
        self._watch_held(None if fixed else held)
        self._watch_taken(None if fixed else held)
        moving = self.manual_goal is not None or self.manual_joints is not None
        if not moving and self.manual_blocked is None:
            return
        if moving and self._back_off_until is None:
            pushed = self.env.pushed_to_end()
            if pushed is not None and not (self.manual_at_end and self.manual_blocked == pushed[0]):
                self._end_of_travel(pushed[0])
                return
        force, body, push = self.env.contact_load()
        if force < 0.1 * MANUAL_PUSH_LIMIT:
            self._clear_ticks += 1
            # A pose counts as free once nothing has pushed for a moment: the
            # force also dips for a tick or two while the arm is pressed on something.
            if self._clear_ticks >= MANUAL_PUSH_TICKS:
                self._free_history.append(
                    (self._tick, np.array(self.env._get_joint_positions(), dtype=np.float32)))
        else:
            self._clear_ticks = 0

        if self._back_off_until is not None:
            # Already on the way out; what it touches while leaving is not a new stop.
            self._push_ticks = self._shock_ticks = self._held_ticks = 0
            return
        # The push arrives through what the gripper holds: the obstacle is
        # whatever that is pressed against.
        # (A fixture's handle is made to be pulled: the ordinary limits apply to it.)
        through_held = held is not None and body == held and not fixed
        # An arm that is already holding still where it was stopped cannot
        # stop any harder: whatever presses on it then is not its doing.
        parked = (
            self.manual_blocked is not None and self._block_joints is not None
            and float(np.max(np.abs(np.asarray(self.target_joints, dtype=np.float64) - self._block_joints))) < 1e-4
        )
        pushing = moving and not parked
        self._held_ticks = self._held_ticks + 1 if pushing and through_held and force > MANUAL_HELD_LIMIT else 0
        self._push_ticks = self._push_ticks + 1 if pushing and force > MANUAL_PUSH_LIMIT else 0
        self._shock_ticks = self._shock_ticks + 1 if pushing and force > MANUAL_SHOCK_LIMIT else 0
        if (self._held_ticks >= MANUAL_SHOCK_TICKS or self._push_ticks >= MANUAL_PUSH_TICKS
                or self._shock_ticks >= MANUAL_SHOCK_TICKS):
            if through_held:
                # Named after what the held object is pressed against. One
                # that was resting stays where it rests: back to where the
                # push began, no further.
                self._protective_stop(self.env.pressed_against(held) or body, push,
                                      back=0 if self.manual_resting == held else MANUAL_BACK_OFF_TICKS)
            else:
                self._protective_stop(body, push)
            return
        if self.manual_blocked is not None and self.env.grasped:
            track = self.env.held_track()
            if track is not None and track["object"] == self.manual_blocked:
                # The hand stopped against it and has now taken hold of its handle: it is no longer in the way.
                self._clear_block()
        if self.manual_blocked is not None and moving and self._clear_ticks >= self.sim_hz // 8:
            # Clear once the tool has been taken away from where it came to rest.
            here = np.asarray(self.env._get_ee_pose()[0], dtype=np.float64)
            if float(np.linalg.norm(here - self._block_point)) > MANUAL_CLEAR_DISTANCE:
                self._clear_block()

    def _watch_taken(self, held: Optional[str]) -> None:
        """A suction cup or a magnet takes hold by touching: stop there, and press no further.

        When such a head gets hold of something that stands on a support,
        the hand stops coming down and may go no lower until it has lifted
        the thing clear. (A gripper closes around what it takes and is kept
        off the surface by its fingers.)
        """
        if held != self._held_before:
            self._held_before = held
            self._touch_floor = None
            self.manual_held_on = None
            if held is None or self.env.head.key == "gripper":
                return
            under, gap = self.env.support_below(held, reach=MANUAL_SET_DOWN_REACH)
            if gap is None or gap > MANUAL_LIFT_GAP:
                return
            height = float(self.env._get_ee_pose()[0][2])
            self._touch_floor = height - MANUAL_TOUCH_GIVE
            self.manual_held_on = under
            if self.manual_goal is not None and float(self.manual_goal[0][2]) < height:
                self.hold_here()
        elif self._touch_floor is not None and self._carried == held:
            self._touch_floor = None            # lifted clear
            self.manual_held_on = None

    def _end_of_travel(self, name: str) -> None:
        """The tool has pushed a part as far as it goes (a button home, a lever over): stop there, calmly.

        Nothing is wrong, so the arm does not back off and no stop is
        counted. It will not carry on pushing that way until it has been
        taken clear, like after a protective stop.
        """
        here = np.asarray(self.env._get_ee_pose()[0], dtype=np.float64)
        joints = np.array(self.env._get_joint_positions(), dtype=np.float64)
        heading_joints = (np.asarray(self.target_joints, dtype=np.float64)
                          if self.target_joints is not None else joints)
        travel = np.asarray(self.env.fk(heading_joints)[0], dtype=np.float64) - here
        if float(np.linalg.norm(travel)) < 1e-4 and self.manual_goal is not None:
            travel = np.asarray(self.manual_goal[0], dtype=np.float64) - here
        size = float(np.linalg.norm(travel))
        self.hold_here()
        self.manual_blocked = name
        self.manual_at_end = True
        self._block_point = here
        self._block_dirs = _blocked_directions(travel, -travel / size) if size > 1e-6 else []
        self._block_joints = joints
        turned = heading_joints - joints
        most = float(np.max(np.abs(turned))) if turned.size else 0.0
        self._block_joint_sign = (
            np.where(np.abs(turned) >= _BLOCK_SHARE * most, np.sign(turned), 0.0)
            if most > 1e-4 else np.zeros_like(turned)
        )
        self._push_ticks = self._shock_ticks = self._held_ticks = 0
        # A moment to come to rest against it before forces are judged again.
        self._back_off_until = self._tick + MANUAL_PUSH_TICKS

    def _protective_stop(self, body: Optional[str], push: np.ndarray, back: int = MANUAL_BACK_OFF_TICKS) -> None:
        """Stop, back off to where nothing was pushing, and remember which way not to go.

        ``back`` is how many ticks before the arm last moved freely to return to.
        """
        push = np.asarray(push, dtype=np.float64)
        stopped_at = np.asarray(self.env._get_ee_pose()[0], dtype=np.float64)
        stopped_joints = np.array(self.env._get_joint_positions(), dtype=np.float64)
        # Where it was being sent says which way it was going; where it got to
        # also shows how far the contact bent it.
        heading_joints = (np.asarray(self.target_joints, dtype=np.float64)
                          if self.target_joints is not None else stopped_joints)
        heading_at = np.asarray(self.env.fk(heading_joints)[0], dtype=np.float64)
        self.hold_here()
        rest_joints = self._rest_pose(back=back)
        if rest_joints is None:
            # Nowhere on record to go back to (it was touching before it was
            # moved): give way a little in the direction it is being pushed.
            _, quat = self.env._get_ee_pose()
            away = self.env.solve_ik(stopped_at + MANUAL_BACK_OFF_STEP * push, quat,
                                     start=stopped_joints, retry=False)
            rest_joints = np.asarray(away.joints, dtype=np.float64) if away.reachable else stopped_joints
        self.target_joints = rest_joints.astype(np.float32)
        rest = np.asarray(self.env.fk(rest_joints)[0], dtype=np.float64)

        self.manual_blocked = body
        self.manual_at_end = False
        self._block_point = rest
        self._block_dirs = _blocked_directions(heading_at - rest, push)
        self._block_joints = rest_joints
        turned = heading_joints - rest_joints
        most = float(np.max(np.abs(turned))) if turned.size else 0.0
        self._block_joint_sign = (
            np.where(np.abs(turned) >= _BLOCK_SHARE * most, np.sign(turned), 0.0)
            if most > 1e-4 else np.zeros_like(turned)
        )
        self._push_ticks = self._shock_ticks = self._held_ticks = 0
        self._back_off_until = self._tick + MANUAL_BACK_OFF_TIME
        self._placing = False
        self._manual_path, self._manual_dest = [], None
        self.stop_count += 1

    def _clear_block(self) -> None:
        self.manual_blocked = None
        self.manual_at_end = False
        self._block_dirs = []
        self._block_joints = None
        self._block_joint_sign = None
        self._back_off_until = None

    # ---- setting down what the gripper carries ----
    def _watch_held(self, held: Optional[str]) -> None:
        """Follow what the gripper holds: lifted clear, coming down, resting on something.

        An object counts as carried once it has been lifted clear of
        everything. When a carried object is about to meet what is under it,
        the arm stops and places it there (:meth:`_set_down`), and from then
        on reports it as resting. That ends when it is lifted again or let go.
        """
        if held is None:
            self._loose_ticks += 1
            self._last_gap = None
            if self._loose_ticks >= MANUAL_PUSH_TICKS:     # let go, not a flicker of the sensor
                self._carried = None
                self._end_rest()
            return
        self._loose_ticks = 0
        under, gap = self.env.support_below(held, reach=MANUAL_SET_DOWN_REACH)
        last, self._last_gap = self._last_gap, gap
        if self._carried != held:
            self._end_rest()
            if gap is None or gap > MANUAL_LIFT_GAP:
                self._carried = held
            return
        if self._back_off_until is not None:
            return                                         # the arm is busy placing it or backing off
        if self.manual_resting == held:
            if gap is None or gap > 2.0 * MANUAL_TOUCH_GAP:
                self._end_rest()                           # picked up again
            else:
                self.manual_resting_on = under
            return
        if gap is None:
            return
        # How fast it is coming down decides how early to stop: the arm should
        # have slowed by the time the object meets its support.
        closing = min(0.003, max(0.0, last - gap)) if last is not None else 0.0
        if gap <= MANUAL_TOUCH_GAP + MANUAL_SET_DOWN_AHEAD * closing:
            self._set_down(held, under, gap)

    def _set_down(self, held: str, under: Optional[str], gap: float) -> None:
        """Bring a carried object to rest on what is under it: stop, and close what is left of the gap."""
        placed = self._placing_pose(gap)
        if placed is None:
            return          # the fingers would reach the table first: this grip cannot set it down
        joints, height = placed
        self.hold_here()
        self.target_joints = joints
        self.manual_resting = held
        self.manual_resting_on = under
        self._rest_floor = height
        self._placing = True
        self._settles = 0
        self._back_off_until = self._tick + MANUAL_BACK_OFF_TIME

    def _settle(self) -> bool:
        """Correct where an object was set down, once the arm has come to rest.

        True if the arm has to move again.
        """
        if self.manual_resting is None or self._settles >= 2:
            return False
        _, gap = self.env.support_below(self.manual_resting, reach=MANUAL_SET_DOWN_REACH)
        if gap is None or gap > MANUAL_SETTLE_REACH or abs(gap - MANUAL_REST_GAP) <= 0.5 * MANUAL_REST_GAP:
            return False
        placed = self._placing_pose(gap)
        if placed is None:
            return False
        self.target_joints, self._rest_floor = placed
        self._settles += 1
        self._back_off_until = self._tick + MANUAL_BACK_OFF_TIME
        return True

    def _placing_pose(self, gap: float) -> Optional[Tuple[np.ndarray, float]]:
        """Joint angles and tool height that leave what is carried ``MANUAL_REST_GAP`` from its support.

        Worked out from where the arm is now and how far the object still is
        from what is under it. A hair's breadth of air is left on purpose: a
        rigid object held rigidly against a rigid support would be pressed
        with whatever force the last hundredth of a millimetre happens to
        produce, and dragged along by it when the arm moves sideways.
        """
        pos, quat = self.env._get_ee_pose()
        pos = np.asarray(pos, dtype=np.float64)
        joints = np.array(self.env._get_joint_positions(), dtype=np.float64)
        height = float(pos[2] - (float(gap) - MANUAL_REST_GAP))
        if height < self.tool_floor - MANUAL_FLOOR_GIVE:
            return None
        there = self.env.solve_ik(np.array([pos[0], pos[1], height]), quat, start=joints, retry=False)
        if not there.reachable:
            return None
        return np.asarray(there.joints, dtype=np.float32), height

    def _above_rest(self, goal: np.ndarray) -> np.ndarray:
        """As much of a joint move as keeps the tool no lower than where the carried object rests."""
        start = (np.asarray(self.target_joints, dtype=np.float64) if self.target_joints is not None
                 else np.array(self.env._get_joint_positions(), dtype=np.float64))

        def height(share: float) -> float:
            return float(self.env.fk(start + share * (goal - start))[0][2])

        # No lower than where it rests or, if the arm is already under that
        # by a hair, no lower than it is now. Both are fixed heights: a bound
        # that moved with the arm would let every request creep a little.
        low = min(float(self._rest_floor) - 1e-5, height(0.0))
        steps = 16
        for i in range(1, steps + 1):
            if height(i / steps) < low:
                ok, bad = (i - 1) / steps, i / steps
                for _ in range(8):
                    mid = 0.5 * (ok + bad)
                    ok, bad = (mid, bad) if height(mid) >= low else (ok, mid)
                return start + ok * (goal - start)
        return goal

    def _end_rest(self) -> None:
        self.manual_resting = None
        self.manual_resting_on = None
        self._rest_floor = None

    def resting_state(self) -> Tuple[Optional[str], Optional[str]]:
        """``(object, support)`` once what the gripper carries has been set down.

        ``(None, None)`` while the arm is still on its way to placing it: what
        is reported is where the object is, not where it is about to be.
        """
        if self.manual_resting is None or self._placing:
            return None, None
        return self.manual_resting, self.manual_resting_on

    def forget_manual(self) -> None:
        """Start manual driving afresh: no stop in force, nothing carried, no history."""
        self._clear_block()
        self._end_rest()
        self._carried = None
        self._last_gap = None
        self._loose_ticks = 0
        self._placing = False
        self._drop_track()
        self._held_before = None
        self._touch_floor = None
        self.manual_held_on = None
        self._free_history.clear()

    def _rest_pose(self, back: int) -> Optional[np.ndarray]:
        """Where to back off to: the joint angles ``back`` ticks before the arm last moved freely."""
        if not self._free_history:
            return None
        newest = self._free_history[-1][0]
        if self._tick - newest > self.sim_hz // 2:
            return None                    # that was somewhere else entirely
        for tick, joints in reversed(self._free_history):
            if tick <= newest - back:
                return np.asarray(joints, dtype=np.float64)
        return np.asarray(self._free_history[0][1], dtype=np.float64)

    def _control_every(self) -> int:
        """Simulator steps from one command to the next.

        An agent file is called on every step, as the runner and the
        benchmark call it, so a run watched here is the run the benchmark
        scores. Driving by hand keeps the rate it was tuned at. ``control_hz``
        is how often the autopilot thinks.
        """
        if self.mode == "agent":
            return 1
        hz = MANUAL_HZ if self.mode == "manual" else self.control_hz
        return max(1, int(round(float(self.sim_hz) / float(max(1, int(hz))))))

    def _control_due(self) -> bool:
        due = self._force_control or self.target_joints is None or (self._tick % self._control_every()) == 0
        self._force_control = False
        return due

    def _control_dt(self) -> float:
        return self._control_every() / float(self.sim_hz)

    def _compute_command(self, running: bool) -> Tuple[np.ndarray, float]:
        """Return (joint_targets, gripper) for one sim tick. gripper: 1=open, 0=closed."""
        if self.target_joints is None:
            self.target_joints = np.array(self.env._get_joint_positions(), dtype=np.float32)

        if self.mode == "manual":
            return self._manual_command(), self.gripper_cmd

        if not running:
            return self.target_joints, self.gripper_cmd

        if self.mode == "agent":
            if self._control_due() or self.agent is None:
                obs = self.env._get_obs()
                if self.agent is None:
                    if not self.agent_name:
                        raise RuntimeError("No agent selected. Pick one from the agent list.")
                    agent = load_agent_from_path(os.path.join(self.agents_dir, self.agent_name))
                    if hasattr(agent, "reset"):
                        agent.reset(obs, self.env.agent_info(self.seed))
                    self.agent = agent
                action = self.agent.act(obs)
                self.target_joints = np.array(action["joint_positions"], dtype=np.float32)
                # An agent may speak of the tool ("tool": 1 is on) or of the
                # gripper ("gripper": 1 is open), as `env.step` lets it.
                if action.get("tool") is not None:
                    self.gripper_cmd = 1.0 - min(1.0, max(0.0, float(action["tool"])))
                else:
                    self.gripper_cmd = float(action.get("gripper", 1.0))
            return self.target_joints, self.gripper_cmd

        if self.mode == "auto":
            if self.controller is None:
                self.controller = self.env.make_controller(elbow=self.elbow, wrist=self.wrist)
                if self.controller is None:
                    why = self.env.autopilot()[1] or "this task has no autopilot"
                    raise RuntimeError(f"No autopilot: {why}. Drive it by hand or run an agent.")
            if self._control_due():
                joints, g = self.controller.compute(self.env)
                self.target_joints = np.array(joints, dtype=np.float32)
                self.gripper_cmd = float(g)
            return self.target_joints, self.gripper_cmd

        # follow_cube_aim: hover above the cube, tool pointing at it
        if self._control_due():
            cube_pos, _ = self.env._get_cube_pos()
            cube = np.array(cube_pos, dtype=np.float32)
            target_pos = cube + np.array([0.0, 0.0, float(self.follow_z)], dtype=np.float32)
            q, self.prev_x = _aim_quat(target_pos, cube, self.prev_x)
            joints = self.env.ik(target_pos, q, elbow=self.elbow, wrist=self.wrist)
            self.target_joints = np.array(joints, dtype=np.float32)
        return self.target_joints, self.gripper_cmd

    def _manual_command(self) -> np.ndarray:
        if not self._control_due():
            return self.target_joints
        if self._back_off_until is not None:
            # Backing off after a protective stop comes first: goals that
            # arrive meanwhile wait until the arm is clear.
            here = np.array(self.env._get_joint_positions(), dtype=np.float32)
            # Placing something asks for more care than getting out of the way.
            near = 0.0005 if self._placing else 0.01
            arrived = float(np.max(np.abs(here - self.target_joints))) < near
            if not arrived and self._tick < self._back_off_until:
                return self.target_joints
            if self._placing and self._settle():
                return self.target_joints
            self._placing = False
            self._back_off_until = None
            if self.manual_goal is not None:
                ee_pos, ee_orn = self.env._get_ee_pose()
                self.servo.reset(ee_pos, ee_orn)
        dt = self._control_dt()
        if self._track is not None and self.manual_joints is None:
            return self._lead_handle(dt)
        if self.manual_goal is not None:
            goal_pos, goal_quat = self.manual_goal
            limit = self._landing_speed(goal_pos)
            if self._welding_run() is not None:
                # A sound weld is laid at a steady, slow pass, whatever the key or the drag asks for.
                limit = min(limit, GOOD_TRAVEL_SPEED) if limit is not None else GOOD_TRAVEL_SPEED
            pos, quat = self.servo.step(goal_pos, goal_quat, dt, limit)
            if self._manual_path and self.servo.distance_to(goal_pos) < 0.004 and self.servo.angle_to(goal_quat) < 0.05:
                self._next_leg()
            result = self.env.solve_ik(pos, quat, start=self.target_joints, retry=False)
            self.target_joints = result.joints.astype(np.float32)
        elif self.manual_joints is not None:
            delta = self.manual_joints - self.target_joints
            step = MANUAL_JOINT_SPEED * dt
            self.target_joints = (self.target_joints + np.clip(delta, -step, step)).astype(np.float32)
        return self.target_joints


def _vec(params: Dict[str, Any], key: str, n: int, required: bool = True) -> Optional[np.ndarray]:
    """Read a fixed-length numeric array parameter."""
    value = params.get(key)
    if value is None:
        if required:
            raise RPCError(-32602, f"`{key}` is required (an array of {n} numbers)")
        return None
    ok = isinstance(value, list) and len(value) == n and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in value
    )
    if not ok:
        raise RPCError(-32602, f"`{key}` must be an array of {n} finite numbers")
    return np.array(value, dtype=np.float64)


def _control_state(session: Session) -> Dict[str, Any]:
    controller = session.controller if session.mode == "auto" else None
    return {
        "enabled": session.control_enabled,
        "mode": session.mode,
        "agent": session.agent_name,
        "run_active": session.run_active,
        "phase": controller.phase if controller is not None else None,
        "phases": list(getattr(controller, "PHASES", ())) if controller is not None else [],
        # What the autopilot is doing for that goal right now ("Lifting bolt2").
        "activity": getattr(controller, "activity", None) if controller is not None else None,
    }


def _manual_state(session: Session) -> Dict[str, Any]:
    # On a move that goes over things the goal shown is where it ends, not the leg being flown.
    goal = session._manual_dest or session.manual_goal
    joints = session.manual_joints
    resting, resting_on = session.resting_state()
    return {
        "engaged": session.manual_engaged,
        "reachable": session.manual_reachable,
        "goal_position": [float(v) for v in goal[0]] if goal is not None else None,
        "goal_yaw": tool_yaw(goal[1]) if goal is not None else None,
        "joint_goal": [float(v) for v in joints] if joints is not None else None,
        "blocked": session.manual_blocked,
        # The stop is a part at the end of its travel (a button pressed home), not a collision.
        "blocked_at_end": bool(session.manual_at_end and session.manual_blocked is not None),
        "resting": resting,
        "resting_on": resting_on,
        # What a suction cup or magnet has just taken still stands on this: it goes no lower.
        "held_on": session.manual_held_on,
        # Holding the handle of a drawer or a door: which, and how far along its travel it is.
        "guided": session.manual_guided,
        # The open fingers have come down to the handle of this drawer or door: as low as they go there.
        "at_handle": session.at_handle() if session.mode == "manual" else None,
        "gripper": session.gripper_cmd,
        "tool_on": session.tool_on,
    }


USER_GROUP = "Your scenarios"
_LISTED: Dict[str, Tuple[Any, Dict[str, Any]]] = {}


def _listed(scenario: Scenario) -> Dict[str, Any]:
    """A scenario's list entry. Working one out means planning it, so it is kept until its file changes."""
    path = getattr(scenario, "path", None)
    try:
        stamp = os.path.getmtime(path) if path else None
    except OSError:
        stamp = None
    kept = _LISTED.get(scenario.key)
    if kept is None or kept[0] != stamp:
        entry = describe_scenario(scenario)
        entry.update(source="library" if path else "built-in", ok=True, problems=[])
        kept = _LISTED[scenario.key] = (stamp, entry)
    return dict(kept[1])


def scenario_list() -> Dict[str, Any]:
    """Every scenario this service can load: the bundled ones by group, then the files in the scenarios folder."""
    entries = [_listed(s) for s in all_scenarios()]
    groups: List[str] = []
    for entry in entries:
        if entry["group"] not in groups:
            groups.append(entry["group"])
    for entry in scenario_files.describe_user_scenarios():
        entry = dict(entry)
        entry.update(source="file", group=USER_GROUP)
        entries.append(entry)
    return {
        "scenarios": entries,
        "groups": groups + [USER_GROUP],
        "user_group": USER_GROUP,
        "user_dir": scenario_files.user_scenarios_dir(),
    }


def find_scenario(key: Any) -> Scenario:
    """The scenario a client asks for. Files are found by key, never by a path a client makes up."""
    text = str(key)
    if text.startswith(scenario_files.USER_PREFIX):
        name = text[len(scenario_files.USER_PREFIX):]
        if not scenario_files.safe_name(name):
            raise RPCError(-32602, f"'{text}' is not a scenario in the scenarios folder")
    elif "/" in text or "\\" in text or text.endswith(".json"):
        raise RPCError(-32602, "Scenarios are loaded by key, not by path. Put the file in "
                               f"{scenario_files.user_scenarios_dir()} and ask for my/<name>.")
    try:
        return make_scenario(text)
    except SpecError as exc:
        raise RPCError(-32010, f"The scenario file for '{text}' has problems.", _problems(exc))


def _outline(data: Any) -> List[Dict[str, Any]]:
    """Where each object of a scenario is written: ``[{"name": "nut", "type": "hex_nut", "path": "objects[2]"}]``.

    An entry that makes several objects (``count``) is listed once for each. Empty for a scenario
    that does not load.
    """
    from . import spec as spec_lib
    parsed, _problems_found = spec_lib.validate(data)
    if parsed is None:
        return []
    return [{"name": o.name, "type": o.type, "path": o.path} for o in parsed.objects]


def _problems(exc: SpecError) -> Dict[str, Any]:
    return {"problems": [q.to_dict() for q in exc.problems], "source": exc.source}


_LOOPBACK = ("localhost", "127.0.0.1", "::1", "[::1]")


def origin_allowed(origin: Optional[str], host: Optional[str], extra: Tuple[str, ...] = ()) -> bool:
    """May a page from ``origin`` talk to this service?

    Programs (agents, tests, scripts) send no Origin and are let in. A web
    page is let in when it was served from this computer, which is where
    Studio runs; a page from any other site that tries to reach the simulator
    behind the user's back is turned away. With ``--host`` set to an address
    on the network, a page served from that same address is let in too, and
    ``--allow-origin`` adds others.
    """
    if not origin or "*" in extra or origin in extra:
        return True
    try:
        from urllib.parse import urlsplit
        name = (urlsplit(origin).hostname or "").lower()
    except ValueError:
        return False
    if name in _LOOPBACK or name.startswith("127."):
        return True
    host = (host or "").strip().lower()
    served = host[1:].split("]", 1)[0] if host.startswith("[") else host.rsplit(":", 1)[0]
    # The same address for the page and the service, and a number, not a name:
    # a name could be pointed at this computer by somebody else.
    return bool(name) and name == served and _is_ip(name)


def _is_ip(name: str) -> bool:
    import ipaddress
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


async def handle_client(ws: WebSocketServerProtocol, gui: bool, agents_dir: str = DEFAULT_AGENTS_DIR,
                        speed: float = 1.0, allow_origins: Tuple[str, ...] = ()):
    headers = getattr(ws, "request_headers", None) or {}
    origin = headers.get("Origin")
    if not origin_allowed(origin, headers.get("Host"), allow_origins):
        # A web page on some other site. Nothing is simulated for it.
        print(f"[robotsim] refused a connection from {origin} (see --allow-origin)")
        await ws.close(code=1008, reason="This origin may not use the simulator")
        return

    session = Session(gui=gui, agents_dir=agents_dir, speed=speed)
    await session.start()

    async def reply(msg_id: Any, result: Any) -> None:
        await ws.send(json.dumps(make_result(msg_id, result)))

    try:
        async for raw in ws:
            msg_id: Any = None
            try:
                rpc = parse_rpc(raw)
                msg_id = rpc.get("id", None)
                method = rpc["method"]
                params: Dict[str, Any] = rpc.get("params") or {}

                if method == "sim.hello":
                    await reply(msg_id, {
                        "protocol_version": PROTOCOL_VERSION,
                        "engine": "pybullet",
                        "capabilities": {
                            "reset": True,
                            "robots_list": True,
                            "scenarios_list": True,
                            "state_get": True,
                            "target_set": True,
                            "target_pose": True,
                            "control_set": True,
                            "control_step_once": True,
                            "robot_info": True,
                            "ik": True,
                            "gripper": True,
                            "camera": True,
                            "camera_views": list(RobotEnv.CAMERA_VIEWS),
                            "scene": True,
                            "agents": True,
                            "tool": True,
                            "heads": list(HEAD_TYPES),
                            "welds": True,
                            "catalog": True,
                            "scenario_files": True,
                            "builder": True,
                            "modes": list(MODES),
                            "mode_aliases": dict(MODE_ALIASES),
                            "scenarios": [s.key for s in all_scenarios()],
                        },
                    })

                elif method == "sim.robots.list":
                    await reply(msg_id, {"robots": list_robot_specs()})

                elif method == "sim.agents.list":
                    await reply(msg_id, {
                        "agents": list_agent_files(session.agents_dir),
                        "agents_dir": session.agents_dir,
                    })

                elif method == "sim.scenarios.list":
                    await reply(msg_id, scenario_list())

                elif method == "sim.scenario.validate":
                    # Check a scenario without loading it: {"scenario": {...}} or {"key": "my/name"}.
                    from . import sdk
                    if params.get("scenario") is not None:
                        subject: Any = params["scenario"]
                        if not isinstance(subject, dict):
                            raise RPCError(-32602, "`scenario` must be a scenario object")
                    elif isinstance(params.get("key"), str):
                        try:
                            subject = find_scenario(params["key"]).spec.source      # type: ignore[attr-defined]
                        except AttributeError:
                            raise RPCError(-32602, f"'{params['key']}' is not a scenario file")
                        except RPCError as exc:
                            if exc.code != -32010:
                                raise
                            await reply(msg_id, {"ok": False, "errors": [
                                q for q in exc.data["problems"] if q["level"] == "error"], "warnings": []})
                            continue
                    else:
                        raise RPCError(-32602, "pass `scenario` (an object) or `key`")
                    await reply(msg_id, sdk.validate(subject))

                elif method == "sim.catalog.get":
                    # What scenarios are made of: object types, heads, materials, goals.
                    from . import sdk
                    name = params.get("name")
                    if name:
                        await reply(msg_id, sdk.describe(str(name)))
                    else:
                        found = sdk.catalog()
                        if params.get("full"):
                            # Every type with its settings, for a parts panel.
                            found["types"] = sdk.parts()
                        await reply(msg_id, found)

                elif method == "sim.catalog.sizes":
                    # The sizes a sized part comes in, for each of its settings that takes one.
                    from . import sdk
                    try:
                        await reply(msg_id, {"type": str(params.get("type")), "sizes": sdk.sizes_of(str(params.get("type")))})
                    except KeyError:
                        raise RPCError(-32602, f"There is no object type called '{params.get('type')}'")

                elif method == "sim.scenario.read":
                    # The JSON of a scenario, to edit it: {"key": "my/name"} or a bundled key.
                    from . import sdk
                    key = params.get("key")
                    if not isinstance(key, str) or not key:
                        raise RPCError(-32602, "pass `key`")
                    # By key only, as everywhere: never a path a client makes up.
                    plain = key[len(scenario_files.USER_PREFIX):] if key.startswith(scenario_files.USER_PREFIX) else key
                    if not scenario_files.safe_name(plain):
                        raise RPCError(-32602, f"'{key}' is not a scenario key")
                    try:
                        data = sdk.load(key)
                    except FileNotFoundError as exc:
                        raise RPCError(-32011, str(exc))
                    except ValueError as exc:
                        raise RPCError(-32010, f"The file of '{key}' is not JSON: {exc}")
                    own = key.startswith(scenario_files.USER_PREFIX)
                    found = sdk.validate(data)
                    await reply(msg_id, {"key": key, "scenario": data, "editable": own,
                                         "file": sdk.find(key) if own else None,
                                         "outline": _outline(data),
                                         "errors": found["errors"], "warnings": found["warnings"]})

                elif method == "sim.scenario.write":
                    # Save a scenario to the scenarios folder as <name>.json. It is checked first, and a
                    # scenario with errors is not written: the reply says what is wrong and where.
                    from . import sdk
                    data = params.get("scenario")
                    name = params.get("name")
                    if not isinstance(data, dict):
                        raise RPCError(-32602, "`scenario` must be a scenario object")
                    if not isinstance(name, str) or not sdk._NAME.match(name):
                        raise RPCError(-32602, "`name` is the file's name: lower-case letters, digits, _ and -, "
                                               "such as sort_bolts")
                    try:
                        saved = sdk.save(data, name, overwrite=bool(params.get("overwrite", True)))
                    except SpecError as exc:
                        problems = [q.to_dict() for q in exc.problems]
                        await reply(msg_id, {"ok": False,
                                             "errors": [q for q in problems if q["level"] == "error"],
                                             "warnings": [q for q in problems if q["level"] != "error"]})
                        continue
                    except FileExistsError:
                        raise RPCError(-32012, f"There is already a scenario called '{name}' in the scenarios folder")
                    except (OSError, ValueError) as exc:
                        raise RPCError(-32013, f"The scenario could not be saved: {exc}")
                    await reply(msg_id, {"ok": True, "key": saved["key"], "file": saved["file"], "errors": [],
                                         "warnings": saved["warnings"], "outline": _outline(data)})

                elif method == "sim.scenario.check":
                    # Build a scenario in a simulator of its own and say what physics does with it:
                    # what falls or tips, what is out of reach, what the head cannot hold, and whether
                    # the autopilot has a plan. {"scenario": {...}} or {"key": "my/name"}.
                    from . import sdk
                    subject = params.get("scenario") if params.get("scenario") is not None else params.get("key")
                    if not isinstance(subject, (dict, str)) or not subject:
                        raise RPCError(-32602, "pass `scenario` (an object) or `key`")
                    arm = params.get("robot_key")
                    await reply(msg_id, sdk.check(subject, arm=str(arm) if arm else None,
                                                  seed=int(params.get("seed", 0))))

                elif method == "sim.reset":
                    seed = int(params.get("seed", 0))
                    robot_key = params.get("robot_key", None)
                    scenario: Any = params.get("scenario", None)
                    inline = params.get("spec", None)
                    head: Any = params["head"] if "head" in params else KEEP

                    if inline is not None:
                        # A scenario sent as data, without a file.
                        try:
                            scenario = scenario_files.from_data(inline, key="inline")
                        except SpecError as exc:
                            raise RPCError(-32010, "The scenario has problems.", _problems(exc))
                    elif isinstance(scenario, str) and scenario:
                        find_scenario(scenario)     # raises if it is unknown or its file is broken
                    else:
                        scenario = None
                    if isinstance(robot_key, str) and robot_key:
                        get_robot_spec(robot_key)
                    else:
                        robot_key = None
                    if head is not KEEP and head:
                        make_head(str(head))        # raises KeyError for a head that does not exist

                    async with session.lock:
                        try:
                            obs = session.reset(seed=seed, robot_key=robot_key, scenario=scenario, head=head)
                        except SpecError as exc:
                            raise RPCError(-32010, "The scenario file has problems.", _problems(exc))
                    await reply(msg_id, {"obs": obs, "info": session.reset_info()})

                elif method == "sim.robot.info":
                    session.require_ready()
                    env = session.env
                    spec = get_robot_spec(env.config.robot_key)
                    async with session.lock:
                        facts = env.robot_info()
                        payload = env.payload()
                        can_fly, why_not = session.autopilot()
                    task = _listed(env.scenario) if env.scenario.key != "inline" else {
                        **describe_scenario(env.scenario), "source": "inline", "ok": True, "problems": []}
                    surface = getattr(env.scenario, "table_material", None)
                    await reply(msg_id, {
                        "robot_key": spec.key,
                        "robot_name": spec.display_name,
                        "dof": len(env.joint_indices),
                        "joint_names": list(env.chain.joint_names),
                        "joint_lower": list(env.joint_lower),
                        "joint_upper": list(env.joint_upper),
                        "joints": facts["joints"],
                        "home_joint_positions": [float(v) for v in env.home_joints],
                        "ee_link_name": env.config.ee_link_name,
                        "gripper_max_opening": env.gripper_max_opening,
                        "table_top": TABLE_TOP,
                        # The lowest the tool centre point may go with this head (m, in the world).
                        "tool_floor": session.tool_floor,
                        "head": facts["head"],
                        "head_override": env.config.head,
                        "heads": [{"type": key, "title": cls.title, "summary": cls.summary}
                                  for key, cls in HEAD_TYPES.items()],
                        "payload": payload,
                        "scenario": scenario_key(env.config.scenario),
                        "task": task,
                        "uses_gripper": bool(env.head.switch),
                        "has_autopilot": can_fly,
                        "autopilot_note": why_not,
                        "gravity": [float(v) for v in env.gravity],
                        "table_material": surface,
                    })

                elif method == "sim.state.get":
                    if session.last_state is None:
                        raise RPCError(-32002, "No state yet. Call sim.reset first.")
                    # Looked at before the folder is: an edit to the loaded file is an edit to the folder too.
                    changed = session.file_changed()
                    state = {
                        **session.last_state,
                        "control": _control_state(session),
                        "manual": _manual_state(session),
                        "result": session.result,
                        # What is loaded: seed, robot_key, scenario, head, head_override.
                        "session": session.reset_info(),
                        "scene_version": session.scene_version,
                        # Bumped whenever a weld bead is laid or a seam fuses: fetch sim.welds.get again.
                        "welds_version": session.env.welds.version if session.env.welds.seams else None,
                        # Changes when a file in the scenarios folder is added, edited or removed.
                        "scenarios_version": scenario_files.user_scenarios_stamp(),
                        # The loaded scenario's file has been edited: a reset loads it.
                        "scenario_changed": changed,
                    }
                    if session.last_error:
                        state["info"] = {**state.get("info", {}), "error": session.last_error}
                    if params.get("poses"):
                        session.require_ready()
                        async with session.lock:
                            state["poses"] = session.env.link_poses()
                    await reply(msg_id, state)

                elif method == "sim.scene.get":
                    session.require_ready()
                    async with session.lock:
                        scene = session.env.describe_scene()
                    scene["scene_version"] = session.scene_version
                    await reply(msg_id, scene)

                elif method == "sim.welds.get":
                    session.require_ready()
                    async with session.lock:
                        welds = session.env.welds.describe(session.env, cells=True)
                    await reply(msg_id, welds)

                elif method == "sim.approach.get":
                    # Where the mounted head takes hold of a thing from above: its handle, not its middle.
                    session.require_ready()
                    name = params.get("name")
                    if not isinstance(name, str) or not name:
                        raise RPCError(-32602, "`name` must be the name of something in the scene")
                    async with session.lock:
                        if name not in session.env.objects:
                            raise RPCError(-32602, f"There is nothing called '{name}' in this scene.")
                        if session.manual_goal is not None:
                            hand = tool_yaw(session.manual_goal[1])
                        else:
                            hand = tool_yaw(session.env._get_ee_pose()[1])
                        result = approach(session.env, name, float(hand))
                    await reply(msg_id, result)

                elif method == "sim.target.above":
                    # Manual mode: go and hover over the place where the head takes hold of a thing.
                    session.require_ready()
                    name = params.get("name")
                    if not isinstance(name, str) or not name:
                        raise RPCError(-32602, "`name` must be the name of something in the scene")
                    async with session.lock:
                        if session.mode != "manual":
                            raise RPCError(-32003, "sim.target.above needs manual mode: "
                                                   "call sim.control.set {\"mode\": \"manual\"} first")
                        if name not in session.env.objects:
                            raise RPCError(-32602, f"There is nothing called '{name}' in this scene.")
                        result = session.go_above(name)
                    await reply(msg_id, result)

                elif method == "sim.camera.get":
                    session.require_ready()
                    view = params.get("view", "overview")
                    width = int(params.get("width", 320))
                    height = int(params.get("height", 240))
                    if view not in RobotEnv.CAMERA_VIEWS:
                        raise RPCError(-32602, "`view` must be one of: " + ", ".join(RobotEnv.CAMERA_VIEWS))
                    if not (16 <= width <= 1280 and 16 <= height <= 1280):
                        raise RPCError(-32602, "`width` and `height` must be between 16 and 1280")
                    async with session.lock:
                        rgb = session.env.render_camera(view=view, width=width, height=height)
                    png = encode_png(rgb)
                    await reply(msg_id, {
                        "view": view,
                        "width": width,
                        "height": height,
                        "png_base64": base64.b64encode(png).decode("ascii"),
                    })

                elif method == "sim.target.set":
                    # Manual mode: move the arm joint by joint to these angles.
                    session.require_ready()
                    joints = _vec(params, "joint_positions", len(session.env.joint_indices))
                    async with session.lock:
                        if session.mode != "manual":
                            raise RPCError(-32003, "sim.target.set needs manual mode: "
                                                   "call sim.control.set {\"mode\": \"manual\"} first")
                        result = session.set_manual_joints(joints)
                    await reply(msg_id, result)

                elif method == "sim.target.pose":
                    # Manual mode: send the tool to a pose in a straight line.
                    session.require_ready()
                    position = _vec(params, "position", 3)
                    orientation = _vec(params, "orientation", 4, required=False)
                    yaw = params.get("yaw", None)
                    jog = bool(params.get("jog", False))
                    if orientation is not None and float(np.linalg.norm(orientation)) < 1e-6:
                        raise RPCError(-32602, "`orientation` must be a non-zero quaternion (x, y, z, w)")
                    if yaw is not None and not (isinstance(yaw, (int, float)) and np.isfinite(yaw)):
                        raise RPCError(-32602, "`yaw` must be a number (radians)")
                    async with session.lock:
                        if session.mode != "manual":
                            raise RPCError(-32003, "sim.target.pose needs manual mode: "
                                                   "call sim.control.set {\"mode\": \"manual\"} first")
                        if orientation is not None:
                            quat = orientation
                        elif yaw is not None:
                            quat = top_down_quat(float(yaw)).astype(np.float64)
                        elif session.manual_goal is not None:
                            quat = session.manual_goal[1]
                        else:
                            # Default: pointing straight down, fingers as they are now.
                            _, ee_orn = session.env._get_ee_pose()
                            quat = top_down_quat(tool_yaw(ee_orn)).astype(np.float64)
                        result = session.set_manual_pose(position, quat, jog=jog)
                    await reply(msg_id, result)

                elif method == "sim.control.set":
                    enabled = params.get("enabled", None)
                    mode = params.get("mode", None)
                    control_hz = params.get("control_hz", None)
                    follow_z = params.get("follow_z", None)
                    elbow = params.get("elbow", None)
                    wrist = params.get("wrist", None)
                    agent_name = params.get("agent", None)

                    if agent_name is not None:
                        # Only files listed by sim.agents.list may run: no paths.
                        if agent_name not in list_agent_files(session.agents_dir):
                            raise RPCError(-32602, f"Unknown agent '{agent_name}'. See sim.agents.list.")
                    if mode is not None:
                        mode = MODE_ALIASES.get(mode, mode)
                        if mode not in MODES:
                            raise RPCError(-32602, "`mode` must be one of: " + ", ".join(MODES))
                    if elbow is not None and elbow not in ("auto", "down", "up"):
                        raise RPCError(-32602, "`elbow` must be auto|down|up")
                    if wrist is not None and wrist not in ("auto", "normal", "flip"):
                        raise RPCError(-32602, "`wrist` must be auto|normal|flip")
                    if control_hz is not None and not (
                        isinstance(control_hz, (int, float)) and 1 <= control_hz <= session.sim_hz
                    ):
                        raise RPCError(-32602, f"`control_hz` must be between 1 and {session.sim_hz}")

                    async with session.lock:
                        if mode is not None and mode != session.mode:
                            # A different controller means a different run.
                            session.mode = mode
                            session.control_enabled = False
                            session.end_run()
                            if getattr(session.env, "robot_id", None) is not None:
                                session.hold_here()
                            session.forget_manual()

                        if agent_name is not None and agent_name != session.agent_name:
                            session.agent_name = agent_name
                            session.end_run()

                        if control_hz is not None:
                            session.control_hz = int(control_hz)
                        if follow_z is not None:
                            session.follow_z = float(follow_z)
                        if elbow is not None:
                            session.elbow = elbow
                        if wrist is not None:
                            session.wrist = wrist

                        if enabled is not None and session.mode != "manual":
                            session.require_ready()
                            if bool(enabled) and not session.control_enabled:
                                # Resume a paused run, or begin a fresh one.
                                if not session.run_active:
                                    session.start_run()
                                session.control_enabled = True
                            elif not bool(enabled) and session.control_enabled:
                                session.control_enabled = False
                                session.target_joints = np.array(
                                    session.env._get_joint_positions(), dtype=np.float32)

                    await reply(msg_id, {"ok": True, "control": _control_state(session)})

                elif method == "sim.control.step_once":
                    session.require_ready()
                    async with session.lock:
                        if session.mode != "manual":
                            if not session.run_active:
                                session.start_run()
                            session._force_control = True
                            session.apply_once = True
                    await reply(msg_id, {"ok": True})

                elif method == "sim.gripper.set":
                    session.require_ready()
                    is_open = params.get("open", None)
                    opening = params.get("opening", None)
                    if opening is not None:
                        if not (isinstance(opening, (int, float)) and not isinstance(opening, bool)
                                and 0.0 <= opening <= 1.0):
                            raise RPCError(-32602, "`opening` must be a number from 0 (closed) to 1 (open)")
                        command = float(opening)
                    elif isinstance(is_open, bool):
                        command = 1.0 if is_open else 0.0
                    else:
                        raise RPCError(-32602, "pass `open` (true/false) or `opening` (0 to 1)")
                    async with session.lock:
                        session.gripper_cmd = command
                        if session.mode == "manual":
                            session.manual_engaged = True
                    # The sim loop applies it on the next tick; the fingers then
                    # close until they meet something. obs.grasped tells whether
                    # they actually hold an object.
                    await reply(msg_id, {"ok": True, "open": command >= 0.5, "opening": command})

                elif method == "sim.tool.set":
                    # The head's one switch, whatever is mounted: close the gripper,
                    # draw a vacuum, power the magnet, strike the arc.
                    session.require_ready()
                    on = params.get("on", None)
                    if not isinstance(on, bool):
                        raise RPCError(-32602, "pass `on` (true or false)")
                    head = session.env.head
                    async with session.lock:
                        if head.switch:
                            session.gripper_cmd = 0.0 if on else 1.0
                            if session.mode == "manual":
                                session.manual_engaged = True
                    # obs.tool says what the head then actually does: a seal, a hold, an arc.
                    await reply(msg_id, {"ok": True, "on": session.tool_on if head.switch else False,
                                         "switch": bool(head.switch), "head": head.key})

                elif method == "sim.ik":
                    session.require_ready()
                    pos = _vec(params, "target_pos", 3)
                    elbow = params.get("elbow", "auto")
                    wrist = params.get("wrist", "auto")
                    aim_at = _vec(params, "aim_at", 3, required=False)
                    target_orn = _vec(params, "target_orn", 4, required=False)
                    yaw = params.get("yaw", None)

                    async with session.lock:
                        if aim_at is not None:
                            q, session.prev_x = _aim_quat(pos, aim_at, session.prev_x)
                            orn: Optional[np.ndarray] = np.asarray(q, dtype=np.float64)
                        elif target_orn is not None:
                            orn = target_orn
                        elif isinstance(yaw, (int, float)):
                            orn = top_down_quat(float(yaw)).astype(np.float64)
                        else:
                            orn = None      # keep the tool's current orientation
                        result = session.env.solve_ik(pos, orn, elbow=elbow, wrist=wrist)
                    await reply(msg_id, {
                        "joint_positions": result.joints,
                        "reachable": bool(result.reachable),
                        "position_error": float(result.position_error),
                        "orientation_error": float(result.orientation_error),
                    })

                elif method == "sim.close":
                    session.close()
                    await reply(msg_id, {"ok": True})
                    break

                else:
                    await ws.send(json.dumps(make_error(msg_id, -32601, f"Method not found: {method}")))

            except RPCError as e:
                await ws.send(json.dumps(make_error(msg_id, e.code, e.message, e.data)))
            except KeyError as e:
                await ws.send(json.dumps(make_error(msg_id, -32602, str(e).strip("'\""))))
            except Exception as e:
                await ws.send(json.dumps(make_error(msg_id, -32000, f"Server error: {e}")))

    except websockets.exceptions.ConnectionClosed:
        pass  # the client went away without a closing handshake (tab closed)
    finally:
        session.close()


async def main_async(host: str, port: int, gui: bool, agents_dir: str = DEFAULT_AGENTS_DIR,
                     speed: float = 1.0, allow_origins: Tuple[str, ...] = ()):
    async with websockets.serve(
        lambda ws: handle_client(ws, gui=gui, agents_dir=agents_dir, speed=speed, allow_origins=allow_origins),
        host,
        port,
        max_size=10 * 1024 * 1024,
        ping_interval=20,
        ping_timeout=20,
    ):
        print(f"[robotsim] daemon listening on ws://{host}:{port} (gui={gui})")
        print(f"[robotsim] agents dir: {agents_dir}")
        print(f"[robotsim] your scenarios: {scenario_files.user_scenarios_dir()}")
        print("[robotsim] open the Studio UI to connect (see README)")
        await asyncio.Future()


def main():
    ap = argparse.ArgumentParser(description="RobotSim local daemon (WebSocket)")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--gui", action="store_true", help="Run with PyBullet GUI.")
    ap.add_argument("--agents-dir", type=str, default=DEFAULT_AGENTS_DIR,
                    help="Folder of agent files the Studio UI may run (default: examples/agents)")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="Simulation speed relative to real time (default 1.0)")
    ap.add_argument("--allow-origin", action="append", default=[], metavar="ORIGIN",
                    help="Let a web page from this origin connect, e.g. http://192.168.1.20:5173. "
                         "Pages served from this computer always may. Repeat for more; * lets any page in.")
    args = ap.parse_args()

    try:
        asyncio.run(main_async(args.host, args.port, gui=args.gui,
                               agents_dir=os.path.abspath(args.agents_dir), speed=args.speed,
                               allow_origins=tuple(args.allow_origin)))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
