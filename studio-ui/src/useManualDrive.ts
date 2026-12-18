// Driving the tool by hand: turns handle drags, held keys and a controller's
// sticks into pose goals for the daemon (sim.target.pose), and keeps the
// handle honest about what the arm can actually reach.

import { useCallback, useEffect, useRef, useState } from "react";
import type { RefObject } from "react";
import { errorText, isTyping } from "./format";
import type { SimClient } from "./simClient";
import type { ManualState, PoseReply } from "./types";
import type { DragPhase, GizmoPose, SceneRenderer } from "./viewport/SceneRenderer";

/** Why the last request was cut short: beyond the arm's reach, or already as low as it goes. */
export type ManualLimit = "reach" | "floor" | null;

/** Analog jog input, each from -1 to 1: what a controller's sticks ask for this frame. */
export type JogInput = {
  /** Away from the camera (+) or toward it. */
  away: number;
  /** To the right (+) or the left. */
  across: number;
  /** Up (+) or down. */
  lift: number;
  /** Counter-clockwise seen from above (+) or clockwise. */
  turn: number;
  /** Move at a fifth of the speed. */
  fine: boolean;
};

export const NO_JOG: JogInput = { away: 0, across: 0, lift: 0, turn: 0, fine: false };

const SLIDE = 0.22; // m/s over the table
const LIFT = 0.16; // m/s up and down
const TURN = 1.4; // rad/s
const FINE = 0.2; // with Shift held

/** Physical keys, so the layout is the same on any keyboard. */
const JOG_KEYS: Record<string, string> = {
  KeyW: "away",
  ArrowUp: "away",
  KeyS: "near",
  ArrowDown: "near",
  KeyA: "left",
  ArrowLeft: "left",
  KeyD: "right",
  ArrowRight: "right",
  KeyE: "up",
  KeyQ: "down",
  KeyZ: "turnLeft",
  KeyC: "turnRight",
};

type Options = {
  client: SimClient;
  renderer: RefObject<SceneRenderer | null>;
  /** Manual mode is on and there is a robot to drive. */
  active: boolean;
  /** Lowest and highest the tool centre point may go (metres). */
  floor: number;
  ceiling: number;
  /** What a controller's sticks ask for, read every frame. */
  analog?: RefObject<JogInput>;
  /** A jog key went down: the keyboard is what is being driven with. */
  onKeys?: () => void;
  onError: (text: string) => void;
};

export function useManualDrive({ client, renderer, active, floor, ceiling, analog, onKeys, onError }: Options) {
  const [limit, setLimit] = useState<ManualLimit>(null);

  const goal = useRef<GizmoPose | null>(null);
  const inFlight = useRef(false);
  const queued = useRef<{ pose: GizmoPose; jog: boolean } | null>(null);
  const pressed = useRef(new Set<string>());
  const steering = useRef(false);
  const fine = useRef(false);
  const atFloor = useRef(false);
  const limitTimer = useRef(0);

  const flag = useCallback((kind: ManualLimit) => {
    window.clearTimeout(limitTimer.current);
    setLimit(kind);
    // A limit is news for a moment, not a standing state.
    if (kind) limitTimer.current = window.setTimeout(() => setLimit(null), 1400);
  }, []);

  /**
   * Ask for a pose. `jog` says the request comes from a held key or a stick:
   * the simulator then keeps the goal within a moment's travel of the tool,
   * so letting go stops it there.
   */
  const send = useCallback(
    (pose: GizmoPose, jog: boolean) => {
      queued.current = { pose, jog }; // only the newest request matters
      if (inFlight.current) return;
      inFlight.current = true;
      void (async () => {
        while (queued.current) {
          const next = queued.current;
          queued.current = null;
          try {
            const reply = await client.call<PoseReply>("sim.target.pose", {
              position: [next.pose.x, next.pose.y, next.pose.z],
              yaw: next.pose.yaw,
              jog: next.jog,
            });
            const r = renderer.current;
            const [x, y, z] = reply.position;
            if (reply.adjusted || reply.guided) {
              // The simulator moved the request on purpose (onto a handle's path, or to
              // within a moment's travel): follow it, there is nothing to warn about.
              // A request may have been queued while this one was on its way.
              const waiting = queued.current as { pose: GizmoPose; jog: boolean } | null;
              if (goal.current && r && !r.manualDragging && (next.jog || !waiting)) {
                goal.current = { x, y, z, yaw: reply.yaw };
                r.setManualGoal(goal.current);
                // A step worked out from the goal that had run ahead is stale: the next frame makes a new one.
                if (waiting?.jog) queued.current = null;
              }
              flag(reply.reachable ? (atFloor.current ? "floor" : null) : "reach");
              continue;
            }
            if (reply.reachable && !reply.clamped) {
              flag(atFloor.current ? "floor" : null);
              continue;
            }
            // Held back by what the arm carries resting on something, or by what it is stopped
            // against: the simulator reports both as they are, and neither is a matter of reach.
            const told = reply.reachable && (reply.limit === "resting" || reply.limit === "blocked");
            flag(told ? null : reply.reachable && reply.limit === "floor" ? "floor" : "reach");
            // Keys push the goal along; do not let it run off past what the arm can do.
            if (goal.current && r && !r.manualDragging) {
              goal.current = { x, y, z, yaw: reply.reachable ? goal.current.yaw : reply.yaw };
              r.setManualGoal(goal.current);
            }
          } catch (e) {
            onError(errorText(e));
          }
        }
        inFlight.current = false;
      })();
    },
    [client, renderer, flag, onError],
  );

  /** Send the tool to a pose. */
  const moveTo = useCallback(
    (pose: GizmoPose) => {
      atFloor.current = false;
      goal.current = pose;
      renderer.current?.setManualGoal(pose);
      send(pose, false);
    },
    [renderer, send],
  );

  /**
   * The simulator has been given a move of its own (up, over the things on the
   * table, and down): show where it ends, without asking for a pose here.
   */
  const adopt = useCallback(
    (reply: PoseReply) => {
      const [x, y, z] = reply.position;
      atFloor.current = false;
      queued.current = null;
      goal.current = { x, y, z, yaw: reply.yaw };
      renderer.current?.setManualGoal(goal.current);
      const told = reply.reachable && (reply.limit === "resting" || reply.limit === "blocked" || reply.limit === "floor");
      flag((reply.reachable && !reply.clamped) || told ? null : "reach");
    },
    [renderer, flag],
  );

  /** Forget the goal: the handle rides on the tool again. */
  const release = useCallback(() => {
    goal.current = null;
    queued.current = null;
    renderer.current?.setManualGoal(null);
    flag(null);
  }, [renderer, flag]);

  /** Follow the daemon's idea of the goal whenever the user is not the one moving it. */
  const sync = useCallback(
    (manual: ManualState | undefined) => {
      const r = renderer.current;
      if (!r || r.manualDragging || pressed.current.size > 0 || steering.current || inFlight.current || queued.current) return;
      const p = manual?.goal_position;
      goal.current = p ? { x: p[0], y: p[1], z: p[2], yaw: manual?.goal_yaw ?? 0 } : null;
      r.setManualGoal(goal.current);
    },
    [renderer],
  );

  /** Wire a renderer's handle to the daemon. Call when the renderer comes up. */
  const bind = useCallback(
    (r: SceneRenderer | null) => {
      if (!r) return;
      let moved = false;
      r.onManualGoal = (pose: GizmoPose, phase: DragPhase) => {
        if (phase === "start") {
          moved = false;
          return;
        }
        if (phase === "move") {
          moved = true;
          atFloor.current = false;
          goal.current = pose;
          send(pose, false);
          return;
        }
        // Dropped: leave the handle where it was put while the tool catches up.
        if (moved) r.setManualGoal(goal.current ?? pose);
      };
    },
    [send],
  );

  // Held keys and deflected sticks move the goal a little every frame.
  useEffect(() => {
    if (!active) return;
    const keys = pressed.current;

    const onDown = (e: KeyboardEvent) => {
      fine.current = e.shiftKey;
      const key = JOG_KEYS[e.code];
      if (!key || isTyping(e.target) || e.metaKey || e.ctrlKey || e.altKey) return;
      e.preventDefault();
      // A button clicked a moment ago should not keep the keyboard's attention.
      if (document.activeElement instanceof HTMLButtonElement) document.activeElement.blur();
      if (!e.repeat) onKeys?.();
      keys.add(key);
    };
    const onUp = (e: KeyboardEvent) => {
      fine.current = e.shiftKey;
      const key = JOG_KEYS[e.code];
      if (key) keys.delete(key);
    };
    const onBlur = () => keys.clear();

    let raf = 0;
    let last = performance.now();
    const axis = (plus: string, minus: string) => (keys.has(plus) ? 1 : 0) - (keys.has(minus) ? 1 : 0);
    const unit = (v: number) => Math.max(-1, Math.min(1, v));

    const frame = (now: number) => {
      raf = requestAnimationFrame(frame);
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      const r = renderer.current;
      const stick = analog?.current ?? NO_JOG;
      const sticks = stick.away !== 0 || stick.across !== 0 || stick.lift !== 0 || stick.turn !== 0;
      steering.current = sticks;
      if ((keys.size === 0 && !sticks) || !r || r.manualDragging) return;

      const from = goal.current ?? r.manualPose;
      const scale = fine.current || stick.fine ? FINE : 1;
      let away = axis("away", "near") + stick.away;
      let across = axis("right", "left") + stick.across;
      const push = Math.hypot(away, across);
      if (push > 1) {
        away /= push;
        across /= push;
      }
      const { forward, right } = r.jogBasis();
      const step = SLIDE * scale * dt;
      const wanted = from.z + unit(axis("up", "down") + stick.lift) * LIFT * scale * dt;
      const next: GizmoPose = {
        x: from.x + (forward[0] * away + right[0] * across) * step,
        y: from.y + (forward[1] * away + right[1] * across) * step,
        z: Math.min(ceiling, Math.max(floor, wanted)),
        yaw: from.yaw + unit(axis("turnLeft", "turnRight") + stick.turn) * TURN * scale * dt,
      };
      atFloor.current = wanted < floor;
      goal.current = next;
      r.setManualGoal(next);
      send(next, true);
    };

    window.addEventListener("keydown", onDown);
    window.addEventListener("keyup", onUp);
    window.addEventListener("blur", onBlur);
    raf = requestAnimationFrame(frame);
    return () => {
      window.removeEventListener("keydown", onDown);
      window.removeEventListener("keyup", onUp);
      window.removeEventListener("blur", onBlur);
      cancelAnimationFrame(raf);
      keys.clear();
      steering.current = false;
    };
  }, [active, renderer, floor, ceiling, analog, onKeys, send]);

  useEffect(() => () => window.clearTimeout(limitTimer.current), []);

  return { limit, moveTo, adopt, release, sync, bind };
}
