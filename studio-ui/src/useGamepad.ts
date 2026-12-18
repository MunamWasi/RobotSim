// A game controller as a way to drive the arm: an Xbox, PlayStation or
// Switch pad, or anything else the browser reports with the standard layout.
//
// The sticks are read every frame into a JogInput that manual control mixes
// with the keyboard. Button presses come out as actions. Nothing here knows
// about the simulator.

import { useCallback, useEffect, useRef, useState } from "react";
import type { JogInput } from "./useManualDrive";

export type PadKind = "xbox" | "playstation" | "nintendo";

/** What a button press asks for. */
export type PadAction = "primary" | "home" | "above" | "next" | "reset";

export type PadInfo = {
  /** The controller's own name, without the browser's bookkeeping. */
  name: string;
  kind: PadKind;
  /** It can be made to buzz. */
  rumble: boolean;
};

export type Rumble = "tap" | "stop" | "done";

/** What is printed on the buttons this build uses, per family of controller. */
export const PAD_LABELS: Record<PadKind, Record<PadAction | "fine", string>> = {
  xbox: { primary: "A", home: "B", above: "X", next: "Y", fine: "LB", reset: "Menu" },
  playstation: { primary: "✕", home: "○", above: "□", next: "△", fine: "L1", reset: "Options" },
  nintendo: { primary: "B", home: "A", above: "Y", next: "X", fine: "L", reset: "+" },
};

// Standard layout (https://w3c.github.io/gamepad/#remapping): the same
// numbers on every controller the browser recognises.
const BUTTONS: Record<number, PadAction> = { 0: "primary", 1: "home", 2: "above", 3: "next", 9: "reset" };
const FINE_BUTTON = 4; // left bumper
const DPAD = { up: 12, down: 13, left: 14, right: 15 };
const DEAD = 0.14; // sticks rarely rest at exactly zero
const NUDGE = 0.2; // the D-pad moves at fine speed

const EFFECTS: Record<Rumble, { duration: number; weakMagnitude: number; strongMagnitude: number }> = {
  tap: { duration: 45, weakMagnitude: 0.5, strongMagnitude: 0 },
  stop: { duration: 150, weakMagnitude: 0.3, strongMagnitude: 0.9 },
  done: { duration: 260, weakMagnitude: 0.7, strongMagnitude: 0.35 },
};

export function padKind(id: string): PadKind {
  if (/dualsense|dualshock|playstation|\bps[345]\b|054c/i.test(id)) return "playstation";
  if (/nintendo|switch|joy-?con|pro controller|057e/i.test(id)) return "nintendo";
  return "xbox";
}

export function padName(id: string) {
  const name = id
    .replace(/\s*\((standard gamepad|vendor)[^)]*\)\s*/i, " ")
    .replace(/^[0-9a-f]{4}-[0-9a-f]{4}-/i, "")
    .replace(/\s+extended gamepad$/i, "")
    .trim();
  return name || "Controller";
}

/** A stick as a direction and a strength: nothing inside the dead zone, then gently at first. */
export function shapeStick(x: number, y: number): [number, number] {
  const size = Math.hypot(x, y);
  if (size < DEAD) return [0, 0];
  const k = Math.min(1, (size - DEAD) / (1 - DEAD));
  const gain = (k * k) / size;
  return [x * gain, y * gain];
}

type Options = {
  /** There is something to drive: read the controller. */
  enabled: boolean;
  /** Called every frame with what the sticks ask for, and with nothing once there is no controller. */
  onSticks: (input: JogInput) => void;
  onAction: (action: PadAction) => void;
  /** The controller was touched: it is what is being driven with. */
  onUse: () => void;
};

function firstPad(): Gamepad | null {
  if (typeof navigator === "undefined" || !navigator.getGamepads) return null;
  let fallback: Gamepad | null = null;
  for (const pad of navigator.getGamepads()) {
    if (!pad || !pad.connected) continue;
    if (pad.mapping === "standard") return pad;
    if (!fallback && pad.axes.length >= 4 && pad.buttons.length >= 10) fallback = pad;
  }
  return fallback;
}

export function useGamepad({ enabled, onSticks, onAction, onUse }: Options) {
  const [pad, setPad] = useState<PadInfo | null>(null);
  const index = useRef<number | null>(null);
  const handlers = useRef({ onSticks, onAction, onUse });
  useEffect(() => {
    handlers.current = { onSticks, onAction, onUse };
  }, [onSticks, onAction, onUse]);

  useEffect(() => {
    const rest = () => handlers.current.onSticks({ away: 0, across: 0, lift: 0, turn: 0, fine: false });
    if (!enabled) {
      rest();
      return;
    }
    let raf = 0;
    let known = "";
    let down: boolean[] = [];

    const frame = () => {
      raf = requestAnimationFrame(frame);
      const current = firstPad();
      const id = current ? `${current.index}:${current.id}` : "";
      if (id !== known) {
        known = id;
        // A browser shows a controller to a page from the first press on it, with that button still
        // held. That press wakes the controller and does nothing else: it is not Run, Home or Reset.
        down = current ? current.buttons.map((b) => Boolean(b?.pressed)) : [];
        index.current = current ? current.index : null;
        const actuator = current ? (current as Gamepad & { vibrationActuator?: unknown }).vibrationActuator : null;
        setPad(current ? { name: padName(current.id), kind: padKind(current.id), rumble: Boolean(actuator) } : null);
        if (down.some(Boolean)) handlers.current.onUse();
      }
      if (!current) {
        rest();
        return;
      }

      const pressed = (i: number) => Boolean(current.buttons[i]?.pressed);
      const [lx, ly] = shapeStick(current.axes[0] ?? 0, current.axes[1] ?? 0);
      const [rx, ry] = shapeStick(current.axes[2] ?? 0, current.axes[3] ?? 0);
      const nudgeAway = (pressed(DPAD.up) ? 1 : 0) - (pressed(DPAD.down) ? 1 : 0);
      const nudgeAcross = (pressed(DPAD.right) ? 1 : 0) - (pressed(DPAD.left) ? 1 : 0);
      const input: JogInput = {
        away: -ly + nudgeAway * NUDGE,
        across: lx + nudgeAcross * NUDGE,
        lift: -ry,
        turn: -rx,
        fine: pressed(FINE_BUTTON),
      };
      handlers.current.onSticks(input);

      let used = input.away !== 0 || input.across !== 0 || input.lift !== 0 || input.turn !== 0;
      for (const [key, action] of Object.entries(BUTTONS)) {
        const i = Number(key);
        const now = pressed(i);
        if (now && !down[i]) {
          used = true;
          handlers.current.onAction(action);
        }
        down[i] = now;
      }
      if (used) handlers.current.onUse();
    };

    raf = requestAnimationFrame(frame);
    return () => {
      cancelAnimationFrame(raf);
      rest();
    };
  }, [enabled]);

  /** Buzz the controller, where it and the browser can. */
  const rumble = useCallback((kind: Rumble) => {
    if (index.current === null || !navigator.getGamepads) return;
    const current = navigator.getGamepads()[index.current] as
      | (Gamepad & { vibrationActuator?: { playEffect?: (type: string, params: object) => Promise<unknown> } })
      | null;
    const play = current?.vibrationActuator?.playEffect;
    if (!current || !play) return;
    try {
      void play.call(current.vibrationActuator, "dual-rumble", { startDelay: 0, ...EFFECTS[kind] }).catch(() => undefined);
    } catch {
      // some browsers list the actuator and then refuse the effect
    }
  }, []);

  return { pad, rumble };
}
