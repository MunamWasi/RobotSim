// What the head on the flange is called and what it is doing, in words.
// Everything here reads what the simulator measured: nothing says "holding"
// because a command was sent.

import { capital, isFixture, massText, theBody } from "./format";
import type { HeadType, Obs, Payload, ToolState } from "./types";

type Words = {
  /** In a sentence: "the gripper". */
  name: string;
  /** The buttons that switch it on and off. */
  on: string;
  off: string;
  /** What its switch is called in the key legend. */
  action: string;
  /** Switched on with nothing to show for it. */
  idle: string;
};

const WORDS: Record<HeadType, Words> = {
  gripper: { name: "gripper", on: "Close gripper", off: "Open gripper", action: "Grip", idle: "Closed on nothing" },
  suction: { name: "suction cup", on: "Vacuum on", off: "Vacuum off", action: "Vacuum", idle: "Vacuum on, nothing sealed" },
  magnet: { name: "magnet", on: "Magnet on", off: "Magnet off", action: "Magnet", idle: "Magnet on, holding nothing" },
  welder: { name: "torch", on: "Arc on", off: "Arc off", action: "Arc", idle: "Arc on" },
  pusher: { name: "pusher", on: "", off: "", action: "", idle: "" },
};

/** What each head is called on its own. */
export const HEAD_TITLES: Record<HeadType, string> = {
  gripper: "Gripper",
  suction: "Suction cup",
  magnet: "Magnet",
  welder: "Welding torch",
  pusher: "Pusher",
};

export function headWords(type: HeadType | undefined): Words {
  return WORDS[type ?? "gripper"] ?? WORDS.gripper;
}

/**
 * What the head's force amounts to, in things a person can picture: the
 * simulator works these out from the force, the pads and each material.
 */
export function holdNote(payload: Payload | undefined, type: HeadType): string | null {
  if (!payload || !payload.holds || !payload.head_force || !payload.examples?.length) return null;
  const newtons = `${Math.round(payload.head_force)} N`;
  const [first, second] = payload.examples;
  let text: string;
  if (type === "gripper") {
    text = `Each finger presses with ${newtons}: enough for ${massText(first.kg)} of ${first.of}`;
    text += second ? ` or ${massText(second.kg)} of ${second.of}.` : ".";
  } else {
    text = `Pulls with ${newtons}: up to ${massText(first.kg)} ${type === "magnet" ? "of" : "on"} ${first.of}.`;
  }
  const most = Math.max(...payload.examples.map((e) => e.kg));
  if (payload.arm_kg !== null && payload.arm_kg < most) text += ` The arm itself carries ${massText(payload.arm_kg)} at this reach.`;
  return text;
}

/** The fused share of the seam the torch is on, or of the only seam there is. */
export function seamProgress(tool: ToolState | undefined): number | null {
  const seams = tool?.seams ?? [];
  if (seams.length === 0) return null;
  const on = tool?.seam;
  const seam = on ? seams.find((s) => s.between[0] === on[0] && s.between[1] === on[1]) : undefined;
  if (seam) return seam.coverage;
  const length = seams.reduce((sum, s) => sum + s.length, 0);
  return length > 0 ? seams.reduce((sum, s) => sum + s.fused_length, 0) / length : 0;
}

export type ToolReading = {
  /** One line for the status bar and the inspector. */
  text: string;
  /** "warn": it is not doing what it was told. "quiet": nothing worth a glance. */
  tone: "plain" | "warn" | "quiet";
};

/** What is in the hand, as a sentence says it: "the hammer", "bolt 2", "the handle of the cabinet". */
export function heldWords(name: string | null | undefined) {
  const what = theBody(name ?? "object");
  return isFixture(name) ? `the handle of ${what}` : what;
}

/** What the head is doing right now. `wedged` is a gripper holding something it was never closed on. */
export function toolReading(obs: Obs, type: HeadType, wedged: boolean): ToolReading {
  const tool = obs.tool;
  const words = headWords(type);
  const held = obs.grasped ? heldWords(obs.grasped_object) : null;
  const on = tool ? tool.on : obs.gripper < 0.5;

  if (type === "pusher") return { text: "No switch: it pushes with its tip", tone: "quiet" };

  if (type === "welder") {
    if (tool?.arc) {
      const share = seamProgress(tool);
      if (tool.seam && share !== null) return { text: `Welding the seam, ${Math.round(share * 100)}% fused`, tone: "plain" };
      return { text: `Arc on ${theBody(tool.arc_on ?? "work")}, off the seam`, tone: "warn" };
    }
    if (on) return { text: tool?.note || "No arc", tone: "warn" };
    return { text: "Arc off", tone: "quiet" };
  }

  if (held) {
    if (wedged) return { text: `${capital(held)} is wedged between the fingers`, tone: "warn" };
    const more = (tool?.holding_all?.length ?? 0) > 1 ? ` and ${(tool?.holding_all?.length ?? 1) - 1} more` : "";
    return { text: `Holding ${held}${more}`, tone: "plain" };
  }
  // Why it holds nothing, in the simulator's words: no seal, seal lost, on the table.
  if (tool?.note) return { text: tool.note, tone: "warn" };
  if (type === "gripper" && tool?.opening !== undefined && tool.max_opening !== undefined) return fingersReading(tool, words.idle);
  if (on) return { text: words.idle, tone: "quiet" };
  return { text: type === "gripper" ? "Open" : capitalOff(words.off), tone: "quiet" };
}

/**
 * Fingers that hold nothing, by where they are measured to be and not by what they were told: on their
 * way, open, shut on nothing, or somewhere in between, which is how the autopilot lets go inside a tray.
 */
function fingersReading(tool: ToolState, shut: string): ToolReading {
  const gap = tool.opening ?? 0;
  if (tool.moving === "closing") return { text: "Closing", tone: "quiet" };
  if (tool.moving === "opening") return { text: "Opening", tone: "quiet" };
  if (gap >= (tool.max_opening ?? 0) - 0.0015) return { text: "Open", tone: "quiet" };
  if (gap < 0.002) return { text: shut, tone: "quiet" };
  // Told to close further, kept apart by something, and still not a hold.
  if (tool.asked_opening !== undefined && gap > tool.asked_opening + 0.002) return { text: "Holding nothing", tone: "warn" };
  return { text: "Partly open", tone: "quiet" };
}

function capitalOff(label: string) {
  return label || "Off";
}
