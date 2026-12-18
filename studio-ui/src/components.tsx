import type { ReactNode } from "react";
import { CaretUpDownIcon, CheckCircleIcon, CircleIcon, WarningCircleIcon, XCircleIcon } from "@phosphor-icons/react";
import { capital, inWords } from "./format";
import type { GoalState, LogEntry } from "./types";

/** A labelled group in the left rail. */
export function Group({ label, children, action }: { label: string; children: ReactNode; action?: ReactNode }) {
  return (
    <section className="group">
      <div className="group-head">
        <span className="group-label">{label}</span>
        {action}
      </div>
      {children}
    </section>
  );
}

type Option<T extends string> = { value: T; label: string; hint?: string; disabled?: boolean };

/** A short list where exactly one row is chosen. */
export function ChoiceList<T extends string>({
  label,
  options,
  value,
  onChange,
  disabled,
}: {
  label: string;
  options: Option<T>[];
  value: T;
  onChange: (value: T) => void;
  disabled?: boolean;
}) {
  return (
    <div className="choices" role="radiogroup" aria-label={label}>
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={o.value === value}
          className="choice"
          title={o.hint}
          disabled={disabled || o.disabled}
          onClick={() => onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Segmented<T extends string>({
  label,
  options,
  value,
  onChange,
  disabled,
  floating,
}: {
  label: string;
  options: Option<T>[];
  value: T | null;
  onChange: (value: T) => void;
  disabled?: boolean;
  floating?: boolean;
}) {
  return (
    <div className={floating ? "segmented floating" : "segmented"} role="radiogroup" aria-label={label}>
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={o.value === value}
          title={o.hint}
          disabled={disabled}
          onClick={() => onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Select({
  label,
  value,
  onChange,
  disabled,
  mono,
  children,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  disabled?: boolean;
  mono?: boolean;
  children: ReactNode;
}) {
  return (
    <div className="select">
      <select
        aria-label={label}
        className={mono ? "mono" : undefined}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(e.target.value)}
      >
        {children}
      </select>
      <CaretUpDownIcon size={14} weight="bold" aria-hidden="true" />
    </div>
  );
}

export function IconButton({
  label,
  onClick,
  disabled,
  pressed,
  children,
}: {
  label: string;
  onClick: () => void;
  disabled?: boolean;
  pressed?: boolean;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      className="icon-button"
      aria-label={label}
      aria-pressed={pressed}
      title={label}
      disabled={disabled}
      onClick={onClick}
    >
      {children}
    </button>
  );
}

/** Label on the left, value on the right. */
export function Stat({ label, children, tone }: { label: string; children: ReactNode; tone?: "danger" | "warning" | "success" }) {
  return (
    <div className="stat">
      <span className="stat-label">{label}</span>
      <span className={tone ? `stat-value num tone-${tone}` : "stat-value num"}>{children}</span>
    </div>
  );
}

/** A plain trend line. The series is one colour; there is no fill and no axis. */
export function Sparkline({ values, label }: { values: number[]; label: string }) {
  const w = 250;
  const h = 44;
  if (values.length < 2) return null;
  const max = Math.max(...values);
  const min = Math.min(...values, 0);
  const span = max - min || 1;
  const step = w / (values.length - 1);
  const points = values.map((v, i) => `${(i * step).toFixed(1)},${(h - 3 - ((v - min) / span) * (h - 6)).toFixed(1)}`);
  const [lastX, lastY] = points[points.length - 1].split(",");
  return (
    <svg className="sparkline" viewBox={`0 0 ${w + 6} ${h}`} preserveAspectRatio="none" role="img" aria-label={label}>
      <polyline points={points.join(" ")} fill="none" vectorEffect="non-scaling-stroke" />
      <circle cx={lastX} cy={lastY} r="2.5" />
    </svg>
  );
}

/** Where the autopilot is in its sequence. `label` says what it is doing, when that is more than the phase's name. */
export function PhaseTrack({
  phases,
  current,
  label,
  paused,
}: {
  phases: string[];
  current?: string | null;
  label?: string | null;
  paused?: boolean;
}) {
  const index = current ? phases.indexOf(current) : -1;
  const name = label || current || "Ready";
  return (
    <div className="phase" role="status" aria-label={current ? `Phase: ${current}` : "Phase"}>
      <div className="phase-track" aria-hidden="true">
        {phases.map((p, i) => (
          <span key={p} data-state={i < index ? "done" : i === index ? "now" : "todo"} data-paused={paused} />
        ))}
      </div>
      <span className="phase-name" title={name}>
        {paused ? `${name}, paused` : name}
      </span>
    </div>
  );
}

/**
 * A scenario's goals, each checked against the world as it is right now, and
 * the rules that must stay true while they are worked on.
 */
export function GoalList({ goals, rules, broken }: { goals: GoalState[]; rules?: string[]; broken?: string | null }) {
  return (
    <ul className="goals">
      {goals.map((goal, i) => (
        <li key={`${i}:${goal.text}`} data-met={goal.met}>
          {goal.met ? (
            <CheckCircleIcon className="tone-success" size={16} weight="fill" aria-label="Done" />
          ) : (
            <CircleIcon size={16} aria-label="Not yet" />
          )}
          <span className="goal-text">{capital(inWords(goal.text))}</span>
          {goal.detail && !goal.met ? <span className="goal-detail num">{inWords(goal.detail)}</span> : null}
        </li>
      ))}
      {(rules ?? []).map((rule) => (
        <li key={`rule:${rule}`} data-rule="true" data-broken={rule === broken}>
          {rule === broken ? (
            <XCircleIcon className="tone-danger" size={16} weight="fill" aria-label="Broken" />
          ) : (
            <span className="goal-rule" aria-hidden="true" />
          )}
          <span className="goal-text">{capital(inWords(rule))}</span>
          <span className="goal-detail">{rule === broken ? "Broken" : "Must stay true"}</span>
        </li>
      ))}
    </ul>
  );
}

/** A short message over the stage about the scenario itself: a file that changed, or one that does not load. */
export function Notice({
  tone,
  title,
  lines,
  action,
  onAction,
  onDismiss,
}: {
  tone: "warning" | "info";
  title: string;
  lines?: string[];
  action?: string;
  onAction?: () => void;
  onDismiss?: () => void;
}) {
  return (
    <div className="notice" role={tone === "warning" ? "alert" : "status"}>
      <div className="notice-head">
        {tone === "warning" ? <WarningCircleIcon className="tone-warning" size={16} weight="fill" aria-hidden="true" /> : null}
        <span className="notice-title">{title}</span>
        {action && onAction ? (
          <button type="button" className="quiet-button" onClick={onAction}>
            {action}
          </button>
        ) : null}
        {onDismiss ? (
          <button type="button" className="link-button" onClick={onDismiss}>
            Dismiss
          </button>
        ) : null}
      </div>
      {lines && lines.length > 0 ? (
        <ul className="notice-lines">
          {lines.map((line) => (
            <li key={line}>{withCode(line)}</li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

/** The simulator's messages mark commands and file text with backticks: set those as code. */
function withCode(text: string): ReactNode {
  const parts = text.split("`");
  if (parts.length < 3) return text;
  return parts.map((part, i) => (i % 2 === 1 && i < parts.length - 1 ? <code key={i}>{part}</code> : part));
}

/** One row per thing you can do by hand: what it is called, what to drag for it, which keys do it. */
export function KeyLegend({
  head,
  rows,
}: {
  head: { handle: string; keys: string };
  rows: { action: string; handle?: string; keys: string[] }[];
}) {
  return (
    <table className="legend">
      <thead>
        <tr>
          <td />
          <th scope="col">{head.handle}</th>
          <th scope="col">{head.keys}</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => (
          <tr key={row.action}>
            <th scope="row" colSpan={row.handle ? 1 : 2}>
              {row.action}
            </th>
            {row.handle ? <td>{row.handle}</td> : null}
            <td>
              <span className="legend-keys">
                {row.keys.map((k) => (
                  <kbd key={k}>{k}</kbd>
                ))}
              </span>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function EventLog({ entries }: { entries: LogEntry[] }) {
  if (entries.length === 0) return <p className="quiet">Nothing has happened yet.</p>;
  return (
    <ol className="log">
      {entries.map((e) => (
        <li key={e.id} data-level={e.level}>
          <span className="log-time num">{e.time}</span>
          <span className="log-text">{e.text}</span>
        </li>
      ))}
    </ol>
  );
}
