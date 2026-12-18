import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { CaretUpDownIcon } from "@phosphor-icons/react";

/** A labelled line of a form: the label on the left, the control on the right. */
export function Row({ label, hint, children, tall }: { label: string; hint?: string; children: ReactNode; tall?: boolean }) {
  return (
    <div className={tall ? "form-row tall" : "form-row"}>
      <span className="form-label" title={hint}>
        {label}
      </span>
      <span className="form-control">{children}</span>
    </div>
  );
}

/**
 * A text field that keeps what is typed to itself until Enter or leaving the field.
 * Escape puts back what was there.
 */
export function TextInput({
  value,
  onCommit,
  label,
  placeholder,
  mono,
  invalid,
  area,
}: {
  value: string;
  onCommit: (text: string) => void;
  label: string;
  placeholder?: string;
  mono?: boolean;
  invalid?: (text: string) => boolean;
  area?: boolean;
}) {
  const [text, setText] = useState(value);
  const [from, setFrom] = useState(value);
  const dirty = useRef(false);
  // The value changed under the field (an undo, another field, the file): show the new one.
  if (from !== value) {
    setFrom(value);
    setText(value);
  }

  const commit = () => {
    if (!dirty.current) return;
    dirty.current = false;
    if (invalid?.(text)) {
      setText(value);
      return;
    }
    if (text !== value) onCommit(text);
  };
  const shared = {
    "aria-label": label,
    className: `field${mono ? " mono" : ""}`,
    value: text,
    placeholder,
    spellCheck: false,
    "data-invalid": invalid?.(text) && text !== value ? "true" : undefined,
    onBlur: commit,
  };
  if (area) {
    return (
      <textarea
        {...shared}
        rows={3}
        spellCheck
        onChange={(e) => {
          dirty.current = true;
          setText(e.target.value);
        }}
        onKeyDown={(e) => {
          if (e.key === "Escape") {
            dirty.current = false;
            setText(value);
            e.currentTarget.blur();
          }
        }}
      />
    );
  }
  return (
    <input
      {...shared}
      onChange={(e) => {
        dirty.current = true;
        setText(e.target.value);
      }}
      onKeyDown={(e) => {
        if (e.key === "Enter") e.currentTarget.blur();
        else if (e.key === "Escape") {
          dirty.current = false;
          setText(value);
          e.currentTarget.blur();
        }
      }}
    />
  );
}

function tidy(n: number) {
  return String(Math.round(n * 1e4) / 1e4);
}

/**
 * A number with a unit. `scale` turns the stored value into the shown one
 * (metres are shown as centimetres: 100). Empty means "not set".
 */
export function NumberInput({
  value,
  onCommit,
  label,
  unit,
  scale = 1,
  step = 1,
  min,
  max,
  placeholder,
}: {
  value: number | null;
  onCommit: (value: number | null) => void;
  label: string;
  unit?: string;
  scale?: number;
  step?: number;
  min?: number;
  max?: number;
  placeholder?: string;
}) {
  const shown = value === null ? "" : tidy(value * scale);
  const [text, setText] = useState(shown);
  const [from, setFrom] = useState(shown);
  const dirty = useRef(false);
  if (from !== shown) {
    setFrom(shown);
    setText(shown);
  }

  const send = (raw: string) => {
    dirty.current = false;
    if (raw.trim() === "") {
      if (value !== null) onCommit(null);
      return;
    }
    let n = Number(raw);
    if (!Number.isFinite(n)) {
      setText(shown);
      return;
    }
    if (min !== undefined) n = Math.max(min * scale, n);
    if (max !== undefined) n = Math.min(max * scale, n);
    setText(tidy(n));
    const stored = n / scale;
    if (value === null || Math.abs(stored - value) > 1e-9) onCommit(Math.round(stored * 1e6) / 1e6);
  };

  return (
    <span className="unit-field">
      <input
        aria-label={label}
        className="field num"
        inputMode="decimal"
        value={text}
        placeholder={placeholder}
        onChange={(e) => {
          dirty.current = true;
          setText(e.target.value);
        }}
        onBlur={() => dirty.current && send(text)}
        onKeyDown={(e) => {
          if (e.key === "Enter") e.currentTarget.blur();
          else if (e.key === "Escape") {
            dirty.current = false;
            setText(shown);
            e.currentTarget.blur();
          } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
            e.preventDefault();
            const from = Number(text === "" ? (placeholder ?? "0") : text);
            if (!Number.isFinite(from)) return;
            const by = (e.shiftKey ? step / 10 : step) * (e.key === "ArrowUp" ? 1 : -1);
            send(tidy(from + by));
          }
        }}
      />
      {unit ? <span className="unit">{unit}</span> : null}
    </span>
  );
}

export type PickOption = { value: string; label: string; hint?: string };

const OTHER = "\u0000other";

/**
 * A choice from a list. With `other`, anything else can be typed too:
 * a size that is not in the table, a name with a star in it.
 */
export function Pick({
  value,
  options,
  onCommit,
  label,
  other,
  mono,
}: {
  value: string;
  options: PickOption[];
  onCommit: (value: string) => void;
  label: string;
  /** Offer to type something that is not listed, under this label. */
  other?: string;
  mono?: boolean;
}) {
  const [typing, setTyping] = useState(false);
  const listed = options.some((o) => o.value === value);
  if (typing) {
    return (
      <TypeOther
        label={label}
        value={value}
        mono={mono}
        onDone={(text) => {
          setTyping(false);
          if (text !== null && text !== value) onCommit(text);
        }}
      />
    );
  }
  return (
    <span className="select">
      <select
        aria-label={label}
        className={mono ? "mono" : undefined}
        value={value}
        onChange={(e) => {
          if (e.target.value === OTHER) setTyping(true);
          else onCommit(e.target.value);
        }}
      >
        {listed ? null : <option value={value}>{value === "" ? "Choose" : value}</option>}
        {options.map((o) => (
          <option key={o.value} value={o.value} title={o.hint}>
            {o.label}
          </option>
        ))}
        {other ? <option value={OTHER}>{other}</option> : null}
      </select>
      <CaretUpDownIcon size={14} weight="bold" aria-hidden="true" />
    </span>
  );
}

function TypeOther({ label, value, mono, onDone }: { label: string; value: string; mono?: boolean; onDone: (text: string | null) => void }) {
  const [text, setText] = useState(value);
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => {
    ref.current?.focus();
    ref.current?.select();
  }, []);
  return (
    <input
      ref={ref}
      aria-label={label}
      className={`field${mono ? " mono" : ""}`}
      value={text}
      spellCheck={false}
      onChange={(e) => setText(e.target.value)}
      onBlur={() => onDone(text.trim() === "" ? null : text.trim())}
      onKeyDown={(e) => {
        if (e.key === "Enter") e.currentTarget.blur();
        else if (e.key === "Escape") onDone(null);
      }}
    />
  );
}

export function Check({ checked, onChange, label }: { checked: boolean; onChange: (on: boolean) => void; label: string }) {
  return (
    <label className="check">
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span>{label}</span>
    </label>
  );
}
