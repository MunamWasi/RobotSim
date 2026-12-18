import { useEffect, useMemo, useState } from "react";
import {
  CaretRightIcon,
  CheckCircleIcon,
  CopySimpleIcon,
  MagnifyingGlassIcon,
  PlusIcon,
  PushPinIcon,
  TrashIcon,
  WarningCircleIcon,
  XIcon,
} from "@phosphor-icons/react";
import { IconButton, Segmented, Stat } from "../components";
import { bodyName, capital, kindTitle, massText, sentence, sizeText } from "../format";
import type { SceneBody } from "../types";
import { goalNames, isMany, isNested, rowOf } from "./actions";
import type { Poses } from "./actions";
import { entryAt, goalsOf, objectsOf, patchEntry, renameObject, round, setCount, setValue, starterGoal, validName } from "./draft";
import type { Catalog, Draft, Entry, GoalField, GoalType, Json, OutlineRow, Param, PartType, Problem } from "./draft";
import { Check, NumberInput, Pick, Row, TextInput } from "./fields";
import type { PickOption } from "./fields";
import type { Builder } from "./useBuilder";

export type BuildTab = "part" | "goals" | "setup";

// ---------------------------------------------------------------- the parts panel --

const OPEN_AT_FIRST = new Set(["shape", "container"]);

/** Every part there is, by group, with a search. A click puts one on the table. */
export function PartsPanel({ catalog, onAdd }: { catalog: Catalog; onAdd: (type: PartType) => void }) {
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState<Set<string>>(OPEN_AT_FIRST);
  const byType = useMemo(() => new Map(catalog.types.map((t) => [t.type, t])), [catalog]);
  const terms = query.toLowerCase().split(/\s+/).filter(Boolean);

  const sections = catalog.objects
    .map((group) => ({
      ...group,
      shown: group.types.filter((t) => {
        if (terms.length === 0) return true;
        const text = `${t.title} ${t.type} ${t.summary} ${group.title}`.toLowerCase();
        return terms.every((term) => text.includes(term));
      }),
    }))
    .filter((group) => group.shown.length > 0);

  const toggle = (group: string) =>
    setOpen((before) => {
      const next = new Set(before);
      if (next.has(group)) next.delete(group);
      else next.add(group);
      return next;
    });

  return (
    <div className="parts">
      <label className="parts-search">
        <MagnifyingGlassIcon size={14} aria-hidden="true" />
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={`Search ${catalog.types.length} parts`}
          aria-label="Search parts"
          spellCheck={false}
        />
        {query ? (
          <button type="button" className="parts-clear" aria-label="Clear the search" onClick={() => setQuery("")}>
            <XIcon size={12} weight="bold" />
          </button>
        ) : null}
      </label>
      {sections.length === 0 ? <p className="parts-empty">No part matches “{query}”.</p> : null}
      {sections.map((group) => {
        const shown = terms.length > 0 || open.has(group.group);
        return (
          <section key={group.group} className="parts-group" data-open={shown}>
            <button type="button" className="parts-head" aria-expanded={shown} onClick={() => toggle(group.group)} disabled={terms.length > 0}>
              <CaretRightIcon size={11} weight="bold" aria-hidden="true" />
              <span>{group.title}</span>
              <span className="parts-count num">{group.shown.length}</span>
            </button>
            {shown ? (
              <div className="parts-list">
                {group.shown.map((t) => {
                  const full = byType.get(t.type);
                  return (
                    <button key={t.type} type="button" className="part" title={t.summary} onClick={() => full && onAdd(full)}>
                      <span>{t.title}</span>
                      <PlusIcon size={12} weight="bold" aria-hidden="true" />
                    </button>
                  );
                })}
              </div>
            ) : null}
          </section>
        );
      })}
    </div>
  );
}

// ------------------------------------------------------------------- what is wrong --

function Problems({
  title,
  tone,
  items,
  outline,
  onSelect,
  onGoals,
}: {
  title: string;
  tone: "danger" | "warning";
  items: Problem[];
  outline: OutlineRow[];
  onSelect: (name: string) => void;
  /** Open the Goals tab, when that is where the trouble is. */
  onGoals?: () => void;
}) {
  if (items.length === 0) return null;
  return (
    <section className="block problems" data-tone={tone}>
      <div className="block-label">
        <WarningCircleIcon className={`tone-${tone}`} size={14} weight="fill" aria-hidden="true" />
        {title}
      </div>
      <ul>
        {items.slice(0, 6).map((p, i) => {
          const about = outline.find((r) => p.path === r.path || p.path.startsWith(`${r.path}.`));
          return (
            <li key={`${p.path}:${i}`}>
              <span>{p.message}</span>
              {/* A hint with a piece of the file in it is for whoever writes the file by hand. */}
              {p.hint && !p.hint.includes("{") ? <span className="problem-hint">{p.hint}</span> : null}
              {!about && onGoals && p.path.startsWith("goals") ? (
                <button type="button" className="link-button" onClick={onGoals}>
                  Open Goals
                </button>
              ) : null}
              {about ? (
                <button type="button" className="link-button" onClick={() => onSelect(about.name)}>
                  Show {bodyName(about.name)}
                </button>
              ) : null}
            </li>
          );
        })}
      </ul>
    </section>
  );
}

// ------------------------------------------------------------------ one part's form --

const CM = 100;

function asNumber(value: Json | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function vector(value: Json | undefined, fallback: Json, n: number): number[] {
  const from = value ?? fallback;
  if (typeof from === "number") return Array(n).fill(from);
  if (Array.isArray(from)) return from.slice(0, n).map((v) => (typeof v === "number" ? v : 0));
  return Array(n).fill(0);
}

function label(name: string) {
  return capital(name.replace(/_/g, " "));
}

/** The control for one setting of a part, by the kind of value it takes. */
function ParamField({
  param,
  value,
  sizes,
  onSet,
}: {
  param: Param;
  value: Json | undefined;
  sizes: string[] | undefined;
  onSet: (value: Json | undefined) => void;
}) {
  const name = label(param.name);
  const unset = value === undefined || value === null;

  if (param.kind === "size") {
    const now = unset ? String(param.default ?? "") : String(value);
    const options: PickOption[] = (sizes ?? param.examples ?? []).map((s) => ({ value: s, label: s }));
    if (param.default === "auto" || param.default === null) options.unshift({ value: "", label: "Automatic" });
    return (
      <Row label={name} hint={param.help}>
        <Pick
          label={name}
          mono
          value={now === "auto" || now === "null" ? "" : now}
          options={options}
          other="Another size…"
          onCommit={(v) => onSet(v === "" ? undefined : v)}
        />
      </Row>
    );
  }
  if (param.kind === "measure") {
    const now = unset ? "" : typeof value === "number" ? `${Math.round(value * 1e5) / 100} mm` : String(value);
    const auto = typeof param.default === "string" ? param.default : typeof param.default === "number" ? `${Math.round(param.default * 1e5) / 100} mm` : "";
    return (
      <Row label={name} hint={param.help}>
        <TextInput label={name} value={now === "auto" ? "" : now} placeholder={auto || "auto"} mono onCommit={(t) => onSet(t.trim() === "" ? undefined : t.trim())} />
      </Row>
    );
  }
  if (param.kind === "length") {
    const d = asNumber(param.default);
    return (
      <Row label={name} hint={param.help}>
        <NumberInput
          label={name}
          value={asNumber(value)}
          scale={CM}
          unit="cm"
          step={0.5}
          min={param.min}
          max={param.max}
          placeholder={d === null ? "auto" : String(Math.round(d * 1e4) / 100)}
          onCommit={(n) => onSet(n === null ? undefined : n)}
        />
      </Row>
    );
  }
  if (param.kind === "size3" || param.kind === "size2") {
    const n = param.kind === "size3" ? 3 : 2;
    const now = vector(value, param.default, n);
    return (
      <Row label={name} hint={param.help}>
        <span className="triple" data-n={n}>
          {now.map((v, i) => (
            <NumberInput
              key={i}
              label={`${name} ${"XYZ"[i]}`}
              value={v}
              scale={CM}
              step={0.5}
              min={param.min}
              max={param.max}
              onCommit={(x) => {
                if (x === null) return;
                const next = now.slice();
                next[i] = x;
                onSet(next);
              }}
            />
          ))}
          <span className="unit">cm</span>
        </span>
      </Row>
    );
  }
  if (param.kind === "number" || param.kind === "integer" || param.kind === "mass" || param.kind === "angle") {
    const d = asNumber(param.default);
    const unit = param.kind === "mass" ? "kg" : param.kind === "angle" ? "°" : undefined;
    return (
      <Row label={name} hint={param.help}>
        <NumberInput
          label={name}
          value={asNumber(value)}
          unit={unit}
          step={param.kind === "integer" ? 1 : param.kind === "angle" ? 5 : 0.1}
          min={param.min}
          max={param.max}
          placeholder={d === null ? "auto" : String(d)}
          onCommit={(n) => onSet(n === null ? undefined : param.kind === "integer" ? Math.round(n) : n)}
        />
      </Row>
    );
  }
  if (param.kind === "boolean") {
    const on = unset ? param.default === true : value === true;
    return (
      <Row label={name} hint={param.help}>
        <Check label={param.help ? param.help.split(".")[0] : name} checked={on} onChange={(v) => onSet(v === (param.default === true) ? undefined : v)} />
      </Row>
    );
  }
  if (param.kind === "choice") {
    const now = unset ? String(param.default ?? "") : String(value);
    return (
      <Row label={name} hint={param.help}>
        <Pick
          label={name}
          value={now}
          options={(param.choices ?? []).map((c) => ({ value: c, label: label(c) }))}
          onCommit={(v) => onSet(v === String(param.default ?? "") ? undefined : v)}
        />
      </Row>
    );
  }
  if (param.kind === "color") return null; // the colour row of every part covers it
  // Something made of pieces, or a kind this form does not know: it is kept as written.
  return (
    <Row label={name} hint={param.help}>
      <span className="form-note">{unset ? "As it comes" : "Set in the file"}</span>
    </Row>
  );
}

function PartForm({
  builder,
  catalog,
  draft,
  row,
  body,
  poses,
  headName,
  onSelect,
  onDelete,
  onDuplicate,
  onSize,
}: {
  builder: Builder;
  catalog: Catalog;
  draft: Draft;
  row: OutlineRow;
  body: SceneBody | undefined;
  poses: Poses;
  headName: string;
  onSelect: (name: string | null) => void;
  onDelete: () => void;
  onDuplicate: () => void;
  onSize: (size: string) => void;
}) {
  const entry = entryAt(draft, row.path);
  const type = catalog.types.find((t) => t.type === row.type);
  const { wantSizes } = builder;
  useEffect(() => {
    if (type?.params.some((p) => p.kind === "size")) wantSizes(row.type);
  }, [type, row.type, wantSizes]);
  if (!entry || !type) return null;

  const many = isMany(builder.outline, row.path);
  const nested = isNested(row.path);
  const set = (patch: Record<string, Json | undefined>, typing = false) => builder.change(patchEntry(draft, row.path, patch), typing);
  const sizes = builder.sizes[row.type];
  const here = poses.at[row.name];
  const parent = typeof entry.on === "string" ? entry.on : typeof entry.in === "string" ? entry.in : null;
  const pinned = Array.isArray(entry.at);
  const at = pinned ? (entry.at as number[]) : null;
  const names = builder.outline.map((r) => r.name);
  const others = [...new Set(names.filter((n) => n !== row.name))];
  const fixed = typeof entry.fixed === "boolean" ? entry.fixed : type.fixed;
  const materials: PickOption[] = [
    { value: "", label: `${catalog.materials.find((m) => m.key === type.material)?.title ?? capital(type.material)} (as it comes)` },
    ...catalog.materials.map((m) => ({ value: m.key, label: m.title, hint: m.note })),
    ...Object.keys((draft.materials as Record<string, Json>) ?? {}).map((k) => ({ value: k, label: label(k) })),
  ];
  const colors: PickOption[] = [{ value: "", label: "As its material" }, ...catalog.colors.map((c) => ({ value: c, label: capital(c) }))];
  const place = parent ? (entry.on ? "on" : "in") : pinned ? "table" : "random";
  const copies = builder.outline.filter((r) => r.path === row.path).map((r) => r.name);
  const base = many ? (typeof entry.name === "string" ? entry.name : row.type) : row.name;

  const rename = (next: string) => {
    if (next === row.name || !validName(next) || names.includes(next)) return;
    builder.change(renameObject(draft, row.path, row.name, next));
    onSelect(next);
  };

  const placeOn = (how: string, what: string) => {
    if (how === "table") {
      set({ on: undefined, in: undefined, offset: undefined, at: here ? [round(here[0]), round(here[1])] : [0.5, 0] });
    } else if (how === "random") {
      set({ on: undefined, in: undefined, offset: undefined, at: "random" });
    } else {
      set({ at: undefined, on: how === "on" ? what : undefined, in: how === "in" ? what : undefined, offset: undefined });
    }
  };

  return (
    <>
      <section className="block">
        <div className="block-head">
          <div className="block-label">{type.title}</div>
          <span className="block-tools">
            {nested ? null : (
              <IconButton label="Duplicate (Ctrl D)" onClick={onDuplicate}>
                <CopySimpleIcon size={15} />
              </IconButton>
            )}
            <IconButton label="Delete (Del)" onClick={onDelete}>
              <TrashIcon size={15} />
            </IconButton>
          </span>
        </div>
        <p className="form-about">{type.summary}</p>

        {many ? (
          <p className="form-note">
            They are called <code>{copies[0]}</code> to <code>{copies[copies.length - 1]}</code>, and goals speak of them all as{" "}
            <code>{base}*</code>. A change here changes every one.
          </p>
        ) : (
          <Row label="Name" hint="What goals and other parts call it: lower-case letters, digits and _">
            <TextInput label="Name" mono value={row.name} invalid={(t) => !validName(t) || (t !== row.name && names.includes(t))} onCommit={rename} />
          </Row>
        )}
        {nested || entry.contents !== undefined ? null : (
          <Row label="How many" hint="Several of the same, placed in a row or scattered">
            <NumberInput
              label="How many"
              value={copies.length}
              step={1}
              min={1}
              max={40}
              onCommit={(v) => {
                const n = Math.round(v ?? 1);
                if (n === copies.length) return;
                builder.change(setCount(draft, row.path, base, n));
                onSelect(n > 1 ? `${base}1` : base);
              }}
            />
          </Row>
        )}

        {type.params.map((param) => (
          <ParamField
            key={param.name}
            param={param}
            value={entry[param.name]}
            sizes={sizes?.[param.name]}
            onSet={(v) => {
              if (param.name === "size" && param.kind === "size" && typeof v === "string") onSize(v);
              set({ [param.name]: v });
            }}
          />
        ))}

        <Row label="Material" hint="What it is made of sets its weight, its grip and whether a magnet takes it">
          <Pick label="Material" value={typeof entry.material === "string" ? entry.material : ""} options={materials} onCommit={(v) => set({ material: v || undefined })} />
        </Row>
        <Row label="Colour">
          <Pick label="Colour" value={typeof entry.color === "string" ? entry.color : entry.color ? "custom" : ""} options={colors} onCommit={(v) => set({ color: v && v !== "custom" ? v : undefined })} />
        </Row>
        <Row label="Fixed">
          <Check label="Bolted in place" checked={fixed} onChange={(v) => set({ fixed: v === type.fixed ? undefined : v })} />
        </Row>
      </section>

      <section className="block">
        <div className="block-label">Place</div>
        {nested ? (
          <p className="form-note">It is packed inside its container (<code>contents</code> in the file) and goes where the container goes.</p>
        ) : (
          <>
            <Row label="Stands" hint="On the table, on top of another part, or inside a container">
              <span className="pair-controls">
                <Pick
                  label="Stands"
                  value={place}
                  options={[
                    { value: "table", label: "On the table" },
                    { value: "random", label: "Scattered, new in each layout" },
                    ...(others.length ? [{ value: "on", label: "On top of" }, { value: "in", label: "Inside" }] : []),
                  ]}
                  onCommit={(how) => placeOn(how, parent ?? others[0])}
                />
                {parent ? (
                  <Pick label="Which part" mono value={parent} options={others.map((n) => ({ value: n, label: n }))} onCommit={(what) => placeOn(place, what)} />
                ) : null}
              </span>
            </Row>
            {parent ? (
              <Row label="Offset" hint="From the middle of what it stands on or in">
                <span className="triple" data-n={2}>
                  {[0, 1].map((i) => {
                    const off = Array.isArray(entry.offset) ? (entry.offset as number[]) : [0, 0];
                    return (
                      <NumberInput
                        key={i}
                        label={`Offset ${"XY"[i]}`}
                        value={off[i] ?? 0}
                        scale={CM}
                        step={1}
                        onCommit={(v) => {
                          const next = [off[0] ?? 0, off[1] ?? 0];
                          next[i] = v ?? 0;
                          set({ offset: next[0] === 0 && next[1] === 0 ? undefined : next });
                        }}
                      />
                    );
                  })}
                  <span className="unit">cm</span>
                </span>
              </Row>
            ) : pinned && at ? (
              <Row label="Position" hint="On the table, from the foot of the arm: X away from it, Y to its left">
                <span className="triple" data-n={2}>
                  {[0, 1].map((i) => (
                    <NumberInput
                      key={i}
                      label={`Position ${"XY"[i]}`}
                      value={at[i]}
                      scale={CM}
                      step={1}
                      onCommit={(v) => {
                        if (v === null) return;
                        const next = at.slice();
                        next[i] = v;
                        set({ at: next });
                      }}
                    />
                  ))}
                  <span className="unit">cm</span>
                </span>
              </Row>
            ) : (
              <Row label="Position">
                <span className="pair-controls">
                  <span className="form-note">Somewhere new in every layout</span>
                  {here && !many ? (
                    <button type="button" className="quiet-button" onClick={() => set({ at: [round(here[0]), round(here[1])] })}>
                      <PushPinIcon size={13} aria-hidden="true" />
                      Keep it here
                    </button>
                  ) : null}
                </span>
              </Row>
            )}
            {entry.rotation !== undefined ? (
              <Row label="Turned">
                <span className="form-note">Laid over (<code>rotation</code> in the file)</span>
              </Row>
            ) : (
              <Row label="Turned" hint="About the vertical. [ and ] turn it by 15°">
                <NumberInput
                  label="Turned"
                  value={typeof entry.yaw === "number" ? entry.yaw : entry.yaw === "random" ? null : 0}
                  unit="°"
                  step={15}
                  min={-360}
                  max={360}
                  placeholder={entry.yaw === "random" ? "random" : "0"}
                  onCommit={(v) => set({ yaw: v === null || v === 0 ? undefined : v })}
                />
              </Row>
            )}
          </>
        )}
      </section>

      {body ? (
        <section className="block">
          <div className="block-label">As built</div>
          <Stat label="Is">{capital(kindTitle(body) || "–")}</Stat>
          <Stat label="Mass">{body.static ? "Fixed in place" : massText(body.mass)}</Stat>
          <Stat label="Size">{sizeText(body.size)}</Stat>
          {(body.details ?? []).slice(0, 5).map(([k, text]) => (
            <Stat key={k} label={k}>
              {text}
            </Stat>
          ))}
          {body.hold ? (
            <>
              <Stat label={`The ${headName}`} tone={!body.hold.ok ? "warning" : body.hold.doubt ? "warning" : undefined}>
                {!body.hold.ok ? "Cannot pick it up" : body.hold.doubt ? "May drop it" : "Can pick it up"}
              </Stat>
              {!body.hold.ok || body.hold.doubt ? <p className="stat-note">{sentence(body.hold.ok ? (body.hold.doubt ?? "") : body.hold.why)}</p> : null}
            </>
          ) : null}
          {type.notes ? <p className="form-about">{type.notes}</p> : null}
        </section>
      ) : null}
    </>
  );
}

// ------------------------------------------------------------------------ goals --

function GoalFieldInput({
  field,
  value,
  names,
  onSet,
}: {
  field: GoalField;
  value: Json | undefined;
  names: ReturnType<typeof goalNames>;
  onSet: (value: Json | undefined) => void;
}) {
  const name = label(field.name);
  if (field.kind === "object" || field.kind === "container" || field.kind === "support" || field.kind === "zone") {
    const pool = field.kind === "object" ? names.all : field.kind === "zone" ? (names.zones.length ? names.zones : names.all) : names.holders;
    const options: PickOption[] = pool.map((n) => ({ value: n, label: n }));
    if (field.kind === "support") options.push({ value: "table", label: "table" });
    if (!field.required) options.unshift({ value: "", label: "None" });
    return (
      <Row label={name} hint={field.help}>
        <Pick label={name} mono value={typeof value === "string" ? value : ""} options={options} other="A name or pattern…" onCommit={(v) => onSet(v || undefined)} />
      </Row>
    );
  }
  if (field.kind === "objects") {
    const now = Array.isArray(value) ? value.join(", ") : "";
    return (
      <Row label={name} hint={field.help}>
        <TextInput
          label={name}
          mono
          value={now}
          placeholder={names.movable.slice(0, 2).join(", ")}
          onCommit={(t) =>
            onSet(
              t
                .split(/[,\s]+/)
                .map((s) => s.trim())
                .filter(Boolean),
            )
          }
        />
      </Row>
    );
  }
  if (field.kind === "position") {
    const now = Array.isArray(value) ? (value as number[]) : null;
    return (
      <Row label={name} hint={field.help}>
        <span className="triple" data-n={3}>
          {[0, 1, 2].map((i) => (
            <NumberInput
              key={i}
              label={`${name} ${"XYZ"[i]}`}
              value={now ? (now[i] ?? 0) : null}
              scale={CM}
              step={1}
              onCommit={(v) => {
                const next = now ? now.slice() : [0.5, 0, 0.5];
                next[i] = v ?? 0;
                onSet(next);
              }}
            />
          ))}
          <span className="unit">cm</span>
        </span>
      </Row>
    );
  }
  if (field.kind === "number") {
    return (
      <Row label={name} hint={field.help}>
        <NumberInput label={name} value={asNumber(value)} step={0.01} placeholder="as it comes" onCommit={(v) => onSet(v === null ? undefined : v)} />
      </Row>
    );
  }
  if (field.kind === "joint" || field.kind === "state") {
    return (
      <Row label={name} hint={field.help}>
        <TextInput label={name} mono value={typeof value === "string" ? value : ""} placeholder="as it comes" onCommit={(t) => onSet(t.trim() || undefined)} />
      </Row>
    );
  }
  return (
    <Row label={name} hint={field.help}>
      <span className="form-note">Written in the file</span>
    </Row>
  );
}

function GoalsPane({ builder, catalog, draft }: { builder: Builder; catalog: Catalog; draft: Draft }) {
  const goals = goalsOf(draft);
  const names = useMemo(() => goalNames(draft, builder.outline, catalog), [draft, builder.outline, catalog]);
  const types = catalog.goals;
  const kept = Array.isArray(draft.keep) ? draft.keep.length : 0;
  const auto = builder.check?.autopilot;

  const setGoal = (i: number, next: Entry | undefined) => {
    const list = goals.slice();
    if (next === undefined) list.splice(i, 1);
    else list[i] = next;
    builder.change({ ...draft, goals: list });
  };
  const add = (type: GoalType) => builder.change({ ...draft, goals: [...goals, starterGoal(type, names)] });

  return (
    <>
      <section className="block">
        <div className="block-label">Goals</div>
        <p className="form-about">
          {goals.length === 0
            ? "What has to be true for the task to count as done. Without a goal there is nothing to do but look."
            : "The task is done when all of these are true at once."}
        </p>
        {goals.map((goal, i) => {
          const type = types.find((t) => t.type === goal.type);
          return (
            <div className="goal-card" key={i}>
              <div className="goal-card-head">
                <Pick
                  label={`Goal ${i + 1}`}
                  value={String(goal.type ?? "")}
                  options={types.map((t) => ({ value: t.type, label: label(t.type), hint: t.summary }))}
                  onCommit={(v) => {
                    const next = types.find((t) => t.type === v);
                    if (!next) return;
                    // What the two kinds of goal share is kept: the object stays the object.
                    const fresh = starterGoal(next, names);
                    for (const f of next.fields) if (goal[f.name] !== undefined && type?.fields.some((g) => g.name === f.name && g.kind === f.kind)) fresh[f.name] = goal[f.name];
                    setGoal(i, fresh);
                  }}
                />
                <IconButton label="Remove this goal" onClick={() => setGoal(i, undefined)}>
                  <XIcon size={14} />
                </IconButton>
              </div>
              {type ? <p className="goal-card-about">{type.summary}</p> : null}
              {(type?.fields ?? []).map((field) => (
                <GoalFieldInput
                  key={field.name}
                  field={field}
                  value={goal[field.name]}
                  names={names}
                  onSet={(v) => {
                    const next: Entry = { ...goal };
                    if (v === undefined) delete next[field.name];
                    else next[field.name] = v;
                    setGoal(i, next);
                  }}
                />
              ))}
            </div>
          );
        })}
        <div className="goal-add">
          <Pick
            label="Add a goal"
            value=""
            options={[{ value: "", label: "Add a goal…" }, ...types.map((t) => ({ value: t.type, label: `${label(t.type)}: ${t.summary}`, hint: t.summary }))]}
            onCommit={(v) => {
              const type = types.find((t) => t.type === v);
              if (type) add(type);
            }}
          />
        </div>
        {kept > 0 ? (
          <p className="form-note">
            {kept} {kept === 1 ? "rule is" : "rules are"} kept true throughout (<code>keep</code> in the file).
          </p>
        ) : null}
      </section>

      <section className="block">
        <div className="block-label">Limits</div>
        <Row label="Time limit" hint="Simulated seconds before an attempt is called off">
          <NumberInput
            label="Time limit"
            value={asNumber(draft.time_limit)}
            unit="s"
            step={10}
            min={1}
            placeholder="60"
            onCommit={(v) => builder.change(setValue(draft, "time_limit", v === null ? undefined : v))}
          />
        </Row>
        {goals.length > 0 && auto ? (
          <p className="autopilot-line" data-ok={auto.available}>
            {auto.available ? (
              <CheckCircleIcon className="tone-success" size={14} weight="fill" aria-hidden="true" />
            ) : (
              <WarningCircleIcon className="tone-warning" size={14} weight="fill" aria-hidden="true" />
            )}
            <span>{auto.available ? "The autopilot has a plan for this." : sentence(`No autopilot: ${auto.reason ?? "it has no plan for this"}`)}</span>
          </p>
        ) : null}
      </section>
    </>
  );
}

// ------------------------------------------------------------------------ setup --

function SetupPane({ builder, catalog, draft }: { builder: Builder; catalog: Catalog; draft: Draft }) {
  const robot = (draft.robot as Entry | undefined) ?? {};
  const world = (draft.world as Entry | undefined) ?? {};
  const head = typeof robot.head === "string" ? robot.head : typeof robot.head === "object" && robot.head ? String((robot.head as Entry).type ?? "gripper") : "gripper";
  const gravity = typeof world.gravity === "string" ? world.gravity : world.gravity === undefined ? "" : "custom";
  const put = (path: string, value: Json | undefined, typing = false) => builder.change(setValue(draft, path, value), typing);
  const setHead = (type: string) => {
    if (typeof robot.head === "object" && robot.head) put("robot.head", { ...(robot.head as Entry), type });
    else put("robot.head", type);
  };

  return (
    <>
      <section className="block">
        <div className="block-label">Scenario</div>
        <Row label="Name">
          <TextInput label="Scenario name" value={String(draft.name ?? "")} invalid={(t) => t.trim() === ""} onCommit={(t) => put("name", t.trim())} />
        </Row>
        <Row label="About" tall hint="One or two sentences shown with the scenario">
          <TextInput label="About" area value={String(draft.description ?? "")} placeholder="What happens here, in a sentence or two" onCommit={(t) => put("description", t.trim() || undefined)} />
        </Row>
        {builder.file ? (
          <p className="form-note file-note">
            Saved as you go to <code>{builder.file.replace(/^\/(Users|home)\/[^/]+/, "~")}</code>. An agent or a text editor can work on the same file.
          </p>
        ) : null}
      </section>

      <section className="block">
        <div className="block-label">Robot</div>
        <Row label="Tool head" hint="What the arm carries when this scenario is loaded">
          <Pick label="Tool head" value={head} options={catalog.heads.map((h) => ({ value: h.type, label: h.title, hint: h.summary }))} onCommit={setHead} />
        </Row>
        <p className="form-about">{catalog.heads.find((h) => h.type === head)?.summary}</p>
        <Row label="Arm" hint="Leave it open and either arm can be chosen when it runs">
          <Pick
            label="Arm"
            value={typeof robot.arm === "string" ? robot.arm : ""}
            options={[{ value: "", label: "Either arm" }, ...catalog.arms.map((a) => ({ value: a.arm, label: a.title }))]}
            onCommit={(v) => put("robot.arm", v || undefined)}
          />
        </Row>
        <Row label="Strength" hint="How strong the motors are, as a multiple of the arm as it comes">
          <NumberInput label="Strength" value={asNumber(robot.strength)} unit="×" step={0.25} min={0.05} placeholder="1" onCommit={(v) => put("robot.strength", v === null || v === 1 ? undefined : v)} />
        </Row>
        <Row label="Speed" hint="How fast the joints may turn, as a multiple of the arm as it comes">
          <NumberInput label="Speed" value={asNumber(robot.speed)} unit="×" step={0.25} min={0.05} placeholder="1" onCommit={(v) => put("robot.speed", v === null || v === 1 ? undefined : v)} />
        </Row>
      </section>

      <section className="block">
        <div className="block-label">World</div>
        <Row label="Gravity">
          <Pick
            label="Gravity"
            value={gravity}
            options={[{ value: "", label: "Earth" }, ...catalog.gravity.filter((g) => g !== "earth" && g !== "none").map((g) => ({ value: g, label: capital(g) }))]}
            onCommit={(v) => put("world.gravity", v && v !== "custom" ? v : undefined)}
          />
        </Row>
        <Row label="Table top" hint="What the table is made of: it sets how things slide on it">
          <Pick
            label="Table top"
            value={typeof world.table === "string" ? world.table : ""}
            options={[{ value: "", label: "As it comes" }, ...catalog.materials.map((m) => ({ value: m.key, label: m.title, hint: m.note }))]}
            onCommit={(v) => put("world.table", v || undefined)}
          />
        </Row>
      </section>
    </>
  );
}

// -------------------------------------------------------------------- the inspector --

type InspectorProps = {
  builder: Builder;
  tab: BuildTab;
  onTab: (tab: BuildTab) => void;
  selected: string | null;
  onSelect: (name: string | null) => void;
  bodies: SceneBody[];
  poses: Poses;
  headName: string;
  onDelete: (name: string) => void;
  onDuplicate: (name: string) => void;
  onSize: (size: string) => void;
};

/** The right-hand panel while building: the picked part, the goals, the setup. */
export function BuildInspector({ builder, tab, onTab, selected, onSelect, bodies, poses, headName, onDelete, onDuplicate, onSize }: InspectorProps) {
  const { catalog, draft, outline } = builder;
  const row = rowOf(outline, selected);
  const titles = useMemo(() => new Map((catalog?.types ?? []).map((t) => [t.type, t.title])), [catalog]);
  // An empty table has no goals yet, and nobody needs telling.
  const empty = draft ? objectsOf(draft).length === 0 : true;
  const known = builder.warnings.filter((w) => !(empty && w.path === "goals"));
  const physics = (builder.check?.warnings ?? []).filter((w) => !(empty && w.path === "goals") && !builder.warnings.some((v) => v.message === w.message));

  if (!catalog || !draft) {
    return (
      <div className="inspector-body">
        <section className="block">
          <div className="block-label">Build</div>
          <p className="form-about">
            {catalog ? "Start a new scenario on the left, or make a copy of the one that is loaded, and its parts, goals and setup are edited here." : "Loading the parts catalog."}
          </p>
        </section>
      </div>
    );
  }

  const goalCount = goalsOf(draft).length;
  // One row for an entry that makes several: the first of them stands for all.
  const rows = outline.filter((r, i) => outline.findIndex((q) => q.path === r.path) === i);

  return (
    <>
      <header className="inspector-head">
        <Segmented
          label="Build"
          options={[
            { value: "part", label: "Parts" },
            { value: "goals", label: goalCount ? `Goals ${goalCount}` : "Goals" },
            { value: "setup", label: "Setup" },
          ]}
          value={tab}
          onChange={onTab}
        />
      </header>
      <div className="inspector-body">
        <Problems title={builder.broken ? "The file does not load" : "Not saved yet"} tone="danger" items={builder.problems} outline={outline} onSelect={onSelect} onGoals={tab === "goals" ? undefined : () => onTab("goals")} />
        <Problems title="Worth a look" tone="warning" items={[...known, ...physics]} outline={outline} onSelect={onSelect} onGoals={tab === "goals" ? undefined : () => onTab("goals")} />

        {tab === "part" ? (
          row ? (
            <>
              <button type="button" className="back-link" onClick={() => onSelect(null)}>
                All parts
              </button>
              <PartForm
                key={row.path}
                builder={builder}
                catalog={catalog}
                draft={draft}
                row={row}
                body={bodies.find((b) => b.name === row.name)}
                poses={poses}
                headName={headName}
                onSelect={onSelect}
                onDelete={() => onDelete(row.name)}
                onDuplicate={() => onDuplicate(row.name)}
                onSize={onSize}
              />
            </>
          ) : (
            <section className="block">
              <div className="block-label">On the table</div>
              {rows.length === 0 ? (
                <p className="form-about">Nothing yet. Pick a part on the left and it lands on the table, where it can be dragged about.</p>
              ) : (
                <ul className="outline">
                  {rows.map((r) => {
                    const n = outline.filter((q) => q.path === r.path).length;
                    return (
                      <li key={r.path}>
                        <button type="button" onClick={() => onSelect(r.name)}>
                          <span className="mono">{n > 1 ? `${r.name} +${n - 1}` : r.name}</span>
                          <span>{titles.get(r.type) ?? r.type}</span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              )}
            </section>
          )
        ) : tab === "goals" ? (
          <GoalsPane builder={builder} catalog={catalog} draft={draft} />
        ) : (
          <SetupPane builder={builder} catalog={catalog} draft={draft} />
        )}
      </div>
    </>
  );
}
