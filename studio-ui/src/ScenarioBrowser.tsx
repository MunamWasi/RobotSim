import { useEffect, useMemo, useRef, useState } from "react";
import { MagnifyingGlassIcon, WarningCircleIcon } from "@phosphor-icons/react";
import { HEAD_TITLES } from "./tool";
import type { ScenarioEntry, ScenarioList } from "./types";

type Props = {
  list: ScenarioList;
  /** The scenario that is loaded. */
  current: string;
  onPick: (key: string) => void;
  onClose: () => void;
};

type Section = { group: string; entries: ScenarioEntry[] };

function matches(entry: ScenarioEntry, terms: string[]) {
  if (terms.length === 0) return true;
  const text = [
    entry.display_name,
    entry.description,
    entry.group,
    entry.key,
    entry.head ? HEAD_TITLES[entry.head] : "",
    ...(entry.goals ?? []),
  ]
    .join(" ")
    .toLowerCase();
  return terms.every((t) => text.includes(t));
}

/**
 * The row a search points at before any arrow key: the scenario whose name is
 * what was typed, then one whose name starts with it or holds every word, and
 * only then the first row that matches by its group or description. With
 * nothing typed it is the scenario that is loaded.
 */
function bestMatch(rows: ScenarioEntry[], query: string, current: string) {
  const typed = query.trim().toLowerCase();
  if (!typed) return rows.some((e) => e.key === current) ? current : (rows[0]?.key ?? "");
  const terms = typed.split(/\s+/);
  const name = (e: ScenarioEntry) => e.display_name.toLowerCase();
  const found =
    rows.find((e) => name(e) === typed || e.key.toLowerCase() === typed) ??
    rows.find((e) => name(e).startsWith(typed)) ??
    rows.find((e) => terms.every((t) => name(e).includes(t))) ??
    rows[0];
  return found?.key ?? "";
}

/** What a broken file says is wrong with it, shortest useful form. */
function firstProblem(entry: ScenarioEntry) {
  const p = entry.problems?.find((q) => q.level !== "warning") ?? entry.problems?.[0];
  if (!p) return "This file does not load.";
  return p.path ? `${p.path}: ${p.message}` : p.message;
}

/**
 * Every scenario there is, in its groups, with a search field. It opens over
 * the stage; arrow keys move, Enter loads, Escape closes.
 */
export function ScenarioBrowser({ list, current, onPick, onClose }: Props) {
  const [query, setQuery] = useState("");
  // The row the arrow keys or the pointer chose, and the search it was chosen under.
  const [pointed, setPointed] = useState({ query: "", key: current });
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);

  const sections = useMemo<Section[]>(() => {
    const terms = query.toLowerCase().split(/\s+/).filter(Boolean);
    const out: Section[] = [];
    for (const group of list.groups) {
      const entries = list.scenarios.filter((s) => (s.group ?? "") === group && matches(s, terms));
      if (entries.length > 0 || (group === list.user_group && terms.length === 0)) out.push({ group, entries });
    }
    return out;
  }, [list, query]);

  const flat = useMemo(() => sections.flatMap((s) => s.entries).filter((e) => e.ok !== false), [sections]);

  useEffect(() => {
    inputRef.current?.focus();
  }, []);

  // The highlighted row is always one of those listed. Typing moves it to the best match for what
  // was typed, so that a name and Enter load that scenario; a row chosen since then stays chosen.
  const active =
    pointed.query === query && flat.some((e) => e.key === pointed.key) ? pointed.key : bestMatch(flat, query, current);

  useEffect(() => {
    listRef.current?.querySelector<HTMLElement>('[data-active="true"]')?.scrollIntoView({ block: "nearest" });
  }, [active]);

  function onKey(e: React.KeyboardEvent) {
    if (e.key === "Escape") {
      e.preventDefault();
      onClose();
      return;
    }
    if (e.key === "Enter") {
      e.preventDefault();
      if (active) onPick(active);
      return;
    }
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    if (flat.length === 0) return;
    const at = flat.findIndex((x) => x.key === active);
    const next = e.key === "ArrowDown" ? Math.min(flat.length - 1, at + 1) : Math.max(0, at - 1);
    setPointed({ query, key: flat[next].key });
  }

  const folder = list.user_dir.replace(/^\/(Users|home)\/[^/]+/, "~");

  return (
    <div className="browser-scrim" onPointerDown={onClose}>
      <div className="browser" role="dialog" aria-label="Scenarios" onPointerDown={(e) => e.stopPropagation()} onKeyDown={onKey}>
        <label className="browser-search">
          <MagnifyingGlassIcon size={16} aria-hidden="true" />
          <input
            ref={inputRef}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search scenarios"
            aria-label="Search scenarios"
            spellCheck={false}
          />
          <kbd>Esc</kbd>
        </label>

        <div className="browser-list" ref={listRef}>
          {sections.length === 0 ? <p className="browser-empty">Nothing matches “{query}”.</p> : null}
          {sections.map((section) => (
            <section key={section.group}>
              <header className="browser-group">
                <span>{section.group}</span>
                {section.group === list.user_group ? <span className="mono">{folder}</span> : null}
              </header>
              {section.entries.length === 0 ? (
                <p className="browser-empty">
                  Scenarios you make show up here. Switch to <strong>Build</strong> at the top left to put one together from
                  the parts catalog, ask an agent to write one, or start with <code>./run new my_cell</code>. Studio follows
                  the files in this folder as they change.
                </p>
              ) : null}
              {section.entries.map((entry) => {
                const broken = entry.ok === false;
                return (
                  <button
                    key={entry.key}
                    type="button"
                    className="browser-row"
                    data-active={entry.key === active}
                    data-current={entry.key === current}
                    disabled={broken}
                    title={
                      broken
                        ? entry.problems?.map((p) => `${p.path ? `${p.path}: ` : ""}${[p.message, p.hint].filter(Boolean).join(" ")}`).join("\n")
                        : undefined
                    }
                    onPointerMove={() => !broken && setPointed({ query, key: entry.key })}
                    onClick={() => onPick(entry.key)}
                  >
                    <span className="browser-name">
                      {broken ? <WarningCircleIcon className="tone-warning" size={14} weight="fill" aria-hidden="true" /> : null}
                      {entry.display_name}
                    </span>
                    <span className="browser-head">{entry.head ? HEAD_TITLES[entry.head] : ""}</span>
                    <span className={broken ? "browser-about tone-warning" : "browser-about"}>
                      {broken ? firstProblem(entry) : entry.description || entry.instruction || ""}
                    </span>
                  </button>
                );
              })}
            </section>
          ))}
        </div>
      </div>
    </div>
  );
}
