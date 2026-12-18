import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { RpcError } from "../simClient";
import type { SimClient } from "../simClient";
import { errorText } from "../format";
import type { ScenarioList } from "../types";
import { blankScenario, fileName } from "./draft";
import type { Catalog, Draft, OutlineRow, Problem } from "./draft";

/** What the simulator found when it built the scenario by itself (sim.scenario.check). */
export type CheckReply = {
  ok: boolean;
  errors: Problem[];
  warnings: Problem[];
  autopilot?: { available: boolean; reason?: string };
  objects?: { name: string; type: string; mass?: number; what?: string }[];
};

type ReadReply = { key: string; scenario: Draft; editable: boolean; file: string | null; outline: OutlineRow[]; errors?: Problem[]; warnings?: Problem[] };
type WriteReply = { ok: boolean; key?: string; file?: string; errors: Problem[]; warnings: Problem[]; outline?: OutlineRow[] };

export type SaveState = "saved" | "saving" | "unsaved";

const USER = "my/";
const HISTORY = 120;
/** Typing in a field saves when it pauses, not on every key. */
const SAVE_AFTER = 160;

type Options = {
  client: SimClient;
  /** Building is switched on and a simulator is connected. */
  active: boolean;
  /** The scenario the simulator has loaded. */
  scenarioKey: string;
  robotKey: string;
  library: ScenarioList | null;
  /** Build the world again from a scenario. Resolves false if it did not load. */
  load: (key: string) => Promise<boolean>;
  refreshList: () => Promise<void>;
  onError: (text: string) => void;
  onNote: (text: string) => void;
};

/**
 * A scenario being built. The draft on screen is the JSON of a file in the scenarios
 * folder: every change is checked by the simulator, written to that file, and the
 * world is built again from it. A change the simulator refuses is not written, and
 * says why; the file keeps the last scenario that loads.
 */
export function useBuilder({ client, active, scenarioKey, robotKey, library, load, refreshList, onError, onNote }: Options) {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [key, setKey] = useState<string | null>(null);
  const [file, setFile] = useState<string | null>(null);
  const [outline, setOutline] = useState<OutlineRow[]>([]);
  const [problems, setProblems] = useState<Problem[]>([]);
  const [warnings, setWarnings] = useState<Problem[]>([]);
  const [check, setCheck] = useState<CheckReply | null>(null);
  const [saving, setSaving] = useState<SaveState>("saved");
  const [broken, setBroken] = useState(false);
  const [sizes, setSizes] = useState<Record<string, Record<string, string[]>>>({});
  const [past, setPast] = useState<Draft[]>([]);
  const [future, setFuture] = useState<Draft[]>([]);

  const draftRef = useRef<Draft | null>(null);
  const keyRef = useRef<string | null>(null);
  const waiting = useRef<Draft | null>(null);
  const busy = useRef(false);
  const timer = useRef(0);
  const checkTimer = useRef(0);
  const checkTurn = useRef(0);
  const sizesAsked = useRef(new Set<string>());
  const loadRef = useRef(load);
  const robotRef = useRef(robotKey);
  useEffect(() => {
    loadRef.current = load;
    robotRef.current = robotKey;
  }, [load, robotKey]);

  // ---- the catalog, once per connection ----
  useEffect(() => {
    if (!active || catalog) return;
    let gone = false;
    client
      .call<Catalog>("sim.catalog.get", { full: true })
      .then((c) => !gone && setCatalog(c))
      .catch((e) => !gone && onError(`The parts catalog did not load: ${errorText(e)}`));
    return () => {
      gone = true;
    };
  }, [active, catalog, client, onError]);

  const adopt = useCallback((next: Draft | null, k: string | null) => {
    draftRef.current = next;
    keyRef.current = k;
    setDraft(next);
    setKey(k);
  }, []);

  const runCheck = useCallback(() => {
    window.clearTimeout(checkTimer.current);
    const turn = (checkTurn.current += 1);
    checkTimer.current = window.setTimeout(() => {
      const k = keyRef.current;
      if (!k || busy.current || waiting.current) return;
      client
        .call<CheckReply>("sim.scenario.check", { key: k, robot_key: robotRef.current }, 20000)
        .then((r) => {
          if (turn === checkTurn.current && k === keyRef.current) setCheck(r);
        })
        .catch(() => undefined);
    }, 450);
  }, [client]);

  // ---- open the loaded scenario for editing, if it is a file of the user's ----
  const open = useCallback(
    async (k: string) => {
      if (!k.startsWith(USER)) {
        adopt(null, null);
        setFile(null);
        setOutline([]);
        setProblems([]);
        setBroken(false);
        setWarnings([]);
        setCheck(null);
        return;
      }
      try {
        const r = await client.call<ReadReply>("sim.scenario.read", { key: k });
        // The same file as the draft on screen: nothing to take over (it was our own save).
        if (keyRef.current === k && JSON.stringify(draftRef.current) === JSON.stringify(r.scenario)) return;
        const sameFile = keyRef.current === k;
        adopt(r.scenario, k);
        setFile(r.file);
        setOutline(r.outline);
        // A file somebody else left with a mistake in it: say what, as for a change of our own.
        setProblems(r.errors ?? []);
        setWarnings(r.warnings ?? []);
        setBroken((r.errors ?? []).length > 0);
        setSaving((r.errors ?? []).length > 0 ? "unsaved" : "saved");
        if (!sameFile) {
          setPast([]);
          setFuture([]);
        }
        runCheck();
      } catch (e) {
        onError(`${k} could not be opened for editing: ${errorText(e)}`);
        adopt(null, null);
      }
    },
    [client, adopt, runCheck, onError],
  );

  useEffect(() => {
    if (!active) return;
    // A save of ours changes nothing here: the key is the same and so is the file.
    if (busy.current || waiting.current) return;
    void open(scenarioKey);
  }, [active, scenarioKey, open]);

  /** The file changed on disk (an agent or an editor wrote it): take it over. */
  const reread = useCallback(async () => {
    if (busy.current || waiting.current || !keyRef.current) return false;
    const before = draftRef.current;
    await open(keyRef.current);
    return draftRef.current !== before;
  }, [open]);

  // ---- saving: one write at a time, always the newest draft ----
  const flush = useCallback(async () => {
    if (busy.current) return;
    const next = waiting.current;
    const k = keyRef.current;
    if (!next || !k) return;
    waiting.current = null;
    busy.current = true;
    try {
      const r = await client.call<WriteReply>("sim.scenario.write", { name: k.slice(USER.length), scenario: next });
      if (!r.ok) {
        setProblems(r.errors);
        setSaving("unsaved");
      } else {
        setProblems([]);
        setBroken(false);
        setWarnings(r.warnings);
        if (r.outline) setOutline(r.outline);
        if (!waiting.current) {
          // Physics may still refuse what reads well: then the world before stays, and the reason shows.
          const ok = await loadRef.current(k);
          setSaving(ok ? "saved" : "unsaved");
          runCheck();
        }
      }
    } catch (e) {
      setSaving("unsaved");
      onError(`Not saved: ${errorText(e)}`);
    } finally {
      busy.current = false;
      if (waiting.current) void flush();
    }
  }, [client, runCheck, onError]);

  const save = useCallback(
    (next: Draft, at = SAVE_AFTER) => {
      waiting.current = next;
      setSaving("saving");
      window.clearTimeout(timer.current);
      timer.current = window.setTimeout(() => void flush(), at);
    },
    [flush],
  );

  /** Make a change. `typing` is a change that further typing will soon replace. */
  const change = useCallback(
    (next: Draft, typing = false) => {
      const before = draftRef.current;
      if (!before || !keyRef.current) return;
      if (JSON.stringify(before) === JSON.stringify(next)) return;
      setPast((p) => [...p, before].slice(-HISTORY));
      setFuture([]);
      draftRef.current = next;
      setDraft(next);
      save(next, typing ? 420 : SAVE_AFTER);
    },
    [save],
  );

  const undo = useCallback(() => {
    const before = draftRef.current;
    if (!before || past.length === 0) return;
    const back = past[past.length - 1];
    setPast(past.slice(0, -1));
    setFuture((f) => [before, ...f]);
    draftRef.current = back;
    setDraft(back);
    save(back, 0);
  }, [past, save]);

  const redo = useCallback(() => {
    const before = draftRef.current;
    if (!before || future.length === 0) return;
    const [again, ...rest] = future;
    setFuture(rest);
    setPast((p) => [...p, before]);
    draftRef.current = again;
    setDraft(again);
    save(again, 0);
  }, [future, save]);

  // ---- new files ----
  const taken = useMemo(
    () => (library?.scenarios ?? []).filter((s) => s.key.startsWith(USER)).map((s) => s.key.slice(USER.length)),
    [library],
  );

  const start = useCallback(
    async (scenario: Draft, title: string) => {
      const name = fileName(title, taken);
      try {
        const r = await client.call<WriteReply>("sim.scenario.write", { name, scenario, overwrite: false });
        if (!r.ok || !r.key) {
          onError(`${title} could not be made: ${r.errors[0]?.message ?? "the simulator refused it"}`);
          return false;
        }
        adopt(scenario, r.key);
        setFile(r.file ?? null);
        setOutline(r.outline ?? []);
        setProblems([]);
        setWarnings(r.warnings);
        setCheck(null);
        setPast([]);
        setFuture([]);
        setSaving("saved");
        await refreshList();
        await loadRef.current(r.key);
        runCheck();
        onNote(`Made ${title.toLowerCase()}: scenarios/${name}.json`);
        return true;
      } catch (e) {
        onError(e instanceof RpcError ? e.message : errorText(e));
        return false;
      }
    },
    [client, taken, adopt, refreshList, runCheck, onError, onNote],
  );

  /** A new scenario with an arm, a table and nothing else. */
  const create = useCallback(
    (title: string) => start(blankScenario(title.trim() || "My scenario", catalog?.format ?? "0.4"), title.trim() || "My scenario"),
    [start, catalog],
  );

  /** A copy of a bundled scenario, to change. */
  const copy = useCallback(
    async (from: string, title: string) => {
      try {
        const r = await client.call<ReadReply>("sim.scenario.read", { key: from });
        const { group: _group, order: _order, ...rest } = r.scenario;
        void _group;
        void _order;
        const name = `${title} (copy)`;
        return await start({ ...rest, name }, name);
      } catch (e) {
        onError(e instanceof RpcError ? e.message : errorText(e));
        return false;
      }
    },
    [client, start, onError],
  );

  // ---- sizes of sized parts, asked for when a part of that type is first looked at ----
  const wantSizes = useCallback(
    (type: string) => {
      if (sizesAsked.current.has(type)) return;
      sizesAsked.current.add(type);
      client
        .call<{ sizes: Record<string, string[]> }>("sim.catalog.sizes", { type })
        .then((r) => setSizes((s) => ({ ...s, [type]: r.sizes })))
        .catch(() => sizesAsked.current.delete(type));
    },
    [client],
  );

  /** The sizes of a type now, asking the simulator if they are not known yet. */
  const sizesNow = useCallback(
    async (type: string) => {
      if (sizes[type]) return sizes[type];
      try {
        const r = await client.call<{ sizes: Record<string, string[]> }>("sim.catalog.sizes", { type });
        sizesAsked.current.add(type);
        setSizes((s) => ({ ...s, [type]: r.sizes }));
        return r.sizes;
      } catch {
        return {};
      }
    },
    [client, sizes],
  );

  useEffect(
    () => () => {
      window.clearTimeout(timer.current);
      window.clearTimeout(checkTimer.current);
    },
    [],
  );

  return {
    catalog,
    draft,
    key,
    file,
    outline,
    problems,
    warnings,
    check,
    saving,
    sizes,
    wantSizes,
    sizesNow,
    change,
    undo,
    redo,
    canUndo: past.length > 0,
    canRedo: future.length > 0,
    create,
    copy,
    reread,
    /** The file on disk does not load as it is (somebody else wrote it that way). */
    broken,
  };
}

export type Builder = ReturnType<typeof useBuilder>;
