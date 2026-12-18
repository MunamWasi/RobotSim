import { useEffect, useRef } from "react";
import { thingSummary } from "../format";
import { SceneRenderer } from "./SceneRenderer";
import type { GizmoHint, ViewportTheme } from "./SceneRenderer";
import type { SceneBody, SceneDesc, Welds } from "../types";

type Props = {
  scene: SceneDesc | null;
  /** Seams and beads, in a scene that has something to weld. */
  welds: Welds | null;
  /** The thing the inspector is about. */
  selected: string | null;
  theme: ViewportTheme;
  /** Show the handle for driving the tool by hand. */
  manual: boolean;
  /** Receives the renderer once WebGL is up, and null when it goes away. */
  onReady: (renderer: SceneRenderer | null) => void;
  onUserOrbit: () => void;
  /** A thing in the world was clicked, or empty space was (null). */
  onPick: (name: string | null) => void;
  /** Building a scenario: things can be dragged across the table. */
  building?: boolean;
  /** The part of the table the arm reaches, outlined while building. */
  reach?: { x: number[]; y: number[] } | null;
  onBuildDrop?: (name: string, x: number, y: number) => void;
};

/** The live 3D view. Drag to orbit, scroll to zoom, right-drag to pan, click a thing to inspect it. */
export function Viewport3D({ scene, welds, selected, theme, manual, onReady, onUserOrbit, onPick, building = false, reach = null, onBuildDrop }: Props) {
  const hostRef = useRef<HTMLDivElement>(null);
  const tipRef = useRef<HTMLDivElement>(null);
  const rendererRef = useRef<SceneRenderer | null>(null);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    let renderer: SceneRenderer;
    try {
      renderer = new SceneRenderer(host);
    } catch {
      host.dataset.failed = "true";
      return;
    }
    rendererRef.current = renderer;

    // The label that follows the pointer: over the handle it says what a drag
    // does, over a thing it says what the thing is. It moves on every pointer
    // event, so it is written straight to the DOM.
    const show = (text: string | null, x: number, y: number) => {
      const tip = tipRef.current;
      if (!tip) return;
      if (!text) {
        tip.dataset.shown = "false";
        return;
      }
      const box = host.getBoundingClientRect();
      tip.textContent = text;
      tip.style.transform = `translate(${Math.round(x - box.left + 14)}px, ${Math.round(y - box.top + 16)}px)`;
      tip.dataset.shown = "true";
    };
    renderer.onManualHint = (hint: GizmoHint | null) => show(hint ? hint.text : null, hint?.x ?? 0, hint?.y ?? 0);
    renderer.onObjectHover = (body: SceneBody | null, x: number, y: number) => {
      host.dataset.pointing = body ? "true" : "false";
      show(body ? thingSummary(body) : null, x, y);
    };

    onReady(renderer);
    return () => {
      rendererRef.current = null;
      onReady(null);
      renderer.dispose();
    };
  }, [onReady]);

  useEffect(() => {
    const renderer = rendererRef.current;
    if (renderer) renderer.onUserOrbit = onUserOrbit;
  }, [onUserOrbit]);

  useEffect(() => {
    const renderer = rendererRef.current;
    if (renderer) renderer.onObjectPick = onPick;
  }, [onPick]);

  useEffect(() => {
    rendererRef.current?.setTheme(theme);
  }, [theme]);

  useEffect(() => {
    rendererRef.current?.setScene(scene);
  }, [scene]);

  // After the scene: seams and beads hang on the parts they belong to.
  useEffect(() => {
    rendererRef.current?.setWelds(welds);
  }, [scene, welds]);

  useEffect(() => {
    rendererRef.current?.setSelected(selected);
  }, [scene, selected]);

  useEffect(() => {
    rendererRef.current?.setManual(manual);
  }, [manual]);

  useEffect(() => {
    const renderer = rendererRef.current;
    if (renderer) renderer.onBuildDrop = onBuildDrop ?? null;
  }, [onBuildDrop]);

  // After the scene: the outline lies on the table of the scene that is shown.
  useEffect(() => {
    rendererRef.current?.setBuilding(building, reach);
    if (hostRef.current) hostRef.current.dataset.building = building ? "true" : "false";
  }, [scene, building, reach]);

  return (
    <div className="viewport" ref={hostRef}>
      <div className="viewport-tip" ref={tipRef} data-shown="false" role="status" />
      <div className="viewport-fallback">
        <strong>3D view unavailable</strong>
        <span>This browser could not start WebGL. Turn on hardware acceleration and reload.</span>
      </div>
    </div>
  );
}
