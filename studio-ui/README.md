# RobotSim Studio

The web UI for RobotSim: a real-time 3D view of the simulated world, a list of scenarios
to load, a handle for driving the tool by hand (mouse, keyboard or game controller),
what every object is made of and whether the tool can pick it up, live telemetry, joint
control and an activity log. React, TypeScript and Vite, with three.js for the 3D view.

From the repo root, `./run` starts the simulator and Studio together and opens the
browser. To run the two halves yourself:

```bash
python -m robotsim.daemon      # from the repo root, in another terminal
npm install
npm run dev                    # http://localhost:5173
```

Studio connects to `ws://127.0.0.1:8765` on its own when the daemon is running. It checks
the daemon's protocol version when it connects and says so if the two do not match
(usually a daemon left running from before an update).

## Using it

In the 3D view, drag empty space to orbit, scroll to zoom and right-drag to pan.

**Scenarios.** Click the scenario's name at the top left, or press `/`, to open the list:
the bundled scenarios by group, then "Your scenarios", the files in the project's
`scenarios/` folder. Type to search: the row whose name matches best is highlighted and
`Enter` loads it. A file with a mistake is listed with its first problem and cannot be
loaded until it is fixed. Studio follows the loaded file: save a change and the world is
rebuilt, unless a run or a hand-driven task is under way, in which case a notice offers
to load it.

**Objects.** Hover over a thing for its name; click it for what it is: type, material,
weight, size, and whether the mounted tool can pick it up, with the simulator's reason
when it cannot ("It weighs 5.30 kg and the pads can hold about 3.14 kg of steel.").
`Escape` clears the selection.

**Tool heads.** Every scenario names its own head. The **Tool head** menu mounts another
one (gripper, suction cup, magnet, welding torch, pusher) on the same scene, to try what
each can and cannot do.

**Runs.** The orange button starts the autopilot, pauses it and resumes it. A paused run
is frozen: nothing moves until it is resumed, and `.` moves it on one step. The bar
beside the button says what the autopilot is doing, and the goals list shows which goals
are true right now. **Agent file** runs a Python agent from `examples/agents/` instead.
It is called on every simulator step, as the benchmark calls it, so what you watch is
the run the benchmark scores.

## Driving by hand

Choose **Manual**. A handle appears on the tool:

| To | Drag | Keys | Controller |
| --- | --- | --- | --- |
| Slide over the table | The tool itself | `W` `A` `S` `D` or the arrow keys | Left stick |
| Raise or lower | The arrow beside it | `E` up, `Q` down | Right stick, up and down |
| Turn about the vertical | The ring | `Z` and `C` | Right stick, left and right |
| Switch the tool on or off | The orange button | `Space` | `A` (Xbox), `✕` (PlayStation), `B` (Switch) |
| Move slowly | | `Shift` with any of the above | Hold `LB` / `L1` / `L`, or use the D-pad |
| Go above the selected thing | **Above ...** | `F` | `X` / `□` / `Y` |
| Select the next thing | Click it | `N` | `Y` / `△` / `X` |
| Go home | **Home** | `H` | `B` / `○` / `A` |
| Reset the world | The reset button | `Shift` + `R` | `Menu` / `Options` / `+` |

The slide keys and the left stick follow the camera: away from you is always away. The
ring snaps when a gripper's fingers are square with what is under them. The handle turns
amber when the request is out of reach or the arm has stopped against something.

The switch is whatever the head has: the gripper closes, the suction cup draws a vacuum,
the magnet powers up, the torch strikes its arc. The pusher has none.

A game controller works once it is plugged in or paired and one of its buttons has been
pressed: any pad the browser reports with the standard layout. That first press only
wakes it up: a browser shows a controller to a page from then on, and Studio does not
take it for Run, Home or Reset. The key legend then shows that controller's own button
names, and goes back to the keyboard's when a key is used.
Where the controller and the browser can, it buzzes once when the tool takes hold of
something, harder on a protective stop, and when the task is done.

The bar at the bottom says what the simulator measured:

- "As low as it goes" once the tool is at its lowest point.
- "Holding the hammer" while the head really has it: both fingers squeezing, the cup
  sealed, the magnet carrying. "Vacuum on, nothing sealed" or "Magnet on, holding
  nothing" when it is on with nothing to show for it, and the reason when there is one.
- "Closing" while a gripper's fingers are on their way, and "Closed on nothing" only once
  they have met with nothing between them. Fingers that stand part of the way open, as
  the autopilot leaves them after letting go in a tray, read "Partly open".
- "The hammer is resting on the table" once something you were carrying has been set
  down. Hold `Q` and the arm places it and stops by itself.
- "Stopped against the bin" after a protective stop.
- "Leading the cabinet: 6.0 of 14.0 cm" while the gripper holds the handle of a drawer
  or a door and pulls it along its travel.
- "Welding the seam, 40% fused" while the arc is on a seam, and "off the seam" when it
  is not.

Outside manual mode `Space` (or the controller's first button) is the orange button:
run, pause, resume, run again.

## Scripts

| Script | Does |
| --- | --- |
| `npm run dev` | Dev server with hot reload |
| `npm run build` | Type-check and build to `dist/` |
| `npm run lint` | ESLint |
| `npm run preview` | Serve the built `dist/` |

## Source layout

| File | What it holds |
| --- | --- |
| `src/App.tsx` | The screen and its logic: connection, runs, panels, shortcuts |
| `src/ScenarioBrowser.tsx` | The scenario list: groups, search, files with problems |
| `src/components.tsx` | Small presentational pieces |
| `src/useManualDrive.ts` | Manual control: turns handle drags, held keys and sticks into `sim.target.pose` goals |
| `src/useGamepad.ts` | Reads a game controller: sticks, buttons, button names per family, rumble |
| `src/tool.ts` | What each head is called and what it is doing, in words |
| `src/pose.ts` | The little geometry manual control needs (tool heading, grasp alignment) |
| `src/viewport/SceneRenderer.ts` | The three.js scene: geometry and materials from `sim.scene.get`, pose interpolation, lighting, weld beads and the arc, the wrist camera |
| `src/viewport/ManualGizmo.ts` | The drag handle on the tool: pad, arrow and ring, hit testing and dragging |
| `src/viewport/Viewport3D.tsx` | React wrapper around the renderer |
| `src/simClient.ts`, `src/types.ts` | JSON-RPC over WebSocket and payload shapes |
| `src/format.ts` | Number and text formatting |
| `src/index.css` | Design tokens, dark and light |
| `src/App.css` | Layout and component styles |

## Design rules

The interface follows a few rules on purpose. Keep to them when adding to it.

- One neutral gray family and one accent (orange). Green, amber and red only ever mean
  success, warning and error.
- Depth comes from a lighter surface, not from borders. A panel gets a border only when
  it needs separating from what is behind it.
- The 3D view is the subject. Controls float over it or sit quietly beside it.
- One typeface (Inter). Numbers use tabular figures; monospace is for code and file names.
- Icons come from Phosphor at 16 px. Do not draw new ones by hand.
- Text is sentence case, 12 to 15 px, with one number per panel allowed to be large.
- Say a thing once. A control that explains itself does not also get a caption.
- The screen reports what the simulator measured, never what a controller intended.
  "Holding" appears only while the head really holds the object, "resting" only once the
  object is down, and distances are measured between the things they name. A status that
  shows for one frame is still a claim: check what the bar says all the way through a
  flow, not only at its end.

The UI holds no simulator state of its own. The protocol is in
[`../docs/PROTOCOL.md`](../docs/PROTOCOL.md).
