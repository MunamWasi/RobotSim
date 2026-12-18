# Testing RobotSim

A complete pass takes about half an hour. Parts 1 to 4 are automated and need no display.
Parts 5 to 7 are things to look at. Parts 8 and 9 are optional: one needs a coding agent,
the other an Anthropic account.

Run every command from the repository root.

What was checked before this release, and what was not:

- Part 1 passes on Linux with Python 3.9 and 3.13, and on macOS 15 on an Apple M4 with
  Python 3.9. Parts 2 to 4 were run on Linux; on the Mac, `check --solve`, the scenario
  list and the MCP server's tool list were tried as well.
- Every line of part 6 was done in Chrome on the page `./run` opens, against a running
  simulator and without a graphics card: expect yours to be smoother.
- Part 8: Claude carried out the request given there through the MCP server alone, and
  Claude Code 2.1 connected to the server. A conversation inside Claude Code was not run.
- Not checked: the PyBullet window of part 5 (it needs a display), a real game controller
  (part 7 was done with a simulated one) and the LLM agent against the live API (part 9).
  A report on any of these, or on part 8 in Claude Code, is welcome.

## 0. Set up

You need Python 3.9 or newer and Node 20.19 or newer (`python3 --version`, `node --version`).

`./run` sets everything up by itself the first time it is used, whichever part you start
with. To do it by hand instead:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip          # older pip cannot do the editable install below
pip install -e ".[dev]"
```

The first install can take a few minutes while PyBullet compiles.

Check: `.venv/bin/python -c "import robotsim; print(robotsim.__version__)"` prints `0.6.0`.

## 1. Automated tests

```bash
./run test           # everything: 716 tests, about 6 minutes on an Apple M4
./run test quick     # leaves out the long simulator runs: 665 tests, about 3 minutes
```

Expect every test to pass. What each file covers:

| File | Covers |
| --- | --- |
| `test_kinematics.py` | Forward kinematics against the physics engine, IK round trips, reach of the whole workspace on both arms, unreachable targets, arm postures |
| `test_geometry.py` | Volume, balance point and inertia of every shape against a count of points, how far a shape reaches, what a line of sight meets |
| `test_grasp.py` | The gripper holds by friction only: grasp, lift, release, fast moves while holding. Closing beside, above or on top of the cube picks nothing up, and fingers that are still travelling are never reported as closed |
| `test_magnet.py` | What a magnet holds: steel only, a flat plate better than a ball, more on the Moon. What the checker passes is then really lifted (slow) |
| `test_pick_place.py`, `test_stack.py` | The basic tasks on several seeds and both arms, with a proper grip each time |
| `test_sdk.py` | The catalog, weight from material and shape, the file format, the message for every kind of mistake, every example in the guide, the Python builder, scenario files in the folder, every part with its settings and the sizes it comes in (for the parts panel) |
| `test_check.py` | What `check` finds in the simulator: things put in the same place, things that tip or fall, reach, what the motors can lift, robots designed in the file, pictures, and every object type standing still where its example puts it |
| `test_cli.py` | Every command: its text and its JSON, and the exit code when something is wrong |
| `test_mcp.py` | The MCP server: with and without a handshake, the nine tools, bad requests, a slip in an argument, and the server as a real process on stdio |
| `test_hardware.py` | Fasteners and tools in real sizes: how a size is read (`M8`, `1/4-20`, `#8`) and what a wrong one is told, well-known dimensions (wrench and key sizes, washers), every part in every size built, weights against real parts, each part resting still, a nut and a washer sliding down a bolt of their size and not one of another size, what the gripper and the magnet really lift and what the check refuses, the arm putting a washer and a nut on a stud (slow) |
| `test_library.py` | Every bundled scenario loads without a warning, and the autopilot completes it (slow) |
| `test_manual_guard.py` | Driving by hand: pressing on something is one calm stop however long the key is held, a carried cube is set down and not pressed, joint sliders respect all of it |
| `test_manual_moves.py` | **Above ...**: a hammer is taken where it balances and carried level, the move goes over what stands in the way, both tools go into the tray |
| `test_manual_tools.py` | By hand with every head: a drawer and a door led by the handle, a button, a lever, the magnet, the suction cup, a seam welded at the right speed and one welded too fast |
| `test_service.py` | The daemon as Studio uses it: the scenario list, a file that is followed as it changes, heads swapped in, an agent file that runs as the benchmark runs it, what Build mode does (a scenario read, written, refused when it has a mistake, and checked), and which pages may connect |
| `test_daemon_ws.py` | A real daemon over WebSocket: an autopilot run and its result, a pause that freezes the world, manual pose control, the camera, agent mode |
| `test_bench_replay.py` | Benchmark, record and replay with every head, all camera views |
| `test_primitives_llm.py` | Motion primitives and the LLM planner loop with a scripted model (no network) |
| `test_false_alarms.py` | The warnings NumPy gives on an Apple M4 for arithmetic that is fine: found where they occur, hidden only there, and a product that really overflows still warns everywhere else |

Any file also runs alone: `./run test tests/test_grasp.py`. The tests never read your
own `scenarios/` folder, so a file of yours, or a mistake in one, does not change them.

## 2. The scenario tools

These are the commands an agent uses, typed by hand.

```bash
./run scenarios                    # 25 scenarios in nine groups, and your own once you have some
./run catalog                      # every object type, material, tool head and goal
./run catalog drawer               # every setting of one of them
./run validate sort_bolts
./run check sort_bolts --solve
```

`validate` prints `ok  Bolts into the bin: 4 objects` and the goals as a sentence.
`check --solve` builds the world, lets it settle, lets the autopilot try, and ends with
lines such as:

```text
  Autopilot: has a plan
  Solved in 23.94 s of simulated time.
```

Now a scenario of your own:

```bash
./run new my_cell                  # writes scenarios/my_cell.json: the example, named "My cell"
./run check my/my_cell --solve     # the same report as above, exit code 0
./run render my/my_cell -o my_cell.png
```

- [ ] `my_cell.png` shows the arm with the magnet, the bin and three bolts on the table.

Then make three mistakes on purpose, one at a time, in `scenarios/my_cell.json`. After
each, run `./run check my/my_cell --solve`, and put the file back before the next.

- [ ] Change `"type": "bolt"` to `"type": "bolts"`. The answer names the place and the fix,
      and nothing is built:

      ```text
      error  objects[1].type: There is no object type called "bolts".
               Did you mean 'bolt'? Types: box, ball, cylinder, ...
      1 error. Nothing was loaded.
      ```

- [ ] Change `"head": "magnet"` to `"head": "suction"`. The file loads, with a warning for
      each bolt that says what would work instead, and the report ends:

      ```text
      warning  goals[0]: The suction cup cannot pick up bolt1: it has no flat top for the cup to seal on.
               A gripper or a magnet head could: "robot": {"head": "gripper"}.
      ...
        Autopilot: no plan: the suction cup cannot pick up bolt1: it has no flat top for the cup to
        seal on.
        Not solved: there was nothing for the autopilot to try.
      ```

- [ ] Change `"x": [0.4, 0.62]` to `"x": [1.0, 1.1]`. Each bolt is listed as `out of
      reach`, the autopilot gives up without harm, and the goals that are still not true
      are listed:

      ```text
      warning  objects[1]: The arm cannot get above bolt1 at (1.03, 0.01) with the tool pointing down.
      ...
        Not solved: could not get above bolt3: it is out of reach
      ```

Each of the three exits with code 1 (`echo $?`), so a script or an agent can tell.

## 3. Benchmarks

Without `--agent-path` the benchmark scores the autopilot.

```bash
./run bench --scenario sort_bolts --episodes 5
./run bench --scenario tidy_the_bench --episodes 5 --robot ur5_like
./run bench --scenario butt_weld --episodes 3
./run bench --agent-path examples/agents/magnet_sort_agent.py --scenario sort_bolts --episodes 5
./run bench --agent-path examples/agents/pick_place_agent.py  --scenario stack_v0 --episodes 10
./run bench --agent-path examples/agents/random_agent.py      --scenario pick_place_v0 --episodes 3 --max-steps 500
```

Each prints one row per seed (seed, success, steps, goals, return) and a summary such as
`sort_bolts: 5/5 succeeded (100%), mean steps 5837, 33.0s`. Expect every episode of the
first five commands to succeed and `0/3 succeeded (0%)` for the random agent. The
simulator is deterministic, so step counts repeat from run to run on the same machine;
they can differ a little between machines.

## 4. Record and replay

```bash
./run bench --scenario palletize --episodes 4 --record-dir runs/
./run replay runs/palletize_seed0003.jsonl --headless
```

Expect a line such as

```text
replayed 5360 steps of palletize (seed 3): success=True max_object_deviation=0.000001 m
```

and exit code 0. A recording carries its scenario. Replay applies the recorded actions
again and fails if any object ends up more than a millimetre from where the recording
has it, or if the result differs.

## 5. The simulator window

These open the PyBullet window. Close it or press Ctrl+C to stop.

```bash
./run runner --scenario tidy_the_bench --realtime
```

- [ ] The arm moves in straight lines at a believable speed, with no snapping.
- [ ] It takes the hammer by its handle next to the head, carries it level and sets it down
      in the tray, then does the same with the screwdriver.
- [ ] Nothing floats or jumps to the hand: the fingers visibly close on what they carry.
- [ ] The terminal prints `episode 0: success=True ...`, then the scene resets and repeats.

```bash
./run runner --scenario sort_bolts --realtime --robot ur5_like
./run replay runs/palletize_seed0003.jsonl --realtime    # the recording from part 4
```

- [ ] The other arm carries three bolts to the bin under its magnet.
- [ ] The replay shows three cartons lifted by their tops onto the pallet.

## 6. Studio

```bash
./run
```

It starts the simulator and Studio and opens http://localhost:5173 (or the next free
port, which it prints). Add `--gui` if you also want the PyBullet window.

Work through this list.

**Connect**

- [ ] Studio connects by itself: the dot at the bottom left turns green, and "Tidy the
      bench" appears: the arm on its table with a hammer, a screwdriver and a tray.
- [ ] Stop `./run` with Ctrl+C. The view shows "Connect to a simulator". Start `./run`
      again: the page it opens connects by itself, and the page from before connects
      when you press **Connect**.

**The 3D view**

- [ ] Everything is smooth and shaded, with soft shadows. Nothing looks pixelated.
- [ ] Drag empty space to orbit, scroll to zoom toward the pointer, right-drag to pan.
- [ ] **Top**, **Side** and **Front** glide the camera to those views. **Perspective**
      returns it.
- [ ] The "Wrist camera" picture at the top right looks down from the camera on the head.
      The camera button beside the view buttons hides and shows it.
- [ ] Hover over a thing: a tip names it. Click it: an **Object** block on the right says
      what it is made of, what it weighs, its size, and whether this head can pick it up.

**Scenarios**

- [ ] Click the scenario's name at the top left, or press `/`. A list opens: nine groups
      of bundled scenarios, each row with its head and what happens in it, and **Your
      scenarios** with the folder they are read from.
- [ ] Type `weld`: the list narrows to "Butt weld". Type `pick and place`: the row with
      that name is highlighted, though others match too. `Enter` loads the highlighted
      row, the arrow keys move it, `Esc` closes the list.
- [ ] Reload the page: the scenario that was open is open again.

**Autopilot, one scenario for each head**

For each: pick the scenario, press **Run** (or `Space`), and watch the bar at the bottom,
the block for the head on the right, and **Goals**.

- [ ] "Tidy the bench" (gripper). The bar reads "Picking up the hammer", "Lifting the
      hammer", "Carrying the hammer to the tray", "Putting the hammer down", then the same
      for the screwdriver. State reads "Closing", then "Holding the hammer" with a finger
      gap of 2.2 cm and a grip force between 15 and 20 N; after the hammer is put down,
      "Opening", "Partly open" and "Open". The hammer hangs level. Goals go from "0 of 2
      done" to 2, and the bar shows a green tick and "Complete in ... s".
- [ ] "Bolts into the bin" (magnet). State reads "Magnet off", then "Holding bolt 1" and
      so on. Three bolts end in the bin.
- [ ] "Load the pallet" (suction cup). State reads "Vacuum on, nothing sealed" on the way
      down and "Holding carton 1" once the cup has sealed on the top of the carton.
- [ ] "Butt weld" (welding torch). The bar reads "Welding the left plate to the right
      plate", State counts "Welding the seam, ...% fused", and a bead is drawn along the
      seam as the torch passes. Activity ends with "the left plate and the right plate
      are welded".
- [ ] "Control panel" (pusher). "Pressing the button", then "Flipping the lever". State
      reads "No switch: it pushes with its tip".
- [ ] "Put it away" (gripper and a fixture). "Opening the cabinet" with State "Holding
      the handle of the cabinet", the block goes in, "Closing the cabinet".
- [ ] "Dominoes". One push, and Activity lists six dominoes falling in order.

**Pause and step**

- [ ] During any run press `Space`: the bar adds ", paused" and the button reads
      **Resume**. Nothing moves while it is paused, however long you wait: a domino
      caught in the middle of its fall stays there.
- [ ] Press `.` (or the button beside Resume): the step counter goes up by exactly one.
- [ ] **Resume** continues the same run. After "Complete" the button reads **Run again**
      once the arm has finished its move, and it resets and runs the same layout.
- [ ] In "Bolts into the bin" press the shuffle button beside **Layout**: the bolts are
      somewhere else. Run: Complete.
- [ ] Change the arm under **Robot** to "UR5-like arm". Run: Complete.

**Tool heads**

- [ ] In "Bolts into the bin" open the head menu under **Robot** and choose "Suction
      cup". The head changes and the menu marks it "(swapped in)". Click a bolt: the
      Object block reads "Cannot pick it up" and "It has no flat top for the cup to seal
      on." Choose the magnet again.

**Your own scenario files**

- [ ] With `scenarios/my_cell.json` from part 2 in place, the list shows "My cell" under
      **Your scenarios**. Open it and press **Run**: Complete.
- [ ] Leave it open, change `"count": 3` to `"count": 5` in the file and save. Studio
      builds the new world by itself and Activity says its file changed.
- [ ] Break the file (`"type": "bolts"`) and save. The world on screen stays as it was, a
      notice says the file did not load and why, and the list shows the file with a
      warning sign and its first problem. Put it right and save: the notice goes.

**Build a scenario**

- [ ] At the top left choose **Build**. The left panel offers **New scenario** and, for a
      bundled scenario, **Edit a copy**. The right panel says to start one.
- [ ] **New scenario**, name it "Nut on a bolt", **Create**. The table is empty, a dashed
      outline shows what the arm reaches, the bar reads "Saved · 0 parts, 0 goals", and
      `scenarios/nut_on_a_bolt.json` exists.
- [ ] Under **Add a part** the groups add up to 96 parts. Search `hex bolt` and click
      "Hex bolt": a bolt lands on the table and its form opens on the right. Set **Size**
      to M12, **Pose** to Standing, tick **Fixed**, and change **Name** to `stud`. After
      each change the bar reads "Saved" again and **As built** describes an M12 bolt.
- [ ] Add a "Hex nut": its size is already M12. Drag it over the table: it follows the
      pointer, and when you let go the world is rebuilt with it there and **Position**
      shows the new place. `Ctrl`+`Z` puts it back, `Shift`+`Ctrl`+`Z` moves it again.
- [ ] With the nut selected: `]` turns it by 15 degrees, the arrow keys move it by 1 cm,
      `Ctrl`+`D` makes a second one beside it, `Delete` removes that one.
- [ ] **Goals**, **Add a goal**, "On". The goal reads Object `hex_nut`, Support `stud`,
      the tab reads "Goals 1", and below it says whether the autopilot has a plan.
- [ ] **Setup**: choose the Magnet as the tool head. The head on the arm changes.
- [ ] **Try it**. Studio is in Run with your scenario. Press **Run**: the magnet takes the
      nut, sets it over the bolt, and the bar reads "Complete in ... s" (about 8).
- [ ] Back in **Build**, select the nut and set **How many** to 4, then **Stands** to
      "Scattered, new in each layout". Four nuts lie about, the goal now reads `hex_nut*`.
      **Try it**, **Run**: all four end on the bolt, or the run says which did not.
- [ ] A mistake is not saved. Select the bolt, choose **Another size…** under Size and
      type `M9`. The bar turns to a warning, **Not saved yet** on the right says there is
      no M9 and names the nearest sizes, and the file still says M12. `Ctrl`+`Z`: "Saved".
- [ ] Open "Washer and nut" from the scenario list while in Build and press **Edit a
      copy**: "Washer and nut (copy)" opens for editing, with its parts and both goals,
      and `scenarios/washer_and_nut_copy.json` exists. The bundled one is unchanged.
- [ ] Edit the open file in a text editor (add an object) and save: Studio takes the
      change over, and the list under **Parts** shows the new object.

**Agent file**

- [ ] In "Bolts into the bin" set Control to **Agent file** and choose
      `magnet_sort_agent.py`. Run: the magnet switches on over each bolt and the run ends
      "Complete in ... s", in about 17 simulated seconds.

**Manual control**

- [ ] In "Tidy the bench" set Control to **Manual**. A handle appears on the gripper and
      the left panel lists what to drag and which keys to hold.
- [ ] Drag the gripper itself: it slides over the table and the arm follows. Drag the
      arrow beside it: it goes up and down. Drag the ring: the fingers turn.
- [ ] Hold `W` `A` `S` `D`, `Q` `E`, `Z` `C`: the same moves from the keyboard. With
      `Shift` they are slow and fine.
- [ ] Drag the gripper far off the table: the handle turns amber, the bar says "Out of
      reach" and the arm waits at the closest pose it can make.
- [ ] A pick by hand. Click the hammer, then **Above hammer** (or `F`): the gripper goes
      over the handle next to the head, fingers turned across it. Hold `Q` until the arm
      stops by itself: "As low as it goes". Press `Space`: "Holding the hammer". Hold `E`:
      the hammer comes up level.
- [ ] Set it down. Click the tray, **Above tray**, and hold `Q`. The arm slows and stops
      by itself: "The hammer is resting on the tray". Keep holding `Q`: nothing more
      happens. Press `Space`: the first goal is ticked.
- [ ] The same from the keyboard alone: `N` selects the next thing, `F` goes above it.
      Put the screwdriver in the tray too: "Complete in ... s".
- [ ] Shut the fingers on air with `Space`: the bar reads "Closing", then "Closed on
      nothing".
- [ ] A drawer. Open "Put it away", choose **Manual**, press `N` until the cabinet is
      selected, then `F`. Hold `Q`: the open hand comes down to the handle and no
      further: "At the handle of the cabinet". Press `Space`: "Holding the handle of the
      cabinet". Hold `S`: the drawer comes out and the bar counts "Leading the cabinet:
      ... of 14.0 cm". `Space` lets go.
- [ ] The protective stop. Open "Pick and place", choose **Manual**, press `F` to go
      above the cube and `Space` to shut the fingers. Hold `Q`: the shut fingers come
      down on the cube, the arm stops, backs off a little, and the bar says "Stopped
      against the cube". Keep holding `Q`: it stays put, and the cube has not moved.
      Hold `E` and the warning clears.
- [ ] Press `H` to go home, then drag the **J2** slider on the right all the way to the
      right. The arm stops before it is pressed into the table: "Stopped against the
      table".

**Keys, themes, errors**

- [ ] `Space` is the orange button. `Shift`+`R` resets. `.` steps once while paused.
      `/` opens the scenario list.
- [ ] **Raw state** at the top right shows the observation as JSON, updating.
- [ ] The sun or moon button at the top left switches between dark and light.
- [ ] Narrow the browser window. The panels stack and nothing overlaps.

## 7. A game controller

This part was only ever done with a simulated controller. The mapping is the browser's
standard layout, which Xbox, PlayStation and Switch Pro controllers report.

- [ ] Plug in or pair the controller, bring the Studio tab to the front and press any
      button on it. Activity says "Controller connected" with its name, and nothing else
      happens: that press only wakes it up.
- [ ] Choose **Manual**. The key list on the left now shows that controller's own button
      names, and the bar says "Steer the gripper with the sticks".
- [ ] Left stick: slide over the table. Right stick up and down: raise and lower. Right
      stick left and right: turn. Hold `LB` / `L1`, or use the D-pad, for fine moves.
- [ ] `A` / `✕` switches the tool, `X` / `□` goes above the selected thing, `Y` / `△`
      selects the next one, `B` / `○` goes home.
- [ ] Where the controller and the browser support it, it buzzes when the tool takes hold
      of something, harder when the arm stops against something, and when the task is
      done.
- [ ] Press a key on the keyboard, such as `E`: the key list shows keys again. Move a
      stick: it shows the controller's buttons again.

## 8. With an AI agent (optional)

The scenario tools are also served to coding agents over the Model Context Protocol.
The server is covered by `tests/test_mcp.py`, and the official MCP client library
(`@modelcontextprotocol/sdk` 1.32) connected to it and called all nine tools. Claude Code
2.1 listed the server from `.mcp.json` as waiting for approval, and connected to the same
command when it was registered by hand (`claude mcp list` says `Connected`).

The request in step 4 below was also carried out by Claude with nothing but the server's
tools: it read the guide and the catalog, and the first scenario it wrote was valid, was
completed by the autopilot in `check`, and was listed and run by Studio after `save`. A
whole conversation inside Claude Code was not run before this release.

By hand, without an agent:

```bash
printf '{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n' | ./run mcp
```

- [ ] It prints one line of JSON that lists nine tools: `guide`, `catalog`, `example`,
      `validate`, `check`, `render`, `save`, `scenarios`, `read`.

With Claude Code:

1. Run `./run` once first, so the Python environment exists, and leave Studio open.
2. If the folder has no `.mcp.json` (`ls -a` shows it), make it:
   `cp docs/mcp.json .mcp.json`.
3. Open this folder in Claude Code. It reads `.mcp.json` and asks whether to use the
   `robotsim` server: approve it.
4. Ask for a scenario in your own words, for example: "Make a cell where a magnet sorts
   steel nuts from aluminium bolts. Bin on the left, parts scattered on the right."

- [ ] The agent reads the guide or the catalog, writes a scenario, and runs `validate`
      and `check` on it until both are clean.
- [ ] A file appears in `scenarios/`, and Studio lists it under **Your scenarios**.
- [ ] Open it in Studio and press **Run**: the autopilot does what you asked for.

Any other agent that can run commands can do the same with `./run`; `AGENTS.md` tells it
how.

## 9. LLM agent (optional, uses your Anthropic account)

Needs Python 3.10 or newer. If `.venv` was made with 3.9, make another environment with
a newer Python and install into that one. Not run against the live API before this
release; the planner loop is covered offline by `tests/test_primitives_llm.py`.

```bash
.venv/bin/pip install -e ".[llm]"
ant auth login                 # or: export ANTHROPIC_API_KEY=...
./run bench --agent-path examples/agents/llm_agent.py --scenario stack_v0 --episodes 2
```

Expect lines such as `[llm] pick({"object": "cube"}) -> ok: holding 'cube'`, then
`[llm] place_on(...) -> ok`, and `2/2 succeeded`. Each episode makes a few billed API
calls. Without credentials it stops with an authentication error and makes no calls.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `./run: Permission denied` | Run `chmod +x run` once, or start it with `bash run`. |
| `pip install -e .` fails with "setup.py not found" | Old pip. Run `pip install --upgrade pip`. |
| PyBullet fails to build | Install a C++ compiler: Xcode command line tools on macOS (`xcode-select --install`), `build-essential` on Linux. |
| Studio says it could not reach the simulator | It is not running, or the address on the connect screen does not match its `--port`. |
| Studio says the simulator is a different version | A simulator from before an update is still running. Stop it with Ctrl+C in its terminal and start `./run` again. |
| The view says "3D view unavailable" | The browser has WebGL turned off. Enable hardware acceleration in its settings and reload. |
| `./run` says the port is in use | Another program has port 8765. `./run` stops a simulator it left behind by itself; for anything else, stop it or use `./run --port 8766` and enter that address on Studio's connect screen. |
| A scenario of yours is listed with a warning sign | The file has a mistake. The row shows the first one; `./run validate my/<name>` lists them all with what to write instead. |
| The autopilot gives up on your scenario | `./run check my/<name> --solve` says why. A scenario the autopilot cannot do can still be right: drive it by hand, or write an agent. |
| The controller does nothing | Press a button on it with the Studio tab in front: a browser only shows a controller to a page after that. |
| Claude Code does not offer the `robotsim` tools | The folder needs a `.mcp.json` (`cp docs/mcp.json .mcp.json`). Start Claude Code in this folder and approve the server when it asks; `/mcp` shows its state, and `claude mcp reset-project-choices` makes it ask again. Run `./run` once first so that `.venv` exists. |
| `RuntimeWarning: divide by zero encountered in matmul` (or `overflow`, `invalid value`) on an Apple M4 | NumPy older than 2.3.1 says this there about matrix products that are fine, and Python 3.9 and 3.10 cannot install a newer one. RobotSim hides these warnings once it is loaded, and its tests do the same. If your own tests show them, hand pytest the same filter: `tests/conftest.py` shows how. |
| No PyBullet window | You passed `--headless` to the runner, or did not pass `--gui` to `./run`. |
| `No module named robotsim` when running an agent | Use `./run bench` and `./run runner`, or activate the venv first. |
| `npm run dev` fails on an old Node | Vite needs Node 20.19 or newer. |
| The robot looks wrong after editing `scripts/build_robots.py` | Re-run `.venv/bin/python scripts/build_robots.py`, restart the simulator and reset. |

## Reporting a problem

Include the command, the full output, your OS, `python3 --version`, and for Studio the
browser and the text in the Activity panel. For a scenario, attach its file. If a
benchmark seed fails, record it with `--record-dir runs/` and attach the `.jsonl` file:
it replays exactly.
