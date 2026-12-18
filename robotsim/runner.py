"""Run an agent on a scenario and watch it.

    python -m robotsim.runner --scenario sort_bolts
    python -m robotsim.runner --scenario pick_place_v0 --agent-path examples/agents/pick_place_agent.py
    python -m robotsim.runner --scenario scenarios/my_cell.json --record runs/my_cell.jsonl

``--scenario`` is a built-in task, a scenario from the library, ``my/<name>``
for one in the scenarios folder, or the path of a scenario file
(``python -m robotsim scenarios`` lists them). Without ``--agent-path`` the
scenario's own autopilot drives.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from typing import Any, Dict, Optional

from .env import RobotEnv, EnvConfig
from .recording import EpisodeRecorder

SCENARIO_HELP = ("A built-in task (reach_cube_v0, pick_place_v0, stack_v0), a library scenario such as sort_bolts, "
                 "my/<name> from the scenarios folder, or the path of a scenario file")


class AutopilotAgent:
    """An agent that hands the controls to the scenario's own autopilot."""

    def reset(self, obs: Dict[str, Any], info: Dict[str, Any]) -> None:
        self.ik = info["tools"]["ik"]
        self.controller = info["tools"]["autopilot"]()
        if self.controller is None:
            raise RuntimeError(f"{info['scenario']} has no autopilot for this robot. "
                               "Give an agent of your own with --agent-path.")

    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        joints, gripper = self.controller.step(obs, self.ik)
        return {"joint_positions": joints, "gripper": gripper}


def load_agent_from_path(path: str):
    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    # Let agent files `import robotsim...` even when run from another directory.
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    spec = importlib.util.spec_from_file_location("user_agent", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec from {path}")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore

    if not hasattr(mod, "Agent"):
        raise RuntimeError("Agent file must define a class named `Agent`")

    return mod.Agent()


def load_agent(path: Optional[str]):
    """The agent in a file, or the scenario's own autopilot when no file is given."""
    return load_agent_from_path(path) if path else AutopilotAgent()


def explain(exc: BaseException) -> str:
    """Why a scenario could not be loaded, in words for the terminal."""
    if isinstance(exc, KeyError) and exc.args:
        return str(exc.args[0])
    return str(exc)


def main():
    ap = argparse.ArgumentParser(description="RobotSim runner")
    ap.add_argument("--agent-path", type=str, default=None,
                    help="A file with an Agent class (default: the scenario's own autopilot)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None,
                    help="Simulator steps to run in all, over as many episodes as fit "
                         "(default: the scenario's own step limit, and at least 5000)")
    ap.add_argument("--scenario", type=str, default="reach_cube_v0", help=SCENARIO_HELP)
    ap.add_argument("--robot", type=str, default="six_axis_arm",
                    help="Arm to load: six_axis_arm | ur5_like (a scenario that names its arm keeps it)")
    ap.add_argument("--head", type=str, default=None,
                    help="Mount another head: gripper | suction | magnet | welder | pusher")
    ap.add_argument("--record", type=str, default=None,
                    help="Record the first episode to this .jsonl file (see robotsim.replay)")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--hold", action="store_true", help="Keep window open after run ends")
    args = ap.parse_args()

    from .spec import SpecError

    config = EnvConfig(
        gui=not args.headless,
        realtime=args.realtime,
        timestep=1.0 / 240.0,
        sim_substeps=1,
        use_self_collision=False,
        enable_single_step_render=True,
        scenario=args.scenario,
        robot_key=args.robot,
        head=args.head,
    )
    env = None
    recorder = None
    try:
        try:
            agent = load_agent(args.agent_path)
            env = RobotEnv(config)
            obs = env.reset(seed=args.seed)
            info = env.agent_info(args.seed)
            if hasattr(agent, "reset"):
                agent.reset(obs, info)
        except (SpecError, KeyError, FileNotFoundError, RuntimeError, ValueError) as exc:
            print(explain(exc), file=sys.stderr)
            sys.exit(2)

        recorder = EpisodeRecorder(args.record, env, args.seed) if args.record else None
        episode = 0
        ep_steps = 0
        ep_return = 0.0

        # Long enough by default to see one episode through, whatever the scenario's time limit is.
        total = args.steps if args.steps is not None else max(5000, int(env.scenario.max_steps))
        for _ in range(total):
            action = agent.act(obs)
            obs, reward, done, step_info = env.step(action)
            ep_steps += 1
            ep_return += float(reward)
            if recorder is not None:
                recorder.record(action, obs, reward, done, step_info)

            if done:
                print(f"episode {episode}: success={bool(step_info.get('success', False))} "
                      f"steps={ep_steps} return={ep_return:.3f}")
                if recorder is not None:
                    recorder.close()
                    print(f"recorded {recorder.path}")
                    recorder = None
                episode += 1
                ep_steps = 0
                ep_return = 0.0
                obs = env.reset(seed=args.seed)
                if hasattr(agent, "reset"):
                    agent.reset(obs, env.agent_info(args.seed))

        if args.hold and (not args.headless):
            input("Simulation finished. Press Enter to exit...")

    except KeyboardInterrupt:
        pass
    finally:
        if recorder is not None:
            recorder.close()
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
