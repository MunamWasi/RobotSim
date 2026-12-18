"""Benchmark an agent over many seeded episodes (headless).

    python -m robotsim.bench --scenario sort_bolts --episodes 20
    python -m robotsim.bench --agent-path examples/agents/pick_place_agent.py \\
        --scenario pick_place_v0 --episodes 20

Prints a per-episode table and a summary (success rate, mean steps), and can
write the results as JSON and/or record every episode for replay. Without
``--agent-path`` the scenario's own autopilot is what gets scored.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

from .env import RobotEnv, EnvConfig
from .recording import EpisodeRecorder, recording_name
from .runner import SCENARIO_HELP, explain, load_agent
from .scenarios import scenario_key


def run_episode(env: RobotEnv, agent, seed: int, max_steps: Optional[int] = None,
                record_path: Optional[str] = None) -> Dict[str, Any]:
    """Run one episode to termination and return its result summary."""
    obs = env.reset(seed=seed)
    if hasattr(agent, "reset"):
        agent.reset(obs, env.agent_info(seed))

    limit = int(max_steps) if max_steps else int(env.scenario.max_steps)
    recorder = EpisodeRecorder(record_path, env, seed) if record_path else None

    steps = 0
    total = 0.0
    success = False
    table_contact_steps = 0
    step_info: Dict[str, Any] = {}
    try:
        for _ in range(limit):
            action = agent.act(obs)
            obs, reward, done, step_info = env.step(action)
            steps += 1
            total += float(reward)
            success = success or bool(step_info.get("success", False))
            table_contact_steps += int(bool(step_info.get("table_contact", False)))
            if recorder is not None:
                recorder.record(action, obs, reward, done, step_info)
            if done:
                break
    finally:
        if recorder is not None:
            recorder.close()

    goals = obs.get("goals") or []
    return {
        "seed": seed,
        "success": bool(success),
        "steps": steps,
        "return": total,
        "goals_met": sum(1 for g in goals if g.get("met")),
        "goals": len(goals),
        "table_contact_steps": table_contact_steps,
        "recording": record_path,
    }


def run_benchmark(agent_path: Optional[str], scenario: Any, episodes: int = 10, seed: int = 0,
                  robot_key: str = "six_axis_arm", max_steps: Optional[int] = None,
                  record_dir: Optional[str] = None, verbose: bool = True,
                  head: Optional[str] = None) -> Dict[str, Any]:
    """Score an agent (``agent_path=None``: the scenario's own autopilot) over ``episodes`` seeds."""
    env = RobotEnv(EnvConfig(gui=False, scenario=scenario, robot_key=robot_key, head=head))
    agent = load_agent(agent_path)
    key = scenario_key(scenario)
    results: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    try:
        if verbose:
            print(f"{'seed':>6} {'success':>8} {'steps':>7} {'goals':>7} {'return':>12}")
        for i in range(episodes):
            s = seed + i
            rec = os.path.join(record_dir, recording_name(key, s)) if record_dir else None
            r = run_episode(env, agent, s, max_steps=max_steps, record_path=rec)
            results.append(r)
            if verbose:
                goals = f"{r['goals_met']}/{r['goals']}" if r["goals"] else "-"
                print(f"{r['seed']:>6} {str(r['success']):>8} {r['steps']:>7} {goals:>7} {r['return']:>12.3f}")
        key = env.scenario.key if env.scenario is not None else key
        arm = env.config.robot_key
        mounted = env.head.key
    finally:
        env.close()

    n = len(results)
    wins = [r for r in results if r["success"]]
    summary = {
        "agent": agent_path or "autopilot",
        "scenario": key,
        "robot_key": arm,
        "head": mounted,
        "episodes": n,
        "successes": len(wins),
        "success_rate": (len(wins) / n) if n else 0.0,
        "mean_steps": (sum(r["steps"] for r in results) / n) if n else 0.0,
        "mean_steps_success": (sum(r["steps"] for r in wins) / len(wins)) if wins else None,
        "mean_return": (sum(r["return"] for r in results) / n) if n else 0.0,
        "wall_seconds": time.perf_counter() - t0,
        "results": results,
    }
    if verbose:
        print(f"\n{key}: {summary['successes']}/{n} succeeded "
              f"({100.0 * summary['success_rate']:.0f}%), mean steps {summary['mean_steps']:.0f}, "
              f"{summary['wall_seconds']:.1f}s")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark a RobotSim agent")
    ap.add_argument("--agent-path", type=str, default=None,
                    help="A file with an Agent class (default: the scenario's own autopilot)")
    ap.add_argument("--scenario", type=str, default="reach_cube_v0", help=SCENARIO_HELP)
    ap.add_argument("--robot", type=str, default="six_axis_arm")
    ap.add_argument("--head", type=str, default=None,
                    help="Mount another head: gripper | suction | magnet | welder | pusher")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0, help="First seed; episode i uses seed+i")
    ap.add_argument("--max-steps", type=int, default=None, help="Override the scenario step limit")
    ap.add_argument("--json", type=str, default=None, help="Write the full results to this file")
    ap.add_argument("--record-dir", type=str, default=None, help="Record every episode here")
    ap.add_argument("--min-success", type=float, default=None,
                    help="Exit non-zero if the success rate is below this (0..1); handy in CI")
    args = ap.parse_args()

    from .spec import SpecError
    try:
        summary = run_benchmark(args.agent_path, args.scenario, episodes=args.episodes, seed=args.seed,
                                robot_key=args.robot, max_steps=args.max_steps,
                                record_dir=args.record_dir, head=args.head)
    except (SpecError, KeyError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(explain(exc), file=sys.stderr)
        sys.exit(2)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"wrote {args.json}")
    if args.min_success is not None and summary["success_rate"] < args.min_success:
        sys.exit(1)


if __name__ == "__main__":
    main()
