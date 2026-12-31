"""Run one course-v1 episode or replay the recorded evaluation panel."""

import argparse
import csv
from pathlib import Path

from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from cnn_fsm import make_policy

PANEL = Path(__file__).resolve().parent / "results" / "episodes.csv"


def evaluate(policy, task, profile, seed, quick):
    bench = make_cookie_benchmark(task, profile=profile, protocol="course-v1")
    if not quick:
        return bench.run_episode(policy, seed).to_dict()

    # Historical screening mode. Keep changes local to this benchmark instance.
    env = bench.create_env(render_cameras=True)
    act = policy.act
    steps = hold = 0

    def tick(obs, task):
        nonlocal steps, hold
        action = act(obs, task)
        env.render_cameras = False
        steps += 1
        hold = hold + 1 if policy.phase_name == "HOLD" else 0
        if hold >= 60:
            bench.max_steps = steps
        return action

    policy.act = tick
    try:
        return bench.run_episode(policy, seed, env=env).to_dict()
    finally:
        policy.act = act
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="2x5")
    parser.add_argument("--profile", default="basic")
    parser.add_argument("--seed", type=int, default=7990001)
    parser.add_argument(
        "--all",
        action="store_true",
        help="Replay all 110 cases instead of a single case",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Initial RGB only, stop after 60 HOLD steps",
    )
    parser.add_argument("--output", type=Path, default=Path("run.csv"))
    args = parser.parse_args()
    with PANEL.open() as f:
        panel = [(r["task"], r["profile"], int(r["seed"])) for r in csv.DictReader(f)]
    cases = panel if args.all else [(args.task, args.profile, args.seed)]
    policy = make_policy()
    wins = 0
    total = 0.0
    with args.output.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "task",
                "profile",
                "seed",
                "success",
                "score",
                "maximum",
                "fraction",
                "quick",
            ]
        )
        for i, (task, profile, seed) in enumerate(cases, 1):
            result = evaluate(policy, task, profile, seed, args.quick)
            success = int(result["success"] and not result.get("safety_reason"))
            score, maximum = result["score"], result["max_score"]
            wins += success
            total += score / maximum
            writer.writerow(
                [
                    task,
                    profile,
                    seed,
                    success,
                    score,
                    maximum,
                    score / maximum,
                    args.quick,
                ]
            )
            f.flush()
            print(
                f"[{i}/{len(cases)}] {task} {profile} {seed} success={success} score={score}/{maximum} "
                f"overall={wins}/{i} ({wins / i:.2%}) mean_fraction={total / i:.2%}",
                flush=True,
            )


if __name__ == "__main__":
    main()
