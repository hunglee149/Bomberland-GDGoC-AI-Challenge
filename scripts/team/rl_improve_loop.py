import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


RESULT_RE = re.compile(
    r"^(?P<name>\w+)\s+obj=\s*(?P<objective>-?\d+(?:\.\d+)?)\s+"
    r"rank0=\s*(?P<rank0>\d+)/(?P<matches>\d+)\s+"
    r"avg_rank=(?P<avg_rank>\d+(?:\.\d+)?)\s+"
    r"survive=(?P<survive>\d+(?:\.\d+)?)\s+"
    r"k/b/i/bm=(?P<kills>\d+(?:\.\d+)?)/(?P<boxes>\d+(?:\.\d+)?)/"
    r"(?P<items>\d+(?:\.\d+)?)/(?P<bombs>\d+(?:\.\d+)?)"
)


def run_command(cmd):
    print("$", " ".join(str(part) for part in cmd), flush=True)
    proc = subprocess.run(
        [str(part) for part in cmd],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    print(proc.stdout, end="", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}")
    return proc.stdout


def parse_results(output):
    results = {}
    for line in output.splitlines():
        match = RESULT_RE.match(line.strip())
        if not match:
            continue
        data = match.groupdict()
        name = data.pop("name")
        parsed = {
            "objective": float(data["objective"]),
            "rank0": int(data["rank0"]),
            "matches": int(data["matches"]),
            "avg_rank": float(data["avg_rank"]),
            "survive": float(data["survive"]),
            "kills": float(data["kills"]),
            "boxes": float(data["boxes"]),
            "items": float(data["items"]),
            "bombs": float(data["bombs"]),
        }
        results[name] = parsed
    return results


def evaluate(args):
    output = run_command(
        [
            sys.executable,
            "-u",
            "scripts/team/tune_rule_agent.py",
            "--episodes-per-suite",
            args.eval_episodes_per_suite,
            "--seed",
            args.seed,
            "--suites",
            *args.suites,
            "--candidates",
            "rule_only",
            "hybrid_rl",
        ]
    )
    results = parse_results(output)
    if "rule_only" not in results or "hybrid_rl" not in results:
        raise RuntimeError("Could not parse benchmark results")
    return results


def train_one_cycle(args, load_model, output_model, cycle_seed):
    cmd = [
        sys.executable,
        "-u",
        "scripts/team/train_narrow_rl.py",
        "--episodes",
        args.train_episodes,
        "--max-steps",
        args.max_steps,
        "--seed",
        cycle_seed,
        "--suites",
        *args.suites,
        "--output",
        output_model,
        "--device",
        args.device,
        "--log-every",
        args.log_every,
        "--rule-action-prob",
        args.rule_action_prob,
        "--epsilon-start",
        args.epsilon_start,
        "--epsilon-min",
        args.epsilon_min,
        "--epsilon-decay",
        args.epsilon_decay,
        "--lr",
        args.lr,
    ]
    if load_model:
        cmd.extend(["--load-model", load_model])
    run_command(cmd)


def hybrid_beats_rule(rule, hybrid, args):
    return (
        hybrid["objective"] >= rule["objective"] * args.target_obj_ratio
        and hybrid["rank0"] >= rule["rank0"] + args.target_rank0_delta
        and hybrid["avg_rank"] <= rule["avg_rank"]
        and hybrid["survive"] >= rule["survive"] - 0.03
    )


def main():
    parser = argparse.ArgumentParser(description="Train/evaluate narrow RL until it beats rule-only.")
    parser.add_argument("--cycles", type=int, default=8)
    parser.add_argument("--train-episodes", type=int, default=80)
    parser.add_argument("--eval-episodes-per-suite", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=926653)
    parser.add_argument("--suites", nargs="+", default=["rule", "mixed", "tactical"])
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--initial-model", type=str, default="submission/rl_policy.pth")
    parser.add_argument("--fallback-model", type=str, default="submission/2737502_global_step.pth")
    parser.add_argument("--output-model", type=str, default="submission/rl_policy.pth")
    parser.add_argument("--best-model", type=str, default="submission/rl_policy.best.pth")
    parser.add_argument("--target-obj-ratio", type=float, default=1.03)
    parser.add_argument("--target-rank0-delta", type=int, default=1)
    parser.add_argument("--rule-action-prob", type=float, default=0.35)
    parser.add_argument("--epsilon-start", type=float, default=0.18)
    parser.add_argument("--epsilon-min", type=float, default=0.02)
    parser.add_argument("--epsilon-decay", type=float, default=0.995)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()

    output_model = ROOT / args.output_model
    best_model = ROOT / args.best_model
    initial_model = ROOT / args.initial_model
    fallback_model = ROOT / args.fallback_model

    if not initial_model.exists() and fallback_model.exists():
        shutil.copy2(fallback_model, output_model)

    best_objective = None
    if output_model.exists():
        shutil.copy2(output_model, best_model)

    print("Initial evaluation", flush=True)
    initial_results = evaluate(args)
    best_objective = initial_results["hybrid_rl"]["objective"]
    print(f"initial_hybrid_obj={best_objective:.1f}", flush=True)

    for cycle in range(1, args.cycles + 1):
        print(f"\n=== Cycle {cycle}/{args.cycles} ===", flush=True)
        load_model = output_model if output_model.exists() else fallback_model
        train_one_cycle(args, str(load_model), str(output_model), args.seed + cycle * 100000)

        results = evaluate(args)
        rule = results["rule_only"]
        hybrid = results["hybrid_rl"]
        print(
            "comparison "
            f"rule_obj={rule['objective']:.1f} hybrid_obj={hybrid['objective']:.1f} "
            f"rule_rank0={rule['rank0']}/{rule['matches']} "
            f"hybrid_rank0={hybrid['rank0']}/{hybrid['matches']}",
            flush=True,
        )

        if best_objective is None or hybrid["objective"] > best_objective:
            best_objective = hybrid["objective"]
            shutil.copy2(output_model, best_model)
            print(f"new_best={best_model} obj={best_objective:.1f}", flush=True)
        elif best_model.exists():
            shutil.copy2(best_model, output_model)
            print("restored_best_checkpoint", flush=True)

        if hybrid_beats_rule(rule, hybrid, args):
            print("SUCCESS: hybrid_rl beat rule_only under the configured target.", flush=True)
            shutil.copy2(output_model, best_model)
            return

    print("Stopped without hybrid_rl beating rule_only. Best checkpoint kept at:", best_model, flush=True)


if __name__ == "__main__":
    main()
