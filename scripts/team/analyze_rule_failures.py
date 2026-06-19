import argparse
import json
import random
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.game import BomberEnv  # noqa: E402
from scripts.team.tune_rule_agent import grouped_alive_ranks, make_candidate, make_opponents, CANDIDATES  # noqa: E402


def obs_to_entry(obs, step, actions=None):
    return {
        "step": int(step),
        "map": obs["map"].astype(int).tolist(),
        "players": obs["players"].astype(int).tolist(),
        "bombs": obs["bombs"].astype(int).tolist(),
        "actions": list(actions) if actions is not None else None,
    }


def stats_key(stats):
    return (stats["kills"], stats["boxes"], stats["items"], stats["bombs"])


def run_match(candidate_cls, suite, seed, max_steps, save_history):
    random.seed(seed)
    env = BomberEnv(max_steps=max_steps, seed=seed)
    agents = [candidate_cls(0)] + make_opponents(suite, seed)
    obs = env.reset(seed=seed)
    alive_mask = [True] * 4
    death_order = []
    history = [obs_to_entry(obs, 0)] if save_history else []
    last_actions = [0, 0, 0, 0]

    while True:
        actions = []
        for i, agent in enumerate(agents):
            if not env.players[i].alive:
                actions.append(0)
                continue
            try:
                actions.append(int(agent.act(obs)))
            except Exception:
                actions.append(0)
        last_actions = actions

        obs, terminated, truncated = env.step(actions)
        if save_history:
            history.append(obs_to_entry(obs, env.current_step, actions))

        deaths = []
        for i, player in enumerate(env.players):
            if alive_mask[i] and not player.alive:
                alive_mask[i] = False
                deaths.append(i)
        if deaths:
            death_order.append(deaths)

        if terminated or truncated:
            break

    ranks = grouped_alive_ranks(env, death_order, alive_mask)
    final_stats = [dict(player.stats) for player in env.players]
    alive = [bool(player.alive) for player in env.players]
    final_positions = [(player.x, player.y) for player in env.players]
    return {
        "seed": seed,
        "suite": suite,
        "ranks": ranks,
        "rank0": ranks[0],
        "survived": alive[0],
        "alive": alive,
        "stats": final_stats,
        "positions": final_positions,
        "death_order": death_order,
        "steps": env.current_step,
        "truncated": env.current_step >= max_steps,
        "last_actions": last_actions,
        "history": history,
    }


def summarize_failure(result):
    stats0 = result["stats"][0]
    winners = [i for i, rank in enumerate(result["ranks"]) if rank == 0]
    winner_stats = [result["stats"][i] for i in winners]
    if not result["survived"]:
        reason = "death"
    elif winners and 0 not in winners:
        reason = "tie-break"
    else:
        reason = "lower-rank"

    best_enemy = max(
        range(1, 4),
        key=lambda i: stats_key(result["stats"][i]),
    )
    return {
        "seed": result["seed"],
        "suite": result["suite"],
        "rank": result["rank0"],
        "reason": reason,
        "steps": result["steps"],
        "survived": result["survived"],
        "agent_stats": stats0,
        "best_enemy": best_enemy,
        "best_enemy_stats": result["stats"][best_enemy],
        "winners": winners,
        "winner_stats": winner_stats,
        "death_order": result["death_order"],
        "last_actions": result["last_actions"],
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze non-rank0 matches and save replay JSON.")
    parser.add_argument("--candidate", default="rule_only")
    parser.add_argument("--episodes-per-suite", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=926653)
    parser.add_argument("--suites", nargs="+", default=["rule", "mixed", "tactical"])
    parser.add_argument("--output-dir", default="logs/rule_failures")
    parser.add_argument("--save-replays", action="store_true")
    args = parser.parse_args()

    if args.candidate not in CANDIDATES:
        raise ValueError(f"Unknown candidate: {args.candidate}")

    output_dir = ROOT / args.output_dir
    if args.save_replays:
        output_dir.mkdir(parents=True, exist_ok=True)

    candidate_cls = make_candidate(args.candidate, CANDIDATES[args.candidate])
    summaries = []

    for suite_index, suite in enumerate(args.suites):
        for episode in range(args.episodes_per_suite):
            match_seed = args.seed + suite_index * 10000 + episode
            result = run_match(candidate_cls, suite, match_seed, args.max_steps, args.save_replays)
            if result["rank0"] == 0:
                continue

            summary = summarize_failure(result)
            summaries.append(summary)
            print(
                f"{suite:8s} seed={match_seed} rank={summary['rank']} "
                f"reason={summary['reason']} steps={summary['steps']} "
                f"agent={summary['agent_stats']} best_enemy={summary['best_enemy_stats']} "
                f"death_order={summary['death_order']}"
            )

            if args.save_replays:
                replay_path = output_dir / f"{args.candidate}_{suite}_{match_seed}_rank{summary['rank']}.json"
                payload = {
                    "meta": {
                        "agent_names": [args.candidate, "opp1", "opp2", "opp3"],
                        "suite": suite,
                        "seed": match_seed,
                        "summary": summary,
                    },
                    "history": result["history"],
                }
                with replay_path.open("w") as handle:
                    json.dump(payload, handle)
                print(f"  replay={replay_path}")

    print(f"\nfailures={len(summaries)}")


if __name__ == "__main__":
    main()
