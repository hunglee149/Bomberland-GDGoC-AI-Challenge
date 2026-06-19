import argparse
import random
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import (  # noqa: E402
    BoxFarmerAgent,
    GeniusRuleAgent,
    RandomAgent,
    SimpleRuleAgent,
    SmarterRuleAgent,
    TacticalRuleAgent,
)
from engine.game import BomberEnv  # noqa: E402
from submission.agent import Agent as SubmissionAgent  # noqa: E402


BASELINE_CLASSES = [
    RandomAgent,
    SimpleRuleAgent,
    SmarterRuleAgent,
    GeniusRuleAgent,
    BoxFarmerAgent,
    TacticalRuleAgent,
]


CANDIDATES = {
    "current": {},
    "rule_only": {
        "RL_ENABLED": False,
    },
    "hybrid_rl": {
        "RL_ENABLED": True,
    },
    "safer": {
        "MOVE_OPEN_WEIGHT": 18,
        "SAFE_TILE_BONUS": 45,
        "SOON_DANGER_PENALTY": 110,
        "STOP_URGENT_PENALTY": 220,
        "ESCAPE_SCORE_MIN": 110,
    },
    "farmer": {
        "BOX_TARGET_WEIGHT": 23,
        "MOVE_OPEN_WEIGHT": 14,
        "ENEMY_LINE_BASE": 34,
        "ENEMY_NEAR_BASE": 19,
    },
    "farm26": {
        "BOX_TARGET_WEIGHT": 26,
        "MOVE_OPEN_WEIGHT": 14,
        "ENEMY_LINE_BASE": 34,
        "ENEMY_NEAR_BASE": 19,
    },
    "farm29": {
        "BOX_TARGET_WEIGHT": 29,
        "MOVE_OPEN_WEIGHT": 14,
        "ENEMY_LINE_BASE": 32,
        "ENEMY_NEAR_BASE": 17,
    },
    "farm_open": {
        "BOX_TARGET_WEIGHT": 26,
        "MOVE_OPEN_WEIGHT": 16,
        "SAFE_TILE_BONUS": 42,
        "SOON_DANGER_PENALTY": 95,
    },
    "farm_fast": {
        "BOX_TARGET_WEIGHT": 27,
        "MOVE_OPEN_WEIGHT": 11,
        "SAFE_TILE_BONUS": 36,
        "ESCAPE_SCORE_MIN": 90,
        "ENEMY_LINE_BASE": 30,
        "ENEMY_NEAR_BASE": 15,
    },
    "farm_safe": {
        "BOX_TARGET_WEIGHT": 26,
        "MOVE_OPEN_WEIGHT": 15,
        "SAFE_TILE_BONUS": 45,
        "SOON_DANGER_PENALTY": 100,
        "ESCAPE_SCORE_MIN": 100,
    },
    "survivor_farm": {
        "BOX_TARGET_WEIGHT": 24,
        "MOVE_OPEN_WEIGHT": 17,
        "SAFE_TILE_BONUS": 45,
        "SOON_DANGER_PENALTY": 105,
        "STOP_URGENT_PENALTY": 190,
        "ESCAPE_SCORE_MIN": 100,
    },
    "pressure_farm": {
        "BOX_TARGET_WEIGHT": 25,
        "MOVE_OPEN_WEIGHT": 13,
        "ENEMY_LINE_BASE": 38,
        "ENEMY_NEAR_BASE": 22,
        "SAFE_TILE_BONUS": 38,
    },
    "low_escape": {
        "BOX_TARGET_WEIGHT": 25,
        "MOVE_OPEN_WEIGHT": 13,
        "ESCAPE_SCORE_MIN": 85,
        "SAFE_TILE_BONUS": 36,
        "SOON_DANGER_PENALTY": 90,
    },
    "hunter": {
        "BOX_TARGET_WEIGHT": 16,
        "ENEMY_LINE_BASE": 46,
        "ENEMY_NEAR_BASE": 28,
        "MOVE_OPEN_WEIGHT": 13,
    },
    "balanced": {
        "BOX_TARGET_WEIGHT": 21,
        "MOVE_OPEN_WEIGHT": 16,
        "SAFE_TILE_BONUS": 40,
        "SOON_DANGER_PENALTY": 95,
        "ENEMY_LINE_BASE": 40,
        "ENEMY_NEAR_BASE": 24,
    },
}


def make_candidate(name, overrides):
    attrs = dict(overrides)
    attrs["team_id"] = f"hbt_{name}"
    return type(f"TunedAgent_{name}", (SubmissionAgent,), attrs)


def make_opponents(suite, seed):
    if suite == "rule":
        return [TacticalRuleAgent(1), GeniusRuleAgent(2), SmarterRuleAgent(3)]

    if suite == "mixed":
        rng = random.Random(seed)
        return [rng.choice(BASELINE_CLASSES)(i) for i in range(1, 4)]

    if suite == "tactical":
        return [TacticalRuleAgent(1), TacticalRuleAgent(2), TacticalRuleAgent(3)]

    raise ValueError(f"Unknown suite: {suite}")


def grouped_alive_ranks(env, death_order, alive_mask):
    alives = []
    for i, player in enumerate(env.players):
        if alive_mask[i] and player.alive:
            alives.append(i)
            alive_mask[i] = False

    if alives:
        def stats_key(i):
            stats = env.players[i].stats
            return (stats["kills"], stats["boxes"], stats["items"], stats["bombs"])

        alives.sort(key=stats_key, reverse=True)
        groups = []
        current = [alives[0]]
        current_stats = stats_key(alives[0])

        for i in alives[1:]:
            stats = stats_key(i)
            if stats == current_stats:
                current.append(i)
            else:
                groups.append(current)
                current = [i]
                current_stats = stats
        groups.append(current)
        death_order.extend(reversed(groups))

    ranks = [0] * 4
    for rank, group in enumerate(reversed(death_order)):
        for i in group:
            ranks[i] = rank
    return ranks


def run_match(candidate_cls, suite, seed, max_steps):
    random.seed(seed)
    env = BomberEnv(max_steps=max_steps, seed=seed)
    agents = [candidate_cls(0)] + make_opponents(suite, seed)
    obs = env.reset(seed=seed)
    alive_mask = [True] * 4
    death_order = []

    while True:
        actions = []
        for i, agent in enumerate(agents):
            if not env.players[i].alive:
                actions.append(0)
                continue
            try:
                actions.append(agent.act(obs))
            except Exception:
                actions.append(0)

        obs, terminated, truncated = env.step(actions)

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
    stats0 = dict(env.players[0].stats)
    survived = bool(env.players[0].alive)
    return ranks, stats0, survived


def evaluate_candidate(name, candidate_cls, suites, seed, episodes_per_suite, max_steps):
    total_rank = 0
    rank0 = 0
    survived = 0
    stats_total = {"kills": 0, "boxes": 0, "items": 0, "bombs": 0}
    matches = 0

    for suite_index, suite in enumerate(suites):
        for episode in range(episodes_per_suite):
            match_seed = seed + suite_index * 10000 + episode
            ranks, stats0, is_alive = run_match(candidate_cls, suite, match_seed, max_steps)
            matches += 1
            total_rank += ranks[0]
            rank0 += int(ranks[0] == 0)
            survived += int(is_alive)
            for key in stats_total:
                stats_total[key] += stats0[key]

    avg_rank = total_rank / matches
    avg_stats = {key: stats_total[key] / matches for key in stats_total}
    objective = (
        rank0 * 1000
        - total_rank * 250
        + avg_stats["kills"] * 80
        + avg_stats["boxes"] * 14
        + avg_stats["items"] * 3
        + survived * 15
    )

    return {
        "name": name,
        "objective": objective,
        "matches": matches,
        "rank0": rank0,
        "avg_rank": avg_rank,
        "survival_rate": survived / matches,
        "avg_stats": avg_stats,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate rule-agent heuristic variants.")
    parser.add_argument("--episodes-per-suite", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=926653)
    parser.add_argument("--suites", nargs="+", default=["rule", "mixed", "tactical"])
    parser.add_argument("--candidates", nargs="+", default=list(CANDIDATES))
    args = parser.parse_args()

    results = []
    for name in args.candidates:
        if name not in CANDIDATES:
            raise ValueError(f"Unknown candidate: {name}")
        overrides = CANDIDATES[name]
        candidate_cls = make_candidate(name, overrides)
        result = evaluate_candidate(
            name,
            candidate_cls,
            args.suites,
            args.seed,
            args.episodes_per_suite,
            args.max_steps,
        )
        results.append(result)
        stats = result["avg_stats"]
        print(
            f"{name:8s} obj={result['objective']:8.1f} "
            f"rank0={result['rank0']:2d}/{result['matches']} "
            f"avg_rank={result['avg_rank']:.2f} "
            f"survive={result['survival_rate']:.2f} "
            f"k/b/i/bm={stats['kills']:.2f}/{stats['boxes']:.2f}/"
            f"{stats['items']:.2f}/{stats['bombs']:.2f}"
        )

    best = max(results, key=lambda item: item["objective"])
    print("\nBest:", best["name"])
    print("Overrides:", CANDIDATES[best["name"]])


if __name__ == "__main__":
    main()
