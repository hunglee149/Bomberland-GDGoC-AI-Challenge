# Changelog

## 2026-06-19

### Added
- Added extra rule-agent tuning candidates around farm/safety/pressure tradeoffs in `scripts/team/tune_rule_agent.py`.
- Added `scripts/team/analyze_rule_failures.py` to inspect non-rank0 matches and optionally save replay JSON files for `scripts/participant/replay_viewer.py`.

### Evaluated
- Re-tested baseline rule-only agent on `rule`, `mixed`, and `tactical` suites with seed `926653`.
- Explored farm-heavy, open-space, low-escape, safer-farm, and pressure-farm variants.
- Analyzed rank-1 failures and saved local replay logs under `logs/rule_failures/`.
- Tested stricter bomb escape validation and endgame enemy pressure, but both reduced benchmark score and were reverted.
- Aggregated failures from seeds `926653`, `123456`, and `777777`; most losses were tie-break losses caused by enemy kill advantage after boxes were exhausted.

### Result
- Kept `submission/agent.py` rule-only and added a narrow no-box late-game chase mode so the agent pursues enemy pressure only after all boxes are gone.
- Final benchmark for seed `926653`: `obj=19350.0 rank0=21/30 avg_rank=0.30 survive=1.00 k/b/i/bm=0.37/6.83/8.33/31.33`.
- Final benchmark for seed `777777`: `obj=25122.4 rank0=26/30 avg_rank=0.20 survive=1.00 k/b/i/bm=0.50/7.80/7.73/26.83`.
- Final benchmark for seed `123456`: `obj=23105.3 rank0=24/30 avg_rank=0.20 survive=1.00 k/b/i/bm=0.33/7.37/8.50/29.77`.
- Repackaged `submission.zip` as a flat submission containing only `agent.py`.

## 2026-06-18

### Added
- Integrated a DQN reinforcement learning policy into `submission/agent.py` as a guarded advisor.
- Added checkpoint loading from `submission/2737502_global_step.pth`, with local development fallback to `agent/dqn_agent/2737502_global_step.pth`.
- Added RL observation encoding for map channels, player masks, bomb timers, bomb ownership, and scalar player features.
- Added `rule_only` and `hybrid_rl` candidates to `scripts/team/tune_rule_agent.py` for direct benchmark comparisons.
- Added `scripts/team/train_narrow_rl.py` for training RL only inside rule-generated safe action masks.
- Added `--device auto|cpu|cuda` to narrow RL training, defaulting to CUDA when PyTorch can see a GPU.
- Added `scripts/team/rl_improve_loop.py` to repeatedly train, evaluate, keep the best checkpoint, and stop only when `hybrid_rl` beats `rule_only` under configured targets.
- Added `submission/*.pth` to `.gitignore` so large local RL checkpoints are not committed accidentally.

### Changed
- Kept the existing rule-based policy as the primary decision-maker.
- Let the DQN policy override rule actions only when the state is not urgent and the proposed action passes legality, blast safety, escape, and trap-risk checks.
- Rejected RL overrides that stand still, walk into near-term danger, place low-value unsafe bombs, or reduce safety too much compared with the rule action.
- Narrowed RL inference to rule-generated movement candidates instead of letting DQN rank every action.
- Prefer `submission/rl_policy.pth` over the older `2737502_global_step.pth` when a newly trained narrow-RL checkpoint exists.
- Require the DQN candidate to beat the rule action by a Q-value margin before overriding.
- Retuned narrow-RL training rewards toward competition tie-break behavior: kills, boxes, items, useful bombing, and target-position potential.
- Set `submission/agent.py` to rule-only by default while RL remains available through the `hybrid_rl` benchmark candidate.
- Repackaged `submission.zip` as a flat rule-only submission containing only `agent.py`.

### Notes
- This is a hybrid RL + rule-based agent, not a pure DQN agent.
- If the checkpoint or `torch` is unavailable, the agent automatically falls back to the rule-based policy.
- Initial direct comparison before narrow-RL retraining favored rule-only: `rule_only rank0=5/6 avg_rank=0.17` versus `hybrid_rl rank0=3/6 avg_rank=0.67`.
- After adding the action mask but before retraining, the old DQN checkpoint still underperformed. Treat `hybrid_rl` as experimental until `submission/rl_policy.pth` beats `rule_only` in benchmark.
- GPU training is supported, but the submission path remains CPU-compatible for competition evaluation.
- Latest long comparison still favored rule-only: `rule_only obj=17827.8 rank0=20/30 avg_rank=0.37` versus `hybrid_rl obj=12522.0 rank0=16/30 avg_rank=0.53`.
- The improve loop stopped without `hybrid_rl` beating `rule_only`; best local checkpoint remains `submission/rl_policy.best.pth` but is not committed.
- Current recommended submission is rule-only with `RL_ENABLED=False`.
