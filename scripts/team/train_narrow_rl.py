import argparse
import random
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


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
from submission.agent import Agent as SubmissionAgent, DQNModel  # noqa: E402


BASELINE_CLASSES = [
    RandomAgent,
    SimpleRuleAgent,
    SmarterRuleAgent,
    GeniusRuleAgent,
    BoxFarmerAgent,
    TacticalRuleAgent,
]


class CandidateAgent(SubmissionAgent):
    RL_ENABLED = False


class ReplayBuffer:
    def __init__(self, capacity):
        self.items = deque(maxlen=capacity)

    def __len__(self):
        return len(self.items)

    def push(self, item):
        self.items.append(item)

    def sample(self, batch_size):
        batch = random.sample(self.items, batch_size)
        map_state, aux_state, action, reward, next_map_state, next_aux_state, done, next_mask = zip(*batch)
        return (
            np.stack(map_state).astype(np.float32),
            np.stack(aux_state).astype(np.float32),
            np.asarray(action, dtype=np.int64),
            np.asarray(reward, dtype=np.float32),
            np.stack(next_map_state).astype(np.float32),
            np.stack(next_aux_state).astype(np.float32),
            np.asarray(done, dtype=np.float32),
            np.stack(next_mask).astype(np.float32),
        )


def make_opponents(suite, seed):
    if suite == "rule":
        return [TacticalRuleAgent(1), GeniusRuleAgent(2), SmarterRuleAgent(3)]
    if suite == "tactical":
        return [TacticalRuleAgent(1), TacticalRuleAgent(2), TacticalRuleAgent(3)]
    if suite == "mixed":
        rng = random.Random(seed)
        return [rng.choice(BASELINE_CLASSES)(i) for i in range(1, 4)]
    raise ValueError(f"Unknown suite: {suite}")


def load_checkpoint(model, optimizer, checkpoint_path, device):
    checkpoint = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if "optimizer_state_dict" in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        except ValueError:
            pass
    return int(checkpoint.get("global_step", 0)), float(checkpoint.get("epsilon", 1.0))


def action_mask(helper, obs, rule_action=None):
    grid = obs["map"]
    players = obs["players"]
    bombs = obs["bombs"]
    mask = np.zeros(6, dtype=np.float32)

    if helper.agent_id >= len(players) or int(players[helper.agent_id][2]) == 0:
        mask[helper.STOP] = 1.0
        return mask

    if rule_action is None:
        rule_action = helper.rule_action(obs)

    me = players[helper.agent_id]
    my_pos = (int(me[0]), int(me[1]))
    bomb_list, danger = helper.get_bomb_info(grid, players, bombs)
    candidates = helper.narrow_rl_candidates(
        grid,
        players,
        bombs,
        my_pos,
        bomb_list,
        danger,
        int(rule_action),
    )

    for action in candidates:
        if 0 <= int(action) < 6:
            mask[int(action)] = 1.0
    if not mask.any() and 0 <= int(rule_action) < 6:
        mask[int(rule_action)] = 1.0
    return mask


def next_action_mask_without_advancing_history(helper, obs):
    saved_positions = deque(helper.last_positions, maxlen=helper.last_positions.maxlen)
    saved_cache = dict(helper._safety_cache)
    rule_action = helper.rule_action(obs)
    mask = action_mask(helper, obs, rule_action)
    helper.last_positions = saved_positions
    helper._safety_cache = saved_cache
    return mask


def choose_action(model, map_state, aux_state, mask, epsilon, device, rule_action=None, rule_action_prob=0.0):
    valid_actions = np.flatnonzero(mask > 0)
    if len(valid_actions) == 0:
        return 0
    if (
        rule_action is not None
        and int(rule_action) in valid_actions
        and random.random() < rule_action_prob
    ):
        return int(rule_action)
    if random.random() < epsilon:
        return int(random.choice(valid_actions))

    with torch.no_grad():
        map_tensor = torch.from_numpy(map_state).unsqueeze(0).to(device)
        aux_tensor = torch.from_numpy(aux_state).unsqueeze(0).to(device)
        q_values = model(map_tensor, aux_tensor)[0].detach().cpu().numpy()
    q_values = np.where(mask > 0, q_values, -1e9)
    return int(np.argmax(q_values))


def bfs_distances(helper, grid, start, bomb_positions, max_depth):
    queue = deque([(start, 0)])
    seen = {start: 0}
    while queue:
        pos, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for action in helper.MOVE_ACTIONS:
            nxt = helper.next_pos(pos, action)
            if nxt in seen:
                continue
            if not helper.is_walkable(grid, nxt):
                continue
            if nxt in bomb_positions:
                continue
            seen[nxt] = depth + 1
            queue.append((nxt, depth + 1))
    return seen


def state_potential(helper, obs, agent_id):
    players = obs["players"]
    if agent_id >= len(players) or int(players[agent_id][2]) == 0:
        return -10.0

    grid = obs["map"]
    bombs = obs["bombs"]
    me = players[agent_id]
    pos = (int(me[0]), int(me[1]))
    radius = min(5, int(me[4]) + 1)
    bomb_list, danger = helper.get_bomb_info(grid, players, bombs)
    bomb_positions = {b["pos"] for b in bomb_list}
    distances = bfs_distances(helper, grid, pos, bomb_positions, max_depth=12)

    potential = 0.0
    danger_time = helper.first_danger_time(pos, danger)
    if danger_time is not None:
        potential -= max(0.0, 2.0 - 0.25 * float(danger_time))

    if int(me[3]) > 0 and helper.can_place_bomb(pos, int(me[3]), bomb_positions, danger):
        current_boxes = helper.boxes_hit(grid, pos, radius)
        if current_boxes > 0 and helper.good_bomb_spot(grid, pos, helper.get_enemies(players), radius):
            potential += current_boxes * 0.9

    best_box = 0.0
    best_item = 0.0
    for target, dist in distances.items():
        cell = int(grid[target[0], target[1]])
        if cell in (3, 4):
            item_value = 1.0 if cell == 4 else 0.85
            best_item = max(best_item, item_value - dist * 0.06)

        boxes = helper.boxes_hit(grid, target, radius)
        if boxes > 0:
            open_tiles = helper.open_count(grid, target, bomb_positions)
            score = boxes * 0.75 + open_tiles * 0.08 - dist * 0.05
            best_box = max(best_box, score)

    potential += max(0.0, best_box)
    potential += max(0.0, best_item)

    for enemy in helper.get_enemies(players):
        dist = abs(pos[0] - enemy[0]) + abs(pos[1] - enemy[1])
        if helper.in_blast_line(grid, pos, enemy, radius):
            potential += max(0.0, 0.45 - dist * 0.04)
        elif dist <= 4:
            potential += max(0.0, 0.18 - dist * 0.03)

    return float(potential)


def stats_reward(prev_obs, next_obs, prev_stats, next_stats, agent_id, done, helper):
    prev_alive = int(prev_obs["players"][agent_id][2])
    next_alive = int(next_obs["players"][agent_id][2])

    reward = 0.0
    reward += (next_stats["kills"] - prev_stats["kills"]) * 8.0
    reward += (next_stats["boxes"] - prev_stats["boxes"]) * 1.2
    reward += (next_stats["items"] - prev_stats["items"]) * 0.75
    reward += (next_stats["bombs"] - prev_stats["bombs"]) * 0.03
    reward += (state_potential(helper, next_obs, agent_id) - state_potential(helper, prev_obs, agent_id)) * 0.45

    if prev_alive == 1 and next_alive == 0:
        reward -= 8.0
    elif next_alive == 1:
        reward += 0.001

    if done and next_alive == 1:
        enemies_alive = sum(
            int(p[2]) == 1
            for i, p in enumerate(next_obs["players"])
            if i != agent_id
        )
        reward += 10.0 if enemies_alive == 0 else 1.0

    return float(reward)


def train_step(model, target_model, optimizer, loss_fn, batch, gamma, device):
    (
        map_state,
        aux_state,
        action,
        reward,
        next_map_state,
        next_aux_state,
        done,
        next_mask,
    ) = batch

    map_state_t = torch.from_numpy(map_state).to(device)
    aux_state_t = torch.from_numpy(aux_state).to(device)
    action_t = torch.from_numpy(action).long().unsqueeze(1).to(device)
    reward_t = torch.from_numpy(reward).unsqueeze(1).to(device)
    next_map_state_t = torch.from_numpy(next_map_state).to(device)
    next_aux_state_t = torch.from_numpy(next_aux_state).to(device)
    done_t = torch.from_numpy(done).unsqueeze(1).to(device)
    next_mask_t = torch.from_numpy(next_mask).to(device)

    q_values = model(map_state_t, aux_state_t).gather(1, action_t)
    with torch.no_grad():
        next_q = target_model(next_map_state_t, next_aux_state_t)
        next_q = next_q.masked_fill(next_mask_t <= 0, -1e9)
        max_next_q = next_q.max(dim=1, keepdim=True)[0]
        max_next_q = torch.where(max_next_q < -1e8, torch.zeros_like(max_next_q), max_next_q)
        target_q = reward_t + gamma * max_next_q * (1.0 - done_t)

    loss = loss_fn(q_values, target_q)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(loss.item())


def resolve_device(device_name):
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
    return torch.device(device_name)


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    print(f"device={device}")
    if device.type == "cuda":
        print(f"cuda_device={torch.cuda.get_device_name(device)}")

    helper = CandidateAgent(args.agent_id)
    env = BomberEnv(max_steps=args.max_steps, seed=args.seed)
    obs = env.reset(seed=args.seed)
    map_state, aux_state = helper.encode_rl_obs(obs)
    input_spec = (map_state.shape, aux_state.shape[0])

    model = DQNModel(input_spec[0], input_spec[1], 6).to(device)
    target_model = DQNModel(input_spec[0], input_spec[1], 6).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, eps=1e-8, weight_decay=1e-5)
    global_step = 0
    epsilon = args.epsilon_start

    if args.load_model:
        global_step, loaded_epsilon = load_checkpoint(model, optimizer, Path(args.load_model), device)
        epsilon = min(epsilon, loaded_epsilon)

    target_model.load_state_dict(model.state_dict())
    loss_fn = nn.MSELoss()
    buffer = ReplayBuffer(args.buffer_size)

    episode_rewards = []
    episode_rank0 = []
    for episode in range(args.episodes):
        suite = args.suites[episode % len(args.suites)]
        episode_seed = args.seed + episode
        opponents = make_opponents(suite, episode_seed)
        agents = [None, *opponents]
        helper = CandidateAgent(args.agent_id)
        obs = env.reset(seed=episode_seed)
        total_reward = 0.0

        for step in range(args.max_steps):
            map_state, aux_state = helper.encode_rl_obs(obs)
            rule_action = helper.rule_action(obs)
            mask = action_mask(helper, obs, rule_action)
            user_action = choose_action(
                model,
                map_state,
                aux_state,
                mask,
                epsilon,
                device,
                rule_action=rule_action,
                rule_action_prob=args.rule_action_prob,
            )

            actions = [0, 0, 0, 0]
            actions[args.agent_id] = user_action
            for i in range(1, 4):
                if env.players[i].alive:
                    actions[i] = agents[i].act(obs)

            prev_stats = dict(env.players[args.agent_id].stats)
            next_obs, terminated, truncated = env.step(actions)
            done = bool(terminated or truncated)
            next_stats = dict(env.players[args.agent_id].stats)
            reward = stats_reward(obs, next_obs, prev_stats, next_stats, args.agent_id, done, helper)
            total_reward += reward

            next_map_state, next_aux_state = helper.encode_rl_obs(next_obs)
            next_mask = next_action_mask_without_advancing_history(helper, next_obs)
            buffer.push(
                (
                    map_state,
                    aux_state,
                    user_action,
                    reward,
                    next_map_state,
                    next_aux_state,
                    float(done),
                    next_mask,
                )
            )

            if len(buffer) >= args.batch_size:
                batch = buffer.sample(args.batch_size)
                train_step(model, target_model, optimizer, loss_fn, batch, args.gamma, device)
                global_step += 1
                if global_step % args.target_update_steps == 0:
                    target_model.load_state_dict(model.state_dict())

            obs = next_obs
            if done:
                break

        alive = bool(env.players[args.agent_id].alive)
        stats = env.players[args.agent_id].stats
        rank0 = int(alive and sum(p.alive for p in env.players) == 1)
        episode_rewards.append(total_reward)
        episode_rank0.append(rank0)
        epsilon = max(args.epsilon_min, epsilon * args.epsilon_decay)

        if (episode + 1) % args.log_every == 0 or episode == 0:
            recent_rewards = episode_rewards[-args.log_every :]
            recent_rank0 = episode_rank0[-args.log_every :]
            print(
                f"episode={episode + 1}/{args.episodes} "
                f"suite={suite} reward={np.mean(recent_rewards):.2f} "
                f"rank0={sum(recent_rank0)}/{len(recent_rank0)} "
                f"epsilon={epsilon:.3f} "
                f"stats={stats}"
            )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "global_step": global_step,
            "epsilon": epsilon,
            "lr": args.lr,
            "input_dim": input_spec,
            "input_shape": input_spec,
            "input_spec": input_spec,
            "num_actions": 6,
        },
        output_path,
    )
    print(f"saved={output_path}")


def main():
    parser = argparse.ArgumentParser(description="Train DQN with rule-generated action masks.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=926653)
    parser.add_argument("--agent-id", type=int, default=0)
    parser.add_argument("--suites", nargs="+", default=["rule", "mixed", "tactical"])
    parser.add_argument("--output", type=str, default="submission/rl_policy.pth")
    parser.add_argument("--load-model", type=str, default=None)
    parser.add_argument("--buffer-size", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epsilon-start", type=float, default=0.20)
    parser.add_argument("--epsilon-min", type=float, default=0.02)
    parser.add_argument("--epsilon-decay", type=float, default=0.995)
    parser.add_argument("--target-update-steps", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--rule-action-prob", type=float, default=0.35)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
