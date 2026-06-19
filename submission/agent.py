from collections import deque
from pathlib import Path

try:
    import numpy as np
    import torch
    import torch.nn as nn
except Exception:
    np = None
    torch = None
    nn = None


class DQNModel(nn.Module if nn is not None else object):
    def __init__(self, map_shape, aux_dim, output_dim):
        if nn is None:
            raise RuntimeError("torch is not available")

        super().__init__()
        c, h, w = map_shape
        self.map_encoder = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, c, h, w)
            conv_out_dim = self.map_encoder(dummy).reshape(1, -1).size(1)

        self.aux_encoder = nn.Sequential(
            nn.Linear(aux_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(conv_out_dim + 32, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, map_x, aux_x):
        map_feat = self.map_encoder(map_x).reshape(map_x.size(0), -1)
        aux_feat = self.aux_encoder(aux_x)
        return self.head(torch.cat([map_feat, aux_feat], dim=1))


class Agent:
    team_id = "hbt"

    STOP = 0
    BOMB = 5

    # Engine mapping:
    # 1 -> row - 1, 2 -> row + 1, 3 -> col - 1, 4 -> col + 1
    MOVES = {
        0: (0, 0),
        1: (-1, 0),
        2: (1, 0),
        3: (0, -1),
        4: (0, 1),
    }
    MOVE_ACTIONS = (1, 2, 3, 4)
    BOX_TARGET_WEIGHT = 23
    MOVE_OPEN_WEIGHT = 14
    SAFE_TILE_BONUS = 40
    SOON_DANGER_PENALTY = 95
    STOP_DANGER_PENALTY = 120
    STOP_URGENT_PENALTY = 160
    ESCAPE_SCORE_MIN = 95
    ENEMY_LINE_BASE = 34
    ENEMY_NEAR_BASE = 19
    TARGET_CANDIDATE_LIMIT = 64
    RL_ENABLED = False
    RL_CHECKPOINT_NAMES = ("rl_policy.pth", "2737502_global_step.pth")
    RL_MIN_SAFETY = 70
    RL_MAX_TRAP_RISK = 72
    RL_MAX_RULE_SAFETY_DROP = 28
    RL_CANDIDATE_MARGIN = 30
    RL_MAX_CANDIDATES = 3
    RL_Q_MARGIN = 0.05

    def __init__(self, agent_id: int):
        self.agent_id = int(agent_id)
        self.last_positions = deque(maxlen=6)
        self._safety_cache = {}
        self.rl_model = None
        self.rl_device = None
        self.rl_map_shape = (9, 13, 13)
        self.rl_aux_dim = 3
        self.rl_num_actions = 6
        self.rl_available = self.RL_ENABLED and self.load_rl_policy()

    def act(self, obs: dict) -> int:
        rule_action = self.rule_action(obs)
        if not self.rl_available:
            return rule_action
        return self.hybrid_action(obs, rule_action)

    def rule_action(self, obs: dict) -> int:
        grid = obs["map"]
        players = obs["players"]
        bombs = obs["bombs"]

        if self.agent_id >= len(players):
            return self.STOP
        if int(players[self.agent_id][2]) == 0:
            return self.STOP

        me = players[self.agent_id]
        my_pos = (int(me[0]), int(me[1]))
        bombs_left = int(me[3])
        my_radius = min(5, int(me[4]) + 1)
        self.last_positions.append(my_pos)
        self._safety_cache = {}

        bomb_list, danger = self.get_bomb_info(grid, players, bombs)
        bomb_positions = {b["pos"] for b in bomb_list}
        enemies = self.get_enemies(players)
        soonest_danger = self.first_danger_time(my_pos, danger)

        if soonest_danger is not None and soonest_danger <= 6:
            action = self.find_safe_move(
                grid,
                my_pos,
                bomb_list,
                danger,
                players,
                urgent_time=soonest_danger,
            )
            if action is not None:
                return action

        if self.close_enemy_with_bomb(players, my_pos, max_dist=1):
            action = self.find_safe_move(grid, my_pos, bomb_list, danger, players, urgent_time=3)
            if action is not None and action != self.STOP:
                return action

        if self.can_place_bomb(my_pos, bombs_left, bomb_positions, danger):
            if self.good_bomb_spot(grid, my_pos, enemies, my_radius):
                next_bombs, next_danger = self.get_bomb_info(
                    grid,
                    players,
                    bombs,
                    extra_bombs=[(my_pos, self.agent_id, my_radius, 7)],
                )
                if self.has_escape_path(grid, my_pos, next_bombs, next_danger, players):
                    return self.BOMB

        action = self.move_to_items(grid, players, my_pos, bomb_list, danger, priority_only=True)
        if action is not None:
            return action

        action = self.move_to_box_spot(grid, players, my_pos, bomb_list, danger, my_radius)
        if action is not None:
            return action

        action = self.move_to_items(grid, players, my_pos, bomb_list, danger, priority_only=False)
        if action is not None:
            return action

        action = self.move_to_enemy(
            grid,
            players,
            my_pos,
            enemies,
            bomb_list,
            danger,
            my_radius,
            chase_far=self.count_cells(grid, 2) == 0,
        )
        if action is not None:
            return action

        action = self.find_safe_move(grid, my_pos, bomb_list, danger, players)
        return action if action is not None else self.STOP

    def load_rl_policy(self):
        if torch is None or np is None:
            return False

        base_dir = Path(__file__).resolve().parent
        candidates = []
        for name in self.RL_CHECKPOINT_NAMES:
            candidates.append(base_dir / name)
            candidates.append(base_dir.parent / "agent" / "dqn_agent" / name)

        checkpoint_path = None
        for path in candidates:
            if path.exists():
                checkpoint_path = path
                break
        if checkpoint_path is None:
            return False

        try:
            self.rl_device = torch.device("cpu")
            try:
                checkpoint = torch.load(
                    str(checkpoint_path),
                    map_location=self.rl_device,
                    weights_only=False,
                )
            except TypeError:
                checkpoint = torch.load(str(checkpoint_path), map_location=self.rl_device)

            input_spec = checkpoint.get(
                "input_spec",
                checkpoint.get("input_shape", checkpoint.get("input_dim")),
            )
            if input_spec is not None:
                self.rl_map_shape = tuple(input_spec[0])
                self.rl_aux_dim = int(input_spec[1])
            self.rl_num_actions = int(checkpoint.get("num_actions", 6))

            self.rl_model = DQNModel(self.rl_map_shape, self.rl_aux_dim, self.rl_num_actions)
            self.rl_model.load_state_dict(checkpoint["model_state_dict"])
            self.rl_model.to(self.rl_device)
            self.rl_model.eval()
            return True
        except Exception:
            self.rl_model = None
            return False

    def hybrid_action(self, obs, rule_action):
        try:
            grid = obs["map"]
            players = obs["players"]
            bombs = obs["bombs"]

            if self.agent_id >= len(players) or int(players[self.agent_id][2]) == 0:
                return rule_action

            me = players[self.agent_id]
            my_pos = (int(me[0]), int(me[1]))
            bomb_list, danger = self.get_bomb_info(grid, players, bombs)
            soonest_danger = self.first_danger_time(my_pos, danger)
            if soonest_danger is not None and soonest_danger <= 6:
                return rule_action
            if self.close_enemy_with_bomb(players, my_pos, max_dist=1):
                return rule_action

            map_state, aux_state = self.encode_rl_obs(obs)
            map_tensor = torch.from_numpy(map_state).unsqueeze(0).to(self.rl_device)
            aux_tensor = torch.from_numpy(aux_state).unsqueeze(0).to(self.rl_device)
            with torch.no_grad():
                q_values = self.rl_model(map_tensor, aux_tensor)[0]

            candidate_actions = self.narrow_rl_candidates(
                grid,
                players,
                bombs,
                my_pos,
                bomb_list,
                danger,
                rule_action,
            )
            if len(candidate_actions) <= 1:
                return rule_action

            ranked_actions = sorted(
                candidate_actions,
                key=lambda action: float(q_values[int(action)].item()),
                reverse=True,
            )
            for rl_action in ranked_actions:
                rl_action = int(rl_action)
                if rl_action == rule_action:
                    return rule_action
                if rule_action in candidate_actions:
                    q_gap = float(q_values[rl_action].item()) - float(q_values[rule_action].item())
                    if q_gap < self.RL_Q_MARGIN:
                        continue
                if self.safe_rl_override(
                    grid,
                    players,
                    bombs,
                    my_pos,
                    bomb_list,
                    danger,
                    rule_action,
                    rl_action,
                ):
                    return rl_action
        except Exception:
            return rule_action

        return rule_action

    def narrow_rl_candidates(self, grid, players, bombs, my_pos, bomb_list, danger, rule_action):
        if rule_action == self.BOMB:
            return [self.BOMB]

        soonest_danger = self.first_danger_time(my_pos, danger)
        if soonest_danger is not None and soonest_danger <= 6:
            return [rule_action]
        if self.close_enemy_with_bomb(players, my_pos, max_dist=1):
            return [rule_action]

        scored = []
        for action in self.MOVE_ACTIONS:
            score = self.rl_candidate_score(grid, players, bomb_list, danger, my_pos, action)
            if score is not None:
                scored.append((score, action))

        if rule_action not in self.MOVE_ACTIONS:
            return [rule_action]

        rule_score = self.rl_candidate_score(grid, players, bomb_list, danger, my_pos, rule_action)
        if rule_score is None:
            return [rule_action]

        threshold = rule_score - self.RL_CANDIDATE_MARGIN
        candidates = {rule_action}
        for score, action in scored:
            if score >= threshold:
                candidates.add(action)

        ordered = sorted(
            candidates,
            key=lambda action: self.rl_candidate_score(
                grid,
                players,
                bomb_list,
                danger,
                my_pos,
                action,
            )
            or -999999,
            reverse=True,
        )
        if rule_action in ordered:
            ordered.remove(rule_action)
        return [rule_action] + ordered[: self.RL_MAX_CANDIDATES - 1]

    def rl_candidate_score(self, grid, players, bomb_list, danger, my_pos, action):
        if action not in self.MOVE_ACTIONS:
            return None

        pos = self.next_pos(my_pos, action)
        if not self.can_stand(grid, pos, 1, bomb_list, danger):
            return None

        safety = self.safety_score(grid, pos, bomb_list, danger, start_time=1)
        if safety < self.RL_MIN_SAFETY:
            return None

        trap = self.trap_risk(grid, pos, bomb_list, danger, players, time=1)
        if trap > self.RL_MAX_TRAP_RISK:
            return None

        bomb_positions = {b["pos"] for b in bomb_list if b["timer"] >= 1}
        score = safety - trap
        score += self.open_count(grid, pos, bomb_positions) * self.MOVE_OPEN_WEIGHT

        danger_time = self.first_danger_time(pos, danger, from_time=1)
        if danger_time is None:
            score += self.SAFE_TILE_BONUS
        elif danger_time <= 2:
            return None

        me = players[self.agent_id]
        radius = min(5, int(me[4]) + 1)
        score += self.boxes_hit(grid, pos, radius) * (self.BOX_TARGET_WEIGHT // 2)

        for enemy in self.get_enemies(players):
            dist = abs(pos[0] - enemy[0]) + abs(pos[1] - enemy[1])
            if self.in_blast_line(grid, pos, enemy, radius):
                score += max(0, self.ENEMY_LINE_BASE - dist)
            elif dist <= 4:
                score += max(0, self.ENEMY_NEAR_BASE - dist * 3)

        if pos in self.last_positions:
            score -= 6
        return score

    def encode_rl_obs(self, obs):
        grid = obs["map"]
        players = obs["players"]
        bombs = obs["bombs"]
        height, width = grid.shape

        channels = []
        for cell_value in (0, 1, 2, 3, 4):
            channels.append((grid == cell_value).astype(np.float32))

        my_pos = np.zeros((height, width), dtype=np.float32)
        enemy_pos = np.zeros((height, width), dtype=np.float32)

        me = players[self.agent_id]
        my_alive = int(me[2]) == 1
        if my_alive:
            my_pos[int(me[0]), int(me[1])] = 1.0

        any_enemy_alive = 0.0
        for i, player in enumerate(players):
            if i == self.agent_id or int(player[2]) == 0:
                continue
            enemy_pos[int(player[0]), int(player[1])] = 1.0
            any_enemy_alive = 1.0

        bomb_timer = np.zeros((height, width), dtype=np.float32)
        bomb_owned = np.zeros((height, width), dtype=np.float32)
        for bomb in bombs:
            r, c, timer, owner = bomb
            r, c = int(r), int(c)
            bomb_timer[r, c] = max(bomb_timer[r, c], float(timer) / 7.0)
            bomb_owned[r, c] = 1.0 if int(owner) == self.agent_id else 0.0

        map_state = np.stack(
            [
                *channels,
                my_pos,
                enemy_pos,
                bomb_timer,
                bomb_owned,
            ],
            axis=0,
        ).astype(np.float32)
        aux_state = np.array(
            [
                float(me[3]) / 5.0,
                float(me[4]) / 5.0,
                any_enemy_alive,
            ],
            dtype=np.float32,
        )
        return map_state, aux_state

    def safe_rl_override(
        self,
        grid,
        players,
        bombs,
        my_pos,
        bomb_list,
        danger,
        rule_action,
        rl_action,
    ):
        if rl_action < self.STOP or rl_action > self.BOMB:
            return False
        if rl_action == self.STOP:
            return False

        if rl_action == self.BOMB:
            me = players[self.agent_id]
            bombs_left = int(me[3])
            my_radius = min(5, int(me[4]) + 1)
            bomb_positions = {b["pos"] for b in bomb_list}
            enemies = self.get_enemies(players)
            if not self.can_place_bomb(my_pos, bombs_left, bomb_positions, danger):
                return False
            if not self.good_bomb_spot(grid, my_pos, enemies, my_radius):
                return False
            next_bombs, next_danger = self.get_bomb_info(
                grid,
                players,
                bombs,
                extra_bombs=[(my_pos, self.agent_id, my_radius, 7)],
            )
            return self.has_escape_path(grid, my_pos, next_bombs, next_danger, players)

        if rl_action not in self.MOVE_ACTIONS:
            return False

        rl_pos = self.next_pos(my_pos, rl_action)
        if not self.can_stand(grid, rl_pos, 1, bomb_list, danger):
            return False

        rl_danger_time = self.first_danger_time(rl_pos, danger, from_time=1)
        if rl_danger_time is not None and rl_danger_time <= 2:
            return False

        rl_safety = self.safety_score(grid, rl_pos, bomb_list, danger, start_time=1)
        if rl_safety < self.RL_MIN_SAFETY:
            return False

        rl_trap_risk = self.trap_risk(grid, rl_pos, bomb_list, danger, players, time=1)
        if rl_trap_risk > self.RL_MAX_TRAP_RISK:
            return False

        if rule_action in self.MOVES:
            rule_pos = self.next_pos(my_pos, rule_action)
            if self.can_stand(grid, rule_pos, 1, bomb_list, danger):
                rule_safety = self.safety_score(grid, rule_pos, bomb_list, danger, start_time=1)
                if rl_safety + self.RL_MAX_RULE_SAFETY_DROP < rule_safety:
                    return False

        return True

    def get_enemies(self, players):
        enemies = []
        for i, p in enumerate(players):
            if i != self.agent_id and int(p[2]) == 1:
                enemies.append((int(p[0]), int(p[1])))
        return enemies

    def get_enemy_threats(self, players, bomb_positions):
        threats = []
        for i, p in enumerate(players):
            if i == self.agent_id or int(p[2]) == 0:
                continue
            if int(p[3]) <= 0:
                continue

            pos = (int(p[0]), int(p[1]))
            if pos in bomb_positions:
                continue

            radius = min(5, int(p[4]) + 1)
            threats.append((pos, i, radius, 7))

        return threats

    def close_enemy_with_bomb(self, players, pos, max_dist):
        for i, p in enumerate(players):
            if i == self.agent_id or int(p[2]) == 0 or int(p[3]) <= 0:
                continue
            enemy_pos = (int(p[0]), int(p[1]))
            if abs(pos[0] - enemy_pos[0]) + abs(pos[1] - enemy_pos[1]) <= max_dist:
                return True
        return False

    def can_place_bomb(self, my_pos, bombs_left, bomb_positions, danger):
        if bombs_left <= 0:
            return False
        if my_pos in bomb_positions:
            return False
        if my_pos in danger.get(1, ()):
            return False
        return True

    def good_bomb_spot(self, grid, pos, enemies, radius):
        if self.boxes_hit(grid, pos, radius) >= 1:
            return True
        for enemy in enemies:
            if self.in_blast_line(grid, pos, enemy, radius):
                return True
        return False

    def move_to_items(self, grid, players, start, bombs, danger, priority_only=False):
        my_bombs_left = int(players[self.agent_id][3])
        my_radius = int(players[self.agent_id][4]) + 1
        targets = {}

        for r in range(grid.shape[0]):
            for c in range(grid.shape[1]):
                cell = int(grid[r, c])
                if cell not in (3, 4):
                    continue
                if priority_only and not (
                    (cell == 4 and my_bombs_left <= 1) or (cell == 3 and my_radius <= 2)
                ):
                    continue

                score = 20
                if cell == 4 and my_bombs_left <= 1:
                    score += 15
                if cell == 3 and my_radius <= 2:
                    score += 10
                targets[(r, c)] = score

        return self.bfs_to_best_target(grid, start, targets, bombs, danger, max_depth=14, players=players)

    def move_to_box_spot(self, grid, players, start, bombs, danger, radius):
        bomb_positions = {b["pos"] for b in bombs}
        targets = {}

        for r in range(1, grid.shape[0] - 1):
            for c in range(1, grid.shape[1] - 1):
                pos = (r, c)
                if not self.is_walkable(grid, pos):
                    continue
                if pos in bomb_positions:
                    continue

                boxes = self.boxes_hit(grid, pos, radius)
                if boxes <= 0:
                    continue

                targets[pos] = boxes * self.BOX_TARGET_WEIGHT + self.open_count(grid, pos, bomb_positions)

        return self.bfs_to_best_target(grid, start, targets, bombs, danger, max_depth=16, players=players)

    def move_to_enemy(self, grid, players, start, enemies, bombs, danger, radius, chase_far=False):
        if not enemies:
            return None

        targets = {}
        for r in range(1, grid.shape[0] - 1):
            for c in range(1, grid.shape[1] - 1):
                pos = (r, c)
                if not self.is_walkable(grid, pos):
                    continue

                best = 0
                for enemy in enemies:
                    dist = abs(r - enemy[0]) + abs(c - enemy[1])
                    can_hit = self.in_blast_line(grid, pos, enemy, radius)
                    if can_hit:
                        score = self.ENEMY_LINE_BASE - min(dist, 8)
                    elif dist <= 4:
                        score = self.ENEMY_NEAR_BASE - dist * 3
                    elif chase_far and dist <= 10:
                        score = 12 - dist
                    else:
                        score = 0
                    best = max(best, score)

                if best > 0:
                    targets[pos] = best

        max_depth = 18 if chase_far else 12
        return self.bfs_to_best_target(grid, start, targets, bombs, danger, max_depth=max_depth, players=players)

    def count_cells(self, grid, cell_value):
        count = 0
        for r in range(grid.shape[0]):
            for c in range(grid.shape[1]):
                if int(grid[r, c]) == cell_value:
                    count += 1
        return count

    def find_safe_move(self, grid, start, bombs, danger, players=None, urgent_time=None):
        best_action = None
        best_score = -999999

        for action in (1, 2, 3, 4, 0):
            pos = self.next_pos(start, action)
            if not self.can_stand(grid, pos, 1, bombs, danger):
                continue

            score = self.safety_score(grid, pos, bombs, danger, start_time=1)
            score -= self.trap_risk(grid, pos, bombs, danger, players, time=1)
            bomb_positions = {b["pos"] for b in bombs if b["timer"] >= 1}
            score += self.open_count(grid, pos, bomb_positions) * self.MOVE_OPEN_WEIGHT
            escape_time = self.first_danger_time(pos, danger, from_time=1)
            if escape_time is None:
                score += self.SAFE_TILE_BONUS
            elif escape_time <= 2:
                score -= self.SOON_DANGER_PENALTY
            if action == self.STOP and self.is_dangerous(pos, danger, limit=self.last_danger_time(danger), from_time=1):
                score -= self.STOP_DANGER_PENALTY
            if action == self.STOP and urgent_time is not None and urgent_time <= 3:
                score -= self.STOP_URGENT_PENALTY
            if pos in self.last_positions:
                score -= 2
            if score > best_score:
                best_score = score
                best_action = action

        return best_action

    def has_escape_path(self, grid, start, bombs, danger, players=None):
        if self.safety_score(grid, start, bombs, danger, start_time=1) < self.ESCAPE_SCORE_MIN:
            return False

        escape = self.find_safe_move(grid, start, bombs, danger, players, urgent_time=6)
        return escape is not None and escape != self.STOP

    def safety_score(self, grid, start, bombs, danger, start_time):
        cache_key = (id(bombs), id(danger), start, start_time)
        cached = self._safety_cache.get(cache_key)
        if cached is not None:
            return cached

        last_danger = self.last_danger_time(danger)
        horizon = max(last_danger + 1, start_time + 3)
        horizon = min(horizon, start_time + 10)
        queue = deque([(start, start_time)])
        seen = {(start, start_time)}
        best_fallback = -999999
        best_survival = -999999
        survivor_positions = set()

        while queue:
            pos, time = queue.popleft()

            open_tiles = self.open_count_at_time(grid, pos, bombs, time)
            future_hits = self.future_danger_count(pos, danger, time, horizon)
            fallback = time * 3 + open_tiles * 5 - future_hits * 18
            if future_hits == 0:
                fallback += 35
            best_fallback = max(best_fallback, fallback)

            if time >= horizon:
                survivor_positions.add(pos)
                survival = 120 + open_tiles * 8
                best_survival = max(best_survival, survival)
                continue

            for action in (1, 2, 3, 4, 0):
                nxt = self.next_pos(pos, action)
                next_time = time + 1
                if not self.can_stand(grid, nxt, next_time, bombs, danger):
                    continue
                state = (nxt, next_time)
                if state in seen:
                    continue
                seen.add(state)
                queue.append(state)

        if survivor_positions:
            result = best_survival + len(survivor_positions) * 4
        else:
            result = best_fallback

        self._safety_cache[cache_key] = result
        return result

    def bfs_to_best_target(self, grid, start, targets, bombs, danger, max_depth, players=None):
        if not targets:
            return None

        queue = deque([(start, 0, None)])
        seen = {(start, 0)}
        best_action = None
        best_score = -999999
        candidates = []

        while queue:
            pos, depth, first_action = queue.popleft()

            if pos in targets and first_action is not None:
                score = targets[pos] - depth * 2
                if pos in self.last_positions:
                    score -= 3
                candidates.append((score, pos, depth, first_action))

            if depth >= max_depth:
                continue

            for action in self.MOVE_ACTIONS:
                nxt = self.next_pos(pos, action)
                next_depth = depth + 1
                if not self.can_stand(grid, nxt, next_depth, bombs, danger):
                    continue
                state = (nxt, min(next_depth, 8))
                if state in seen:
                    continue
                seen.add(state)
                if first_action is None:
                    queue.append((nxt, next_depth, action))
                else:
                    queue.append((nxt, next_depth, first_action))

        candidates.sort(reverse=True, key=lambda item: item[0])
        for base_score, pos, depth, first_action in candidates[: self.TARGET_CANDIDATE_LIMIT]:
            safety = self.safety_score(grid, pos, bombs, danger, depth)
            if safety < 45:
                continue
            score = base_score + min(45, safety // 4)
            score -= self.trap_risk(grid, pos, bombs, danger, players, time=depth)
            if score > best_score:
                best_score = score
                best_action = first_action

        return best_action

    def get_bomb_info(self, grid, players, bombs, extra_bomb=None, extra_bombs=None):
        info = []

        for b in bombs:
            owner = int(b[3]) if len(b) > 3 else -1
            radius = 2
            if 0 <= owner < len(players):
                radius = min(5, int(players[owner][4]) + 1)
            info.append(
                {
                    "pos": (int(b[0]), int(b[1])),
                    "timer": max(1, int(b[2])),
                    "radius": radius,
                }
            )

        extras = []
        if extra_bomb is not None:
            extras.append(extra_bomb)
        if extra_bombs:
            extras.extend(extra_bombs)

        for extra in extras:
            pos, owner, radius, timer = extra
            info.append({"pos": pos, "timer": timer, "radius": radius})

        blasts = [self.blast_tiles(grid, b["pos"], b["radius"]) for b in info]

        changed = True
        while changed:
            changed = False
            for i, bomb in enumerate(info):
                for j, other in enumerate(info):
                    if i == j:
                        continue
                    if other["pos"] in blasts[i] and bomb["timer"] < other["timer"]:
                        other["timer"] = bomb["timer"]
                        changed = True

        danger = {}
        for bomb, blast in zip(info, blasts):
            danger.setdefault(bomb["timer"], set()).update(blast)

        return info, danger

    def blast_tiles(self, grid, pos, radius):
        tiles = {pos}
        r0, c0 = pos

        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            for step in range(1, radius + 1):
                pos2 = (r0 + dr * step, c0 + dc * step)
                if not self.in_bounds(grid, pos2):
                    break
                cell = int(grid[pos2[0], pos2[1]])
                if cell == 1:
                    break
                tiles.add(pos2)
                if cell == 2:
                    break

        return tiles

    def boxes_hit(self, grid, pos, radius):
        count = 0
        for tile in self.blast_tiles(grid, pos, radius):
            if int(grid[tile[0], tile[1]]) == 2:
                count += 1
        return count

    def in_blast_line(self, grid, src, dst, radius):
        r1, c1 = src
        r2, c2 = dst

        if r1 == r2 and abs(c1 - c2) <= radius:
            step = 1 if c2 > c1 else -1
            for c in range(c1 + step, c2, step):
                if int(grid[r1, c]) in (1, 2):
                    return False
            return True

        if c1 == c2 and abs(r1 - r2) <= radius:
            step = 1 if r2 > r1 else -1
            for r in range(r1 + step, r2, step):
                if int(grid[r, c1]) in (1, 2):
                    return False
            return True

        return False

    def is_dangerous(self, pos, danger, limit, from_time=0):
        for time, tiles in danger.items():
            if from_time <= time <= limit and pos in tiles:
                return True
        return False

    def first_danger_time(self, pos, danger, from_time=0):
        best = None
        for time, tiles in danger.items():
            if time < from_time or pos not in tiles:
                continue
            if best is None or time < best:
                best = time
        return best

    def last_danger_time(self, danger):
        return max(danger.keys()) if danger else 0

    def future_danger_count(self, pos, danger, from_time, limit):
        count = 0
        for time, tiles in danger.items():
            if from_time <= time <= limit and pos in tiles:
                count += 1
        return count

    def trap_risk(self, grid, pos, bombs, danger, players, time):
        if players is None:
            return 0

        bomb_positions = {b["pos"] for b in bombs if b["timer"] >= time}
        open_tiles = self.open_count(grid, pos, bomb_positions)
        risk = 0

        if open_tiles <= 1:
            risk += 18
        elif open_tiles == 2:
            risk += 6

        if self.is_dangerous(pos, danger, limit=self.last_danger_time(danger), from_time=time):
            risk += 10
            if open_tiles <= 2:
                risk += 18

        for i, p in enumerate(players):
            if i == self.agent_id or int(p[2]) == 0 or int(p[3]) <= 0:
                continue

            enemy_pos = (int(p[0]), int(p[1]))
            dist = abs(pos[0] - enemy_pos[0]) + abs(pos[1] - enemy_pos[1])
            enemy_radius = min(5, int(p[4]) + 1)

            if dist == 0:
                risk += 40
            elif dist == 1:
                risk += 24
            elif dist == 2:
                risk += 8

            if open_tiles <= 1 and dist <= 2:
                risk += 55
            elif open_tiles == 2 and dist <= 1:
                risk += 25

            if self.in_blast_line(grid, enemy_pos, pos, enemy_radius):
                risk += 20
                if open_tiles <= 2:
                    risk += 16

        return risk

    def can_stand(self, grid, pos, time, bombs, danger):
        if not self.is_walkable(grid, pos):
            return False
        if self.bomb_blocks(pos, time, bombs):
            return False
        if pos in danger.get(time, ()):
            return False
        return True

    def bomb_blocks(self, pos, time, bombs):
        for b in bombs:
            if b["pos"] == pos and b["timer"] >= time:
                return True
        return False

    def open_count(self, grid, pos, bomb_positions):
        count = 0
        for action in self.MOVE_ACTIONS:
            nxt = self.next_pos(pos, action)
            if self.is_walkable(grid, nxt) and nxt not in bomb_positions:
                count += 1
        return count

    def open_count_at_time(self, grid, pos, bombs, time):
        count = 0
        for action in self.MOVE_ACTIONS:
            nxt = self.next_pos(pos, action)
            if self.is_walkable(grid, nxt) and not self.bomb_blocks(nxt, time, bombs):
                count += 1
        return count

    def next_pos(self, pos, action):
        dr, dc = self.MOVES[action]
        return pos[0] + dr, pos[1] + dc

    def is_walkable(self, grid, pos):
        if not self.in_bounds(grid, pos):
            return False
        return int(grid[pos[0], pos[1]]) in (0, 3, 4)

    def in_bounds(self, grid, pos):
        r, c = pos
        return 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]
