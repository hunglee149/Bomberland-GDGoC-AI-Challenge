# Agent hbt

Tài liệu này mô tả agent đang được nộp trong `submission/agent.py`.

## Tổng Quan

Agent `hbt` mặc định đang chạy rule-based policy để nộp bài ổn định. Trong code có thêm một nhánh DQN reinforcement learning policy làm advisor, nhưng nhánh này đang để experimental và chỉ bật qua candidate `hybrid_rl` khi benchmark.

Thứ tự ưu tiên chính:

1. Sống sót và thoát khỏi bom thật.
2. Tránh bị enemy cầm bom nhốt vào góc hoặc dead-end.
3. Chỉ đặt bom khi có giá trị và có đường thoát.
4. Ưu tiên phá box để thắng tie-break.
5. Nhặt item quan trọng.
6. Gây áp lực lên enemy khi có vị trí tốt.

Tie-break của server ưu tiên theo thứ tự:

```text
kills > boxes > items > bombs
```

Vì vậy agent hiện tại nghiêng về phá box và giữ mạng, thay vì đuổi enemy quá liều.

## Luồng Ra Quyết Định

Mỗi turn, agent xử lý theo thứ tự:

1. Đọc `map`, `players`, `bombs`.
2. Tính danger map từ bom thật, bao gồm cả chain reaction.
3. Nếu đang nằm trong blast trong 6 tick tới, chạy trước.
4. Nếu enemy có bom đang đứng cùng ô hoặc kề ô, ưu tiên đi ra vùng mở.
5. Nếu có thể đặt bom và có đường thoát, đặt bom.
6. Tìm item ưu tiên:
   - capacity nếu còn ít bom.
   - radius nếu radius còn thấp.
7. Đi tới vị trí phá được nhiều box theo radius hiện tại.
8. Nhặt item thường nếu gần và an toàn.
9. Tìm vị trí có thể gây áp lực lên enemy; nếu map đã hết box, agent chase enemy xa hơn để tăng cơ hội tạo kill/tie-break.
10. Nếu không có mục tiêu rõ ràng, chọn nước đi an toàn nhất.

Nếu `RL_ENABLED=True`, sau khi rule policy chọn xong action, agent hỏi thêm DQN policy nếu checkpoint load được. DQN chỉ được override khi:

- Agent không đang trong danger trong 6 tick tới.
- Không có enemy cầm bom đứng cùng ô hoặc kề ô.
- Action hợp lệ, không đứng yên, không đi vào danger gần.
- Nếu đặt bom thì bomb spot phải có giá trị và có đường thoát.
- Safety score không thấp hơn rule action quá nhiều.
- Action nằm trong candidate set do rule/safety tạo.
- Q-value của DQN phải cao hơn rule action một margin nhỏ.

## Safety Model

Agent tính blast của từng quả bom theo radius của owner tại thời điểm đặt bom. Nếu một quả bom nằm trong blast của quả bom khác có timer sớm hơn, timer của quả bom đó được cập nhật theo chain reaction.

Các hàm quan trọng:

- `get_bomb_info`: tạo danh sách bom và danger map.
- `first_danger_time`: tìm tick sớm nhất mà một ô bị nổ.
- `find_safe_move`: chọn nước đi an toàn, phạt nặng việc đứng yên trong blast.
- `safety_score`: BFS theo thời gian để kiểm tra có sống qua horizon hay không.
- `trap_risk`: phạt dead-end, enemy cầm bom ở gần, và line-of-fire của enemy.
- `hybrid_action`: cho DQN đề xuất action sau rule policy.
- `safe_rl_override`: lọc action RL bằng legality, safety, escape và trap-risk.

## Reinforcement Learning

RL policy ưu tiên checkpoint narrow-RL mới:

```text
submission/rl_policy.pth
```

Nếu chưa có checkpoint này, agent có thể dùng checkpoint DQN cũ:

```text
submission/2737502_global_step.pth
```

Agent sẽ load checkpoint cùng thư mục với `submission/agent.py`. Khi chạy local trong repo, nếu file không có trong `submission/`, agent có thể fallback sang:

```text
agent/dqn_agent/2737502_global_step.pth
```

Nếu thiếu checkpoint hoặc không import được `torch`, agent tự fallback về rule-based policy.

Hiện benchmark gần nhất vẫn cho thấy `rule_only` tốt hơn `hybrid_rl`, nên `RL_ENABLED` đang mặc định là `False` trong `submission/agent.py`. Dùng script sau để tiếp tục train/evaluate RL:

```powershell
python -u .\scripts\team\rl_improve_loop.py --device cuda
```

## Heuristic Hiện Tại

Các constant đang dùng:

```python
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
```

Biến thể này được chọn sau khi tune rule-agent. Nó cho kết quả tốt hơn bản `current` cũ trong gauntlet deterministic:

```text
current: rank0 8/15, avg_rank 0.53
farmer:  rank0 11/15, avg_rank 0.27
```

## Các Lỗi Đã Sửa

### Match `match_20260616_035846_185435.json`

Lỗi cũ: ở step 33, agent chui vào góc `(1,1)` khi enemy cầm bom ở gần, sau đó bị khóa lối và chết.

Bản mới: ở step 33, action đổi từ `1` sang `2`, tránh đi vào góc.

### Match `match_20260616_044722_926653.json`

Lỗi cũ: agent đặt bom ở `(7,7)`, đứng ở `(7,5)` tới lúc bom nổ và tự chết.

Bản mới: ở step 109 và 110, action đổi từ `0` sang `2`, thoát khỏi blast.

## Benchmark Gần Nhất

Lệnh test nhanh:

```powershell
python -m py_compile .\submission\agent.py .\scripts\team\tune_rule_agent.py
python -m scripts.participant.run_local_match --agent_paths submission RandomAgent RandomAgent RandomAgent --num_episodes 20 --max_steps 500 --seed 926653
python -u .\scripts\team\tune_rule_agent.py --episodes-per-suite 5 --seed 926653 --suites rule mixed tactical --candidates current
```

Kết quả gần nhất:

```text
RandomAgent x3: 20/20 wins
Gauntlet seed 926653: rank0 21/30, avg_rank 0.30, survive 1.00
Gauntlet seed 777777: rank0 26/30, avg_rank 0.20, survive 1.00
Gauntlet seed 123456: rank0 24/30, avg_rank 0.20, survive 1.00
```

## Tune Tiếp

Dùng script sau để so các biến thể heuristic:

```powershell
python -u .\scripts\team\tune_rule_agent.py --episodes-per-suite 5 --seed 926653 --suites rule mixed tactical
```

Nếu một biến thể thắng ổn định, copy các override của biến thể đó vào constants trong `submission/agent.py`.

## Đóng Gói Nộp Bài

File nộp là:

```text
submission.zip
```

Với bản rule-only hiện tại, zip chỉ cần chứa `agent.py` ở root. Kiểm tra bằng:

```powershell
tar -tf .\submission.zip
```

Kết quả đúng:

```text
agent.py
```

Nếu sau này `hybrid_rl` vượt `rule_only` ổn định, zip thêm `rl_policy.pth` ở root và bật `RL_ENABLED=True`.
