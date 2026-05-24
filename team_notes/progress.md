# Progress Tracking

Theo dõi tiến độ phát triển agent theo từng thay đổi có kiểm chứng.

## Quy ước ghi log

Mỗi mục nên ghi đủ:

- Ngày thực hiện
- Người thực hiện
- Thay đổi chính
- Cách kiểm thử
- Kết quả
- Việc tiếp theo

## Log thay đổi

### 2026-05-24 - Khởi tạo workspace team

**Người thực hiện:** Hưng

**Thay đổi chính:**

- Clone lại repository từ fork `hunglee149/Bomberland-GDGoC-AI-Challenge`.
- Thêm remote `upstream` trỏ về repo gốc `VLTisME/Bomberland-GDGoC-AI-Challenge`.
- Tạo cấu trúc làm việc riêng cho team:
  - `submission/`
  - `experiments/`
  - `team_notes/`
  - `scripts/team/`
- Thêm template agent tối thiểu tại `submission/agent.py`.

**Cách kiểm thử:**

```bash
python -m scripts.participant.run_local_match --agent_paths submission RandomAgent RandomAgent RandomAgent --num_episodes 1 --max_steps 5
```

**Kết quả:**

- Agent trong `submission/` load được.
- Match chạy xong không lỗi.

**Việc tiếp theo:**

- Thiết kế baseline rule-based đầu tiên.
- Thêm benchmark script cho team.
- Ghi kết quả so sánh với các baseline chính thức.

### 2026-05-24 - Tạo branch làm việc

**Người thực hiện:** Codex

**Thay đổi chính:**

- Kiểm tra branch hiện tại là `main`.
- Fetch `origin` và `upstream`.
- Xác nhận `main` đang đồng bộ với:
  - `origin/main`
  - `upstream/main`
- Tạo branch làm việc `team/setup-progress-tracking` từ `main`.

**Cách kiểm thử:**

```bash
git fetch origin
git fetch upstream
git rev-list --left-right --count main...origin/main
git rev-list --left-right --count main...upstream/main
git checkout -b team/setup-progress-tracking
```

**Kết quả:**

- `main...origin/main`: `0 0`
- `main...upstream/main`: `0 0`
- Đã chuyển sang branch `team/setup-progress-tracking`.

**Việc tiếp theo:**

- Commit cấu trúc workspace team và progress tracking.
- Push branch lên `origin`.
- Tạo pull request vào `main` nếu cần review trong nhóm.

### 2026-05-24 - Push branch setup lên fork

**Người thực hiện:** Codex

**Thay đổi chính:**

- Commit cấu trúc workspace team trên branch `team/setup-progress-tracking`.
- Push branch lên `origin`, là fork `hunglee149/Bomberland-GDGoC-AI-Challenge`.
- Tắt push URL của `upstream` để tránh vô tình push lên repo gốc `VLTisME/Bomberland-GDGoC-AI-Challenge`.
- Xác nhận Pull Request sẽ merge từ `team/setup-progress-tracking` vào `main` của chính repo `hunglee149`.

**Cách kiểm thử:**

```bash
git remote -v
git ls-remote --heads origin
git status -sb
```

**Kết quả:**

- `origin` trỏ tới `https://github.com/hunglee149/Bomberland-GDGoC-AI-Challenge.git`.
- `upstream` chỉ còn dùng để fetch, push bị đặt thành `DISABLED`.
- Remote `origin` có branch `team/setup-progress-tracking`.
- Link Pull Request đúng:

```text
https://github.com/hunglee149/Bomberland-GDGoC-AI-Challenge/compare/main...hunglee149:Bomberland-GDGoC-AI-Challenge:team/setup-progress-tracking?expand=1
```

**Việc tiếp theo:**

- Review diff trên GitHub.
- Tạo Pull Request trong repo `hunglee149`.
- Merge PR vào `main`.
- Sau khi merge, pull `origin/main` về local và tạo branch mới cho agent rule-based đầu tiên.

## Backlog

- [ ] Tạo agent rule-based có khả năng né bom cơ bản.
- [ ] Thêm danger map dựa trên bomb timer và radius.
- [ ] Thêm BFS tìm đường tới item/box/enemy.
- [ ] Viết script benchmark nhiều seed trong `scripts/team/`.
- [ ] Ghi lại kết quả benchmark vào `experiments/`.
- [ ] Nghiên cứu reward design nếu thử DQN/RL.
