# AGENTS.md — shared rules for every AI agent

This file is the single source of truth for all agents working in this repo
(Claude Code, OpenAI Codex, Gemini CLI / Antigravity, Freebuff, and any other agent).
`CLAUDE.md` and `GEMINI.md` only import this file. Edit rules here, nowhere else.

One human owns this repo and merges every PR. Agents never merge.

## Workflow (every task)

1. `git checkout main && git pull` — start from the latest main.
2. Open `TASKS.md`. Pick a task with status `todo`, or add a new row for the task you were given.
3. **Claim it before editing anything**: set `status: doing`, your agent name, your branch,
   and every file or folder you will touch. Commit **only `TASKS.md`** on `main`
   (`chore(tasks): claim <task>`) and push. This is the only change ever allowed on `main`
   (see Hard rules). If the push is rejected, `git pull --rebase`, re-check the board, retry.
4. Create your branch `agent/<agent-name>/<short-task>` — e.g. `agent/codex/week02-eda`.
   Agent names: `claude`, `codex`, `gemini`, `freebuff`, or your tool's own short name.
   If another agent may be running on the same machine, work in your own worktree:
   `git worktree add ../cv-<agent-name> -b agent/<agent-name>/<short-task>`.
5. Do the work on the branch. Commit small, e.g. `feat(week02): add EDA notebook`.
6. When done: push the branch, open a PR to `main` with `.github/pull_request_template.md`,
   then set your row to `review` on `main` (TASKS.md only, as in step 3). Then stop.
7. After the owner merges, the row becomes `done`.

## Hard rules

- **Never push to `main`** — the single exception is a commit that changes nothing but `TASKS.md`.
- **Never merge PRs, never force-push.**
- **Never edit a file or folder claimed by another `doing`/`review` row in `TASKS.md`.**
  If you need it, add a note in your row and ask the owner instead.
- Never delete or rewrite files under `docs/` (course material from the instructor).
- Never commit secrets (`.env`, API keys, tokens) or large datasets (see Data below).
- If `git pull` conflicts, stop and report; do not resolve someone else's changes by guessing.

## Repo layout

```
activity/Week-XX/     in-class activities, one folder per week (Week-01, Week-02, ...)
docs/Week-XX/         lecture slides/PDFs from the instructor (read-only for agents)
lab/Week-XX/          lab notebooks (WeekXX_Lab_<Topic>.ipynb) and their small outputs
notes/Week-XX/        lecture summaries (WeekXX_Summary.md)
templates/            shared templates every agent must use
Mini-Project/         the course mini project
data/raw/             original datasets — git-ignored, never committed
data/processed/       small derived files (< 10 MB) may be committed
models/               trained weights — git-ignored, never committed
TASKS.md              task board / file locks shared by all agents
```

- Week folders are always two digits: `Week-01`, not `Week-1` or `W-01`.
- File names: `WeekXX_<Topic>.<ext>` — e.g. `Week02_Lab_Filtering.ipynb`.
- Lecture summaries: copy `templates/lecture-summary.md` to `notes/Week-XX/WeekXX_Summary.md`
  and follow its sections. Write in Thai, keep technical terms in English, and state only
  what the source material says. Reference example: `notes/Week-01/Week01_Summary.md` in the 1312414-Data-Scince repo.

## Data, images and notebooks

- Python notebooks: clear large outputs (big image grids) before committing; keep paths relative to the repo root.
- Datasets (images/videos) go in `data/raw/` (ignored). Write in the README of the task how to obtain them.
- Model weights (`*.pt`, `*.pth`, `*.onnx`, `*.h5`, ...) go in `models/` (ignored); note where to download them.
- No file over 50 MB is ever committed.
