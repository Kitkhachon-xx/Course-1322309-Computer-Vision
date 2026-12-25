# TASKS.md — task board and file locks

Rules are in `AGENTS.md`. Claim a row (status `doing`) before touching any file.
Files listed on a `doing` or `review` row are locked for everyone else.

Status: `todo` → `doing` → `review` (PR open) → `done`

| ID | Task | Status | Agent | Branch | Files / folders (locked) | Notes |
|----|------|--------|-------|--------|--------------------------|-------|
| T001 | Set up shared multi-agent template | done | claude | main (bootstrap) | AGENTS.md, TASKS.md, CLAUDE.md, GEMINI.md, .gitignore, README.md, .github/, templates/ | copied from 1312414-Data-Scince |
| T002 | Week 01 lecture summary (Image, Pixel and Color) | done | claude | main (owner-approved direct push) | notes/Week-01/Week01_Summary.md | source docs/Week-01/week01.pptx.pdf |
| T003 | Week 02 lecture summary (Point Operations and Histogram Processing) | done | claude | agent/claude/week02-summary | notes/Week-02/, docs/Week-02/, lab/Week-02/ | source docs/Week-02/week02.pptx.pdf + lab02 notebook |
| T004 | Week 03 summary, slides and lab 3 notebook | done | claude | main (owner-approved direct push) | notes/Week-03/, docs/Week-03/, lab/Week-03/ | lab outputs stripped |
