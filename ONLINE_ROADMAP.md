# Traversal Online — Project Roadmap & Milestones

**Target Goal:** Host a free, public website where anyone clicking the link can play against curated Traversal bots (Heuristic & AlphaZero) at any time, and optionally create a 1v1 shareable invite link to play live against a friend (acceptable cold-start wake-up time on free hosting).

---

## Chosen Architecture

- **Frontend:** Unified Continuous 3D Canvas 2D renderer (`static/app.js`) — zero build step, crisp tactical overlays, MCTS arrows, spatial analytics, and desktop + mobile touch controls.
- **Backend:** FastAPI + WebSockets + CPU-only PyTorch with a `PUBLIC_MODE` flag preserving the full local training/evaluation workbench.
- **Free Hosting Target:** Hugging Face Spaces (Docker SDK, Free CPU tier: 2 vCPU / 16 GB RAM; sleeps on idle and wakes on visit) — portable to Fly.io, Railway, or a small VPS at any time.

---

## Milestones

### Milestone 1 — Continuous 3D Board & Real-Time Camera Controls
- [x] Replace piecewise `drawBoard3DCorner` / `drawBoard3DSide` / `drawBoard2D` renderers with a unified continuous `(yaw, pitch, pan, zoom)` 3D camera (`createCamera` + `drawBoardContinuous`).
- [x] Add smooth directional wall shading, exact back-to-front painter's depth sorting, background/foreground finish zone layering, and rotating true-3D frustum pieces.
- [x] Add explicit **Play / Rotate / Translate** mode buttons, **Tilt (Pitch)** slider + live angle readout, hold-to-rotate `⟲` / `⟳` spin controls, and smooth eased compass preset transitions.
- [x] Support mouse ergonomics (left-drag translate when not on a piece, `Ctrl+Left-Drag` / right-drag orbit, middle-drag pan, wheel zoom, double-click reset) and mobile touch gestures (1-finger orbit/pan, 2-finger pinch-zoom + pan).
- [x] Verify geometry/depth-sort math, JS syntax, and UI tests.

### Milestone 2 — Curated Bot Roster & CPU Benchmarking
- [x] Export weights-only checkpoints for selected bots (stripping optimizer state & storing FP16 weights via `online_bots.py` / `prepare_online_bots.py`: `train_v8/best.pt` 34.08 MB → **5.71 MB**, `train_v6/best.pt` 34.08 MB → **5.71 MB**, **11.42 MB total** in `deploy_models/`).
- [x] Define a curated online bot ladder (`ONLINE_BOT_SPECS`: 8 tiers from ~1241 Elo Heuristic Blitz to ~1903 Elo AlphaZero v8 Master, capped at 256 sims).
- [x] Benchmark CPU-only PyTorch inference + MCTS latency on 2 threads (`deploy_models/cpu_benchmark.json`) and add startup Numba/PyTorch warm-up (`warmup_engine()`, wired into `visualizer.py` with `--device` / `--threads`):
  - Startup warm-up (`2` CPU threads): **99.4 ms** (`env=0.4 ms`, `enc=5.2 ms`, `heur=18.6 ms`, `load=33.0 ms`, `mcts=42.3 ms`)
  - AlphaZero `train_v8/best.pt` (`2` CPU threads): `32` sims = **69.3 ms** (`63.7 ms` pure neural), `96` sims = **185.3 ms**, `160` sims = **358.7 ms**, `256` sims = **496.3 ms**
  - Heuristic (`Numba` α-β): `blitz` = **0.9 ms**, `standard` = **17.1 ms**, `master` = **255.1 ms**, `grandmaster` = **1256.2 ms** (omitted from online roster)

### Milestone 3 — Multi-Room Backend & 1v1 Friend Links
- [x] Refactor single global `SESSION` into per-room sessions (`RoomManager` + `Room` in `web_server.py`) with idle TTL eviction and shared read-only model cache.
- [x] Add FastAPI + WebSocket (`/ws/{room_id}`) endpoints for real-time move synchronization, reconnection state recovery, and bot vs. 1v1 human play.
- [x] Implement shareable `?room=<code>` friend links (P1 creator, P2 automatic claim on join, spectator fallback, anti-cheat analysis/simulation lock until match end).
- [x] Add `PUBLIC_MODE` gating to disable local-only workbench routes (`/api/elo/reset`, `/api/elo/tournament`, third-party `traversalgame.com` proxy, local checkpoint browser) and cap MCTS concurrency with a semaphore.

### Milestone 4 — Responsive Layout & Online UX Polish
- [x] Make the 3-column workbench responsive for laptops, tablets, and phones (collapsible `Players` / `Analysis` drawers prioritizing the continuous 3D board, plus iframe-safe storage helpers).
- [x] Add cold-start / connecting status feedback (`#connectionBanner` + `/api/config` & `/api/health` wake-up polling), copy-invite-link UI (`1v1 Friend` / `#friendRoomBanner`), and smooth player onboarding.

### Milestone 5 — Containerization & Free Deployment
- [x] Write a lean CPU-only PyTorch `Dockerfile` (portable) and free Hugging Face Spaces **Gradio SDK (Blank template) · ZeroGPU (Free tier)** runtime (compatible with `CPU Basic` on PRO) (`app.py`, `requirements-space.txt`, `prepare_hf_space.py` → `hf_space_dist/`) bundling static assets and curated weights-only checkpoints (`12.11 MB`).
- [x] Verify bot isolation, 1v1 friend link flow, `PUBLIC_MODE` gating, background engine warmup, `@spaces.GPU` registration, and live `hf_space_dist/app.py` HTTP startup locally end-to-end (`pytest` + live server smoke test).
- [ ] Push `hf_space_dist/` to your Hugging Face Space (`Gradio` -> `Blank` -> `ZeroGPU (Free)`) following `DEPLOY_HF_SPACES.md` and verify on your public Space URL.
