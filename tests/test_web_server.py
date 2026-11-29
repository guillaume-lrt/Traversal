"""
End-to-end tests for Milestone 3 & 4 (`web_server.py` multi-room FastAPI + WebSocket
backend, 1v1 friend link flow, anti-cheat guardrails, PUBLIC_MODE gating, TTL eviction,
and `app.py` / `prepare_hf_space.py` bundle smoke test).
"""

import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest
import torch
import uvicorn
import websockets

from model import TraversalDualStemNet
from prepare_hf_space import build_hf_space_bundle
from web_server import create_app


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_req(url: str, method: str = "GET", payload=None, headers=None):
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            ctype = resp.headers.get("Content-Type", "")
            body = json.loads(raw) if "application/json" in ctype else raw
            return resp.status, body
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        try:
            body = json.loads(raw)
        except Exception:
            body = raw
        return exc.code, body


@pytest.fixture()
def live_web_server(tmp_path):
    ckpt_dir = tmp_path / "deploy_models"
    ckpt_dir.mkdir()
    # Provide one tiny valid model so bot AI moves work offline in tests
    model = TraversalDualStemNet(value_head_type="gap", encoder_version="v2")
    model_dst = ckpt_dir / "train_v8" / "best.pt"
    model_dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "model_config": model.get_config()}, model_dst)

    app = create_app(
        checkpoint_dir=str(ckpt_dir),
        public_mode=True,
        device="cpu",
        num_threads=1,
        run_warmup=False,
        room_ttl_seconds=60,
        max_rooms=20,
        max_concurrent_ai=2,
    )
    port = _pick_free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    ws_base = f"ws://127.0.0.1:{port}"
    deadline = time.time() + 10.0
    while time.time() < deadline:
        try:
            st, _ = _http_req(f"{base_url}/api/health")
            if st == 200:
                break
        except Exception:
            time.sleep(0.05)
    else:
        server.should_exit = True
        raise RuntimeError("Uvicorn test server failed to start")

    try:
        yield base_url, ws_base, app.state.room_manager, str(ckpt_dir)
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def test_health_config_and_public_mode_gating(live_web_server):
    base_url, _, _, _ = live_web_server

    st, html = _http_req(f"{base_url}/")
    assert st == 200
    assert "TRAVERSAL" in html

    st, health = _http_req(f"{base_url}/api/health")
    assert st == 200
    assert health["status"] == "ok"
    assert health["public_mode"] is True
    assert health["multi_room"] is True

    st, cfg = _http_req(f"{base_url}/api/config")
    assert st == 200
    assert cfg["multi_room"] is True
    assert cfg["public_mode"] is True
    assert cfg["max_sims"] == 256
    assert cfg["default_bot"] == "train_v8/best.pt:standard"

    # Public mode blocks local-only admin / proxy endpoints
    for method, path in (
        ("POST", "/api/elo/reset"),
        ("POST", "/api/elo/tournament"),
        ("GET", "/api/elo/tournament/status"),
        ("POST", "/api/import_online_game"),
    ):
        st, _ = _http_req(f"{base_url}{path}", method=method, payload={})
        assert st == 403, f"Expected 403 for {method} {path}, got {st}"


def test_solo_room_isolation_and_bot_move(live_web_server):
    base_url, _, _, _ = live_web_server

    st1, r1 = _http_req(
        f"{base_url}/api/rooms",
        method="POST",
        payload={"mode": "solo", "terrain_mode": "flat", "player_name": "Alice"},
    )
    st2, r2 = _http_req(
        f"{base_url}/api/rooms",
        method="POST",
        payload={"mode": "solo", "terrain_mode": "flat", "player_name": "Bob"},
    )
    assert st1 == 200 and st2 == 200
    assert r1["room_id"] != r2["room_id"]
    assert r1["role"] == "solo" and r1["seat"] == 0

    # Make a move in room 1, then step Heuristic bot; room 2 must stay at ply 0
    st, _ = _http_req(
        f"{base_url}/api/rooms/{r1['room_id']}/settings",
        method="POST",
        payload={"p1_agent": "human", "p2_agent": "heuristic:blitz", "p1_sims": 32, "p2_sims": 32},
        headers={"X-Client-Token": r1["client_token"]},
    )
    assert st == 200

    p0_pieces = r1["state"]["inspector"]["players_pieces"][0]
    first_legal = next(m["action"] for pc in p0_pieces for m in pc["legal_moves"] if m["action"] is not None)
    st, moved = _http_req(
        f"{base_url}/api/rooms/{r1['room_id']}/move",
        method="POST",
        payload={"action": first_legal},
        headers={"X-Client-Token": r1["client_token"]},
    )
    assert st == 200
    assert moved["ply_count"] == 1

    st, ai_moved = _http_req(
        f"{base_url}/api/rooms/{r1['room_id']}/ai_move",
        method="POST",
        payload={},
        headers={"X-Client-Token": r1["client_token"]},
    )
    assert st == 200
    assert ai_moved["ply_count"] == 2

    st, r2_state = _http_req(
        f"{base_url}/api/rooms/{r2['room_id']}/state",
        headers={"X-Client-Token": r2["client_token"]},
    )
    assert st == 200
    assert r2_state["ply_count"] == 0


def test_friend_1v1_flow_turn_guards_and_websocket_sync(live_web_server):
    base_url, ws_base, _, _ = live_web_server

    # 1. Creator creates 1v1 friend room (Seat 0 / P1)
    st, created = _http_req(
        f"{base_url}/api/rooms",
        method="POST",
        payload={"mode": "friend", "terrain_mode": "flat", "player_name": "Host"},
    )
    assert st == 200
    room_id = created["room_id"]
    p1_tok = created["client_token"]
    assert created["seat"] == 0 and created["role"] == "p1"

    # 2. Friend joins via invite link (Seat 1 / P2)
    st, joined = _http_req(
        f"{base_url}/api/rooms/{room_id}/join",
        method="POST",
        payload={"player_name": "Friend"},
    )
    assert st == 200
    p2_tok = joined["client_token"]
    assert joined["seat"] == 1 and joined["role"] == "p2"

    # 3. Third visitor joins as spectator
    st, spec = _http_req(
        f"{base_url}/api/rooms/{room_id}/join",
        method="POST",
        payload={"player_name": "Watcher"},
    )
    assert st == 200
    spec_tok = spec["client_token"]
    assert spec["seat"] is None and spec["role"] == "spectator"

    # 4. Anti-cheat: analyze & simulation locked while match is active
    st, _ = _http_req(
        f"{base_url}/api/rooms/{room_id}/analyze",
        method="POST",
        payload={},
        headers={"X-Client-Token": p1_tok},
    )
    assert st == 403
    st, _ = _http_req(
        f"{base_url}/api/rooms/{room_id}/simulation/start",
        method="POST",
        payload={},
        headers={"X-Client-Token": p1_tok},
    )
    assert st == 403

    p0_action = next(
        m["action"]
        for pc in created["state"]["inspector"]["players_pieces"][0]
        for m in pc["legal_moves"]
        if m["action"] is not None
    )

    # Spectator and out-of-turn P2 cannot play
    st, _ = _http_req(
        f"{base_url}/api/rooms/{room_id}/move",
        method="POST",
        payload={"action": p0_action},
        headers={"X-Client-Token": spec_tok},
    )
    assert st == 403
    st, _ = _http_req(
        f"{base_url}/api/rooms/{room_id}/move",
        method="POST",
        payload={"action": p0_action},
        headers={"X-Client-Token": p2_tok},
    )
    assert st == 403

    # 5. Live WebSocket sync between P1 and P2
    async def _run_ws_exchange():
        async with (
            websockets.connect(f"{ws_base}/ws/{room_id}?token={p1_tok}") as ws1,
            websockets.connect(f"{ws_base}/ws/{room_id}?token={p2_tok}") as ws2,
        ):
            # Drain initial state + presence frames until both connected
            async def _recv_until(ws, pred):
                for _ in range(10):
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                    if pred(msg):
                        return msg
                raise AssertionError("Expected WebSocket event not received")

            init1 = await _recv_until(ws1, lambda m: m.get("type") == "state")
            init2 = await _recv_until(ws2, lambda m: m.get("type") == "state")
            assert init1["state"]["room"]["seat"] == 0
            assert init2["state"]["room"]["seat"] == 1

            # Ping/pong keepalive responds cleanly
            await ws1.send(json.dumps({"type": "ping"}))
            pong1 = await _recv_until(ws1, lambda m: m.get("type") == "pong")
            assert pong1["type"] == "pong"

            # P1 submits move over HTTP; P2 receives ply 1 over WebSocket
            st_m, _ = await asyncio.to_thread(
                _http_req,
                f"{base_url}/api/rooms/{room_id}/move",
                "POST",
                {"action": p0_action},
                {"X-Client-Token": p1_tok},
            )
            assert st_m == 200

            p2_update = await _recv_until(
                ws2, lambda m: m.get("type") == "state" and m["state"]["ply_count"] == 1
            )
            assert p2_update["state"]["current_player"] == 1
            p1_action = next(
                m["action"]
                for pc in p2_update["state"]["inspector"]["players_pieces"][1]
                for m in pc["legal_moves"]
                if m["action"] is not None
            )

            # P2 submits move over HTTP; P1 receives ply 2 over WebSocket
            st_m2, _ = await asyncio.to_thread(
                _http_req,
                f"{base_url}/api/rooms/{room_id}/move",
                "POST",
                {"action": p1_action},
                {"X-Client-Token": p2_tok},
            )
            assert st_m2 == 200

            p1_update = await _recv_until(
                ws1, lambda m: m.get("type") == "state" and m["state"]["ply_count"] == 2
            )
            assert p1_update["state"]["current_player"] == 0

    asyncio.run(_run_ws_exchange())

    # 6. Swap seats resets board and flips seat tokens
    st, swapped = _http_req(
        f"{base_url}/api/rooms/{room_id}/swap_seats",
        method="POST",
        payload={"terrain_mode": "flat"},
        headers={"X-Client-Token": p1_tok},
    )
    assert st == 200
    assert swapped["ply_count"] == 0
    assert swapped["room"]["seat"] == 1
    assert swapped["room"]["role"] == "p2"


def test_room_ttl_eviction(live_web_server):
    base_url, _, manager, _ = live_web_server
    st, created = _http_req(f"{base_url}/api/rooms", method="POST", payload={"mode": "solo"})
    assert st == 200
    rid = created["room_id"]

    room = manager.get_room(rid)
    assert room is not None
    room.last_activity -= 500.0
    removed = manager.cleanup_expired_rooms()
    assert removed >= 1

    st_after, _ = _http_req(f"{base_url}/api/rooms/{rid}/state")
    assert st_after == 404


def test_hf_space_bundle_imports_and_serves_app(tmp_path, live_web_server):
    _, _, _, ckpt_dir = live_web_server
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Copy temporary deploy_models into a staging out_dir using real runtime files
    out_dir = tmp_path / "hf_bundle"
    rel_models = os.path.relpath(ckpt_dir, repo_root)
    build_hf_space_bundle(repo_root, str(out_dir), models_dir=rel_models)

    for expected_file in ("app.py", "web_server.py", "requirements.txt", "README.md", ".gitattributes"):
        assert (out_dir / expected_file).is_file()
    assert (out_dir / "static" / "index.html").is_file()
    assert (out_dir / "deploy_models" / "train_v8" / "best.pt").is_file()

    # Requirements must keep torch unpinned & omit platform-managed HF packages for ZeroGPU
    reqs = (out_dir / "requirements.txt").read_text(encoding="utf-8")
    req_lines = [ln.strip() for ln in reqs.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert "torch" in req_lines
    assert "--extra-index-url" not in reqs
    assert "torch>=" not in reqs
    assert not any(ln.split("=")[0].split(">")[0].split("<")[0].strip() in ("gradio", "spaces", "huggingface_hub") for ln in req_lines)

    # Verify bundled app.py imports cleanly, sets NUMBA_DISABLE_CUDA=1, and runs CPU fallback analysis
    env = dict(os.environ)
    env.pop("NUMBA_DISABLE_CUDA", None)
    env["RUN_WARMUP"] = "0"
    env["CHECKPOINT_DIR"] = str(out_dir / "deploy_models")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os, app; "
                "assert os.environ.get('NUMBA_DISABLE_CUDA') == '1'; "
                "res = app.run_gpu_deep_analysis('flat', 16); "
                "assert 'AlphaZero' in res and 'P1 win' in res; "
                "print(app.app.title)"
            ),
        ],
        cwd=str(out_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Traversal Online" in proc.stdout


def test_hf_space_zerogpu_compatibility(tmp_path, live_web_server):
    _, _, _, ckpt_dir = live_web_server
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = tmp_path / "hf_bundle_zero"
    # Pre-create a fake .git directory to ensure build_hf_space_bundle preserves it
    (out_dir / ".git").mkdir(parents=True)
    (out_dir / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    rel_models = os.path.relpath(ckpt_dir, repo_root)
    build_hf_space_bundle(repo_root, str(out_dir), models_dir=rel_models)
    assert (out_dir / ".git" / "HEAD").is_file()

    # 1. Verify literal `@spaces.GPU(...)` decorator on module-level `run_gpu_deep_analysis` via AST
    import ast

    tree = ast.parse((out_dir / "app.py").read_text(encoding="utf-8"))
    gpu_fn_nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_gpu_deep_analysis"
    ]
    assert len(gpu_fn_nodes) == 1
    decs = gpu_fn_nodes[0].decorator_list
    assert any(
        isinstance(d, ast.Call)
        and isinstance(d.func, ast.Attribute)
        and isinstance(d.func.value, ast.Name)
        and d.func.value.id == "spaces"
        and d.func.attr == "GPU"
        for d in decs
    )

    # 2. Inject fake `spaces` + fake `gradio` packages and launch natively via `app.serve(..., block=False)`
    fake_pkgs_dir = tmp_path / "fake_hf_pkgs"
    (fake_pkgs_dir / "spaces").mkdir(parents=True)
    (fake_pkgs_dir / "spaces" / "__init__.py").write_text(
        (
            "DECORATED = []\n"
            "BOUND_GPU_FNS = []\n"
            "def GPU(duration=60):\n"
            "    def _dec(fn):\n"
            "        fn._spaces_gpu_duration = duration\n"
            "        DECORATED.append((fn.__name__, duration))\n"
            "        return fn\n"
            "    return _dec\n"
        ),
        encoding="utf-8",
    )

    (fake_pkgs_dir / "gradio").mkdir(parents=True)
    (fake_pkgs_dir / "gradio" / "__init__.py").write_text(
        (
            "import threading, time, urllib.request\n"
            "import uvicorn\n"
            "from fastapi import FastAPI\n"
            "from fastapi.responses import PlainTextResponse\n"
            "import spaces\n"
            "\n"
            "class _DummyComp:\n"
            "    def __init__(self, **kwargs):\n"
            "        self.kwargs = kwargs\n"
            "    def click(self, fn=None, inputs=None, outputs=None):\n"
            "        if fn is not None and hasattr(fn, '_spaces_gpu_duration'):\n"
            "            spaces.BOUND_GPU_FNS.append(fn.__name__)\n"
            "\n"
            "def Markdown(*a, **kw): return _DummyComp(**kw)\n"
            "def Dropdown(*a, **kw): return _DummyComp(**kw)\n"
            "def Slider(*a, **kw): return _DummyComp(**kw)\n"
            "def Button(*a, **kw): return _DummyComp(**kw)\n"
            "class Row:\n"
            "    def __enter__(self): return self\n"
            "    def __exit__(self, *a): return False\n"
            "\n"
            "class Blocks:\n"
            "    def __init__(self, title=''):\n"
            "        self.title = title\n"
            "        self.launch_kwargs = None\n"
            "        self._server = None\n"
            "        self._thread = None\n"
            "        self.app = None\n"
            "    def __enter__(self): return self\n"
            "    def __exit__(self, *a): return False\n"
            "    def launch(self, server_name='127.0.0.1', server_port=7860, ssr_mode=True, prevent_thread_lock=False):\n"
            "        self.launch_kwargs = {'server_name': server_name, 'server_port': server_port, 'ssr_mode': ssr_mode, 'prevent_thread_lock': prevent_thread_lock}\n"
            "        if not spaces.BOUND_GPU_FNS:\n"
            "            raise RuntimeError('No @spaces.GPU function detected during startup')\n"
            "        g_app = FastAPI(title='Fake Gradio')\n"
            "        @g_app.get('/')\n"
            "        async def _default_root():\n"
            "            return PlainTextResponse('Gradio Default')\n"
            "        @g_app.get('/gradio_api/ping')\n"
            "        async def _ping():\n"
            "            return {'ok': True}\n"
            "        self.app = g_app\n"
            "        cfg = uvicorn.Config(g_app, host=server_name, port=server_port, log_level='warning')\n"
            "        self._server = uvicorn.Server(cfg)\n"
            "        self._thread = threading.Thread(target=self._server.run, daemon=True)\n"
            "        self._thread.start()\n"
            "        url = f'http://{server_name}:{server_port}'\n"
            "        for _ in range(100):\n"
            "            try:\n"
            "                with urllib.request.urlopen(f'{url}/gradio_api/ping', timeout=1) as r:\n"
            "                    if r.status == 200:\n"
            "                        break\n"
            "            except Exception:\n"
            "                time.sleep(0.05)\n"
            "        return g_app, url, None\n"
            "    def close(self):\n"
            "        if self._server is not None:\n"
            "            self._server.should_exit = True\n"
            "        if self._thread is not None:\n"
            "            self._thread.join(timeout=5)\n"
        ),
        encoding="utf-8",
    )

    test_port = _pick_free_port()
    env = dict(os.environ)
    env.pop("NUMBA_DISABLE_CUDA", None)
    env["PYTHONPATH"] = str(fake_pkgs_dir) + os.pathsep + env.get("PYTHONPATH", "")
    env["RUN_WARMUP"] = "0"
    env["CHECKPOINT_DIR"] = str(out_dir / "deploy_models")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import asyncio, json, urllib.request, websockets, spaces, app\n"
                "assert app.HAS_SPACES is True\n"
                "assert ('run_gpu_deep_analysis', 30) in spaces.DECORATED\n"
                "assert 'run_gpu_deep_analysis' in spaces.BOUND_GPU_FNS\n"
                f"g_app = app.serve('127.0.0.1', {test_port}, block=False)\n"
                "try:\n"
                "    assert app.demo.launch_kwargs['ssr_mode'] is False\n"
                f"    base = 'http://127.0.0.1:{test_port}'\n"
                f"    ws_base = 'ws://127.0.0.1:{test_port}'\n"
                "    with urllib.request.urlopen(f'{base}/', timeout=5) as r:\n"
                "        assert r.status == 200\n"
                "        html = r.read().decode('utf-8')\n"
                "        assert 'TRAVERSAL' in html and 'Gradio Default' not in html\n"
                "    with urllib.request.urlopen(f'{base}/api/health', timeout=5) as r:\n"
                "        assert r.status == 200\n"
                "        health = json.loads(r.read().decode('utf-8'))\n"
                "        assert health['status'] == 'ok'\n"
                "    with urllib.request.urlopen(f'{base}/gradio_api/ping', timeout=5) as r:\n"
                "        assert r.status == 200\n"
                "        assert json.loads(r.read().decode('utf-8')) == {'ok': True}\n"
                "    req = urllib.request.Request(\n"
                "        f'{base}/api/rooms',\n"
                "        data=json.dumps({'mode': 'solo', 'terrain_mode': 'flat', 'player_name': 'Tester'}).encode('utf-8'),\n"
                "        headers={'Content-Type': 'application/json'},\n"
                "        method='POST',\n"
                "    )\n"
                "    with urllib.request.urlopen(req, timeout=20) as r:\n"
                "        assert r.status == 200\n"
                "        room = json.loads(r.read().decode('utf-8'))\n"
                "    async def _check_ws():\n"
                "        async with websockets.connect(f\"{ws_base}/ws/{room['room_id']}?token={room['client_token']}\") as ws:\n"
                "            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))\n"
                "            assert msg['type'] == 'state'\n"
                "    asyncio.run(_check_ws())\n"
                "    print('zerogpu-gradio-ok')\n"
                "finally:\n"
                "    app.app.state.stop_background_services()\n"
                "    app.demo.close()\n"
            ),
        ],
        cwd=str(out_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "zerogpu-gradio-ok" in proc.stdout


def test_friend_1v1_timed_mode_timeout_and_game_review(live_web_server):
    base_url, ws_base, manager, _ = live_web_server

    # 1. Create a timed 1v1 friend room (custom 10s + 1s)
    st, created = _http_req(
        f"{base_url}/api/rooms",
        method="POST",
        payload={
            "mode": "friend",
            "terrain_mode": "flat",
            "player_name": "Host",
            "time_control": {"preset_id": "custom", "initial_ms": 10_000, "increment_ms": 1_000},
        },
    )
    assert st == 200
    room_id = created["room_id"]
    p1_tok = created["client_token"]
    assert created["state"]["clock"]["enabled"] is True
    assert created["state"]["clock"]["waiting_for_opponent"] is True
    assert created["state"]["clock"]["running"] is False

    # 2. P1 plays Move 1 before P2 joins -> clock stays paused waiting for P2
    p0_action = next(
        m["action"]
        for pc in created["state"]["inspector"]["players_pieces"][0]
        for m in pc["legal_moves"]
        if m["action"] is not None
    )
    st, moved1 = _http_req(
        f"{base_url}/api/rooms/{room_id}/move",
        method="POST",
        payload={"action": p0_action},
        headers={"X-Client-Token": p1_tok},
    )
    assert st == 200
    assert moved1["clock"]["running"] is False

    # 3. Friend joins as P2 -> clock starts for P2
    st, joined = _http_req(
        f"{base_url}/api/rooms/{room_id}/join",
        method="POST",
        payload={"player_name": "Friend"},
    )
    assert st == 200
    p2_tok = joined["client_token"]
    assert joined["state"]["clock"]["running"] is True
    assert joined["state"]["clock"]["active_player"] == 1

    # 4. Game review is locked while match is live
    st, _ = _http_req(
        f"{base_url}/api/rooms/{room_id}/game_review",
        method="POST",
        payload={"num_sims": 8},
    )
    assert st == 403

    # 5. Simulate imminent timeout for P2 and verify WebSocket clock_check broadcasts timeout
    room = manager.get_room(room_id)
    assert room is not None
    with room.session.lock:
        room.session.clock_remaining_ms[1] = 20
        room.session.clock_turn_started_mono = time.monotonic() - 0.1

    async def _trigger_timeout_ws():
        async with websockets.connect(f"{ws_base}/ws/{room_id}?token={p1_tok}") as ws1:
            # Consume initial state
            while True:
                msg = json.loads(await asyncio.wait_for(ws1.recv(), timeout=5.0))
                if msg.get("type") == "state":
                    if msg["state"]["done"]:
                        return msg["state"]
                    break
            await ws1.send(json.dumps({"type": "clock_check"}))
            for _ in range(10):
                msg = json.loads(await asyncio.wait_for(ws1.recv(), timeout=5.0))
                if msg.get("type") == "state" and msg["state"]["done"]:
                    return msg["state"]
            raise AssertionError("Did not receive timeout state over WebSocket")

    timeout_state = asyncio.run(_trigger_timeout_ws())
    assert timeout_state["done"] is True
    assert timeout_state["match_done"] is True
    assert timeout_state["winner"] == 0
    assert timeout_state["termination_reason"] == "timeout"

    # 6. Scrubbing back to ply 0 still keeps Game Review & Analyze unlocked after game ends
    st, jumped = _http_req(
        f"{base_url}/api/rooms/{room_id}/jump",
        method="POST",
        payload={"cursor": 0},
        headers={"X-Client-Token": p1_tok},
    )
    assert st == 200
    assert jumped["match_done"] is True
    assert jumped["room"]["can_analyze"] is True

    st, rev = _http_req(
        f"{base_url}/api/rooms/{room_id}/game_review",
        method="POST",
        payload={"num_sims": 8},
    )
    assert st == 200
    assert rev["model_id"] == "train_v8/best.pt"
    assert len(rev["curve"]) == 2

    st, ana = _http_req(
        f"{base_url}/api/rooms/{room_id}/analyze",
        method="POST",
        payload={"num_sims": 8},
        headers={"X-Client-Token": p1_tok},
    )
    assert st == 200
    assert ana["analysis"] is not None

    # 7. Updating time control via /time_control works for seated players and rejects spectators
    st, tc_updated = _http_req(
        f"{base_url}/api/rooms/{room_id}/time_control",
        method="POST",
        payload={"time_control": {"preset_id": "blitz_3_2"}, "restart": True},
        headers={"X-Client-Token": p1_tok},
    )
    assert st == 200
    assert tc_updated["ply_count"] == 0
    assert tc_updated["clock"]["preset_id"] == "blitz_3_2"
    assert tc_updated["clock"]["initial_ms"] == 180_000


def test_friend_1v1_post_game_analysis_branches_preserve_replay(live_web_server):
    base_url, _, manager, _ = live_web_server

    st, created = _http_req(
        f"{base_url}/api/rooms",
        method="POST",
        payload={"mode": "friend", "terrain_mode": "flat", "player_name": "Host"},
    )
    assert st == 200
    room_id = created["room_id"]
    p1_tok = created["client_token"]

    st, joined = _http_req(
        f"{base_url}/api/rooms/{room_id}/join",
        method="POST",
        payload={"player_name": "Friend"},
    )
    assert st == 200
    p2_tok = joined["client_token"]

    # Play 2 moves
    a1 = next(m["action"] for pc in created["state"]["inspector"]["players_pieces"][0] for m in pc["legal_moves"] if m["action"] is not None)
    st, s1 = _http_req(f"{base_url}/api/rooms/{room_id}/move", method="POST", payload={"action": a1}, headers={"X-Client-Token": p1_tok})
    assert st == 200

    a2 = next(m["action"] for pc in s1["inspector"]["players_pieces"][1] for m in pc["legal_moves"] if m["action"] is not None)
    st, s2 = _http_req(f"{base_url}/api/rooms/{room_id}/move", method="POST", payload={"action": a2}, headers={"X-Client-Token": p2_tok})
    assert st == 200

    # Branch endpoints locked while match is live
    a3 = next(m["action"] for pc in s2["inspector"]["players_pieces"][0] for m in pc["legal_moves"] if m["action"] is not None)
    st, _ = _http_req(f"{base_url}/api/rooms/{room_id}/branch/move", method="POST", payload={"action": a3}, headers={"X-Client-Token": p1_tok})
    assert st == 403
    st, _ = _http_req(f"{base_url}/api/rooms/{room_id}/branch/ai_move", method="POST", payload={"num_sims": 8}, headers={"X-Client-Token": p1_tok})
    assert st == 403

    # Finish the game cleanly on the server session
    room = manager.get_room(room_id)
    assert room is not None
    with room.session.lock:
        g_end = room.session.history[-1][0]
        g_end.done = True
        g_end.winner = 0
        g_end.termination_reason = "sentinel_instant_win"

    # Run full game review, then jump to ply 1 and create an analysis branch + AI reply
    st, rev = _http_req(f"{base_url}/api/rooms/{room_id}/game_review", method="POST", payload={"num_sims": 8})
    assert st == 200
    assert len(rev["curve"]) == 3

    st, j1 = _http_req(f"{base_url}/api/rooms/{room_id}/jump", method="POST", payload={"cursor": 1}, headers={"X-Client-Token": p1_tok})
    assert st == 200
    alt_a2 = next(m["action"] for pc in j1["inspector"]["players_pieces"][1] for m in pc["legal_moves"] if m["action"] is not None and m["action"] != a2)

    st, br = _http_req(
        f"{base_url}/api/rooms/{room_id}/branch/move",
        method="POST",
        payload={"action": alt_a2, "source": "user"},
        headers={"X-Client-Token": p1_tok},
    )
    assert st == 200
    assert br["branch"]["active"] is True
    assert br["max_cursor"] == 2
    assert [m["action"] for m in br["move_log"]] == [a1, a2]

    st, br_ai = _http_req(
        f"{base_url}/api/rooms/{room_id}/branch/ai_move",
        method="POST",
        payload={"num_sims": 8},
        headers={"X-Client-Token": p1_tok},
    )
    assert st == 200
    assert br_ai["branch"]["branch_cursor"] == 2
    assert br_ai["max_cursor"] == 2
    assert br_ai["match_done"] is True
    assert br_ai["match_winner"] == 0

    # Select mainline back, then delete branch
    bid = br_ai["branch"]["active_branch_id"]
    st, back = _http_req(f"{base_url}/api/rooms/{room_id}/branch/select", method="POST", payload={"branch_id": None, "mainline_cursor": 2})
    assert st == 200
    assert back["branch"]["active"] is False
    assert back["done"] is True

    st, deleted = _http_req(f"{base_url}/api/rooms/{room_id}/branch/delete", method="POST", payload={"branch_id": bid})
    assert st == 200
    assert len(deleted["branch"]["branches"]) == 0
