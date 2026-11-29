"""
Multi-Room FastAPI + WebSocket Server for Traversal Online (Milestone 3).

Supports:
  - Isolated per-visitor Solo vs. Bot rooms (`mode="solo"`)
  - 1v1 Friend rooms via shareable `?room=<id>` invite links (`mode="friend"`)
    with automatic P1/P2 seat claiming, spectator fallback, turn enforcement,
    real-time WebSocket move/presence broadcasting, and post-game analysis.
  - Shared in-memory model cache across all rooms + bounded MCTS concurrency
    semaphore for CPU-only hosting (e.g. Hugging Face Spaces 2 vCPU Free tier).
  - `PUBLIC_MODE` gating disabling local-only Elo reset/tournament & import proxy.
"""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from elo_system import EloDatabase
from online_bots import ONLINE_MAX_SIMS, get_curated_online_agents, get_default_online_bot_id, warmup_engine
from traversal_env import TERRAIN_MODES
from visualizer import TIME_CONTROL_PRESETS_LIST, VisualizerSession

logger = logging.getLogger("traversal.web")

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
_ROOM_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"


def _make_room_id(length: int = 7) -> str:
    return "".join(secrets.choice(_ROOM_ALPHABET) for _ in range(length))


def _make_client_token() -> str:
    return secrets.token_urlsafe(18)


def _clean_player_name(name: Optional[str], default: str) -> str:
    cleaned = str(name or "").strip()
    if not cleaned:
        return default
    return cleaned[:24]


@dataclass
class Room:
    room_id: str
    mode: str  # "solo" | "friend"
    session: VisualizerSession
    created_at: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)
    seat_tokens: List[Optional[str]] = field(default_factory=lambda: [None, None])
    seat_names: List[str] = field(default_factory=lambda: ["Player 1", "Player 2"])
    ai_lock: threading.RLock = field(default_factory=threading.RLock)
    conn_lock: threading.Lock = field(default_factory=threading.Lock)
    connections: Dict[WebSocket, Optional[str]] = field(default_factory=dict)

    def touch(self) -> None:
        self.last_activity = time.time()

    def seat_for_token(self, token: Optional[str]) -> Optional[int]:
        if not token:
            return None
        if self.seat_tokens[0] == token:
            return 0
        if self.seat_tokens[1] == token:
            return 1
        return None

    def role_for_token(self, token: Optional[str]) -> str:
        seat = self.seat_for_token(token)
        if self.mode == "solo":
            return "solo" if seat == 0 else "spectator"
        if seat == 0:
            return "p1"
        if seat == 1:
            return "p2"
        return "spectator"

    def presence_snapshot(self) -> Dict[str, Any]:
        with self.conn_lock:
            connected_tokens = set(self.connections.values())
            total_ws = len(self.connections)
        p1_tok, p2_tok = self.seat_tokens
        p1_connected = bool(p1_tok and p1_tok in connected_tokens)
        p2_connected = bool(p2_tok and p2_tok in connected_tokens)
        spectators = sum(
            1
            for tok in connected_tokens
            if tok not in (p1_tok, p2_tok)
        )
        # Count unauthenticated sockets as spectators as well
        anon_ws = 0
        with self.conn_lock:
            for tok in self.connections.values():
                if tok is None:
                    anon_ws += 1
        spectators = max(spectators, 0) + anon_ws
        return {
            "p1_claimed": bool(p1_tok),
            "p2_claimed": bool(p2_tok),
            "p1_connected": p1_connected,
            "p2_connected": p2_connected,
            "p1_name": self.seat_names[0],
            "p2_name": self.seat_names[1],
            "spectators": spectators,
            "total_connections": total_ws,
        }


class RoomManager:
    def __init__(
        self,
        checkpoint_dir: str = "deploy_models",
        public_mode: bool = True,
        device: str = "cpu",
        num_threads: Optional[int] = 2,
        room_ttl_seconds: int = 7200,
        max_rooms: int = 200,
        max_concurrent_ai: int = 2,
    ) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.public_mode = bool(public_mode)
        self.device = device
        self.num_threads = num_threads
        self.room_ttl_seconds = max(30, int(room_ttl_seconds))
        self.max_rooms = max(1, int(max_rooms))
        self.max_concurrent_ai = max(1, int(max_concurrent_ai))
        self.max_sims = ONLINE_MAX_SIMS if self.public_mode else 2000

        self.lock = threading.RLock()
        self.rooms: Dict[str, Room] = {}
        self.shared_model_cache: Dict[str, Tuple[float, Any, Dict[str, Any]]] = {}
        self.shared_cache_lock = threading.RLock()
        self.warmup_info: Optional[Dict[str, Any]] = None
        self.elo_db: Optional[EloDatabase] = None if self.public_mode else EloDatabase()
        self._ai_semaphore: Optional[asyncio.Semaphore] = None
        self._ai_semaphore_loop: Optional[asyncio.AbstractEventLoop] = None

    def get_ai_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._ai_semaphore is None or self._ai_semaphore_loop is not loop:
            self._ai_semaphore = asyncio.Semaphore(self.max_concurrent_ai)
            self._ai_semaphore_loop = loop
        return self._ai_semaphore

    def warm_up(self) -> Dict[str, Any]:
        info = warmup_engine(
            checkpoint_dir=self.checkpoint_dir,
            preload_models=True,
            device=self.device,
            num_threads=self.num_threads,
        )
        preloaded = info.get("preloaded_models", {})
        with self.shared_cache_lock:
            for rel, model in preloaded.items():
                cand = os.path.join(self.checkpoint_dir, rel)
                if os.path.isfile(cand):
                    mtime = os.path.getmtime(cand)
                    meta = {"iteration": getattr(model, "iteration", "?")}
                    self.shared_model_cache[rel] = (mtime, model, meta)
        self.warmup_info = {k: v for k, v in info.items() if k != "preloaded_models"}
        return self.warmup_info

    def cleanup_expired_rooms(self) -> int:
        now = time.time()
        removed = 0
        with self.lock:
            expired = [
                rid
                for rid, r in self.rooms.items()
                if (now - r.last_activity) > self.room_ttl_seconds
                and r.presence_snapshot()["total_connections"] == 0
            ]
            # Also evict very stale rooms even if a dangling connection exists (> 2x TTL)
            very_stale = [
                rid
                for rid, r in self.rooms.items()
                if rid not in expired and (now - r.last_activity) > (self.room_ttl_seconds * 2)
            ]
            for rid in expired + very_stale:
                self.rooms.pop(rid, None)
                removed += 1
        return removed

    def _evict_if_full_locked(self) -> None:
        if len(self.rooms) < self.max_rooms:
            return
        # Prefer evicting oldest idle rooms with zero connections first
        ordered = sorted(
            self.rooms.values(),
            key=lambda r: (r.presence_snapshot()["total_connections"] > 0, r.last_activity),
        )
        while len(self.rooms) >= self.max_rooms and ordered:
            victim = ordered.pop(0)
            self.rooms.pop(victim.room_id, None)

    def create_room(
        self,
        mode: str = "solo",
        terrain_mode: str = "random",
        player_name: Optional[str] = None,
        client_token: Optional[str] = None,
        time_control: Optional[Any] = None,
    ) -> Tuple[Room, str, Optional[int], str]:
        norm_mode = "friend" if str(mode).lower().strip() == "friend" else "solo"
        norm_terrain = terrain_mode if terrain_mode in TERRAIN_MODES else "random"
        token = (client_token or "").strip() or _make_client_token()

        self.cleanup_expired_rooms()

        session = VisualizerSession(
            checkpoint_dir=self.checkpoint_dir,
            elo_db=self.elo_db,
            device=self.device,
            public_mode=self.public_mode,
            shared_model_cache=self.shared_model_cache,
            shared_cache_lock=self.shared_cache_lock,
            max_sims=self.max_sims,
            auto_new_game=False,
        )
        p1_default = "human"
        p2_default = "human" if norm_mode == "friend" else get_default_online_bot_id(self.checkpoint_dir)
        if norm_mode == "solo" and not self.public_mode:
            p2_default = session._default_ai_agent()

        p1_label = _clean_player_name(player_name, "Player 1" if norm_mode == "friend" else "Player")
        p2_label = "Waiting for friend..." if norm_mode == "friend" else "Bot"

        session.set_human_player_name(p1_label)
        session.new_game(
            terrain_mode=norm_terrain,
            p1_agent=p1_default,
            p2_agent=p2_default,
            p1_sims=96,
            p2_sims=96,
            time_control=time_control,
        )
        if norm_mode == "friend":
            session.set_clock_opponent_ready(False)

        with self.lock:
            self._evict_if_full_locked()
            room_id = _make_room_id()
            while room_id in self.rooms:
                room_id = _make_room_id()
            room = Room(
                room_id=room_id,
                mode=norm_mode,
                session=session,
                seat_tokens=[token, None],
                seat_names=[p1_label, p2_label],
            )
            self.rooms[room_id] = room

        seat = 0
        role = room.role_for_token(token)
        return room, token, seat, role

    def get_room(self, room_id: str) -> Optional[Room]:
        clean_id = (room_id or "").strip().lower()
        with self.lock:
            room = self.rooms.get(clean_id)
            if room is not None:
                room.touch()
            return room

    def join_room(
        self,
        room_id: str,
        client_token: Optional[str] = None,
        player_name: Optional[str] = None,
    ) -> Tuple[Room, str, Optional[int], str]:
        room = self.get_room(room_id)
        if room is None:
            raise KeyError(f"Room '{room_id}' not found or expired")

        req_token = (client_token or "").strip() or None
        with self.lock:
            room.touch()
            existing_seat = room.seat_for_token(req_token)
            if existing_seat is not None:
                assert req_token is not None
                if player_name:
                    room.seat_names[existing_seat] = _clean_player_name(
                        player_name, f"Player {existing_seat + 1}"
                    )
                return room, req_token, existing_seat, room.role_for_token(req_token)

            assigned_token = req_token or _make_client_token()
            if room.mode == "friend":
                if room.seat_tokens[0] is None:
                    room.seat_tokens[0] = assigned_token
                    room.seat_names[0] = _clean_player_name(player_name, "Player 1")
                    if room.seat_tokens[1] is not None:
                        room.session.set_clock_opponent_ready(True)
                    return room, assigned_token, 0, "p1"
                if room.seat_tokens[1] is None:
                    room.seat_tokens[1] = assigned_token
                    room.seat_names[1] = _clean_player_name(player_name, "Player 2")
                    if room.seat_tokens[0] is not None:
                        room.session.set_clock_opponent_ready(True)
                    return room, assigned_token, 1, "p2"
                return room, assigned_token, None, "spectator"

            # Solo mode: claim seat 0 if free, otherwise join as spectator
            if room.seat_tokens[0] is None:
                room.seat_tokens[0] = assigned_token
                room.seat_names[0] = _clean_player_name(player_name, "Player")
                return room, assigned_token, 0, "solo"
            return room, assigned_token, None, "spectator"

    def serialize_for_client(
        self,
        room: Room,
        client_token: Optional[str] = None,
        precomputed_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        state = (
            dict(precomputed_state)
            if precomputed_state is not None
            else room.session._serialize_current_state()
        )
        seat = room.seat_for_token(client_token)
        role = room.role_for_token(client_token)
        presence = room.presence_snapshot()
        match_done = bool(state.get("match_done") or state.get("done"))
        can_analyze = True if room.mode == "solo" else match_done
        state["room"] = {
            "room_id": room.room_id,
            "mode": room.mode,
            "role": role,
            "seat": seat,
            "can_analyze": can_analyze,
            "public_mode": self.public_mode,
            **presence,
        }
        return state


async def broadcast_room(
    manager: RoomManager,
    room: Room,
    event_type: str = "state",
) -> None:
    with room.conn_lock:
        targets = list(room.connections.items())
    if not targets:
        return

    base_state: Optional[Dict[str, Any]] = None
    if event_type == "state":
        base_state = await asyncio.to_thread(room.session._serialize_current_state)

    stale_sockets: List[WebSocket] = []
    for ws, tok in targets:
        try:
            if event_type == "state":
                payload = {
                    "type": "state",
                    "state": manager.serialize_for_client(room, tok, precomputed_state=base_state),
                }
            else:
                payload = {
                    "type": "presence",
                    "room": {
                        "room_id": room.room_id,
                        "mode": room.mode,
                        "role": room.role_for_token(tok),
                        "seat": room.seat_for_token(tok),
                        **room.presence_snapshot(),
                    },
                }
            await ws.send_json(payload)
        except Exception:
            stale_sockets.append(ws)

    if stale_sockets:
        with room.conn_lock:
            for ws in stale_sockets:
                room.connections.pop(ws, None)


def _extract_token(
    header_token: Optional[str],
    query_token: Optional[str],
    body: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    if header_token and header_token.strip():
        return header_token.strip()
    if query_token and query_token.strip():
        return query_token.strip()
    if body and isinstance(body.get("client_token"), str) and body["client_token"].strip():
        return body["client_token"].strip()
    return None


def create_app(
    checkpoint_dir: str = "deploy_models",
    public_mode: bool = True,
    device: str = "cpu",
    num_threads: Optional[int] = 2,
    run_warmup: bool = True,
    room_ttl_seconds: int = 7200,
    max_rooms: int = 200,
    max_concurrent_ai: int = 2,
) -> FastAPI:
    manager = RoomManager(
        checkpoint_dir=checkpoint_dir,
        public_mode=public_mode,
        device=device,
        num_threads=num_threads,
        room_ttl_seconds=room_ttl_seconds,
        max_rooms=max_rooms,
        max_concurrent_ai=max_concurrent_ai,
    )

    bg_lock = threading.Lock()
    bg_started = False
    stop_event = threading.Event()
    warmup_done = threading.Event()
    warmup_started = False

    def _run_warmup_thread() -> None:
        try:
            warm = manager.warm_up()
            logger.info(
                "Traversal engine warmed up in %.1f ms (models=%s, device=%s, threads=%s)",
                warm["total_ms"],
                warm["loaded_models"],
                warm["device"],
                warm["num_threads"],
            )
        except Exception as exc:
            logger.exception("Startup warmup failed: %s", exc)
        finally:
            warmup_done.set()

    def _run_reaper_thread() -> None:
        while not stop_event.wait(300.0):
            try:
                manager.cleanup_expired_rooms()
            except Exception as exc:
                logger.exception("Room reaper failed: %s", exc)

    def start_background_services() -> None:
        nonlocal bg_started, warmup_started
        with bg_lock:
            if bg_started:
                return
            bg_started = True
            stop_event.clear()
            if run_warmup:
                warmup_started = True
                warmup_done.clear()
                threading.Thread(
                    target=_run_warmup_thread,
                    name="traversal-warmup",
                    daemon=True,
                ).start()
            else:
                warmup_done.set()

            threading.Thread(
                target=_run_reaper_thread,
                name="traversal-reaper",
                daemon=True,
            ).start()

    def stop_background_services() -> None:
        stop_event.set()

    async def _wait_for_warmup() -> None:
        if warmup_started and not warmup_done.is_set():
            await asyncio.to_thread(warmup_done.wait)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        start_background_services()
        try:
            yield
        finally:
            stop_background_services()

    app = FastAPI(title="Traversal Online", lifespan=lifespan)
    app.state.room_manager = manager
    app.state.start_background_services = start_background_services
    app.state.stop_background_services = stop_background_services

    def _require_room(room_id: str) -> Room:
        room = manager.get_room(room_id)
        if room is None:
            raise HTTPException(status_code=404, detail=f"Room '{room_id}' not found or expired")
        return room

    # -----------------------------------------------------------------------
    # Static UI & Health / Config Routes
    # -----------------------------------------------------------------------
    @app.get("/")
    @app.get("/index.html")
    async def serve_index():
        index_path = os.path.join(STATIC_DIR, "index.html")
        if not os.path.isfile(index_path):
            raise HTTPException(status_code=404, detail="static/index.html not found")
        return FileResponse(index_path, media_type="text/html; charset=utf-8")

    @app.get("/static/{filepath:path}")
    async def serve_static(filepath: str):
        if not filepath or "\x00" in filepath:
            raise HTTPException(status_code=404, detail="Static asset not found")
        real_root = os.path.realpath(STATIC_DIR)
        real_target = os.path.realpath(os.path.join(real_root, filepath))
        if not real_target.startswith(real_root + os.sep) or not os.path.isfile(real_target):
            raise HTTPException(status_code=404, detail="Static asset not found")
        ext = os.path.splitext(real_target)[1].lower()
        mime_map = {
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".svg": "image/svg+xml",
            ".json": "application/json; charset=utf-8",
            ".html": "text/html; charset=utf-8",
            ".png": "image/png",
            ".ico": "image/x-icon",
        }
        return FileResponse(
            real_target,
            media_type=mime_map.get(ext, "application/octet-stream"),
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
            },
        )

    @app.get("/api/health")
    async def api_health():
        with manager.lock:
            active_rooms = len(manager.rooms)
        with manager.shared_cache_lock:
            loaded_models = sorted(manager.shared_model_cache.keys())
        return {
            "status": "ok",
            "public_mode": manager.public_mode,
            "multi_room": True,
            "device": manager.device,
            "active_rooms": active_rooms,
            "loaded_models": loaded_models,
            "warming_up": bool(warmup_started and not warmup_done.is_set()),
            "warmup": manager.warmup_info,
        }

    @app.get("/api/config")
    async def api_config():
        return {
            "public_mode": manager.public_mode,
            "multi_room": True,
            "max_sims": manager.max_sims,
            "device": manager.device,
            "default_bot": get_default_online_bot_id(manager.checkpoint_dir),
            "time_control_presets": TIME_CONTROL_PRESETS_LIST,
            "available_agents": get_curated_online_agents(
                manager.checkpoint_dir,
                include_human=True,
                human_name="Player",
                max_sims=manager.max_sims,
            ),
        }

    # -----------------------------------------------------------------------
    # Public-Mode Gated Local Admin / Third-Party Proxy Routes
    # -----------------------------------------------------------------------
    @app.post("/api/elo/reset")
    @app.post("/api/elo/tournament")
    @app.get("/api/elo/tournament/status")
    @app.post("/api/import_online_game")
    async def public_mode_blocked():
        if manager.public_mode:
            raise HTTPException(status_code=403, detail="Endpoint disabled in public online mode")
        raise HTTPException(status_code=404, detail="Use single-user visualizer.py for local arena tools")

    # -----------------------------------------------------------------------
    # Room Lifecycle & Multi-Room Gameplay Routes
    # -----------------------------------------------------------------------
    @app.post("/api/rooms")
    async def api_create_room(
        request: Request,
        x_client_token: Optional[str] = Header(default=None),
    ):
        body = await request.json() if (await request.body()) else {}
        token_in = _extract_token(x_client_token, None, body)
        room, token, seat, role = await asyncio.to_thread(
            manager.create_room,
            mode=body.get("mode", "solo"),
            terrain_mode=body.get("terrain_mode", "random"),
            player_name=body.get("player_name"),
            client_token=token_in,
            time_control=body.get("time_control"),
        )
        state = await asyncio.to_thread(manager.serialize_for_client, room, token)
        return {
            "room_id": room.room_id,
            "client_token": token,
            "seat": seat,
            "role": role,
            "state": state,
        }

    @app.post("/api/rooms/{room_id}/join")
    async def api_join_room(
        room_id: str,
        request: Request,
        x_client_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        body = await request.json() if (await request.body()) else {}
        tok_in = _extract_token(x_client_token, token, body)
        try:
            room, assigned_tok, seat, role = await asyncio.to_thread(
                manager.join_room,
                room_id,
                client_token=tok_in,
                player_name=body.get("player_name"),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if seat in (0, 1):
            await broadcast_room(manager, room, event_type="state")
        else:
            await broadcast_room(manager, room, event_type="presence")
        state = await asyncio.to_thread(manager.serialize_for_client, room, assigned_tok)
        return {
            "room_id": room.room_id,
            "client_token": assigned_tok,
            "seat": seat,
            "role": role,
            "state": state,
        }

    @app.get("/api/rooms/{room_id}/state")
    async def api_room_state(
        room_id: str,
        x_client_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        room = _require_room(room_id)
        tok = _extract_token(x_client_token, token)
        return await asyncio.to_thread(manager.serialize_for_client, room, tok)

    @app.post("/api/rooms/{room_id}/move")
    async def api_room_move(
        room_id: str,
        request: Request,
        x_client_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        room = _require_room(room_id)
        body = await request.json()
        tok = _extract_token(x_client_token, token, body)
        seat = room.seat_for_token(tok)

        if room.mode == "friend":
            if seat is None:
                raise HTTPException(status_code=403, detail="Spectators cannot make moves")
            with room.session.lock:
                game = room.session.history[room.session.cursor][0]
                if not game.done and int(game.current_player) != seat:
                    raise HTTPException(status_code=403, detail="It is not your turn")

        try:
            action = int(body["action"])
            raw_state = await asyncio.to_thread(room.session.apply_human_move, action)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        await broadcast_room(manager, room, event_type="state")
        return manager.serialize_for_client(room, tok, precomputed_state=raw_state)

    @app.post("/api/rooms/{room_id}/ai_move")
    async def api_room_ai_move(
        room_id: str,
        x_client_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        room = _require_room(room_id)
        tok = _extract_token(x_client_token, token)
        if room.mode == "friend":
            raise HTTPException(status_code=403, detail="AI moves are disabled in 1v1 friend matches")

        await _wait_for_warmup()
        sem = manager.get_ai_semaphore()
        async with sem:
            def _run_ai() -> Dict[str, Any]:
                with room.ai_lock:
                    return room.session.step_ai_move()

            raw_state = await asyncio.to_thread(_run_ai)

        await broadcast_room(manager, room, event_type="state")
        return manager.serialize_for_client(room, tok, precomputed_state=raw_state)

    @app.post("/api/rooms/{room_id}/new_game")
    async def api_room_new_game(
        room_id: str,
        request: Request,
        x_client_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        room = _require_room(room_id)
        body = await request.json() if (await request.body()) else {}
        tok = _extract_token(x_client_token, token, body)
        seat = room.seat_for_token(tok)

        if room.mode == "friend":
            if seat not in (0, 1):
                raise HTTPException(status_code=403, detail="Only seated players can start a rematch")
            tc_arg = body.get("time_control")
            def _new_friend_game() -> Dict[str, Any]:
                st = room.session.new_game(
                    terrain_mode=body.get("terrain_mode", room.session.terrain_mode),
                    p1_agent="human",
                    p2_agent="human",
                    p1_sims=96,
                    p2_sims=96,
                    time_control=tc_arg,
                )
                room.session.set_clock_opponent_ready(
                    bool(room.seat_tokens[0] and room.seat_tokens[1])
                )
                return room.session._serialize_current_state()

            raw_state = await asyncio.to_thread(_new_friend_game)
        else:
            raw_state = await asyncio.to_thread(
                room.session.new_game,
                terrain_mode=body.get("terrain_mode", "random"),
                p1_agent=body.get("p1_agent"),
                p2_agent=body.get("p2_agent"),
                p1_sims=body.get("p1_sims"),
                p2_sims=body.get("p2_sims"),
                time_control=body.get("time_control"),
            )

        await broadcast_room(manager, room, event_type="state")
        return manager.serialize_for_client(room, tok, precomputed_state=raw_state)

    @app.post("/api/rooms/{room_id}/swap_seats")
    async def api_room_swap_seats(
        room_id: str,
        request: Request,
        x_client_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        room = _require_room(room_id)
        body = await request.json() if (await request.body()) else {}
        tok = _extract_token(x_client_token, token, body)
        seat = room.seat_for_token(tok)
        if room.mode != "friend" or seat not in (0, 1):
            raise HTTPException(status_code=403, detail="Only seated 1v1 players can swap sides")

        with manager.lock:
            room.seat_tokens[0], room.seat_tokens[1] = room.seat_tokens[1], room.seat_tokens[0]
            room.seat_names[0], room.seat_names[1] = room.seat_names[1], room.seat_names[0]

        def _swap_friend_game() -> Dict[str, Any]:
            room.session.new_game(
                terrain_mode=body.get("terrain_mode", room.session.terrain_mode),
                p1_agent="human",
                p2_agent="human",
                p1_sims=96,
                p2_sims=96,
                time_control=body.get("time_control"),
            )
            room.session.set_clock_opponent_ready(
                bool(room.seat_tokens[0] and room.seat_tokens[1])
            )
            return room.session._serialize_current_state()

        raw_state = await asyncio.to_thread(_swap_friend_game)
        await broadcast_room(manager, room, event_type="state")
        return manager.serialize_for_client(room, tok, precomputed_state=raw_state)

    @app.post("/api/rooms/{room_id}/settings")
    async def api_room_settings(
        room_id: str,
        request: Request,
        x_client_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        room = _require_room(room_id)
        body = await request.json() if (await request.body()) else {}
        tok = _extract_token(x_client_token, token, body)
        if room.mode == "friend":
            raise HTTPException(status_code=403, detail="Agents are fixed to Human vs Human in 1v1 rooms")
        raw_state = await asyncio.to_thread(
            room.session.update_settings,
            p1_agent=body.get("p1_agent"),
            p2_agent=body.get("p2_agent"),
            p1_sims=body.get("p1_sims"),
            p2_sims=body.get("p2_sims"),
        )
        await broadcast_room(manager, room, event_type="state")
        return manager.serialize_for_client(room, tok, precomputed_state=raw_state)

    @app.post("/api/rooms/{room_id}/analyze")
    async def api_room_analyze(
        room_id: str,
        request: Request,
        x_client_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        room = _require_room(room_id)
        body = await request.json() if (await request.body()) else {}
        tok = _extract_token(x_client_token, token, body)

        if room.mode == "friend" and not room.session.is_match_finished:
            raise HTTPException(
                status_code=403,
                detail="Analysis is locked until the 1v1 match ends",
            )

        await _wait_for_warmup()
        sem = manager.get_ai_semaphore()
        async with sem:
            def _run_ana() -> Dict[str, Any]:
                with room.ai_lock:
                    return room.session.analyze_current_state(
                        ckpt_name=body.get("checkpoint"),
                        num_sims=body.get("num_sims"),
                    )

            raw_state = await asyncio.to_thread(_run_ana)

        return manager.serialize_for_client(room, tok, precomputed_state=raw_state)

    @app.post("/api/rooms/{room_id}/time_control")
    async def api_room_time_control(
        room_id: str,
        request: Request,
        x_client_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        room = _require_room(room_id)
        body = await request.json() if (await request.body()) else {}
        tok = _extract_token(x_client_token, token, body)
        seat = room.seat_for_token(tok)
        if room.mode == "friend" and seat not in (0, 1):
            raise HTTPException(status_code=403, detail="Only seated players can change time control")
        raw_state = await asyncio.to_thread(
            room.session.set_time_control,
            body.get("time_control"),
            restart=bool(body.get("restart", False)),
        )
        if room.mode == "friend":
            room.session.set_clock_opponent_ready(bool(room.seat_tokens[0] and room.seat_tokens[1]))
            raw_state = await asyncio.to_thread(room.session._serialize_current_state)
        await broadcast_room(manager, room, event_type="state")
        return manager.serialize_for_client(room, tok, precomputed_state=raw_state)

    @app.post("/api/rooms/{room_id}/game_review")
    async def api_room_game_review(
        room_id: str,
        request: Request,
    ):
        room = _require_room(room_id)
        body = await request.json() if (await request.body()) else {}
        if room.mode == "friend" and not room.session.is_match_finished:
            raise HTTPException(
                status_code=403,
                detail="Game review is locked until the 1v1 match ends",
            )
        await _wait_for_warmup()
        sem = manager.get_ai_semaphore()
        async with sem:
            def _run_review() -> Dict[str, Any]:
                with room.ai_lock:
                    return room.session.analyze_full_game(
                        ckpt_name=body.get("checkpoint"),
                        num_sims=body.get("num_sims"),
                    )

            return await asyncio.to_thread(_run_review)

    @app.post("/api/rooms/{room_id}/jump")
    async def api_room_jump(
        room_id: str,
        request: Request,
        x_client_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        room = _require_room(room_id)
        body = await request.json() if (await request.body()) else {}
        tok = _extract_token(x_client_token, token, body)
        cursor = int(body.get("cursor", 0))
        raw_state = await asyncio.to_thread(room.session.jump_to_ply, cursor)
        return manager.serialize_for_client(room, tok, precomputed_state=raw_state)

    @app.post("/api/rooms/{room_id}/branch/move")
    async def api_room_branch_move(
        room_id: str,
        request: Request,
        x_client_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        room = _require_room(room_id)
        body = await request.json() if (await request.body()) else {}
        tok = _extract_token(x_client_token, token, body)
        if room.mode == "friend" and not room.session.is_match_finished:
            raise HTTPException(
                status_code=403,
                detail="Analysis branches are locked until the 1v1 match ends",
            )
        try:
            raw_state = await asyncio.to_thread(
                room.session.apply_branch_move,
                action=int(body["action"]),
                source=str(body.get("source", "user")),
                anchor_ply=body.get("anchor_ply"),
                branch_id=body.get("branch_id"),
                branch_cursor=body.get("branch_cursor"),
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return manager.serialize_for_client(room, tok, precomputed_state=raw_state)

    @app.post("/api/rooms/{room_id}/branch/ai_move")
    async def api_room_branch_ai_move(
        room_id: str,
        request: Request,
        x_client_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        room = _require_room(room_id)
        body = await request.json() if (await request.body()) else {}
        tok = _extract_token(x_client_token, token, body)
        if room.mode == "friend" and not room.session.is_match_finished:
            raise HTTPException(
                status_code=403,
                detail="AI review moves are locked until the 1v1 match ends",
            )
        await _wait_for_warmup()
        sem = manager.get_ai_semaphore()
        async with sem:
            def _run_branch_ai() -> Dict[str, Any]:
                with room.ai_lock:
                    return room.session.step_branch_ai_move(
                        ckpt_name=body.get("checkpoint"),
                        num_sims=body.get("num_sims"),
                    )

            raw_state = await asyncio.to_thread(_run_branch_ai)
        return manager.serialize_for_client(room, tok, precomputed_state=raw_state)

    @app.post("/api/rooms/{room_id}/branch/select")
    async def api_room_branch_select(
        room_id: str,
        request: Request,
        x_client_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        room = _require_room(room_id)
        body = await request.json() if (await request.body()) else {}
        tok = _extract_token(x_client_token, token, body)
        raw_state = await asyncio.to_thread(
            room.session.select_branch,
            branch_id=body.get("branch_id"),
            branch_cursor=body.get("branch_cursor"),
            mainline_cursor=body.get("mainline_cursor"),
        )
        return manager.serialize_for_client(room, tok, precomputed_state=raw_state)

    @app.post("/api/rooms/{room_id}/branch/delete")
    async def api_room_branch_delete(
        room_id: str,
        request: Request,
        x_client_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        room = _require_room(room_id)
        body = await request.json() if (await request.body()) else {}
        tok = _extract_token(x_client_token, token, body)
        raw_state = await asyncio.to_thread(
            room.session.delete_branch,
            branch_id=body.get("branch_id"),
        )
        return manager.serialize_for_client(room, tok, precomputed_state=raw_state)

    @app.post("/api/rooms/{room_id}/simulation/start")
    async def api_room_sim_start(
        room_id: str,
        x_client_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        room = _require_room(room_id)
        tok = _extract_token(x_client_token, token)
        if room.mode == "friend" and not room.session.is_match_finished:
            raise HTTPException(
                status_code=403,
                detail="Simulation sandbox is locked until the 1v1 match ends",
            )
        raw_state = await asyncio.to_thread(room.session.start_simulation)
        return manager.serialize_for_client(room, tok, precomputed_state=raw_state)

    @app.post("/api/rooms/{room_id}/simulation/reset")
    async def api_room_sim_reset(
        room_id: str,
        x_client_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        room = _require_room(room_id)
        tok = _extract_token(x_client_token, token)
        raw_state = await asyncio.to_thread(room.session.reset_simulation)
        return manager.serialize_for_client(room, tok, precomputed_state=raw_state)

    @app.post("/api/rooms/{room_id}/simulation/exit")
    async def api_room_sim_exit(
        room_id: str,
        request: Request,
        x_client_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        room = _require_room(room_id)
        body = await request.json() if (await request.body()) else {}
        tok = _extract_token(x_client_token, token, body)
        commit = bool(body.get("commit", False)) and room.mode == "solo"
        raw_state = await asyncio.to_thread(room.session.exit_simulation, commit=commit)
        return manager.serialize_for_client(room, tok, precomputed_state=raw_state)

    @app.post("/api/rooms/{room_id}/analytics")
    @app.get("/api/rooms/{room_id}/analytics")
    async def api_room_analytics(
        room_id: str,
        request: Request,
    ):
        room = _require_room(room_id)
        if room.mode == "friend" and not room.session.is_match_finished:
            raise HTTPException(
                status_code=403,
                detail="Spatial analytics are locked until the 1v1 match ends",
            )
        await _wait_for_warmup()
        ckpt = None
        if request.method == "POST":
            raw_b = await request.body()
            if raw_b:
                body = await request.json()
                ckpt = body.get("checkpoint")
        return await asyncio.to_thread(room.session.compute_board_analytics, ckpt)

    @app.post("/api/rooms/{room_id}/player_name")
    async def api_room_player_name(
        room_id: str,
        request: Request,
        x_client_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        room = _require_room(room_id)
        body = await request.json() if (await request.body()) else {}
        tok = _extract_token(x_client_token, token, body)
        seat = room.seat_for_token(tok)
        clean_name = _clean_player_name(body.get("name"), "Player")
        if seat in (0, 1):
            with manager.lock:
                room.seat_names[seat] = clean_name
            await broadcast_room(manager, room, event_type="presence")
        room.session.set_human_player_name(clean_name)
        return manager.serialize_for_client(room, tok)

    # -----------------------------------------------------------------------
    # Real-Time WebSocket Room Sync
    # -----------------------------------------------------------------------
    @app.websocket("/ws/{room_id}")
    async def ws_room(
        websocket: WebSocket,
        room_id: str,
        token: Optional[str] = Query(default=None),
    ):
        room = manager.get_room(room_id)
        if room is None:
            await websocket.close(code=4404)
            return

        await websocket.accept()
        clean_tok = token.strip() if token and token.strip() else None
        with room.conn_lock:
            room.connections[websocket] = clean_tok
        room.touch()

        try:
            init_state = await asyncio.to_thread(manager.serialize_for_client, room, clean_tok)
            await websocket.send_json({"type": "state", "state": init_state})
            await broadcast_room(manager, room, event_type="presence")

            last_ping = time.monotonic()
            while True:
                rem_s = await asyncio.to_thread(room.session.get_clock_remaining_seconds_for_active)
                wait_s = min(20.0, max(0.15, rem_s + 0.08)) if rem_s is not None else 20.0
                try:
                    msg = await asyncio.wait_for(websocket.receive_json(), timeout=wait_s)
                except asyncio.TimeoutError:
                    flagged = await asyncio.to_thread(room.session.check_timeout)
                    if flagged:
                        await broadcast_room(manager, room, event_type="state")
                    if time.monotonic() - last_ping >= 18.0:
                        await websocket.send_json({"type": "ping"})
                        last_ping = time.monotonic()
                    continue
                room.touch()
                if isinstance(msg, dict):
                    m_type = msg.get("type")
                    if m_type == "ping":
                        await websocket.send_json({"type": "pong"})
                    elif m_type == "clock_check":
                        flagged = await asyncio.to_thread(room.session.check_timeout)
                        if flagged:
                            await broadcast_room(manager, room, event_type="state")
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.debug("WebSocket error in room %s: %s", room_id, exc)
        finally:
            with room.conn_lock:
                room.connections.pop(websocket, None)
            await broadcast_room(manager, room, event_type="presence")

    return app
