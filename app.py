"""
Production Entrypoint for Traversal Online (Hugging Face Spaces / Docker).

Runs the FastAPI + WebSocket multi-room server (`web_server.py`) on 0.0.0.0:7860.
- `NUMBA_DISABLE_CUDA=1` and `import spaces` run before any ML/ASGI imports so
  Hugging Face ZeroGPU containers emulate CUDA safely without crashing Numba.
- Uses literal `@spaces.GPU(duration=30)` and launches `demo.launch(...)` natively
  when `gradio` is installed so `spaces/zero/gradio.py` detects the handler and
  registers cleanly with the ZeroGPU broker, while prepending Traversal's FastAPI
  and WebSocket routes so `/` serves the 3D Traversal board directly.
- Interactive bot play and 1v1 matches run on CPU so visitors never exhaust the
  daily ZeroGPU quota.
"""

from __future__ import annotations

import inspect
import os
import threading
from typing import Any, Optional

os.environ.setdefault("NUMBA_DISABLE_CUDA", "1")


class _MockSpaces:
    @staticmethod
    def GPU(duration: int = 60, **_kwargs):
        def _identity(fn):
            return fn

        return _identity


try:
    import spaces  # type: ignore

    HAS_SPACES = True
except ImportError:
    spaces = _MockSpaces()  # type: ignore
    HAS_SPACES = False

import uvicorn

from web_server import create_app


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


PUBLIC_MODE = _env_bool("PUBLIC_MODE", True)
CHECKPOINT_DIR = os.getenv("CHECKPOINT_DIR", "deploy_models")
DEVICE = os.getenv("DEVICE", "cpu")
TORCH_THREADS = int(os.getenv("TORCH_THREADS", "2"))
RUN_WARMUP = _env_bool("RUN_WARMUP", True)
ROOM_TTL_SECONDS = int(os.getenv("ROOM_TTL_SECONDS", "7200"))
MAX_ROOMS = int(os.getenv("MAX_ROOMS", "200"))
MAX_CONCURRENT_AI = int(os.getenv("MAX_CONCURRENT_AI", "2"))

_DOCS_PATHS = frozenset({"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"})


@spaces.GPU(duration=30)
def run_gpu_deep_analysis(terrain_mode: str = "mountains", sims: int = 128) -> str:
    """
    Runs an on-demand AlphaZero opening evaluation on ZeroGPU (when available) or CPU.
    Satisfies HF Spaces' ZeroGPU `@spaces.GPU` startup check without burning GPU quota
    during normal browser gameplay.
    """
    import time
    import torch

    from mcts import MCTS
    from model import TraversalDualStemNet, load_model_from_checkpoint
    from online_bots import _resolve_checkpoint_file
    from traversal_env import TERRAIN_MODES, TraversalGame

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_sims = max(16, min(256, int(sims)))
    mode = terrain_mode if terrain_mode in TERRAIN_MODES else "mountains"

    model_label = "fresh-random-init"
    ckpt_path = None
    for candidate in ("train_v8/best.pt", "train_v6/best.pt"):
        ckpt_path = _resolve_checkpoint_file(CHECKPOINT_DIR, candidate)
        if ckpt_path is not None:
            model_label = candidate
            break

    if ckpt_path is not None:
        model, _ = load_model_from_checkpoint(ckpt_path, device=device)
    else:
        model = TraversalDualStemNet(value_head_type="gap", encoder_version="v2").to(device)
    model.eval()

    game = TraversalGame(terrain_mode=mode, seed=0)
    root = MCTS(
        model=model,
        device=device,
        num_simulations=n_sims,
        shaping_weight=1.0,
        v_tac_weight=0.30,
    ).run(game, add_dirichlet_noise=False)

    q = root.get_root_q()
    p1_win_pct = 50.0 * (q + 1.0)
    best_action, _ = root.select_move_by_temperature(0.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return (
        f"**AlphaZero Opening Analysis**\n\n"
        f"- **Device:** `{device}`\n"
        f"- **Model:** `{model_label}`\n"
        f"- **Terrain:** `{mode}`\n"
        f"- **Simulations:** `{n_sims}`\n"
        f"- **P1 win estimate:** `{p1_win_pct:.1f}%` (`Q = {q:+.3f}`)\n"
        f"- **Best action ID:** `{best_action}`\n"
        f"- **Latency:** `{elapsed_ms:.1f} ms`"
    )


app = create_app(
    checkpoint_dir=CHECKPOINT_DIR,
    public_mode=PUBLIC_MODE,
    device=DEVICE,
    num_threads=TORCH_THREADS,
    run_warmup=RUN_WARMUP,
    room_ttl_seconds=ROOM_TTL_SECONDS,
    max_rooms=MAX_ROOMS,
    max_concurrent_ai=MAX_CONCURRENT_AI,
)

demo: Optional[Any] = None
try:
    import gradio as gr  # type: ignore

    with gr.Blocks(title="Traversal Online — AlphaZero & ZeroGPU Diagnostics") as demo:
        gr.Markdown(
            "# Traversal Online\n"
            "The interactive 3D Traversal board & 1v1 friend arena is served at [`/`](/)."
        )
        with gr.Row():
            _terrain_dd = gr.Dropdown(
                choices=["mountains", "flat", "valley", "ridge"],
                value="mountains",
                label="Opening Terrain",
            )
            _sims_sl = gr.Slider(
                minimum=16,
                maximum=256,
                step=16,
                value=128,
                label="MCTS Simulations",
            )
        _analyze_btn = gr.Button("Run GPU Opening Analysis", variant="primary")
        _analysis_md = gr.Markdown(
            value="Click **Run GPU Opening Analysis** to benchmark ZeroGPU inference."
        )
        _analyze_btn.click(
            fn=run_gpu_deep_analysis,
            inputs=[_terrain_dd, _sims_sl],
            outputs=_analysis_md,
        )
except ImportError:
    demo = None


def _extract_gradio_fastapi(launched: Any, blocks: Any) -> Any:
    first = launched[0] if isinstance(launched, tuple) and launched else launched
    for cand in (
        first,
        getattr(blocks, "app", None),
        getattr(blocks, "server_app", None),
    ):
        if cand is None:
            continue
        router = getattr(cand, "router", None)
        if router is not None and hasattr(router, "routes"):
            return cand
        running_app = getattr(cand, "running_app", None)
        if running_app is not None and getattr(getattr(running_app, "router", None), "routes", None) is not None:
            return running_app
    raise RuntimeError("Could not locate FastAPI instance on launched Gradio server")


def _attach_traversal_to_gradio(gradio_app: Any, traversal_app: Any) -> int:
    custom_routes = [
        route
        for route in traversal_app.router.routes
        if getattr(route, "path", None) not in _DOCS_PATHS
    ]
    gradio_app.router.routes[0:0] = custom_routes
    gradio_app.state.room_manager = traversal_app.state.room_manager
    return len(custom_routes)


def serve(host: str, port: int, block: bool = True) -> Any:
    if demo is not None:
        launch_kwargs: dict[str, Any] = {
            "server_name": host,
            "server_port": port,
            "prevent_thread_lock": True,
        }
        if "ssr_mode" in inspect.signature(demo.launch).parameters:
            launch_kwargs["ssr_mode"] = False

        launched = demo.launch(**launch_kwargs)
        gradio_app = _extract_gradio_fastapi(launched, demo)
        n_routes = _attach_traversal_to_gradio(gradio_app, app)
        app.state.start_background_services()
        print(
            f"[app] Gradio launched natively (HAS_SPACES={HAS_SPACES}, attached {n_routes} Traversal routes)",
            flush=True,
        )

        if block:
            try:
                if hasattr(demo, "block_thread"):
                    demo.block_thread()
                else:
                    threading.Event().wait()
            finally:
                app.state.stop_background_services()
                if hasattr(demo, "close"):
                    try:
                        demo.close()
                    except Exception:
                        pass
        return gradio_app

    uvicorn.run(
        app,
        host=host,
        port=port,
        proxy_headers=True,
        forwarded_allow_ips="*",
    )
    return app


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "7860"))
    serve(host, port, block=True)
