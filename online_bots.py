"""
Curated Online Bot Roster, Weights-Only Checkpoint Export, and Startup Warm-up
for Traversal Web Deployment (Milestone 2).
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from encoder import encode_both_static_tensors, encode_dynamic_tensor
from mcts import MCTS
from model import TraversalDualStemNet, load_model_from_checkpoint
from train import HEURISTIC_PRESETS, HeuristicAgent, search_best_heuristic_moves_numba
from traversal_env import TraversalGame

ONLINE_MAX_SIMS = 256
DEFAULT_ONLINE_MODELS: Tuple[str, ...] = ("train_v8/best.pt", "train_v6/best.pt")

_SCALAR_META_KEYS = (
    "iteration",
    "run_name",
    "loss_total",
    "heuristic_win_rate",
    "best_win_rate",
)

# Ordered 8-tier difficulty ladder (~1241 -> ~1903 Elo) for curated online play.
ONLINE_BOT_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "heuristic:blitz",
        "tier": "Novice",
        "label": "Novice · Heuristic Blitz (2-ply) [~1241 Elo]",
        "kind": "heuristic",
        "base_id": "heuristic",
        "variant": "blitz",
        "default_sims": 32,
        "elo_rating": 1241,
        "description": "Fast 2-ply alpha-beta heuristic search (~1 ms/move).",
    },
    {
        "id": "heuristic:standard",
        "tier": "Club",
        "label": "Club · Heuristic Standard (4-ply) [~1319 Elo]",
        "kind": "heuristic",
        "base_id": "heuristic",
        "variant": "standard",
        "default_sims": 96,
        "elo_rating": 1319,
        "description": "Balanced 4-ply alpha-beta heuristic search (~15 ms/move).",
    },
    {
        "id": "train_v6/best.pt:blitz",
        "tier": "Intermediate",
        "label": "Intermediate · AlphaZero v6 Blitz (32 sims) [~1487 Elo]",
        "kind": "alphazero",
        "base_id": "train_v6/best.pt",
        "variant": "blitz",
        "default_sims": 32,
        "elo_rating": 1487,
        "description": "Pure self-play AlphaZero v6 at 32 MCTS simulations.",
    },
    {
        "id": "heuristic:master",
        "tier": "Strong",
        "label": "Strong · Heuristic Master (6-ply) [~1536 Elo]",
        "kind": "heuristic",
        "base_id": "heuristic",
        "variant": "master",
        "default_sims": 256,
        "elo_rating": 1536,
        "description": "Deep 6-ply alpha-beta heuristic search (~190 ms/move).",
    },
    {
        "id": "train_v8/best.pt:blitz",
        "tier": "Advanced",
        "label": "Advanced · AlphaZero v8 Blitz (32 sims) [~1600 Elo]",
        "kind": "alphazero",
        "base_id": "train_v8/best.pt",
        "variant": "blitz",
        "default_sims": 32,
        "elo_rating": 1600,
        "description": "Peak AlphaZero v8 at fast 32 MCTS simulations.",
    },
    {
        "id": "train_v6/best.pt:master",
        "tier": "Expert",
        "label": "Expert · AlphaZero v6 Master (256 sims) [~1727 Elo]",
        "kind": "alphazero",
        "base_id": "train_v6/best.pt",
        "variant": "master",
        "default_sims": 256,
        "elo_rating": 1727,
        "description": "Pure self-play AlphaZero v6 at deep 256 MCTS simulations.",
    },
    {
        "id": "train_v8/best.pt:standard",
        "tier": "Master",
        "label": "Master · AlphaZero v8 Standard (96 sims) [~1838 Elo]",
        "kind": "alphazero",
        "base_id": "train_v8/best.pt",
        "variant": "standard",
        "default_sims": 96,
        "elo_rating": 1838,
        "description": "Recommended balanced AlphaZero v8 opponent (96 MCTS sims).",
    },
    {
        "id": "train_v8/best.pt:master",
        "tier": "Grandmaster",
        "label": "Grandmaster · AlphaZero v8 Master (256 sims) [~1903 Elo]",
        "kind": "alphazero",
        "base_id": "train_v8/best.pt",
        "variant": "master",
        "default_sims": 256,
        "elo_rating": 1903,
        "description": "Full-strength AlphaZero v8 at 256 MCTS simulations.",
    },
)


def _resolve_checkpoint_file(checkpoint_dir: Optional[str], base_id: str) -> Optional[str]:
    """Resolves `base_id` safely inside `checkpoint_dir`, returning None if missing."""
    if not checkpoint_dir or not os.path.isdir(checkpoint_dir):
        return None
    norm_rel = os.path.normpath(base_id).lstrip("/\\")
    if norm_rel.startswith(".."):
        return None
    root = os.path.realpath(checkpoint_dir)
    cand = os.path.realpath(os.path.join(root, norm_rel))
    if cand.startswith(root + os.sep) and os.path.isfile(cand):
        return cand
    base_cand = os.path.realpath(os.path.join(root, os.path.basename(norm_rel)))
    if base_cand.startswith(root + os.sep) and os.path.isfile(base_cand):
        return base_cand
    return None


def get_curated_online_agents(
    checkpoint_dir: Optional[str],
    include_human: bool = True,
    human_name: str = "Player",
    max_sims: int = ONLINE_MAX_SIMS,
) -> List[Dict[str, Any]]:
    """
    Returns the ordered online agent list compatible with the web UI dropdowns.
    AlphaZero tiers are included only when their model file exists in `checkpoint_dir`.
    """
    agents: List[Dict[str, Any]] = []
    if include_human:
        clean_name = (human_name or "Player").strip() or "Player"
        agents.append(
            {
                "id": "human",
                "label": f"Human Player ({clean_name})",
                "kind": "human",
                "elo_rating": 1500,
                "games_played": 0,
                "default_sims": 96,
                "variant": "human",
                "base_id": "human",
                "is_best": True,
                "tier": "Human",
                "description": "Local or linked human player.",
            }
        )

    sim_cap = max(1, int(max_sims))
    for spec in ONLINE_BOT_SPECS:
        kind = spec["kind"]
        if kind == "alphazero" and _resolve_checkpoint_file(checkpoint_dir, spec["base_id"]) is None:
            continue
        entry = dict(spec)
        entry["games_played"] = 0
        entry["is_best"] = True
        if kind == "alphazero":
            entry["default_sims"] = min(int(entry["default_sims"]), sim_cap)
        agents.append(entry)
    return agents


def get_default_online_bot_id(checkpoint_dir: Optional[str]) -> str:
    """Selects the recommended default bot present in `checkpoint_dir`."""
    agents = get_curated_online_agents(checkpoint_dir, include_human=False)
    ids = {ag["id"] for ag in agents}
    if "train_v8/best.pt:standard" in ids:
        return "train_v8/best.pt:standard"
    for ag in agents:
        if ag["kind"] == "alphazero":
            return str(ag["id"])
    return "heuristic:standard"


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_weights_only_checkpoint(
    src_path: str,
    dst_path: str,
    dtype: str = "fp16",
    verify: bool = True,
) -> Dict[str, Any]:
    """
    Exports a training checkpoint into a compact weights-only artifact, stripping
    optimizer, scheduler, and RNG states. Supports `fp16` (~5.7 MB) or `fp32` (~11.4 MB).
    """
    norm_dtype = dtype.lower().strip()
    if norm_dtype not in ("fp16", "fp32"):
        raise ValueError(f"Unsupported export dtype '{dtype}'; expected 'fp16' or 'fp32'")

    target_float_dtype = torch.float16 if norm_dtype == "fp16" else torch.float32
    model_orig, meta_loaded = load_model_from_checkpoint(src_path, device="cpu")
    model_orig.eval()

    exported_sd: Dict[str, torch.Tensor] = {}
    for name, tensor in model_orig.state_dict().items():
        if tensor.is_floating_point():
            exported_sd[name] = tensor.detach().cpu().to(dtype=target_float_dtype)
        else:
            exported_sd[name] = tensor.detach().cpu()

    payload: Dict[str, Any] = {
        "model_state_dict": exported_sd,
        "model_config": model_orig.get_config(),
        "weights_dtype": norm_dtype,
    }
    for key in _SCALAR_META_KEYS:
        if key in meta_loaded:
            val = meta_loaded[key]
            if isinstance(val, (int, float, str, bool)):
                payload[key] = val
            elif hasattr(val, "item"):
                payload[key] = val.item()

    dst_abs = os.path.abspath(dst_path)
    dst_dir = os.path.dirname(dst_abs)
    os.makedirs(dst_dir, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_export_", suffix=".pt", dir=dst_dir)
    os.close(fd)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, dst_abs)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    src_bytes = int(os.path.getsize(src_path))
    dst_bytes = int(os.path.getsize(dst_abs))

    max_logit_diff = 0.0
    max_value_diff = 0.0
    if verify:
        model_reloaded, _ = load_model_from_checkpoint(dst_abs, device="cpu")
        model_reloaded.eval()
        probe_game = TraversalGame(terrain_mode="mountains", seed=42)
        xs0, _ = encode_both_static_tensors(probe_game.terrain)
        xd = encode_dynamic_tensor(probe_game, version=model_orig.encoder_version)
        with torch.inference_mode():
            t_xs = torch.from_numpy(xs0).unsqueeze(0)
            t_xd = torch.from_numpy(xd).unsqueeze(0)
            l_orig, v_orig = model_orig(t_xs, t_xd)
            l_new, v_new = model_reloaded(t_xs, t_xd)
        max_logit_diff = float((l_orig - l_new).abs().max().item())
        max_value_diff = float((v_orig - v_new).abs().max().item())

    return {
        "src_path": os.path.abspath(src_path),
        "dst_path": dst_abs,
        "src_bytes": src_bytes,
        "dst_bytes": dst_bytes,
        "compression_ratio": round(src_bytes / max(1, dst_bytes), 2),
        "dtype": norm_dtype,
        "sha256": _file_sha256(dst_abs),
        "model_config": model_orig.get_config(),
        "iteration": payload.get("iteration"),
        "max_logit_diff": round(max_logit_diff, 6),
        "max_value_diff": round(max_value_diff, 6),
    }


def warmup_engine(
    checkpoint_dir: Optional[str] = None,
    preload_models: bool = True,
    device: str = "cpu",
    num_threads: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Pre-compiles Numba `@njit` kernels (environment, encoder, heuristic alpha-beta,
    and MCTS prior shaping), optionally preloads curated checkpoints, and warms up
    PyTorch inference so the first user move has zero JIT compilation stall.
    """
    t_start = time.perf_counter()
    if num_threads is not None and int(num_threads) > 0:
        torch.set_num_threads(int(num_threads))
    torch_device = torch.device(device)

    # 1. Environment kernels
    t0 = time.perf_counter()
    game = TraversalGame(terrain_mode="mountains", seed=0)
    legal_mask = game.get_legal_mask()
    legal_actions = np.flatnonzero(legal_mask)
    if len(legal_actions) > 0:
        g_step = game.clone()
        g_step.step(int(legal_actions[0]))
    env_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Static + dynamic encoders (v1 & v2)
    t0 = time.perf_counter()
    encode_both_static_tensors(game.terrain)
    encode_dynamic_tensor(game, version="v2")
    encode_dynamic_tensor(game, version="v1")
    encoder_ms = (time.perf_counter() - t0) * 1000.0

    # 3. Heuristic alpha-beta Numba search kernel
    t0 = time.perf_counter()
    HeuristicAgent(variant="blitz").select_action(game)
    blitz_preset = HEURISTIC_PRESETS["blitz"]
    search_best_heuristic_moves_numba(
        game.terrain,
        game.pos,
        game.scores,
        int(game.total_pieces_finished),
        int(game.ply_count),
        int(game.current_player),
        int(blitz_preset["depth"]),
        int(blitz_preset["root_beam"]),
        blitz_preset["inner_limits"],
        game.piece_status,
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.int32),
    )
    heuristic_ms = (time.perf_counter() - t0) * 1000.0

    # 4. Preload curated models & run tiny 2-sim MCTS (both shaped and pure neural paths)
    t0 = time.perf_counter()
    preloaded_models: Dict[str, TraversalDualStemNet] = {}
    if preload_models and checkpoint_dir:
        for rel in DEFAULT_ONLINE_MODELS:
            path = _resolve_checkpoint_file(checkpoint_dir, rel)
            if path is not None:
                m, _ = load_model_from_checkpoint(path, device=torch_device)
                m.eval()
                preloaded_models[rel] = m
    models_load_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    probe_model = next(iter(preloaded_models.values()), None)
    if probe_model is None:
        probe_model = TraversalDualStemNet(value_head_type="gap", encoder_version="v2").to(torch_device)
        probe_model.eval()
    MCTS(
        model=probe_model,
        device=torch_device,
        num_simulations=2,
        shaping_weight=1.0,
        v_tac_weight=0.30,
    ).run(game, add_dirichlet_noise=False)
    MCTS(
        model=probe_model,
        device=torch_device,
        num_simulations=2,
        shaping_weight=0.0,
        v_tac_weight=0.0,
    ).run(game, add_dirichlet_noise=False)
    mcts_ms = (time.perf_counter() - t0) * 1000.0

    total_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "device": str(torch_device),
        "num_threads": int(torch.get_num_threads()),
        "env_ms": round(env_ms, 1),
        "encoder_ms": round(encoder_ms, 1),
        "heuristic_ms": round(heuristic_ms, 1),
        "models_load_ms": round(models_load_ms, 1),
        "mcts_ms": round(mcts_ms, 1),
        "total_ms": round(total_ms, 1),
        "loaded_models": sorted(preloaded_models.keys()),
        "preloaded_models": preloaded_models,
    }
