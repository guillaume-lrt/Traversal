"""
CLI Tool to Export Weights-Only Checkpoints for Curated Online Bots and
Benchmark CPU Inference / MCTS Latency (Milestone 2).

Usage:
  .venv/bin/python prepare_online_bots.py --export --benchmark --threads 2
  .venv/bin/python prepare_online_bots.py --benchmark-only --out-dir deploy_models
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List

import numpy as np
import torch

from mcts import MCTS
from model import load_model_from_checkpoint
from online_bots import (
    DEFAULT_ONLINE_MODELS,
    ONLINE_BOT_SPECS,
    export_weights_only_checkpoint,
    warmup_engine,
)
from train import HeuristicAgent
from traversal_env import TraversalGame


def export_models(
    src_dir: str,
    out_dir: str,
    models: List[str],
    dtype: str = "fp16",
) -> Dict[str, Any]:
    results: List[Dict[str, Any]] = []
    for rel in models:
        src_path = os.path.join(src_dir, rel)
        dst_path = os.path.join(out_dir, rel)
        if not os.path.isfile(src_path):
            raise FileNotFoundError(f"Source checkpoint not found: {src_path}")
        res = export_weights_only_checkpoint(src_path, dst_path, dtype=dtype, verify=True)
        results.append(res)
        print(
            f"[Export] {rel}: {res['src_bytes']/1e6:.2f} MB -> {res['dst_bytes']/1e6:.2f} MB "
            f"({res['compression_ratio']}x, {dtype}) | "
            f"max_logit_diff={res['max_logit_diff']:.6f}, max_val_diff={res['max_value_diff']:.6f}"
        )

    manifest = {
        "dtype": dtype,
        "models": [
            {
                "relpath": os.path.relpath(r["dst_path"], out_dir).replace("\\", "/"),
                "bytes": r["dst_bytes"],
                "mb": round(r["dst_bytes"] / 1e6, 2),
                "sha256": r["sha256"],
                "iteration": r["iteration"],
                "model_config": r["model_config"],
                "max_logit_diff": r["max_logit_diff"],
                "max_value_diff": r["max_value_diff"],
            }
            for r in results
        ],
        "total_bytes": sum(r["dst_bytes"] for r in results),
        "total_mb": round(sum(r["dst_bytes"] for r in results) / 1e6, 2),
        "bot_tiers": [dict(spec) for spec in ONLINE_BOT_SPECS],
    }
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[Export] Wrote manifest ({manifest['total_mb']:.2f} MB total) -> {manifest_path}")
    return manifest


def run_cpu_benchmark(
    model_dir: str,
    threads: int = 2,
    games: int = 4,
    bench_model_rel: str = "train_v8/best.pt",
) -> Dict[str, Any]:
    torch.set_num_threads(max(1, int(threads)))
    print(f"\n[Benchmark] Warming up Numba & PyTorch CPU ({torch.get_num_threads()} threads)...")
    warm = warmup_engine(
        checkpoint_dir=model_dir,
        preload_models=True,
        device="cpu",
        num_threads=threads,
    )
    print(
        f"[Warmup] total={warm['total_ms']:.1f} ms "
        f"(env={warm['env_ms']:.1f}, enc={warm['encoder_ms']:.1f}, "
        f"heur={warm['heuristic_ms']:.1f}, load={warm['models_load_ms']:.1f}, mcts={warm['mcts_ms']:.1f})"
    )

    model_path = os.path.join(model_dir, bench_model_rel)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Benchmark model not found: {model_path}")
    model, _ = load_model_from_checkpoint(model_path, device="cpu")
    model.eval()

    # Build deterministic early/mid-game positions across `games` terrains
    probe_positions: List[TraversalGame] = []
    for g_idx in range(max(1, int(games))):
        g = TraversalGame(terrain_mode="random", seed=100 + g_idx)
        for _ in range(4):
            legal = np.flatnonzero(g.get_legal_mask())
            if len(legal) == 0 or g.done:
                break
            g.step(int(legal[len(legal) // 2]))
        probe_positions.append(g)

    def _bench_mcts(sims: int, shaping_weight: float, v_tac_weight: float) -> Dict[str, float]:
        times: List[float] = []
        mcts = MCTS(
            model=model,
            device=torch.device("cpu"),
            num_simulations=sims,
            shaping_weight=shaping_weight,
            v_tac_weight=v_tac_weight,
        )
        for g in probe_positions:
            mcts.cache_game_static(g.terrain)
            t0 = time.perf_counter()
            mcts.run(g, add_dirichlet_noise=False, num_simulations=sims)
            times.append((time.perf_counter() - t0) * 1000.0)
        return {
            "mean_ms": round(float(np.mean(times)), 1),
            "min_ms": round(float(np.min(times)), 1),
            "max_ms": round(float(np.max(times)), 1),
        }

    mcts_default_results: Dict[str, Dict[str, float]] = {}
    mcts_pure_results: Dict[str, Dict[str, float]] = {}
    print(f"\n[Benchmark] AlphaZero ({bench_model_rel}) MCTS on CPU ({torch.get_num_threads()} threads):")
    for sims in (32, 96, 160, 256):
        d_res = _bench_mcts(sims, shaping_weight=1.0, v_tac_weight=0.30)
        p_res = _bench_mcts(sims, shaping_weight=0.0, v_tac_weight=0.0)
        mcts_default_results[str(sims)] = d_res
        mcts_pure_results[str(sims)] = p_res
        print(
            f"  sims={sims:>3d} | visualizer-default: {d_res['mean_ms']:6.1f} ms "
            f"(min {d_res['min_ms']:5.1f}, max {d_res['max_ms']:5.1f}) | "
            f"pure-neural: {p_res['mean_ms']:6.1f} ms"
        )

    heuristic_results: Dict[str, Dict[str, float]] = {}
    print("\n[Benchmark] HeuristicAgent (Numba Alpha-Beta):")
    for var in ("blitz", "standard", "master", "grandmaster"):
        ag = HeuristicAgent(variant=var)
        ag.select_action(probe_positions[0])
        times: List[float] = []
        for g in probe_positions:
            t0 = time.perf_counter()
            ag.select_action(g)
            times.append((time.perf_counter() - t0) * 1000.0)
        h_res = {
            "mean_ms": round(float(np.mean(times)), 1),
            "min_ms": round(float(np.min(times)), 1),
            "max_ms": round(float(np.max(times)), 1),
        }
        heuristic_results[var] = h_res
        print(
            f"  {var:<11s} | mean {h_res['mean_ms']:6.1f} ms "
            f"(min {h_res['min_ms']:5.1f}, max {h_res['max_ms']:5.1f})"
        )

    report = {
        "device": "cpu",
        "num_threads": int(torch.get_num_threads()),
        "games": len(probe_positions),
        "model": bench_model_rel,
        "warmup": {k: v for k, v in warm.items() if k != "preloaded_models"},
        "alphazero_default_mcts_ms": mcts_default_results,
        "alphazero_pure_neural_ms": mcts_pure_results,
        "heuristic_ms": heuristic_results,
    }
    os.makedirs(model_dir, exist_ok=True)
    bench_path = os.path.join(model_dir, "cpu_benchmark.json")
    with open(bench_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[Benchmark] Saved report -> {bench_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export curated weights-only checkpoints and benchmark CPU inference."
    )
    parser.add_argument("--src-dir", type=str, default="checkpoints", help="Source checkpoints dir")
    parser.add_argument("--out-dir", type=str, default="deploy_models", help="Export destination dir")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_ONLINE_MODELS),
        help="Relative checkpoint paths to export",
    )
    parser.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16", help="Export weight dtype")
    parser.add_argument("--export", action="store_true", help="Export weights-only checkpoints")
    parser.add_argument("--benchmark", action="store_true", help="Run 2-thread CPU latency benchmark")
    parser.add_argument(
        "--benchmark-only",
        action="store_true",
        help="Skip export and run benchmark directly on --out-dir",
    )
    parser.add_argument("--threads", type=int, default=2, help="PyTorch CPU thread count")
    parser.add_argument("--games", type=int, default=4, help="Number of probe positions per preset")
    args = parser.parse_args()

    do_export = (args.export or not args.benchmark) and not args.benchmark_only
    if do_export:
        export_models(args.src_dir, args.out_dir, list(args.models), dtype=args.dtype)
    if args.benchmark or args.benchmark_only:
        run_cpu_benchmark(args.out_dir, threads=args.threads, games=args.games)


if __name__ == "__main__":
    main()
