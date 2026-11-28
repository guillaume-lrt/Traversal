"""
Unit tests for Milestone 2 (`online_bots.py`, FP16->FP32 upcast in `model.py`,
and CPU device option in `visualizer.py`).
"""

import os

import pytest
import torch

from elo_system import EloDatabase
from encoder import encode_both_static_tensors, encode_dynamic_tensor
from model import TraversalDualStemNet, load_model_from_checkpoint
from online_bots import (
    ONLINE_MAX_SIMS,
    export_weights_only_checkpoint,
    get_curated_online_agents,
    get_default_online_bot_id,
    warmup_engine,
)
from traversal_env import TraversalGame
from visualizer import VisualizerSession


def test_export_weights_only_fp16_and_fp32_strips_optimizer_and_preserves_outputs(tmp_path):
    model = TraversalDualStemNet(value_head_type="gap", encoder_version="v2")
    model.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # Run one dummy step so AdamW populates non-empty optimizer state buffers
    xs = torch.randn(2, 4, 10, 10)
    xd = torch.randn(2, 35, 10, 10)
    logits, val = model(xs, xd)
    loss = logits.pow(2).mean() + val.pow(2).mean()
    loss.backward()
    opt.step()

    full_ckpt_path = tmp_path / "full.pt"
    torch.save(
        {
            "iteration": 555,
            "run_name": "test_run",
            "model_state_dict": model.state_dict(),
            "model_config": model.get_config(),
            "optimizer_state_dict": opt.state_dict(),
            "scheduler_state_dict": {"last_epoch": 555},
            "torch_rng_state": torch.get_rng_state(),
            "heuristic_win_rate": 0.975,
        },
        full_ckpt_path,
    )

    fp32_path = tmp_path / "weights_fp32.pt"
    fp16_path = tmp_path / "weights_fp16.pt"

    res32 = export_weights_only_checkpoint(str(full_ckpt_path), str(fp32_path), dtype="fp32", verify=True)
    res16 = export_weights_only_checkpoint(str(full_ckpt_path), str(fp16_path), dtype="fp16", verify=True)

    assert res16["dst_bytes"] < res32["dst_bytes"] * 0.55
    assert res16["dst_bytes"] < res16["src_bytes"] * 0.25
    assert res16["max_logit_diff"] < 0.05
    assert res16["max_value_diff"] < 0.01

    raw16 = torch.load(fp16_path, map_location="cpu", weights_only=False)
    for stripped_key in ("optimizer_state_dict", "scheduler_state_dict", "torch_rng_state", "np_rng_state"):
        assert stripped_key not in raw16
    assert raw16["weights_dtype"] == "fp16"
    assert raw16["iteration"] == 555

    reloaded, meta = load_model_from_checkpoint(str(fp16_path), device="cpu")
    reloaded.eval()
    assert meta["iteration"] == 555
    for param in reloaded.parameters():
        assert param.dtype == torch.float32

    g = TraversalGame(terrain_mode="mountains", seed=42)
    xs0, _ = encode_both_static_tensors(g.terrain)
    xd_np = encode_dynamic_tensor(g, version="v2")
    with torch.inference_mode():
        t_xs = torch.from_numpy(xs0).unsqueeze(0)
        t_xd = torch.from_numpy(xd_np).unsqueeze(0)
        l_orig, v_orig = model(t_xs, t_xd)
        l_rel, v_rel = reloaded(t_xs, t_xd)
    assert (l_orig - l_rel).abs().max().item() < 0.05
    assert (v_orig - v_rel).abs().max().item() < 0.01


def test_curated_online_roster_filters_missing_models_and_caps_sims(tmp_path):
    empty_dir = tmp_path / "empty_ckpts"
    empty_dir.mkdir()

    # Empty dir falls back cleanly to Human + 3 Heuristic tiers
    agents_empty = get_curated_online_agents(str(empty_dir), include_human=True, human_name="Alex")
    assert agents_empty[0]["id"] == "human"
    assert "Alex" in agents_empty[0]["label"]
    assert all(ag["kind"] == "heuristic" for ag in agents_empty[1:])
    assert [ag["id"] for ag in agents_empty[1:]] == [
        "heuristic:blitz",
        "heuristic:standard",
        "heuristic:master",
    ]
    assert get_default_online_bot_id(str(empty_dir)) == "heuristic:standard"

    # Populate both curated AlphaZero checkpoints
    model = TraversalDualStemNet(value_head_type="gap", encoder_version="v2")
    for rel in ("train_v8/best.pt", "train_v6/best.pt"):
        dst = empty_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": model.state_dict(), "model_config": model.get_config()}, dst)

    agents_full = get_curated_online_agents(str(empty_dir), include_human=False, max_sims=ONLINE_MAX_SIMS)
    assert len(agents_full) == 8
    for ag in agents_full:
        if ag["kind"] == "alphazero":
            assert ag["default_sims"] <= ONLINE_MAX_SIMS
    assert get_default_online_bot_id(str(empty_dir)) == "train_v8/best.pt:standard"


def test_warmup_engine_runs_cleanly_on_cpu(tmp_path):
    model = TraversalDualStemNet(value_head_type="gap", encoder_version="v2")
    src = tmp_path / "src.pt"
    torch.save({"model_state_dict": model.state_dict(), "model_config": model.get_config()}, src)

    ckpt_dir = tmp_path / "deploy"
    export_weights_only_checkpoint(str(src), str(ckpt_dir / "train_v8" / "best.pt"), dtype="fp16", verify=False)

    res = warmup_engine(checkpoint_dir=str(ckpt_dir), preload_models=True, device="cpu", num_threads=2)
    assert res["device"] == "cpu"
    assert res["num_threads"] == 2
    assert res["total_ms"] > 0.0
    assert res["loaded_models"] == ["train_v8/best.pt"]
    assert "train_v8/best.pt" in res["preloaded_models"]


def test_visualizer_session_explicit_cpu_device(tmp_path):
    db = EloDatabase(db_path=str(tmp_path / "elo.json"))
    session = VisualizerSession(checkpoint_dir=str(tmp_path / "ckpts"), elo_db=db, device="cpu")
    assert session.device == torch.device("cpu")
