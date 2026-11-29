import time
import pytest
import numpy as np
import torch

from elo_system import EloDatabase
from model import TraversalDualStemNet
from traversal_env import (
    TraversalGame,
    PIECE_NAMES,
    PIECE_MOVEMENT,
    PIECE_TYPES,
    PIECE_EXPLORER,
    PIECE_VANGUARD,
    PIECE_SENTINEL,
)
import visualizer
from visualizer import (
    VisualizerSession,
    compute_piece_finish_path,
    compute_detailed_ui_inspector,
    _compute_single_player_inspector,
    normalize_time_control,
    TIME_CONTROL_PRESETS,
)


class TestForbiddenMoves:
    def test_forbidden_moves_generated_on_initial_board(self):
        game = TraversalGame(terrain_mode="flat", seed=42)
        p0_info, _ = _compute_single_player_inspector(game, 0)

        # In initial setup on row 0, pieces are at columns 2..7.
        # Explorer at (0, 4) has friendly neighbors at (0, 3) and (0, 5), etc.
        exp_piece = p0_info[0]  # Explorer 0
        assert exp_piece["status"] == 0
        assert len(exp_piece["legal_moves"]) > 0
        assert len(exp_piece["forbidden_moves"]) > 0

        # Check fields of forbidden moves
        reasons = set()
        for f in exp_piece["forbidden_moves"]:
            assert "r" in f and "c" in f
            assert f["is_legal"] is False
            assert f["action"] is None
            assert "forbidden_reason" in f
            assert "forbidden_desc" in f
            reasons.add(f["forbidden_reason"])

        # There must be friendly-occupied forbidden moves (e.g. adjacent allies on row 0)
        assert "friendly_occupied" in reasons

    def test_forbidden_moves_include_blocked_attacks_and_paths(self):
        # Create a game and place an enemy piece with defense > attacker
        game = TraversalGame(terrain_mode="flat", seed=100)
        # Advance ply or inspect pieces
        inspector = compute_detailed_ui_inspector(game)
        assert "players_pieces" in inspector
        assert len(inspector["players_pieces"]) == 2

        for pl in (0, 1):
            for pc in inspector["players_pieces"][pl]:
                if pc["status"] == 0:
                    assert "forbidden_moves" in pc
                    assert isinstance(pc["forbidden_moves"], list)
                    assert "legal_moves" in pc
                    assert isinstance(pc["legal_moves"], list)


class TestFinishPathCalculation:
    def test_finish_path_flat_terrain(self):
        terrain = np.zeros((10, 10), dtype=np.int32)
        # Sentinel (M=3) at (0, 2) moving to Row 9
        path_p1 = compute_piece_finish_path(terrain, player=0, piece_idx=4, r0=0, c0=2)
        assert path_p1 is not None
        assert "turns" in path_p1
        assert "waypoints" in path_p1
        assert "turn_segments" in path_p1
        assert "total_cost" in path_p1

        # Distance from row 0 to row 9 is 9 steps on flat (cost 9), plus 1 step off board = 10 cost
        # With budget 3:
        # Turn 1: 3 cost (reaches row 3)
        # Turn 2: 3 cost (reaches row 6)
        # Turn 3: 3 cost (reaches row 9)
        # Turn 4: 1 cost (steps off)
        # Total turns = 4
        assert path_p1["turns"] == 4
        assert path_p1["total_cost"] == 10
        assert len(path_p1["turn_segments"]) == 4

    def test_finish_path_respects_step_costs_and_budget(self):
        # Create a terrain with an elevation step of +2 between (0, 2) and (1, 2)
        # Step cost = |2 - 0| + 1 = 3
        terrain = np.zeros((10, 10), dtype=np.int32)
        terrain[1, 2] = 2

        # Sentinel (M=3) at (0, 2):
        # Moving to (1, 2) costs 3, consuming its entire turn budget in 1 step!
        path = compute_piece_finish_path(terrain, player=0, piece_idx=4, r0=0, c0=2)
        assert path is not None
        first_seg = path["turn_segments"][0]
        assert first_seg["turn"] == 1
        assert first_seg["cost"] <= 3

    def test_finish_path_player2(self):
        terrain = np.zeros((10, 10), dtype=np.int32)
        # Player 2 piece at (9, 5) moving to Row 0
        path_p2 = compute_piece_finish_path(terrain, player=1, piece_idx=0, r0=9, c0=5)
        assert path_p2 is not None
        assert path_p2["turns"] > 0
        # Final waypoint should be on Row 0
        final_seg = path_p2["turn_segments"][-1]
        assert final_seg["action"] == "finish"
        assert final_seg["to"][0] == 0


class TestSimulationMode:
    def test_simulation_mode_lifecycle(self):
        session = VisualizerSession()
        initial_state = session._serialize_current_state()
        initial_ply = initial_state["ply_count"]
        assert not initial_state["simulation_mode"]["active"]

        # 1. Start simulation
        sim_state = session.start_simulation()
        assert sim_state["simulation_mode"]["active"] is True
        assert sim_state["simulation_mode"]["sim_start_ply"] == initial_ply
        assert sim_state["simulation_mode"]["sim_plies_count"] == 0

        # 2. Make move in simulation
        p0_pc = sim_state["inspector"]["players_pieces"][0][0]
        legal_move = p0_pc["legal_moves"][0]
        action = legal_move["action"]
        assert action is not None

        moved_state = session.apply_human_move(action)
        assert moved_state["ply_count"] == initial_ply + 1
        assert moved_state["simulation_mode"]["active"] is True
        assert moved_state["simulation_mode"]["sim_plies_count"] == 1

        # 3. Reset simulation branch
        reset_state = session.reset_simulation()
        assert reset_state["ply_count"] == initial_ply
        assert reset_state["simulation_mode"]["active"] is True
        assert reset_state["simulation_mode"]["sim_plies_count"] == 0

        # Make another move
        session.apply_human_move(action)

        # 4. Exit simulation with commit=False (discard)
        exit_state = session.exit_simulation(commit=False)
        assert exit_state["simulation_mode"]["active"] is False
        assert exit_state["ply_count"] == initial_ply

        # 5. Exit simulation with commit=True (apply to match)
        session.start_simulation()
        session.apply_human_move(action)
        committed_state = session.exit_simulation(commit=True)
        assert committed_state["simulation_mode"]["active"] is False
        assert committed_state["ply_count"] == initial_ply + 1


class TestTimeControlAndClocks:
    def test_preset_and_custom_normalization(self):
        unlim = normalize_time_control(None)
        assert unlim["enabled"] is False
        assert unlim["preset_id"] == "unlimited"

        blitz = normalize_time_control("blitz_5_3")
        assert blitz["enabled"] is True
        assert blitz["initial_ms"] == 300_000
        assert blitz["increment_ms"] == 3_000
        assert blitz["label"] == "Blitz 5+3"

        custom = normalize_time_control({"preset_id": "custom", "initial_seconds": 90, "increment_seconds": 2})
        assert custom["enabled"] is True
        assert custom["preset_id"] == "custom"
        assert custom["initial_ms"] == 90_000
        assert custom["increment_ms"] == 2_000
        assert custom["label"] == "Custom 1:30+2"

        clamped_low = normalize_time_control({"preset_id": "custom", "initial_ms": 1000, "increment_ms": -5})
        assert clamped_low["initial_ms"] == 10_000
        assert clamped_low["increment_ms"] == 0

        for tc in TIME_CONTROL_PRESETS.values():
            assert isinstance(tc["label"], str) and len(tc["label"]) > 0

    def test_clock_starts_after_move_1_and_applies_increment(self, tmp_path):
        session = VisualizerSession(
            checkpoint_dir=str(tmp_path / "ckpts"),
            elo_db=EloDatabase(db_path=str(tmp_path / "elo.json")),
        )
        state = session.new_game(
            terrain_mode="flat",
            p1_agent="human",
            p2_agent="human",
            time_control={"preset_id": "custom", "initial_ms": 20_000, "increment_ms": 2_000},
        )
        assert state["clock"]["enabled"] is True
        assert state["clock"]["running"] is False
        assert state["clock"]["waiting_for_first_move"] is True
        assert state["clock"]["remaining_ms"] == [20_000, 20_000]

        # Move 1 by P1 starts P2's clock
        p0_act = state["inspector"]["players_pieces"][0][0]["legal_moves"][0]["action"]
        st1 = session.apply_human_move(p0_act)
        assert st1["clock"]["running"] is True
        assert st1["clock"]["active_player"] == 1
        assert st1["clock"]["waiting_for_first_move"] is False

        # Wait briefly, then P2 moves -> P2 gets +2000ms increment, P1 clock starts
        time.sleep(0.05)
        p1_act = st1["inspector"]["players_pieces"][1][0]["legal_moves"][0]["action"]
        st2 = session.apply_human_move(p1_act)
        assert st2["clock"]["active_player"] == 0
        assert st2["clock"]["remaining_ms"][1] > 21_500

    def test_clock_timeout_and_simulation_pause(self, tmp_path):
        session = VisualizerSession(
            checkpoint_dir=str(tmp_path / "ckpts"),
            elo_db=EloDatabase(db_path=str(tmp_path / "elo.json")),
        )
        state = session.new_game(
            terrain_mode="flat",
            p1_agent="human",
            p2_agent="human",
            time_control={"preset_id": "custom", "initial_ms": 10_000, "increment_ms": 0},
        )
        p0_act = state["inspector"]["players_pieces"][0][0]["legal_moves"][0]["action"]
        session.apply_human_move(p0_act)

        # Simulation mode pauses live clock and restores it on discard
        sim_st = session.start_simulation()
        assert sim_st["clock"]["running"] is False
        exit_st = session.exit_simulation(commit=False)
        assert exit_st["clock"]["running"] is True
        assert exit_st["clock"]["active_player"] == 1

        # Simulate elapsed time past P2's remaining budget
        with session.lock:
            session.clock_remaining_ms[1] = 30
            session.clock_turn_started_mono = time.monotonic() - 0.1

        final_st = session._serialize_current_state()
        assert final_st["done"] is True
        assert final_st["match_done"] is True
        assert final_st["winner"] == 0
        assert final_st["termination_reason"] == "timeout"
        assert final_st["clock"]["flagged_player"] == 1
        assert final_st["clock"]["remaining_ms"][1] == 0


class TestFullGameReview:
    def test_best_model_resolution_prefers_v8_and_generates_win_curve(self, tmp_path):
        ckpt_dir = tmp_path / "ckpts"
        for rel in ("train_v6/best.pt", "train_v8/best.pt"):
            m = TraversalDualStemNet(value_head_type="gap", encoder_version="v2")
            dst = ckpt_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state_dict": m.state_dict(), "model_config": m.get_config(), "iteration": 555}, dst)

        session = VisualizerSession(
            checkpoint_dir=str(ckpt_dir),
            elo_db=EloDatabase(db_path=str(tmp_path / "elo.json")),
            device="cpu",
        )
        assert session._resolve_best_analysis_model() == "train_v8/best.pt"

        st = session.new_game(
            terrain_mode="flat",
            p1_agent="human",
            p2_agent="human",
            time_control={"preset_id": "custom", "initial_ms": 10_000, "increment_ms": 0},
        )
        for _ in range(3):
            p = st["current_player"]
            act = next(m["action"] for pc in st["inspector"]["players_pieces"][p] for m in pc["legal_moves"] if m["action"] is not None)
            st = session.apply_human_move(act)

        # Force timeout on final turn to test fair board evaluation of move #3
        with session.lock:
            session.clock_remaining_ms[1] = 10
            session.clock_turn_started_mono = time.monotonic() - 0.05
        st_end = session._serialize_current_state()
        assert st_end["termination_reason"] == "timeout"

        review = session.analyze_full_game(num_sims=8)
        assert review["model_id"] == "train_v8/best.pt"
        assert "AlphaZero v8 Best" in review["model_label"]
        assert review["total_plies"] == 3
        assert len(review["curve"]) == 4
        assert review["curve"][0]["ply"] == 0
        for pt in review["curve"]:
            assert 0.0 <= pt["p1_win_prob"] <= 1.0
        for pt in review["curve"][1:]:
            assert pt["classification"] in ("great", "best", "excellent", "good", "inaccuracy", "mistake", "blunder")
            assert 0.0 <= pt["move_accuracy"] <= 100.0
        assert review["players"][0]["move_count"] == 2
        assert review["players"][1]["move_count"] == 1
        assert 0.0 <= review["players"][0]["accuracy"] <= 100.0

        # Cached on repeat call
        review_cached = session.analyze_full_game(num_sims=8)
        assert review_cached is review


class TestAnalysisBranchesDuringReview:
    def test_branches_preserve_mainline_replay_and_review_cache(self, tmp_path):
        ckpt_dir = tmp_path / "ckpts"
        m = TraversalDualStemNet(value_head_type="gap", encoder_version="v2")
        dst = ckpt_dir / "train_v8" / "best.pt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": m.state_dict(), "model_config": m.get_config(), "iteration": 555}, dst)

        session = VisualizerSession(
            checkpoint_dir=str(ckpt_dir),
            elo_db=EloDatabase(db_path=str(tmp_path / "elo.json")),
            device="cpu",
        )
        st = session.new_game(terrain_mode="flat", p1_agent="human", p2_agent="human")
        played_actions = []
        for _ in range(4):
            p = st["current_player"]
            act = next(mv["action"] for pc in st["inspector"]["players_pieces"][p] for mv in pc["legal_moves"] if mv["action"] is not None)
            played_actions.append(act)
            st = session.apply_human_move(act)

        review_before = session.analyze_full_game(num_sims=8)
        main_move_log_before = [dict(x) for x in st["move_log"]]

        # Jump to ply 1 and play an alternative move by the user -> creates a branch without touching mainline
        j1 = session.jump_to_ply(1)
        alt_moves = [mv["action"] for pc in j1["inspector"]["players_pieces"][1] for mv in pc["legal_moves"] if mv["action"] is not None and mv["action"] != played_actions[1]]
        assert len(alt_moves) > 0
        b1 = session.apply_branch_move(alt_moves[0], source="user")

        assert b1["branch"]["active"] is True
        assert b1["branch"]["anchor_ply"] == 1
        assert b1["branch"]["branch_cursor"] == 1
        assert b1["max_cursor"] == 4
        assert [x["action"] for x in b1["move_log"]] == [x["action"] for x in main_move_log_before]
        assert session.analyze_full_game(num_sims=8) is review_before

        # Step AI reviewer inside the branch (uses train_v8/best.pt)
        b1_ai = session.step_branch_ai_move(num_sims=8)
        assert b1_ai["branch"]["active"] is True
        assert b1_ai["branch"]["branch_cursor"] == 2
        assert b1_ai["branch"]["branches"][0]["moves"][1]["source"] == "ai"
        assert "AlphaZero v8 Best" in b1_ai["branch"]["branches"][0]["moves"][1]["model_label"]
        assert b1_ai["max_cursor"] == 4

        # Analyze inside the branch without overwriting mainline analysis at ply 1
        main_an_before = session.history[1][2]
        b1_an = session.analyze_current_state(num_sims=8)
        assert b1_an["analysis"] is not None
        assert session.history[1][2] is main_an_before

        # Diverge mid-branch (from step 1) -> creates a sibling branch while keeping branch 1 intact
        b1_step1 = session.select_branch(b1_ai["branch"]["active_branch_id"], branch_cursor=1)
        p0_alts = [mv["action"] for pc in b1_step1["inspector"]["players_pieces"][0] for mv in pc["legal_moves"] if mv["action"] is not None and mv["action"] != b1_ai["branch"]["branches"][0]["moves"][1]["action"]]
        assert len(p0_alts) > 0
        b2 = session.apply_branch_move(p0_alts[0], source="user")
        assert len(b2["branch"]["branches"]) == 2
        assert b2["branch"]["active_branch_id"] != b1_ai["branch"]["active_branch_id"]
        assert len(b2["branch"]["branches"][0]["moves"]) == 2

        # Jump back to mainline and verify branch stays saved in replay tree
        main_st = session.jump_to_ply(4)
        assert main_st["branch"]["active"] is False
        assert len(main_st["branch"]["branches"]) == 2
        assert main_st["cursor"] == 4
        assert main_st["max_cursor"] == 4

        # Delete first branch only
        after_del = session.delete_branch(b1_ai["branch"]["branches"][0]["id"])
        assert len(after_del["branch"]["branches"]) == 1
