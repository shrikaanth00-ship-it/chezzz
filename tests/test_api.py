"""Tests for the FastAPI backend endpoints."""

from __future__ import annotations

from pathlib import Path

import chess
from fastapi.testclient import TestClient

from chezzz.api import create_app
from chezzz.models import EngineEvalSettings, PVLine, PositionEval, SearchLimit
from chezzz.scoring import cp_to_win_prob


class _FakeEngine:
    def __init__(self, settings: EngineEvalSettings) -> None:
        self.version = "FakeFish 1.0"
        self.settings = settings

    def evaluate(self, board: chess.Board, limit: SearchLimit, multipv: int = 1) -> PositionEval:
        move = next(iter(board.legal_moves)).uci()
        return PositionEval(
            fen=board.fen(),
            pvs=(PVLine(1, 20, None, cp_to_win_prob(20), (move,), depth=10, nodes=1000),),
        )

    def close(self) -> None:
        pass


def test_api_health_analyze_cache_crud_and_openings(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "api.db",
        engine_factory=lambda settings: _FakeEngine(settings),
    )

    with TestClient(app) as client:
        h0 = client.get("/api/health")
        assert h0.status_code == 200
        h0_data = h0.json()
        assert h0_data["status"] == "ok"
        assert h0_data["stockfish_available"] is True
        assert h0_data["openings_loaded"] > 3000
        assert h0_data["cached_evals"] == 0

        pgn = (
            '[Event "API Test"]\n[White "Alice"]\n[Black "Bob"]\n[Result "*"]\n\n'
            '1. e4 e5 2. Nf3 Nc6 3. Bb5 *\n'
        )
        r1 = client.post("/api/games/analyze", json={"pgn": pgn, "nodes": 10_000})
        assert r1.status_code == 201
        g1 = r1.json()
        assert g1["white"] == "Alice"
        assert g1["eco"] == "C60"
        assert "Ruy Lopez" in g1["opening_name"]
        assert len(g1["plies"]) == 5
        assert g1["stats"]["pass1_engine_calls"] > 0

        # Second request hits SQLite eval cache
        r2 = client.post("/api/games/analyze", json={"pgn": pgn, "nodes": 10_000})
        assert r2.status_code == 201
        g2 = r2.json()
        assert g2["stats"]["pass1_engine_calls"] == 0
        assert g2["stats"]["cache_hits"] > 0

        h1 = client.get("/api/health").json()
        assert h1["cached_evals"] > 0

        # Validation errors
        assert client.post("/api/games/analyze", json={"pgn": "   "}).status_code == 400
        assert (
            client.post("/api/games/analyze", json={"pgn": pgn, "nodes": 100, "depth": 5}).status_code
            == 422
        )

        # List & search
        listing = client.get("/api/games")
        assert listing.status_code == 200
        assert listing.json()["total"] == 2
        assert [item["id"] for item in listing.json()["games"]] == [g2["id"], g1["id"]]

        searched = client.get("/api/games", params={"q": "Ruy"})
        assert searched.status_code == 200
        assert searched.json()["total"] == 2

        # Get & delete
        detail = client.get(f"/api/games/{g1['id']}")
        assert detail.status_code == 200
        assert detail.json()["id"] == g1["id"]
        assert client.get("/api/games/999999").status_code == 404

        deleted = client.delete(f"/api/games/{g1['id']}")
        assert deleted.status_code == 204
        assert client.get(f"/api/games/{g1['id']}").status_code == 404
        assert client.delete(f"/api/games/{g1['id']}").status_code == 404

        # Opening lookup
        b = chess.Board()
        for san in ("e4", "e5", "Nf3", "Nc6", "Bb5"):
            b.push_san(san)
        op_ok = client.get("/api/openings/lookup", params={"fen": b.fen()})
        assert op_ok.status_code == 200
        assert op_ok.json()["in_book"] is True
        assert op_ok.json()["opening"]["eco"] == "C60"

        op_bad = client.get("/api/openings/lookup", params={"fen": "not-a-fen"})
        assert op_bad.status_code == 400


def test_api_single_flight_rejects_concurrent_analysis_while_health_stays_responsive(
    tmp_path: Path,
) -> None:
    import threading
    import time

    entered = threading.Event()
    release = threading.Event()
    created_count = 0
    count_lock = threading.Lock()

    class _BlockingEngine:
        def __init__(self, settings: EngineEvalSettings) -> None:
            nonlocal created_count
            with count_lock:
                created_count += 1
            self.version = "FakeFish 1.0"
            self.settings = settings

        def evaluate(self, board: chess.Board, limit: SearchLimit, multipv: int = 1) -> PositionEval:
            entered.set()
            release.wait(timeout=5.0)
            move = next(iter(board.legal_moves)).uci()
            return PositionEval(
                fen=board.fen(),
                pvs=(PVLine(1, 20, None, cp_to_win_prob(20), (move,), depth=10, nodes=1000),),
            )

        def close(self) -> None:
            pass

    app = create_app(
        db_path=tmp_path / "singleflight.db",
        engine_factory=lambda s: _BlockingEngine(s),
        workers=2,
    )

    pgn = "1. e4 e5 *"
    first_result: dict[str, object] = {}

    with TestClient(app) as client:
        def _run_first() -> None:
            r = client.post("/api/games/analyze", json={"pgn": pgn, "nodes": 10_000, "workers": 2})
            first_result["status"] = r.status_code

        t1 = threading.Thread(target=_run_first)
        t1.start()
        assert entered.wait(timeout=3.0)

        # Second concurrent analysis must be rejected with 409 without spawning a second pool
        r2 = client.post("/api/games/analyze", json={"pgn": pgn, "nodes": 10_000, "workers": 2})
        assert r2.status_code == 409
        with count_lock:
            assert created_count == 2  # only the 2 workers from request #1

        # /api/health must respond immediately and report analysis_in_progress=True
        t_health = time.perf_counter()
        hr = client.get("/api/health")
        health_dt = time.perf_counter() - t_health
        assert hr.status_code == 200
        assert hr.json()["analysis_in_progress"] is True
        assert health_dt < 0.5

        release.set()
        t1.join(timeout=5.0)
        assert first_result["status"] == 201

        # After completion, lock is released and a new analysis succeeds
        assert client.get("/api/health").json()["analysis_in_progress"] is False
        r3 = client.post("/api/games/analyze", json={"pgn": pgn, "nodes": 10_000, "workers": 2})
        assert r3.status_code == 201
