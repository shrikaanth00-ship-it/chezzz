"""Tests for EnginePool, worker count bounds, ply ordering, and deduplication."""

from __future__ import annotations

import io
import os
import threading
import time

import chess
import chess.pgn
import pytest

from chezzz.analyzer import analyze_game
from chezzz.models import EngineEvalSettings, PVLine, PositionEval, SearchLimit
from chezzz.pool import (
    EnginePool,
    default_worker_count,
    max_worker_count,
    resolve_worker_count,
)
from chezzz.scoring import cp_to_win_prob


class _DelayedFakeEngine:
    """FakeEngine with configurable per-EPD delay to force out-of-order completion."""

    def __init__(self, delays: dict[str, float] | None = None) -> None:
        self._delays = delays or {}
        self.version = "FakeFish 1.0"
        self.settings = EngineEvalSettings()
        self.calls: list[tuple[str, int]] = []
        self._lock = threading.Lock()
        self.closed = False

    def evaluate(
        self,
        board: chess.Board,
        limit: SearchLimit,
        multipv: int = 1,
    ) -> PositionEval:
        epd = board.epd()
        delay = self._delays.get(epd, 0.0)
        if delay > 0:
            time.sleep(delay)
        with self._lock:
            self.calls.append((epd, multipv))
        move = next(iter(board.legal_moves)).uci()
        cp = 15 if board.turn == chess.WHITE else -10
        return PositionEval(
            fen=board.fen(),
            pvs=(PVLine(1, cp, None, cp_to_win_prob(cp), (move,), depth=10, nodes=1000),),
        )

    def close(self) -> None:
        self.closed = True


def test_worker_count_bounds_leave_at_least_one_core_free() -> None:
    cpus = os.cpu_count() or 2
    assert default_worker_count() == min(4, max_worker_count())
    assert default_worker_count() >= 1
    assert default_worker_count() <= max_worker_count()
    if cpus >= 2:
        assert max_worker_count() < cpus

    with pytest.raises(ValueError):
        resolve_worker_count(0)
    with pytest.raises(ValueError):
        resolve_worker_count(-1)
    if cpus >= 2:
        with pytest.raises(ValueError):
            resolve_worker_count(cpus)


def test_engine_pool_rejects_multithreaded_workers() -> None:
    with pytest.raises(ValueError, match="single-threaded"):
        EnginePool(
            workers=2,
            settings=EngineEvalSettings(threads=2),
            engine_factory=lambda _s: _DelayedFakeEngine(),
        )


def test_engine_pool_preserves_ply_order_and_matches_single_engine() -> None:
    pgn = "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 *"
    game = chess.pgn.read_game(io.StringIO(pgn))
    assert game is not None

    b = game.board()
    delays: dict[str, float] = {}
    # Reverse delays so later plies finish faster than earlier plies
    moves = list(game.mainline_moves())
    for i, m in enumerate(moves):
        delays[b.epd()] = 0.03 * (len(moves) - i)
        b.push(m)
    delays[b.epd()] = 0.0

    single_res = analyze_game(game, _DelayedFakeEngine(), SearchLimit("nodes", 50_000))

    with EnginePool(
        workers=3,
        engine_factory=lambda _s: _DelayedFakeEngine(delays=delays),
    ) as pool:
        t0 = time.perf_counter()
        pooled_res = analyze_game(game, pool, SearchLimit("nodes", 50_000))
        elapsed = time.perf_counter() - t0

    assert len(pooled_res.plies) == len(single_res.plies)
    assert [p.move_uci for p in pooled_res.plies] == [p.move_uci for p in single_res.plies]
    assert [p.classification for p in pooled_res.plies] == [
        p.classification for p in single_res.plies
    ]
    assert pooled_res.white_accuracy == pytest.approx(single_res.white_accuracy)
    assert pooled_res.black_accuracy == pytest.approx(single_res.black_accuracy)
    # Concurrent execution should be noticeably faster than serial sum (~0.63s)
    assert elapsed < 0.45


def test_engine_pool_deduplicates_repeated_positions_within_game() -> None:
    # 1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 repeats the starting & Nf3/Nf6 positions
    pgn = "1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 *"
    game = chess.pgn.read_game(io.StringIO(pgn))
    assert game is not None

    spawned: list[_DelayedFakeEngine] = []

    def _factory(_s: EngineEvalSettings) -> _DelayedFakeEngine:
        eng = _DelayedFakeEngine()
        spawned.append(eng)
        return eng

    with EnginePool(workers=3, engine_factory=_factory) as pool:
        res = analyze_game(game, pool, SearchLimit("nodes", 50_000))

    # 7 boards total, 4 distinct EPDs (start, Nf3, Nf3+Nf6, Nf3+Nf6+Ng1)
    assert res.stats.pass1_engine_calls == 4
    assert res.stats.cache_hits == 3
    total_worker_pass1_calls = sum(1 for eng in spawned for _, mpv in eng.calls if mpv == 1)
    assert total_worker_pass1_calls == 4
    assert all(eng.closed for eng in spawned)


def test_engine_pool_closes_started_workers_on_partial_failure() -> None:
    created: list[_DelayedFakeEngine] = []

    def _failing_factory(_s: EngineEvalSettings) -> _DelayedFakeEngine:
        if len(created) == 2:
            raise RuntimeError("boom on worker 3")
        eng = _DelayedFakeEngine()
        created.append(eng)
        return eng

    with pytest.raises(RuntimeError, match="boom on worker 3"):
        EnginePool(workers=3, engine_factory=_failing_factory)

    assert len(created) == 2
    assert all(eng.closed for eng in created)
