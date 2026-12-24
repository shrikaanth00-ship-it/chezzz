"""Tests for SQLite persistence and SQLiteEvalCache."""

from __future__ import annotations

import io
from pathlib import Path

import chess
import chess.pgn

from chezzz.analyzer import analyze_game
from chezzz.db import Database
from chezzz.models import (
    EngineEvalSettings,
    EvalCacheKey,
    PVLine,
    PositionEval,
    SearchLimit,
)
from chezzz.scoring import cp_to_win_prob


class _FakeEngine:
    def __init__(self) -> None:
        self.version = "FakeFish 1.0"
        self.settings = EngineEvalSettings()

    def evaluate(self, board: chess.Board, limit: SearchLimit, multipv: int = 1) -> PositionEval:
        move = next(iter(board.legal_moves)).uci()
        return PositionEval(
            fen=board.fen(),
            pvs=(PVLine(1, 25, None, cp_to_win_prob(25), (move,), depth=12, nodes=1500),),
        )

    def close(self) -> None:
        pass


def test_sqlite_eval_cache_roundtrip_and_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "cache.db"
    key_std = EvalCacheKey(
        fen_epd="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
        engine_version="Stockfish 19",
        limit_kind="nodes",
        limit_value=200_000,
        multipv=2,
        eval_settings='{"extra_uci":[],"hash_mb":128,"threads":1}',
        chess960=False,
    )
    key_960 = EvalCacheKey(
        fen_epd=key_std.fen_epd,
        engine_version=key_std.engine_version,
        limit_kind=key_std.limit_kind,
        limit_value=key_std.limit_value,
        multipv=key_std.multipv,
        eval_settings=key_std.eval_settings,
        chess960=True,
    )

    ev_multi = PositionEval(
        fen=chess.STARTING_FEN,
        pvs=(
            PVLine(1, 30, None, cp_to_win_prob(30), ("e2e4", "e7e5"), depth=14, nodes=200_000),
            PVLine(2, None, 3, 100.0, ("d2d4",), depth=14, nodes=200_000),
        ),
    )
    ev_term = PositionEval(
        fen="term-fen",
        pvs=(),
        is_terminal=True,
        terminal_outcome="white_win",
    )

    with Database(db_file) as db:
        cache = db.eval_cache()
        assert cache.get(key_std) is None
        cache[key_std] = ev_multi
        cache[key_960] = ev_term
        assert cache.count() == 2

    # Re-open from disk and confirm persistence + variant separation
    with Database(db_file) as db2:
        cache2 = db2.eval_cache()
        assert cache2.get(key_std) == ev_multi
        assert cache2.get(key_960) == ev_term


def test_database_game_crud_search_and_cascade_delete() -> None:
    pgn1 = '[Event "Match A"]\n[White "Alice"]\n[Black "Bob"]\n[Result "*"]\n\n1. e4 e5 *\n'
    pgn2 = '[Event "Match B"]\n[White "Carol"]\n[Black "Dave"]\n[Result "*"]\n\n1. d4 d5 *\n'

    g1 = chess.pgn.read_game(io.StringIO(pgn1))
    g2 = chess.pgn.read_game(io.StringIO(pgn2))
    assert g1 is not None and g2 is not None

    eng = _FakeEngine()
    a1 = analyze_game(g1, eng, SearchLimit("nodes", 10_000))
    a2 = analyze_game(g2, eng, SearchLimit("nodes", 10_000))

    with Database(":memory:") as db:
        id1 = db.save_game(pgn1, a1, source="pgn")
        id2 = db.save_game(pgn2, a2, source="chesscom", external_id="12345")

        fetched = db.get_game(id1)
        assert fetched is not None
        assert fetched["white"] == "Alice"
        assert fetched["source"] == "pgn"
        assert len(fetched["plies"]) == 2
        assert fetched["plies"][0]["move_san"] == "e4"

        # Ordered newest-first
        items, total = db.list_games()
        assert total == 2
        assert [item["id"] for item in items] == [id2, id1]

        # Search filter
        filtered, ftotal = db.list_games(query="carol")
        assert ftotal == 1
        assert filtered[0]["id"] == id2

        # Pagination
        page, ptotal = db.list_games(limit=1, offset=1)
        assert ptotal == 2
        assert page[0]["id"] == id1

        # Cascade delete removes ply_analyses rows too
        assert db.delete_game(id1) is True
        assert db.delete_game(id1) is False
        assert db.get_game(id1) is None
        ply_count = db._conn.execute(
            "SELECT COUNT(*) AS n FROM ply_analyses WHERE game_id = ?",
            (id1,),
        ).fetchone()["n"]
        assert ply_count == 0


def test_sqlite_eval_cache_concurrent_threads(tmp_path: Path) -> None:
    import threading

    db_file = tmp_path / "concurrent.db"
    errors: list[Exception] = []

    with Database(db_file) as db:
        cache = db.eval_cache()

        def _worker(tid: int) -> None:
            try:
                for j in range(15):
                    key = EvalCacheKey(
                        fen_epd=f"pos-{tid}-{j % 5}",
                        engine_version="Stockfish 19",
                        limit_kind="nodes",
                        limit_value=200_000,
                        multipv=1,
                        eval_settings="{}",
                        chess960=False,
                    )
                    ev = PositionEval(
                        fen=f"fen-{tid}-{j % 5}",
                        pvs=(PVLine(1, tid * 10 + j, None, 55.0, ("e2e4",), 12, 1000),),
                    )
                    cache[key] = ev
                    got = cache.get(key)
                    assert got is not None
                    assert got.fen == ev.fen
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert cache.count() == 30
