"""Tests for EvalCacheKey completeness and normalization."""

import chess

from chezzz.analyzer import make_cache_key
from chezzz.models import EngineEvalSettings, PositionEval, SearchLimit


class _StubEngine:
    def __init__(self, version: str, settings: EngineEvalSettings) -> None:
        self.version = version
        self.settings = settings

    def evaluate(self, board: chess.Board, limit: SearchLimit, multipv: int = 1) -> PositionEval:
        raise NotImplementedError

    def close(self) -> None:
        pass


def test_cache_key_ignores_move_clocks() -> None:
    b1 = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    b2 = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 7 42")
    eng = _StubEngine("Stockfish 17", EngineEvalSettings())
    limit = SearchLimit(kind="nodes", value=200_000)

    assert make_cache_key(b1, eng, limit, multipv=1) == make_cache_key(b2, eng, limit, multipv=1)


def test_cache_key_changes_on_every_dimension() -> None:
    board = chess.Board()
    other_board = chess.Board()
    other_board.push_san("e4")

    base_settings = EngineEvalSettings(threads=1, hash_mb=128)
    base_eng = _StubEngine("Stockfish 17", base_settings)
    base_limit = SearchLimit(kind="nodes", value=200_000)
    base_key = make_cache_key(board, base_eng, base_limit, multipv=1)

    assert make_cache_key(other_board, base_eng, base_limit, multipv=1) != base_key
    assert (
        make_cache_key(board, _StubEngine("Stockfish 17.1", base_settings), base_limit, multipv=1)
        != base_key
    )
    assert (
        make_cache_key(board, base_eng, SearchLimit(kind="depth", value=200_000), multipv=1)
        != base_key
    )
    assert (
        make_cache_key(board, base_eng, SearchLimit(kind="nodes", value=1_000_000), multipv=1)
        != base_key
    )
    assert make_cache_key(board, base_eng, base_limit, multipv=2) != base_key
    assert (
        make_cache_key(
            board,
            _StubEngine("Stockfish 17", EngineEvalSettings(threads=2, hash_mb=128)),
            base_limit,
            multipv=1,
        )
        != base_key
    )


def test_eval_settings_extra_uci_order_independent() -> None:
    s1 = EngineEvalSettings(extra_uci=(("Contempt", "0"), ("Skill Level", "20")))
    s2 = EngineEvalSettings(extra_uci=(("Skill Level", "20"), ("Contempt", "0")))
    assert s1.canonical_key() == s2.canonical_key()


def test_cache_key_distinguishes_chess960_variant() -> None:
    b_std = chess.Board(chess960=False)
    b_960 = chess.Board(chess960=True)
    assert b_std.epd() == b_960.epd()

    eng = _StubEngine("Stockfish 17", EngineEvalSettings())
    limit = SearchLimit(kind="nodes", value=200_000)

    key_std = make_cache_key(b_std, eng, limit, multipv=1)
    key_960 = make_cache_key(b_960, eng, limit, multipv=1)
    assert key_std != key_960
    assert key_std.chess960 is False
    assert key_960.chess960 is True
