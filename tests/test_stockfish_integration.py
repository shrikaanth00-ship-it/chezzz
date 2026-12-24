"""Optional integration test that runs against a real Stockfish binary when installed."""

import pytest

from chezzz.analyzer import analyze_pgn_text
from chezzz.engine import StockfishEngine, find_stockfish_binary
from chezzz.models import EngineEvalSettings, SearchLimit
from chezzz.pool import EnginePool


def _stockfish_available() -> bool:
    try:
        find_stockfish_binary()
        return True
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not _stockfish_available(), reason="Stockfish binary not installed")
def test_real_stockfish_scholars_mate() -> None:
    pgn = """
[Event "Scholar's Mate"]
[White "W"]
[Black "B"]
[Result "1-0"]

1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0
"""
    with StockfishEngine() as engine:
        results = analyze_pgn_text(pgn, engine, SearchLimit("nodes", 50_000))

    assert len(results) == 1
    game = results[0]
    assert "Stockfish" in game.engine_version
    assert len(game.plies) == 7
    assert game.plies[-1].win_prob_after == 100.0
    assert game.stats.total_nodes > 0


@pytest.mark.skipif(not _stockfish_available(), reason="Stockfish binary not installed")
def test_real_stockfish_ignores_extra_uci_chess960_and_supports_chess960_pgn() -> None:
    pgn = """
[Event "Chess960 Test"]
[Variant "Chess960"]
[FEN "bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w KQkq - 0 1"]
[SetUp "1"]
[Result "*"]

1. d4 d5 *
"""
    settings = EngineEvalSettings(extra_uci=(("UCI_Chess960", "true"),))
    with StockfishEngine(settings=settings) as engine:
        results = analyze_pgn_text(pgn, engine, SearchLimit("nodes", 20_000))

    assert len(results) == 1
    assert len(results[0].plies) == 2
    assert results[0].stats.total_nodes > 0


@pytest.mark.skipif(not _stockfish_available(), reason="Stockfish binary not installed")
def test_real_stockfish_engine_pool_two_workers() -> None:
    pgn = """
[Event "Scholar's Mate"]
[White "W"]
[Black "B"]
[Result "1-0"]

1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0
"""
    with EnginePool(workers=2) as pool:
        results = analyze_pgn_text(pgn, pool, SearchLimit("nodes", 50_000))

    assert len(results) == 1
    game = results[0]
    assert "Stockfish" in game.engine_version
    assert len(game.plies) == 7
    assert game.plies[-1].win_prob_after == 100.0
    assert game.stats.total_nodes > 0
