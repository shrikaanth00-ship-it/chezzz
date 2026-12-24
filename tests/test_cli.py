"""Tests for the chezzz CLI."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from chezzz import cli
from chezzz.models import EngineEvalSettings, PVLine, PositionEval, SearchLimit


def test_resolve_limit_presets_and_overrides() -> None:
    parser = cli.build_parser()

    args_fast = parser.parse_args(["analyze", "g.pgn", "--preset", "fast"])
    assert cli.resolve_limit(args_fast) == SearchLimit("nodes", 200_000)

    args_bal = parser.parse_args(["analyze", "g.pgn"])
    assert cli.resolve_limit(args_bal) == SearchLimit("nodes", 1_000_000)

    args_deep = parser.parse_args(["analyze", "g.pgn", "--preset", "deep"])
    assert cli.resolve_limit(args_deep) == SearchLimit("nodes", 4_000_000)

    args_nodes = parser.parse_args(["analyze", "g.pgn", "--nodes", "50000"])
    assert cli.resolve_limit(args_nodes) == SearchLimit("nodes", 50_000)

    args_depth = parser.parse_args(["analyze", "g.pgn", "--depth", "14"])
    assert cli.resolve_limit(args_depth) == SearchLimit("depth", 14)

    with pytest.raises(SystemExit):
        parser.parse_args(["analyze", "g.pgn", "--nodes", "100", "--depth", "10"])

    args_serve = parser.parse_args(["serve", "--port", "9000", "--db", "tmp.db"])
    assert args_serve.command == "serve"
    assert args_serve.port == 9000
    assert args_serve.db == "tmp.db"

    args_no_book = parser.parse_args(["analyze", "g.pgn", "--no-book", "--db", "c.db"])
    assert args_no_book.no_book is True
    assert args_no_book.db == "c.db"

    args_workers = parser.parse_args(["analyze", "g.pgn", "--workers", "2"])
    assert args_workers.workers == 2

    args_serve_w = parser.parse_args(["serve", "--workers", "2"])
    assert args_serve_w.workers == 2

    assert cli.main(["analyze", "g.pgn", "--workers", "0"]) == 2
    assert cli.main(["analyze", "g.pgn", "--workers", "2", "--threads", "2"]) == 2


def test_cli_end_to_end_text_and_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pgn_file = tmp_path / "sample.pgn"
    pgn_file.write_text('[White "Alice"]\n[Black "Bob"]\n[Result "*"]\n\n1. e4 e5 *\n', encoding="utf-8")

    class _MockStockfish:
        def __init__(self, binary_path=None, settings=None) -> None:
            self.version = "Stockfish Mock"
            self.settings = settings or EngineEvalSettings()

        def evaluate(self, board, limit, multipv=1) -> PositionEval:
            move = next(iter(board.legal_moves)).uci()
            return PositionEval(
                fen=board.fen(),
                pvs=(PVLine(1, 20, None, 52.0, (move,), depth=10, nodes=1000),),
            )

        def close(self) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            self.close()

    monkeypatch.setattr(cli, "StockfishEngine", _MockStockfish)

    rc_text = cli.main(["analyze", str(pgn_file), "--preset", "fast"])
    assert rc_text == 0
    out_text = capsys.readouterr().out
    assert "Alice vs Bob" in out_text
    assert "Accuracy:" in out_text
    assert "Pass1 calls:" in out_text

    rc_json = cli.main(["analyze", str(pgn_file), "--preset", "fast", "--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, list)
    assert len(payload) == 1
    assert payload[0]["white"] == "Alice"
    assert payload[0]["limit"] == {"kind": "nodes", "value": 200_000}
    assert len(payload[0]["plies"]) == 2
