"""Regression tests for StockfishEngine UCI option configuration."""

from __future__ import annotations

import chess.engine
import pytest

from chezzz import engine as engine_mod
from chezzz.models import EngineEvalSettings


class _FakeOption:
    def __init__(self, name: str, managed: bool = False) -> None:
        self.name = name
        self._managed = managed

    def is_managed(self) -> bool:
        return self._managed


class _FakeSimpleEngine:
    def __init__(self) -> None:
        self.id = {"name": "Stockfish Fake"}
        self.options = {
            "Threads": _FakeOption("Threads", managed=False),
            "Hash": _FakeOption("Hash", managed=False),
            "UCI_Chess960": _FakeOption("UCI_Chess960", managed=True),
            "MultiPV": _FakeOption("MultiPV", managed=True),
            "Contempt": _FakeOption("Contempt", managed=False),
        }
        self.configured: list[dict[str, object]] = []

    def configure(self, options: dict[str, object]) -> None:
        for key in options:
            if key.lower() in {"uci_chess960", "multipv", "ponder", "uci_variant"}:
                raise chess.engine.EngineError(
                    f"cannot set {key} which is automatically managed"
                )
        self.configured.append(dict(options))

    def quit(self) -> None:
        pass


def test_stockfish_engine_never_configures_uci_chess960(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_FakeSimpleEngine] = []

    def _fake_popen(_path: str) -> _FakeSimpleEngine:
        inst = _FakeSimpleEngine()
        created.append(inst)
        return inst

    monkeypatch.setattr(engine_mod, "find_stockfish_binary", lambda _p=None: "/usr/bin/stockfish")
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", staticmethod(_fake_popen))

    with engine_mod.StockfishEngine() as eng:
        assert eng.version == "Stockfish Fake"

    assert len(created) == 1
    assert created[0].configured == [{"Threads": 1, "Hash": 128}]


def test_stockfish_engine_filters_managed_extra_uci_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_FakeSimpleEngine] = []

    def _fake_popen(_path: str) -> _FakeSimpleEngine:
        inst = _FakeSimpleEngine()
        created.append(inst)
        return inst

    monkeypatch.setattr(engine_mod, "find_stockfish_binary", lambda _p=None: "/usr/bin/stockfish")
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", staticmethod(_fake_popen))

    settings = EngineEvalSettings(
        threads=2,
        hash_mb=256,
        extra_uci=(
            ("UCI_Chess960", "true"),
            ("uci_chess960", "false"),
            ("MultiPV", "3"),
            ("Contempt", "10"),
        ),
    )
    with engine_mod.StockfishEngine(settings=settings) as eng:
        assert eng.settings == settings

    assert len(created) == 1
    assert created[0].configured == [{"Threads": 2, "Hash": 256, "Contempt": "10"}]
