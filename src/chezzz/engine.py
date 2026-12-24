"""UCI engine abstraction and Stockfish wrapper."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Protocol

import chess
import chess.engine

from chezzz.models import EngineEvalSettings, PVLine, PositionEval, SearchLimit
from chezzz.scoring import score_to_win_prob_white


def evaluate_terminal(board: chess.Board) -> PositionEval | None:
    """Return a terminal PositionEval for checkmate/stalemate/insufficient material, else None."""
    if board.is_checkmate():
        winner_is_white = board.turn != chess.WHITE
        outcome = "white_win" if winner_is_white else "black_win"
        return PositionEval(
            fen=board.fen(),
            pvs=(),
            is_terminal=True,
            terminal_outcome=outcome,
        )
    if board.is_stalemate() or board.is_insufficient_material():
        return PositionEval(
            fen=board.fen(),
            pvs=(),
            is_terminal=True,
            terminal_outcome="draw",
        )
    return None


class ChessEngine(Protocol):
    """Protocol implemented by StockfishEngine and test fakes."""

    @property
    def version(self) -> str: ...

    @property
    def settings(self) -> EngineEvalSettings: ...

    def evaluate(
        self,
        board: chess.Board,
        limit: SearchLimit,
        multipv: int = 1,
    ) -> PositionEval: ...

    def close(self) -> None: ...


def find_stockfish_binary(explicit_path: str | None = None) -> str:
    """Locate a Stockfish executable from explicit arg, env var, or standard system paths."""
    candidates: list[str] = []
    if explicit_path:
        candidates.append(explicit_path)
    env_path = os.environ.get("STOCKFISH_PATH")
    if env_path:
        candidates.append(env_path)
    which_path = shutil.which("stockfish")
    if which_path:
        candidates.append(which_path)
    candidates.extend(["/usr/games/stockfish", "/usr/local/bin/stockfish"])

    for candidate in candidates:
        p = Path(candidate)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)

    raise FileNotFoundError(
        "Stockfish binary not found. Install stockfish, pass --engine PATH, "
        "or set STOCKFISH_PATH."
    )


_MANAGED_UCI_OPTIONS = {opt.lower() for opt in chess.engine.MANAGED_OPTIONS} | {"uci_chess960"}


class StockfishEngine:
    """Synchronous UCI wrapper around a local Stockfish binary."""

    def __init__(
        self,
        binary_path: str | None = None,
        settings: EngineEvalSettings | None = None,
    ) -> None:
        self._binary_path = find_stockfish_binary(binary_path)
        self._settings = settings or EngineEvalSettings()
        self._engine = chess.engine.SimpleEngine.popen_uci(self._binary_path)
        self._version = str(self._engine.id.get("name", "Stockfish"))
        self._configure_options()

    def _is_managed(self, key: str, option: object) -> bool:
        if key.lower() in _MANAGED_UCI_OPTIONS:
            return True
        is_managed_fn = getattr(option, "is_managed", None)
        return bool(is_managed_fn()) if callable(is_managed_fn) else False

    def _configure_options(self) -> None:
        options: dict[str, object] = {}
        available = self._engine.options
        if "Threads" in available and not self._is_managed("Threads", available["Threads"]):
            options["Threads"] = self._settings.threads
        if "Hash" in available and not self._is_managed("Hash", available["Hash"]):
            options["Hash"] = self._settings.hash_mb
        for key, value in self._settings.extra_uci:
            if key not in available:
                continue
            if self._is_managed(key, available[key]):
                continue
            options[key] = value
        if options:
            self._engine.configure(options)

    @property
    def version(self) -> str:
        return self._version

    @property
    def settings(self) -> EngineEvalSettings:
        return self._settings

    def evaluate(
        self,
        board: chess.Board,
        limit: SearchLimit,
        multipv: int = 1,
    ) -> PositionEval:
        terminal = evaluate_terminal(board)
        if terminal is not None:
            return terminal

        legal_count = board.legal_moves.count()
        effective_multipv = min(max(1, multipv), max(1, legal_count))
        uci_limit = (
            chess.engine.Limit(nodes=limit.value)
            if limit.kind == "nodes"
            else chess.engine.Limit(depth=limit.value)
        )

        raw = self._engine.analyse(board, uci_limit, multipv=effective_multipv)
        infos = raw if isinstance(raw, list) else [raw]

        pvs: list[PVLine] = []
        for idx, info in enumerate(infos, start=1):
            pov_score = info.get("score")
            if pov_score is None:
                continue
            white_score = pov_score.white()
            if white_score.is_mate():
                mate_in: int | None = white_score.mate()
                score_cp: int | None = None
            else:
                mate_in = None
                score_cp = white_score.score()

            wp_white = score_to_win_prob_white(score_cp=score_cp, mate_in=mate_in)
            rank = int(info.get("multipv", idx))
            moves_uci = tuple(move.uci() for move in info.get("pv", []))
            depth = info.get("depth")
            nodes = info.get("nodes")
            pvs.append(
                PVLine(
                    rank=rank,
                    score_cp=score_cp,
                    mate_in=mate_in,
                    win_prob_white=wp_white,
                    moves_uci=moves_uci,
                    depth=int(depth) if depth is not None else None,
                    nodes=int(nodes) if nodes is not None else None,
                )
            )

        pvs.sort(key=lambda pv: pv.rank)
        return PositionEval(fen=board.fen(), pvs=tuple(pvs))

    def close(self) -> None:
        self._engine.quit()

    def __enter__(self) -> StockfishEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
