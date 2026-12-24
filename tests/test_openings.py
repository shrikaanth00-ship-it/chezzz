"""Tests for ECO opening book loading, transpositions, and Book classification guards."""

from __future__ import annotations

import io
import chess
import chess.pgn

from chezzz.analyzer import analyze_game
from chezzz.models import (
    Classification,
    EngineEvalSettings,
    PVLine,
    PositionEval,
    SearchLimit,
)
from chezzz.openings import OpeningBook
from chezzz.scoring import cp_to_win_prob


class _FakeEngine:
    def __init__(self, responses: dict[tuple[str, int], PositionEval] | None = None) -> None:
        self._responses = responses or {}
        self.version = "FakeFish 1.0"
        self.settings = EngineEvalSettings()
        self.calls: list[tuple[str, int]] = []

    def evaluate(
        self,
        board: chess.Board,
        limit: SearchLimit,
        multipv: int = 1,
    ) -> PositionEval:
        epd = board.epd()
        self.calls.append((epd, multipv))
        if (epd, multipv) in self._responses:
            return self._responses[(epd, multipv)]
        first_move = next(iter(board.legal_moves)).uci()
        return PositionEval(
            fen=board.fen(),
            pvs=(PVLine(1, 20, None, cp_to_win_prob(20), (first_move,), depth=10, nodes=1000),),
        )

    def close(self) -> None:
        pass


def _board_after(sans: list[str]) -> chess.Board:
    b = chess.Board()
    for san in sans:
        b.push_san(san)
    return b


def test_default_opening_book_loads_and_matches_common_lines() -> None:
    book = OpeningBook.load_default()
    assert len(book) > 3000

    ruy_lopez = book.lookup_board(_board_after(["e4", "e5", "Nf3", "Nc6", "Bb5"]))
    assert ruy_lopez is not None
    assert ruy_lopez.eco == "C60"
    assert "Ruy Lopez" in ruy_lopez.name

    queens_gambit = book.lookup_board(_board_after(["d4", "d5", "c4"]))
    assert queens_gambit is not None
    assert queens_gambit.eco == "D06"
    assert "Queen's Gambit" in queens_gambit.name

    reti_setup = _board_after(["Nf3", "c6", "g3", "d5", "Bg2"])
    assert book.is_book_position(reti_setup) is True


def test_from_pgn_tsv_indexes_prefixes_and_transpositions() -> None:
    tsv = (
        "eco\tname\tpgn\n"
        "C60\tRuy Lopez\t1. e4 e5 2. Nf3 Nc6 3. Bb5\n"
    )
    book = OpeningBook.from_pgn_tsv(tsv)
    assert len(book) == 1

    # Intermediate prefix is recognized as book position
    assert book.is_book_position(_board_after(["e4", "e5"])) is True
    assert book.lookup_board(_board_after(["e4", "e5"])) is None

    # Exact position reached by transposition matches C60 Ruy Lopez
    transposed = _board_after(["Nf3", "Nc6", "e4", "e5", "Bb5"])
    opening = book.lookup_board(transposed)
    assert opening is not None
    assert opening.eco == "C60"
    assert opening.name == "Ruy Lopez"


def test_chess960_never_matches_standard_opening_book() -> None:
    book = OpeningBook.load_default()
    b960 = chess.Board(chess960=True)
    b960.push_san("e4")
    assert book.is_book_position(b960) is False
    assert book.lookup_board(b960) is None


def test_analyze_game_marks_sound_book_skips_pass2_and_stops_after_theory() -> None:
    tsv = "eco\tname\tpgn\nC20\tKing's Pawn Game\t1. e4 e5\n"
    book = OpeningBook.from_pgn_tsv(tsv)

    pgn = "1. e4 e5 2. Nf3 *"
    game = chess.pgn.read_game(io.StringIO(pgn))
    assert game is not None

    b0 = game.board()
    b1 = _board_after(["e4"])
    b2 = _board_after(["e4", "e5"])

    # Make all three played moves match Pass 1 best move
    responses = {
        (b0.epd(), 1): PositionEval(b0.fen(), (PVLine(1, 20, None, cp_to_win_prob(20), ("e2e4",), 10, 1000),)),
        (b1.epd(), 1): PositionEval(b1.fen(), (PVLine(1, 20, None, cp_to_win_prob(20), ("e7e5",), 10, 1000),)),
        (b2.epd(), 1): PositionEval(b2.fen(), (PVLine(1, 20, None, cp_to_win_prob(20), ("g1f3",), 10, 1000),)),
    }
    engine = _FakeEngine(responses)
    res = analyze_game(game, engine, SearchLimit("nodes", 50_000), opening_book=book)

    assert res.eco == "C20"
    assert res.opening_name == "King's Pawn Game"
    assert res.plies[0].classification == Classification.BOOK
    assert res.plies[1].classification == Classification.BOOK
    assert res.plies[2].classification == Classification.BEST

    # Pass 2 MUST skip Book plies (b0, b1) and only run on ply 3 (b2)
    pass2_calls = [epd for epd, mpv in engine.calls if mpv == 2]
    assert pass2_calls == [b2.epd()]


def test_dubious_named_line_fools_mate_not_labeled_book() -> None:
    tsv = "eco\tname\tpgn\nA00\tBarnes Opening: Fool's Mate\t1. f3 e5 2. g4\n"
    book = OpeningBook.from_pgn_tsv(tsv)

    pgn = "1. f3 e5 2. g4 Qh4# 0-1"
    game = chess.pgn.read_game(io.StringIO(pgn))
    assert game is not None

    b0 = game.board()
    b1 = _board_after(["f3"])
    b2 = _board_after(["f3", "e5"])
    b3 = _board_after(["f3", "e5", "g4"])

    responses = {
        (b0.epd(), 1): PositionEval(b0.fen(), (PVLine(1, 20, None, cp_to_win_prob(20), ("e2e4",), 10, 1000),)),
        (b1.epd(), 1): PositionEval(b1.fen(), (PVLine(1, -150, None, cp_to_win_prob(-150), ("e7e5",), 10, 1000),)),
        (b2.epd(), 1): PositionEval(b2.fen(), (PVLine(1, -150, None, cp_to_win_prob(-150), ("d2d4",), 10, 1000),)),
        (b3.epd(), 1): PositionEval(b3.fen(), (PVLine(1, None, -1, 0.0, ("d8h4",), 10, 1000),)),
    }
    res = analyze_game(game, _FakeEngine(responses), SearchLimit("nodes", 50_000), opening_book=book)

    # 1.f3 loses > 5% wp -> not Book; 2.g4 allows mate in 1 -> not Book (Blunder)
    assert res.plies[0].classification != Classification.BOOK
    assert res.plies[2].classification == Classification.BLUNDER
