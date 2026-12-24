"""Tests for the two-pass game analyzer using a deterministic FakeEngine."""

from __future__ import annotations

import io
import chess
import chess.pgn

from chezzz.analyzer import analyze_game, analyze_pgn_text
from chezzz.models import (
    Classification,
    EngineEvalSettings,
    EvalCacheKey,
    PVLine,
    PositionEval,
    SearchLimit,
)
from chezzz.scoring import cp_to_win_prob


class FakeEngine:
    """Deterministic fake engine mapping (fen_epd, multipv) -> PositionEval."""

    def __init__(
        self,
        responses: dict[tuple[str, int], PositionEval],
        version: str = "FakeFish 1.0",
        settings: EngineEvalSettings | None = None,
    ) -> None:
        self._responses = responses
        self.version = version
        self.settings = settings or EngineEvalSettings()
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
        # Fallback neutral eval
        first_move = next(iter(board.legal_moves)).uci()
        return PositionEval(
            fen=board.fen(),
            pvs=(
                PVLine(
                    rank=1,
                    score_cp=0,
                    mate_in=None,
                    win_prob_white=50.0,
                    moves_uci=(first_move,),
                    depth=10,
                    nodes=1000,
                ),
            ),
        )

    def close(self) -> None:
        pass


def _pv(rank: int, cp: int, move: str, nodes: int = 1000) -> PVLine:
    return PVLine(
        rank=rank,
        score_cp=cp,
        mate_in=None,
        win_prob_white=cp_to_win_prob(cp),
        moves_uci=(move,),
        depth=12,
        nodes=nodes,
    )


def _game_from_pgn(pgn: str) -> chess.pgn.Game:
    game = chess.pgn.read_game(io.StringIO(pgn))
    assert game is not None
    return game


def test_pass2_only_runs_on_pass1_best_moves_and_great_requires_pass2_top() -> None:
    pgn = """
[Event "Test"]
[White "W"]
[Black "B"]
[Result "*"]

1. e4 e5 2. Nf3 *
"""
    game = _game_from_pgn(pgn)
    b0 = game.board()
    b1 = b0.copy()
    b1.push_san("e4")
    b2 = b1.copy()
    b2.push_san("e5")

    responses = {
        # Ply 1 (White plays e2e4 == Pass 1 best; Pass 2 confirms e2e4 is top with huge gap -> GREAT)
        (b0.epd(), 1): PositionEval(b0.fen(), (_pv(1, 200, "e2e4"),)),
        (b0.epd(), 2): PositionEval(b0.fen(), (_pv(1, 200, "e2e4"), _pv(2, -100, "d2d4"))),
        # Ply 2 (Black plays e7e5 != Pass 1 best d7d5 -> Pass 2 MUST NOT run)
        (b1.epd(), 1): PositionEval(b1.fen(), (_pv(1, 0, "d7d5"),)),
        # Ply 3 (White plays g1f3 == Pass 1 best, BUT Pass 2 flips top move to f1c4 -> NOT GREAT)
        (b2.epd(), 1): PositionEval(b2.fen(), (_pv(1, 180, "g1f3"),)),
        (b2.epd(), 2): PositionEval(b2.fen(), (_pv(1, 220, "f1c4"), _pv(2, 0, "g1f3"))),
    }

    engine = FakeEngine(responses)
    analysis = analyze_game(game, engine, SearchLimit("nodes", 200_000))

    pass2_calls = [epd for epd, mpv in engine.calls if mpv == 2]
    assert pass2_calls == [b0.epd(), b2.epd()]
    assert analysis.stats.pass2_engine_calls == 2

    # Ply 1: Pass 2 confirmed top move + gap > 15% -> GREAT
    assert analysis.plies[0].classification == Classification.GREAT
    assert analysis.plies[0].second_best_gap is not None
    assert analysis.plies[0].second_best_gap >= 15.0

    # Ply 2: non-best move -> Pass 2 did not run
    assert analysis.plies[1].second_best_gap is None

    # Ply 3: Pass 2 flipped top move away from g1f3 -> BEST (not GREAT), gap is None
    assert analysis.plies[2].classification == Classification.BEST
    assert analysis.plies[2].second_best_gap is None


def test_pass1_extra_pvs_never_used_for_great_gap() -> None:
    pgn = "1. e4 e5 *"
    game = _game_from_pgn(pgn)
    b0 = game.board()
    b1 = b0.copy()
    b1.push_san("e4")

    # Even if Pass 1 returns 2 PVs on a non-best move, compute_pass2_great_gap ignores Pass 1
    responses = {
        (b0.epd(), 1): PositionEval(b0.fen(), (_pv(1, 200, "d2d4"), _pv(2, -100, "e2e4"))),
        (b1.epd(), 1): PositionEval(b1.fen(), (_pv(1, 0, "e7e5"),)),
    }
    engine = FakeEngine(responses)
    analysis = analyze_game(game, engine, SearchLimit("nodes", 200_000))
    assert analysis.plies[0].second_best_gap is None
    assert analysis.plies[0].classification != Classification.GREAT


def test_miss_uses_opp_win_prob_loss_and_45_percent_floor() -> None:
    # Sequence:
    # Ply 1 (White): drops from 72% -> 58% (loss=14% >= 10%, opp_loss=None -> MISTAKE)
    # Ply 2 (Black): opp_loss=14% >= 10%, Black wp_before=42% (<55%) -> not MISS
    # Let's construct a cleaner sequence:
    # Ply 1 (White): wp 70 -> 55 (White loss=15 >= 10, so Black wp_before=45)
    # Wait: if White wp is 38% -> 24% (loss=14%), then Black wp_before = 100 - 24 = 76% (>=55%)!
    # Ply 2 (Black): Black wp 76% -> 62% (Black loss=14% >= 10%, Black wp_after=62% >= 45%) -> MISS!
    # Ply 3 (White): Black just had MISS (not Mistake/Blunder label!) with loss=14% >= 10%!
    #   White wp_before = 100 - 62 = 38%? No, we want White wp_before >= 55%, so Black wp_before -> after
    #   Let's test two separate 2-ply games for crystal clarity.
    pgn = "1. e4 e5 *"

    # Game A: White blunders 38% -> 24% (loss 14%); Black misses 76% -> 62% (loss 14%, after=62 >= 45) -> MISS
    game_a = _game_from_pgn(pgn)
    b0 = game_a.board()
    b1 = b0.copy()
    b1.push_san("e4")
    b2 = b1.copy()
    b2.push_san("e5")

    # Helper to find cp for target White win prob:
    # wp=38 -> cp ~ -133; wp=24 -> cp ~ -313; wp=38 again -> cp ~ -133 (Black wp=62)
    responses_a = {
        (b0.epd(), 1): PositionEval(b0.fen(), (_pv(1, -133, "d2d4"),)),  # White wp ~ 38%
        (b1.epd(), 1): PositionEval(b1.fen(), (_pv(1, -313, "d7d5"),)),  # White wp ~ 24% -> Black wp ~ 76%
        (b2.epd(), 1): PositionEval(b2.fen(), (_pv(1, -133, "g1f3"),)),  # White wp ~ 38% -> Black wp ~ 62%
    }
    res_a = analyze_game(game_a, FakeEngine(responses_a), SearchLimit("nodes", 200_000))
    assert res_a.plies[0].win_prob_loss >= 10.0
    assert res_a.plies[1].win_prob_after >= 45.0
    assert res_a.plies[1].classification == Classification.MISS

    # Game B: Black collapses below 45% (76% -> 35%, loss 41%) -> BLUNDER, NOT MISS
    responses_b = {
        (b0.epd(), 1): PositionEval(b0.fen(), (_pv(1, -133, "d2d4"),)),
        (b1.epd(), 1): PositionEval(b1.fen(), (_pv(1, -313, "d7d5"),)),  # Black wp ~ 76%
        (b2.epd(), 1): PositionEval(b2.fen(), (_pv(1, 168, "g1f3"),)),   # White wp ~ 65% -> Black wp ~ 35% (<45%)
    }
    res_b = analyze_game(game_a, FakeEngine(responses_b), SearchLimit("nodes", 200_000))
    assert res_b.plies[1].win_prob_after < 45.0
    assert res_b.plies[1].classification == Classification.BLUNDER


def test_miss_detects_opponent_error_by_win_prob_loss_even_when_opp_labeled_miss() -> None:
    # 3 plies:
    # Ply 1 (White): 38% -> 24% (loss=14% -> MISTAKE)
    # Ply 2 (Black): 76% -> 62% (loss=14%, after=62% -> labeled MISS, NOT MISTAKE/BLUNDER)
    #   Wait: after Ply 2, White has 38%, which is <55%. What if Ply 2 is Black losing 30% -> 46%?
    #   No, if Black had 76% and dropped to 46% (loss=30%, >=45%!), Black is labeled MISS,
    #   and White now has 100 - 46 = 54% (almost 55%).
    #   If Black had 85% -> 45% (loss=40%, after=45% >= 45%), Black is labeled MISS,
    #   and White now has 55%! Then White drops 55% -> 45% (loss=10%, after=45%) -> White is ALSO MISS!
    pgn = "1. e4 e5 2. Nf3 *"
    game = _game_from_pgn(pgn)
    b0 = game.board()
    b1 = b0.copy()
    b1.push_san("e4")
    b2 = b1.copy()
    b2.push_san("e5")
    b3 = b2.copy()
    b3.push_san("Nf3")

    # Exact boundary: Black has 85% -> 45% (White=55.0%), so Black is MISS (loss=40%, after=45%),
    # and White then has wp_before=55.0% -> 45.0% (loss=10%, after=45%) -> White is ALSO MISS!
    responses = {
        (b0.epd(), 1): PositionEval(b0.fen(), (_pv(1, -200, "d2d4"),)),  # White ~32%
        (b1.epd(), 1): PositionEval(b1.fen(), (_pv(1, -470, "d7d5"),)),  # White ~15%, Black ~85%
        (b2.epd(), 1): PositionEval(
            b2.fen(),
            (PVLine(rank=1, score_cp=54, mate_in=None, win_prob_white=55.0, moves_uci=("d2d4",)),),
        ),
        (b3.epd(), 1): PositionEval(
            b3.fen(),
            (PVLine(rank=1, score_cp=-54, mate_in=None, win_prob_white=45.0, moves_uci=("b8c6",)),),
        ),
    }

    res = analyze_game(game, FakeEngine(responses), SearchLimit("nodes", 200_000))
    assert res.plies[1].classification == Classification.MISS
    assert res.plies[2].classification == Classification.MISS


def test_cache_reuse_and_terminal_checkmate_scholars_mate() -> None:
    pgn = """
[Event "Scholar's Mate"]
[White "W"]
[Black "B"]
[Result "1-0"]

1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0
"""
    cache: dict[EvalCacheKey, PositionEval] = {}
    engine = FakeEngine({})
    limit = SearchLimit("nodes", 200_000)

    first = analyze_pgn_text(pgn, engine, limit, cache=cache)
    assert len(first) == 1
    assert len(first[0].plies) == 7
    # Final move Qxf7# delivers checkmate -> White win_prob_after == 100.0
    assert first[0].plies[-1].win_prob_after == 100.0
    # Final checkmated board should NOT be sent to the engine
    final_board = chess.Board()
    for san in ("e4", "e5", "Qh5", "Nc6", "Bc4", "Nf6", "Qxf7#"):
        final_board.push_san(san)
    assert all(epd != final_board.epd() for epd, _ in engine.calls)

    calls_after_first = len(engine.calls)
    second = analyze_pgn_text(pgn, engine, limit, cache=cache)
    assert len(engine.calls) == calls_after_first
    assert second[0].stats.pass1_engine_calls == 0
    assert second[0].stats.pass2_engine_calls == 0
    assert second[0].stats.cache_hits > 0


def test_chess960_pgn_preserves_board_chess960_flag_and_cache_key() -> None:
    pgn = """
[Event "Chess960"]
[Variant "Chess960"]
[FEN "bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w KQkq - 0 1"]
[SetUp "1"]
[Result "*"]

1. d4 d5 *
"""
    seen_flags: list[bool] = []

    class _RecordingEngine(FakeEngine):
        def evaluate(
            self,
            board: chess.Board,
            limit: SearchLimit,
            multipv: int = 1,
        ) -> PositionEval:
            seen_flags.append(board.chess960)
            return super().evaluate(board, limit, multipv=multipv)

    cache: dict[EvalCacheKey, PositionEval] = {}
    engine = _RecordingEngine({})
    results = analyze_pgn_text(pgn, engine, SearchLimit("nodes", 200_000), cache=cache)

    assert len(results) == 1
    assert seen_flags and all(flag is True for flag in seen_flags)
    assert cache and all(key.chess960 is True for key in cache)


def _pv_mate(rank: int, mate_in: int, move: str, nodes: int = 1000) -> PVLine:
    return PVLine(
        rank=rank,
        score_cp=None,
        mate_in=mate_in,
        win_prob_white=100.0 if mate_in > 0 else 0.0,
        moves_uci=(move,),
        depth=12,
        nodes=nodes,
    )


def test_mate_rules_real_game_cases_13d4_14Nc4_15Na5_17Qd2() -> None:
    pgn = """
[Event "Live Chess"]
[White "sxxi00"]
[Black "Emperorlegacy"]
[Result "1-0"]

1. Nf3 c6 2. g3 d5 3. Bg2 Bf5 4. d3 e6 5. O-O Nd7 6. Bg5 Be7 7. Bxe7 Qxe7 8.
Nbd2 O-O-O 9. Re1 e5 10. e4 Bg4 11. exd5 cxd5 12. h3 Bxf3 13. Qxf3 d4 14. Nc4 f6
15. Na5 Qb4 16. Nc4 Ne7 17. a3 Qd2 18. Qxb7# 1-0
"""
    game = _game_from_pgn(pgn)
    b = game.board()
    boards: list[chess.Board] = [b.copy()]
    for m in game.mainline_moves():
        b.push(m)
        boards.append(b.copy())

    # Map boards around plies 25..35 (13.Qxf3 through 18.Qxb7#)
    # Ply 26 (index 25): 13...d4   -> +427 cp to #+1 (Black wp before ~17.2% >= 10%) -> BLUNDER
    # Ply 27 (index 26): 14.Nc4    -> #+1 to +747 cp (White misses mate in 1) -> MISS
    # Ply 28 (index 27): 14...f6   -> +747 cp to #+1 (Black wp before ~6.0% < 10%) -> MISTAKE
    # Ply 29 (index 28): 15.Na5    -> #+1 to +650 cp (White misses mate in 1) -> MISS
    # Ply 34 (index 33): 17...Qd2  -> +875 cp to #+1 (Black wp before ~3.8% < 10%) -> MISTAKE
    # Ply 35 (index 34): 18.Qxb7#  -> #+1 to checkmate -> BEST
    responses = {
        (boards[25].epd(), 1): PositionEval(boards[25].fen(), (_pv(1, 427, "g8f6"),)),
        (boards[26].epd(), 1): PositionEval(boards[26].fen(), (_pv_mate(1, 1, "f3b7"),)),
        (boards[27].epd(), 1): PositionEval(boards[27].fen(), (_pv(1, 747, "d7c5"),)),
        (boards[28].epd(), 1): PositionEval(boards[28].fen(), (_pv_mate(1, 1, "f3b7"),)),
        (boards[29].epd(), 1): PositionEval(boards[29].fen(), (_pv(1, 650, "d7b6"),)),
        (boards[33].epd(), 1): PositionEval(boards[33].fen(), (_pv(1, 875, "b4e1"),)),
        (boards[34].epd(), 1): PositionEval(boards[34].fen(), (_pv_mate(1, 1, "f3b7"),)),
    }

    res = analyze_game(game, FakeEngine(responses), SearchLimit("nodes", 200_000))
    by_ply = {p.ply: p for p in res.plies}

    assert by_ply[26].move_san == "d4"
    assert by_ply[26].classification == Classification.BLUNDER

    assert by_ply[27].move_san == "Nc4"
    assert by_ply[27].classification == Classification.MISS

    assert by_ply[28].move_san == "f6"
    assert by_ply[28].classification == Classification.MISTAKE

    assert by_ply[29].move_san == "Na5"
    assert by_ply[29].classification == Classification.MISS

    assert by_ply[34].move_san == "Qd2"
    assert by_ply[34].classification == Classification.MISTAKE

    assert by_ply[35].move_san == "Qxb7#"
    assert by_ply[35].classification == Classification.BEST


def test_mate_rules_opposite_colors_and_already_facing_mate() -> None:
    # White allows mate in 1 from -427 cp (White wp ~17.2% >= 10% -> BLUNDER)
    # Black misses mate in 3 (-3 -> -650 cp -> MISS)
    # White allows mate in 1 from -875 cp (White wp ~3.8% < 10% -> MISTAKE)
    # Black delivers checkmate (#-1 -> terminal black_win -> BEST)
    pgn = """
[Event "Opposite Colors"]
[White "W"]
[Black "B"]
[Result "0-1"]

1. f3 e5 2. g4 Qh4# 0-1
"""
    game = _game_from_pgn(pgn)
    b = game.board()
    boards: list[chess.Board] = [b.copy()]
    for m in game.mainline_moves():
        b.push(m)
        boards.append(b.copy())

    # Subcase A: 1.f3 (White wp ~17.2% -> Black mate in 3 -> BLUNDER),
    #            1...e5 (Black loses mate in 3 -> -650 cp -> MISS),
    #            2.g4 (White wp ~3.8% -> Black mate in 1 -> MISTAKE),
    #            2...Qh4# (Black delivers mate -> BEST)
    responses_a = {
        (boards[0].epd(), 1): PositionEval(boards[0].fen(), (_pv(1, -427, "e2e4"),)),
        (boards[1].epd(), 1): PositionEval(boards[1].fen(), (_pv_mate(1, -3, "d8h4"),)),
        (boards[2].epd(), 1): PositionEval(boards[2].fen(), (_pv(1, -875, "e2e4"),)),
        (boards[3].epd(), 1): PositionEval(boards[3].fen(), (_pv_mate(1, -1, "d8h4"),)),
    }
    res_a = analyze_game(game, FakeEngine(responses_a), SearchLimit("nodes", 200_000))
    assert res_a.plies[0].classification == Classification.BLUNDER
    assert res_a.plies[1].classification == Classification.MISS
    assert res_a.plies[2].classification == Classification.MISTAKE
    assert res_a.plies[3].classification == Classification.BEST

    # Subcase B: Both sides already facing forced mate are NOT penalized again under Rule 2
    responses_b = {
        (boards[0].epd(), 1): PositionEval(boards[0].fen(), (_pv_mate(1, -3, "e2e4"),)),
        (boards[1].epd(), 1): PositionEval(boards[1].fen(), (_pv_mate(1, -1, "d8h4"),)),
        (boards[2].epd(), 1): PositionEval(boards[2].fen(), (_pv_mate(1, 3, "e2e4"),)),
        (boards[3].epd(), 1): PositionEval(boards[3].fen(), (_pv_mate(1, 1, "d8h4"),)),
    }
    res_b = analyze_game(game, FakeEngine(responses_b), SearchLimit("nodes", 200_000))
    # Ply 1 (White): already facing #-3 -> #-1 (not newly mated, wp_loss=0 -> BEST)
    assert res_b.plies[0].classification == Classification.BEST
    # Ply 3 (White? Wait: ply 3 is White's 2.g4 where board[2] has #+3 so Black at ply 2 was already facing mate!)
    # Check Ply 2 (index 1, Black 1...e5): board[1] is #-1 (Black mates in 1) -> board[2] is #+3 (White mates in 3) -> Black newly mated (BLUNDER)
    # Check Ply 3 (index 2, White 2.g4): board[2] is #+3 -> board[3] is #+1 (Black wasn't facing mate; White had #+3 -> #+1, so White keeps mate -> BEST).
    # For Black already facing mate: board[1] has #+3 (White mates in 3) -> board[2] has #+1 (White mates in 1) -> Black NOT penalized again!
    responses_c = {
        (boards[0].epd(), 1): PositionEval(boards[0].fen(), (_pv_mate(1, -3, "e2e4"),)),
        (boards[1].epd(), 1): PositionEval(boards[1].fen(), (_pv_mate(1, 3, "e7e6"),)),
        (boards[2].epd(), 1): PositionEval(boards[2].fen(), (_pv_mate(1, 1, "g2g4"),)),
        (boards[3].epd(), 1): PositionEval(boards[3].fen(), (_pv_mate(1, -1, "d8h4"),)),
    }
    res_c = analyze_game(game, FakeEngine(responses_c), SearchLimit("nodes", 200_000))
    assert res_c.plies[1].classification == Classification.BEST
