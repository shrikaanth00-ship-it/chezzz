"""Two-pass PGN game analyzer with evaluation caching."""

from __future__ import annotations

import io
import time
from pathlib import Path

import chess
import chess.pgn

from chezzz.classifier import (
    GOOD_LOSS_MAX,
    MATE_MISS_MAX_MOVES,
    classify_move,
    compute_pass2_great_gap,
)
from chezzz.engine import ChessEngine, evaluate_terminal
from chezzz.models import (
    AnalysisStats,
    Classification,
    EvalCache,
    EvalCacheKey,
    GameAnalysis,
    PlyAnalysis,
    PositionEval,
    SearchLimit,
)
from chezzz.openings import Opening, OpeningBook
from chezzz.scoring import game_accuracy, move_accuracy, to_mover_mate_in, to_mover_win_prob

_STANDARD_START_EPD = chess.Board().epd()


def make_cache_key(
    board: chess.Board,
    engine: ChessEngine,
    limit: SearchLimit,
    multipv: int,
) -> EvalCacheKey:
    """Build the canonical cache key for a board, variant, engine version, limit, MultiPV, and settings."""
    return EvalCacheKey(
        fen_epd=board.epd(),
        engine_version=engine.version,
        limit_kind=limit.kind,
        limit_value=limit.value,
        multipv=multipv,
        eval_settings=engine.settings.canonical_key(),
        chess960=board.chess960,
    )


def _empty_counts() -> dict[str, int]:
    return {c.value: 0 for c in Classification}


def analyze_game(
    game: chess.pgn.Game,
    engine: ChessEngine,
    limit: SearchLimit,
    cache: EvalCache | None = None,
    opening_book: OpeningBook | None = None,
) -> GameAnalysis:
    """Analyze all mainline plies of a parsed PGN game using a two-pass strategy."""
    start = time.perf_counter()
    eval_cache: EvalCache = {} if cache is None else cache

    board = game.board()
    boards: list[chess.Board] = [board.copy()]
    moves: list[chess.Move] = []
    for move in game.mainline_moves():
        moves.append(move)
        board.push(move)
        boards.append(board.copy())

    pass1_engine_calls = 0
    pass2_engine_calls = 0
    cache_hits = 0
    total_nodes = 0

    # Pass 1: evaluate every unique non-terminal position at MultiPV=1 (parallel when pooled)
    pass1_evals: list[PositionEval | None] = [None] * len(boards)
    pending1_keys: list[EvalCacheKey] = []
    pending1_boards: list[chess.Board] = []
    key1_to_indices: dict[EvalCacheKey, list[int]] = {}

    for idx, b in enumerate(boards):
        terminal = evaluate_terminal(b)
        if terminal is not None:
            pass1_evals[idx] = terminal
            continue

        key1 = make_cache_key(b, engine, limit, multipv=1)
        cached = eval_cache.get(key1)
        if cached is not None:
            cache_hits += 1
            pass1_evals[idx] = cached
        elif key1 in key1_to_indices:
            cache_hits += 1
            key1_to_indices[key1].append(idx)
        else:
            key1_to_indices[key1] = [idx]
            pending1_keys.append(key1)
            pending1_boards.append(b)

    if pending1_boards:
        if hasattr(engine, "evaluate_batch"):
            batch1 = engine.evaluate_batch([(b, limit, 1) for b in pending1_boards])
        else:
            batch1 = [engine.evaluate(b, limit, multipv=1) for b in pending1_boards]

        for key1, ev in zip(pending1_keys, batch1, strict=True):
            eval_cache[key1] = ev
            pass1_engine_calls += 1
            if ev.pvs and ev.pvs[0].nodes is not None:
                total_nodes += ev.pvs[0].nodes
            for idx in key1_to_indices[key1]:
                pass1_evals[idx] = ev

    pass1_resolved: list[PositionEval] = [ev for ev in pass1_evals if ev is not None]
    assert len(pass1_resolved) == len(boards)

    # Detect Book moves and ECO opening using Pass 1 soundness guards
    is_standard_start = (not boards[0].chess960) and (boards[0].epd() == _STANDARD_START_EPD)
    in_book = opening_book is not None and is_standard_start
    detected_opening: Opening | None = None
    book_plies: set[int] = set()
    if opening_book is not None and in_book:
        for i in range(len(moves)):
            if not in_book:
                break
            next_board = boards[i + 1]
            if not opening_book.is_book_position(next_board):
                in_book = False
                break
            exact = opening_book.lookup_board(next_board)
            if exact is not None:
                detected_opening = exact

            is_white = boards[i].turn == chess.WHITE
            wp_before = to_mover_win_prob(pass1_resolved[i].top_win_prob_white(), is_white)
            wp_after = to_mover_win_prob(pass1_resolved[i + 1].top_win_prob_white(), is_white)
            wp_loss = max(0.0, wp_before - wp_after)
            mate_before = to_mover_mate_in(pass1_resolved[i], is_white)
            mate_after = to_mover_mate_in(pass1_resolved[i + 1], is_white)

            newly_mated = (mate_before is None or mate_before >= 0) and (
                mate_after is not None and mate_after < 0
            )
            missed_short_mate = (
                mate_before is not None
                and 1 <= mate_before <= MATE_MISS_MAX_MOVES
                and (mate_after is None or mate_after < 0)
            )
            if wp_loss <= GOOD_LOSS_MAX and not newly_mated and not missed_short_mate:
                book_plies.add(i)
            else:
                in_book = False

    # Pass 2: run MultiPV=2 ONLY where the player found Pass 1's best move, >=2 legal moves, and not Book
    pass2_evals: dict[int, PositionEval] = {}
    pending2_keys: list[EvalCacheKey] = []
    pending2_boards: list[chess.Board] = []
    key2_to_indices: dict[EvalCacheKey, list[int]] = {}

    for i, move in enumerate(moves):
        if i in book_plies:
            continue
        pass1_best = pass1_resolved[i].top_move_uci()
        if move.uci() == pass1_best and boards[i].legal_moves.count() >= 2:
            key2 = make_cache_key(boards[i], engine, limit, multipv=2)
            cached2 = eval_cache.get(key2)
            if cached2 is not None:
                cache_hits += 1
                pass2_evals[i] = cached2
            elif key2 in key2_to_indices:
                cache_hits += 1
                key2_to_indices[key2].append(i)
            else:
                key2_to_indices[key2] = [i]
                pending2_keys.append(key2)
                pending2_boards.append(boards[i])

    if pending2_boards:
        if hasattr(engine, "evaluate_batch"):
            batch2 = engine.evaluate_batch([(b, limit, 2) for b in pending2_boards])
        else:
            batch2 = [engine.evaluate(b, limit, multipv=2) for b in pending2_boards]

        for key2, ev2 in zip(pending2_keys, batch2, strict=True):
            eval_cache[key2] = ev2
            pass2_engine_calls += 1
            if ev2.pvs and ev2.pvs[0].nodes is not None:
                total_nodes += ev2.pvs[0].nodes
            for idx in key2_to_indices[key2]:
                pass2_evals[idx] = ev2

    plies: list[PlyAnalysis] = []
    white_accs: list[float] = []
    black_accs: list[float] = []
    white_counts = _empty_counts()
    black_counts = _empty_counts()

    prev_opp_win_prob_loss: float | None = None

    for i, move in enumerate(moves):
        board_before = boards[i]
        is_white = board_before.turn == chess.WHITE
        eval_before = pass1_resolved[i]
        eval_after = pass1_resolved[i + 1]

        wp_before = to_mover_win_prob(eval_before.top_win_prob_white(), is_white)
        wp_after = to_mover_win_prob(eval_after.top_win_prob_white(), is_white)
        wp_loss = max(0.0, wp_before - wp_after)
        acc = move_accuracy(wp_loss)

        legal_count = board_before.legal_moves.count()
        pass1_best_uci = eval_before.top_move_uci()
        if i in book_plies:
            gap = None
            classification = Classification.BOOK
        else:
            played_is_pass2_top, gap, pv1_wp = compute_pass2_great_gap(
                move.uci(),
                pass2_evals.get(i),
                is_white,
                legal_count,
            )
            mover_mate_before = to_mover_mate_in(eval_before, is_white)
            mover_mate_after = to_mover_mate_in(eval_after, is_white)

            classification = classify_move(
                played_move_uci=move.uci(),
                pass1_best_move_uci=pass1_best_uci,
                win_prob_before=wp_before,
                win_prob_after=wp_after,
                win_prob_loss=wp_loss,
                legal_move_count=legal_count,
                prev_opp_win_prob_loss=prev_opp_win_prob_loss,
                played_is_pass2_top=played_is_pass2_top,
                pass2_second_best_gap=gap,
                pass2_top_win_prob=pv1_wp,
                mover_mate_before=mover_mate_before,
                mover_mate_after=mover_mate_after,
            )

        move_san = board_before.san(move)
        best_san: str | None = None
        if pass1_best_uci is not None:
            try:
                best_move_obj = chess.Move.from_uci(pass1_best_uci)
                if best_move_obj in board_before.legal_moves:
                    best_san = board_before.san(best_move_obj)
            except ValueError:
                best_san = None

        score_cp_after: int | None = None
        mate_in_after: int | None = None
        if eval_after.pvs:
            score_cp_after = eval_after.pvs[0].score_cp
            mate_in_after = eval_after.pvs[0].mate_in

        pvs_before = pass2_evals[i].pvs if i in pass2_evals else eval_before.pvs

        ply_item = PlyAnalysis(
            ply=i + 1,
            move_number=board_before.fullmove_number,
            color="white" if is_white else "black",
            fen_before=board_before.fen(),
            move_uci=move.uci(),
            move_san=move_san,
            best_move_uci=pass1_best_uci,
            best_move_san=best_san,
            score_cp_after=score_cp_after,
            mate_in_after=mate_in_after,
            win_prob_before=wp_before,
            win_prob_after=wp_after,
            win_prob_loss=wp_loss,
            move_accuracy=acc,
            classification=classification,
            second_best_gap=gap,
            pvs_before=pvs_before,
        )
        plies.append(ply_item)

        if is_white:
            white_accs.append(acc)
            white_counts[classification.value] += 1
        else:
            black_accs.append(acc)
            black_counts[classification.value] += 1

        prev_opp_win_prob_loss = wp_loss

    elapsed = time.perf_counter() - start
    headers = game.headers
    return GameAnalysis(
        white=headers.get("White", "?"),
        black=headers.get("Black", "?"),
        result=headers.get("Result", "*"),
        event=headers.get("Event", "?"),
        date=headers.get("Date", "????.??.??"),
        eco=detected_opening.eco if detected_opening is not None else headers.get("ECO", ""),
        opening_name=detected_opening.name if detected_opening is not None else "",
        engine_version=engine.version,
        limit=limit,
        white_accuracy=game_accuracy(white_accs),
        black_accuracy=game_accuracy(black_accs),
        white_counts=white_counts,
        black_counts=black_counts,
        plies=tuple(plies),
        stats=AnalysisStats(
            elapsed_seconds=elapsed,
            pass1_engine_calls=pass1_engine_calls,
            pass2_engine_calls=pass2_engine_calls,
            cache_hits=cache_hits,
            total_nodes=total_nodes,
        ),
    )


def analyze_pgn_text(
    pgn_text: str,
    engine: ChessEngine,
    limit: SearchLimit,
    cache: EvalCache | None = None,
    opening_book: OpeningBook | None = None,
) -> list[GameAnalysis]:
    """Parse and analyze all games in a PGN string using a shared evaluation cache."""
    shared_cache: EvalCache = {} if cache is None else cache
    stream = io.StringIO(pgn_text)
    results: list[GameAnalysis] = []
    while True:
        game = chess.pgn.read_game(stream)
        if game is None:
            break
        results.append(
            analyze_game(game, engine, limit, cache=shared_cache, opening_book=opening_book)
        )
    return results


def analyze_pgn_file(
    path: Path,
    engine: ChessEngine,
    limit: SearchLimit,
    cache: EvalCache | None = None,
    opening_book: OpeningBook | None = None,
) -> list[GameAnalysis]:
    """Read a PGN file from disk and analyze all games."""
    return analyze_pgn_text(
        path.read_text(encoding="utf-8"),
        engine,
        limit,
        cache=cache,
        opening_book=opening_book,
    )
