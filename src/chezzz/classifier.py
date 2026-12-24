"""Move quality classification based on win-probability loss and Pass 2 MultiPV gaps."""

from __future__ import annotations

from chezzz.models import Classification, PositionEval
from chezzz.scoring import to_mover_win_prob


GREAT_GAP_MIN = 15.0
GREAT_MIN_WIN_PROB = 20.0
GREAT_MAX_SECOND_BEST_WIN_PROB = 80.0

BEST_LOSS_MAX = 0.5
EXCELLENT_LOSS_MAX = 2.0
GOOD_LOSS_MAX = 5.0
INACCURACY_LOSS_MAX = 10.0
MISTAKE_LOSS_MAX = 20.0

MISS_PREV_OPP_LOSS_MIN = 10.0
MISS_PLAYER_LOSS_MIN = 10.0
MISS_MIN_WIN_PROB_BEFORE = 55.0
MISS_MIN_WIN_PROB_AFTER = 45.0

MATE_MISS_MAX_MOVES = 3
MATE_ALLOWED_LOW_WP_THRESHOLD = 10.0


def compute_pass2_great_gap(
    played_move_uci: str,
    pass2_eval: PositionEval | None,
    is_white: bool,
    legal_move_count: int,
) -> tuple[bool, float | None, float | None]:
    """Compute the Win% gap between PV1 and PV2 exclusively from a Pass 2 MultiPV=2 eval.

    Requires the played move to match Pass 2's top move. Returns
    `(played_is_pass2_top, gap, pv1_mover_win_prob)`.
    """
    if pass2_eval is None or legal_move_count < 2 or len(pass2_eval.pvs) < 2:
        return False, None, None

    top_move = pass2_eval.top_move_uci()
    if top_move is None or played_move_uci != top_move:
        return False, None, None

    pv1_wp = to_mover_win_prob(pass2_eval.pvs[0].win_prob_white, is_white)
    pv2_wp = to_mover_win_prob(pass2_eval.pvs[1].win_prob_white, is_white)
    return True, pv1_wp - pv2_wp, pv1_wp


def classify_move(
    *,
    played_move_uci: str,
    pass1_best_move_uci: str | None,
    win_prob_before: float,
    win_prob_after: float,
    win_prob_loss: float,
    legal_move_count: int,
    prev_opp_win_prob_loss: float | None = None,
    played_is_pass2_top: bool = False,
    pass2_second_best_gap: float | None = None,
    pass2_top_win_prob: float | None = None,
    mover_mate_before: int | None = None,
    mover_mate_after: int | None = None,
) -> Classification:
    """Classify a move into Best/Great/Excellent/Good/Inaccuracy/Mistake/Blunder/Miss."""
    if (
        played_is_pass2_top
        and pass2_second_best_gap is not None
        and pass2_top_win_prob is not None
        and legal_move_count >= 2
    ):
        second_best_wp = pass2_top_win_prob - pass2_second_best_gap
        if (
            pass2_second_best_gap >= GREAT_GAP_MIN
            and pass2_top_win_prob >= GREAT_MIN_WIN_PROB
            and second_best_wp <= GREAT_MAX_SECOND_BEST_WIN_PROB
        ):
            return Classification.GREAT

    if pass1_best_move_uci is not None and played_move_uci == pass1_best_move_uci:
        return Classification.BEST

    # Mate rules run before all win-probability thresholds (including BEST_LOSS_MAX)
    facing_mate_before = mover_mate_before is not None and mover_mate_before < 0
    facing_mate_after = mover_mate_after is not None and mover_mate_after < 0
    if not facing_mate_before and facing_mate_after:
        if win_prob_before < MATE_ALLOWED_LOW_WP_THRESHOLD:
            return Classification.MISTAKE
        return Classification.BLUNDER

    had_short_mate_before = (
        mover_mate_before is not None and 1 <= mover_mate_before <= MATE_MISS_MAX_MOVES
    )
    has_mate_after = mover_mate_after is not None and mover_mate_after >= 0
    if had_short_mate_before and not has_mate_after:
        return Classification.MISS

    if win_prob_loss <= BEST_LOSS_MAX:
        return Classification.BEST

    if (
        prev_opp_win_prob_loss is not None
        and prev_opp_win_prob_loss >= MISS_PREV_OPP_LOSS_MIN
        and win_prob_before >= MISS_MIN_WIN_PROB_BEFORE
        and win_prob_loss >= MISS_PLAYER_LOSS_MIN
        and win_prob_after >= MISS_MIN_WIN_PROB_AFTER
    ):
        return Classification.MISS

    if win_prob_loss <= EXCELLENT_LOSS_MAX:
        return Classification.EXCELLENT
    if win_prob_loss <= GOOD_LOSS_MAX:
        return Classification.GOOD
    if win_prob_loss <= INACCURACY_LOSS_MAX:
        return Classification.INACCURACY
    if win_prob_loss <= MISTAKE_LOSS_MAX:
        return Classification.MISTAKE
    return Classification.BLUNDER
