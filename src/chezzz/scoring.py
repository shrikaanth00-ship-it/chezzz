"""Win-probability and accuracy scoring utilities."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from chezzz.models import PositionEval


_WIN_PROB_COEFF = -0.00368208
_EXP_CLAMP = 500.0


def cp_to_win_prob(cp: int | float) -> float:
    """Convert centipawns to win probability in [0, 100] using Lichess's logistic curve."""
    x = max(-_EXP_CLAMP, min(_EXP_CLAMP, _WIN_PROB_COEFF * float(cp)))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(x)) - 1.0)


def score_to_win_prob_white(
    score_cp: int | None,
    mate_in: int | None,
    terminal_outcome: Literal["white_win", "black_win", "draw"] | None = None,
) -> float:
    """Convert an engine score or terminal outcome into White's win probability (0-100)."""
    if terminal_outcome == "white_win":
        return 100.0
    if terminal_outcome == "black_win":
        return 0.0
    if terminal_outcome == "draw":
        return 50.0
    if mate_in is not None:
        if mate_in > 0:
            return 100.0
        if mate_in < 0:
            return 0.0
        raise ValueError("mate_in cannot be 0; use terminal_outcome for checkmate")
    if score_cp is not None:
        return cp_to_win_prob(score_cp)
    raise ValueError("Either terminal_outcome, mate_in, or score_cp must be provided")


def to_mover_win_prob(win_prob_white: float, is_white: bool) -> float:
    """Convert White's win probability into the side-to-move's win probability."""
    return win_prob_white if is_white else 100.0 - win_prob_white


def to_mover_mate_in(pos_eval: PositionEval, is_white: bool) -> int | None:
    """Return mate distance from the mover's perspective (>0 mover mates, <0 opponent mates, 0 checkmate)."""
    if pos_eval.is_terminal:
        if (is_white and pos_eval.terminal_outcome == "white_win") or (
            not is_white and pos_eval.terminal_outcome == "black_win"
        ):
            return 0
        if pos_eval.terminal_outcome in ("white_win", "black_win"):
            return -1
        return None

    if pos_eval.pvs and pos_eval.pvs[0].mate_in is not None:
        m = pos_eval.pvs[0].mate_in
        return m if is_white else -m
    return None


def move_accuracy(win_prob_loss: float) -> float:
    """Compute per-move accuracy clamped to [0.0, 100.0]."""
    raw = 103.1668 * math.exp(-0.04354 * max(0.0, win_prob_loss)) - 3.1669
    return min(100.0, max(0.0, raw))


def game_accuracy(move_accuracies: Sequence[float]) -> float:
    """Compute per-side game accuracy as the average of ordinary and floored harmonic means.

    Uses a floor of 1.0 in the harmonic mean to prevent division by zero.
    This is an intentional simplification and will not match Lichess's
    volatility-weighted accuracy verbatim.
    """
    if not move_accuracies:
        return 0.0
    clamped = [min(100.0, max(0.0, float(a))) for a in move_accuracies]
    n = len(clamped)
    arith = sum(clamped) / n
    harm = n / sum(1.0 / max(1.0, a) for a in clamped)
    return min(100.0, max(0.0, 0.5 * (arith + harm)))
