"""Tests for win probability and accuracy scoring."""

import math
import pytest

from chezzz.scoring import (
    cp_to_win_prob,
    game_accuracy,
    move_accuracy,
    score_to_win_prob_white,
    to_mover_win_prob,
)


def test_cp_to_win_prob_symmetry_and_bounds() -> None:
    assert cp_to_win_prob(0) == pytest.approx(50.0)
    for cp in (50, 150, 400, 1200):
        assert cp_to_win_prob(cp) + cp_to_win_prob(-cp) == pytest.approx(100.0)
    # Extreme values should not overflow math.exp
    assert cp_to_win_prob(100_000) == pytest.approx(100.0)
    assert cp_to_win_prob(-100_000) == pytest.approx(0.0)


def test_score_to_win_prob_white_mate_and_terminal() -> None:
    assert score_to_win_prob_white(None, mate_in=1) == 100.0
    assert score_to_win_prob_white(None, mate_in=-3) == 0.0
    assert score_to_win_prob_white(None, None, terminal_outcome="white_win") == 100.0
    assert score_to_win_prob_white(None, None, terminal_outcome="black_win") == 0.0
    assert score_to_win_prob_white(None, None, terminal_outcome="draw") == 50.0

    with pytest.raises(ValueError):
        score_to_win_prob_white(None, mate_in=0)


def test_to_mover_win_prob() -> None:
    assert to_mover_win_prob(72.5, is_white=True) == pytest.approx(72.5)
    assert to_mover_win_prob(72.5, is_white=False) == pytest.approx(27.5)


def test_move_accuracy_clamped() -> None:
    assert move_accuracy(0.0) == pytest.approx(100.0, abs=1e-3)
    assert move_accuracy(-5.0) == pytest.approx(100.0, abs=1e-3)
    assert move_accuracy(100.0) == pytest.approx(0.0)
    mid = move_accuracy(5.0)
    assert 0.0 < mid < 100.0


def test_game_accuracy_arithmetic_and_floored_harmonic() -> None:
    assert game_accuracy([]) == 0.0
    assert game_accuracy([100.0, 100.0, 100.0]) == pytest.approx(100.0)

    # All-zero scores: harmonic mean uses floor 1.0 -> harm=1.0, arith=0.0 -> 0.5
    assert game_accuracy([0.0, 0.0]) == pytest.approx(0.5)

    # Mixed [100.0, 0.0]: arith=50.0, harm = 2 / (1/100 + 1/1)
    expected_harm = 2.0 / (1.0 / 100.0 + 1.0)
    expected = 0.5 * (50.0 + expected_harm)
    assert game_accuracy([100.0, 0.0]) == pytest.approx(expected)
    assert not math.isnan(game_accuracy([0.0]))
