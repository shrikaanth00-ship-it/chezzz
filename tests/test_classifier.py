"""Tests for move classification, including MISS and Pass-2-only GREAT rules."""

from chezzz.classifier import classify_move, compute_pass2_great_gap
from chezzz.models import Classification, PVLine, PositionEval


def test_no_brilliant_classification_yet() -> None:
    names = {c.name for c in Classification}
    values = {c.value for c in Classification}
    assert "BRILLIANT" not in names
    assert "Brilliant" not in values


def test_standard_threshold_buckets() -> None:
    assert (
        classify_move(
            played_move_uci="e2e4",
            pass1_best_move_uci="e2e4",
            win_prob_before=52.0,
            win_prob_after=52.0,
            win_prob_loss=0.0,
            legal_move_count=20,
        )
        == Classification.BEST
    )
    assert (
        classify_move(
            played_move_uci="d2d4",
            pass1_best_move_uci="e2e4",
            win_prob_before=52.0,
            win_prob_after=51.6,
            win_prob_loss=0.4,
            legal_move_count=20,
        )
        == Classification.BEST
    )
    assert (
        classify_move(
            played_move_uci="d2d4",
            pass1_best_move_uci="e2e4",
            win_prob_before=52.0,
            win_prob_after=50.5,
            win_prob_loss=1.5,
            legal_move_count=20,
        )
        == Classification.EXCELLENT
    )
    assert (
        classify_move(
            played_move_uci="c2c4",
            pass1_best_move_uci="e2e4",
            win_prob_before=52.0,
            win_prob_after=48.0,
            win_prob_loss=4.0,
            legal_move_count=20,
        )
        == Classification.GOOD
    )
    assert (
        classify_move(
            played_move_uci="a2a3",
            pass1_best_move_uci="e2e4",
            win_prob_before=52.0,
            win_prob_after=44.0,
            win_prob_loss=8.0,
            legal_move_count=20,
        )
        == Classification.INACCURACY
    )
    assert (
        classify_move(
            played_move_uci="g2g4",
            pass1_best_move_uci="e2e4",
            win_prob_before=52.0,
            win_prob_after=36.0,
            win_prob_loss=16.0,
            legal_move_count=20,
        )
        == Classification.MISTAKE
    )
    assert (
        classify_move(
            played_move_uci="f2f3",
            pass1_best_move_uci="e2e4",
            win_prob_before=52.0,
            win_prob_after=25.0,
            win_prob_loss=27.0,
            legal_move_count=20,
        )
        == Classification.BLUNDER
    )


def test_miss_requires_opp_loss_and_after_at_least_45() -> None:
    # Valid MISS: opp loss >= 10, before >= 55, player loss >= 10, after >= 45
    assert (
        classify_move(
            played_move_uci="a2a3",
            pass1_best_move_uci="d1h5",
            win_prob_before=65.0,
            win_prob_after=50.0,
            win_prob_loss=15.0,
            legal_move_count=20,
            prev_opp_win_prob_loss=12.0,
        )
        == Classification.MISS
    )

    # Exact boundary: prev_opp_win_prob_loss == 10.0 and win_prob_after == 45.0
    assert (
        classify_move(
            played_move_uci="a2a3",
            pass1_best_move_uci="d1h5",
            win_prob_before=55.0,
            win_prob_after=45.0,
            win_prob_loss=10.0,
            legal_move_count=20,
            prev_opp_win_prob_loss=10.0,
        )
        == Classification.MISS
    )

    # Collapse below 45% -> MISTAKE (not MISS)
    assert (
        classify_move(
            played_move_uci="a2a3",
            pass1_best_move_uci="d1h5",
            win_prob_before=60.0,
            win_prob_after=44.9,
            win_prob_loss=15.1,
            legal_move_count=20,
            prev_opp_win_prob_loss=15.0,
        )
        == Classification.MISTAKE
    )

    # Collapse well below 45% with huge loss -> BLUNDER (not MISS)
    assert (
        classify_move(
            played_move_uci="a2a3",
            pass1_best_move_uci="d1h5",
            win_prob_before=70.0,
            win_prob_after=40.0,
            win_prob_loss=30.0,
            legal_move_count=20,
            prev_opp_win_prob_loss=15.0,
        )
        == Classification.BLUNDER
    )

    # Opponent error too small (9.9 < 10.0) -> MISTAKE (not MISS)
    assert (
        classify_move(
            played_move_uci="a2a3",
            pass1_best_move_uci="d1h5",
            win_prob_before=70.0,
            win_prob_after=50.0,
            win_prob_loss=20.0,
            legal_move_count=20,
            prev_opp_win_prob_loss=9.9,
        )
        == Classification.MISTAKE
    )


def test_great_requires_pass2_top_and_guards() -> None:
    assert (
        classify_move(
            played_move_uci="d1h5",
            pass1_best_move_uci="d1h5",
            win_prob_before=70.0,
            win_prob_after=70.0,
            win_prob_loss=0.0,
            legal_move_count=10,
            played_is_pass2_top=True,
            pass2_second_best_gap=20.0,
            pass2_top_win_prob=70.0,
        )
        == Classification.GREAT
    )

    # Not Pass 2's top move -> BEST, never GREAT
    assert (
        classify_move(
            played_move_uci="d1h5",
            pass1_best_move_uci="d1h5",
            win_prob_before=70.0,
            win_prob_after=70.0,
            win_prob_loss=0.0,
            legal_move_count=10,
            played_is_pass2_top=False,
            pass2_second_best_gap=25.0,
            pass2_top_win_prob=70.0,
        )
        == Classification.BEST
    )

    # Single legal move -> BEST (forced)
    assert (
        classify_move(
            played_move_uci="d1h5",
            pass1_best_move_uci="d1h5",
            win_prob_before=70.0,
            win_prob_after=70.0,
            win_prob_loss=0.0,
            legal_move_count=1,
            played_is_pass2_top=True,
            pass2_second_best_gap=25.0,
            pass2_top_win_prob=70.0,
        )
        == Classification.BEST
    )

    # Dead lost (< 20%) -> BEST
    assert (
        classify_move(
            played_move_uci="d1h5",
            pass1_best_move_uci="d1h5",
            win_prob_before=15.0,
            win_prob_after=15.0,
            win_prob_loss=0.0,
            legal_move_count=10,
            played_is_pass2_top=True,
            pass2_second_best_gap=20.0,
            pass2_top_win_prob=15.0,
        )
        == Classification.BEST
    )

    # 2nd-best still easily winning (> 80%) -> BEST
    assert (
        classify_move(
            played_move_uci="d1h5",
            pass1_best_move_uci="d1h5",
            win_prob_before=98.0,
            win_prob_after=98.0,
            win_prob_loss=0.0,
            legal_move_count=10,
            played_is_pass2_top=True,
            pass2_second_best_gap=16.0,
            pass2_top_win_prob=98.0,
        )
        == Classification.BEST
    )


def test_compute_pass2_great_gap_requires_played_equals_pass2_top() -> None:
    pass2 = PositionEval(
        fen="start",
        pvs=(
            PVLine(rank=1, score_cp=200, mate_in=None, win_prob_white=75.0, moves_uci=("e2e4",)),
            PVLine(rank=2, score_cp=0, mate_in=None, win_prob_white=50.0, moves_uci=("d2d4",)),
        ),
    )

    is_top, gap, top_wp = compute_pass2_great_gap("e2e4", pass2, is_white=True, legal_move_count=20)
    assert is_top is True
    assert gap == 25.0
    assert top_wp == 75.0

    # Played move does not match Pass 2 top move
    is_top2, gap2, top_wp2 = compute_pass2_great_gap("d2d4", pass2, is_white=True, legal_move_count=20)
    assert is_top2 is False
    assert gap2 is None
    assert top_wp2 is None


def test_mate_rule1_losing_mate_in_3_or_fewer_is_miss_before_win_prob_thresholds() -> None:
    # Even when win_prob_loss <= 0.5% (e.g. +9.36 -> still 99.6%), losing mate in 1, 2, or 3 is MISS
    for mate_before in (1, 2, 3):
        assert (
            classify_move(
                played_move_uci="b1c3",
                pass1_best_move_uci="f3b7",
                win_prob_before=100.0,
                win_prob_after=99.8,
                win_prob_loss=0.2,
                legal_move_count=20,
                mover_mate_before=mate_before,
                mover_mate_after=None,
            )
            == Classification.MISS
        )

    # Mate in 4 or more is NOT covered by Rule 1; falls through to win_prob thresholds
    assert (
        classify_move(
            played_move_uci="b1c3",
            pass1_best_move_uci="f3b7",
            win_prob_before=100.0,
            win_prob_after=99.8,
            win_prob_loss=0.2,
            legal_move_count=20,
            mover_mate_before=4,
            mover_mate_after=None,
        )
        == Classification.BEST
    )

    # Keeping a forced mate (2 -> 4 or 1 -> 0 checkmate) is NOT MISS
    assert (
        classify_move(
            played_move_uci="b1c3",
            pass1_best_move_uci="f3b7",
            win_prob_before=100.0,
            win_prob_after=100.0,
            win_prob_loss=0.0,
            legal_move_count=20,
            mover_mate_before=2,
            mover_mate_after=4,
        )
        == Classification.BEST
    )
    assert (
        classify_move(
            played_move_uci="f3b7",
            pass1_best_move_uci="f3b7",
            win_prob_before=100.0,
            win_prob_after=100.0,
            win_prob_loss=0.0,
            legal_move_count=20,
            mover_mate_before=1,
            mover_mate_after=0,
        )
        == Classification.BEST
    )

    # Losing mate in 2 AND allowing opponent forced mate -> Rule 2 (BLUNDER), not MISS
    assert (
        classify_move(
            played_move_uci="b1c3",
            pass1_best_move_uci="f3b7",
            win_prob_before=100.0,
            win_prob_after=0.0,
            win_prob_loss=100.0,
            legal_move_count=20,
            mover_mate_before=2,
            mover_mate_after=-1,
        )
        == Classification.BLUNDER
    )


def test_mate_rule2_newly_allowing_mate_blunder_vs_mistake_and_already_mated() -> None:
    # Newly allows mate with win_prob_before >= 10% -> BLUNDER
    for wp_before in (17.2, 10.0):
        assert (
            classify_move(
                played_move_uci="d5d4",
                pass1_best_move_uci="g8f6",
                win_prob_before=wp_before,
                win_prob_after=0.0,
                win_prob_loss=wp_before,
                legal_move_count=20,
                mover_mate_before=None,
                mover_mate_after=-1,
            )
            == Classification.BLUNDER
        )

    # Newly allows mate with win_prob_before < 10% -> MISTAKE (even if win_prob_loss <= 0.5%)
    for wp_before in (9.9, 3.8, 0.3):
        assert (
            classify_move(
                played_move_uci="e7d2",
                pass1_best_move_uci="e7e1",
                win_prob_before=wp_before,
                win_prob_after=0.0,
                win_prob_loss=wp_before,
                legal_move_count=20,
                mover_mate_before=None,
                mover_mate_after=-1,
            )
            == Classification.MISTAKE
        )

    # Already facing forced mate -> NOT penalized again under Rule 2
    assert (
        classify_move(
            played_move_uci="f7f6",
            pass1_best_move_uci="b8c5",
            win_prob_before=0.0,
            win_prob_after=0.0,
            win_prob_loss=0.0,
            legal_move_count=20,
            mover_mate_before=-3,
            mover_mate_after=-1,
        )
        == Classification.BEST
    )
