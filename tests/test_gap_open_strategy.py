# -*- coding: utf-8 -*-
"""Offline tests for bottom gap-up rule detection."""

from src.core.gap_open_strategy import (
    STRATEGY_AGGRESSIVE,
    STRATEGY_CONSOLIDATION_BREAKOUT,
    STRATEGY_REFILL_BREAKOUT,
    STRATEGY_SHRINK_PULLBACK,
    bars_from_history,
    detect_signal_at,
    evaluate_gap_features,
    is_high_position_gap_exit,
)


def _bar(open_, high, low, close, volume):
    return {
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    }


def _bottom_history(days: int = 70) -> list[dict]:
    rows = []
    price = 12.0
    for _ in range(days):
        price = max(8.6, price - 0.05)
        rows.append(_bar(price + 0.04, price + 0.10, price - 0.08, price, 1000))
    return rows


def test_aggressive_gap_requires_bottom_and_volume() -> None:
    rows = _bottom_history()
    prev_high = rows[-1]["high"]
    rows.append(_bar(prev_high + 0.25, prev_high + 0.55, prev_high + 0.18, prev_high + 0.42, 1800))
    features = evaluate_gap_features(rows)
    assert features["gap_open_aggressive"] is True
    assert features["gap_high_exit"] is False
    bars = bars_from_history(rows)
    assert detect_signal_at(bars, len(bars) - 1, STRATEGY_AGGRESSIVE) is not None


def test_aggressive_gap_requires_close_clearly_above_gap_high() -> None:
    rows = _bottom_history()
    prev_high = rows[-1]["high"]
    gap_high = prev_high + 0.18
    rows.append(_bar(prev_high + 0.25, prev_high + 0.55, gap_high, gap_high + 0.04, 1800))
    bars = bars_from_history(rows)
    assert detect_signal_at(bars, len(bars) - 1, STRATEGY_AGGRESSIVE) is None


def test_high_position_gap_with_lower_shadow_is_exit_not_long() -> None:
    rows = []
    price = 8.0
    for _ in range(70):
        price += 0.08
        rows.append(_bar(price - 0.04, price + 0.08, price - 0.10, price, 1000))
    prev_high = rows[-1]["high"]
    rows.append(_bar(prev_high + 0.30, prev_high + 0.50, prev_high + 0.05, prev_high + 0.20, 2000))
    bars = bars_from_history(rows)
    assert is_high_position_gap_exit(bars, len(bars) - 1) is True
    features = evaluate_gap_features(rows)
    assert features["gap_high_exit"] is True
    assert features["gap_open_aggressive"] is False


def test_shrink_pullback_after_unfilled_gap() -> None:
    rows = _bottom_history()
    prev_high = rows[-1]["high"]
    gap_high = prev_high + 0.18
    rows.append(_bar(prev_high + 0.25, prev_high + 0.55, gap_high, prev_high + 0.42, 2000))
    hold = prev_high + 0.40
    rows.append(_bar(hold, hold + 0.08, gap_high + 0.04, hold + 0.02, 1500))
    rows.append(_bar(hold + 0.02, hold + 0.10, gap_high + 0.05, hold + 0.04, 1300))
    rows.append(_bar(hold + 0.03, hold + 0.09, gap_high + 0.06, hold + 0.01, 1200))
    rows.append(_bar(hold, hold + 0.04, gap_high + 0.03, hold - 0.06, 900))
    features = evaluate_gap_features(rows)
    assert features["gap_shrink_pullback"] is True
    bars = bars_from_history(rows)
    assert detect_signal_at(bars, len(bars) - 1, STRATEGY_SHRINK_PULLBACK) is not None


def test_refill_then_volume_breakout() -> None:
    rows = _bottom_history()
    prev_high = rows[-1]["high"]
    gap_high = prev_high + 0.18
    rows.append(_bar(prev_high + 0.25, prev_high + 0.55, gap_high, prev_high + 0.42, 2200))
    rows.append(_bar(prev_high + 0.30, prev_high + 0.36, gap_high - 0.05, prev_high + 0.10, 1600))
    dry = prev_high + 0.08
    rows.append(_bar(dry, dry + 0.04, dry - 0.03, dry + 0.01, 400))
    rows.append(_bar(dry + 0.01, dry + 0.05, dry - 0.02, dry + 0.02, 380))
    rows.append(_bar(gap_high + 0.02, gap_high + 0.28, gap_high + 0.01, gap_high + 0.22, 900))
    features = evaluate_gap_features(rows)
    assert features["gap_refill_breakout"] is True
    bars = bars_from_history(rows)
    assert detect_signal_at(bars, len(bars) - 1, STRATEGY_REFILL_BREAKOUT) is not None


def test_consolidation_breakout_above_gap() -> None:
    rows = _bottom_history()
    prev_high = rows[-1]["high"]
    gap_high = prev_high + 0.18
    rows.append(_bar(prev_high + 0.25, prev_high + 0.50, gap_high, prev_high + 0.40, 2000))
    base = prev_high + 0.38
    for _ in range(4):
        rows.append(_bar(base, base + 0.06, gap_high + 0.05, base + 0.01, 1100))
    rows.append(_bar(base + 0.02, base + 0.22, base, base + 0.18, 1900))
    features = evaluate_gap_features(rows)
    assert features["gap_consolidation_breakout"] is True
    bars = bars_from_history(rows)
    assert detect_signal_at(bars, len(bars) - 1, STRATEGY_CONSOLIDATION_BREAKOUT) is not None
