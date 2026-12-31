# -*- coding: utf-8 -*-
"""Offline tests for MA climb pullback rule detection."""

from pathlib import Path

import pandas as pd

from src.core.gap_open_strategy import bars_from_history
from src.core.ma_climb_strategy import (
    detect_signal_at,
    evaluate_ma_climb_features,
    first_valid_entry_after_cross,
    is_high_quality_golden_cross,
    moving_average,
)
from src.services.screening.daily import compute_daily_features
from src.services.screening.filter import apply_hard_filters, requires_daily_features
from src.services.screening.strategy import load_all_strategies


def _bar(open_, high, low, close, volume, date=""):
    row = {
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    }
    if date:
        row["date"] = date
    return row


def _flat_bar(price: float, volume: float = 1000.0) -> dict:
    return _bar(price, price + 0.04, price - 0.04, price, volume)


def _bottom_history(days: int = 60) -> list[dict]:
    rows = []
    price = 12.0
    for _ in range(days):
        price = max(9.0, price - 0.05)
        rows.append(_bar(price + 0.03, price + 0.08, price - 0.06, price, 1000))
    return rows


def _climb_setup(*, extra_after_entry: int = 0) -> list[dict]:
    rows = _bottom_history()
    for _ in range(10):
        rows.append(_flat_bar(9.0))
    rows.append(_bar(9.00, 9.24, 8.98, 9.20, 1800))
    bars = bars_from_history(rows)
    cross_index = len(bars) - 1
    assert is_high_quality_golden_cross(bars, cross_index)
    rows.append(_bar(9.18, 9.28, 9.16, 9.24, 1200))
    bars = bars_from_history(rows)
    probe = bars + bars_from_history([_flat_bar(9.22)])
    ma10 = moving_average(probe, len(probe) - 1, 10)
    assert ma10 is not None
    low = round(ma10, 4)
    close = round(ma10 + 0.03, 4)
    open_ = round(ma10 - 0.01, 4)
    high = round(close + 0.02, 4)
    rows.append(_bar(open_, high, low, close, 1100))
    for _ in range(extra_after_entry):
        last = rows[-1]["close"]
        rows.append(_bar(last, last + 0.04, last - 0.02, last + 0.02, 1100))
    return rows


def test_high_quality_cross_is_watch_only_not_screening_hit() -> None:
    rows = _bottom_history()
    for _ in range(10):
        rows.append(_flat_bar(9.0))
    rows.append(_bar(9.00, 9.24, 8.98, 9.20, 1800))
    bars = bars_from_history(rows)
    assert is_high_quality_golden_cross(bars, len(bars) - 1) is True
    features = evaluate_ma_climb_features(rows)
    assert features["ma_climb_pullback"] is False
    assert detect_signal_at(bars, len(bars) - 1) is None


def test_first_pullback_entry_after_golden_cross() -> None:
    rows = _climb_setup()
    bars = bars_from_history(rows)
    features = evaluate_ma_climb_features(rows)
    assert features["ma_climb_pullback"] is True
    signal = detect_signal_at(bars, len(bars) - 1)
    assert signal is not None
    assert signal.reason == "ma_climb_first_pullback"
    assert first_valid_entry_after_cross(bars, signal.cross_index) == len(bars) - 1


def test_later_pullback_is_not_the_screening_hit() -> None:
    rows = _climb_setup()
    bars = bars_from_history(rows)
    first = detect_signal_at(bars, len(bars) - 1)
    assert first is not None
    ma10 = moving_average(bars, len(bars) - 1, 10)
    assert ma10 is not None
    rows.append(_bar(ma10 - 0.01, ma10 + 0.04, ma10, ma10 + 0.02, 1100))
    later = bars_from_history(rows)
    assert detect_signal_at(later, len(later) - 1) is None
    features = evaluate_ma_climb_features(rows)
    assert features["ma_climb_pullback"] is False


def test_death_cross_kills_setup_before_entry() -> None:
    rows = _bottom_history()
    for _ in range(10):
        rows.append(_flat_bar(9.0))
    rows.append(_bar(9.00, 9.24, 8.98, 9.20, 1800))
    rows.append(_bar(9.18, 9.20, 8.70, 8.72, 1300))
    bars = bars_from_history(rows)
    assert first_valid_entry_after_cross(bars, len(bars) - 2) is None
    features = evaluate_ma_climb_features(rows)
    assert features["ma_climb_pullback"] is False


def test_screening_yaml_requires_latest_entry_flag() -> None:
    strategies = load_all_strategies(
        Path(__file__).resolve().parents[1] / "src/services/screening/strategies"
    )
    strategy = strategies["ma_climb_pullback"]
    filters = strategy.screening.hard_filters
    assert strategy.screening.market_scope == ["cn"]
    assert strategy.screening.daily_enrich_max_candidates == 300
    assert strategy.screening.max_output == 5
    assert filters.exclude_st is True
    assert filters.amount_min == 80000000
    assert filters.require_ma_climb_pullback is True
    assert requires_daily_features(filters) is True
    rows = _climb_setup()
    features = compute_daily_features(pd.DataFrame(rows))
    assert features["ma_climb_pullback"] is True
    snapshot = pd.DataFrame(
        [{"code": "600000", "name": "Example", "amount": 100000000, **features}]
    )
    assert not apply_hard_filters(snapshot, filters).empty
    missed = snapshot.copy()
    missed["ma_climb_pullback"] = False
    assert apply_hard_filters(missed, filters).empty


def test_cross_without_volume_expansion_is_invalid() -> None:
    rows = _bottom_history()
    for _ in range(10):
        rows.append(_flat_bar(9.0))
    rows.append(_bar(9.00, 9.24, 8.98, 9.20, 1100))
    bars = bars_from_history(rows)
    assert is_high_quality_golden_cross(bars, len(bars) - 1) is False
