# -*- coding: utf-8 -*-
"""Offline tests for N-shape washout rule detection."""

from pathlib import Path

import pandas as pd

from src.core.gap_open_strategy import bars_from_history
from src.core.n_shape_strategy import (
    detect_signal_at,
    evaluate_n_shape_features,
    is_first_board,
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


def _n_shape_setup(*, extra_after_confirm: int = 0, washout_low: float = 8.85) -> list[dict]:
    rows = _bottom_history()
    for _ in range(10):
        rows.append(_flat_bar(9.0))
    rows.append(_bar(9.05, 9.90, 9.02, 9.90, 3000))
    rows.append(_bar(9.85, 9.92, 9.40, 9.45, 3200))
    if washout_low < 9.02:
        rows.append(_bar(9.40, 9.42, 9.10, 9.15, 1800))
        rows.append(_bar(9.12, 9.18, washout_low, 8.95, 1600))
        rows.append(_bar(8.96, 9.05, min(washout_low, 8.90), 8.98, 1400))
        rows.append(_bar(9.10, 9.88, 9.05, 9.88, 1800))
    else:
        rows.append(_bar(9.40, 9.42, 9.20, 9.28, 1800))
        rows.append(_bar(9.26, 9.32, washout_low, 9.22, 1600))
        rows.append(_bar(9.20, 9.30, 9.18, 9.24, 1400))
        rows.append(_bar(9.30, 10.16, 9.28, 10.16, 1800))
    for _ in range(extra_after_confirm):
        last = rows[-1]["close"]
        rows.append(_bar(last, last + 0.04, last - 0.02, last + 0.02, 1100))
    return rows


def test_first_board_is_watch_only_not_screening_hit() -> None:
    rows = _bottom_history()
    for _ in range(10):
        rows.append(_flat_bar(9.0))
    rows.append(_bar(9.05, 9.90, 9.02, 9.90, 3000))
    bars = bars_from_history(rows)
    assert is_first_board(bars, len(bars) - 1, code="600000") is True
    features = evaluate_n_shape_features(rows, code="600000")
    assert features["n_shape_washout"] is False
    assert detect_signal_at(bars, len(bars) - 1, code="600000") is None


def test_confirmation_after_divergence_and_breakdown() -> None:
    rows = _n_shape_setup()
    bars = bars_from_history(rows)
    features = evaluate_n_shape_features(rows, code="600000")
    assert features["n_shape_washout"] is True
    signal = detect_signal_at(bars, len(bars) - 1, code="600000")
    assert signal is not None
    assert signal.reason == "n_shape_shrink_limit_up"
    assert bars[signal.reference_index].close == 9.90
    assert bars[signal.divergence_index].close == 9.45


def test_washout_without_breakdown_is_not_a_hit() -> None:
    rows = _n_shape_setup(washout_low=9.10)
    features = evaluate_n_shape_features(rows, code="600000")
    assert features["n_shape_washout"] is False


def test_confirmation_volume_not_below_reference_is_invalid() -> None:
    rows = _n_shape_setup()
    rows[-1]["volume"] = 3000
    features = evaluate_n_shape_features(rows, code="600000")
    assert features["n_shape_washout"] is False


def test_later_limit_up_is_not_the_screening_hit() -> None:
    rows = _n_shape_setup()
    rows.append(_bar(9.90, 10.87, 9.88, 10.87, 1600))
    later = bars_from_history(rows)
    assert detect_signal_at(later, len(later) - 1, code="600000") is None
    features = evaluate_n_shape_features(rows, code="600000")
    assert features["n_shape_washout"] is False


def test_screening_yaml_requires_latest_confirmation_flag() -> None:
    strategies = load_all_strategies(
        Path(__file__).resolve().parents[1] / "src/services/screening/strategies"
    )
    strategy = strategies["n_shape_washout"]
    filters = strategy.screening.hard_filters
    assert strategy.screening.market_scope == ["cn"]
    assert strategy.screening.daily_enrich_max_candidates == 300
    assert strategy.screening.max_output == 5
    assert filters.exclude_st is True
    assert filters.amount_min == 80000000
    assert filters.change_pct_min == 9.0
    assert filters.require_n_shape_washout is True
    assert requires_daily_features(filters) is True
    rows = _n_shape_setup()
    features = compute_daily_features(pd.DataFrame(rows), code="600000")
    assert features["n_shape_washout"] is True
    snapshot = pd.DataFrame(
        [{"code": "600000", "name": "Example", "amount": 100000000, "change_pct": 10.0, **features}]
    )
    assert not apply_hard_filters(snapshot, filters).empty
    missed = snapshot.copy()
    missed["n_shape_washout"] = False
    assert apply_hard_filters(missed, filters).empty
