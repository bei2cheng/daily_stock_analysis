# -*- coding: utf-8 -*-
"""Offline tests for gap bottom-fractal confirmation detection."""

from pathlib import Path

import pandas as pd

from src.core.bottom_fractal_strategy import (
    detect_signal_at,
    evaluate_bottom_fractal_features,
    is_main_board,
)
from src.core.gap_open_strategy import bars_from_history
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


def _prior_runup(days: int = 20) -> list[dict]:
    rows = []
    for index in range(days):
        price = 9.0 + index * 0.05
        rows.append(_bar(price - 0.02, price + 0.04, price - 0.06, price, 1000))
    return rows


def _bottom_fractal_setup(*, confirm_close: float = 10.50) -> list[dict]:
    rows = _prior_runup()
    rows.append(_bar(10.10, 10.28, 10.05, 10.20, 1600))
    rows.append(_bar(10.18, 10.30, 9.90, 10.00, 2000))
    rows.append(_bar(9.80, 9.85, 9.60, 9.70, 1200))
    rows.append(_bar(9.90, 10.20, 9.88, 10.10, 1800))
    confirm_open = 10.15
    confirm_high = max(confirm_close + 0.05, 10.55)
    confirm_low = 10.12
    rows.append(_bar(confirm_open, confirm_high, confirm_low, confirm_close, 2200))
    return rows


def test_confirmation_day_is_the_screening_hit() -> None:
    rows = _bottom_fractal_setup()
    bars = bars_from_history(rows)
    features = evaluate_bottom_fractal_features(rows, code="600000")
    assert features["bottom_fractal_confirm"] is True
    signal = detect_signal_at(bars, len(bars) - 1, code="600000")
    assert signal is not None
    assert signal.reason == "bottom_fractal_confirm"
    assert bars[signal.bar1_index].high == 10.30
    assert bars[signal.bar2_index].low == 9.60


def test_fractal_completion_day_is_not_a_hit() -> None:
    rows = _bottom_fractal_setup()[:-1]
    features = evaluate_bottom_fractal_features(rows, code="600000")
    assert features["bottom_fractal_confirm"] is False


def test_later_day_is_not_the_screening_hit() -> None:
    rows = _bottom_fractal_setup()
    rows.append(_bar(10.50, 10.62, 10.46, 10.58, 1800))
    later = bars_from_history(rows)
    assert detect_signal_at(later, len(later) - 1, code="600000") is None
    features = evaluate_bottom_fractal_features(rows, code="600000")
    assert features["bottom_fractal_confirm"] is False


def test_chinext_code_is_rejected() -> None:
    rows = _bottom_fractal_setup()
    assert is_main_board("300750") is False
    features = evaluate_bottom_fractal_features(rows, code="300750")
    assert features["bottom_fractal_confirm"] is False


def test_confirm_change_outside_three_to_five_is_rejected() -> None:
    rows = _bottom_fractal_setup(confirm_close=10.30)
    features = evaluate_bottom_fractal_features(rows, code="600000")
    assert features["bottom_fractal_confirm"] is False


def test_bar2_without_gap_down_is_rejected() -> None:
    rows = _bottom_fractal_setup()
    rows[-3]["open"] = 9.95
    features = evaluate_bottom_fractal_features(rows, code="600000")
    assert features["bottom_fractal_confirm"] is False


def test_volume_stall_upper_shadow_is_rejected() -> None:
    rows = _bottom_fractal_setup()
    rows[-1] = _bar(10.15, 10.90, 10.12, 10.50, 2200)
    features = evaluate_bottom_fractal_features(rows, code="600000")
    assert features["bottom_fractal_confirm"] is False


def test_screening_yaml_requires_latest_confirmation_flag() -> None:
    strategies = load_all_strategies(
        Path(__file__).resolve().parents[1] / "src/services/screening/strategies"
    )
    strategy = strategies["bottom_fractal_confirm"]
    filters = strategy.screening.hard_filters
    assert strategy.screening.market_scope == ["cn"]
    assert strategy.screening.daily_enrich_max_candidates == 300
    assert strategy.screening.max_output == 5
    assert filters.exclude_st is True
    assert filters.amount_min == 80000000
    assert filters.change_pct_min == 3.0
    assert filters.change_pct_max == 5.0
    assert strategy.analysis_skills == ["bottom_volume", "volume_breakout"]
    assert filters.require_bottom_fractal_confirm is True
    assert requires_daily_features(filters) is True
    rows = _bottom_fractal_setup()
    features = compute_daily_features(pd.DataFrame(rows), code="600000")
    assert features["bottom_fractal_confirm"] is True
    snapshot = pd.DataFrame(
        [{"code": "600000", "name": "Example", "amount": 100000000, "change_pct": 4.0, **features}]
    )
    assert not apply_hard_filters(snapshot, filters).empty
    missed = snapshot.copy()
    missed["bottom_fractal_confirm"] = False
    assert apply_hard_filters(missed, filters).empty
