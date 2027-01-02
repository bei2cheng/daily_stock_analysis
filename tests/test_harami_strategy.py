# -*- coding: utf-8 -*-
"""Offline tests for harami confirmation detection."""

from pathlib import Path

import pandas as pd

from src.core.gap_open_strategy import bars_from_history
from src.core.harami_strategy import detect_signal_at, evaluate_harami_features, is_harami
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


def _harami_setup(*, confirm_close: float = 10.50, confirm_volume: float = 1500) -> list[dict]:
    return [
        _bar(10.00, 10.45, 9.95, 10.40, 2000),
        _bar(10.20, 10.50, 10.10, 10.28, 1200),
        _bar(10.35, max(confirm_close + 0.05, 10.55), 10.32, confirm_close, confirm_volume),
    ]


def test_confirmation_day_is_the_screening_hit() -> None:
    rows = _harami_setup()
    bars = bars_from_history(rows)
    features = evaluate_harami_features(rows, code="600000")
    assert features["harami_confirm"] is True
    assert features["harami_delayed"] is False
    signal = detect_signal_at(bars, len(bars) - 1, code="600000")
    assert signal is not None
    assert signal.reason == "harami_confirm"
    assert bars[signal.mother_index].close == 10.40
    assert bars[signal.child_index].close == 10.28


def test_harami_day_is_not_a_hit() -> None:
    rows = _harami_setup()[:-1]
    features = evaluate_harami_features(rows, code="600000")
    assert features["harami_confirm"] is False


def test_later_day_is_not_the_screening_hit() -> None:
    rows = _harami_setup()
    rows.append(_bar(10.50, 10.62, 10.46, 10.58, 1400))
    later = bars_from_history(rows)
    assert detect_signal_at(later, len(later) - 1, code="600000") is None
    features = evaluate_harami_features(rows, code="600000")
    assert features["harami_confirm"] is False


def test_shadow_pierce_still_counts_as_harami() -> None:
    rows = _harami_setup()
    rows[1] = _bar(10.20, 10.60, 9.90, 10.28, 1200)
    bars = bars_from_history(rows)
    assert is_harami(bars[0], bars[1]) is True
    features = evaluate_harami_features(rows, code="600000")
    assert features["harami_confirm"] is True


def test_child_body_outside_mother_is_rejected() -> None:
    rows = _harami_setup()
    rows[1] = _bar(10.20, 10.55, 10.10, 10.48, 1200)
    features = evaluate_harami_features(rows, code="600000")
    assert features["harami_confirm"] is False


def test_low_open_confirmation_is_rejected() -> None:
    rows = _harami_setup()
    rows[-1] = _bar(10.20, 10.40, 10.18, 10.36, 1500)
    features = evaluate_harami_features(rows, code="600000")
    assert features["harami_confirm"] is False


def test_fake_yin_true_yang_is_accepted() -> None:
    rows = [
        _bar(10.00, 10.45, 9.95, 10.40, 2000),
        _bar(10.20, 10.50, 10.10, 10.28, 1200),
        _bar(10.35, 10.38, 10.26, 10.30, 900),
    ]
    features = evaluate_harami_features(rows, code="600000")
    assert features["harami_confirm"] is True


def test_weak_shrink_day_waits_for_delayed_confirmation() -> None:
    rows = [
        _bar(10.00, 10.45, 9.95, 10.40, 2000),
        _bar(10.20, 10.50, 10.10, 10.28, 1200),
        _bar(10.35, 10.42, 10.30, 10.38, 700),
    ]
    assert evaluate_harami_features(rows, code="600000")["harami_confirm"] is False
    rows.append(_bar(10.40, 10.58, 10.38, 10.52, 900))
    features = evaluate_harami_features(rows, code="600000")
    assert features["harami_confirm"] is True
    assert features["harami_delayed"] is True
    signal = detect_signal_at(bars_from_history(rows), 3, code="600000")
    assert signal is not None
    assert signal.reason == "harami_confirm_delayed"


def test_one_word_limit_up_confirmation_is_rejected() -> None:
    rows = _harami_setup()
    limit_price = round(10.28 * 1.10, 2)
    rows[-1] = _bar(limit_price, limit_price, limit_price, limit_price, 800)
    features = evaluate_harami_features(rows, code="600000")
    assert features["harami_confirm"] is False


def test_chinext_code_is_accepted() -> None:
    rows = _harami_setup()
    features = evaluate_harami_features(rows, code="300750")
    assert features["harami_confirm"] is True


def test_screening_yaml_requires_latest_confirmation_flag() -> None:
    strategies = load_all_strategies(
        Path(__file__).resolve().parents[1] / "src/services/screening/strategies"
    )
    strategy = strategies["harami_confirm"]
    filters = strategy.screening.hard_filters
    assert strategy.screening.market_scope == ["cn"]
    assert strategy.screening.daily_enrich_max_candidates == 300
    assert strategy.screening.max_output == 5
    assert filters.exclude_st is True
    assert filters.amount_min == 80000000
    assert strategy.analysis_skills == ["bottom_volume", "volume_breakout"]
    assert filters.require_harami_confirm is True
    assert requires_daily_features(filters) is True
    rows = _harami_setup()
    features = compute_daily_features(pd.DataFrame(rows), code="600000")
    assert features["harami_confirm"] is True
    snapshot = pd.DataFrame(
        [{"code": "600000", "name": "Example", "amount": 100000000, "change_pct": 2.1, **features}]
    )
    assert not apply_hard_filters(snapshot, filters).empty
    missed = snapshot.copy()
    missed["harami_confirm"] = False
    assert apply_hard_filters(missed, filters).empty
