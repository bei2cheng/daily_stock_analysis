# -*- coding: utf-8 -*-
"""Rule engine for the gap bottom-fractal confirmation setup.

Screening and walk-forward backtests share this detector. The three-bar
fractal is only a watch prerequisite; the screening hit is the next
confirmation day that wraps the fractal high.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from src.core.gap_open_strategy import Bar, bars_from_history

STRATEGY_BOTTOM_FRACTAL_CONFIRM = "bottom_fractal_confirm"


@dataclass(frozen=True)
class BottomFractalParams:
    prior_lookback: int = 20
    prior_min_runup_pct: float = 8.0
    confirm_change_min_pct: float = 3.0
    confirm_change_max_pct: float = 5.0
    upper_shadow_ratio: float = 0.5
    hold_days: int = 10
    cost_bps: float = 15.0


@dataclass(frozen=True)
class BottomFractalSignal:
    strategy: str
    index: int
    bar1_index: int
    bar2_index: int
    bar3_index: int
    fractal_high: float
    fractal_low: float
    reason: str


def default_bottom_fractal_features() -> dict[str, object]:
    return {
        "bottom_fractal_confirm": False,
        "bottom_fractal_setup": "",
        "bottom_fractal_bar1_date": "",
        "bottom_fractal_bar3_date": "",
        "bottom_fractal_high": None,
        "bottom_fractal_low": None,
    }


def evaluate_bottom_fractal_features(
    history: Any,
    params: BottomFractalParams | None = None,
    code: str | None = None,
) -> dict[str, object]:
    """Return latest-bar confirmation flags for screening."""
    params = params or BottomFractalParams()
    bars = bars_from_history(history)
    features = default_bottom_fractal_features()
    if len(bars) < _min_history_bars(params):
        return features
    signal = detect_signal_at(bars, len(bars) - 1, params, code=code)
    if signal is None:
        return features
    features["bottom_fractal_confirm"] = True
    features["bottom_fractal_setup"] = STRATEGY_BOTTOM_FRACTAL_CONFIRM
    features["bottom_fractal_bar1_date"] = bars[signal.bar1_index].date
    features["bottom_fractal_bar3_date"] = bars[signal.bar3_index].date
    features["bottom_fractal_high"] = signal.fractal_high
    features["bottom_fractal_low"] = signal.fractal_low
    return features


def detect_signal_at(
    bars: Sequence[Bar],
    index: int,
    params: BottomFractalParams | None = None,
    code: str | None = None,
) -> BottomFractalSignal | None:
    """Return a confirmation-day signal, or None if the latest bar is not a hit."""
    params = params or BottomFractalParams()
    if index < _min_history_bars(params) - 1 or index >= len(bars):
        return None
    if code is not None and not is_main_board(code):
        return None

    bar1_index = index - 3
    bar2_index = index - 2
    bar3_index = index - 1
    prev = bars[bar1_index - 1]
    bar1 = bars[bar1_index]
    bar2 = bars[bar2_index]
    bar3 = bars[bar3_index]
    confirm = bars[index]

    if bar1.close >= prev.close:
        return None
    if not _has_prior_runup(bars, bar1_index, params):
        return None
    if not _is_gap_bottom_fractal(bar1, bar2, bar3):
        return None
    if not _is_confirmation_day(bar1, bar3, confirm, params):
        return None

    return BottomFractalSignal(
        strategy=STRATEGY_BOTTOM_FRACTAL_CONFIRM,
        index=index,
        bar1_index=bar1_index,
        bar2_index=bar2_index,
        bar3_index=bar3_index,
        fractal_high=bar1.high,
        fractal_low=bar2.low,
        reason="bottom_fractal_confirm",
    )


def is_main_board(code: str) -> bool:
    digits = "".join(ch for ch in str(code) if ch.isdigit())
    if len(digits) < 6:
        return False
    prefix = digits[-6:]
    return prefix.startswith(("000", "001", "002", "003", "600", "601", "603", "605"))


def _min_history_bars(params: BottomFractalParams) -> int:
    return params.prior_lookback + 4


def _has_prior_runup(
    bars: Sequence[Bar],
    bar1_index: int,
    params: BottomFractalParams,
) -> bool:
    start = bar1_index - params.prior_lookback + 1
    if start < 0:
        return False
    window_low = min(bar.low for bar in bars[start : bar1_index + 1])
    if window_low <= 0:
        return False
    runup_pct = (bars[bar1_index].close / window_low - 1.0) * 100.0
    return runup_pct >= params.prior_min_runup_pct


def _is_gap_bottom_fractal(bar1: Bar, bar2: Bar, bar3: Bar) -> bool:
    if bar2.open >= bar1.low:
        return False
    if bar2.close >= bar2.open:
        return False
    if bar2.volume >= bar1.volume:
        return False
    if bar2.high >= bar1.high or bar2.high >= bar3.high:
        return False
    if bar2.low >= bar1.low or bar2.low >= bar3.low:
        return False
    if bar3.open <= bar2.high:
        return False
    if bar3.close <= bar3.open:
        return False
    return True


def _is_confirmation_day(
    bar1: Bar,
    bar3: Bar,
    confirm: Bar,
    params: BottomFractalParams,
) -> bool:
    if confirm.close <= confirm.open:
        return False
    if confirm.close <= bar1.high:
        return False
    if bar3.close <= 0:
        return False
    change_pct = (confirm.close / bar3.close - 1.0) * 100.0
    if change_pct < params.confirm_change_min_pct or change_pct > params.confirm_change_max_pct:
        return False
    bar_range = confirm.high - confirm.low
    if bar_range > 0:
        upper_shadow = (confirm.high - confirm.close) / bar_range
        if upper_shadow >= params.upper_shadow_ratio and confirm.volume >= bar3.volume:
            return False
    return True
