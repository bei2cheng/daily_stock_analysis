# -*- coding: utf-8 -*-
"""Rule engine for the MA5/MA10 climb-and-pullback setup.

Screening and walk-forward backtests share this detector. A high-quality
golden cross is only a watch prerequisite; the screening hit is the first
qualified pullback entry 1 to 8 sessions after that cross.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from src.core.gap_open_strategy import (
    Bar,
    GapOpenParams,
    bars_from_history,
    is_relative_bottom,
)

STRATEGY_MA_CLIMB_PULLBACK = "ma_climb_pullback"


@dataclass(frozen=True)
class MaClimbParams:
    ma_fast: int = 5
    ma_slow: int = 10
    bottom_lookback: int = 60
    bottom_max_distance_from_low_pct: float = 25.0
    bottom_max_distance_from_high_pct: float = 8.0
    consolidation_days: int = 5
    consolidation_range_pct: float = 12.0
    adhesion_days: int = 5
    adhesion_min_sessions: int = 3
    adhesion_max_gap_pct: float = 2.0
    volume_expand_ratio: float = 1.5
    volume_ma_days: int = 5
    entry_min_age: int = 1
    entry_max_age: int = 8
    pullback_ma_tolerance_pct: float = 1.0
    hold_days: int = 20
    cost_bps: float = 15.0


@dataclass(frozen=True)
class MaClimbSignal:
    strategy: str
    index: int
    cross_index: int
    ma10: float
    reason: str


def default_ma_climb_features() -> dict[str, object]:
    return {
        "ma_climb_pullback": False,
        "ma_climb_setup": "",
        "ma_climb_cross_date": "",
        "ma10": None,
    }


def evaluate_ma_climb_features(
    history: Any,
    params: MaClimbParams | None = None,
) -> dict[str, object]:
    """Return latest-bar MA climb entry flags for screening."""
    params = params or MaClimbParams()
    bars = bars_from_history(history)
    features = default_ma_climb_features()
    if len(bars) < _min_history_bars(params):
        return features
    last = len(bars) - 1
    signal = detect_signal_at(bars, last, params)
    ma10 = moving_average(bars, last, params.ma_slow)
    if ma10 is not None:
        features["ma10"] = round(ma10, 4)
    if signal is None:
        return features
    features["ma_climb_pullback"] = True
    features["ma_climb_setup"] = STRATEGY_MA_CLIMB_PULLBACK
    features["ma_climb_cross_date"] = bars[signal.cross_index].date
    return features


def detect_signal_at(
    bars: Sequence[Bar],
    index: int,
    params: MaClimbParams | None = None,
) -> MaClimbSignal | None:
    params = params or MaClimbParams()
    if index <= 0 or index >= len(bars):
        return None
    if not _is_qualified_entry_bar(bars, index, params):
        return None
    earliest = max(1, index - params.entry_max_age)
    latest_cross = index - params.entry_min_age
    for cross_index in range(latest_cross, earliest - 1, -1):
        if not is_high_quality_golden_cross(bars, cross_index, params):
            continue
        first_entry = first_valid_entry_after_cross(bars, cross_index, params)
        if first_entry != index:
            continue
        ma10 = moving_average(bars, index, params.ma_slow)
        if ma10 is None:
            continue
        return MaClimbSignal(
            strategy=STRATEGY_MA_CLIMB_PULLBACK,
            index=index,
            cross_index=cross_index,
            ma10=ma10,
            reason="ma_climb_first_pullback",
        )
    return None


def iter_signals(
    bars: Sequence[Bar],
    params: MaClimbParams | None = None,
) -> list[MaClimbSignal]:
    params = params or MaClimbParams()
    start = _min_history_bars(params) - 1
    signals: list[MaClimbSignal] = []
    for index in range(start, len(bars)):
        signal = detect_signal_at(bars, index, params)
        if signal is not None:
            signals.append(signal)
    return signals


def is_high_quality_golden_cross(
    bars: Sequence[Bar],
    index: int,
    params: MaClimbParams | None = None,
) -> bool:
    params = params or MaClimbParams()
    if index <= 0 or index >= len(bars):
        return False
    if not _is_golden_cross(bars, index, params):
        return False
    if not _is_low_position(bars, index, params):
        return False
    if not _has_prior_consolidation(bars, index, params):
        return False
    if not _has_prior_ma_adhesion(bars, index, params):
        return False
    return _has_cross_volume_expansion(bars, index, params)


def first_valid_entry_after_cross(
    bars: Sequence[Bar],
    cross_index: int,
    params: MaClimbParams | None = None,
) -> int | None:
    params = params or MaClimbParams()
    start = cross_index + params.entry_min_age
    end = min(len(bars) - 1, cross_index + params.entry_max_age)
    if start > end:
        return None
    for index in range(cross_index + 1, end + 1):
        if not _ma_fast_above_slow(bars, index, params):
            return None
        if index < start:
            continue
        if _is_qualified_entry_bar(bars, index, params):
            return index
    return None


def is_yin_close_below_ma10(
    bars: Sequence[Bar],
    index: int,
    params: MaClimbParams | None = None,
) -> bool:
    params = params or MaClimbParams()
    if index < 0 or index >= len(bars):
        return False
    bar = bars[index]
    if bar.close >= bar.open:
        return False
    ma10 = moving_average(bars, index, params.ma_slow)
    return ma10 is not None and bar.close < ma10


def moving_average(bars: Sequence[Bar], index: int, period: int) -> float | None:
    if period <= 0 or index < period - 1 or index >= len(bars):
        return None
    window = bars[index - period + 1 : index + 1]
    return sum(bar.close for bar in window) / period


def _min_history_bars(params: MaClimbParams) -> int:
    return max(
        params.bottom_lookback,
        params.ma_slow + params.adhesion_days,
        params.consolidation_days + 1,
        params.volume_ma_days + 2,
    ) + params.entry_min_age


def _is_golden_cross(bars: Sequence[Bar], index: int, params: MaClimbParams) -> bool:
    prev_fast = moving_average(bars, index - 1, params.ma_fast)
    prev_slow = moving_average(bars, index - 1, params.ma_slow)
    fast = moving_average(bars, index, params.ma_fast)
    slow = moving_average(bars, index, params.ma_slow)
    if None in {prev_fast, prev_slow, fast, slow}:
        return False
    return prev_fast <= prev_slow and fast > slow


def _is_low_position(bars: Sequence[Bar], index: int, params: MaClimbParams) -> bool:
    gap_params = GapOpenParams(
        bottom_lookback=params.bottom_lookback,
        bottom_max_distance_from_low_pct=params.bottom_max_distance_from_low_pct,
        bottom_max_distance_from_high_pct=params.bottom_max_distance_from_high_pct,
    )
    return is_relative_bottom(bars, index, gap_params)


def _has_prior_consolidation(bars: Sequence[Bar], index: int, params: MaClimbParams) -> bool:
    start = index - params.consolidation_days
    if start < 0:
        return False
    window = bars[start:index]
    if len(window) < params.consolidation_days:
        return False
    start_close = window[0].close
    if start_close <= 0:
        return False
    high_n = max(bar.high for bar in window)
    low_n = min(bar.low for bar in window)
    range_pct = (high_n - low_n) / start_close * 100.0
    return range_pct <= params.consolidation_range_pct


def _has_prior_ma_adhesion(bars: Sequence[Bar], index: int, params: MaClimbParams) -> bool:
    start = index - params.adhesion_days
    if start < 0:
        return False
    adhered = 0
    for session in range(start, index):
        fast = moving_average(bars, session, params.ma_fast)
        slow = moving_average(bars, session, params.ma_slow)
        close = bars[session].close
        if fast is None or slow is None or close <= 0:
            return False
        if abs(fast - slow) / close * 100.0 <= params.adhesion_max_gap_pct:
            adhered += 1
    return adhered >= params.adhesion_min_sessions


def _has_cross_volume_expansion(bars: Sequence[Bar], index: int, params: MaClimbParams) -> bool:
    yang_index = _cross_volume_yang_index(bars, index)
    if yang_index is None:
        return False
    return _volume_expanded(bars, yang_index, params)


def _cross_volume_yang_index(bars: Sequence[Bar], index: int) -> int | None:
    if _is_yang(bars[index]):
        return index
    previous = index - 1
    if previous >= 0 and _is_yang(bars[previous]):
        return previous
    return None


def _volume_expanded(bars: Sequence[Bar], index: int, params: MaClimbParams) -> bool:
    if index <= 0:
        return False
    prev_volume = bars[index - 1].volume
    if prev_volume <= 0:
        return False
    if bars[index].volume < prev_volume * params.volume_expand_ratio:
        return False
    average = _prior_volume_average(bars, index, params.volume_ma_days)
    return average is not None and bars[index].volume > average


def _prior_volume_average(bars: Sequence[Bar], index: int, lookback: int) -> float | None:
    start = index - lookback
    if start < 0 or lookback <= 0:
        return None
    window = bars[start:index]
    if len(window) < lookback:
        return None
    return sum(bar.volume for bar in window) / lookback


def _is_qualified_entry_bar(bars: Sequence[Bar], index: int, params: MaClimbParams) -> bool:
    if not _is_yang(bars[index]):
        return False
    return _pullback_holds_ma10(bars, index, params)


def _pullback_holds_ma10(bars: Sequence[Bar], index: int, params: MaClimbParams) -> bool:
    ma10 = moving_average(bars, index, params.ma_slow)
    if ma10 is None or ma10 <= 0:
        return False
    bar = bars[index]
    tolerance = params.pullback_ma_tolerance_pct / 100.0
    return (
        bar.low <= ma10 * (1.0 + tolerance)
        and bar.close >= ma10
        and bar.low >= ma10 * (1.0 - tolerance)
    )


def _ma_fast_above_slow(bars: Sequence[Bar], index: int, params: MaClimbParams) -> bool:
    fast = moving_average(bars, index, params.ma_fast)
    slow = moving_average(bars, index, params.ma_slow)
    return fast is not None and slow is not None and fast > slow


def _is_yang(bar: Bar) -> bool:
    return bar.close > bar.open
