# -*- coding: utf-8 -*-
"""Rule engine for bottom gap-up setups.

The four long setups share one detector so screening and walk-forward
backtests stay on the same definitions. Parameters follow the first
research defaults: 60-day relative bottom, 1.5x volume vs prior day,
3-day gap observation, dry-up at the 20-day 20th percentile, and a
high-position reverse filter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

STRATEGY_AGGRESSIVE = "gap_open_aggressive"
STRATEGY_SHRINK_PULLBACK = "gap_shrink_pullback"
STRATEGY_REFILL_BREAKOUT = "gap_refill_breakout"
STRATEGY_CONSOLIDATION_BREAKOUT = "gap_consolidation_breakout"

GAP_STRATEGIES = (
    STRATEGY_AGGRESSIVE,
    STRATEGY_SHRINK_PULLBACK,
    STRATEGY_REFILL_BREAKOUT,
    STRATEGY_CONSOLIDATION_BREAKOUT,
)

FEATURE_FLAG_BY_STRATEGY = {
    STRATEGY_AGGRESSIVE: "gap_open_aggressive",
    STRATEGY_SHRINK_PULLBACK: "gap_shrink_pullback",
    STRATEGY_REFILL_BREAKOUT: "gap_refill_breakout",
    STRATEGY_CONSOLIDATION_BREAKOUT: "gap_consolidation_breakout",
}


@dataclass(frozen=True)
class GapOpenParams:
    bottom_lookback: int = 60
    bottom_max_distance_from_low_pct: float = 25.0
    bottom_max_distance_from_high_pct: float = 8.0
    high_min_runup_from_low_pct: float = 40.0
    high_near_high_pct: float = 5.0
    volume_expand_ratio: float = 1.5
    observe_days: int = 3
    dry_volume_lookback: int = 20
    dry_volume_percentile: float = 20.0
    shrink_volume_ratio: float = 0.85
    pullback_window_days: int = 8
    refill_breakout_window_days: int = 20
    consolidation_min_days: int = 3
    consolidation_max_days: int = 10
    consolidation_range_pct: float = 8.0
    hold_days: int = 20
    unclear_hold_days: int = 10
    down_hold_days: int = 5
    down_take_profit_pct: float = 5.0
    trend_ma_period: int = 20
    trend_slope_days: int = 5
    cost_bps: float = 15.0
    min_close_above_gap_pct: float = 1.0
    min_entry_open_above_gap_pct: float = 0.5
    max_entry_open_chase_pct: float = 3.0
    max_signal_volume_expand_ratio: float = 3.0


@dataclass(frozen=True)
class Bar:
    open: float
    high: float
    low: float
    close: float
    volume: float
    date: str = ""


@dataclass(frozen=True)
class GapEvent:
    index: int
    gap_low: float
    gap_high: float
    volume: float


@dataclass(frozen=True)
class GapSignal:
    strategy: str
    index: int
    gap_index: int
    gap_low: float
    gap_high: float
    reason: str


def default_gap_features() -> dict[str, object]:
    return {
        "gap_open_aggressive": False,
        "gap_shrink_pullback": False,
        "gap_refill_breakout": False,
        "gap_consolidation_breakout": False,
        "gap_high_exit": False,
        "gap_setup": "",
        "gap_high": None,
        "gap_low": None,
    }


def bars_from_history(history: Any) -> list[Bar]:
    """Normalize a DataFrame or sequence of mappings into OHLC bars."""
    if history is None:
        return []
    rows: Iterable[Mapping[str, Any]]
    if hasattr(history, "to_dict"):
        frame = history
        rename = {
            "日期": "date",
            "开盘": "open",
            "最高": "high",
            "最低": "low",
            "收盘": "close",
            "成交量": "volume",
        }
        if hasattr(frame, "rename"):
            frame = frame.rename(columns=rename)
        rows = frame.to_dict("records")
    else:
        rows = history

    bars: list[Bar] = []
    for row in rows:
        close = _as_float(row.get("close"))
        if close is None or close <= 0:
            continue
        open_ = _as_float(row.get("open")) or close
        high = _as_float(row.get("high")) or close
        low = _as_float(row.get("low")) or close
        volume = _as_float(row.get("volume")) or 0.0
        high = max(high, open_, close, low)
        low = min(low, open_, close, high)
        bars.append(
            Bar(
                open=open_,
                high=high,
                low=low,
                close=close,
                volume=max(volume, 0.0),
                date=_as_date(row.get("date") or row.get("trade_date") or row.get("日期")),
            )
        )
    return bars


def evaluate_gap_features(
    history: Any,
    params: GapOpenParams | None = None,
) -> dict[str, object]:
    """Return latest-bar gap setup flags for screening."""
    params = params or GapOpenParams()
    bars = bars_from_history(history)
    features = default_gap_features()
    if len(bars) < max(params.bottom_lookback, params.dry_volume_lookback) + 2:
        return features

    last = len(bars) - 1
    features["gap_high_exit"] = is_high_position_gap_exit(bars, last, params)
    matched: list[str] = []
    latest_signal: GapSignal | None = None
    for strategy in GAP_STRATEGIES:
        signal = detect_signal_at(bars, last, strategy, params)
        flag = FEATURE_FLAG_BY_STRATEGY[strategy]
        features[flag] = signal is not None
        if signal is not None:
            matched.append(strategy)
            latest_signal = signal
    if latest_signal is not None:
        features["gap_setup"] = ",".join(matched)
        features["gap_high"] = round(latest_signal.gap_high, 4)
        features["gap_low"] = round(latest_signal.gap_low, 4)
    return features


def detect_signal_at(
    bars: Sequence[Bar],
    index: int,
    strategy: str,
    params: GapOpenParams | None = None,
) -> GapSignal | None:
    params = params or GapOpenParams()
    if index <= 0 or index >= len(bars):
        return None
    if is_high_position_gap_exit(bars, index, params):
        return None
    if strategy == STRATEGY_AGGRESSIVE:
        return _detect_aggressive(bars, index, params)
    if strategy == STRATEGY_SHRINK_PULLBACK:
        return _detect_shrink_pullback(bars, index, params)
    if strategy == STRATEGY_REFILL_BREAKOUT:
        return _detect_refill_breakout(bars, index, params)
    if strategy == STRATEGY_CONSOLIDATION_BREAKOUT:
        return _detect_consolidation_breakout(bars, index, params)
    raise ValueError(f"Unknown gap strategy: {strategy}")


def iter_signals(
    bars: Sequence[Bar],
    strategy: str,
    params: GapOpenParams | None = None,
) -> list[GapSignal]:
    params = params or GapOpenParams()
    start = max(params.bottom_lookback, params.dry_volume_lookback) + 1
    signals: list[GapSignal] = []
    for index in range(start, len(bars)):
        signal = detect_signal_at(bars, index, strategy, params)
        if signal is not None:
            signals.append(signal)
    return signals


def gap_event_at(bars: Sequence[Bar], index: int, params: GapOpenParams) -> GapEvent | None:
    if index <= 0 or index >= len(bars):
        return None
    prev = bars[index - 1]
    bar = bars[index]
    gap_low = prev.high
    gap_high = bar.low if _has_lower_shadow(bar) else bar.open
    if gap_high <= gap_low:
        return None
    if not _volume_expanded(bars, index, params):
        return None
    return GapEvent(index=index, gap_low=gap_low, gap_high=gap_high, volume=bar.volume)


def is_relative_bottom(bars: Sequence[Bar], index: int, params: GapOpenParams) -> bool:
    window = _window(bars, index, params.bottom_lookback)
    if len(window) < max(20, params.bottom_lookback // 2):
        return False
    low_n = min(bar.low for bar in window)
    high_n = max(bar.high for bar in window)
    close = bars[index].close
    if low_n <= 0 or high_n <= 0:
        return False
    distance_from_low = (close / low_n - 1.0) * 100.0
    distance_from_high = (1.0 - close / high_n) * 100.0
    return (
        distance_from_low <= params.bottom_max_distance_from_low_pct
        and distance_from_high >= params.bottom_max_distance_from_high_pct
    )


def is_high_position(bars: Sequence[Bar], index: int, params: GapOpenParams) -> bool:
    window = _window(bars, index, params.bottom_lookback)
    if len(window) < max(20, params.bottom_lookback // 2):
        return False
    low_n = min(bar.low for bar in window)
    high_n = max(bar.high for bar in window)
    close = bars[index].close
    if low_n <= 0 or high_n <= 0:
        return False
    runup = (close / low_n - 1.0) * 100.0
    near_high = (1.0 - close / high_n) * 100.0 <= params.high_near_high_pct
    return runup >= params.high_min_runup_from_low_pct or near_high


def is_high_position_gap_exit(
    bars: Sequence[Bar],
    index: int,
    params: GapOpenParams | None = None,
) -> bool:
    params = params or GapOpenParams()
    event = gap_event_at(bars, index, params)
    if event is None:
        return False
    return is_high_position(bars, index, params) and _has_lower_shadow(bars[index])


def _detect_aggressive(
    bars: Sequence[Bar],
    index: int,
    params: GapOpenParams,
) -> GapSignal | None:
    event = gap_event_at(bars, index, params)
    if event is None or not is_relative_bottom(bars, index, params):
        return None
    if not close_clears_gap_high(bars[index].close, event.gap_high, params):
        return None
    return GapSignal(
        strategy=STRATEGY_AGGRESSIVE,
        index=index,
        gap_index=index,
        gap_low=event.gap_low,
        gap_high=event.gap_high,
        reason="bottom_volume_gap_up",
    )


def _detect_shrink_pullback(
    bars: Sequence[Bar],
    index: int,
    params: GapOpenParams,
) -> GapSignal | None:
    event = _latest_bottom_gap(bars, index, params, max_age=params.pullback_window_days)
    if event is None:
        return None
    age = index - event.index
    if age < params.observe_days:
        return None
    if _gap_filled(bars, event, event.index + 1, index):
        return None
    bar = bars[index]
    prev = bars[index - 1]
    if bar.low <= event.gap_high:
        return None
    pulled_back = bar.close <= prev.close or bar.close <= event.gap_high * 1.03
    shrunk = bar.volume <= event.volume * params.shrink_volume_ratio and bar.volume <= prev.volume
    if not (pulled_back and shrunk):
        return None
    return GapSignal(
        strategy=STRATEGY_SHRINK_PULLBACK,
        index=index,
        gap_index=event.index,
        gap_low=event.gap_low,
        gap_high=event.gap_high,
        reason="unfilled_gap_shrink_pullback",
    )


def _detect_refill_breakout(
    bars: Sequence[Bar],
    index: int,
    params: GapOpenParams,
) -> GapSignal | None:
    event = _latest_bottom_gap(bars, index, params, max_age=params.refill_breakout_window_days)
    if event is None:
        return None
    fill_end = min(len(bars) - 1, event.index + params.observe_days)
    if fill_end <= event.index or not _gap_filled(bars, event, event.index + 1, fill_end):
        return None
    dry_index = _first_dry_stable_index(bars, event.index + 1, index - 1, params)
    if dry_index is None or index <= dry_index:
        return None
    bar = bars[index]
    if bar.close <= event.gap_high:
        return None
    if not _volume_expanded(bars, index, params):
        return None
    return GapSignal(
        strategy=STRATEGY_REFILL_BREAKOUT,
        index=index,
        gap_index=event.index,
        gap_low=event.gap_low,
        gap_high=event.gap_high,
        reason="refilled_gap_volume_breakout",
    )


def _detect_consolidation_breakout(
    bars: Sequence[Bar],
    index: int,
    params: GapOpenParams,
) -> GapSignal | None:
    event = _latest_bottom_gap(
        bars,
        index,
        params,
        max_age=params.consolidation_max_days + params.observe_days,
    )
    if event is None:
        return None
    start = event.index + 1
    end = index - 1
    days = end - start + 1
    if days < params.consolidation_min_days:
        return None
    window = bars[start : end + 1]
    if any(bar.low <= event.gap_high for bar in window):
        return None
    high_n = max(bar.high for bar in window)
    low_n = min(bar.low for bar in window)
    if low_n <= 0:
        return None
    range_pct = (high_n / low_n - 1.0) * 100.0
    if range_pct > params.consolidation_range_pct:
        return None
    bar = bars[index]
    yang_break = bar.close > bar.open and bar.close > high_n
    volume_break = bar.close > high_n and _volume_expanded(bars, index, params)
    if not (yang_break or volume_break):
        return None
    return GapSignal(
        strategy=STRATEGY_CONSOLIDATION_BREAKOUT,
        index=index,
        gap_index=event.index,
        gap_low=event.gap_low,
        gap_high=event.gap_high,
        reason="gap_consolidation_breakout",
    )


def _latest_bottom_gap(
    bars: Sequence[Bar],
    index: int,
    params: GapOpenParams,
    *,
    max_age: int,
) -> GapEvent | None:
    earliest = max(1, index - max_age)
    for gap_index in range(index - 1, earliest - 1, -1):
        event = gap_event_at(bars, gap_index, params)
        if event is None:
            continue
        if is_relative_bottom(bars, gap_index, params) and not is_high_position(bars, gap_index, params):
            return event
    return None


def _gap_filled(bars: Sequence[Bar], event: GapEvent, start: int, end: int) -> bool:
    if start > end:
        return False
    return any(bars[i].low <= event.gap_high for i in range(start, end + 1))


def _first_dry_stable_index(
    bars: Sequence[Bar],
    start: int,
    end: int,
    params: GapOpenParams,
) -> int | None:
    for index in range(start, end + 1):
        if not _is_dry_volume(bars, index, params):
            continue
        if index > start:
            prev_change = abs(bars[index].close / bars[index - 1].close - 1.0) * 100.0
            if prev_change > 3.0:
                continue
        return index
    return None


def _is_dry_volume(bars: Sequence[Bar], index: int, params: GapOpenParams) -> bool:
    window = _window(bars, index, params.dry_volume_lookback)
    volumes = sorted(bar.volume for bar in window if bar.volume > 0)
    if len(volumes) < 5:
        return False
    rank = max(0, min(len(volumes) - 1, int(round((params.dry_volume_percentile / 100.0) * (len(volumes) - 1)))))
    return bars[index].volume <= volumes[rank]


def close_clears_gap_high(close: float, gap_high: float, params: GapOpenParams) -> bool:
    """Return whether the signal close sits clearly above the gap high."""
    if gap_high <= 0:
        return False
    return close >= gap_high * (1.0 + params.min_close_above_gap_pct / 100.0)


def entry_open_clears_gap_high(open_price: float, gap_high: float, params: GapOpenParams) -> bool:
    """Return whether the next open is still far enough above the gap high to buy."""
    if gap_high <= 0:
        return False
    return open_price >= gap_high * (1.0 + params.min_entry_open_above_gap_pct / 100.0)


def entry_open_within_chase_limit(open_price: float, signal_close: float, params: GapOpenParams) -> bool:
    """Return whether the next open has not chased more than the allowed gap-up."""
    if signal_close <= 0:
        return False
    chase_pct = (open_price / signal_close - 1.0) * 100.0
    return chase_pct <= params.max_entry_open_chase_pct


def signal_volume_exceeds_climax(bars: Sequence[Bar], index: int, params: GapOpenParams) -> bool:
    """Return whether the signal-day volume is more than the climax multiple of the prior day."""
    if index <= 0 or index >= len(bars):
        return False
    prev_volume = bars[index - 1].volume
    if prev_volume <= 0:
        return False
    return bars[index].volume > prev_volume * params.max_signal_volume_expand_ratio


def entry_open_gaps_up(open_price: float, signal_close: float) -> bool:
    """Return whether the next session opens above the signal-day close."""
    return signal_close > 0 and open_price > signal_close


def should_skip_climax_gap_open(
    bars: Sequence[Bar],
    signal_index: int,
    open_price: float,
    params: GapOpenParams,
) -> bool:
    """Skip the buy when a climax-volume signal is followed by a gap-up open."""
    if signal_index < 0 or signal_index >= len(bars):
        return False
    return signal_volume_exceeds_climax(bars, signal_index, params) and entry_open_gaps_up(
        open_price,
        bars[signal_index].close,
    )


def _volume_expanded(bars: Sequence[Bar], index: int, params: GapOpenParams) -> bool:
    prev_volume = bars[index - 1].volume
    if prev_volume <= 0:
        return bars[index].volume > 0
    return bars[index].volume >= prev_volume * params.volume_expand_ratio


def _has_lower_shadow(bar: Bar) -> bool:
    return bar.low < min(bar.open, bar.close)


def _window(bars: Sequence[Bar], index: int, lookback: int) -> Sequence[Bar]:
    start = max(0, index - lookback + 1)
    return bars[start : index + 1]


def _as_date(value: Any) -> str:
    if value is None:
        return ""
    if hasattr(value, "strftime"):
        try:
            return value.strftime("%Y-%m-%d")
        except (TypeError, ValueError, OverflowError):
            pass
    text = str(value).strip()
    if not text or text.lower() in {"nat", "nan", "none"}:
        return ""
    digits = text.replace("-", "").replace("/", "")[:8]
    if len(digits) == 8 and digits.isdigit():
        return f"{digits[:4]}-{digits[4:6]}-{digits[6:8]}"
    return text[:10]


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return number
