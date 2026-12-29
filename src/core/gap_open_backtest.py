# -*- coding: utf-8 -*-
"""Walk-forward backtest for gap-up rule strategies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from src.core.gap_open_strategy import (
    GAP_STRATEGIES,
    Bar,
    GapOpenParams,
    GapSignal,
    bars_from_history,
    detect_signal_at,
    entry_open_clears_gap_high,
    entry_open_within_chase_limit,
    should_skip_climax_gap_open,
)


@dataclass
class GapTrade:
    code: str
    strategy: str
    signal_index: int
    entry_index: int
    exit_index: int
    entry_price: float
    exit_price: float
    return_pct: float
    exit_reason: str
    gap_high: float
    signal_date: str = ""
    entry_date: str = ""
    exit_date: str = ""


@dataclass
class GapBacktestResult:
    strategy: str
    trades: list[GapTrade] = field(default_factory=list)
    skipped_limit_up: int = 0
    skipped_no_bar: int = 0
    signal_count: int = 0

    @property
    def trade_count(self) -> int:
        return len(self.trades)

    @property
    def win_rate(self) -> float | None:
        if not self.trades:
            return None
        wins = sum(1 for trade in self.trades if trade.return_pct > 0)
        return wins / len(self.trades)

    @property
    def avg_return_pct(self) -> float | None:
        if not self.trades:
            return None
        return sum(trade.return_pct for trade in self.trades) / len(self.trades)

    @property
    def median_return_pct(self) -> float | None:
        if not self.trades:
            return None
        values = sorted(trade.return_pct for trade in self.trades)
        mid = len(values) // 2
        if len(values) % 2:
            return values[mid]
        return (values[mid - 1] + values[mid]) / 2.0

    @property
    def profit_factor(self) -> float | None:
        gains = sum(trade.return_pct for trade in self.trades if trade.return_pct > 0)
        losses = abs(sum(trade.return_pct for trade in self.trades if trade.return_pct < 0))
        if losses == 0:
            return None if gains == 0 else float("inf")
        return gains / losses


def backtest_symbol(
    code: str,
    history: object,
    strategy: str,
    params: GapOpenParams | None = None,
) -> GapBacktestResult:
    params = params or GapOpenParams()
    bars = bars_from_history(history)
    result = GapBacktestResult(strategy=strategy)
    if strategy not in GAP_STRATEGIES:
        raise ValueError(f"Unknown gap strategy: {strategy}")

    next_free_index = 0
    start = max(params.bottom_lookback, params.dry_volume_lookback) + 1
    for index in range(start, len(bars) - 1):
        if index < next_free_index:
            continue
        signal = detect_signal_at(bars, index, strategy, params)
        if signal is None:
            continue
        result.signal_count += 1
        trade, skip_reason = _simulate_trade(code, bars, signal, params)
        if trade is None:
            if skip_reason == "limit_up":
                result.skipped_limit_up += 1
            elif skip_reason not in {"weak_open", "chase_open", "climax_gap_open"}:
                result.skipped_no_bar += 1
            continue
        result.trades.append(trade)
        next_free_index = trade.exit_index + 1
    return result


def merge_results(strategy: str, parts: Sequence[GapBacktestResult]) -> GapBacktestResult:
    merged = GapBacktestResult(strategy=strategy)
    for part in parts:
        merged.trades.extend(part.trades)
        merged.skipped_limit_up += part.skipped_limit_up
        merged.skipped_no_bar += part.skipped_no_bar
        merged.signal_count += part.signal_count
    return merged


def _simulate_trade(
    code: str,
    bars: Sequence[Bar],
    signal: GapSignal,
    params: GapOpenParams,
) -> tuple[GapTrade | None, str | None]:
    entry_index = signal.index + 1
    if entry_index >= len(bars):
        return None, "no_bar"
    entry_bar = bars[entry_index]
    prev_close = bars[signal.index].close
    if _is_limit_up_locked(code, prev_close, entry_bar):
        return None, "limit_up"
    if not entry_open_clears_gap_high(entry_bar.open, signal.gap_high, params):
        return None, "weak_open"
    if not entry_open_within_chase_limit(entry_bar.open, prev_close, params):
        return None, "chase_open"
    if should_skip_climax_gap_open(bars, signal.index, entry_bar.open, params):
        return None, "climax_gap_open"

    entry_price = entry_bar.open
    last_index = min(len(bars) - 1, entry_index + params.hold_days - 1)
    exit_index = last_index
    exit_price = bars[last_index].close
    exit_reason = "data_end"
    for index in range(entry_index, last_index + 1):
        bar = bars[index]
        if bar.low < signal.gap_high:
            exit_index = index
            exit_price = min(bar.open, signal.gap_high) if bar.open < signal.gap_high else signal.gap_high
            exit_reason = "gap_stop"
            break
        held_days = index - entry_index + 1
        trend = classify_hold_trend(bars, index, params)
        close_gain_pct = (bar.close / entry_price - 1.0) * 100.0
        if trend == "down" and close_gain_pct > params.down_take_profit_pct:
            exit_index = index
            exit_price = bar.close
            exit_reason = "trend_down_profit"
            break
        if trend == "down" and held_days >= params.down_hold_days:
            exit_index = index
            exit_price = bar.close
            exit_reason = "trend_down_time"
            break
        if trend == "unclear" and held_days >= params.unclear_hold_days:
            exit_index = index
            exit_price = bar.close
            exit_reason = "trend_unclear_time"
            break
        if trend == "up" and held_days >= params.hold_days:
            exit_index = index
            exit_price = bar.close
            exit_reason = "time"
            break

    gross = (exit_price / entry_price - 1.0) * 100.0
    net = gross - (params.cost_bps / 100.0)
    return (
        GapTrade(
            code=code,
            strategy=signal.strategy,
            signal_index=signal.index,
            entry_index=entry_index,
            exit_index=exit_index,
            entry_price=entry_price,
            exit_price=exit_price,
            return_pct=net,
            exit_reason=exit_reason,
            gap_high=signal.gap_high,
            signal_date=bars[signal.index].date,
            entry_date=entry_bar.date,
            exit_date=bars[exit_index].date,
        ),
        None,
    )


def classify_hold_trend(
    bars: Sequence[Bar],
    index: int,
    params: GapOpenParams | None = None,
) -> str:
    """Classify the holding-day trend from close versus M20 and its 5-day slope."""
    params = params or GapOpenParams()
    current_ma = _moving_average(bars, index, params.trend_ma_period)
    previous_ma = _moving_average(bars, index - params.trend_slope_days, params.trend_ma_period)
    if current_ma is None or previous_ma is None:
        return "unclear"
    close = bars[index].close
    if close > current_ma and current_ma > previous_ma:
        return "up"
    if close < current_ma and current_ma < previous_ma:
        return "down"
    return "unclear"


def _moving_average(bars: Sequence[Bar], index: int, period: int) -> float | None:
    if period <= 0 or index < period - 1 or index >= len(bars):
        return None
    window = bars[index - period + 1 : index + 1]
    return sum(bar.close for bar in window) / period


def _is_limit_up_locked(code: str, prev_close: float, bar: Bar) -> bool:
    if prev_close <= 0:
        return False
    limit_pct = 0.195 if str(code).startswith(("300", "688")) else 0.095
    limit_price = prev_close * (1.0 + limit_pct)
    return bar.open >= limit_price and bar.low >= limit_price * 0.999
