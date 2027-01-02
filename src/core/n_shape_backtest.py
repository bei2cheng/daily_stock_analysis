# -*- coding: utf-8 -*-
"""Walk-forward backtest for the N-shape washout rule strategy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from src.core.gap_open_strategy import Bar, bars_from_history
from src.core.n_shape_strategy import (
    STRATEGY_N_SHAPE_WASHOUT,
    NShapeParams,
    NShapeSignal,
    detect_signal_at,
    is_burst_turnover_limit_up,
)


@dataclass
class NShapeTrade:
    code: str
    strategy: str
    signal_index: int
    entry_index: int
    exit_index: int
    entry_price: float
    exit_price: float
    return_pct: float
    exit_reason: str
    reference_index: int
    divergence_index: int
    signal_date: str = ""
    entry_date: str = ""
    exit_date: str = ""


@dataclass
class NShapeBacktestResult:
    strategy: str
    trades: list[NShapeTrade] = field(default_factory=list)
    skipped_limit_up: int = 0
    skipped_no_gap_up: int = 0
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
    strategy: str = STRATEGY_N_SHAPE_WASHOUT,
    params: NShapeParams | None = None,
) -> NShapeBacktestResult:
    params = params or NShapeParams()
    bars = bars_from_history(history)
    result = NShapeBacktestResult(strategy=strategy)
    if strategy != STRATEGY_N_SHAPE_WASHOUT:
        raise ValueError(f"Unknown N-shape strategy: {strategy}")

    next_free_index = 0
    used_references: set[int] = set()
    start = params.bottom_lookback + params.quiet_days + 1
    for index in range(start, len(bars) - 1):
        if index < next_free_index:
            continue
        signal = detect_signal_at(bars, index, params, code=code)
        if signal is None or signal.reference_index in used_references:
            continue
        result.signal_count += 1
        used_references.add(signal.reference_index)
        trade, skip_reason = _simulate_trade(code, bars, signal, params)
        if trade is None:
            if skip_reason == "limit_up":
                result.skipped_limit_up += 1
            elif skip_reason == "no_gap_up":
                result.skipped_no_gap_up += 1
            else:
                result.skipped_no_bar += 1
            continue
        result.trades.append(trade)
        next_free_index = trade.exit_index + 1
    return result


def merge_results(strategy: str, parts: Sequence[NShapeBacktestResult]) -> NShapeBacktestResult:
    merged = NShapeBacktestResult(strategy=strategy)
    for part in parts:
        merged.trades.extend(part.trades)
        merged.skipped_limit_up += part.skipped_limit_up
        merged.skipped_no_gap_up += part.skipped_no_gap_up
        merged.skipped_no_bar += part.skipped_no_bar
        merged.signal_count += part.signal_count
    return merged


def _simulate_trade(
    code: str,
    bars: Sequence[Bar],
    signal: NShapeSignal,
    params: NShapeParams,
) -> tuple[NShapeTrade | None, str | None]:
    entry_index = signal.index + 1
    if entry_index >= len(bars):
        return None, "no_bar"
    entry_bar = bars[entry_index]
    prev_close = bars[signal.index].close
    if _is_limit_up_locked(code, prev_close, entry_bar):
        return None, "limit_up"
    if entry_bar.open <= prev_close:
        return None, "no_gap_up"

    entry_price = entry_bar.open
    last_index = min(len(bars) - 1, entry_index + params.hold_days - 1)
    exit_index = last_index
    exit_price = bars[last_index].close
    held_at_end = last_index - entry_index + 1
    exit_reason = "time" if held_at_end >= params.hold_days else "data_end"
    confirm_low = bars[signal.index].low
    for index in range(entry_index, last_index + 1):
        bar = bars[index]
        held_days = index - entry_index + 1
        if bar.close < confirm_low:
            exit_index = index
            exit_price = bar.close
            exit_reason = "confirm_low_break"
            break
        if is_burst_turnover_limit_up(bars, index, params, code=code):
            exit_index = index
            exit_price = bar.close
            exit_reason = "burst_limit_up"
            break
        if held_days >= params.hold_days:
            exit_index = index
            exit_price = bar.close
            exit_reason = "time"
            break

    gross = (exit_price / entry_price - 1.0) * 100.0
    net = gross - (params.cost_bps / 100.0)
    return (
        NShapeTrade(
            code=code,
            strategy=signal.strategy,
            signal_index=signal.index,
            entry_index=entry_index,
            exit_index=exit_index,
            entry_price=entry_price,
            exit_price=exit_price,
            return_pct=net,
            exit_reason=exit_reason,
            reference_index=signal.reference_index,
            divergence_index=signal.divergence_index,
            signal_date=bars[signal.index].date,
            entry_date=entry_bar.date,
            exit_date=bars[exit_index].date,
        ),
        None,
    )


def _is_limit_up_locked(code: str, prev_close: float, bar: Bar) -> bool:
    if prev_close <= 0:
        return False
    digits = "".join(ch for ch in str(code) if ch.isdigit())
    if digits.startswith(("300", "301", "688", "689")):
        limit_pct = 0.195
    elif digits.startswith(("8", "4")):
        limit_pct = 0.295
    else:
        limit_pct = 0.095
    limit_price = prev_close * (1.0 + limit_pct)
    one_word = bar.open == bar.high == bar.low == bar.close
    gap_up = bar.open > prev_close
    locked = bar.open >= limit_price and bar.low >= limit_price * 0.999
    return (one_word and gap_up) or locked
