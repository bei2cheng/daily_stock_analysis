# -*- coding: utf-8 -*-
"""Offline tests for gap-up walk-forward backtest."""

from datetime import date, timedelta

from src.core.gap_open_backtest import backtest_symbol
from src.core.gap_open_strategy import STRATEGY_AGGRESSIVE, GapOpenParams
from src.services.gap_open_backtest_service import render_gap_backtest_report
from tests.test_gap_open_strategy import _bar, _bottom_history


def test_aggressive_backtest_enters_next_open_and_stops_on_gap_break() -> None:
    rows = _bottom_history()
    prev_high = rows[-1]["high"]
    gap_high = prev_high + 0.18
    rows.append(_bar(prev_high + 0.25, prev_high + 0.55, gap_high, prev_high + 0.42, 1800))
    rows.append(_bar(prev_high + 0.44, prev_high + 0.60, prev_high + 0.30, prev_high + 0.50, 1400))
    rows.append(_bar(prev_high + 0.48, prev_high + 0.52, gap_high - 0.10, gap_high - 0.04, 1300))
    result = backtest_symbol("600000", rows, STRATEGY_AGGRESSIVE)
    assert result.trade_count == 1
    trade = result.trades[0]
    assert trade.entry_price == prev_high + 0.44
    assert trade.exit_reason == "gap_stop"
    assert trade.return_pct < 0


def test_backtest_holds_twenty_sessions_when_gap_high_holds() -> None:
    rows = _bottom_history()
    prev_high = rows[-1]["high"]
    gap_high = prev_high + 0.18
    rows.append(_bar(prev_high + 0.25, prev_high + 0.55, gap_high, prev_high + 0.42, 1800))
    hold_close = prev_high + 0.50
    for _ in range(20):
        rows.append(_bar(prev_high + 0.44, prev_high + 0.60, gap_high + 0.02, hold_close, 1400))
    result = backtest_symbol("600000", rows, STRATEGY_AGGRESSIVE)
    assert result.trade_count == 1
    trade = result.trades[0]
    assert trade.exit_reason == "time"
    assert trade.exit_index - trade.entry_index + 1 == 20
    assert trade.exit_price == hold_close


def test_backtest_report_lists_each_trade_date_and_price() -> None:
    rows = _bottom_history()
    start = date(2026, 1, 5)
    for offset, row in enumerate(rows):
        row["date"] = (start + timedelta(days=offset)).isoformat()
    prev_high = rows[-1]["high"]
    gap_high = prev_high + 0.18
    signal_day = start + timedelta(days=len(rows))
    rows.append(
        {
            **_bar(prev_high + 0.25, prev_high + 0.55, gap_high, prev_high + 0.42, 1800),
            "date": signal_day.isoformat(),
        }
    )
    rows.append(
        {
            **_bar(prev_high + 0.44, prev_high + 0.60, prev_high + 0.30, prev_high + 0.50, 1400),
            "date": (signal_day + timedelta(days=1)).isoformat(),
        }
    )
    rows.append(
        {
            **_bar(prev_high + 0.48, prev_high + 0.52, gap_high - 0.10, gap_high - 0.04, 1300),
            "date": (signal_day + timedelta(days=2)).isoformat(),
        }
    )
    result = backtest_symbol("600000", rows, STRATEGY_AGGRESSIVE)
    trade = result.trades[0]
    assert trade.signal_date == signal_day.isoformat()
    assert trade.entry_date == (signal_day + timedelta(days=1)).isoformat()
    assert trade.exit_date == (signal_day + timedelta(days=2)).isoformat()

    markdown = render_gap_backtest_report(
        ["600000"],
        [result],
        [],
        GapOpenParams(),
        per_symbol={"600000": [result]},
    )
    assert "## 分股票明细" in markdown
    assert "### 600000" in markdown
    assert trade.entry_date in markdown
    assert trade.exit_date in markdown
    assert f"{trade.entry_price:.2f}" in markdown
    assert f"{trade.exit_price:.2f}" in markdown
    assert "跌破缺口上沿" in markdown


def test_compact_trade_dates_are_normalized() -> None:
    from src.core.gap_open_strategy import bars_from_history

    bars = bars_from_history(
        [{"date": "20260413", "open": 10, "high": 11, "low": 9, "close": 10.5, "volume": 1000}]
    )
    assert bars[0].date == "2026-04-13"
