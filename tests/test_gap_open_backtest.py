# -*- coding: utf-8 -*-
"""Offline tests for gap-up walk-forward backtest."""

from datetime import date, timedelta

import pandas as pd

from src.core.gap_open_backtest import backtest_symbol, classify_hold_trend
from src.core.gap_open_strategy import bars_from_history
from src.core.gap_open_strategy import STRATEGY_AGGRESSIVE, GapOpenParams
from src.services.gap_open_backtest_service import (
    collect_gap_trade_alerts,
    parse_gap_as_of_date,
    render_gap_backtest_report,
    render_gap_trade_alert_message,
    resolve_gap_session_date,
    run_gap_backtest,
    write_gap_backtest_summary,
)
from src.services.screening.daily import _configure_tushare_client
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


def test_backtest_skips_buy_when_next_open_is_near_gap_high() -> None:
    rows = _bottom_history()
    prev_high = rows[-1]["high"]
    gap_high = prev_high + 0.18
    rows.append(_bar(prev_high + 0.25, prev_high + 0.55, gap_high, prev_high + 0.42, 1800))
    rows.append(_bar(gap_high + 0.02, gap_high + 0.20, gap_high + 0.01, gap_high + 0.10, 1400))
    result = backtest_symbol("600000", rows, STRATEGY_AGGRESSIVE)
    assert result.trade_count == 0
    assert result.skipped_limit_up == 0
    assert result.skipped_no_bar == 0


def _aggressive_signal_rows(*, signal_volume: float, next_open: float) -> list[dict]:
    rows = _bottom_history()
    prev_high = rows[-1]["high"]
    gap_high = prev_high + 0.18
    signal_close = prev_high + 0.42
    rows.append(_bar(prev_high + 0.25, prev_high + 0.55, gap_high, signal_close, signal_volume))
    rows.append(_bar(next_open, next_open + 0.10, gap_high + 0.20, next_open + 0.04, 1400))
    rows.append(_bar(next_open + 0.02, next_open + 0.08, gap_high + 0.10, next_open + 0.03, 1300))
    return rows


def test_backtest_skips_buy_when_climax_volume_is_followed_by_gap_up() -> None:
    prev_high = _bottom_history()[-1]["high"]
    signal_close = prev_high + 0.42
    history = _aggressive_signal_rows(signal_volume=3100, next_open=signal_close * 1.01)
    result = backtest_symbol("600000", history, STRATEGY_AGGRESSIVE)
    assert result.trade_count == 0
    assert result.signal_count == 1
    assert result.skipped_limit_up == 0
    assert result.skipped_no_bar == 0


def test_backtest_keeps_climax_volume_when_next_open_does_not_gap_up() -> None:
    prev_high = _bottom_history()[-1]["high"]
    signal_close = prev_high + 0.42
    history = _aggressive_signal_rows(signal_volume=3100, next_open=signal_close)
    result = backtest_symbol("600000", history, STRATEGY_AGGRESSIVE)
    assert result.trade_count == 1
    assert result.trades[0].entry_price == signal_close


def test_backtest_keeps_gap_up_when_signal_volume_is_not_above_three_times() -> None:
    prev_high = _bottom_history()[-1]["high"]
    signal_close = prev_high + 0.42
    history = _aggressive_signal_rows(signal_volume=3000, next_open=signal_close * 1.01)
    result = backtest_symbol("600000", history, STRATEGY_AGGRESSIVE)
    assert result.trade_count == 1
    assert result.trades[0].entry_price == signal_close * 1.01


def test_backtest_skips_buy_when_next_open_chases_more_than_three_percent() -> None:
    rows = _bottom_history()
    prev_high = rows[-1]["high"]
    gap_high = prev_high + 0.18
    signal_close = prev_high + 0.42
    rows.append(_bar(prev_high + 0.25, prev_high + 0.55, gap_high, signal_close, 1800))
    chase_open = signal_close * 1.031
    rows.append(_bar(chase_open, chase_open + 0.10, gap_high + 0.20, chase_open + 0.04, 1400))
    result = backtest_symbol("600000", rows, STRATEGY_AGGRESSIVE)
    assert result.trade_count == 0
    assert result.signal_count == 1
    assert result.skipped_limit_up == 0
    assert result.skipped_no_bar == 0


def test_backtest_holds_twenty_sessions_when_gap_high_holds() -> None:
    rows = _bottom_history()
    prev_high = rows[-1]["high"]
    gap_high = prev_high + 0.18
    rows.append(_bar(prev_high + 0.25, prev_high + 0.55, gap_high, prev_high + 0.42, 1800))
    hold_close = prev_high + 0.50
    for _ in range(20):
        hold_close += 0.03
        rows.append(_bar(hold_close - 0.02, hold_close + 0.04, gap_high + 0.02, hold_close, 1400))
    bars = bars_from_history(rows)
    assert classify_hold_trend(bars, len(bars) - 1) == "up"
    result = backtest_symbol("600000", rows, STRATEGY_AGGRESSIVE)
    assert result.trade_count == 1
    trade = result.trades[0]
    assert trade.exit_reason == "time"
    assert trade.exit_index - trade.entry_index + 1 == 20
    assert trade.exit_price == hold_close


def _declining_bottom_history() -> list[dict]:
    rows = []
    price = 13.0
    for _ in range(40):
        rows.append(_bar(price, price + 0.05, price - 0.05, price, 1000))
    for _ in range(30):
        price -= 0.10
        rows.append(_bar(price + 0.02, price + 0.06, price - 0.04, price, 1000))
    return rows


def test_downtrend_exits_on_fifth_hold_day() -> None:
    rows = _declining_bottom_history()
    prev_high = rows[-1]["high"]
    gap_high = prev_high + 0.12
    rows.append(_bar(prev_high + 0.20, prev_high + 0.40, gap_high, prev_high + 0.28, 1800))
    hold_close = gap_high + 0.06
    for _ in range(5):
        rows.append(_bar(hold_close, hold_close + 0.02, gap_high + 0.02, hold_close, 1100))
        hold_close -= 0.01
    hold_close += 0.01
    bars = bars_from_history(rows)
    assert classify_hold_trend(bars, len(bars) - 1) == "down"
    result = backtest_symbol("600000", rows, STRATEGY_AGGRESSIVE)
    trade = result.trades[0]
    assert trade.exit_reason == "trend_down_time"
    assert trade.exit_index - trade.entry_index + 1 == 5
    assert trade.exit_price == hold_close


def test_downtrend_exits_when_close_gain_exceeds_five_percent() -> None:
    rows = _declining_bottom_history()
    prev_high = rows[-1]["high"]
    gap_high = prev_high + 0.10
    rows.append(_bar(prev_high + 0.16, prev_high + 0.30, gap_high, prev_high + 0.22, 1800))
    entry_open = gap_high + 0.06
    profit_close = entry_open * 1.051
    rows.append(_bar(entry_open, entry_open + 0.02, gap_high + 0.01, entry_open, 1200))
    rows.append(_bar(entry_open, profit_close + 0.01, gap_high + 0.01, profit_close, 1200))
    bars = bars_from_history(rows)
    assert classify_hold_trend(bars, len(bars) - 1) == "down"
    result = backtest_symbol("600000", rows, STRATEGY_AGGRESSIVE)
    trade = result.trades[0]
    assert trade.exit_reason == "trend_down_profit"
    assert trade.exit_price == profit_close
    assert trade.exit_index - trade.entry_index + 1 == 2


def test_unclear_trend_exits_on_tenth_hold_day() -> None:
    rows = _bottom_history()
    prev_high = rows[-1]["high"]
    gap_high = prev_high + 0.18
    rows.append(_bar(prev_high + 0.25, prev_high + 0.55, gap_high, prev_high + 0.42, 1800))
    hold_close = prev_high + 0.36
    for _ in range(10):
        rows.append(_bar(hold_close, hold_close + 0.03, gap_high + 0.02, hold_close, 1200))
        hold_close -= 0.005
    hold_close += 0.005
    bars = bars_from_history(rows)
    assert classify_hold_trend(bars, len(bars) - 1) == "unclear"
    result = backtest_symbol("600000", rows, STRATEGY_AGGRESSIVE)
    trade = result.trades[0]
    assert trade.exit_reason == "trend_unclear_time"
    assert trade.exit_index - trade.entry_index + 1 == 10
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
        names={"600000": "浦发银行"},
    )
    assert "## 分股票明细" in markdown
    assert "### 600000 浦发银行" in markdown
    assert trade.entry_date in markdown
    assert trade.exit_date in markdown
    assert f"{trade.entry_price:.2f}" in markdown
    assert f"{trade.exit_price:.2f}" in markdown
    assert "跌破缺口上沿" in markdown
    assert "交易股票数" in markdown
    assert "候选股票数" in markdown
    assert "交易占比" in markdown
    assert "信号日放量超过 3.0 倍且次日高开则放弃买入" in markdown
    assert "| gap_open_aggressive | 1 |" in markdown
    assert "| 1 | 1 | 100.00% |" in markdown


def test_gap_backtest_summary_keeps_strategy_rows_without_symbol_details(tmp_path) -> None:
    older = """# 底部跳空高开规则回测

## 规则摘要

- 相对底部回看：60 日

## 分策略结果

| 策略 | 交易次数 | 胜率 | 平均收益 | 中位收益 | 盈亏比 | 涨停买不进 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gap_open_aggressive | 10 | 20.00% | 1.00% | -1.00% | 1.10 | 0 |
| gap_shrink_pullback | 8 | 25.00% | 2.00% | -0.50% | 1.20 | 0 |

## 分股票明细

### 600000 浦发银行
"""
    newer = """# 底部跳空高开规则回测

## 规则摘要

- 相对底部回看：60 日
- 成本：双边合计 15.0 bp

## 分策略结果

| 策略 | 交易次数 | 胜率 | 平均收益 | 中位收益 | 盈亏比 | 涨停买不进 | 交易股票数 | 候选股票数 | 交易占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gap_open_aggressive | 12 | 30.00% | 3.00% | -0.80% | 1.50 | 1 | 6 | 7 | 85.71% |
| gap_shrink_pullback | 9 | 33.33% | 2.50% | -0.40% | 1.40 | 0 | 5 | 5 | 100.00% |

## 分股票明细

### 600519 贵州茅台
"""
    (tmp_path / "gap_backtest_20261227.md").write_text(older, encoding="utf-8")
    (tmp_path / "gap_backtest_20261229.md").write_text(newer, encoding="utf-8")
    (tmp_path / "gap_backtest_summary.md").write_text("stale", encoding="utf-8")
    summary_path = write_gap_backtest_summary(tmp_path)
    markdown = summary_path.read_text(encoding="utf-8")
    assert summary_path.name == "gap_backtest_summary.md"
    assert "## 分股票明细" not in markdown
    assert "### 600000" not in markdown
    assert "### 600519" not in markdown
    assert "- 成本：双边合计 15.0 bp" in markdown
    table_rows = [line for line in markdown.splitlines() if line.startswith("| 2026-")]
    assert table_rows == [
        "| 2026-12-29 | gap_shrink_pullback | 9 | 33.33% | 2.50% | -0.40% | 1.40 | 0 | 5 | 5 | 100.00% |",
        "| 2026-12-27 | gap_shrink_pullback | 8 | 25.00% | 2.00% | -0.50% | 1.20 | 0 | - | - | - |",
        "| 2026-12-29 | gap_open_aggressive | 12 | 30.00% | 3.00% | -0.80% | 1.50 | 1 | 6 | 7 | 85.71% |",
        "| 2026-12-27 | gap_open_aggressive | 10 | 20.00% | 1.00% | -1.00% | 1.10 | 0 | - | - | - |",
    ]


def test_gap_backtest_summary_keeps_deleted_day_and_refreshes_updated_day(tmp_path) -> None:
    older = """# 底部跳空高开规则回测

## 规则摘要

- 相对底部回看：60 日

## 分策略结果

| 策略 | 交易次数 | 胜率 | 平均收益 | 中位收益 | 盈亏比 | 涨停买不进 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gap_open_aggressive | 10 | 20.00% | 1.00% | -1.00% | 1.10 | 0 |
"""
    newer = """# 底部跳空高开规则回测

## 规则摘要

- 相对底部回看：60 日
- 成本：双边合计 15.0 bp

## 分策略结果

| 策略 | 交易次数 | 胜率 | 平均收益 | 中位收益 | 盈亏比 | 涨停买不进 | 交易股票数 | 候选股票数 | 交易占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gap_open_aggressive | 12 | 30.00% | 3.00% | -0.80% | 1.50 | 1 | 6 | 7 | 85.71% |
"""
    updated = newer.replace("| gap_open_aggressive | 12 | 30.00% | 3.00% | -0.80% | 1.50 | 1 | 6 | 7 | 85.71% |",
                            "| gap_open_aggressive | 15 | 40.00% | 4.00% | -0.20% | 1.80 | 0 | 8 | 8 | 100.00% |")
    (tmp_path / "gap_backtest_20261227.md").write_text(older, encoding="utf-8")
    (tmp_path / "gap_backtest_20261229.md").write_text(newer, encoding="utf-8")
    write_gap_backtest_summary(tmp_path)

    (tmp_path / "gap_backtest_20261227.md").unlink()
    write_gap_backtest_summary(tmp_path)
    kept = (tmp_path / "gap_backtest_summary.md").read_text(encoding="utf-8")
    assert "| 2026-12-27 | gap_open_aggressive | 10 | 20.00% | 1.00% | -1.00% | 1.10 | 0 | - | - | - |" in kept
    assert "| 2026-12-29 | gap_open_aggressive | 12 | 30.00% | 3.00% | -0.80% | 1.50 | 1 | 6 | 7 | 85.71% |" in kept
    assert "- 成本：双边合计 15.0 bp" in kept

    (tmp_path / "gap_backtest_20261229.md").write_text(updated, encoding="utf-8")
    write_gap_backtest_summary(tmp_path)
    refreshed = (tmp_path / "gap_backtest_summary.md").read_text(encoding="utf-8")
    assert "| 2026-12-27 | gap_open_aggressive | 10 | 20.00% | 1.00% | -1.00% | 1.10 | 0 | - | - | - |" in refreshed
    assert "| 2026-12-29 | gap_open_aggressive | 15 | 40.00% | 4.00% | -0.20% | 1.80 | 0 | 8 | 8 | 100.00% |" in refreshed
    assert "| 2026-12-29 | gap_open_aggressive | 12 |" not in refreshed


def test_compact_trade_dates_are_normalized() -> None:
    from src.core.gap_open_strategy import bars_from_history

    bars = bars_from_history(
        [{"date": "20260413", "open": 10, "high": 11, "low": 9, "close": 10.5, "volume": 1000}]
    )
    assert bars[0].date == "2026-04-13"


def _dated_aggressive_rows(*, include_next_bar: bool) -> tuple[list[dict], str]:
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
    if include_next_bar:
        rows.append(
            {
                **_bar(prev_high + 0.44, prev_high + 0.60, prev_high + 0.30, prev_high + 0.50, 1400),
                "date": (signal_day + timedelta(days=1)).isoformat(),
            }
        )
    return rows, signal_day.isoformat()


def test_latest_session_buy_alert_skips_climax_volume_gap_up() -> None:
    rows, signal_day = _dated_aggressive_rows(include_next_bar=False)
    rows[-1]["volume"] = 3100
    signal_close = rows[-1]["close"]
    next_open = signal_close * 1.01
    rows.append(
        {
            **_bar(next_open, next_open + 0.10, rows[-1]["low"] + 0.02, next_open + 0.04, 1400),
            "date": (date.fromisoformat(signal_day) + timedelta(days=1)).isoformat(),
        }
    )
    result = backtest_symbol("600000", rows, STRATEGY_AGGRESSIVE)
    alerts = collect_gap_trade_alerts(
        {"600000": rows},
        {"600000": [result]},
        [STRATEGY_AGGRESSIVE],
        GapOpenParams(),
        rows[-1]["date"],
    )
    assert result.trade_count == 0
    assert alerts == []


def test_latest_session_buy_signal_alert_includes_pending_price() -> None:
    rows, signal_day = _dated_aggressive_rows(include_next_bar=False)
    result = backtest_symbol("600000", rows, STRATEGY_AGGRESSIVE)
    alerts = collect_gap_trade_alerts(
        {"600000": rows},
        {"600000": [result]},
        [STRATEGY_AGGRESSIVE],
        GapOpenParams(),
        signal_day,
    )
    assert len(alerts) == 1
    assert alerts[0]["kind"] == "buy_signal"
    assert alerts[0]["code"] == "600000"
    assert alerts[0]["strategy"] == STRATEGY_AGGRESSIVE
    assert alerts[0]["signal_date"] == signal_day
    assert alerts[0]["buy_price_pending"] is True
    message = render_gap_trade_alert_message(alerts, signal_day)
    assert "600000" in message
    assert STRATEGY_AGGRESSIVE in message
    assert signal_day in message
    assert "待下一交易日开盘" in message


def test_latest_session_sell_alert_includes_price_return_and_reason() -> None:
    rows, signal_day = _dated_aggressive_rows(include_next_bar=True)
    prev_high = rows[-3]["high"]
    gap_high = prev_high + 0.18
    exit_day = date.fromisoformat(signal_day) + timedelta(days=2)
    rows.append(
        {
            **_bar(prev_high + 0.48, prev_high + 0.52, gap_high - 0.10, gap_high - 0.04, 1300),
            "date": exit_day.isoformat(),
        }
    )
    result = backtest_symbol("600000", rows, STRATEGY_AGGRESSIVE)
    trade = result.trades[0]
    alerts = collect_gap_trade_alerts(
        {"600000": rows},
        {"600000": [result]},
        [STRATEGY_AGGRESSIVE],
        GapOpenParams(),
        trade.exit_date,
    )
    sell_alerts = [item for item in alerts if item["kind"] == "sell"]
    assert len(sell_alerts) == 1
    message = render_gap_trade_alert_message(sell_alerts, trade.exit_date)
    assert trade.code in message
    assert trade.exit_date in message
    assert f"{trade.exit_price:.2f}" in message
    assert "跌破缺口上沿" in message
    assert f"{trade.return_pct:.2f}%" in message


def test_data_end_close_is_kept_in_backtest_but_not_alerted() -> None:
    rows, signal_day = _dated_aggressive_rows(include_next_bar=True)
    result = backtest_symbol("600000", rows, STRATEGY_AGGRESSIVE)
    trade = result.trades[0]
    assert trade.exit_reason == "data_end"
    assert trade.exit_date == (date.fromisoformat(signal_day) + timedelta(days=1)).isoformat()

    alerts = collect_gap_trade_alerts(
        {"600000": rows},
        {"600000": [result]},
        [STRATEGY_AGGRESSIVE],
        GapOpenParams(),
        trade.exit_date,
    )
    assert [item["kind"] for item in alerts] == ["buy_fill"]
    message = render_gap_trade_alert_message(alerts, trade.exit_date)
    assert "卖出" not in message
    assert "行情结束平仓" not in message


def test_gap_backtest_sends_reminder_only_when_latest_session_has_trade(tmp_path, monkeypatch) -> None:
    rows, signal_day = _dated_aggressive_rows(include_next_bar=False)
    sent: list[str] = []

    class _Notifier:
        def is_available(self) -> bool:
            return True

        def send(self, content: str, route_type: str | None = None) -> bool:
            sent.append(content)
            return True

    monkeypatch.setattr("src.services.gap_open_backtest_service.REPORT_DIR", tmp_path)
    run_gap_backtest(
        strategies=[STRATEGY_AGGRESSIVE],
        codes=["600000"],
        history_fetcher=lambda code, lookback_days=500, source="auto": rows,
        send_notification=True,
        session_date=signal_day,
        notifier=_Notifier(),
    )
    assert len(sent) == 1
    assert "600000" in sent[0]

    sent.clear()
    run_gap_backtest(
        strategies=[STRATEGY_AGGRESSIVE],
        codes=["600000"],
        history_fetcher=lambda code, lookback_days=500, source="auto": rows,
        send_notification=True,
        session_date="2020-01-02",
        notifier=_Notifier(),
    )
    assert sent == []


def test_gap_backtest_drops_bars_after_completed_session(tmp_path, monkeypatch) -> None:
    rows, signal_day = _dated_aggressive_rows(include_next_bar=True)
    completed = rows[-1]["date"]
    partial = dict(rows[-1])
    partial["date"] = "2099-01-02"
    partial["close"] = 1.0
    history = pd.DataFrame(rows + [partial])

    monkeypatch.setattr("src.services.gap_open_backtest_service.REPORT_DIR", tmp_path)
    monkeypatch.setattr(
        "src.services.gap_open_backtest_service.latest_cn_session_date",
        lambda: completed,
    )
    report = run_gap_backtest(
        strategies=[STRATEGY_AGGRESSIVE],
        codes=["600000"],
        history_fetcher=lambda code, lookback_days=500, source="auto": history,
        send_notification=False,
        session_date=signal_day,
    )
    trade = report.results[0].trades[0]
    assert trade.exit_date == completed
    assert "2099-01-02" not in report.markdown
    assert trade.exit_price != 1.0
    summary = (tmp_path / "gap_backtest_summary.md").read_text(encoding="utf-8")
    assert "## 分策略结果" in summary
    assert "## 分股票明细" not in summary
    assert "| 日期 | 策略 |" in summary


def test_gap_backtest_report_fills_missing_index_name_from_snapshot(tmp_path, monkeypatch) -> None:
    rows, signal_day = _dated_aggressive_rows(include_next_bar=False)
    snapshot = pd.DataFrame([{"code": "688825", "name": "长鑫科技", "amount": 1.0}])

    monkeypatch.setattr("src.services.gap_open_backtest_service.REPORT_DIR", tmp_path)
    monkeypatch.setattr(
        "src.services.gap_open_backtest_service.get_index_stock_name",
        lambda code: None,
    )
    monkeypatch.setattr(
        "src.services.gap_open_backtest_service.lookup_static_stock_name",
        lambda code: None,
    )
    report = run_gap_backtest(
        strategies=[STRATEGY_AGGRESSIVE],
        codes=["688825"],
        history_fetcher=lambda code, lookback_days=500, source="auto": rows,
        snapshot_fetcher=lambda: snapshot,
        send_notification=False,
        session_date=signal_day,
    )
    assert "### 688825 长鑫科技" in report.markdown


def test_gap_backtest_default_fetcher_uses_daily_history_cache(tmp_path, monkeypatch) -> None:
    rows, signal_day = _dated_aggressive_rows(include_next_bar=False)
    captured: dict[str, object] = {}

    def fake_fetch(code, lookback_days=500, source="auto", cache_dir=None, cache_ttl_seconds=None, retries=2):
        captured["code"] = code
        captured["cache_dir"] = cache_dir
        captured["cache_ttl_seconds"] = cache_ttl_seconds
        return rows

    class _Config:
        daily_history_cache_dir = tmp_path / "daily_history"
        daily_history_cache_ttl_hours = 24

        @classmethod
        def from_env(cls):
            return cls()

    monkeypatch.setattr("src.services.gap_open_backtest_service.REPORT_DIR", tmp_path)
    monkeypatch.setattr("src.services.gap_open_backtest_service.ScreeningConfig", _Config)
    monkeypatch.setattr("src.services.gap_open_backtest_service.fetch_daily_history", fake_fetch)
    monkeypatch.setattr(
        "src.services.gap_open_backtest_service.latest_cn_session_date",
        lambda: signal_day,
    )
    run_gap_backtest(
        strategies=[STRATEGY_AGGRESSIVE],
        codes=["600000"],
        send_notification=False,
        session_date=signal_day,
    )
    assert captured["code"] == "600000"
    assert captured["cache_dir"] == tmp_path / "daily_history"
    assert captured["cache_ttl_seconds"] == 24 * 3600


def test_parse_gap_as_of_date_defaults_to_current_cn_date(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.services.gap_open_backtest_service.current_cn_date",
        lambda: date(2026, 12, 31),
    )
    assert parse_gap_as_of_date(None) == date(2026, 12, 31)
    assert parse_gap_as_of_date("") == date(2026, 12, 31)
    assert parse_gap_as_of_date("2026-12-30") == date(2026, 12, 30)
    assert parse_gap_as_of_date("20261230") == date(2026, 12, 30)


def test_parse_gap_as_of_date_rejects_invalid_value() -> None:
    try:
        parse_gap_as_of_date("2026/12/30")
    except ValueError as exc:
        assert "Invalid gap backtest date" in str(exc)
    else:
        raise AssertionError("expected invalid gap date to fail")


def test_resolve_gap_session_date_uses_completed_session_for_today(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.services.gap_open_backtest_service.current_cn_date",
        lambda: date(2026, 12, 31),
    )
    monkeypatch.setattr(
        "src.services.gap_open_backtest_service.latest_cn_session_date",
        lambda: "2026-12-30",
    )
    assert resolve_gap_session_date(date(2026, 12, 31)) == "2026-12-30"


def test_resolve_gap_session_date_uses_historical_trading_day(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.services.gap_open_backtest_service.current_cn_date",
        lambda: date(2026, 12, 31),
    )
    assert resolve_gap_session_date(date(2026, 12, 30)) == "2026-12-30"
    assert resolve_gap_session_date(date(2026, 12, 27)) == "2026-12-25"


def test_resolve_gap_session_date_rejects_future_date(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.services.gap_open_backtest_service.current_cn_date",
        lambda: date(2026, 12, 31),
    )
    try:
        resolve_gap_session_date(date(2027, 1, 4))
    except ValueError as exc:
        assert "after today" in str(exc)
    else:
        raise AssertionError("expected future gap date to fail")


def test_gap_backtest_as_of_date_truncates_later_bars(tmp_path, monkeypatch) -> None:
    rows, signal_day = _dated_aggressive_rows(include_next_bar=True)
    later = dict(rows[-1])
    later["date"] = "2099-01-02"
    later["close"] = 1.0
    history = pd.DataFrame(rows + [later])
    as_of = rows[-1]["date"]

    monkeypatch.setattr("src.services.gap_open_backtest_service.REPORT_DIR", tmp_path)
    monkeypatch.setattr(
        "src.services.gap_open_backtest_service.current_cn_date",
        lambda: date(2099, 1, 3),
    )
    report = run_gap_backtest(
        strategies=[STRATEGY_AGGRESSIVE],
        codes=["600000"],
        history_fetcher=lambda code, lookback_days=500, source="auto": history,
        send_notification=False,
        as_of_date=as_of,
        session_date=signal_day,
    )
    trade = report.results[0].trades[0]
    assert report.as_of.isoformat() == as_of
    assert report.report_path.name == f"gap_backtest_{as_of.replace('-', '')}.md"
    assert trade.exit_date == as_of
    assert "2099-01-02" not in report.markdown
    assert f"- 指定日期：{as_of}" in report.markdown
    assert f"- 样本截止交易日：{as_of}" in report.markdown
    assert trade.exit_price != 1.0


def test_screening_tushare_client_uses_timeout_env(monkeypatch) -> None:
    class _Pro:
        pass

    monkeypatch.setenv("TUSHARE_TIMEOUT_SEC", "10")
    monkeypatch.setenv("TUSHARE_HTTP_URL", "https://example.test")
    pro = _Pro()
    _configure_tushare_client(pro, token="token")
    assert pro._DataApi__timeout == 10
    assert pro._DataApi__http_url == "https://example.test"
