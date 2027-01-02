# -*- coding: utf-8 -*-
"""Offline tests for harami confirmation walk-forward backtest."""

from datetime import date, timedelta

from src.core.harami_backtest import backtest_symbol
from src.core.harami_strategy import HaramiParams
from src.services.harami_backtest_service import (
    collect_harami_trade_alerts,
    parse_harami_as_of_date,
    render_harami_backtest_report,
    render_harami_trade_alert_message,
    resolve_harami_session_date,
    run_harami_backtest,
    write_harami_backtest_summary,
)
from tests.test_harami_strategy import _bar, _harami_setup


def _dated(rows: list[dict], start: date = date(2026, 1, 5)) -> list[dict]:
    dated = []
    current = start
    for row in rows:
        item = dict(row)
        item["date"] = current.isoformat()
        dated.append(item)
        current += timedelta(days=1)
    return dated


def test_backtest_enters_next_open() -> None:
    rows = _harami_setup()
    signal_close = rows[-1]["close"]
    rows.append(_bar(signal_close - 0.04, signal_close + 0.06, signal_close - 0.08, signal_close + 0.02, 1500))
    rows.append(_bar(signal_close, signal_close + 0.04, 9.80, 9.82, 1600))
    result = backtest_symbol("600000", rows)
    assert result.trade_count == 1
    trade = result.trades[0]
    assert trade.entry_price == signal_close - 0.04
    assert trade.exit_reason == "pattern_low_break"
    assert trade.return_pct < 0


def test_backtest_holds_ten_sessions_when_structure_holds() -> None:
    rows = _harami_setup()
    hold_close = rows[-1]["close"] + 0.04
    for _ in range(10):
        hold_close += 0.03
        rows.append(_bar(hold_close - 0.02, hold_close + 0.03, hold_close - 0.03, hold_close, 1200))
    result = backtest_symbol("600000", rows)
    assert result.trade_count == 1
    trade = result.trades[0]
    assert trade.exit_reason == "time"
    assert trade.exit_index - trade.entry_index + 1 == 10
    assert trade.exit_price == hold_close


def test_backtest_exits_when_holding_harami_gaps_down() -> None:
    rows = _harami_setup()
    rows.append(_bar(10.52, 10.70, 10.48, 10.66, 1400))
    rows.append(_bar(10.50, 10.90, 10.46, 10.86, 1800))
    rows.append(_bar(10.70, 10.82, 10.62, 10.76, 1100))
    rows.append(_bar(10.60, 10.68, 10.50, 10.58, 1300))
    result = backtest_symbol("600000", rows)
    assert result.trade_count == 1
    trade = result.trades[0]
    assert trade.exit_reason == "harami_gap_down"
    assert trade.exit_price == 10.60


def test_backtest_marks_data_end_when_sample_stops_while_holding() -> None:
    rows = _harami_setup()
    hold_close = rows[-1]["close"] + 0.04
    rows.append(_bar(hold_close, hold_close + 0.04, hold_close - 0.02, hold_close + 0.02, 1500))
    result = backtest_symbol("600000", rows)
    assert result.trade_count == 1
    assert result.trades[0].exit_reason == "data_end"


def test_backtest_skips_one_word_limit_up_open() -> None:
    rows = _harami_setup()
    prev_close = rows[-1]["close"]
    limit_price = round(prev_close * 1.10, 2)
    rows.append(_bar(limit_price, limit_price, limit_price, limit_price, 800))
    result = backtest_symbol("600000", rows)
    assert result.trade_count == 0
    assert result.signal_count == 1
    assert result.skipped_limit_up == 1


def test_report_and_summary_include_strategy_row(tmp_path) -> None:
    rows = _dated(_harami_setup())
    hold_close = rows[-1]["close"] + 0.04
    rows.append(_bar(hold_close, hold_close + 0.04, hold_close - 0.02, hold_close + 0.02, 1500))
    rows[-1]["date"] = (date.fromisoformat(rows[-2]["date"]) + timedelta(days=1)).isoformat()
    result = backtest_symbol("600000", rows)
    markdown = render_harami_backtest_report(
        ["600000"],
        [result],
        [],
        HaramiParams(),
        per_symbol={"600000": [result]},
        names={"600000": "浦发银行"},
        as_of=date(2026, 12, 30),
        session_date=rows[-1]["date"],
    )
    assert "孕线确认规则回测" in markdown
    assert "| harami_confirm |" in markdown
    report_path = tmp_path / "harami_backtest_20261230.md"
    report_path.write_text(markdown, encoding="utf-8")
    summary_path = write_harami_backtest_summary(tmp_path)
    summary = summary_path.read_text(encoding="utf-8")
    assert summary_path.name == "harami_backtest_summary.md"
    assert "| 2026-12-30 | harami_confirm |" in summary
    assert "分股票明细" not in summary


def test_as_of_date_parser_and_future_date_error(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.services.harami_backtest_service.current_cn_date",
        lambda: date(2026, 12, 31),
    )
    assert parse_harami_as_of_date("20261230") == date(2026, 12, 30)
    try:
        resolve_harami_session_date(date(2027, 1, 1))
        raise AssertionError("future date should fail")
    except ValueError as exc:
        assert "after today" in str(exc)


def test_run_backtest_writes_report_and_skips_notify_when_disabled(tmp_path, monkeypatch) -> None:
    rows = _dated(_harami_setup())
    hold_close = rows[-1]["close"] + 0.04
    extra = _bar(hold_close, hold_close + 0.04, hold_close - 0.02, hold_close + 0.02, 1500)
    extra["date"] = (date.fromisoformat(rows[-1]["date"]) + timedelta(days=1)).isoformat()
    rows.append(extra)
    monkeypatch.setattr("src.services.harami_backtest_service.REPORT_DIR", tmp_path)
    monkeypatch.setattr(
        "src.services.harami_backtest_service.current_cn_date",
        lambda: date(2026, 12, 31),
    )
    monkeypatch.setattr(
        "src.services.harami_backtest_service.latest_cn_session_date",
        lambda: rows[-1]["date"],
    )
    report = run_harami_backtest(
        codes=["600000"],
        history_fetcher=lambda code, lookback_days=500, source="auto": rows,
        send_notification=False,
        as_of_date="2026-12-31",
    )
    assert report.report_path.name == "harami_backtest_20261231.md"
    assert report.universe == ["600000"]
    assert (tmp_path / "harami_backtest_summary.md").exists()


def test_data_end_close_is_kept_in_backtest_but_not_alerted() -> None:
    rows = _dated(_harami_setup())
    signal_day = rows[-1]["date"]
    next_day = (date.fromisoformat(signal_day) + timedelta(days=1)).isoformat()
    hold_close = rows[-1]["close"] + 0.04
    rows.append(_bar(hold_close, hold_close + 0.04, hold_close - 0.02, hold_close + 0.02, 1500, date=next_day))
    result = backtest_symbol("600000", rows)
    trade = result.trades[0]
    assert trade.exit_reason == "data_end"
    alerts = collect_harami_trade_alerts(
        {"600000": rows},
        {"600000": [result]},
        HaramiParams(),
        trade.exit_date,
    )
    assert [item["kind"] for item in alerts] == ["buy_fill"]
    message = render_harami_trade_alert_message(alerts, trade.exit_date)
    assert "买入" in message
    assert "卖出" not in message
