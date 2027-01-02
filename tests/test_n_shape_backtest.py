# -*- coding: utf-8 -*-
"""Offline tests for N-shape washout walk-forward backtest."""

from datetime import date, timedelta

from src.core.n_shape_backtest import backtest_symbol
from src.core.n_shape_strategy import NShapeParams
from src.services.n_shape_backtest_service import (
    collect_n_shape_trade_alerts,
    parse_n_shape_as_of_date,
    render_n_shape_backtest_report,
    render_n_shape_trade_alert_message,
    resolve_n_shape_session_date,
    run_n_shape_backtest,
    write_n_shape_backtest_summary,
)
from tests.test_n_shape_strategy import _bar, _n_shape_setup


def _dated(rows: list[dict], start: date = date(2026, 1, 5)) -> list[dict]:
    dated = []
    current = start
    for row in rows:
        item = dict(row)
        item["date"] = current.isoformat()
        dated.append(item)
        current += timedelta(days=1)
    return dated


def test_backtest_enters_next_open_when_gap_up() -> None:
    rows = _n_shape_setup()
    signal_close = rows[-1]["close"]
    rows.append(_bar(signal_close + 0.08, signal_close + 0.16, signal_close + 0.04, signal_close + 0.10, 1500))
    rows.append(_bar(signal_close + 0.06, signal_close + 0.08, signal_close - 0.90, signal_close - 0.88, 1600))
    result = backtest_symbol("600000", rows)
    assert result.trade_count == 1
    trade = result.trades[0]
    assert trade.entry_price == signal_close + 0.08
    assert trade.exit_reason == "confirm_low_break"
    assert trade.return_pct < 0


def test_backtest_skips_when_next_open_is_not_gap_up() -> None:
    rows = _n_shape_setup()
    signal_close = rows[-1]["close"]
    rows.append(_bar(signal_close - 0.02, signal_close + 0.04, signal_close - 0.06, signal_close, 1500))
    result = backtest_symbol("600000", rows)
    assert result.trade_count == 0
    assert result.signal_count == 1
    assert result.skipped_no_gap_up == 1


def test_backtest_holds_twenty_sessions_when_structure_holds() -> None:
    rows = _n_shape_setup()
    hold_close = rows[-1]["close"] + 0.08
    rows.append(_bar(hold_close, hold_close + 0.06, hold_close - 0.02, hold_close + 0.03, 1500))
    hold_close = hold_close + 0.03
    for _ in range(19):
        hold_close += 0.03
        rows.append(_bar(hold_close - 0.02, hold_close + 0.03, hold_close - 0.03, hold_close, 1200))
    result = backtest_symbol("600000", rows)
    assert result.trade_count == 1
    trade = result.trades[0]
    assert trade.exit_reason == "time"
    assert trade.exit_index - trade.entry_index + 1 == 20
    assert trade.exit_price == hold_close


def test_backtest_exits_on_burst_turnover_limit_up() -> None:
    rows = _n_shape_setup()
    signal_close = rows[-1]["close"]
    entry_open = signal_close + 0.08
    rows.append(_bar(entry_open, entry_open + 0.10, entry_open - 0.02, entry_open + 0.04, 1500))
    prev_close = rows[-1]["close"]
    limit_close = round(prev_close * 1.10, 2)
    rows.append(_bar(prev_close + 0.04, limit_close, prev_close, limit_close, 2400))
    result = backtest_symbol("600000", rows)
    assert result.trade_count == 1
    assert result.trades[0].exit_reason == "burst_limit_up"
    assert result.trades[0].exit_price == limit_close


def test_backtest_marks_data_end_when_sample_stops_while_holding() -> None:
    rows = _n_shape_setup()
    hold_close = rows[-1]["close"] + 0.08
    rows.append(_bar(hold_close, hold_close + 0.04, hold_close - 0.02, hold_close + 0.02, 1500))
    result = backtest_symbol("600000", rows)
    assert result.trade_count == 1
    assert result.trades[0].exit_reason == "data_end"


def test_backtest_skips_one_word_limit_up_open() -> None:
    rows = _n_shape_setup()
    prev_close = rows[-1]["close"]
    limit_price = round(prev_close * 1.10, 2)
    rows.append(_bar(limit_price, limit_price, limit_price, limit_price, 800))
    result = backtest_symbol("600000", rows)
    assert result.trade_count == 0
    assert result.signal_count == 1
    assert result.skipped_limit_up == 1


def test_report_and_summary_include_strategy_row(tmp_path) -> None:
    rows = _dated(_n_shape_setup(extra_after_confirm=2))
    result = backtest_symbol("600000", rows)
    markdown = render_n_shape_backtest_report(
        ["600000"],
        [result],
        [],
        NShapeParams(),
        per_symbol={"600000": [result]},
        names={"600000": "浦发银行"},
        as_of=date(2026, 12, 30),
        session_date=rows[-1]["date"],
    )
    assert "N字破位洗盘规则回测" in markdown
    assert "| n_shape_washout |" in markdown
    report_path = tmp_path / "n_shape_backtest_20261230.md"
    report_path.write_text(markdown, encoding="utf-8")
    summary_path = write_n_shape_backtest_summary(tmp_path)
    summary = summary_path.read_text(encoding="utf-8")
    assert summary_path.name == "n_shape_backtest_summary.md"
    assert "| 2026-12-30 | n_shape_washout |" in summary
    assert "分股票明细" not in summary


def test_as_of_date_parser_and_future_date_error(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.services.n_shape_backtest_service.current_cn_date",
        lambda: date(2026, 12, 31),
    )
    assert parse_n_shape_as_of_date("20261230") == date(2026, 12, 30)
    try:
        resolve_n_shape_session_date(date(2027, 1, 1))
        raise AssertionError("future date should fail")
    except ValueError as exc:
        assert "after today" in str(exc)


def test_run_backtest_writes_report_and_skips_notify_when_disabled(tmp_path, monkeypatch) -> None:
    rows = _dated(_n_shape_setup(extra_after_confirm=1))
    monkeypatch.setattr("src.services.n_shape_backtest_service.REPORT_DIR", tmp_path)
    monkeypatch.setattr(
        "src.services.n_shape_backtest_service.current_cn_date",
        lambda: date(2026, 12, 31),
    )
    monkeypatch.setattr(
        "src.services.n_shape_backtest_service.latest_cn_session_date",
        lambda: rows[-1]["date"],
    )
    report = run_n_shape_backtest(
        codes=["600000"],
        history_fetcher=lambda code, lookback_days=500, source="auto": rows,
        send_notification=False,
        as_of_date="2026-12-31",
    )
    assert report.report_path.name == "n_shape_backtest_20261231.md"
    assert report.universe == ["600000"]
    assert (tmp_path / "n_shape_backtest_summary.md").exists()


def test_data_end_close_is_kept_in_backtest_but_not_alerted() -> None:
    rows = _dated(_n_shape_setup())
    signal_day = rows[-1]["date"]
    next_day = (date.fromisoformat(signal_day) + timedelta(days=1)).isoformat()
    hold_close = rows[-1]["close"] + 0.08
    rows.append(_bar(hold_close, hold_close + 0.04, hold_close - 0.02, hold_close + 0.02, 1500, date=next_day))
    result = backtest_symbol("600000", rows)
    trade = result.trades[0]
    assert trade.exit_reason == "data_end"
    alerts = collect_n_shape_trade_alerts(
        {"600000": rows},
        {"600000": [result]},
        NShapeParams(),
        trade.exit_date,
    )
    assert [item["kind"] for item in alerts] == ["buy_fill"]
    message = render_n_shape_trade_alert_message(alerts, trade.exit_date)
    assert "卖出" not in message
    assert "行情结束平仓" not in message
