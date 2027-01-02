# -*- coding: utf-8 -*-
"""Offline tests for bottom-fractal confirmation walk-forward backtest."""

from datetime import date, timedelta

from src.core.bottom_fractal_backtest import backtest_symbol
from src.core.bottom_fractal_strategy import BottomFractalParams
from src.services.bottom_fractal_backtest_service import (
    collect_bottom_fractal_trade_alerts,
    parse_bottom_fractal_as_of_date,
    render_bottom_fractal_backtest_report,
    render_bottom_fractal_trade_alert_message,
    resolve_bottom_fractal_session_date,
    run_bottom_fractal_backtest,
    write_bottom_fractal_backtest_summary,
)
from tests.test_bottom_fractal_strategy import _bar, _bottom_fractal_setup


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
    rows = _bottom_fractal_setup()
    signal_close = rows[-1]["close"]
    rows.append(_bar(signal_close - 0.04, signal_close + 0.06, signal_close - 0.08, signal_close + 0.02, 1500))
    rows.append(_bar(signal_close, signal_close + 0.04, 9.50, 9.52, 1600))
    result = backtest_symbol("600000", rows)
    assert result.trade_count == 1
    trade = result.trades[0]
    assert trade.entry_price == signal_close - 0.04
    assert trade.exit_reason == "fractal_low_break"
    assert trade.return_pct < 0


def test_backtest_holds_ten_sessions_when_structure_holds() -> None:
    rows = _bottom_fractal_setup()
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


def test_backtest_marks_data_end_when_sample_stops_while_holding() -> None:
    rows = _bottom_fractal_setup()
    hold_close = rows[-1]["close"] + 0.04
    rows.append(_bar(hold_close, hold_close + 0.04, hold_close - 0.02, hold_close + 0.02, 1500))
    result = backtest_symbol("600000", rows)
    assert result.trade_count == 1
    assert result.trades[0].exit_reason == "data_end"


def test_backtest_skips_one_word_limit_up_open() -> None:
    rows = _bottom_fractal_setup()
    prev_close = rows[-1]["close"]
    limit_price = round(prev_close * 1.10, 2)
    rows.append(_bar(limit_price, limit_price, limit_price, limit_price, 800))
    result = backtest_symbol("600000", rows)
    assert result.trade_count == 0
    assert result.signal_count == 1
    assert result.skipped_limit_up == 1


def test_report_and_summary_include_strategy_row(tmp_path) -> None:
    rows = _dated(_bottom_fractal_setup())
    hold_close = rows[-1]["close"] + 0.04
    rows.append(_bar(hold_close, hold_close + 0.04, hold_close - 0.02, hold_close + 0.02, 1500))
    rows[-1]["date"] = (date.fromisoformat(rows[-2]["date"]) + timedelta(days=1)).isoformat()
    result = backtest_symbol("600000", rows)
    markdown = render_bottom_fractal_backtest_report(
        ["600000"],
        [result],
        [],
        BottomFractalParams(),
        per_symbol={"600000": [result]},
        names={"600000": "浦发银行"},
        as_of=date(2026, 12, 30),
        session_date=rows[-1]["date"],
    )
    assert "跳空底分型确认规则回测" in markdown
    assert "| bottom_fractal_confirm |" in markdown
    report_path = tmp_path / "bottom_fractal_backtest_20261230.md"
    report_path.write_text(markdown, encoding="utf-8")
    summary_path = write_bottom_fractal_backtest_summary(tmp_path)
    summary = summary_path.read_text(encoding="utf-8")
    assert summary_path.name == "bottom_fractal_backtest_summary.md"
    assert "| 2026-12-30 | bottom_fractal_confirm |" in summary
    assert "分股票明细" not in summary


def test_as_of_date_parser_and_future_date_error(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.services.bottom_fractal_backtest_service.current_cn_date",
        lambda: date(2026, 12, 31),
    )
    assert parse_bottom_fractal_as_of_date("20261230") == date(2026, 12, 30)
    try:
        resolve_bottom_fractal_session_date(date(2027, 1, 1))
        raise AssertionError("future date should fail")
    except ValueError as exc:
        assert "after today" in str(exc)


def test_run_backtest_writes_report_and_skips_notify_when_disabled(tmp_path, monkeypatch) -> None:
    rows = _dated(_bottom_fractal_setup())
    hold_close = rows[-1]["close"] + 0.04
    extra = _bar(hold_close, hold_close + 0.04, hold_close - 0.02, hold_close + 0.02, 1500)
    extra["date"] = (date.fromisoformat(rows[-1]["date"]) + timedelta(days=1)).isoformat()
    rows.append(extra)
    monkeypatch.setattr("src.services.bottom_fractal_backtest_service.REPORT_DIR", tmp_path)
    monkeypatch.setattr(
        "src.services.bottom_fractal_backtest_service.current_cn_date",
        lambda: date(2026, 12, 31),
    )
    monkeypatch.setattr(
        "src.services.bottom_fractal_backtest_service.latest_cn_session_date",
        lambda: rows[-1]["date"],
    )
    report = run_bottom_fractal_backtest(
        codes=["600000"],
        history_fetcher=lambda code, lookback_days=500, source="auto": rows,
        send_notification=False,
        as_of_date="2026-12-31",
    )
    assert report.report_path.name == "bottom_fractal_backtest_20261231.md"
    assert report.universe == ["600000"]
    assert (tmp_path / "bottom_fractal_backtest_summary.md").exists()


def test_data_end_close_is_kept_in_backtest_but_not_alerted() -> None:
    rows = _dated(_bottom_fractal_setup())
    signal_day = rows[-1]["date"]
    next_day = (date.fromisoformat(signal_day) + timedelta(days=1)).isoformat()
    hold_close = rows[-1]["close"] + 0.04
    rows.append(_bar(hold_close, hold_close + 0.04, hold_close - 0.02, hold_close + 0.02, 1500, date=next_day))
    result = backtest_symbol("600000", rows)
    trade = result.trades[0]
    assert trade.exit_reason == "data_end"
    alerts = collect_bottom_fractal_trade_alerts(
        {"600000": rows},
        {"600000": [result]},
        BottomFractalParams(),
        trade.exit_date,
    )
    assert [item["kind"] for item in alerts] == ["buy_fill"]
    message = render_bottom_fractal_trade_alert_message(alerts, trade.exit_date)
    assert "卖出" not in message
    assert "行情结束平仓" not in message
