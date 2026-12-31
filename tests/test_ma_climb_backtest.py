# -*- coding: utf-8 -*-
"""Offline tests for MA climb walk-forward backtest."""

from datetime import date, timedelta

from src.core.gap_open_strategy import bars_from_history
from src.core.ma_climb_backtest import backtest_symbol
from src.core.ma_climb_strategy import moving_average
from src.services.ma_climb_backtest_service import (
    collect_ma_climb_trade_alerts,
    parse_ma_climb_as_of_date,
    render_ma_climb_backtest_report,
    render_ma_climb_trade_alert_message,
    resolve_ma_climb_session_date,
    run_ma_climb_backtest,
    write_ma_climb_backtest_summary,
)
from src.core.ma_climb_strategy import MaClimbParams
from tests.test_ma_climb_strategy import _bar, _climb_setup


def _dated(rows: list[dict], start: date = date(2026, 1, 5)) -> list[dict]:
    dated = []
    current = start
    for row in rows:
        item = dict(row)
        item["date"] = current.isoformat()
        dated.append(item)
        current += timedelta(days=1)
    return dated


def test_backtest_enters_next_open_and_exits_on_yin_ma10_break() -> None:
    rows = _climb_setup()
    signal_close = rows[-1]["close"]
    rows.append(_bar(signal_close + 0.02, signal_close + 0.08, signal_close, signal_close + 0.04, 1200))
    bars = bars_from_history(rows)
    probe = bars + bars_from_history([_bar(signal_close, signal_close + 0.02, signal_close - 0.20, signal_close - 0.18, 1300)])
    ma10 = moving_average(probe, len(probe) - 1, 10)
    assert ma10 is not None
    rows.append(_bar(signal_close + 0.03, signal_close + 0.04, ma10 - 0.08, ma10 - 0.05, 1300))
    result = backtest_symbol("600000", rows)
    assert result.trade_count == 1
    trade = result.trades[0]
    assert trade.entry_price == signal_close + 0.02
    assert trade.exit_reason == "ma10_yin_break"
    assert trade.return_pct < 0


def test_backtest_holds_twenty_sessions_when_ma10_holds() -> None:
    rows = _climb_setup()
    hold_close = rows[-1]["close"] + 0.04
    for _ in range(20):
        hold_close += 0.03
        rows.append(_bar(hold_close - 0.02, hold_close + 0.03, hold_close - 0.03, hold_close, 1200))
    result = backtest_symbol("600000", rows)
    assert result.trade_count == 1
    trade = result.trades[0]
    assert trade.exit_reason == "time"
    assert trade.exit_index - trade.entry_index + 1 == 20
    assert trade.exit_price == hold_close


def test_backtest_marks_data_end_when_sample_stops_while_holding() -> None:
    rows = _climb_setup()
    hold_close = rows[-1]["close"] + 0.03
    rows.append(_bar(hold_close, hold_close + 0.03, hold_close - 0.02, hold_close + 0.01, 1200))
    result = backtest_symbol("600000", rows)
    assert result.trade_count == 1
    assert result.trades[0].exit_reason == "data_end"


def test_backtest_skips_one_word_limit_up_open() -> None:
    rows = _climb_setup()
    prev_close = rows[-1]["close"]
    limit_price = round(prev_close * 1.10, 2)
    rows.append(_bar(limit_price, limit_price, limit_price, limit_price, 800))
    result = backtest_symbol("600000", rows)
    assert result.trade_count == 0
    assert result.signal_count == 1
    assert result.skipped_limit_up == 1


def test_backtest_does_not_overlap_positions_on_same_symbol() -> None:
    rows = _climb_setup()
    hold_close = rows[-1]["close"] + 0.04
    for _ in range(20):
        hold_close += 0.03
        rows.append(_bar(hold_close - 0.02, hold_close + 0.03, hold_close - 0.03, hold_close, 1200))
    result = backtest_symbol("600000", rows)
    assert result.trade_count == 1
    assert result.trades[0].exit_index >= result.trades[0].entry_index


def test_report_and_summary_include_strategy_row(tmp_path) -> None:
    rows = _dated(_climb_setup(extra_after_entry=2))
    result = backtest_symbol("600000", rows)
    markdown = render_ma_climb_backtest_report(
        ["600000"],
        [result],
        [],
        MaClimbParams(),
        per_symbol={"600000": [result]},
        names={"600000": "浦发银行"},
        as_of=date(2026, 12, 30),
        session_date=rows[-1]["date"],
    )
    assert "均线爬山回踩规则回测" in markdown
    assert "| ma_climb_pullback |" in markdown
    report_path = tmp_path / "ma_climb_backtest_20261230.md"
    report_path.write_text(markdown, encoding="utf-8")
    summary_path = write_ma_climb_backtest_summary(tmp_path)
    summary = summary_path.read_text(encoding="utf-8")
    assert summary_path.name == "ma_climb_backtest_summary.md"
    assert "| 2026-12-30 | ma_climb_pullback |" in summary
    assert "分股票明细" not in summary


def test_as_of_date_parser_and_future_date_error(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.services.ma_climb_backtest_service.current_cn_date",
        lambda: date(2026, 12, 31),
    )
    assert parse_ma_climb_as_of_date("20261230") == date(2026, 12, 30)
    try:
        resolve_ma_climb_session_date(date(2027, 1, 1))
        raise AssertionError("future date should fail")
    except ValueError as exc:
        assert "after today" in str(exc)


def test_run_backtest_writes_report_and_skips_notify_when_disabled(tmp_path, monkeypatch) -> None:
    rows = _dated(_climb_setup(extra_after_entry=1))
    monkeypatch.setattr("src.services.ma_climb_backtest_service.REPORT_DIR", tmp_path)
    monkeypatch.setattr(
        "src.services.ma_climb_backtest_service.current_cn_date",
        lambda: date(2026, 12, 31),
    )
    monkeypatch.setattr(
        "src.services.ma_climb_backtest_service.latest_cn_session_date",
        lambda: rows[-1]["date"],
    )
    report = run_ma_climb_backtest(
        codes=["600000"],
        history_fetcher=lambda code, lookback_days=500, source="auto": rows,
        send_notification=False,
        as_of_date="2026-12-31",
    )
    assert report.report_path.name == "ma_climb_backtest_20261231.md"
    assert report.universe == ["600000"]
    assert (tmp_path / "ma_climb_backtest_summary.md").exists()


def test_data_end_close_is_kept_in_backtest_but_not_alerted() -> None:
    rows = _dated(_climb_setup())
    signal_day = rows[-1]["date"]
    next_day = (date.fromisoformat(signal_day) + timedelta(days=1)).isoformat()
    hold_close = rows[-1]["close"] + 0.03
    rows.append(_bar(hold_close, hold_close + 0.03, hold_close - 0.02, hold_close + 0.01, 1200, date=next_day))
    result = backtest_symbol("600000", rows)
    trade = result.trades[0]
    assert trade.exit_reason == "data_end"
    alerts = collect_ma_climb_trade_alerts(
        {"600000": rows},
        {"600000": [result]},
        MaClimbParams(),
        trade.exit_date,
    )
    assert [item["kind"] for item in alerts] == ["buy_fill"]
    message = render_ma_climb_trade_alert_message(alerts, trade.exit_date)
    assert "卖出" not in message
    assert "行情结束平仓" not in message
