# -*- coding: utf-8 -*-
"""Load A-share daily bars and render gap-up rule backtest reports."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import logging
from pathlib import Path
from typing import Callable, Iterable, Sequence

from src.core.gap_open_backtest import GapBacktestResult, GapTrade, backtest_symbol, merge_results
from src.core.gap_open_strategy import GAP_STRATEGIES, GapOpenParams, bars_from_history, detect_signal_at
from src.core.trading_calendar import build_market_phase_context
from src.services.screening.config import Config as ScreeningConfig
from src.services.screening.daily import fetch_daily_history
from src.services.screening.snapshot import fetch_snapshot_with_fallback

logger = logging.getLogger(__name__)

DEFAULT_UNIVERSE_SIZE = 80
DEFAULT_LOOKBACK_DAYS = 500
REPORT_DIR = Path("reports")


@dataclass
class GapBacktestReport:
    as_of: date
    universe: list[str]
    results: list[GapBacktestResult]
    failed_codes: list[str]
    report_path: Path
    markdown: str


def run_gap_backtest(
    *,
    strategies: Sequence[str] | None = None,
    codes: Sequence[str] | None = None,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    universe_size: int = DEFAULT_UNIVERSE_SIZE,
    history_fetcher: Callable[..., object] | None = None,
    snapshot_fetcher: Callable[..., object] | None = None,
    send_notification: bool = True,
    session_date: str | None = None,
    notifier: object | None = None,
) -> GapBacktestReport:
    params = GapOpenParams()
    selected = _normalize_strategies(strategies)
    universe = _resolve_universe(codes, universe_size, snapshot_fetcher)
    fetch_history = history_fetcher or fetch_daily_history

    per_strategy: dict[str, list[GapBacktestResult]] = {name: [] for name in selected}
    per_symbol: dict[str, list[GapBacktestResult]] = {}
    histories: dict[str, object] = {}
    failed: list[str] = []
    for code in universe:
        try:
            history = fetch_history(code, lookback_days=lookback_days, source="auto")
        except Exception as exc:
            logger.warning("Gap backtest history fetch failed for %s: %s", code, exc)
            failed.append(code)
            continue
        if history is None or getattr(history, "empty", False):
            failed.append(code)
            continue
        histories[code] = history
        symbol_results = []
        for strategy in selected:
            symbol_result = backtest_symbol(code, history, strategy, params)
            per_strategy[strategy].append(symbol_result)
            symbol_results.append(symbol_result)
        per_symbol[code] = symbol_results

    results = [merge_results(strategy, per_strategy[strategy]) for strategy in selected]
    markdown = render_gap_backtest_report(universe, results, failed, params, per_symbol=per_symbol)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    as_of = date.today()
    report_path = REPORT_DIR / f"gap_backtest_{as_of:%Y%m%d}.md"
    report_path.write_text(markdown, encoding="utf-8")
    logger.info(
        "Gap backtest completed: strategies=%s universe=%s failed=%s report=%s",
        ",".join(selected),
        len(universe),
        len(failed),
        report_path,
    )
    alert_session = session_date or latest_cn_session_date()
    alerts = collect_gap_trade_alerts(histories, per_symbol, selected, params, alert_session)
    _notify_gap_trade_alerts(alerts, alert_session, send_notification, notifier)
    return GapBacktestReport(
        as_of=as_of,
        universe=list(universe),
        results=results,
        failed_codes=failed,
        report_path=report_path,
        markdown=markdown,
    )


def render_gap_backtest_report(
    universe: Sequence[str],
    results: Sequence[GapBacktestResult],
    failed_codes: Sequence[str],
    params: GapOpenParams,
    per_symbol: dict[str, Sequence[GapBacktestResult]] | None = None,
) -> str:
    lines = [
        "# 底部跳空高开规则回测",
        "",
        "本报告按历史日 K 重放 4 个跳空策略，信号日收盘确认，下一交易日开盘买入。",
        "结果仅用于研究，不构成投资建议。",
        "",
        "## 规则摘要",
        "",
        f"- 相对底部回看：{params.bottom_lookback} 日",
        f"- 放量倍数：当日量 / 前一日量 >= {params.volume_expand_ratio}",
        f"- 缺口观察：{params.observe_days} 日",
        f"- 地量：近 {params.dry_volume_lookback} 日成交量 {params.dry_volume_percentile:.0f}% 分位",
        f"- 趋势向上最长持有：{params.hold_days} 日",
        f"- 趋势不明：持有满 {params.unclear_hold_days} 日后，若当日仍不明则卖出；此前转为向上可继续持有",
        f"- 趋势向下：收盘相对买入价涨超 {params.down_take_profit_pct:.0f}% 或持有满 {params.down_hold_days} 日卖出",
        f"- 趋势标准：收盘价与 M{params.trend_ma_period} 及该均线 {params.trend_slope_days} 日方向",
        f"- 止损：最低价跌破缺口上沿，不受趋势和持有天数限制",
        f"- 成本：双边合计 {params.cost_bps:.1f} bp",
        f"- 样本股票数：{len(universe)}",
        "",
        "## 分策略结果",
        "",
        "| 策略 | 交易次数 | 胜率 | 平均收益 | 中位收益 | 盈亏比 | 涨停买不进 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        lines.append(
            "| {strategy} | {count} | {win} | {avg} | {median} | {pf} | {skip} |".format(
                strategy=result.strategy,
                count=result.trade_count,
                win=_pct(result.win_rate, scale=100.0),
                avg=_pct(result.avg_return_pct),
                median=_pct(result.median_return_pct),
                pf=_num(result.profit_factor),
                skip=result.skipped_limit_up,
            )
        )
    lines.extend(_render_symbol_sections(universe, results, failed_codes, per_symbol))
    if failed_codes:
        lines.extend(["", "## 取数失败", "", ", ".join(failed_codes[:30])])
        if len(failed_codes) > 30:
            lines.append(f"... 另有 {len(failed_codes) - 30} 只")
    lines.extend(["", f"股票池：{', '.join(universe[:40])}"])
    if len(universe) > 40:
        lines.append(f"... 另有 {len(universe) - 40} 只")
    lines.append("")
    return "\n".join(lines)


def latest_cn_session_date() -> str:
    """Return the latest completed A-share session date."""
    context = build_market_phase_context(market="cn")
    return context.effective_daily_bar_date.isoformat()


def collect_gap_trade_alerts(
    histories: dict[str, object],
    per_symbol: dict[str, Sequence[GapBacktestResult]],
    strategies: Sequence[str],
    params: GapOpenParams,
    session_date: str,
) -> list[dict[str, object]]:
    """Collect buy and sell reminders for one A-share session."""
    alerts: list[dict[str, object]] = []
    for code, history in histories.items():
        bars = bars_from_history(history)
        session_index = next((index for index, bar in enumerate(bars) if bar.date == session_date), None)
        symbol_results = {
            result.strategy: result
            for result in per_symbol.get(code, [])
        }
        for strategy in strategies:
            result = symbol_results.get(strategy)
            trades = list(result.trades) if result is not None else []
            for trade in trades:
                if trade.entry_date == session_date:
                    alerts.append(_buy_alert(trade, filled=True))
                if trade.exit_date == session_date and trade.exit_reason != "data_end":
                    alerts.append(_sell_alert(trade))
            if session_index is None or _position_covers(trades, session_date):
                continue
            signal = detect_signal_at(bars, session_index, strategy, params)
            if signal is None:
                continue
            next_bar = bars[session_index + 1] if session_index + 1 < len(bars) else None
            alerts.append(
                {
                    "kind": "buy_signal",
                    "code": code,
                    "strategy": strategy,
                    "signal_date": session_date,
                    "buy_price": None if next_bar is None else next_bar.open,
                    "buy_price_pending": next_bar is None,
                }
            )
    return alerts


def render_gap_trade_alert_message(alerts: Sequence[dict[str, object]], session_date: str) -> str:
    lines = [
        f"底部跳空买卖提醒（交易日 {session_date}）",
        "",
    ]
    buys = [item for item in alerts if item.get("kind") in {"buy_signal", "buy_fill"}]
    sells = [item for item in alerts if item.get("kind") == "sell"]
    if buys:
        lines.append("买入")
        for item in buys:
            price = "待下一交易日开盘" if item.get("buy_price_pending") else _price(float(item["buy_price"]))
            lines.append(
                "- {code} 策略 {strategy} 信号日 {signal_date} 买入价 {price}".format(
                    code=item["code"],
                    strategy=item["strategy"],
                    signal_date=item["signal_date"],
                    price=price,
                )
            )
        lines.append("")
    if sells:
        lines.append("卖出")
        for item in sells:
            lines.append(
                "- {code} 策略 {strategy} 卖出日 {exit_date} 卖出价 {price} 收益 {ret} 原因 {reason}".format(
                    code=item["code"],
                    strategy=item["strategy"],
                    exit_date=item["exit_date"],
                    price=_price(float(item["exit_price"])),
                    ret=_pct(float(item["return_pct"])),
                    reason=_EXIT_REASON_LABELS.get(str(item["exit_reason"]), str(item["exit_reason"])),
                )
            )
    return "\n".join(lines).strip() + "\n"


def _notify_gap_trade_alerts(
    alerts: Sequence[dict[str, object]],
    session_date: str,
    send_notification: bool,
    notifier: object | None,
) -> None:
    if not alerts:
        logger.info("Gap backtest has no buy or sell reminder for %s", session_date)
        return
    message = render_gap_trade_alert_message(alerts, session_date)
    if not send_notification:
        logger.info("Gap backtest reminders skipped because notification is disabled")
        return
    try:
        if notifier is None:
            from src.notification import NotificationService

            notifier = NotificationService()
        if not notifier.is_available():
            logger.info("No notification channel configured; gap reminders not sent")
            return
        if not notifier.send(message, route_type="alert"):
            logger.warning("Gap backtest reminder send failed")
    except Exception as exc:
        logger.warning("Gap backtest reminder send error: %s", exc)


def _buy_alert(trade: GapTrade, *, filled: bool) -> dict[str, object]:
    return {
        "kind": "buy_fill" if filled else "buy_signal",
        "code": trade.code,
        "strategy": trade.strategy,
        "signal_date": trade.signal_date,
        "buy_price": trade.entry_price,
        "buy_price_pending": False,
    }


def _sell_alert(trade: GapTrade) -> dict[str, object]:
    return {
        "kind": "sell",
        "code": trade.code,
        "strategy": trade.strategy,
        "exit_date": trade.exit_date,
        "exit_price": trade.exit_price,
        "return_pct": trade.return_pct,
        "exit_reason": trade.exit_reason,
    }


def _position_covers(trades: Sequence[GapTrade], session_date: str) -> bool:
    for trade in trades:
        if trade.entry_date and trade.exit_date and trade.entry_date <= session_date <= trade.exit_date:
            return True
    return False


def _normalize_strategies(strategies: Sequence[str] | None) -> list[str]:
    if not strategies or strategies == ["all"] or "all" in strategies:
        return list(GAP_STRATEGIES)
    unknown = [name for name in strategies if name not in GAP_STRATEGIES]
    if unknown:
        raise ValueError(f"Unknown gap strategy: {', '.join(unknown)}")
    return list(strategies)


def _resolve_universe(
    codes: Sequence[str] | None,
    universe_size: int,
    snapshot_fetcher: Callable[..., object] | None,
) -> list[str]:
    if codes:
        cleaned = []
        for code in codes:
            text = str(code).strip()
            if text:
                cleaned.append(text.zfill(6) if text.isdigit() else text)
        if not cleaned:
            raise ValueError("No valid stock codes provided for gap backtest")
        return cleaned

    if snapshot_fetcher is None:
        screening_config = ScreeningConfig.from_env()
        snapshot = fetch_snapshot_with_fallback(
            screening_config.snapshot_source_priority,
            fallback_snapshot_path=screening_config.fallback_snapshot_path,
            fallback_max_age_hours=screening_config.snapshot_fallback_max_age_hours,
            cache_ttl_seconds=screening_config.snapshot_cache_ttl_seconds,
        )
    else:
        snapshot = snapshot_fetcher()
    if snapshot is None or getattr(snapshot, "empty", True):
        raise RuntimeError("Unable to build gap backtest universe from market snapshot")
    frame = snapshot.copy()
    amount_col = "amount" if "amount" in frame.columns else None
    code_col = "code" if "code" in frame.columns else None
    if not amount_col or not code_col:
        raise RuntimeError("Snapshot is missing code/amount columns")
    if "name" in frame.columns:
        frame = frame[~frame["name"].astype(str).str.contains(r"ST|退", na=False)]
    frame = frame.sort_values(amount_col, ascending=False)
    universe = []
    for raw in frame[code_col].astype(str).tolist():
        code = raw.zfill(6) if raw.isdigit() else raw
        if code not in universe:
            universe.append(code)
        if len(universe) >= max(1, universe_size):
            break
    return universe


_EXIT_REASON_LABELS = {
    "gap_stop": "跌破缺口上沿",
    "time": "趋势向上持有到期",
    "data_end": "行情结束平仓",
    "trend_down_profit": "趋势向下且收盘涨超5%",
    "trend_down_time": "趋势向下且持有已满5日",
    "trend_unclear_time": "趋势不明且持有已满10日",
}


def _render_symbol_sections(
    universe: Sequence[str],
    results: Sequence[GapBacktestResult],
    failed_codes: Sequence[str],
    per_symbol: dict[str, Sequence[GapBacktestResult]] | None,
) -> list[str]:
    lines = ["", "## 分股票明细", ""]
    failed = set(failed_codes)
    grouped = per_symbol or _group_results_by_symbol(results)
    for code in universe:
        lines.append(f"### {code}")
        lines.append("")
        if code in failed:
            lines.append("取数失败，未回测。")
            lines.append("")
            continue
        symbol_results = list(grouped.get(code) or [])
        if not symbol_results:
            lines.append("无成交。")
            lines.append("")
            continue
        for result in symbol_results:
            lines.append(
                "策略 `{strategy}`：交易 {count} 笔，胜率 {win}，平均收益 {avg}，涨停买不进 {skip} 次。".format(
                    strategy=result.strategy,
                    count=result.trade_count,
                    win=_pct(result.win_rate, scale=100.0),
                    avg=_pct(result.avg_return_pct),
                    skip=result.skipped_limit_up,
                )
            )
            lines.append("")
            if not result.trades:
                lines.append("无成交。")
                lines.append("")
                continue
            lines.extend(
                [
                    "| 信号日 | 买入日 | 买入价 | 卖出日 | 卖出价 | 持有交易日 | 收益 | 卖出原因 |",
                    "| --- | --- | ---: | --- | ---: | ---: | ---: | --- |",
                ]
            )
            for trade in result.trades:
                lines.append(
                    "| {signal} | {entry_date} | {entry_price} | {exit_date} | {exit_price} | {held} | {ret} | {reason} |".format(
                        signal=_date_text(trade.signal_date),
                        entry_date=_date_text(trade.entry_date),
                        entry_price=_price(trade.entry_price),
                        exit_date=_date_text(trade.exit_date),
                        exit_price=_price(trade.exit_price),
                        held=trade.exit_index - trade.entry_index + 1,
                        ret=_pct(trade.return_pct),
                        reason=_EXIT_REASON_LABELS.get(trade.exit_reason, trade.exit_reason),
                    )
                )
            lines.append("")
    return lines


def _group_results_by_symbol(
    results: Sequence[GapBacktestResult],
) -> dict[str, list[GapBacktestResult]]:
    grouped: dict[str, list[GapBacktestResult]] = {}
    for result in results:
        by_code: dict[str, GapBacktestResult] = {}
        for trade in result.trades:
            bucket = by_code.setdefault(trade.code, GapBacktestResult(strategy=result.strategy))
            bucket.trades.append(trade)
        for code, bucket in by_code.items():
            grouped.setdefault(code, []).append(bucket)
    return grouped


def _date_text(value: str) -> str:
    return value or "-"


def _price(value: float) -> str:
    return f"{value:.2f}"


def _pct(value: float | None, scale: float = 1.0) -> str:
    if value is None:
        return "-"
    return f"{value * scale:.2f}%"


def _num(value: float | None) -> str:
    if value is None:
        return "-"
    if value == float("inf"):
        return "inf"
    return f"{value:.2f}"
