# -*- coding: utf-8 -*-
"""Load A-share daily bars and render gap-up rule backtest reports."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime
import logging
from pathlib import Path
import re
from typing import Callable, Mapping, Sequence

from src.core.gap_open_backtest import GapBacktestResult, GapTrade, backtest_symbol, merge_results
from src.core.gap_open_strategy import (
    GAP_STRATEGIES,
    GapOpenParams,
    bars_from_history,
    detect_signal_at,
    entry_open_clears_gap_high,
    entry_open_within_chase_limit,
    should_skip_climax_gap_open,
)
from src.core.trading_calendar import (
    build_market_phase_context,
    get_effective_trading_date,
    get_market_now,
)
from src.data.stock_index_loader import get_index_stock_name
from src.data.stock_mapping import lookup_static_stock_name
from src.services.screening.config import Config as ScreeningConfig
from src.services.screening.daily import _truncate_daily_history_to_date, fetch_daily_history
from src.services.screening.snapshot import fetch_snapshot_with_fallback

logger = logging.getLogger(__name__)

DEFAULT_UNIVERSE_SIZE = 80
DEFAULT_LOOKBACK_DAYS = 500
DEFAULT_HISTORY_WORKERS = 4
REPORT_DIR = Path("reports")
DAILY_REPORT_RE = re.compile(r"^gap_backtest_(\d{8})\.md$")
SUMMARY_REPORT_NAME = "gap_backtest_summary.md"
_SUMMARY_COLUMNS = (
    "日期",
    "策略",
    "交易次数",
    "胜率",
    "平均收益",
    "中位收益",
    "盈亏比",
    "涨停买不进",
    "交易股票数",
    "候选股票数",
    "交易占比",
)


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
    as_of_date: str | date | None = None,
    notifier: object | None = None,
) -> GapBacktestReport:
    params = GapOpenParams()
    selected = _normalize_strategies(strategies)
    universe = _resolve_universe(codes, universe_size, snapshot_fetcher)
    as_of = parse_gap_as_of_date(as_of_date)
    completed_session = resolve_gap_session_date(as_of)
    fetch_history = history_fetcher or _build_default_history_fetcher()
    logger.info(
        "Gap backtest universe ready: size=%s strategies=%s as_of=%s session=%s",
        len(universe),
        ",".join(selected),
        as_of.isoformat(),
        completed_session,
    )

    per_strategy: dict[str, list[GapBacktestResult]] = {name: [] for name in selected}
    per_symbol: dict[str, list[GapBacktestResult]] = {}
    histories: dict[str, object] = {}
    failed: list[str] = []
    loaded = _load_universe_histories(
        universe,
        fetch_history=fetch_history,
        lookback_days=lookback_days,
        completed_session=completed_session,
    )
    for code in universe:
        history = loaded.get(code)
        if history is None:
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
    names = _resolve_stock_names(universe, snapshot_fetcher)
    markdown = render_gap_backtest_report(
        universe,
        results,
        failed,
        params,
        per_symbol=per_symbol,
        names=names,
        as_of=as_of,
        session_date=completed_session,
    )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / f"gap_backtest_{as_of:%Y%m%d}.md"
    report_path.write_text(markdown, encoding="utf-8")
    summary_path = write_gap_backtest_summary(REPORT_DIR)
    logger.info(
        "Gap backtest completed: strategies=%s universe=%s failed=%s report=%s summary=%s",
        ",".join(selected),
        len(universe),
        len(failed),
        report_path,
        summary_path,
    )
    alert_session = session_date or completed_session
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
    names: Mapping[str, str] | None = None,
    as_of: date | None = None,
    session_date: str | None = None,
) -> str:
    lines = [
        "# 底部跳空高开规则回测",
        "",
        "本报告按历史日 K 重放 4 个跳空策略，信号日收盘确认，下一交易日开盘买入。",
        "结果仅用于研究，不构成投资建议。",
        "",
        "## 规则摘要",
        "",
    ]
    if as_of is not None:
        lines.append(f"- 指定日期：{as_of.isoformat()}")
    if session_date:
        lines.append(f"- 样本截止交易日：{session_date}")
    lines.extend(
        [
            f"- 相对底部回看：{params.bottom_lookback} 日",
            f"- 放量倍数：当日量 / 前一日量 >= {params.volume_expand_ratio}",
            f"- 缺口观察：{params.observe_days} 日",
            f"- 地量：近 {params.dry_volume_lookback} 日成交量 {params.dry_volume_percentile:.0f}% 分位",
            f"- 趋势向上最长持有：{params.hold_days} 日",
            f"- 趋势不明：持有满 {params.unclear_hold_days} 日后，若当日仍不明则卖出；此前转为向上可继续持有",
            f"- 趋势向下：收盘相对买入价涨超 {params.down_take_profit_pct:.0f}% 或持有满 {params.down_hold_days} 日卖出",
            f"- 趋势标准：收盘价与 M{params.trend_ma_period} 及该均线 {params.trend_slope_days} 日方向",
            f"- 买入过滤：底部跳空当日要求信号日收盘高于缺口上沿至少 {params.min_close_above_gap_pct:.1f}%；次日开盘高于缺口上沿不足 {params.min_entry_open_above_gap_pct:.1f}% 则放弃买入；次日开盘相对信号日收盘涨超 {params.max_entry_open_chase_pct:.1f}% 则放弃买入；信号日放量超过 {params.max_signal_volume_expand_ratio:.1f} 倍且次日高开则放弃买入",
            f"- 止损：最低价跌破缺口上沿，不受趋势和持有天数限制",
            f"- 成本：双边合计 {params.cost_bps:.1f} bp",
            f"- 样本股票数：{len(universe)}",
            "",
            "## 分策略结果",
            "",
            "| 策略 | 交易次数 | 胜率 | 平均收益 | 中位收益 | 盈亏比 | 涨停买不进 | 交易股票数 | 候选股票数 | 交易占比 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    failed = set(failed_codes)
    loaded_universe = [code for code in universe if code not in failed]
    grouped = per_symbol or _group_results_by_symbol(results)
    for result in results:
        traded_stocks, candidate_stocks = _strategy_stock_coverage(result.strategy, loaded_universe, grouped)
        lines.append(
            "| {strategy} | {count} | {win} | {avg} | {median} | {pf} | {skip} | {traded} | {candidates} | {ratio} |".format(
                strategy=result.strategy,
                count=result.trade_count,
                win=_pct(result.win_rate, scale=100.0),
                avg=_pct(result.avg_return_pct),
                median=_pct(result.median_return_pct),
                pf=_num(result.profit_factor),
                skip=result.skipped_limit_up,
                traded=traded_stocks,
                candidates=candidate_stocks,
                ratio=_pct((traded_stocks / candidate_stocks) if candidate_stocks else None, scale=100.0),
            )
        )
    lines.extend(_render_symbol_sections(universe, results, failed_codes, per_symbol, names))
    if failed_codes:
        lines.extend(["", "## 取数失败", "", ", ".join(failed_codes[:30])])
        if len(failed_codes) > 30:
            lines.append(f"... 另有 {len(failed_codes) - 30} 只")
    lines.extend(["", f"股票池：{', '.join(universe[:40])}"])
    if len(universe) > 40:
        lines.append(f"... 另有 {len(universe) - 40} 只")
    lines.append("")
    return "\n".join(lines)


def write_gap_backtest_summary(report_dir: Path | None = None) -> Path:
    """Rebuild the latest strategy summary from daily gap backtest reports."""
    directory = report_dir or REPORT_DIR
    directory.mkdir(parents=True, exist_ok=True)
    summary_path = directory / SUMMARY_REPORT_NAME
    existing_rows, existing_rules = _read_existing_summary(summary_path)
    daily_rows, daily_rules, daily_dates = _collect_daily_strategy_rows(directory)
    rows = _merge_summary_rows(existing_rows, daily_rows, daily_dates)
    latest_rules = _select_summary_rules(existing_rows, existing_rules, daily_rules, daily_dates)
    rows.sort(key=lambda item: (item["策略"], item["日期"]), reverse=True)
    lines = [
        "# 底部跳空高开回测汇总",
        "",
        "本报告汇总各日最新分策略结果。对应日报存在或更新时，覆盖该日汇总行；日报删除后，已写入的该日结果继续保留。",
        "同一天多次回测时，只保留当日最后一次日报。结果仅用于研究，不构成投资建议。",
        "",
    ]
    if latest_rules:
        lines.extend(["## 规则摘要", "", *latest_rules, ""])
    lines.extend(
        [
            "## 分策略结果",
            "",
            "| " + " | ".join(_SUMMARY_COLUMNS) + " |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    if rows:
        for row in rows:
            lines.append("| " + " | ".join(row[column] for column in _SUMMARY_COLUMNS) + " |")
    else:
        lines.append("| " + " | ".join("-" for _ in _SUMMARY_COLUMNS) + " |")
    lines.append("")
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Gap backtest summary updated: rows=%s report=%s", len(rows), summary_path)
    return summary_path


def _read_existing_summary(summary_path: Path) -> tuple[list[dict[str, str]], list[str]]:
    if not summary_path.exists():
        return [], []
    try:
        text = summary_path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning("Gap backtest summary unreadable: path=%s error=%s", summary_path, exc)
        return [], []
    return _parse_strategy_result_rows(text), _parse_rule_summary(text)


def _merge_summary_rows(
    existing_rows: Sequence[dict[str, str]],
    daily_rows: Sequence[dict[str, str]],
    daily_dates: set[str],
) -> list[dict[str, str]]:
    merged = {
        (row["日期"], row["策略"]): row
        for row in existing_rows
        if row.get("日期") not in daily_dates
    }
    for row in daily_rows:
        merged[(row["日期"], row["策略"])] = row
    return list(merged.values())


def _select_summary_rules(
    existing_rows: Sequence[dict[str, str]],
    existing_rules: Sequence[str],
    daily_rules: Sequence[str],
    daily_dates: set[str],
) -> list[str]:
    existing_latest = max((row["日期"] for row in existing_rows), default="")
    daily_latest = max(daily_dates, default="")
    if daily_rules and daily_latest >= existing_latest:
        return list(daily_rules)
    if existing_rules:
        return list(existing_rules)
    return list(daily_rules)


def _collect_daily_strategy_rows(report_dir: Path) -> tuple[list[dict[str, str]], list[str], set[str]]:
    rows: list[dict[str, str]] = []
    latest_rules: list[str] = []
    latest_date = ""
    daily_dates: set[str] = set()
    for path in sorted(report_dir.glob("gap_backtest_*.md")):
        matched = DAILY_REPORT_RE.match(path.name)
        if matched is None:
            continue
        try:
            report_date = datetime.strptime(matched.group(1), "%Y%m%d").date().isoformat()
            text = path.read_text(encoding="utf-8")
        except (OSError, ValueError) as exc:
            logger.warning("Gap backtest daily report unreadable: path=%s error=%s", path, exc)
            continue
        parsed_rows = _parse_strategy_result_rows(text, report_date)
        if not parsed_rows:
            logger.warning("Gap backtest daily report missing strategy table: path=%s", path)
            continue
        rows.extend(parsed_rows)
        daily_dates.add(report_date)
        if report_date >= latest_date:
            latest_date = report_date
            latest_rules = _parse_rule_summary(text)
    return rows, latest_rules, daily_dates


def _parse_rule_summary(markdown: str) -> list[str]:
    lines = markdown.splitlines()
    collecting = False
    rules: list[str] = []
    for line in lines:
        if line.strip() == "## 规则摘要":
            collecting = True
            continue
        if collecting and line.startswith("## "):
            break
        if collecting and line.startswith("- "):
            rules.append(line)
    return rules


def _parse_strategy_result_rows(markdown: str, report_date: str = "") -> list[dict[str, str]]:
    lines = markdown.splitlines()
    header: list[str] | None = None
    rows: list[dict[str, str]] = []
    in_section = False
    for line in lines:
        stripped = line.strip()
        if stripped == "## 分策略结果":
            in_section = True
            continue
        if in_section and stripped.startswith("## "):
            break
        if not in_section or not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if not cells or all(set(cell) <= {"-", ":"} for cell in cells):
            continue
        if header is None:
            header = cells
            continue
        if len(cells) != len(header):
            continue
        mapped = dict(zip(header, cells))
        strategy = mapped.get("策略", "").strip()
        row_date = mapped.get("日期", "").strip() or report_date
        if not strategy or strategy == "-" or not row_date or row_date == "-":
            continue
        row = {column: "-" for column in _SUMMARY_COLUMNS}
        row["日期"] = row_date
        for column in _SUMMARY_COLUMNS:
            if column == "日期":
                continue
            value = mapped.get(column)
            if value:
                row[column] = value
        rows.append(row)
    return rows


def latest_cn_session_date() -> str:
    """Return the latest completed A-share session date."""
    context = build_market_phase_context(market="cn")
    return context.effective_daily_bar_date.isoformat()


def current_cn_date() -> date:
    """Return today's date in the A-share market timezone."""
    return get_market_now("cn").date()


def parse_gap_as_of_date(value: str | date | None) -> date:
    """Parse a gap backtest as-of date. Empty values default to the current CN date."""
    if value is None:
        return current_cn_date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return current_cn_date()
    for fmt in ("%Y-%m-%d", "%Y%m%d"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Invalid gap backtest date: {value}. Use YYYY-MM-DD or YYYYMMDD.")


def resolve_gap_session_date(as_of: date) -> str:
    """Return the latest completed A-share session on or before ``as_of``."""
    today = current_cn_date()
    if as_of > today:
        raise ValueError(f"Gap backtest date {as_of.isoformat()} is after today {today.isoformat()}")
    if as_of == today:
        return latest_cn_session_date()
    close_time = datetime(as_of.year, as_of.month, as_of.day, 16, 0)
    return get_effective_trading_date("cn", current_time=close_time).isoformat()


def _build_default_history_fetcher() -> Callable[..., object]:
    screening_config = ScreeningConfig.from_env()
    cache_ttl_hours = screening_config.daily_history_cache_ttl_hours
    cache_dir = screening_config.daily_history_cache_dir
    cache_ttl_seconds = cache_ttl_hours * 3600 if cache_ttl_hours > 0 else 0

    def _fetch(code: str, *, lookback_days: int, source: str = "auto") -> object:
        return fetch_daily_history(
            code,
            lookback_days=lookback_days,
            source=source,
            cache_dir=cache_dir,
            cache_ttl_seconds=cache_ttl_seconds,
        )

    return _fetch


def _load_universe_histories(
    universe: Sequence[str],
    *,
    fetch_history: Callable[..., object],
    lookback_days: int,
    completed_session: str,
) -> dict[str, object]:
    loaded: dict[str, object] = {}
    total = len(universe)
    workers = 1 if total <= 1 else min(DEFAULT_HISTORY_WORKERS, total)

    def _fetch_one(code: str) -> tuple[str, object | None]:
        try:
            history = fetch_history(code, lookback_days=lookback_days, source="auto")
        except Exception as exc:
            logger.warning("Gap backtest history fetch failed for %s: %s", code, exc)
            return code, None
        history = _trim_history_to_completed_session(history, completed_session)
        if _history_is_empty(history):
            return code, None
        return code, history

    done = 0
    if workers == 1:
        for code in universe:
            fetched_code, history = _fetch_one(code)
            done += 1
            logger.info("Gap backtest history progress: done=%s/%s code=%s", done, total, fetched_code)
            if history is not None:
                loaded[fetched_code] = history
        return loaded

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_fetch_one, code) for code in universe]
        for future in as_completed(futures):
            code, history = future.result()
            done += 1
            logger.info("Gap backtest history progress: done=%s/%s code=%s", done, total, code)
            if history is not None:
                loaded[code] = history
    return loaded


def _trim_history_to_completed_session(history: object, completed_session: str) -> object:
    """Drop bars after the last completed session so intraday partial bars stay out."""
    if history is None or not completed_session:
        return history
    max_bar_date = date.fromisoformat(completed_session)
    if hasattr(history, "columns"):
        return _truncate_daily_history_to_date(history, max_bar_date=max_bar_date)
    if isinstance(history, list):
        trimmed = []
        for row in history:
            if not isinstance(row, dict):
                trimmed.append(row)
                continue
            raw = str(row.get("date") or row.get("trade_date") or row.get("日期") or "").strip()
            digits = raw.replace("-", "").replace("/", "")[:8]
            if len(digits) == 8 and digits.isdigit():
                bar_date = f"{digits[:4]}-{digits[4:6]}-{digits[6:8]}"
                if bar_date > completed_session:
                    continue
            trimmed.append(row)
        return trimmed
    return history


def _history_is_empty(history: object) -> bool:
    if history is None:
        return True
    if getattr(history, "empty", False):
        return True
    if isinstance(history, list) and not history:
        return True
    return False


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
            if next_bar is not None and not entry_open_clears_gap_high(next_bar.open, signal.gap_high, params):
                continue
            if next_bar is not None and not entry_open_within_chase_limit(
                next_bar.open,
                bars[session_index].close,
                params,
            ):
                continue
            if next_bar is not None and should_skip_climax_gap_open(
                bars,
                session_index,
                next_bar.open,
                params,
            ):
                continue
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


def _resolve_stock_names(
    universe: Sequence[str],
    snapshot_fetcher: Callable[..., object] | None = None,
) -> dict[str, str]:
    names: dict[str, str] = {}
    missing: list[str] = []
    for code in universe:
        name = str(get_index_stock_name(code) or lookup_static_stock_name(code) or "").strip()
        if name and name != code:
            names[code] = name
        else:
            missing.append(code)
    if missing:
        names.update(_snapshot_stock_names(missing, snapshot_fetcher))
    return names


def _snapshot_stock_names(
    codes: Sequence[str],
    snapshot_fetcher: Callable[..., object] | None,
) -> dict[str, str]:
    try:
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
    except Exception as exc:
        logger.warning("Gap backtest stock name snapshot failed: %s", exc)
        return {}
    if snapshot is None or getattr(snapshot, "empty", True):
        return {}
    if "code" not in snapshot.columns or "name" not in snapshot.columns:
        return {}
    wanted = {str(code).zfill(6) if str(code).isdigit() else str(code) for code in codes}
    names: dict[str, str] = {}
    for raw_code, raw_name in zip(snapshot["code"].astype(str), snapshot["name"].astype(str)):
        code = raw_code.zfill(6) if raw_code.isdigit() else raw_code
        name = str(raw_name or "").strip()
        if code in wanted and name and name != code:
            names[code] = name
    return names


def _symbol_heading(code: str, names: Mapping[str, str] | None) -> str:
    name = ""
    if names:
        name = str(names.get(code) or "").strip()
    if not name:
        name = str(get_index_stock_name(code) or lookup_static_stock_name(code) or "").strip()
    if name and name != code:
        return f"### {code} {name}"
    return f"### {code}"


def _render_symbol_sections(
    universe: Sequence[str],
    results: Sequence[GapBacktestResult],
    failed_codes: Sequence[str],
    per_symbol: dict[str, Sequence[GapBacktestResult]] | None,
    names: Mapping[str, str] | None = None,
) -> list[str]:
    lines = ["", "## 分股票明细", ""]
    failed = set(failed_codes)
    grouped = per_symbol or _group_results_by_symbol(results)
    for code in universe:
        lines.append(_symbol_heading(code, names))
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


def _strategy_stock_coverage(
    strategy: str,
    universe: Sequence[str],
    grouped: dict[str, Sequence[GapBacktestResult]],
) -> tuple[int, int]:
    traded = 0
    candidates = 0
    for code in universe:
        symbol_results = grouped.get(code) or []
        matched = next((item for item in symbol_results if item.strategy == strategy), None)
        if matched is None:
            continue
        if matched.signal_count > 0 or matched.trade_count > 0 or matched.skipped_limit_up > 0:
            candidates += 1
        if matched.trade_count > 0:
            traded += 1
    return traded, candidates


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
