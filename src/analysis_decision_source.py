# -*- coding: utf-8 -*-
"""Decision-source helpers for stock analysis.

``llm`` keeps the current LLM/Agent conclusion.
``technical_override`` lets the LLM write the report, then replaces the
tradable decision fields with the deterministic technical result.
``technical_only`` skips LLM generation and builds the report from technicals.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from src.analyzer import AnalysisResult
from src.report_language import (
    localize_confidence_level,
    localize_operation_advice,
    localize_trend_prediction,
    normalize_report_language,
)
from src.stock_analyzer import (
    StockTrendAnalyzer,
    TrendAnalysisResult,
    is_trend_result_populated,
)

logger = logging.getLogger(__name__)

ANALYSIS_DECISION_SOURCE_LLM = "llm"
ANALYSIS_DECISION_SOURCE_TECHNICAL_OVERRIDE = "technical_override"
ANALYSIS_DECISION_SOURCE_TECHNICAL_ONLY = "technical_only"
ANALYSIS_DECISION_SOURCES = (
    ANALYSIS_DECISION_SOURCE_LLM,
    ANALYSIS_DECISION_SOURCE_TECHNICAL_OVERRIDE,
    ANALYSIS_DECISION_SOURCE_TECHNICAL_ONLY,
)

_SIGNAL_TO_DECISION = {
    "strong_buy": "buy",
    "buy": "buy",
    "hold": "hold",
    "wait": "hold",
    "sell": "sell",
    "strong_sell": "sell",
}

_SIGNAL_TYPE = {
    "buy": {
        "zh": "🟢买入信号",
        "en": "🟢 Buy signal",
        "ko": "🟢 매수 신호",
    },
    "hold": {
        "zh": "🟡持有观望",
        "en": "🟡 Hold / watch",
        "ko": "🟡 보유/관망",
    },
    "sell": {
        "zh": "🔴卖出信号",
        "en": "🔴 Sell signal",
        "ko": "🔴 매도 신호",
    },
}


def normalize_analysis_decision_source(value: Any) -> str:
    """Return a supported decision source, defaulting invalid values to ``llm``."""
    raw = str(value or "").strip().lower()
    if not raw:
        return ANALYSIS_DECISION_SOURCE_LLM
    if raw in ANALYSIS_DECISION_SOURCES:
        return raw
    logger.warning(
        "ANALYSIS_DECISION_SOURCE=%r is invalid; falling back to %s",
        value,
        ANALYSIS_DECISION_SOURCE_LLM,
    )
    return ANALYSIS_DECISION_SOURCE_LLM


def uses_technical_decision(source: Any) -> bool:
    return normalize_analysis_decision_source(source) in {
        ANALYSIS_DECISION_SOURCE_TECHNICAL_OVERRIDE,
        ANALYSIS_DECISION_SOURCE_TECHNICAL_ONLY,
    }


def is_technical_only(source: Any) -> bool:
    return normalize_analysis_decision_source(source) == ANALYSIS_DECISION_SOURCE_TECHNICAL_ONLY


def _trend_signal_name(trend_result: Any) -> str:
    buy_signal = getattr(trend_result, "buy_signal", None)
    return str(getattr(buy_signal, "name", "") or "").strip().lower()


def _trend_signal_label(trend_result: Any, report_language: str) -> str:
    buy_signal = getattr(trend_result, "buy_signal", None)
    value = getattr(buy_signal, "value", None) or str(buy_signal or "").strip()
    if not value:
        return localize_operation_advice("观望", report_language)
    return localize_operation_advice(value, report_language)


def _trend_status_label(trend_result: Any, report_language: str) -> str:
    trend_status = getattr(trend_result, "trend_status", None)
    value = getattr(trend_status, "value", None) or str(trend_status or "").strip()
    if not value:
        return localize_trend_prediction("震荡", report_language)
    return localize_trend_prediction(value, report_language)


def _numeric_score(trend_result: Any) -> int:
    try:
        score = int(getattr(trend_result, "signal_score", 0) or 0)
    except (TypeError, ValueError):
        score = 0
    if score <= 0:
        return 50
    return max(0, min(score, 100))


def _first_level(levels: Any) -> Optional[float]:
    if not isinstance(levels, (list, tuple)) or not levels:
        return None
    try:
        value = float(levels[0])
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _positive_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _mark_decision_source(result: AnalysisResult, source: str) -> None:
    marker = f"decision:{source}"
    current = str(getattr(result, "data_sources", "") or "")
    if marker in current:
        return
    result.data_sources = f"{current},{marker}" if current else marker


def _ensure_dashboard(result: AnalysisResult) -> dict:
    dashboard = result.dashboard if isinstance(result.dashboard, dict) else {}
    result.dashboard = dashboard
    return dashboard


def _sync_dashboard_decision(
    result: AnalysisResult,
    trend_result: Optional[TrendAnalysisResult],
    report_language: str,
) -> None:
    dashboard = _ensure_dashboard(result)
    language = normalize_report_language(report_language)
    decision_type = result.decision_type if result.decision_type in {"buy", "hold", "sell"} else "hold"

    core = dashboard.get("core_conclusion")
    if not isinstance(core, dict):
        core = {}
        dashboard["core_conclusion"] = core
    signal_type = _SIGNAL_TYPE.get(decision_type, _SIGNAL_TYPE["hold"]).get(
        language if language in {"zh", "en", "ko"} else "zh"
    )
    core["signal_type"] = signal_type
    if not str(core.get("one_sentence") or "").strip():
        core["one_sentence"] = result.analysis_summary or result.operation_advice

    battle = dashboard.get("battle_plan")
    if not isinstance(battle, dict):
        battle = {}
        dashboard["battle_plan"] = battle
    sniper = battle.get("sniper_points")
    if not isinstance(sniper, dict):
        sniper = {}
        battle["sniper_points"] = sniper

    if trend_result is None:
        return

    ma5 = _positive_float(getattr(trend_result, "ma5", None))
    ma10 = _positive_float(getattr(trend_result, "ma10", None))
    support = _first_level(getattr(trend_result, "support_levels", None)) or _positive_float(
        getattr(trend_result, "ma20", None)
    )
    resistance = _first_level(getattr(trend_result, "resistance_levels", None))

    if sniper.get("ideal_buy") in (None, "") and ma5 is not None:
        sniper["ideal_buy"] = round(ma5, 2)
    if sniper.get("secondary_buy") in (None, "") and ma10 is not None:
        sniper["secondary_buy"] = round(ma10, 2)
    if sniper.get("stop_loss") in (None, "") and support is not None:
        sniper["stop_loss"] = round(support, 2)
    if sniper.get("take_profit") in (None, "") and resistance is not None:
        sniper["take_profit"] = round(resistance, 2)


def apply_technical_decision(
    result: AnalysisResult,
    trend_result: Optional[TrendAnalysisResult],
    report_language: str = "zh",
    *,
    source: str,
) -> AnalysisResult:
    """Overwrite tradable decision fields from the technical engine."""
    language = normalize_report_language(report_language)
    normalized_source = normalize_analysis_decision_source(source)
    if result is None or normalized_source == ANALYSIS_DECISION_SOURCE_LLM:
        return result

    populated = is_trend_result_populated(trend_result)
    if populated and trend_result is not None:
        result.sentiment_score = _numeric_score(trend_result)
        result.trend_prediction = _trend_status_label(trend_result, language)
        result.operation_advice = _trend_signal_label(trend_result, language)
        result.decision_type = _SIGNAL_TO_DECISION.get(_trend_signal_name(trend_result), "hold")
        formatted = StockTrendAnalyzer().format_analysis(trend_result)
        if not str(result.technical_analysis or "").strip():
            result.technical_analysis = formatted
        if not str(result.ma_analysis or "").strip():
            result.ma_analysis = getattr(trend_result, "ma_alignment", "") or ""
        if not str(result.volume_analysis or "").strip():
            result.volume_analysis = getattr(trend_result, "volume_trend", "") or ""
        if not str(result.analysis_summary or "").strip():
            result.analysis_summary = (
                f"{result.trend_prediction}，{result.operation_advice}"
                if language == "zh"
                else f"{result.trend_prediction}; {result.operation_advice}"
            )
        if not str(result.buy_reason or "").strip() and getattr(trend_result, "signal_reasons", None):
            result.buy_reason = "；".join(str(item) for item in trend_result.signal_reasons if item)
        if not str(result.risk_warning or "").strip() and getattr(trend_result, "risk_factors", None):
            result.risk_warning = "；".join(str(item) for item in trend_result.risk_factors if item)
        result.success = True
        result.error_message = None
    elif normalized_source == ANALYSIS_DECISION_SOURCE_TECHNICAL_ONLY:
        result.sentiment_score = 50
        result.trend_prediction = localize_trend_prediction("震荡", language)
        result.operation_advice = localize_operation_advice("观望", language)
        result.decision_type = "hold"
        if not str(result.analysis_summary or "").strip():
            result.analysis_summary = (
                "技术面数据不足，暂时观望"
                if language == "zh"
                else "Technical data is insufficient; watch for now"
            )
        result.success = True
        result.error_message = None
    else:
        logger.warning(
            "Technical override skipped because trend result is incomplete for %s",
            getattr(result, "code", ""),
        )
        return result

    result.action = None
    result.action_label = None
    result.confidence_level = localize_confidence_level(
        result.confidence_level or "中",
        language,
    )
    _sync_dashboard_decision(result, trend_result if populated else None, language)
    _mark_decision_source(result, normalized_source)
    return result


def build_technical_only_result(
    *,
    code: str,
    name: str,
    trend_result: Optional[TrendAnalysisResult],
    report_language: str = "zh",
) -> AnalysisResult:
    """Build a persistable analysis result from technicals without calling an LLM."""
    language = normalize_report_language(report_language)
    result = AnalysisResult(
        code=code,
        name=name,
        sentiment_score=50,
        trend_prediction=localize_trend_prediction("震荡", language),
        operation_advice=localize_operation_advice("观望", language),
        decision_type="hold",
        confidence_level=localize_confidence_level("中", language),
        report_language=language,
        analysis_summary="",
        data_sources="technical_only",
        search_performed=False,
        success=True,
        model_used=None,
    )
    return apply_technical_decision(
        result,
        trend_result,
        language,
        source=ANALYSIS_DECISION_SOURCE_TECHNICAL_ONLY,
    )
