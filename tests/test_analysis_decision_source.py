# -*- coding: utf-8 -*-
"""Tests for technical decision-source overrides."""

import os
import unittest
from unittest.mock import patch

from src.analysis_decision_source import (
    apply_technical_decision,
    build_technical_only_result,
    normalize_analysis_decision_source,
)
from src.analyzer import AnalysisResult
from src.config import Config
from src.core.backtest_engine import BacktestEngine
from src.stock_analyzer import BuySignal, TrendAnalysisResult, TrendStatus


def _trend(**overrides) -> TrendAnalysisResult:
    payload = dict(
        code="600519",
        trend_status=TrendStatus.BULL,
        ma_alignment="多头排列 MA5>MA10>MA20",
        trend_strength=75,
        ma5=100.0,
        ma10=98.0,
        ma20=95.0,
        ma60=90.0,
        current_price=101.0,
        bias_ma5=1.0,
        volume_trend="量能正常",
        buy_signal=BuySignal.BUY,
        signal_score=72,
        signal_reasons=["多头排列"],
        risk_factors=["注意回撤"],
        support_levels=[95.0],
        resistance_levels=[110.0],
    )
    payload.update(overrides)
    return TrendAnalysisResult(**payload)


def _llm_result() -> AnalysisResult:
    return AnalysisResult(
        code="600519",
        name="贵州茅台",
        sentiment_score=40,
        trend_prediction="看空",
        operation_advice="卖出",
        decision_type="sell",
        analysis_summary="消息面偏空",
        technical_analysis="LLM 技术面描述",
        success=True,
        report_language="zh",
    )


class AnalysisDecisionSourceTests(unittest.TestCase):
    def tearDown(self):
        Config.reset_instance()

    def test_normalize_invalid_source_falls_back_to_llm(self):
        self.assertEqual(normalize_analysis_decision_source(""), "llm")
        self.assertEqual(normalize_analysis_decision_source("TECHNICAL_ONLY"), "technical_only")
        self.assertEqual(normalize_analysis_decision_source("unknown"), "llm")

    @patch("src.config.setup_env")
    @patch.object(Config, "_parse_litellm_yaml", return_value=[])
    @patch.object(Config, "_parse_stock_email_groups", return_value=[])
    def test_config_reads_analysis_decision_source(
        self, _mock_groups, _mock_yaml, _mock_setup_env
    ):
        with patch.dict(os.environ, {"ANALYSIS_DECISION_SOURCE": "technical_override"}, clear=True):
            configured = Config._load_from_env()
        self.assertEqual(configured.analysis_decision_source, "technical_override")

        with patch.dict(os.environ, {}, clear=True):
            defaulted = Config._load_from_env()
        self.assertEqual(defaulted.analysis_decision_source, "llm")

    def test_technical_override_replaces_llm_decision_but_keeps_report_text(self):
        result = _llm_result()
        apply_technical_decision(
            result,
            _trend(),
            "zh",
            source="technical_override",
        )

        self.assertEqual(result.operation_advice, "买入")
        self.assertEqual(result.decision_type, "buy")
        self.assertEqual(result.sentiment_score, 72)
        self.assertEqual(result.analysis_summary, "消息面偏空")
        self.assertEqual(result.technical_analysis, "LLM 技术面描述")
        self.assertIn("decision:technical_override", result.data_sources)
        self.assertEqual(result.dashboard["battle_plan"]["sniper_points"]["stop_loss"], 95.0)
        self.assertEqual(
            BacktestEngine.infer_position_recommendation(result.operation_advice),
            "long",
        )

    def test_technical_override_keeps_llm_when_trend_is_incomplete(self):
        result = _llm_result()
        incomplete = TrendAnalysisResult(code="600519")
        apply_technical_decision(
            result,
            incomplete,
            "zh",
            source="technical_override",
        )
        self.assertEqual(result.operation_advice, "卖出")
        self.assertEqual(result.decision_type, "sell")

    def test_technical_only_builds_backtestable_result(self):
        result = build_technical_only_result(
            code="600519",
            name="贵州茅台",
            trend_result=_trend(buy_signal=BuySignal.WAIT, signal_score=48),
            report_language="zh",
        )
        self.assertTrue(result.success)
        self.assertEqual(result.operation_advice, "观望")
        self.assertEqual(result.decision_type, "hold")
        self.assertEqual(result.sentiment_score, 48)
        self.assertTrue(result.analysis_summary)
        self.assertTrue(result.technical_analysis)
        self.assertEqual(
            BacktestEngine.infer_direction_expected(result.operation_advice),
            "flat",
        )

    def test_technical_override_recovers_failed_llm_result(self):
        result = _llm_result()
        result.success = False
        result.error_message = "LLM API key is not configured"
        apply_technical_decision(
            result,
            _trend(buy_signal=BuySignal.SELL, signal_score=28),
            "zh",
            source="technical_override",
        )
        self.assertTrue(result.success)
        self.assertIsNone(result.error_message)
        self.assertEqual(result.operation_advice, "卖出")
        self.assertEqual(result.decision_type, "sell")
