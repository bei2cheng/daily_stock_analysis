# -*- coding: utf-8 -*-
"""Rule engine for the harami (孕线) confirmation setup.

Screening and walk-forward backtests share this detector. A harami is only
a watch prerequisite; the screening hit is the later confirmation day.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from src.core.gap_open_strategy import Bar, bars_from_history

STRATEGY_HARAMI_CONFIRM = "harami_confirm"


@dataclass(frozen=True)
class HaramiParams:
    min_mother_body_pct: float = 1.5
    max_child_body_ratio: float = 0.6
    confirm_volume_ratio: float = 1.0
    fake_yin_volume_ratio: float = 0.85
    weak_volume_ratio: float = 0.70
    delayed_volume_ratio: float = 1.2
    hold_days: int = 10
    cost_bps: float = 15.0


@dataclass(frozen=True)
class HaramiSignal:
    strategy: str
    index: int
    mother_index: int
    child_index: int
    pattern_low: float
    delayed: bool
    reason: str


def default_harami_features() -> dict[str, object]:
    return {
        "harami_confirm": False,
        "harami_setup": "",
        "harami_mother_date": "",
        "harami_child_date": "",
        "harami_pattern_low": None,
        "harami_delayed": False,
    }


def evaluate_harami_features(
    history: Any,
    params: HaramiParams | None = None,
    code: str | None = None,
) -> dict[str, object]:
    """Return latest-bar confirmation flags for screening."""
    params = params or HaramiParams()
    bars = bars_from_history(history)
    features = default_harami_features()
    if len(bars) < 3:
        return features
    signal = detect_signal_at(bars, len(bars) - 1, params, code=code)
    if signal is None:
        return features
    features["harami_confirm"] = True
    features["harami_setup"] = STRATEGY_HARAMI_CONFIRM
    features["harami_mother_date"] = bars[signal.mother_index].date
    features["harami_child_date"] = bars[signal.child_index].date
    features["harami_pattern_low"] = signal.pattern_low
    features["harami_delayed"] = signal.delayed
    return features


def detect_signal_at(
    bars: Sequence[Bar],
    index: int,
    params: HaramiParams | None = None,
    code: str | None = None,
) -> HaramiSignal | None:
    """Return a confirmation-day signal, or None if this bar is not a hit."""
    params = params or HaramiParams()
    if index < 2 or index >= len(bars):
        return None

    delayed = _detect_delayed_signal(bars, index, params, code)
    if delayed is not None:
        return delayed
    return _detect_day3_signal(bars, index, params, code)


def is_harami(mother: Bar, child: Bar, params: HaramiParams | None = None) -> bool:
    """Return whether the child body sits fully inside the mother body."""
    params = params or HaramiParams()
    if mother.close <= 0:
        return False
    mother_body = _body_size(mother)
    child_body = _body_size(child)
    if mother_body / mother.close * 100.0 < params.min_mother_body_pct:
        return False
    if child_body >= mother_body:
        return False
    if mother_body > 0 and child_body / mother_body > params.max_child_body_ratio:
        return False
    return _body_low(child) >= _body_low(mother) and _body_high(child) <= _body_high(mother)


def _detect_day3_signal(
    bars: Sequence[Bar],
    index: int,
    params: HaramiParams,
    code: str | None,
) -> HaramiSignal | None:
    mother = bars[index - 2]
    child = bars[index - 1]
    confirm = bars[index]
    if not is_harami(mother, child, params):
        return None
    if not _is_day3_confirm(child, confirm, params):
        return None
    if _is_one_word_limit_up(code, child.close, confirm):
        return None
    return HaramiSignal(
        strategy=STRATEGY_HARAMI_CONFIRM,
        index=index,
        mother_index=index - 2,
        child_index=index - 1,
        pattern_low=min(mother.low, child.low),
        delayed=False,
        reason="harami_confirm",
    )


def _detect_delayed_signal(
    bars: Sequence[Bar],
    index: int,
    params: HaramiParams,
    code: str | None,
) -> HaramiSignal | None:
    if index < 3:
        return None
    mother = bars[index - 3]
    child = bars[index - 2]
    weak = bars[index - 1]
    confirm = bars[index]
    if not is_harami(mother, child, params):
        return None
    if _is_day3_confirm(child, weak, params):
        return None
    if not _is_weak_day3(child, weak, params):
        return None
    if not _is_delayed_confirm(weak, confirm, params):
        return None
    if _is_one_word_limit_up(code, weak.close, confirm):
        return None
    return HaramiSignal(
        strategy=STRATEGY_HARAMI_CONFIRM,
        index=index,
        mother_index=index - 3,
        child_index=index - 2,
        pattern_low=min(mother.low, child.low, weak.low),
        delayed=True,
        reason="harami_confirm_delayed",
    )


def _is_day3_confirm(child: Bar, confirm: Bar, params: HaramiParams) -> bool:
    if confirm.open <= child.close:
        return False
    if confirm.close <= child.close:
        return False
    if confirm.close >= confirm.open:
        return confirm.volume >= child.volume * params.confirm_volume_ratio
    return confirm.volume <= child.volume * params.fake_yin_volume_ratio


def _is_weak_day3(child: Bar, day3: Bar, params: HaramiParams) -> bool:
    if day3.open <= child.close:
        return False
    return day3.volume <= child.volume * params.weak_volume_ratio


def _is_delayed_confirm(day3: Bar, day4: Bar, params: HaramiParams) -> bool:
    if day4.open <= day3.close:
        return False
    if day4.close <= day4.open:
        return False
    return day4.volume >= day3.volume * params.delayed_volume_ratio


def _is_one_word_limit_up(code: str | None, prev_close: float, bar: Bar) -> bool:
    if prev_close <= 0:
        return False
    one_word = bar.open == bar.high == bar.low == bar.close
    if not one_word or bar.open <= prev_close:
        return False
    if code is None:
        return bar.open >= prev_close * 1.095
    digits = "".join(ch for ch in str(code) if ch.isdigit())
    if digits.startswith(("300", "301", "688", "689")):
        limit_pct = 0.195
    elif digits.startswith(("8", "4")):
        limit_pct = 0.295
    else:
        limit_pct = 0.095
    return bar.open >= prev_close * (1.0 + limit_pct)


def _body_size(bar: Bar) -> float:
    return abs(bar.close - bar.open)


def _body_high(bar: Bar) -> float:
    return max(bar.open, bar.close)


def _body_low(bar: Bar) -> float:
    return min(bar.open, bar.close)
