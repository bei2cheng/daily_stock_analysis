# -*- coding: utf-8 -*-
"""Rule engine for the first-board N-shape washout setup.

Screening and walk-forward backtests share this detector. A first limit-up
is only a watch prerequisite; the screening hit is a later shrink-volume
limit-up after a divergence yin line and a washout that breaks the
reference board low.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from src.core.gap_open_strategy import (
    Bar,
    GapOpenParams,
    bars_from_history,
    is_relative_bottom,
)

STRATEGY_N_SHAPE_WASHOUT = "n_shape_washout"


@dataclass(frozen=True)
class NShapeParams:
    bottom_lookback: int = 60
    bottom_max_distance_from_low_pct: float = 25.0
    bottom_max_distance_from_high_pct: float = 8.0
    quiet_days: int = 10
    divergence_max_age: int = 2
    divergence_volume_ratio: float = 1.0
    confirm_min_age: int = 3
    confirm_max_age: int = 13
    burst_volume_ratio: float = 1.5
    hold_days: int = 20
    cost_bps: float = 15.0
    seal_high_ratio: float = 0.995


@dataclass(frozen=True)
class NShapeSignal:
    strategy: str
    index: int
    reference_index: int
    divergence_index: int
    reason: str


def default_n_shape_features() -> dict[str, object]:
    return {
        "n_shape_washout": False,
        "n_shape_setup": "",
        "n_shape_reference_date": "",
        "n_shape_divergence_date": "",
    }


def evaluate_n_shape_features(
    history: Any,
    params: NShapeParams | None = None,
    code: str | None = None,
) -> dict[str, object]:
    """Return latest-bar N-shape confirmation flags for screening."""
    params = params or NShapeParams()
    bars = bars_from_history(history)
    features = default_n_shape_features()
    if len(bars) < _min_history_bars(params):
        return features
    signal = detect_signal_at(bars, len(bars) - 1, params, code=code)
    if signal is None:
        return features
    features["n_shape_washout"] = True
    features["n_shape_setup"] = STRATEGY_N_SHAPE_WASHOUT
    features["n_shape_reference_date"] = bars[signal.reference_index].date
    features["n_shape_divergence_date"] = bars[signal.divergence_index].date
    return features


def detect_signal_at(
    bars: Sequence[Bar],
    index: int,
    params: NShapeParams | None = None,
    code: str | None = None,
) -> NShapeSignal | None:
    params = params or NShapeParams()
    if index <= 0 or index >= len(bars):
        return None
    if not is_limit_up(bars, index, params, code=code):
        return None
    earliest = max(1, index - params.confirm_max_age)
    latest_reference = index - params.confirm_min_age
    if latest_reference < earliest:
        return None
    for reference_index in range(latest_reference, earliest - 1, -1):
        structure = match_structure(bars, reference_index, index, params, code=code)
        if structure is None:
            continue
        first_confirm = first_confirmation_after(bars, reference_index, params, code=code)
        if first_confirm != index:
            continue
        return NShapeSignal(
            strategy=STRATEGY_N_SHAPE_WASHOUT,
            index=index,
            reference_index=reference_index,
            divergence_index=structure,
            reason="n_shape_shrink_limit_up",
        )
    return None


def iter_signals(
    bars: Sequence[Bar],
    params: NShapeParams | None = None,
    code: str | None = None,
) -> list[NShapeSignal]:
    params = params or NShapeParams()
    start = _min_history_bars(params) - 1
    signals: list[NShapeSignal] = []
    for index in range(start, len(bars)):
        signal = detect_signal_at(bars, index, params, code=code)
        if signal is not None:
            signals.append(signal)
    return signals


def is_first_board(
    bars: Sequence[Bar],
    index: int,
    params: NShapeParams | None = None,
    code: str | None = None,
) -> bool:
    params = params or NShapeParams()
    if not is_limit_up(bars, index, params, code=code):
        return False
    if not _is_low_position(bars, index, params):
        return False
    start = index - params.quiet_days
    if start < 1:
        return False
    for session in range(start, index):
        if is_limit_up(bars, session, params, code=code):
            return False
    return True


def match_structure(
    bars: Sequence[Bar],
    reference_index: int,
    confirm_index: int,
    params: NShapeParams | None = None,
    code: str | None = None,
) -> int | None:
    """Return the divergence index when ``confirm_index`` completes the N-shape."""
    params = params or NShapeParams()
    if not is_first_board(bars, reference_index, params, code=code):
        return None
    age = confirm_index - reference_index
    if age < params.confirm_min_age or age > params.confirm_max_age:
        return None
    divergence_index = find_divergence_index(bars, reference_index, params)
    if divergence_index is None:
        return None
    if confirm_index <= divergence_index + 1:
        return None
    wash_low = min(bar.low for bar in bars[divergence_index + 1 : confirm_index])
    if wash_low >= bars[reference_index].low:
        return None
    if not is_limit_up(bars, confirm_index, params, code=code):
        return None
    if bars[confirm_index].volume >= bars[reference_index].volume:
        return None
    if bars[confirm_index].close >= bars[reference_index].close:
        return None
    return divergence_index


def first_confirmation_after(
    bars: Sequence[Bar],
    reference_index: int,
    params: NShapeParams | None = None,
    code: str | None = None,
) -> int | None:
    params = params or NShapeParams()
    start = reference_index + params.confirm_min_age
    end = min(len(bars) - 1, reference_index + params.confirm_max_age)
    if start > end:
        return None
    for index in range(start, end + 1):
        if match_structure(bars, reference_index, index, params, code=code) is not None:
            return index
    return None


def find_divergence_index(
    bars: Sequence[Bar],
    reference_index: int,
    params: NShapeParams | None = None,
) -> int | None:
    params = params or NShapeParams()
    start = reference_index + 1
    end = min(len(bars) - 1, reference_index + params.divergence_max_age)
    if start > end:
        return None
    best_index: int | None = None
    best_volume = -1.0
    reference_volume = bars[reference_index].volume
    min_volume = reference_volume * params.divergence_volume_ratio
    for index in range(start, end + 1):
        bar = bars[index]
        if bar.close >= bar.open:
            continue
        if bar.volume < min_volume:
            continue
        if bar.volume > best_volume:
            best_volume = bar.volume
            best_index = index
    return best_index


def is_limit_up(
    bars: Sequence[Bar],
    index: int,
    params: NShapeParams | None = None,
    code: str | None = None,
) -> bool:
    params = params or NShapeParams()
    if index <= 0 or index >= len(bars):
        return False
    prev_close = bars[index - 1].close
    bar = bars[index]
    if prev_close <= 0 or bar.close <= 0:
        return False
    if bar.close < bar.high * params.seal_high_ratio:
        return False
    pct = bar.close / prev_close - 1.0
    min_pct = _limit_up_min_pct(code)
    if min_pct is not None:
        return pct >= min_pct
    return pct >= 0.093


def is_one_word_limit_up(bar: Bar) -> bool:
    return bar.open == bar.high == bar.low == bar.close


def is_burst_turnover_limit_up(
    bars: Sequence[Bar],
    index: int,
    params: NShapeParams | None = None,
    code: str | None = None,
) -> bool:
    params = params or NShapeParams()
    if index <= 0 or not is_limit_up(bars, index, params, code=code):
        return False
    if is_one_word_limit_up(bars[index]):
        return False
    prev_volume = bars[index - 1].volume
    if prev_volume <= 0:
        return False
    return bars[index].volume >= prev_volume * params.burst_volume_ratio


def _min_history_bars(params: NShapeParams) -> int:
    return params.bottom_lookback + params.quiet_days + params.confirm_min_age


def _is_low_position(bars: Sequence[Bar], index: int, params: NShapeParams) -> bool:
    gap_params = GapOpenParams(
        bottom_lookback=params.bottom_lookback,
        bottom_max_distance_from_low_pct=params.bottom_max_distance_from_low_pct,
        bottom_max_distance_from_high_pct=params.bottom_max_distance_from_high_pct,
    )
    return is_relative_bottom(bars, index, gap_params)


def _limit_up_min_pct(code: str | None) -> float | None:
    if not code:
        return None
    digits = "".join(ch for ch in str(code) if ch.isdigit())
    if digits.startswith(("300", "301", "688", "689")):
        return 0.193
    if digits.startswith(("8", "4")):
        return 0.293
    return 0.093
