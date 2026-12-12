from __future__ import annotations

from dataclasses import dataclass
from typing import Any


DD_STOP_STATE_RUNNING = "RUNNING"
DD_STOP_STATE_STOPPED_TRACKING = "STOPPED_TRACKING"
DD_STOP_STATE_DEAD = "DEAD"


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        key = value.strip().lower()
        if key in {"1", "true", "yes", "on"}:
            return True
        if key in {"0", "false", "no", "off", ""}:
            return False
    return bool(default)


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except Exception:
        return float(default)


def _as_int(value: Any, default: int) -> int:
    try:
        return int(float(value))
    except Exception:
        return int(default)


@dataclass(frozen=True)
class DDStopConfig:
    enabled: bool = False
    dd_stop_pct: float = 20.0
    min_stop_bars: int = 96
    restart_equity_ratio: float = 1.0
    restart_virtual_dd_pct: float = 0.0
    restart_virtual_dd_rebound_arm_pct: float = 0.0
    restart_virtual_dd_rebound_recovery_pct: float = 0.0
    require_peak_recovery: bool = False
    max_stop_bars: int = 1344
    strategy_dead_threshold: float = 90.0
    restart_confirm_bars: int = 3

    @classmethod
    def from_params(cls, params: dict[str, Any] | None) -> "DDStopConfig":
        raw = dict(params or {})
        return cls(
            enabled=_as_bool(raw.get("DD_STOP_ENABLED", False), False),
            dd_stop_pct=max(0.1, _as_float(raw.get("DD_STOP_PCT", 20.0), 20.0)),
            min_stop_bars=max(0, _as_int(raw.get("MIN_STOP_BARS", 96), 96)),
            restart_equity_ratio=max(0.0, _as_float(raw.get("RESTART_EQUITY_RATIO", 1.0), 1.0)),
            restart_virtual_dd_pct=max(0.0, _as_float(raw.get("RESTART_VIRTUAL_DD_PCT", 0.0), 0.0)),
            restart_virtual_dd_rebound_arm_pct=max(0.0, _as_float(raw.get("RESTART_VIRTUAL_DD_REBOUND_ARM_PCT", 0.0), 0.0)),
            restart_virtual_dd_rebound_recovery_pct=max(0.0, _as_float(raw.get("RESTART_VIRTUAL_DD_REBOUND_RECOVERY_PCT", 0.0), 0.0)),
            require_peak_recovery=_as_bool(raw.get("REQUIRE_PEAK_RECOVERY", False), False),
            max_stop_bars=max(1, _as_int(raw.get("MAX_STOP_BARS", 1344), 1344)),
            strategy_dead_threshold=max(0.0, _as_float(raw.get("STRATEGY_DEAD_THRESHOLD", 90.0), 90.0)),
            restart_confirm_bars=max(1, _as_int(raw.get("RESTART_CONFIRM_BARS", 3), 3)),
        )


@dataclass
class VirtualBot:
    stop_bar_index: int
    stop_time: Any
    stop_equity: float
    peak_equity_before_stop: float
    virtual_equity: float
    virtual_peak: float
    virtual_max_dd_pct: float = 0.0
    current_drawdown_pct: float = 0.0
    elapsed_bars: int = 0
    recovery_streak: int = 0
    last_restart_reason: str = ""
    last_time: Any = None

    @classmethod
    def from_stop(
        cls,
        *,
        stop_bar_index: int,
        stop_time: Any,
        stop_equity: float,
        peak_equity_before_stop: float,
    ) -> "VirtualBot":
        equity = float(stop_equity)
        return cls(
            stop_bar_index=int(stop_bar_index),
            stop_time=stop_time,
            stop_equity=equity,
            peak_equity_before_stop=float(peak_equity_before_stop),
            virtual_equity=equity,
            virtual_peak=equity,
        )

    def advance(self, *, time: Any, virtual_equity: float) -> None:
        equity = float(virtual_equity)
        self.elapsed_bars += 1
        self.last_time = time
        self.virtual_equity = equity
        if equity > self.virtual_peak:
            self.virtual_peak = equity
        if self.virtual_peak > 0:
            current_dd = max(0.0, (self.virtual_peak - equity) / self.virtual_peak * 100.0)
            self.current_drawdown_pct = current_dd
            if current_dd > self.virtual_max_dd_pct:
                self.virtual_max_dd_pct = current_dd
        else:
            self.current_drawdown_pct = 0.0

    def restart_threshold_equity(self, config: DDStopConfig) -> float:
        return float(self.stop_equity) * float(config.restart_equity_ratio)

    def virtual_dd_rebound_pct(self) -> float:
        return max(0.0, float(self.virtual_max_dd_pct) - float(self.current_drawdown_pct))

    def restart_reason(self, config: DDStopConfig) -> str:
        equity_ready = False
        if self.virtual_equity >= self.restart_threshold_equity(config):
            if not config.require_peak_recovery or self.virtual_equity >= float(self.peak_equity_before_stop):
                equity_ready = True
        if equity_ready:
            return "equity_recovery"
        if (
            float(config.restart_virtual_dd_rebound_arm_pct) > 0.0
            and float(config.restart_virtual_dd_rebound_recovery_pct) > 0.0
            and self.virtual_max_dd_pct >= float(config.restart_virtual_dd_rebound_arm_pct)
            and self.virtual_dd_rebound_pct() >= float(config.restart_virtual_dd_rebound_recovery_pct)
        ):
            return "virtual_dd_rebound"
        if (
            float(config.restart_virtual_dd_pct) > 0.0
            and self.virtual_max_dd_pct >= float(config.restart_virtual_dd_pct)
        ):
            return "virtual_dd_threshold"
        return ""

    def should_restart(self, config: DDStopConfig) -> bool:
        if self.elapsed_bars < int(config.min_stop_bars):
            self.recovery_streak = 0
            self.last_restart_reason = ""
            return False
        reason = self.restart_reason(config)
        if not reason:
            self.recovery_streak = 0
            self.last_restart_reason = ""
            return False
        self.last_restart_reason = reason
        self.recovery_streak += 1
        return self.recovery_streak >= int(config.restart_confirm_bars)

    def dead_reason(self, config: DDStopConfig) -> str:
        if self.elapsed_bars >= int(config.max_stop_bars):
            return "max_stop_bars_exceeded"
        if self.virtual_max_dd_pct >= float(config.strategy_dead_threshold):
            return "virtual_drawdown_exceeded"
        return ""
