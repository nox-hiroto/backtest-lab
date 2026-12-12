from __future__ import annotations

import math
from datetime import datetime

import pandas as pd
from zoneinfo import ZoneInfo


def _safe_float(x, default: float = math.nan) -> float:
    try:
        v = float(x)
        return v
    except Exception:
        return default


def _now_jst_str() -> str:
    """保存データ用（JSTの文字列）"""
    return datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%Y-%m-%d %H:%M:%S")


def _parse_jst_str_to_ms(s: str) -> int | None:
    """
    既存データ互換： 'YYYY-MM-DD HH:MM:SS' などを JST として ms に変換
    """
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            dt = datetime.strptime(str(s), fmt).replace(tzinfo=ZoneInfo("Asia/Tokyo"))
            return int(dt.timestamp() * 1000)
        except Exception:
            pass
    return None


def _calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """WilderのRSI（ta-lib無しの軽量実装）"""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0, pd.NA)
    rsi = 100 - (100 / (1 + rs))
    # pandas 2.x 対応: fillna(method=...) → bfill()
    return rsi.bfill()


def _normalize_chart_items_for_save(items: list[dict]) -> list[dict]:
    out = []
    for it in items or []:
        sym = it.get("symbol")
        if not sym:
            continue
        out.append(
            {
                "symbol": sym,
                "timeframes": it.get("timeframes", []) or [],
                "style": it.get("style", "line"),
                "show_rsi": bool(it.get("show_rsi", False)),
                "show_ma": bool(it.get("show_ma", False)),
                # persist は UI 上の「保存」チェックで、保存ボタン用の概念だったが
                # "自動維持"の要件ではシンボル自体は保持したいので、項目として残す
                "persist": bool(it.get("persist", True)),
                "range_override": it.get("range_override", None),
            }
        )
    return out