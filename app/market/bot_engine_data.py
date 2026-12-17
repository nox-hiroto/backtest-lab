"""
bot_engine_data.py — マルチCSVの読み込み・結合（Streamlit 非依存）。

デスクトップ版で「ペア / マルチ資産循環」などの複数銘柄モードを
扱うためのデータ層。ロジックは Streamlit 版 `bot_lab_data.py` の各ローダー
（`_load_csv_data` / `_load_dual_csv_data` / `_load_multi_asset_csv_data`）と
**同一の pandas 処理** を移植したもの。

相違点は UI 依存部分のみ:
  - `st.error(msg)` → `raise ValueError(msg)`（呼び出し側は QMessageBox 等で表示）
  - `st.success/caption/info(...)`（進捗表示）→ 削除

結合結果の DataFrame は Streamlit 版とバイト一致する（scratchpad で検証済み）。
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np


def jst_times(values) -> pd.DatetimeIndex:
    """価格CSVと画面の暦日はJST。タイムゾーン付きなら瞬間を保って変換する。"""
    idx = pd.DatetimeIndex(values)
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Tokyo").tz_localize(None)
    return idx


def bar_step(frame, index) -> pd.Timedelta | None:
    """変換後の足幅を優先する。元足幅と変換後の幅を取り違えない。"""
    minutes = frame.attrs.get("bar_minutes")
    if minutes and float(minutes) > 0:
        return pd.Timedelta(minutes=float(minutes))
    if len(index) > 1:
        step = pd.Series(index).diff().median()
        if pd.notna(step) and step > pd.Timedelta(0):
            return step
    minutes = frame.attrs.get("source_bar_minutes")
    return pd.Timedelta(minutes=float(minutes)) if minutes and float(minutes) > 0 else None


def outside_masks(frame, values, start, end):
    """学習開始をまたぐ足は前側に含めず、終了日翌日0時の足から後側にする。"""
    idx = jst_times(values)
    step = bar_step(frame, idx)
    start_day = jst_times([pd.Timestamp(start)])[0]
    after_day = jst_times([pd.Timestamp(end)])[0] + pd.Timedelta(days=1)
    return ((idx + step <= start_day) if step is not None else idx < start_day,
            idx >= after_day)


def _price_times(series):
    if pd.api.types.is_numeric_dtype(series):
        # 桁が混ざる場合に単位を推測して続行しない。
        if series.isna().any() or not np.isfinite(series).all() or (series % 1 != 0).any():
            raise ValueError("時刻は整数または日付で指定してください")
        widths = series.astype("int64").astype(str).str.len().unique()
        if len(widths) != 1:
            raise ValueError("時刻の単位が混在しています")
        if widths[0] == 8:
            return pd.DatetimeIndex(pd.to_datetime(series.astype("int64").astype(str), format="%Y%m%d"))
        unit = {10:"s", 13:"ms", 16:"us", 19:"ns"}.get(widths[0])
        if not unit:
            raise ValueError("数値時刻の単位が不明です")
        return jst_times(pd.to_datetime(series, unit=unit, utc=True))
    return jst_times(pd.to_datetime(series, errors="raise"))

MARKET_HISTORY_COLUMNS = (
    "open_interest",
    "open_interest_base",
    "open_interest_quote",
    "open_interest_native",
    "open_interest_change_pct",
    "funding_rate",
    "funding_rate_pct",
    "long_ratio",
    "short_ratio",
    "long_short_ratio",
)

DEFAULT_REFERENCE_EXCHANGES = ("bybit", "hyperliquid")

_HISTORY_INTERVAL_TOKENS = {
    "1分": "1m", "3分": "3m", "5分": "5m", "15分": "15m",
    "30分": "30m", "1時間": "1h", "2時間": "2h", "4時間": "4h",
    "日足": "1d",
}
_HISTORY_INTERVAL_MINUTES = {
    "1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "2h": 120, "4h": 240, "1d": 1440,
}


def _history_context(price_path: str | Path) -> tuple[Path, str, str, str] | None:
    path = Path(price_path).resolve()
    library_root = next(
        (parent for parent in path.parents if parent.name.lower() == "csv_library"),
        None,
    )
    if library_root is None:
        return None
    try:
        relative = path.relative_to(library_root)
    except ValueError:
        return None
    if len(relative.parts) < 3 or relative.parts[0].lower() == "market_history":
        return None
    exchange = relative.parts[0].lower().replace("gate.io", "gateio")
    stem = path.stem
    if "_" not in stem:
        return None
    symbol, interval_label = stem.split("_", 1)
    interval = _HISTORY_INTERVAL_TOKENS.get(interval_label)
    if not symbol or interval is None:
        return None
    return library_root, exchange, symbol.upper(), interval


def _read_history_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if "time" not in frame.columns:
        return pd.DataFrame()
    timestamps = pd.to_datetime(frame.pop("time"), errors="coerce", utc=True)
    valid = timestamps.notna()
    frame = frame.loc[valid].copy()
    timestamps = timestamps.loc[valid]
    frame.index = timestamps.dt.tz_convert("Asia/Tokyo").dt.tz_localize(None)
    frame.index.name = "time"
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    for column in frame.columns:
        if column not in {"source_symbol", "open_interest_unit", "scope"}:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _align_history(
    source: pd.DataFrame,
    target_index: pd.DatetimeIndex,
    *,
    tolerance: pd.Timedelta,
) -> pd.DataFrame:
    if source.empty:
        return pd.DataFrame(index=target_index)
    return source.reindex(target_index, method="ffill", tolerance=tolerance)

def _attach_raw_history_frame(
    values: dict[str, pd.Series],
    source_map: dict[str, dict[str, str]],
    frame: pd.DataFrame,
    *,
    namespace: str,
    source_path: Path,
) -> None:
    """Expose every aligned history field under a stable, collision-free name."""
    for source_column in frame.columns:
        target_column = f"{namespace}_{source_column}"
        values[target_column] = frame[source_column].copy()
        source_map[target_column] = {
            "file": str(source_path),
            "source_column": str(source_column),
            "namespace": namespace,
        }


def _reference_history_values(
    history_dir: Path,
    *,
    interval: str,
    target_index: pd.DatetimeIndex,
    short_tolerance: pd.Timedelta,
) -> tuple[dict[str, pd.Series], list[str], dict[str, dict[str, str]]]:
    """Load one exchange without ever aligning a future observation backward."""
    values: dict[str, pd.Series] = {}
    loaded_files: list[str] = []
    source_map: dict[str, dict[str, str]] = {}

    def remember(path: Path) -> None:
        text = str(path)
        if text not in loaded_files:
            loaded_files.append(text)

    snapshot_path = history_dir / "open_interest_snapshots.csv"
    oi_path = history_dir / f"open_interest_{interval}.csv"
    if not oi_path.exists() and snapshot_path.exists():
        oi_path = snapshot_path
    oi = pd.DataFrame(index=target_index)
    if oi_path.exists():
        oi = _align_history(
            _read_history_csv(oi_path), target_index, tolerance=short_tolerance
        )
        _attach_raw_history_frame(
            values, source_map, oi, namespace="oi", source_path=oi_path
        )
        for column in (
            "open_interest_base",
            "open_interest_quote",
            "open_interest_native",
        ):
            if column in oi.columns:
                values[column] = oi[column].copy()
        candidates = [
            values[column]
            for column in (
                "open_interest_base",
                "open_interest_quote",
                "open_interest_native",
            )
            if column in values
        ]
        if candidates:
            combined = candidates[0].copy()
            for candidate in candidates[1:]:
                combined = combined.where(combined.notna(), candidate)
            values["open_interest"] = combined
            values["open_interest_change_pct"] = (
                combined.pct_change(fill_method=None) * 100.0
            )
        remember(oi_path)

    funding_path = history_dir / "funding.csv"
    funding_source = funding_path if funding_path.exists() else oi_path
    if funding_source.exists():
        funding = _align_history(
            _read_history_csv(funding_source),
            target_index,
            tolerance=pd.Timedelta(hours=12),
        )
        _attach_raw_history_frame(
            values,
            source_map,
            funding,
            namespace="funding",
            source_path=funding_source,
        )
        for column in ("funding_rate", "funding_rate_pct"):
            if column in funding.columns:
                values[column] = funding[column].copy()
        remember(funding_source)

    ratio_path = history_dir / f"long_short_ratio_{interval}.csv"
    if ratio_path.exists():
        ratio = _align_history(
            _read_history_csv(ratio_path), target_index, tolerance=short_tolerance
        )
        _attach_raw_history_frame(
            values, source_map, ratio, namespace="ratio", source_path=ratio_path
        )
        for column in ("long_ratio", "short_ratio", "long_short_ratio"):
            if column in ratio.columns:
                values[column] = ratio[column].copy()
        remember(ratio_path)

    candles_path = history_dir / f"candles_{interval}.csv"
    if candles_path.exists():
        candles = _align_history(
            _read_history_csv(candles_path), target_index, tolerance=short_tolerance
        )
        _attach_raw_history_frame(
            values, source_map, candles, namespace="candle", source_path=candles_path
        )
        if "close" in candles.columns:
            values["close"] = candles["close"].copy()
        for source_column in ("volume_base", "volume_native", "turnover_quote"):
            if source_column in candles.columns:
                values["volume"] = candles[source_column].copy()
                break
        remember(candles_path)
    return values, loaded_files, source_map

def attach_market_history_features(
    price_df: pd.DataFrame,
    price_path: str | Path,
) -> pd.DataFrame:
    """同一取引所・銘柄のOI/Funding/LS比を過去方向だけで価格バーへ整列する。"""
    context = _history_context(price_path)
    if context is None or price_df.empty:
        return price_df
    library_root, exchange, symbol, interval = context
    history_dir = library_root / "market_history" / exchange / "linear" / symbol

    result = price_df.copy()
    for attr_name in (
        "market_history_funding_events",
        "market_history_funding_events_source",
        "market_history_funding_events_units",
    ):
        result.attrs.pop(attr_name, None)
    target_index = pd.DatetimeIndex(pd.to_datetime(result.index, errors="coerce"))
    bar_minutes = _HISTORY_INTERVAL_MINUTES[interval]
    short_tolerance = pd.Timedelta(minutes=max(2, bar_minutes * 2))
    loaded_files: list[str] = []
    raw_values: dict[str, pd.Series] = {}
    raw_source_map: dict[str, dict[str, str]] = {}

    oi_path = history_dir / f"open_interest_{interval}.csv"
    snapshot_path = history_dir / "open_interest_snapshots.csv"
    if not oi_path.exists() and snapshot_path.exists():
        oi_path = snapshot_path
    if oi_path.exists():
        oi = _align_history(_read_history_csv(oi_path), target_index, tolerance=short_tolerance)
        _attach_raw_history_frame(
            raw_values, raw_source_map, oi, namespace="oi", source_path=oi_path
        )
        for column in ("open_interest_base", "open_interest_quote", "open_interest_native"):
            if column in oi.columns:
                result[column] = oi[column].to_numpy()
        candidates = [
            result[column]
            for column in ("open_interest_base", "open_interest_quote", "open_interest_native")
            if column in result.columns
        ]
        if candidates:
            value = candidates[0].copy()
            for candidate in candidates[1:]:
                missing = value.isna() & candidate.notna()
                value.loc[missing] = candidate.loc[missing]
            result["open_interest"] = value
            result["open_interest_change_pct"] = value.pct_change(fill_method=None) * 100.0
        loaded_files.append(str(oi_path))

    funding_path = history_dir / "funding.csv"
    funding_source = funding_path if funding_path.exists() else oi_path
    if funding_source.exists():
        funding_raw = _read_history_csv(funding_source)
        funding = _align_history(
            funding_raw, target_index, tolerance=pd.Timedelta(hours=12)
        )
        _attach_raw_history_frame(
            raw_values, raw_source_map, funding, namespace="funding", source_path=funding_source
        )
        for column in ("funding_rate", "funding_rate_pct"):
            if column in funding.columns:
                result[column] = funding[column].to_numpy()
        if funding_source == funding_path and "funding_rate" in funding_raw.columns:
            rates = pd.to_numeric(funding_raw["funding_rate"], errors="coerce")
            valid = rates.notna() & (rates.abs() != float("inf"))
            funding_events = rates.loc[valid].astype(float).to_frame("funding_rate")
            if not funding_events.empty:
                result.attrs["market_history_funding_events"] = funding_events
                result.attrs["market_history_funding_events_source"] = str(funding_path)
                result.attrs["market_history_funding_events_units"] = (
                    "decimal_per_settlement"
                )
        loaded_files.append(str(funding_source))
    reference_columns: list[str] = []
    reference_values: dict[str, dict[str, pd.Series]] = {}
    for reference_exchange in DEFAULT_REFERENCE_EXCHANGES:
        reference_dir = (
            library_root
            / "market_history"
            / reference_exchange
            / "linear"
            / symbol
        )
        values, files, raw_mapping = _reference_history_values(
            reference_dir,
            interval=interval,
            target_index=target_index,
            short_tolerance=short_tolerance,
        )
        reference_values[reference_exchange] = values
        loaded_files.extend(path for path in files if path not in loaded_files)
        for column, series in values.items():
            target_column = f"{reference_exchange}_{column}"
            result[target_column] = series.to_numpy()
            reference_columns.append(target_column)
        for column, details in raw_mapping.items():
            target_column = f"{reference_exchange}_{column}"
            raw_source_map[target_column] = {**details, "exchange": reference_exchange}

    ratio_path = history_dir / f"long_short_ratio_{interval}.csv"
    if ratio_path.exists():
        ratio = _align_history(_read_history_csv(ratio_path), target_index, tolerance=short_tolerance)
        _attach_raw_history_frame(
            raw_values, raw_source_map, ratio, namespace="ratio", source_path=ratio_path
        )
        for column in ("long_ratio", "short_ratio", "long_short_ratio"):
            if column in ratio.columns:
                result[column] = ratio[column].to_numpy()
        loaded_files.append(str(ratio_path))

    candles_path = history_dir / f"candles_{interval}.csv"
    if candles_path.exists():
        candles = _align_history(
            _read_history_csv(candles_path), target_index, tolerance=short_tolerance
        )
        _attach_raw_history_frame(
            raw_values,
            raw_source_map,
            candles,
            namespace="candle",
            source_path=candles_path,
        )
        loaded_files.append(str(candles_path))

    for target_column, series in raw_values.items():
        result[target_column] = series.to_numpy()

    # Standard (non cross-exchange) algorithms get stable aliases. Bybit is
    # primary because its derivatives history is the most complete; missing
    # rows fall back to Hyperliquid. Both raw sources remain explicitly usable.
    column_sources: dict[str, str] = {}
    for column in MARKET_HISTORY_COLUMNS:
        combined: pd.Series | None = None
        used: list[str] = []
        for reference_exchange in DEFAULT_REFERENCE_EXCHANGES:
            candidate = reference_values.get(reference_exchange, {}).get(column)
            if candidate is None:
                continue
            combined = candidate.copy() if combined is None else combined.where(
                combined.notna(), candidate
            )
            used.append(reference_exchange)
        if combined is not None:
            result[column] = combined.to_numpy()
            column_sources[column] = " -> ".join(used)

    if reference_columns:
        result.attrs["market_history_default_exchanges"] = list(
            DEFAULT_REFERENCE_EXCHANGES
        )
        result.attrs["market_history_column_sources"] = column_sources
        result.attrs["market_history_reference_columns"] = reference_columns

    if raw_source_map:
        result.attrs["market_history_raw_columns"] = list(raw_source_map)
        result.attrs["market_history_raw_column_sources"] = raw_source_map

    attached = [column for column in MARKET_HISTORY_COLUMNS if column in result.columns]
    if attached:
        result.attrs["market_history_columns"] = attached
    if attached or raw_source_map:
        result.attrs["market_history_files"] = loaded_files
        result.attrs["market_history_symbol"] = symbol
        result.attrs["market_history_exchange"] = exchange
    return result


def _prefix_asset_columns(frame: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Prefix every source column for lossless multi-file composition."""
    prefixed = frame.rename(columns={column: f"{prefix}_{column}" for column in frame.columns})
    # Raw settlement events are a single-asset execution input. Dropping them
    # also avoids ambiguous DataFrame-valued attrs comparisons during joins.
    for attr_name in (
        "market_history_funding_events",
        "market_history_funding_events_source",
        "market_history_funding_events_units",
    ):
        prefixed.attrs.pop(attr_name, None)
    return prefixed


def _copy_unprefixed_aliases(
    frame: pd.DataFrame,
    source_prefix: str,
    *,
    alias_prefix: str = "",
) -> None:
    """Expose one asset under the legacy unprefixed and prefixed column names."""
    marker = f"{source_prefix}_"
    for source_column in list(frame.columns):
        if not str(source_column).startswith(marker):
            continue
        field = str(source_column)[len(marker):]
        target_column = f"{alias_prefix}_{field}" if alias_prefix else field
        if target_column not in frame.columns:
            frame[target_column] = frame[source_column]

# 足種変換（リサンプル）のルール。Streamlit 版と同じ値を使う。
# offset は「その足がどの時刻から始まるか」の寄せ。
CSV_RESAMPLE_RULES: dict[str, tuple[str, str | None]] = {
    "1分": ("1min", None),
    "3分": ("3min", None),
    "5分": ("5min", None),
    "15分": ("15min", None),
    "30分": ("30min", None),
    "1時間": ("1h", None),
    # 2・6・8時間足も UTC 00:00（JST 09:00）を境に区切る（2026-12-06、Codex の10万本の2/6/8時間足アルゴ用）
    "2時間": ("2h", "1h"),
    # Bybitの4時間足はJSTで 01/05/09/13/17/21 時始まりに寄せる
    "4時間": ("4h", "1h"),
    "6時間": ("6h", "3h"),
    "8時間": ("8h", "1h"),
    # 日足はUTC日次をJST表示した 09:00 始まりに寄せる
    "日足": ("1D", "9h"),
}

RESAMPLE_LABEL_AS_IS = "元データのまま"

# 足種ラベルと1本あたりの分数。粗い足を作れるかの判定に使う。
# 取得側（market_data_download.BYBIT_INTERVAL_MAP）と同じ顔ぶれにする。
# 3分・2時間はあちらにあるのにここに無く、`bar_minutes_for_label("3分")` が
# 0 を返していた。呼び出し側が 0 を「不明」として握り潰すと、3分足なのに
# 1分足として扱われる（重ね監視の追いかけ間隔が 20 秒になっていた）。
INTERVAL_MINUTES: dict[str, int] = {
    "1分": 1, "3分": 3, "5分": 5, "15分": 15, "30分": 30,
    "1時間": 60, "2時間": 120, "4時間": 240, "6時間": 360, "8時間": 480, "日足": 1440,
}


def bar_minutes_for_label(label: str) -> int:
    """足種ラベルから1本あたりの分数。未知のラベルは0。"""
    return INTERVAL_MINUTES.get(str(label or "").strip(), 0)


def label_from_bar_minutes(minutes: int) -> str:
    """分数から足種ラベル。該当が無ければ「N分」と書く。"""
    for label, value in INTERVAL_MINUTES.items():
        if value == int(minutes):
            return label
    return f"{int(minutes)}分"



def _median_bar_minutes(df: pd.DataFrame) -> int:
    """1本あたりの分数。時刻の差の中央値で見る（欠損に強い）。"""
    if len(df) < 2:
        return 0
    deltas = pd.Series(df.index).diff().dropna()
    if deltas.empty:
        return 0
    return max(1, int(round(deltas.median().total_seconds() / 60.0)))


# 足りない足がこの割合を超えたら、休場のある市場とみなす
SESSION_MARKET_SHORT_RATIO = 0.10


def resample_ohlcv_df(df: pd.DataFrame, interval_label: str | None) -> pd.DataFrame:
    """5分足などの細かいCSVから、粗い足を組み立てる。

    4時間足や日足のCSVを別途用意しなくても、手持ちの細かい足から作れる。
    未知のラベルや「元データのまま」はそのまま返す。

    OHLCV 以外の列も落とさない。出来高のように足し上げるべきものは合計、
    OI やファンディングのような水準値は、その足の最後の値を使う。
    黙って捨てると、派生列を見るアルゴが理由の分からない挙動をする。
    """
    if not interval_label or interval_label == RESAMPLE_LABEL_AS_IS:
        return df
    rule_info = CSV_RESAMPLE_RULES.get(interval_label)
    if rule_info is None:
        return df
    rule, offset = rule_info

    agg_map: dict[str, str] = {
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    }
    if "turnover" in df.columns:
        agg_map["turnover"] = "sum"
    for column in df.columns:
        if column in agg_map:
            continue
        normalized = str(column).strip().lower()
        is_additive = (
            normalized == "trade_count"
            or normalized.startswith("volume_")
            or normalized.startswith("turnover_")
            or normalized.endswith("_volume")
            or normalized.endswith("_turnover")
            or normalized.endswith("_trade_count")
        )
        agg_map[column] = "sum" if is_additive else "last"

    resample_kwargs: dict[str, Any] = {"label": "left", "closed": "left"}
    if offset:
        resample_kwargs["offset"] = offset

    attrs = dict(df.attrs)
    work = df.sort_index()
    # attrs を持ったまま resample すると、pandas が __finalize__ で
    # attrs 同士を == で比べる。読込時に入る market_history_funding_events は
    # DataFrame なので、そこで「truth value is ambiguous」で落ちる。
    # 畳んでから元の attrs を戻す。
    work.attrs = {}
    resampled = work.resample(rule, **resample_kwargs).agg(agg_map)
    # 取引が無い区間は OHLC が NaN になる。埋めずに落とす。
    resampled = resampled.dropna(subset=["open", "high", "low", "close"])
    attrs["bar_minutes"] = bar_minutes_for_label(interval_label)
    step = bar_step(df, work.index)
    if step is not None:
        ratio = pd.Timedelta(rule) / step
        if ratio < 1 or not float(ratio).is_integer():
            raise ValueError(
                f"このCSVの足（約{step.total_seconds() / 60:g}分）からは「{interval_label}」を作れません。"
                "元の足の整数倍になる時間足を選んでください。")
        counts = work["close"].resample(rule, **resample_kwargs).count()
        counts = counts[counts > 0]
        short = counts.index[counts != int(ratio)]
        attrs["incomplete_bars"] = tuple(t.isoformat() for t in short)
        # 落とすのは、データの切れ目で途中までしか無い最初と最後の足だけ（2026-12-17）。
        # 途中の穴は取引所の停止で、取引所の足にも入っているので残す。
        # 株や金のように休場がある市場は、足りない足が普通なので何も落とさない
        # （本数で落とすと、SOXLの1時間足から作った日足が0本になる）。
        edges = [t for t in (counts.index[0], counts.index[-1]) if t in short]
        if len(short.difference(edges)) <= len(counts) * SESSION_MARKET_SHORT_RATIO:
            trimmed = resampled.loc[~resampled.index.isin(edges)]
            # 全部が切れ目の足になるほど短いデータは、空にせずそのまま返す（incomplete_bars に印が残る）
            resampled = trimmed if len(trimmed) else resampled
    resampled.attrs.update(attrs)
    return resampled


def load_ohlcv_csv_df(
    path,
    interval_label: str | None = None,
    *,
    source_path: str | Path | None = None,
    attach_history: bool = True,
) -> pd.DataFrame:
    """1銘柄の OHLCV CSV を読み込み、time インデックスの DataFrame を返す。

    Streamlit 版 `_load_csv_data` と同一処理。失敗時は ValueError。
    """
    try:
        df = pd.read_csv(path)
    except Exception as e:  # pragma: no cover - IO error path
        raise ValueError(f"CSV 読み込みエラー: {e}") from e

    try:
        with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
            raw_columns = next(csv.reader(handle))
    except (OSError, TypeError, StopIteration):
        raw_columns = list(df.columns)
    normalized_raw_columns = [str(c).lower().strip() for c in raw_columns]
    raw_duplicates = sorted({
        column
        for column in normalized_raw_columns
        if normalized_raw_columns.count(column) > 1
    })
    if raw_duplicates:
        raise ValueError(
            "CSV header names collide after lower-case/trim normalization: "
            + ", ".join(raw_duplicates)
        )

    normalized_columns = [str(c).lower().strip() for c in df.columns]
    duplicates = sorted({column for column in normalized_columns if normalized_columns.count(column) > 1})
    if duplicates:
        raise ValueError(
            "CSV header names collide after lower-case/trim normalization: "
            + ", ".join(duplicates)
        )
    df.columns = normalized_columns

    time_aliases = [column for column in ("time", "timestamp", "datetime", "date") if column in df.columns]
    if not time_aliases:
        raise ValueError(
            "CSV requires a datetime column named time, timestamp, datetime, or date."
        )
    time_column = time_aliases[0]
    if len(time_aliases) > 1:
        raise ValueError(
            "CSV has multiple datetime columns; keep exactly one of time/timestamp/datetime/date: "
            + ", ".join(time_aliases)
        )
    if time_column != "time":
        df = df.rename(columns={time_column: "time"})

    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV に必要なカラムが不足しています: {missing}\n"
            "必須: open / high / low / close / volume / time(任意)"
        )

    df["time"] = _price_times(df["time"])
    if df["time"].isna().any():
        raise ValueError("時刻が欠落しています")
    df = df.drop_duplicates().set_index("time").sort_index()
    if df.index.has_duplicates:
        raise ValueError("同じ時刻に複数の異なる価格行があります")

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    prices = ["open", "high", "low", "close"]
    broken = ~np.isfinite(df[prices].to_numpy(dtype=float)).all(axis=1)
    if broken.any():
        df = df.loc[~broken].copy()          # 値段が欠けた行は足として使えない
    if df.empty:
        raise ValueError("使える価格の行がありません")
    bad = df.index[(df[prices] <= 0).any(axis=1) | (df["volume"] < 0)]
    if len(bad):
        raise ValueError(f"価格が0以下、または出来高がマイナスの行が{len(bad)}行あります（最初は {bad[0]}）")
    bad = df.index[df["low"] > df["high"]]
    if len(bad):
        raise ValueError(f"安値が高値より高い行が{len(bad)}行あります（最初は {bad[0]}）")
    # 高値・安値が始値・終値を含まない行は、含むところまで広げる。Yahooの銀の先物では
    # 終値（清算値）が高安の外にある日が普通にあり、止めるとファイルごと使えなくなる（2026-12-17）。
    high, low = df[prices].max(axis=1), df[prices].min(axis=1)
    widened = int(((high > df["high"]) | (low < df["low"])).sum())
    df["high"], df["low"] = high, low
    if attach_history:
        enriched = attach_market_history_features(df, source_path or path)
    else:
        # Canonical Bot Lab binding pins the CSV bytes only. External market
        # history is intentionally excluded because it is not in schema v1.
        enriched = df.copy()
    # The source CSV is authoritative. History enrichment may add fields, but
    # it must not overwrite a same-named column supplied by the user.
    for source_column in df.columns:
        enriched[source_column] = df[source_column].to_numpy()
    # 変換前の足を控えておく。変換後のフレームだけ見ると
    # 「日足になっている＝これ以上細かくできない」と誤判定するため、
    # 元CSVが何分足だったかを attrs に残す。
    minutes = _median_bar_minutes(enriched)
    enriched.attrs["source_bar_minutes"] = minutes
    enriched.attrs["bar_minutes"] = minutes
    enriched.attrs["dropped_rows"], enriched.attrs["widened_rows"] = int(broken.sum()), widened
    enriched.attrs["gap_count"] = int((enriched.index.to_series().diff() > pd.Timedelta(minutes=minutes)).sum())
    if source_path is not None:
        enriched.attrs["source_csv_path"] = str(source_path)
    # 足種変換は最後。マーケット履歴を付けてから畳まないと、
    # 派生列だけ元の細かい足のまま残ってしまう。
    return resample_ohlcv_df(enriched, interval_label)


def _symbol_prefix(symbol: str, fallback: str) -> str:
    raw = re.sub(r"[^a-z0-9]+", "_", str(symbol).strip().lower())
    raw = re.sub(r"_+", "_", raw).strip("_")
    return raw or fallback


def load_dual_csv_data(avax_file, btc_file, interval_label: str | None = None) -> pd.DataFrame:
    """AVAX/BTC の2CSVを結合（基準OHLCVは main=avax 側）。Streamlit 版 `_load_dual_csv_data` 同等。"""
    df_avax = load_ohlcv_csv_df(avax_file, interval_label=interval_label)
    df_btc = load_ohlcv_csv_df(btc_file, interval_label=interval_label)
    if df_avax.empty or df_btc.empty:
        raise ValueError("main / sub のどちらかのCSVが空です。")

    av = _prefix_asset_columns(df_avax.copy(), "avax")
    bt = _prefix_asset_columns(df_btc.copy(), "btc")
    merged = av.join(bt, how="inner")
    if merged.empty:
        raise ValueError("main / sub の time が一致する行がありません。足種・期間を揃えてください。")

    merged["open"] = pd.to_numeric(merged.get("avax_open"), errors="coerce")
    merged["high"] = pd.to_numeric(merged.get("avax_high"), errors="coerce")
    merged["low"] = pd.to_numeric(merged.get("avax_low"), errors="coerce")
    merged["close"] = pd.to_numeric(merged.get("avax_close"), errors="coerce")
    merged["volume"] = pd.to_numeric(merged.get("avax_volume"), errors="coerce")

    if "avax_close" not in merged.columns:
        merged["avax_close"] = merged["close"]
    if "btc_close" in merged.columns:
        merged["btc_close"] = pd.to_numeric(merged["btc_close"], errors="coerce")
    _copy_unprefixed_aliases(merged, "avax")

    merged = merged.sort_index()
    merged = merged.dropna(subset=["open", "high", "low", "close", "volume", "avax_close", "btc_close"])
    return merged


def load_multi_asset_csv_data(
    asset_files: list[tuple[str, object]],
    interval_label: str | None = None,
    base_symbol: str | None = None,
) -> pd.DataFrame:
    """任意本数の資産CSVを結合（マルチ資産循環用）。Streamlit 版 `_load_multi_asset_csv_data` 同等。"""
    normalized_assets: list[tuple[str, pd.DataFrame]] = []
    for raw_symbol, raw_file in asset_files:
        symbol = str(raw_symbol).strip().upper()
        if not symbol or raw_file is None:
            continue
        df_asset = load_ohlcv_csv_df(raw_file, interval_label=interval_label)
        if df_asset.empty:
            raise ValueError(f"{symbol} のCSVが空です。")
        normalized_assets.append((symbol, df_asset))

    if len(normalized_assets) < 2:
        raise ValueError("マルチ資産循環には2資産以上のCSVが必要です。")

    if base_symbol:
        base_symbol = str(base_symbol).strip().upper()
    else:
        base_symbol = normalized_assets[0][0]

    merged: pd.DataFrame | None = None
    symbol_order: list[str] = []
    for idx, (symbol, df_asset) in enumerate(normalized_assets):
        prefix = _symbol_prefix(symbol, f"asset{idx + 1}")
        symbol_order.append(symbol)
        renamed = _prefix_asset_columns(df_asset.copy(), prefix)
        if merged is None:
            merged = renamed.copy()
        else:
            merged = merged.join(renamed, how="inner")

    if merged is None or merged.empty:
        raise ValueError("マルチ資産CSVの time が一致する行がありません。足種・期間を揃えてください。")

    base_prefix = _symbol_prefix(base_symbol, "base")
    if f"{base_prefix}_close" not in merged.columns:
        base_prefix = _symbol_prefix(symbol_order[0], "asset1")

    _copy_unprefixed_aliases(merged, base_prefix)
    merged["multi_asset_symbols"] = ",".join(symbol_order)

    close_cols = []
    for symbol in symbol_order:
        prefix = _symbol_prefix(symbol, symbol.lower())
        close_col = f"{prefix}_close"
        if close_col in merged.columns:
            close_cols.append(close_col)

    required_cols = ["open", "high", "low", "close", "volume"] + close_cols
    merged = merged.sort_index()
    merged = merged.dropna(subset=[c for c in required_cols if c in merged.columns])
    return merged


def multi_asset_close_cols(symbol_order: list[str]) -> list[str]:
    """マルチ資産の close 列名リスト（_run_single_with_result の multi_asset_cols 用）。

    フォールバックは `asset{i+1}`（load_multi_asset_csv_data / Streamlit版と厳密一致）。
    """
    return [
        f"{_symbol_prefix(str(s), f'asset{i + 1}')}_close"
        for i, s in enumerate(symbol_order)
    ]
