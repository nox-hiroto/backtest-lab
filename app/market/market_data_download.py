# -*- coding: utf-8 -*-
"""
取引所から OHLCV を期間指定でダウンロードする層（UIフレームワーク非依存）。

もともと bot_lab_data.py に Streamlit の st.error / st.spinner を直接
埋め込む形で書かれていたため、Streamlit を同梱しないデスクトップ版から
再利用できなかった。ロジックはそのままに、UIへの通知だけを外に出してある。

  - 失敗は MarketDataError を送出する（旧: st.error して None を返す）
  - 進捗は on_progress コールバックへ渡す（旧: st.spinner）

Streamlit 側は bot_lab_data がこれを包んで従来どおり st.error / st.spinner
を出す。デスクトップ側はそのまま呼び、例外を捕まえてダイアログに出す。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

ProgressCallback = Callable[[str], None]

STEP0_EXCHANGE_OPTIONS = ["Bybit", "Hyperliquid", "Gate.io"]

STEP0_EXCHANGE_FILE_PREFIX = {
    "GMO Coin": "gmocoin",
    "bitbank": "bitbank",
    "Hyperliquid": "hyperliquid",
    "Bybit": "bybit",
    "Gate.io": "gateio",
}

# ラベル -> (APIのinterval表記, 分)
BYBIT_INTERVAL_MAP = {
    "1分": ("1", 1),
    "3分": ("3", 3),
    "5分": ("5", 5),
    "15分": ("15", 15),
    "30分": ("30", 30),
    "1時間": ("60", 60),
    "2時間": ("120", 120),
    "4時間": ("240", 240),
    "日足": ("D", 1440),
}

HYPERLIQUID_INTERVAL_MAP = {
    "1分": ("1m", 1),
    "3分": ("3m", 3),
    "5分": ("5m", 5),
    "15分": ("15m", 15),
    "30分": ("30m", 30),
    "1時間": ("1h", 60),
    "2時間": ("2h", 120),
    "4時間": ("4h", 240),
    "日足": ("1d", 1440),
}

GATEIO_INTERVAL_MAP = {
    "1分": ("1m", 1),
    "5分": ("5m", 5),
    "15分": ("15m", 15),
    "30分": ("30m", 30),
    "1時間": ("1h", 60),
    "4時間": ("4h", 240),
    "日足": ("1d", 1440),
}

EXCHANGE_CATEGORIES = {
    "Bybit": ["linear", "spot", "inverse"],
    "Hyperliquid": [""],
    "Gate.io": ["spot", "futures"],
}

EXCHANGE_SYMBOL_HINT = {
    "Bybit": "例: BTCUSDT / ETHUSDT / SOLUSDT",
    "Hyperliquid": "例: BTC / ETH / SOL（perp 向け）",
    "Gate.io": "例: BTC_USDT / ETH_USDT（現物・先物とも）",
}


class MarketDataError(Exception):
    """データ取得に失敗したことを呼び出し側へ伝える。"""


def _noop(_message: str) -> None:
    pass


_JST = timezone(timedelta(hours=9))


def _to_utc_bounds(start_date, end_date) -> tuple[int, int]:
    # 取得した足は日本時間（JST）に直して _finalize で開始日0時〜終了日24時（JST）に切る。
    # 取りに行く範囲も同じく JST の日付で決めないと、開始日の0〜9時が欠ける。
    start_dt = datetime.combine(start_date, datetime.min.time(), tzinfo=_JST)
    end_dt = datetime.combine(end_date, datetime.max.time(), tzinfo=_JST)
    return int(start_dt.timestamp() * 1000), int(end_dt.timestamp() * 1000)


def _finalize(df: pd.DataFrame | None, start_date, end_date, empty_message: str) -> pd.DataFrame:
    if df is None or df.empty:
        raise MarketDataError(empty_message)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    start_bound = pd.Timestamp(start_date)
    end_bound = pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
    df = df[(df.index >= start_bound) & (df.index <= end_bound)]
    if df.empty:
        raise MarketDataError(empty_message)
    return df


def _to_jst_naive(series: pd.Series, unit: str) -> pd.Series:
    return (
        pd.to_datetime(series, unit=unit, utc=True)
        .dt.tz_convert("Asia/Tokyo")
        .dt.tz_localize(None)
    )


# ══════════════════════════════════════════════════════════════
#  Bybit
# ══════════════════════════════════════════════════════════════
def fetch_bybit_range(
    symbol: str,
    category: str,
    interval_label: str,
    start_date,
    end_date,
    *,
    on_progress: ProgressCallback = _noop,
) -> pd.DataFrame:
    iv_str, iv_min = BYBIT_INTERVAL_MAP.get(interval_label, ("15", 15))
    start_ms, end_ms = _to_utc_bounds(start_date, end_date)
    if end_ms <= start_ms:
        raise MarketDataError("期間指定が不正です。終了日は開始日より後にしてください。")

    symbol_u = (symbol or "").upper().strip()
    if not symbol_u:
        raise MarketDataError("シンボルを入力してください。例: BTCUSDT")

    url = "https://api.bybit.com/v5/market/kline"
    cat = (category or "linear").lower()
    step_ms = max(1, iv_min) * 60_000
    cur_end_ms = end_ms
    chunks: list[pd.DataFrame] = []

    on_progress(f"Bybit から取得中… {symbol_u} {interval_label} {start_date}〜{end_date}")
    guard = 0
    while cur_end_ms >= start_ms and guard < 5000:
        guard += 1
        remaining_bars = int((cur_end_ms - start_ms) // step_ms) + 1
        limit = min(1000, max(1, remaining_bars))
        try:
            resp = requests.get(
                url,
                params={
                    "category": cat,
                    "symbol": symbol_u,
                    "interval": iv_str,
                    "end": int(cur_end_ms),
                    "limit": int(limit),
                },
                timeout=15,
            )
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            raise MarketDataError(f"Bybit API 通信エラー: {exc}") from exc

        if isinstance(payload, dict) and payload.get("retCode", 0) != 0:
            raise MarketDataError(
                f"Bybit API エラー: retCode={payload.get('retCode')} / retMsg={payload.get('retMsg')}"
            )

        rows = (payload.get("result") or {}).get("list") or []
        if not rows:
            break

        rows = sorted(rows, key=lambda x: int(x[0]))
        raw = pd.DataFrame(
            rows, columns=["startTime", "open", "high", "low", "close", "volume", "turnover"]
        )
        for col in ("open", "high", "low", "close", "volume", "turnover"):
            raw[col] = pd.to_numeric(raw[col], errors="coerce")
        raw["time"] = _to_jst_naive(raw["startTime"].astype("int64"), "ms")
        chunk = raw.set_index("time").sort_index()
        chunk = chunk[["open", "high", "low", "close", "volume", "turnover"]].dropna(subset=["close"])
        if not chunk.empty:
            chunks.append(chunk)
            on_progress(f"Bybit から取得中… {sum(len(c) for c in chunks):,} 本")

        oldest_ms = int(raw["startTime"].min())
        next_end_ms = oldest_ms - 1
        if next_end_ms >= cur_end_ms:
            break
        cur_end_ms = next_end_ms
        if len(rows) < int(limit):
            break

    if not chunks:
        raise MarketDataError(
            "データを取得できませんでした。シンボル・期間・足種・カテゴリを確認してください。"
        )
    return _finalize(
        pd.concat(chunks), start_date, end_date,
        "指定期間のデータが0件でした。シンボル・カテゴリ・足種をご確認ください。",
    )


# ══════════════════════════════════════════════════════════════
#  Hyperliquid
# ══════════════════════════════════════════════════════════════
def fetch_hyperliquid_range(
    symbol: str,
    interval_label: str,
    start_date,
    end_date,
    *,
    on_progress: ProgressCallback = _noop,
) -> pd.DataFrame:
    interval_token, interval_minutes = HYPERLIQUID_INTERVAL_MAP.get(interval_label, ("15m", 15))
    coin = (symbol or "").upper().strip()
    if not coin:
        raise MarketDataError("Hyperliquid 用のシンボルを入力してください。例: BTC")

    start_ms, end_ms = _to_utc_bounds(start_date, end_date)
    requested_bars = int((end_ms - start_ms) // (max(1, interval_minutes) * 60_000)) + 1
    if requested_bars > 5000:
        on_progress(
            "Hyperliquid の Candle API は直近5,000本までの制約があります。"
            "長い期間を指定すると直近側に寄ることがあります。"
        )

    url = "https://api.hyperliquid.xyz/info"
    chunks: list[pd.DataFrame] = []
    cur_start_ms = start_ms

    on_progress(f"Hyperliquid から取得中… {coin} {interval_label} {start_date}〜{end_date}")
    guard = 0
    while cur_start_ms <= end_ms and guard < 200:
        guard += 1
        try:
            resp = requests.post(
                url,
                json={
                    "type": "candleSnapshot",
                    "req": {
                        "coin": coin,
                        "interval": interval_token,
                        "startTime": int(cur_start_ms),
                        "endTime": int(end_ms),
                    },
                },
                timeout=20,
            )
            resp.raise_for_status()
            rows = resp.json()
        except Exception as exc:
            raise MarketDataError(f"Hyperliquid API 通信エラー: {exc}") from exc

        if not isinstance(rows, list) or not rows:
            break

        raw = pd.DataFrame(rows)
        if "t" not in raw.columns:
            raise MarketDataError("Hyperliquid API の応答形式が想定と異なります。")

        for col in ("o", "h", "l", "c", "v"):
            raw[col] = pd.to_numeric(raw[col], errors="coerce")
        raw["time"] = _to_jst_naive(raw["t"].astype("int64"), "ms")
        chunk = (
            raw.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
            .set_index("time")
            .sort_index()
        )
        chunk = chunk[["open", "high", "low", "close", "volume"]].dropna(
            subset=["open", "high", "low", "close"]
        )
        if not chunk.empty:
            chunks.append(chunk)
            on_progress(f"Hyperliquid から取得中… {sum(len(c) for c in chunks):,} 本")

        last_start_ms = int(pd.to_numeric(raw["t"], errors="coerce").max())
        next_start_ms = last_start_ms + (max(1, interval_minutes) * 60_000)
        if next_start_ms <= cur_start_ms:
            break
        cur_start_ms = next_start_ms
        if len(raw) < 500:
            break

    if not chunks:
        raise MarketDataError(
            "Hyperliquid からデータを取得できませんでした。シンボル・期間・足種をご確認ください。"
        )
    return _finalize(
        pd.concat(chunks), start_date, end_date,
        "Hyperliquid の指定期間データが0件でした。シンボル・足種をご確認ください。",
    )


# ══════════════════════════════════════════════════════════════
#  Gate.io
# ══════════════════════════════════════════════════════════════
def fetch_gateio_range(
    symbol: str,
    category: str,
    interval_label: str,
    start_date,
    end_date,
    *,
    on_progress: ProgressCallback = _noop,
) -> pd.DataFrame:
    interval_token, interval_minutes = GATEIO_INTERVAL_MAP.get(interval_label, ("15m", 15))
    pair = (symbol or "").upper().strip()
    if not pair:
        raise MarketDataError("Gate.io 用のシンボルを入力してください。例: BTC_USDT")

    if category == "futures":
        pair_param = pair.lower()          # 先物は小文字（API仕様）
        url = "https://api.gateio.ws/api/v4/futures/usdt/candlesticks"
        symbol_key = "contract"
    else:
        pair_param = pair
        url = "https://api.gateio.ws/api/v4/spot/candlesticks"
        symbol_key = "currency_pair"

    start_ms, end_ms = _to_utc_bounds(start_date, end_date)
    start_ts, end_ts = start_ms // 1000, end_ms // 1000
    chunks: list[pd.DataFrame] = []
    cur_start = start_ts
    limit = 1000

    on_progress(f"Gate.io から取得中… {pair} {interval_label} {start_date}〜{end_date}")
    for _ in range(200):
        try:
            resp = requests.get(
                url,
                params={
                    symbol_key: pair_param,
                    "interval": interval_token,
                    "from": cur_start,
                    "to": end_ts,
                    "limit": limit,
                },
                timeout=20,
            )
            resp.raise_for_status()
            rows = resp.json()
        except Exception as exc:
            raise MarketDataError(f"Gate.io API 通信エラー: {exc}") from exc

        if not isinstance(rows, list) or not rows:
            break

        # spot は [t, v, o, h, l, c, ...] の配列、futures は {t, v, o, h, l, c} の辞書
        records = []
        for row in rows:
            if isinstance(row, dict):
                records.append({
                    "t": int(row.get("t", 0)),
                    "open": float(row.get("o", 0)),
                    "high": float(row.get("h", 0)),
                    "low": float(row.get("l", 0)),
                    "close": float(row.get("c", 0)),
                    "volume": float(row.get("v", 0)),
                })
            elif isinstance(row, list) and len(row) >= 6:
                records.append({
                    "t": int(row[0]),
                    "open": float(row[2]),
                    "high": float(row[3]),
                    "low": float(row[4]),
                    "close": float(row[5]),
                    "volume": float(row[1]),
                })
        if not records:
            break

        chunk = pd.DataFrame(records)
        chunk["time"] = _to_jst_naive(chunk["t"], "s")
        chunk = chunk.set_index("time").sort_index()
        chunk = chunk[["open", "high", "low", "close", "volume"]].dropna(
            subset=["open", "high", "low", "close"]
        )
        if not chunk.empty:
            chunks.append(chunk)
            on_progress(f"Gate.io から取得中… {sum(len(c) for c in chunks):,} 本")

        if chunk.empty:
            break
        next_start = int(chunk.index[-1].timestamp()) + (interval_minutes * 60)
        if next_start >= end_ts or len(records) < limit:
            break
        cur_start = next_start

    if not chunks:
        raise MarketDataError(
            "Gate.io からデータを取得できませんでした。\n"
            "シンボル例（現物）: BTC_USDT / ETH_USDT\nシンボル例（先物）: BTC_USDT"
        )
    return _finalize(
        pd.concat(chunks), start_date, end_date,
        "Gate.io の指定期間データが0件でした。シンボル・足種をご確認ください。",
    )


# ══════════════════════════════════════════════════════════════
#  入口
# ══════════════════════════════════════════════════════════════
def fetch_market_data_range(
    exchange_name: str,
    symbol: str,
    category: str,
    interval_label: str,
    start_date,
    end_date,
    *,
    on_progress: ProgressCallback = _noop,
) -> pd.DataFrame:
    """取引所を問わず OHLCV を取得する。失敗時は MarketDataError。"""
    if exchange_name == "Hyperliquid":
        return fetch_hyperliquid_range(
            symbol, interval_label, start_date, end_date, on_progress=on_progress
        )
    if exchange_name == "Gate.io":
        return fetch_gateio_range(
            symbol, category, interval_label, start_date, end_date, on_progress=on_progress
        )
    return fetch_bybit_range(
        symbol, category, interval_label, start_date, end_date, on_progress=on_progress
    )


# ══════════════════════════════════════════════════════════════
#  CSVライブラリの走査と追記（一括補完）
# ══════════════════════════════════════════════════════════════
@dataclass
class CsvFileInfo:
    """既存CSV1件の素性。一覧表示と一括補完の両方で使う。"""

    path: Path
    exchange: str
    category: str
    symbol: str
    interval_label: str
    rows: int
    first_time: str
    last_time: str
    size_bytes: int
    note: str = ""

    @property
    def can_update(self) -> bool:
        return bool(self.exchange and self.symbol and self.interval_label and self.last_time)


# csv_library/<exchange>/<category>/<SYMBOL>_<足種>.csv という並びを前提にする
_EXCHANGE_BY_DIR = {
    "bybit": "Bybit",
    "hyperliquid": "Hyperliquid",
    "gateio": "Gate.io",
    "gate": "Gate.io",
}


def parse_csv_identity(path: Path, root: Path) -> tuple[str, str, str, str]:
    """パスから (取引所, カテゴリ, シンボル, 足種) を推定する。分からない項目は空。"""
    exchange = category = ""
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        parts = path.parts
    for part in parts[:-1]:
        key = part.lower()
        if key in _EXCHANGE_BY_DIR:
            exchange = _EXCHANGE_BY_DIR[key]
        elif key in ("linear", "spot", "inverse", "futures"):
            category = key

    stem = path.stem
    symbol, interval_label = "", ""
    if "_" in stem:
        symbol, _, interval_label = stem.partition("_")
    else:
        symbol = stem
    return exchange, category, symbol.upper(), interval_label


def _count_lines(path: Path) -> int:
    """行数を数える。数十万行のCSVをpandasで開くと遅いので、改行だけ数える。"""
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            total += chunk.count(b"\n")
    return total


def _first_and_last_time(path: Path) -> tuple[str, str]:
    """先頭と末尾の時刻だけを読む（全行パースを避ける）。"""
    with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        header = fh.readline()
        if not header:
            return "", ""
        first_line = fh.readline().strip()
    if not first_line:
        return "", ""

    with path.open("rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        tail = b""
        step = 4096
        while size > 0:
            read_size = min(step, size)
            size -= read_size
            fh.seek(size)
            tail = fh.read(read_size) + tail
            if tail.count(b"\n") >= 2:
                break
        lines = [ln for ln in tail.decode("utf-8", "replace").splitlines() if ln.strip()]
    last_line = lines[-1] if lines else ""
    return first_line.split(",")[0].strip(), last_line.split(",")[0].strip()


def scan_csv_library(root: Path) -> list[CsvFileInfo]:
    """CSVライブラリ配下を走査して一覧を作る。"""
    root = Path(root)
    if not root.exists():
        return []
    out: list[CsvFileInfo] = []
    for path in sorted(root.rglob("*.csv")):
        try:
            exchange, category, symbol, interval = parse_csv_identity(path, root)
            rows = max(0, _count_lines(path) - 1)
            first_time, last_time = _first_and_last_time(path)
            note = ""
            if interval not in BYBIT_INTERVAL_MAP and interval not in HYPERLIQUID_INTERVAL_MAP:
                note = "足種を判別できません"
            elif not exchange:
                note = "取引所を判別できません"
            out.append(
                CsvFileInfo(
                    path=path,
                    exchange=exchange,
                    category=category,
                    symbol=symbol,
                    interval_label=interval,
                    rows=rows,
                    first_time=first_time,
                    last_time=last_time,
                    size_bytes=path.stat().st_size,
                    note=note,
                )
            )
        except Exception as exc:
            out.append(
                CsvFileInfo(
                    path=path, exchange="", category="", symbol="", interval_label="",
                    rows=0, first_time="", last_time="", size_bytes=0,
                    note=f"読み取り失敗: {str(exc)[:60]}",
                )
            )
    return out


def _interval_minutes(interval_label: str) -> int:
    for mapping in (
        BYBIT_INTERVAL_MAP,
        HYPERLIQUID_INTERVAL_MAP,
        GATEIO_INTERVAL_MAP,
    ):
        value = mapping.get(interval_label)
        if value is not None:
            return int(value[1])
    raise MarketDataError(f"未対応の足種です: {interval_label}")


def _last_closed_bar_start(
    interval_label: str,
    *,
    now: datetime | None = None,
) -> pd.Timestamp:
    """現在時刻より前に確定した最後のバー開始時刻をJST-naiveで返す。"""
    minutes = _interval_minutes(interval_label)
    current = pd.Timestamp(now or datetime.now(timezone.utc))
    if current.tzinfo is None:
        current = current.tz_localize("Asia/Tokyo")
    else:
        current = current.tz_convert("Asia/Tokyo")
    local = current.tz_localize(None)
    return local.floor(f"{minutes}min") - pd.Timedelta(minutes=minutes)


def _merge_time_ranges(
    ranges: list[tuple[pd.Timestamp, pd.Timestamp]],
    step: pd.Timedelta,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    merged: list[list[pd.Timestamp]] = []
    for start, end in sorted(ranges, key=lambda item: item[0]):
        if start > end:
            continue
        if not merged or start > merged[-1][1] + step:
            merged.append([start, end])
        elif end > merged[-1][1]:
            merged[-1][1] = end
    return [(item[0], item[1]) for item in merged]


def append_new_rows(
    info: CsvFileInfo,
    *,
    on_progress: ProgressCallback = _noop,
    now: datetime | None = None,
    repair_gaps: bool = True,
    repair_recent_bars: int = 3,
) -> int:
    """
    既存CSVを確定足だけで最新化し、過去の時系列欠損も補完する。

    直近数本は毎回取り直すため、前回未確定のまま保存された足も確定値へ
    置き換わる。戻り値はCSV全体の純増行数。
    """
    if not info.can_update:
        raise MarketDataError(f"{info.path.name}: 取引所・足種を判別できないため更新できません。")

    existing = pd.read_csv(info.path, encoding="utf-8-sig")
    time_col = existing.columns[0]
    existing[time_col] = pd.to_datetime(existing[time_col], errors="coerce")
    existing = existing.dropna(subset=[time_col]).set_index(time_col)
    existing.index.name = "time"
    existing = existing[~existing.index.duplicated(keep="last")].sort_index()
    if existing.empty:
        raise MarketDataError(f"{info.path.name}: 有効な時刻行がありません。")

    cutoff = _last_closed_bar_start(info.interval_label, now=now)
    step = pd.Timedelta(minutes=_interval_minutes(info.interval_label))
    original = existing.copy()
    existing = existing[existing.index <= cutoff]
    if existing.empty:
        raise MarketDataError(f"{info.path.name}: 確定済みの行がありません。")

    ranges: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    recent_bars = max(1, int(repair_recent_bars))
    ranges.append((max(existing.index.min(), existing.index.max() - step * recent_bars), cutoff))

    if repair_gaps and len(existing.index) > 1:
        diffs = existing.index.to_series().diff()
        for position in range(1, len(existing.index)):
            if diffs.iloc[position] <= step:
                continue
            ranges.append(
                (
                    existing.index[position - 1] + step,
                    existing.index[position] - step,
                )
            )

    fresh_frames: list[pd.DataFrame] = []
    for start_ts, end_ts in _merge_time_ranges(ranges, step):
        # fetch_* は日付境界をUTCとして扱う一方、CSV時刻はJST-naive。
        # 前日から要求して正確な時刻範囲で後段フィルタし、JST 00:00-08:55も落とさない。
        query_start = (start_ts - timedelta(days=1)).date()
        query_end = end_ts.date()
        on_progress(
            f"{info.path.name}: {start_ts:%Y-%m-%d %H:%M}〜"
            f"{end_ts:%Y-%m-%d %H:%M} を確認中…"
        )
        fresh = fetch_market_data_range(
            info.exchange,
            info.symbol,
            info.category,
            info.interval_label,
            query_start,
            query_end,
            on_progress=on_progress,
        )
        fresh = fresh[
            (fresh.index >= start_ts)
            & (fresh.index <= end_ts)
            & (fresh.index <= cutoff)
        ]
        if not fresh.empty:
            fresh_frames.append(fresh)

    if not fresh_frames:
        if len(existing) != len(original):
            existing.reset_index().to_csv(info.path, index=False, encoding="utf-8-sig")
        return max(0, len(existing) - len(original))

    fresh = pd.concat(fresh_frames).sort_index()
    fresh = fresh[~fresh.index.duplicated(keep="last")]

    # 既存に無い列（turnover 等）が増減しても壊れないよう、共通列だけで揃える
    common = [c for c in existing.columns if c in fresh.columns]
    if not common:
        raise MarketDataError(f"{info.path.name}: 共通の価格列がありません。")
    # Keep the established CSV order stable, then append newly provided API
    # fields in their source order. Reindexing both sides to this union lets
    # historical rows carry NaN for fields that did not exist yet while the
    # latest duplicate timestamp still uses the freshly fetched row.
    merged_columns = list(existing.columns)
    merged_columns.extend(c for c in fresh.columns if c not in existing.columns)
    existing = existing.reindex(columns=merged_columns)
    fresh = fresh.reindex(columns=merged_columns)

    merged = pd.concat([existing, fresh])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    merged = merged[merged.index <= cutoff]
    added = max(0, len(merged) - len(original))
    if merged.equals(original):
        return 0

    temporary = info.path.with_name(f".{info.path.name}.tmp")
    try:
        merged.reset_index().to_csv(temporary, index=False, encoding="utf-8-sig")
        temporary.replace(info.path)
    finally:
        temporary.unlink(missing_ok=True)
    return added


def build_csv_filename(
    exchange_name: str,
    symbol: str,
    category: str,
    interval_label: str,
    start_date,
    end_date,
) -> str:
    parts = [STEP0_EXCHANGE_FILE_PREFIX.get(exchange_name, "market")]
    if str(category or "").strip():
        parts.append(str(category).strip())
    parts.append(str(symbol).replace("/", "_"))
    parts.append(str(interval_label))
    parts.append(f"{start_date:%Y%m%d}")
    parts.append(f"{end_date:%Y%m%d}")
    return "_".join(parts) + ".csv"
