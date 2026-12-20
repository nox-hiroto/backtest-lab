"""
bot_engine_core.py — BOT Engine のバックテスト計算エンジン（Streamlit 非依存）。

★ ここがバックテスト/最適化ロジックの「唯一の正（single source of truth）」。
  UI（Streamlit）には一切依存しない純粋な計算モジュール。

- 配布用デスクトップアプリ（bot_engine_desktop* .py）はこのモジュールだけで動く。
- Streamlit 版（bot_lab_algo.py / bot_lab_optimizer.py）も、これらの計算関数は
  `from app.market.bot_engine_core import ...` でここを参照する（重複排除済み）。

依存: 標準ライブラリ + numpy / pandas / matplotlib(関数内import) +
      bot_lab_dd_stop, utils（いずれも Streamlit 非依存）。

エンジンロジックを変更する場合はこのファイルを直接編集すること。
（履歴的経緯: 元々は bot_lab_algo から AST 抽出して生成した。現在は逆に
  bot_lab_algo/optimizer 側がここを import している。）
"""
from __future__ import annotations


# ===== imports =====

import ast
import functools
import json
import math
import re
import traceback
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo
import io
import numpy as np
import pandas as pd
from .bot_lab_dd_stop import (
    DD_STOP_STATE_DEAD,
    DD_STOP_STATE_RUNNING,
    DD_STOP_STATE_STOPPED_TRACKING,
    DDStopConfig,
    VirtualBot,
)
from .utils import _calc_rsi
from .bot_engine_contract import defines_entrypoint, require_dataframe_columns
from typing import Any, Callable


# ===== engine (from bot_lab_algo.py) =====

JST = ZoneInfo("Asia/Tokyo")

# Strategy files can refuse an already-running older engine before generating signals.
SUPPORTS_EQUITY_NOTIONAL_UNLIMITED_LOTS = True

PARAM_PATTERN = re.compile(
    r'^\s*(\w+)\s*=\s*(.+?)\s*#\s*PARAM\s*(.*?)$',
    re.MULTILINE
)

def _parse_param_meta(meta_str: str) -> dict:
    """
    'int min=5 max=50 step=1' のような文字列を辞書にパース。
    バグ修正③: 型キーワードなしで 'options=long,short,both' と書いた場合も
    正しく options 型として認識する。
    正しい書き方: # PARAM options options=long,short,both
    省略書き方:   # PARAM options=long,short,both  ← これも対応

    型キーワードを省略したときの既定は float だが、それだけだと
    `PATH = "a/b.csv"  # PARAM label=...` のような文字列パラメータが
    数値扱いになり、UI が 0.0 を渡してしまう。既定を推測できるよう
    `_type_explicit` を残し、既定値を見た最終判定は
    parse_params_from_code 側で行う。
    """
    meta = {}
    tokens = meta_str.strip().split()
    if not tokens:
        return meta

    # 最初のトークンが型キーワードか確認
    first = tokens[0]
    if first in ("int", "float", "bool", "options", "str"):
        meta["type"] = "str" if first == "str" else first
        meta["_type_explicit"] = True
        rest = tokens[1:]
    else:
        # 型キーワードなし → key=value 形式のみ
        rest = tokens
        # options= が含まれていれば options 型と自動判定
        has_options_kv = any(t.startswith("options=") for t in rest)
        meta["type"] = "options" if has_options_kv else "float"
        meta["_type_explicit"] = has_options_kv

    for tok in rest:
        if "=" in tok:
            k, v = tok.split("=", 1)
            meta[k.strip()] = v.strip()

    return meta

def parse_params_from_code(code: str) -> list[dict]:
    """
    コードから # PARAM アノテーション付きの変数を抽出し、
    UI生成に必要な情報リストを返す。
    """
    params = []
    for m in PARAM_PATTERN.finditer(code):
        name     = m.group(1)
        raw_val  = m.group(2).strip()
        meta_str = m.group(3).strip()
        meta     = _parse_param_meta(meta_str)

        # デフォルト値を Python 値として解釈
        try:
            default = ast.literal_eval(raw_val)
        except Exception:
            default = raw_val.strip('"').strip("'")

        param_type = meta.get("type", "float")

        # 型キーワードを書かずに文字列を既定値にした PARAM は、これまで
        # float 扱いになっていた。UI は数値ウィジェットを作り、実行時には
        # float("...") が通らず 0.0 が渡るため、パスや銘柄名を受け取る
        # つもりの PARAM が黙って壊れる。既定値が文字列なら str とみなす。
        if (
            not meta.get("_type_explicit")
            and param_type == "float"
            and isinstance(default, str)
        ):
            param_type = "str"

        # label= があれば日本語ラベルとして使用、なければ変数名をそのまま使用
        label = meta.get("label", name)

        entry = {
            "name":    name,
            "label":   label,
            "default": default,
            "type":    param_type,
            "meta":    meta,
        }

        if param_type in ("int", "float"):
            entry["min"]  = float(meta.get("min",  0))
            entry["max"]  = float(meta.get("max",  100))
            entry["step"] = float(meta.get("step", 1))
        elif param_type == "options":
            entry["options"] = meta.get("options", "").split(",")

        params.append(entry)

    return params

# 画面（STEP2）の設定を上書きする名前。# PARAM が付いていなくても、ファイルの一番外側に
# 定数で書いてあれば、それをアルゴの宣言として扱う（2026-11-26）。
# 以前は # PARAM の行しか読まず、`EXIT_MODE = "signal"` とだけ書いたファイルが
# 画面の既定（利確5%・損切り3%）で決済されていた（次の一括の1,255本がこの形だった）。
DECLARED_SETTING_NAMES = (
    "EXIT_MODE", "EXIT_TYPE", "EXIT_STRATEGY", "TP_PCT", "SL_PCT",
    "POSITION_SIZE_PCT", "POSITION_SIZE_PERCENT", "POSITION_SIZE", "ENTRY_SIZE_PCT", "ENTRY_SIZE",
    "DIRECTION", "TRADE_DIRECTION", "SIDE_MODE", "ENTRY_SIDE_ONLY", "ENTRY_SIDE",
    "ALLOW_SHORT", "ENABLE_SHORT", "ENABLE_SHORT_SIGNALS",
    # 保有中に動く決済（_build_exit_config が読む名前。ATR_PERIOD は指標用にも使われるので入れない）
    "TRAIL_PCT", "TRAILING_STOP_PCT", "TRAIL_ACTIVATE_PCT", "TRAIL_TRIGGER_PCT",
    "BREAKEVEN_TRIGGER_PCT", "BE_TRIGGER_PCT", "MAX_HOLD_BARS", "TIME_EXIT_BARS", "MAX_BARS_HELD",
    "TP_ATR_MULT", "SL_ATR_MULT",
)


def declared_setting_constants(code: str, exclude=()) -> dict[str, Any]:
    """# PARAM の付かない、一番外側の `NAME = 定数` のうち DECLARED_SETTING_NAMES に当たるものを返す。
    exclude（# PARAM で宣言済みの名前）は大文字小文字を無視して除く。読めない書き方（式など）は無視する。"""
    try:
        tree = ast.parse(str(code or "").lstrip("﻿"))
    except SyntaxError:
        return {}
    skip = {str(n).upper() for n in exclude}
    wanted = set(DECLARED_SETTING_NAMES)
    out: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        for t in targets:
            if not isinstance(t, ast.Name) or t.id.upper() not in wanted or t.id.upper() in skip:
                continue
            try:
                val = ast.literal_eval(value)
            except Exception:
                continue
            if isinstance(val, (str, int, float, bool)):
                out[t.id] = val
    return out


def frame_for_algo(df: pd.DataFrame) -> pd.DataFrame:
    """アルゴへ渡す前に、attrs から DataFrame / Series を落とした複製を返す。

    CSV読込時に df.attrs へ market_history_funding_events（DataFrame）が入る。
    attrs は列を取り出した Series にも伝わるので、アルゴ側で

        tr = pd.concat([high - low, ...], axis=1)      # ATR の定番の書き方

    をやると、pandas が attrs 同士を == で比べたところで
    「The truth value of a DataFrame is ambiguous」で落ちる。
    アルゴのコードは何も悪くないのに動かないので、渡す手前で外す。

    market_history_symbol のような文字列・数値の attrs は残す。
    対象銘柄をそこから読むアルゴがあるため、まとめて消してはいけない。
    """
    out = df.copy()
    out.attrs = {
        key: value for key, value in df.attrs.items()
        if not isinstance(value, (pd.DataFrame, pd.Series, pd.Index))
    }
    return out


def execute_algo(code: str, df: pd.DataFrame, params: dict) -> pd.Series:
    """
    アルゴコードを exec して generate_signals(df, params) を呼び出す。
    戻り値: pd.Series(1=買い, -1=売り, 0=なし)
    """
    # BOM（U+FEFF）を自動除去（Windows環境で生成したファイル対策）
    code = code.lstrip("\ufeff")

    # バグ修正: パラメータをコード文字列に挿入せず名前空間に直接渡す。
    # 旧方式（f'{k} = "{v}"' をコード先頭に連結）では、文字列値に
    # 改行・引用符・コードが含まれると任意コード実行になり得た。
    # 新方式では params を __params__ としてサンドボックス外から注入し、
    # コード側では従来通り変数として参照できるよう展開する。
    ns: dict[str, Any] = {
        "pd": pd,
        "np": np,
        "math": math,
        "_calc_rsi": _calc_rsi,
    }
    # params の各値を ns に直接展開（文字列連結を一切しない）
    for k, v in params.items():
        ns[k] = v

    try:
        exec(compile(code, "<algo>", "exec"), ns)
    except Exception as e:
        raise RuntimeError(f"アルゴコードの実行エラー:\n{e}\n\n{traceback.format_exc()}")

    if "generate_signals" not in ns:
        raise ValueError(
            "アルゴファイルに `generate_signals(df, params)` 関数が見つかりません。\n"
            "必ずこの名前の関数を定義してください。"
        )

    require_dataframe_columns(df, ns)

    try:
        signals = ns["generate_signals"](frame_for_algo(df), params)
    except Exception as e:
        raise RuntimeError(f"`generate_signals` 実行エラー:\n{e}\n\n{traceback.format_exc()}")

    if not isinstance(signals, pd.Series):
        raise TypeError(f"generate_signals の戻り値は pd.Series である必要があります（実際: {type(signals)}）")

    # バグ修正①: bool.shift() で dtype が object になる場合の安全変換
    signals = signals.reindex(df.index).fillna(0)
    signals = pd.to_numeric(signals, errors="raise").fillna(0)

    # バックテスト側は sig == 1 / sig == -1 しか見ない。2 や 0.5 を返しても
    # 一致せず、エントリーが一件も起きないまま「シグナル0件」で終わる。
    # 黙って捨てると原因に辿り着けないので、ここで止める。
    extra = sorted(set(pd.unique(signals.to_numpy()).tolist()) - {-1, 0, 1})
    if extra:
        dropped = int(signals.isin(extra).sum())
        raise ValueError(
            "generate_signals は 1（買い）/ -1（売り）/ 0（なし）だけを返してください。\n"
            f"含まれていた値: {extra}（{dropped:,} 本）\n"
            "エンジンは 1 と -1 しか見ないため、この値は取引になりません。\n"
            "強弱を付けたい場合は値ではなく POSITION_SIZE_PCT で調整してください。"
        )
    return signals.astype(int)

# 「建玉を閉じるだけ」を表すシグナル値。
#
# エンジンのシグナルは -1 / 0 / 1 の3つで、どれも「反対を閉じて自分の方向を
# 建てる」動きをする。閉じるだけを指示する手段が無かった。
# リアルタイム検証で on_bar が "close" を返したとき、ドテンにしかできず
# 意図と違う建玉ができてしまうため、専用の値を1つ足した。
#
# 既存アルゴには影響しない。execute_algo は generate_signals の戻り値を
# {-1, 0, 1} に限って検査しており、2 を返すアルゴはそこで止まるため
# そもそも存在し得ない（検査は緩めない）。
# 使うのは、シグナルを直接組み立てて run_backtest へ渡す経路だけ。
#
# 対応するのは通常の単一資産（_run_backtest_independent_legs）のみ。
# レバレッジ・ペアの各モードは未対応。
SIGNAL_CLOSE_ONLY = 2


def _normalize_entry_order_type(entry_order_type: str) -> str:
    _raw = str(entry_order_type or "").strip().lower()
    return "limit" if _raw in {"limit", "指値", "limit_order"} else "market"

def _build_pending_limit_order(
    direction: int,
    placed_idx: int,
    placed_time,
    reference_price: float,
    limit_offset_pct: float,
    *,
    add_to_position: bool = False,
) -> dict | None:
    if direction not in (1, -1):
        return None
    try:
        ref = float(reference_price)
        limit_price = ref * (1.0 + float(limit_offset_pct) / 100.0)
    except Exception:
        return None
    if not math.isfinite(ref) or not math.isfinite(limit_price) or ref <= 0 or limit_price <= 0:
        return None
    return {
        "direction": direction,
        "placed_idx": int(placed_idx),
        "placed_time": placed_time,
        "reference_price": ref,
        "limit_price": limit_price,
        "add_to_position": bool(add_to_position),
    }

def _limit_price_touched(low_price: float, high_price: float, limit_price: float) -> bool:
    try:
        low_v = float(low_price)
        high_v = float(high_price)
        limit_v = float(limit_price)
    except Exception:
        return False
    if not all(math.isfinite(v) for v in (low_v, high_v, limit_v)):
        return False
    lo = min(low_v, high_v)
    hi = max(low_v, high_v)
    return lo <= limit_v <= hi

def _first_nonempty_param(params: dict | None, names: list[str], default: Any = None) -> Any:
    src = params or {}
    for name in names:
        if name not in src:
            continue
        val = src.get(name)
        if isinstance(val, str):
            if val.strip():
                return val.strip()
        elif val is not None:
            return val
    return default

def _param_float_any(params: dict | None, names: list[str], default: float) -> float:
    raw = _first_nonempty_param(params, names, default)
    try:
        return float(raw)
    except Exception:
        return float(default)

def _param_int_any(params: dict | None, names: list[str], default: int) -> int:
    raw = _first_nonempty_param(params, names, default)
    try:
        return int(float(raw))
    except Exception:
        return int(default)

def _param_bool_any(params: dict | None, names: list[str], default: bool = False) -> bool:
    raw = _first_nonempty_param(params, names, default)
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    text = str(raw or "").strip().lower()
    if text in {"1", "true", "yes", "on", "enable", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disable", "disabled", ""}:
        return False
    return bool(default)

def _normalize_exit_mode_value(raw: str) -> str:
    key = str(raw or "").strip().lower()
    mapping = {
        "": "hold",
        "hold": "hold",
        "core_hold": "hold",
        "原則ホールド（決済しない）": "hold",
        "原則ホールド": "hold",
        "tp/sl のみ": "tp_sl",
        "tp/slのみ": "tp_sl",
        "tp_sl": "tp_sl",
        "tpsl": "tp_sl",
        "シグナル決済のみ": "signal",
        "signal": "signal",
        "signal_only": "signal",
        "tp/sl or シグナル（先に来た方）": "tp_sl_or_signal",
        "tp/sl or シグナル": "tp_sl_or_signal",
        "tp_sl_or_signal": "tp_sl_or_signal",
        "or": "tp_sl_or_signal",
        "tp/sl and シグナル（両方満たして決済）": "tp_sl_and_signal",
        "tp/sl and シグナル": "tp_sl_and_signal",
        "tp_sl_and_signal": "tp_sl_and_signal",
        "and": "tp_sl_and_signal",
        "段階利確（複数tpで分割決済）": "staged",
        "段階利確": "staged",
        "staged": "staged",
        "staged_tp": "staged",
        "staged_exit": "staged",
    }
    return mapping.get(key, mapping.get(str(raw or "").strip(), "hold"))

def _normalize_stage_mode_value(raw: str) -> str:
    key = str(raw or "").strip().lower()
    mapping = {
        "": "fixed_tp",
        "fixed": "fixed_tp",
        "fixed_tp": "fixed_tp",
        "fixed_staged": "fixed_tp",
        "固定tp（tp1/tp2/tp3）": "fixed_tp",
        "固定tp": "fixed_tp",
        "倍率起点の繰り返し利確": "repeat_from_multiple",
        "repeat_from_multiple": "repeat_from_multiple",
        "multiple_trigger_repeat": "repeat_from_multiple",
        "repeat_multiple": "repeat_from_multiple",
    }
    return mapping.get(key, mapping.get(str(raw or "").strip(), "fixed_tp"))

def _build_exit_config(
    params: dict | None,
    *,
    prefix: str = "",
    default_exit_mode: str = "tp_sl",
    default_tp_pct: float = 5.0,
    default_sl_pct: float = 3.0,
    defaults: dict | None = None,
) -> dict[str, Any]:
    src = params or {}
    # 画面（STEP2）から来る既定値。アルゴが同名 PARAM を持っていればそちらが勝つ。
    # これが無いと、トレーリング等はアルゴ側に PARAM を書いた人しか使えない。
    _d = defaults or {}
    _dflt = lambda key, fallback: float(_d.get(key, fallback) or fallback)
    _names = lambda *parts: [f"{prefix}{part}" for part in parts]
    has_stage_params = any(
        name in src
        for name in (
            *_names("STAGE_MODE", "STAGE_EXIT_MODE"),
            *_names("TP1_PCT", "TP1", "TP2_PCT", "TP2", "TP3_PCT", "TP3"),
            *_names("TP1_RATIO_PCT", "TP1_RATIO", "TP2_RATIO_PCT", "TP2_RATIO"),
            *_names("STAGE_TRIGGER_MULTIPLE", "TRIGGER_MULTIPLE"),
            *_names("STAGE_STEP_PCT", "STAGE_SELL_RATIO_PCT", "STAGE_SELL_RATIO"),
        )
    )
    exit_mode = _normalize_exit_mode_value(
        _first_nonempty_param(
            src,
            _names("EXIT_MODE", "EXIT_TYPE", "EXIT_STRATEGY"),
            "staged" if has_stage_params else default_exit_mode,
        )
    )
    stage_mode = _normalize_stage_mode_value(
        _first_nonempty_param(src, _names("STAGE_MODE", "STAGE_EXIT_MODE"), "fixed_tp")
    )
    return {
        "exit_mode": exit_mode,
        "stage_mode": stage_mode,
        "tp_pct": max(0.0, _param_float_any(src, _names("TP_PCT", "TP"), default_tp_pct)),
        "sl_pct": max(0.0, _param_float_any(src, _names("SL_PCT", "SL"), default_sl_pct)),
        "tp1_pct": max(0.0, _param_float_any(src, _names("TP1_PCT", "TP1"), 0.0)),
        "tp1_ratio_pct": min(100.0, max(0.0, _param_float_any(src, _names("TP1_RATIO_PCT", "TP1_RATIO"), 33.0))),
        "tp2_pct": max(0.0, _param_float_any(src, _names("TP2_PCT", "TP2"), 0.0)),
        "tp2_ratio_pct": min(100.0, max(0.0, _param_float_any(src, _names("TP2_RATIO_PCT", "TP2_RATIO"), 33.0))),
        "tp3_pct": max(0.0, _param_float_any(src, _names("TP3_PCT", "TP3"), 0.0)),
        "stage_trigger_multiple": max(1.0, _param_float_any(src, _names("STAGE_TRIGGER_MULTIPLE", "TRIGGER_MULTIPLE"), 3.0)),
        "stage_step_pct": max(0.1, _param_float_any(src, _names("STAGE_STEP_PCT"), 10.0)),
        "stage_sell_ratio_pct": min(100.0, max(0.1, _param_float_any(src, _names("STAGE_SELL_RATIO_PCT", "STAGE_SELL_RATIO"), 10.0))),
        "stage_max_steps": max(1, _param_int_any(src, _names("STAGE_MAX_STEPS"), 5)),
        "has_stage_params": has_stage_params,

        # ── 保有中に動く決済（アルゴからは自分の建玉が見えないのでエンジン側で持つ） ──
        # トレーリング: 含み益が発動幅に届いたら、以後は最高値から一定%下で切る。
        # 固定TPだと勝ちトレードを一律で頭打ちにするため、順張りが原理的に不利になる。
        "trail_pct": max(0.0, _param_float_any(
            src, _names("TRAIL_PCT", "TRAILING_STOP_PCT"), _dflt("trail_pct", 0.0))),
        "trail_activate_pct": max(0.0, _param_float_any(
            src, _names("TRAIL_ACTIVATE_PCT", "TRAIL_TRIGGER_PCT"),
            _dflt("trail_activate_pct", 0.0))),
        # 建値ストップ: 含み益が出たら損切りをエントリー価格（＋オフセット）へ寄せる。
        "breakeven_trigger_pct": max(0.0, _param_float_any(
            src, _names("BREAKEVEN_TRIGGER_PCT", "BE_TRIGGER_PCT"),
            _dflt("breakeven_trigger_pct", 0.0))),
        "breakeven_offset_pct": _param_float_any(
            src, _names("BREAKEVEN_OFFSET_PCT", "BE_OFFSET_PCT"),
            _dflt("breakeven_offset_pct", 0.0)),
        # 時間切れ: N本持って決着しなければ手仕舞う。資金を寝かせない。
        "max_hold_bars": max(0, _param_int_any(
            src, _names("MAX_HOLD_BARS", "TIME_EXIT_BARS", "MAX_BARS_HELD"),
            int(_dflt("max_hold_bars", 0)))),

        # ── ATR連動のTP/SL（0なら固定%のまま） ──
        # 固定%だと、静かな時期は届かず荒い時期は即刈られる。
        # エントリー時点のATRを基準に、その時の値幅に合わせた%へ置き換える。
        "atr_period": max(1, _param_int_any(
            src, _names("ATR_EXIT_PERIOD", "ATR_PERIOD"), int(_dflt("atr_period", 14)))),
        "tp_atr_mult": max(0.0, _param_float_any(
            src, _names("TP_ATR_MULT",), _dflt("tp_atr_mult", 0.0))),
        "sl_atr_mult": max(0.0, _param_float_any(
            src, _names("SL_ATR_MULT",), _dflt("sl_atr_mult", 0.0))),

        # 系列そのもの（予測ボラ・サイズ倍率）。PARAM では表せないので
        # defaults からそのまま持ち回る。_param_float_any を通すと壊れる。
        "vol_pct_series": _d.get("vol_pct_series"),
        "size_scale_series": _d.get("size_scale_series"),
    }

def _resolve_position_size_pct(
    params: dict | None,
    *,
    prefix: str = "",
    default_position_size_pct: float = 100.0,
) -> float:
    src = params or {}
    _names = lambda *parts: [f"{prefix}{part}" for part in parts]
    value = _param_float_any(
        src,
        _names("POSITION_SIZE_PCT", "POSITION_SIZE_PERCENT", "POSITION_SIZE",
               "ENTRY_SIZE_PCT", "ENTRY_SIZE"),
        default_position_size_pct,
    )
    return min(100.0, max(0.0, float(value)))


def _resolve_position_size_mode(params: dict | None) -> str:
    mode = str((params or {}).get("POSITION_SIZE_MODE", "margin")).strip().lower()
    if mode not in {"margin", "equity_notional"}:
        raise ValueError("POSITION_SIZE_MODE must be margin or equity_notional")
    return mode


def _validate_account_lot_options(
    params: dict | None, *, leveraged: bool, exit_mode: str | None = None,
) -> str:
    """New sizing/count semantics are explicit opt-ins for independent futures lots."""
    mode = _resolve_position_size_mode(params)
    unlimited = _param_bool_any(params or {}, ["PYRAMIDING_UNLIMITED_ENTRIES"], False)
    if mode == "equity_notional" or unlimited:
        if not leveraged:
            raise ValueError(
                "POSITION_SIZE_MODE=equity_notional / PYRAMIDING_UNLIMITED_ENTRIES "
                "require the legacy single-asset leveraged engine"
            )
        if _normalize_exit_mode_value(exit_mode or "") == "staged":
            raise ValueError(
                "POSITION_SIZE_MODE=equity_notional / PYRAMIDING_UNLIMITED_ENTRIES "
                "do not support staged exits; select independent TP/SL lots"
            )
        # Also validate enabled/cap requirements before dispatch error handlers.
        _build_pyramiding_config(params)
    return mode


def _effective_settings_snapshot(
    *,
    exit_mode: str,
    position_size_pct: float,
    tp_pct: float,
    sl_pct: float,
    allow_short: bool,
    entry_side_only: str,
    taker_fee_rate: float,
    maker_fee_rate: float,
    slippage_pct: float,
) -> dict[str, Any]:
    """エンジンが確定した実行条件を、表示・保存用に一つへまとめる。"""
    normalized_mode = _normalize_exit_mode_value(exit_mode)
    normalized_side = str(entry_side_only or "").strip().lower()
    active_entry_sides: list[str] = []
    if normalized_side != "short":
        active_entry_sides.append("long")
    if allow_short and normalized_side != "long":
        active_entry_sides.append("short")
    tp_sl_active = normalized_mode in {
        "tp_sl", "tp_sl_or_signal", "tp_sl_and_signal", "staged",
    }
    return {
        "exit_mode": normalized_mode,
        "position_size_pct": round(float(position_size_pct), 4),
        # 数値は設定値として保持し、使用有無はtp_sl_activeで判定する。
        "tp_pct": round(float(tp_pct), 4),
        "sl_pct": round(float(sl_pct), 4),
        "tp_sl_active": tp_sl_active,
        "allow_short": bool(allow_short),
        "entry_side_only": normalized_side,
        "active_entry_sides": active_entry_sides,
        "taker_fee_rate": round(float(taker_fee_rate), 10),
        "maker_fee_rate": round(float(maker_fee_rate), 10),
        "slippage_pct": round(float(slippage_pct), 8),
    }


class _AccountExposureCap:
    """Limit new fills by gross marked exposure / equity; never liquidate holdings.

    Prices are the contemporaneous close for market orders and the touched limit
    for resting orders. A later candle close must not size an earlier limit fill.
    """

    def __init__(self, params: dict | None) -> None:
        raw = (params or {}).get("MAX_ACCOUNT_EXPOSURE_MULTIPLE", 0.0)
        try:
            self.multiple = float(raw)
        except (TypeError, ValueError):
            raise ValueError("MAX_ACCOUNT_EXPOSURE_MULTIPLE must be finite and >= 0") from None
        if not math.isfinite(self.multiple) or self.multiple < 0:
            raise ValueError("MAX_ACCOUNT_EXPOSURE_MULTIPLE must be finite and >= 0")
        self.clipped_count = 0
        self.blocked_count = 0
        self.max_observed_multiple = 0.0
        self.over_limit_bar_count = 0

    @staticmethod
    def account_at_mark(capital: float, positions: list[dict], mark: float) -> tuple[float, float]:
        equity, exposure = float(capital), 0.0
        for pos in positions:
            qty = float(pos.get("position_qty", pos.get("qty", 0.0)) or 0.0)
            entry = float(pos.get("entry_price", 0.0) or 0.0)
            direction = int(pos.get("direction", 1) or 1)
            exposure += abs(qty * mark)
            equity += qty * (mark - entry) * direction
        return equity, exposure

    def entry_scale(
        self, *, capital: float, positions: list[dict], mark: float,
        fill_price: float, direction: int, notional: float, entry_fee: float,
        gross_budget: float, min_entry_usd: float,
    ) -> float:
        if self.multiple == 0:
            return 1.0
        values = (capital, mark, fill_price, notional, entry_fee, gross_budget)
        if not all(math.isfinite(value) for value in values) or min(mark, fill_price, notional) <= 0:
            self.blocked_count += 1
            return 0.0
        equity, exposure = self.account_at_mark(capital, positions, mark)
        headroom = self.multiple * equity - exposure
        if not math.isfinite(headroom) or equity <= 0 or headroom <= 0:
            self.blocked_count += 1
            return 0.0
        qty = notional / fill_price
        # Both entry fees and adverse slippage reduce equity immediately.
        equity_cost = entry_fee - qty * (mark - fill_price) * direction
        required_headroom = abs(qty * mark) + self.multiple * equity_cost
        scale = min(1.0, headroom / required_headroom) if required_headroom > 0 else 1.0
        if gross_budget * scale + 1e-9 < min_entry_usd:
            self.blocked_count += 1
            return 0.0
        if scale < 1.0 - 1e-12:
            self.clipped_count += 1
        return max(0.0, scale)

    def observe_close(self, capital: float, positions: list[dict], mark: float) -> None:
        if self.multiple == 0 or not math.isfinite(mark) or mark <= 0:
            return
        equity, exposure = self.account_at_mark(capital, positions, mark)
        ratio = exposure / equity if equity > 0 else (math.inf if exposure > 0 else 0.0)
        self.max_observed_multiple = max(self.max_observed_multiple, ratio)
        if ratio > self.multiple + 1e-10:
            self.over_limit_bar_count += 1

    def add_stats(self, stats: dict, effective_settings: dict) -> None:
        if self.multiple == 0:
            return
        effective_settings["max_account_exposure_multiple"] = self.multiple
        effective_settings["account_exposure_policy"] = "new_entries_only"
        effective_settings["account_exposure_equity_basis"] = "capital_plus_unrealized_pnl"
        stats.update({
            "max_account_exposure_multiple": self.multiple,
            "account_exposure_clipped_count": self.clipped_count,
            "account_exposure_blocked_count": self.blocked_count,
            "max_observed_account_exposure_multiple": self.max_observed_multiple,
            "account_exposure_over_limit_bar_count": self.over_limit_bar_count,
        })


def _entry_side_only(params: dict | None, *, prefix: str = "") -> str:
    """新規建てを許す方向。"long" / "short" / ""（両方）。

    シグナル決済を使う戦略では、決済のつもりの反対シグナルが
    そのまま反対方向の新規建てになってしまう。
    「+1 は決済にだけ使い、新規はショートだけ」といった指定を可能にする。
    """
    src = params or {}
    raw = str(_first_nonempty_param(
        src, [f"{prefix}ENTRY_SIDE_ONLY", f"{prefix}ENTRY_SIDE"], "") or "").strip().lower()
    if raw in _SIDE_LONG:
        return "long"
    if raw in _SIDE_SHORT:
        return "short"
    return ""


_SIDE_LONG = {"long", "long_only", "longonly", "ロング", "買い", "buy"}
_SIDE_SHORT = {"short", "short_only", "shortonly", "ショート", "売り", "sell"}
# 方向とみなすのは、意味が一意に決まる語だけ。
# alternate は check_fixed_interval が「買い→売り→買い」で往復を閉じるために
# 使っており、-1 はショート新規ではなく決済のつもり。両方向と解釈すると
# 往復が2倍のトレードに化けるので、方向の宣言とはみなさない。
# buy_dip / sell_spike のような戦略固有の語も同じ理由で除く。
_SIDE_BOTH = {"both", "long_short", "longshort", "両方", "両建て"}


def _algo_direction_policy(params: dict | None, *, prefix: str = "") -> tuple[str, bool | None]:
    """アルゴが宣言した売買方向を読む。

    戻り値は (新規建てを許す方向, 空売り可否の上書き)。
    上書きが None なら「アルゴは何も言っていない」ので画面の設定に従う。

    方向は戦略そのものなので、アルゴが書いているならそれが正しい。
    以前は画面の「空売りを許可」だけで決めており、DIRECTION="short" と
    宣言したアルゴでもチェックを入れ忘れると1本も取引しなかった。
    しかも DIRECTION はライブラリの92本が使っているのにエンジンは読んでいなかった。

    優先順位は ALLOW_SHORT（明示）> ENTRY_SIDE_ONLY > DIRECTION。
    """
    # PARAM名の大文字小文字はアルゴごとにまちまち（DIRECTION と direction が混在）。
    # 名前の綴りだけで方向が読めなくなるのは事故なので、ここで吸収する。
    src = {str(k).upper(): v for k, v in (params or {}).items()}
    side = _entry_side_only(src, prefix=prefix)

    # 方向を表すPARAM名は library の中で3系統に割れている。
    # DIRECTION(92本) / SIDE_MODE(12本) / ENTRY_SIDE_ONLY(1本)。
    # SIDE_MODE を持つアルゴは generate_signals の中で自前に絞り込み済みで、
    # あとはエンジンが空売りを塞がなければ意図どおりに動く。
    raw_direction = str(_first_nonempty_param(
        src,
        [f"{prefix}DIRECTION", f"{prefix}TRADE_DIRECTION", f"{prefix}SIDE_MODE"],
        "") or "").strip().lower()
    if not side:
        if raw_direction in _SIDE_LONG:
            side = "long"
        elif raw_direction in _SIDE_SHORT:
            side = "short"

    override: bool | None = None
    if side == "long":
        override = False
    elif side == "short":
        override = True
    elif raw_direction in _SIDE_BOTH:
        override = True

    # ALLOW_SHORT を明示しているアルゴが最優先。
    for name in (f"{prefix}ALLOW_SHORT", f"{prefix}ENABLE_SHORT",
                 f"{prefix}ENABLE_SHORT_SIGNALS"):
        if name in src and src.get(name) is not None:
            override = _param_bool_any(src, [name], False)
            break
    return side, override


def _effective_allow_short(params: dict | None, allow_short: bool, *, prefix: str = "") -> bool:
    """アルゴの宣言があればそちらを使い、無ければ画面の設定に従う。"""
    _side, override = _algo_direction_policy(params, prefix=prefix)
    return allow_short if override is None else bool(override)


def _score_sort_key(item: dict) -> float:
    """並べ替え用のスコア。0 を「欠損」と取り違えないための共通処理。

    以前は float(item.get("score", -1e18) or -1e18) と書いていたが、
    Python では 0.0 が偽なので、スコアちょうど 0 の候補が -1e18 に化けて
    最下位へ飛ばされていた。損益ゼロは普通に起きるので実害がある。
    """
    value = item.get("score")
    if value is None:
        return -1e18
    try:
        score = float(value)
        return -math.inf if math.isnan(score) else score
    except (TypeError, ValueError):
        return -1e18


def _build_pyramiding_config(params: dict | None, *, prefix: str = "") -> dict[str, Any]:
    src = params or {}
    _names = lambda *parts: [f"{prefix}{part}" for part in parts]
    enabled = _param_bool_any(
        src,
        _names("PYRAMIDING_ENABLED", "ALLOW_SAME_DIRECTION_ADDS", "AVERAGING_ENABLED", "SCALE_IN_ENABLED"),
        False,
    )
    unlimited = _param_bool_any(src, _names("PYRAMIDING_UNLIMITED_ENTRIES"), False)
    if unlimited:
        if prefix or not enabled:
            raise ValueError("PYRAMIDING_UNLIMITED_ENTRIES requires PYRAMIDING_ENABLED=True")
        if _AccountExposureCap(src).multiple <= 0:
            raise ValueError(
                "PYRAMIDING_UNLIMITED_ENTRIES requires a positive MAX_ACCOUNT_EXPOSURE_MULTIPLE"
            )
    max_entries = 0 if unlimited else max(
        1,
        _param_int_any(
            src,
            _names("PYRAMIDING_MAX_ENTRIES", "MAX_PYRAMID_ENTRIES", "MAX_ENTRY_LEGS"),
            1,
        ),
    )
    add_interval_bars = max(
        0,
        _param_int_any(
            src,
            _names("PYRAMIDING_ADD_INTERVAL_BARS", "ADD_ENTRY_INTERVAL_BARS", "ENTRY_ADD_COOLDOWN_BARS"),
            0,
        ),
    )
    min_entry_usd = max(
        10.0,
        _param_float_any(
            src,
            _names("MIN_ENTRY_USD", "MIN_ENTRY_MARGIN_USD"),
            10.0,
        ),
    )
    return {
        "enabled": bool(enabled and (unlimited or max_entries > 1)),
        "unlimited_entries": bool(unlimited),
        "max_entries": int(max_entries),
        "add_interval_bars": int(add_interval_bars),
        "min_entry_usd": float(min_entry_usd),
    }


def _pyramiding_has_capacity(config: dict[str, Any], current_entries: int) -> bool:
    return bool(config.get("unlimited_entries")) or current_entries < int(config.get("max_entries", 1) or 1)

def _reset_stage_tracking(position: dict[str, Any] | None, exit_cfg: dict[str, Any], *, direction: int, entry_price: float) -> None:
    if not position or str(exit_cfg.get("exit_mode", "") or "") != "staged" or entry_price <= 0:
        return
    trigger_multiple = max(1.0, float(exit_cfg.get("stage_trigger_multiple", 3.0) or 3.0))
    position.update({
        "stage_tp1_done": False,
        "stage_tp2_done": False,
        "stage_tp3_done": False,
        "stage_triggered": False,
        "next_stage_price": entry_price * trigger_multiple if direction == 1 else entry_price / trigger_multiple,
        "stage_steps_done": 0,
    })

def _serialize_position_legs(legs: list[dict[str, Any]] | None) -> str:
    safe_legs: list[dict[str, Any]] = []
    for leg in legs or []:
        if not isinstance(leg, dict):
            continue
        safe_leg: dict[str, Any] = {}
        for key, value in leg.items():
            if isinstance(value, pd.Timestamp):
                safe_leg[key] = value.isoformat()
            elif isinstance(value, datetime):
                safe_leg[key] = value.isoformat()
            elif isinstance(value, float):
                safe_leg[key] = round(value, 10)
            else:
                safe_leg[key] = value
        safe_legs.append(safe_leg)
    return json.dumps(safe_legs, ensure_ascii=False)

def _direction_label(direction: int) -> str:
    return "Long" if int(direction or 1) == 1 else "Short"

def _position_is_open(open_positions: list[dict[str, Any]], target: dict[str, Any] | None) -> bool:
    return any(pos is target for pos in open_positions)

def _drop_position_ref(open_positions: list[dict[str, Any]], target: dict[str, Any] | None) -> None:
    for i, pos in enumerate(open_positions):
        if pos is target:
            open_positions.pop(i)
            return

def _positions_for_direction(open_positions: list[dict[str, Any]], direction: int) -> list[dict[str, Any]]:
    direction_i = int(direction or 0)
    return [pos for pos in open_positions if int(pos.get("direction", 0) or 0) == direction_i]

def _max_last_add_idx_for_direction(open_positions: list[dict[str, Any]], direction: int, default_idx: int) -> int:
    matching = _positions_for_direction(open_positions, direction)
    if not matching:
        return int(default_idx)
    values: list[int] = []
    for pos in matching:
        raw_value = pos.get("last_add_idx")
        if raw_value is None:
            raw_value = pos.get("entry_idx", default_idx)
        try:
            values.append(int(raw_value))
        except Exception:
            values.append(int(default_idx))
    return max(values) if values else int(default_idx)

def _tp_price_for_direction(entry_price: float, tp_pct: float, direction: int) -> float:
    return entry_price * (1 + tp_pct / 100.0) if direction == 1 else entry_price * (1 - tp_pct / 100.0)

def _sl_price_for_direction(entry_price: float, sl_pct: float, direction: int) -> float:
    return entry_price * (1 - sl_pct / 100.0) if direction == 1 else entry_price * (1 + sl_pct / 100.0)

def _tp_hit_for_direction(entry_price: float, tp_pct: float, direction: int, high_price: float, low_price: float) -> tuple[bool, float | None]:
    if tp_pct <= 0:
        return False, None
    tp_price = _tp_price_for_direction(entry_price, tp_pct, direction)
    if direction == 1 and (high_price >= tp_price or math.isclose(high_price, tp_price, rel_tol=2e-15)):
        return True, tp_price
    if direction == -1 and (low_price <= tp_price or math.isclose(low_price, tp_price, rel_tol=2e-15)):
        return True, tp_price
    return False, None

def _sl_hit_for_direction(entry_price: float, sl_pct: float, direction: int, high_price: float, low_price: float) -> tuple[bool, float | None]:
    if sl_pct <= 0:
        return False, None
    sl_price = _sl_price_for_direction(entry_price, sl_pct, direction)
    if direction == 1 and (low_price <= sl_price or math.isclose(low_price, sl_price, rel_tol=2e-15)):
        return True, sl_price
    if direction == -1 and (high_price >= sl_price or math.isclose(high_price, sl_price, rel_tol=2e-15)):
        return True, sl_price
    return False, None

def _atr_pct_series(df: pd.DataFrame, period: int) -> pd.Series:
    """ATR を終値に対する % で返す。TP/SL をその時の値幅に合わせるために使う。"""
    high = pd.to_numeric(df["high"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")
    close = pd.to_numeric(df["close"], errors="coerce")
    prev_close = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = true_range.ewm(alpha=1.0 / max(1, int(period)), min_periods=int(period)).mean()
    return (atr / close.replace(0, np.nan) * 100.0).fillna(0.0)


def _align_series(raw: Any, index) -> np.ndarray | None:
    """外から渡された系列を、df の並びに合わせた配列にする。

    時刻つきなら時刻で合わせる。長さだけ合っているなら順番で合わせる。
    どちらでもなければ使わない（黙って別の足の値を使うより、使わない方が安全）。
    """
    if raw is None:
        return None
    if isinstance(raw, pd.Series):
        if isinstance(raw.index, pd.DatetimeIndex):
            return pd.to_numeric(raw.reindex(index), errors="coerce").to_numpy(dtype=float)
        if len(raw) == len(index):
            return pd.to_numeric(raw, errors="coerce").to_numpy(dtype=float)
        return None
    values = np.asarray(raw, dtype=float)
    return values if len(values) == len(index) else None


def _resolve_vol_series(df: pd.DataFrame, exit_cfg: dict[str, Any]) -> pd.Series | None:
    """TP/SL幅の基準になる値幅(%)の系列。

    exit_cfg["vol_pct_series"] があればそれを使う（予測ボラを想定）。
    無ければ ATR から作る。倍率が両方0なら誰も使わないので作らない。
    """
    uses_mult = (float(exit_cfg.get("tp_atr_mult", 0.0) or 0.0) > 0
                 or float(exit_cfg.get("sl_atr_mult", 0.0) or 0.0) > 0)
    if not uses_mult:
        return None
    provided = _align_series(exit_cfg.get("vol_pct_series"), df.index)
    if provided is not None:
        return pd.Series(provided, index=df.index)
    return _atr_pct_series(df, int(exit_cfg.get("atr_period", 14) or 14))


def _resolve_size_scale(df: pd.DataFrame, exit_cfg: dict[str, Any]) -> np.ndarray | None:
    """バーごとの建玉サイズ倍率。荒れる予測の場面で小さく建てるために使う。"""
    values = _align_series(exit_cfg.get("size_scale_series"), df.index)
    if values is None:
        return None
    # 極端な値で建玉が消えたり膨らんだりしないよう挟む
    return np.clip(np.nan_to_num(values, nan=1.0), 0.0, 5.0)


def _size_scale_at(series: np.ndarray | None, bar_index: int) -> float:
    if series is None or bar_index < 0 or bar_index >= len(series):
        return 1.0
    return float(series[bar_index])


def _bar_open(df, i):
    if "open" not in df:
        return None
    value = float(df["open"].iat[i])
    return value if math.isfinite(value) and value > 0 else None


def _opening_exit(pos, mode, opening, direction, tp, sl, tp_pct, sl_pct, ts, i, close_fn):
    """発注済みの保護注文。足中の前後関係が不明でも始値の到達は先に扱える。"""
    if opening is None or mode not in {"tp_sl", "tp_sl_or_signal", "staged"}:
        return False
    qty = pos.get("position_qty", pos.get("qty", 0.))
    if sl is not None and ((opening - sl) * direction <= 0 or math.isclose(opening, sl, rel_tol=2e-15)):
        return close_fn(pos, qty, opening, f"損切り -{sl_pct:g}%（始値）", ts, i)
    if mode != "staged" and tp is not None and ((opening - tp) * direction >= 0 or math.isclose(opening, tp, rel_tol=2e-15)):
        return close_fn(pos, qty, opening, f"利確 +{tp_pct:g}%（始値）", ts, i)
    return False


def _apply_dynamic_exits(
    pos: dict[str, Any],
    direction: int,
    entry_price: float,
    high_price: float,
    low_price: float,
    close_price: float,
    exit_ts,
    bar_i: int,
    exit_cfg: dict[str, Any],
    close_fn,
    opening: float | None = None,
) -> bool:
    """保有中に動く決済（建値・トレーリング）を評価する。

    アルゴは自分の建玉を見られないので、この手の「持っている間の判断」は
    エンジン側が持つしかない。決済したら True を返す。

    時間切れは足中の全注文を処理してから判定する。建値 → トレーリングの順
    に見る。有利な方を先に採ると成績を甘く見積もることになる。
    """
    if entry_price <= 0:
        return False

    trail_pct = float(exit_cfg.get("trail_pct", 0.0) or 0.0)
    trail_activate = float(exit_cfg.get("trail_activate_pct", 0.0) or 0.0)
    be_trigger = float(exit_cfg.get("breakeven_trigger_pct", 0.0) or 0.0)
    be_offset = float(exit_cfg.get("breakeven_offset_pct", 0.0) or 0.0)
    if trail_pct <= 0 and be_trigger <= 0:
        return False

    # 足の中の順番は分からないので、建玉に不利な順と決める（2026-11-25）：
    #   ロングは 始値 → 安値 → 高値 → 終値、ショートは 始値 → 高値 → 安値 → 終値。
    # 前は「高値で最高値を更新 → 同じ足の安値で、更新した最高値からの幅に触れたら決済」で、
    # 高値が先・安値が後と見なしていた。幅が足の値幅より狭いと毎回ほぼ高値で降りた計算になり、
    # 成績が実際より良く出た（検証ノート15のETH日足 TRAIL 2%で +4,077%・DD 6.9%）。
    # 今は ①前の足までの最高値・発動状態で、この足の不利な側（ロングは安値）を見る
    #      ②この足の有利な側（ロングは高値）で最高値を更新し、発動を判定する
    #      ③更新後の止め値は、終値がそれを越えて戻っていたとき（＝高値の後に通過したのが確実）だけ決済
    worst_price = low_price if direction == 1 else high_price
    best_price = high_price if direction == 1 else low_price
    best_profit_pct = (best_price - entry_price) / entry_price * 100.0 * direction
    qty = lambda: float(pos.get("position_qty", pos.get("qty", 0.0)) or 0.0)  # noqa: E731

    def crossed(level: float, price: float) -> bool:
        return price <= level if direction == 1 else price >= level

    def stop_fill(level):
        return opening if opening is not None and crossed(level, opening) else level

    # 建値ストップ: 一度発動したら、以後は建値割れで切る。
    if be_trigger > 0:
        be_price = entry_price * (1.0 + be_offset / 100.0 * direction)
        be_label = f"建値ストップ（+{be_trigger:g}%到達後）"
        if pos.get("breakeven_armed") and crossed(be_price, worst_price):
            close_fn(pos, qty(), stop_fill(be_price), be_label, exit_ts, bar_i)
            return True
        if not pos.get("breakeven_armed") and best_profit_pct >= be_trigger:
            pos["breakeven_armed"] = True
            if crossed(be_price, close_price):
                close_fn(pos, qty(), be_price, be_label, exit_ts, bar_i)
                return True

    # トレーリング: 発動後は最高値（ショートは最安値）から trail_pct 戻したら切る。
    if trail_pct > 0:
        trail_label = f"トレーリング -{trail_pct:g}%"
        prev_peak = float(pos.get("peak_price", entry_price) or entry_price)
        if pos.get("trail_armed"):
            prev_stop = prev_peak * (1.0 - trail_pct / 100.0 * direction)
            if crossed(prev_stop, worst_price):
                close_fn(pos, qty(), stop_fill(prev_stop), trail_label, exit_ts, bar_i)
                return True
        peak = max(prev_peak, best_price) if direction == 1 else min(prev_peak, best_price)
        pos["peak_price"] = peak
        if not pos.get("trail_armed") and best_profit_pct >= trail_activate:
            pos["trail_armed"] = True
        if pos.get("trail_armed"):
            stop_price = peak * (1.0 - trail_pct / 100.0 * direction)
            if crossed(stop_price, close_price):
                close_fn(pos, qty(), stop_price, trail_label, exit_ts, bar_i)
                return True

    return False


# 決済理由のうち、指値が板に置かれて約定するもの＝メイカー。
# 利確は目標価格に指値を置いて待つので、板を作る側になる。
# 損切り・シグナル・トレーリング・建値・時間切れ・ロスカットは
# 条件が満たされた瞬間に成行で出すので、板を食う側（テイカー）。
_MAKER_EXIT_KEYWORDS = ("利確",)

# 名前に「利確」を含むが実体は成行の決済。除外リストが先に効く。
# 「段階利確SL」は段階利確の途中で損切りに当たったもので、板を食う側。
_TAKER_EXIT_KEYWORDS = ("SL", "損切", "（終値）")


def _is_maker_exit(exit_reason: object) -> bool:
    """この決済がメイカー約定か。

    理由の文字列で判定している。理由を作っているのはこのファイル自身なので
    実用上は安定するが、新しい決済を足したときに分類が漏れやすい。
    tests/desktop/verify_maker_taker.py が、エンジンが出しうる理由を
    すべて列挙して意図どおり分類されるかを確かめている。
    """
    text = str(exit_reason or "")
    if any(word in text for word in _TAKER_EXIT_KEYWORDS):
        return False
    return any(word in text for word in _MAKER_EXIT_KEYWORDS)


def _resolve_fee_rates(fee_rate: float,
                       maker_fee_rate: float | None) -> tuple[float, float]:
    """(メイカー料率, テイカー料率) を返す。

    maker_fee_rate を渡さなければ従来どおり両方同じ。
    指値で入る戦略は、成行と同率で測ると実力より悪く見える。
    """
    taker = float(fee_rate or 0.0)
    maker = taker if maker_fee_rate is None else max(0.0, float(maker_fee_rate))
    return maker, taker


def _apply_slippage(price: float, direction: int, slippage_pct: float, *, is_entry: bool) -> float:
    """約定価格を不利な方向へずらす。

    成行は板を食う。エントリーは想定より不利な価格で入り、決済も不利な価格で
    出るのが実際。手数料と違い、価格そのものがずれるので TP/SL の到達価格や
    建玉数量にも波及する。
    入りは買いなら高く・売りなら安く、出はその逆。
    """
    if not slippage_pct or price <= 0:
        return float(price)
    rate = float(slippage_pct) / 100.0
    sign = 1.0 if is_entry else -1.0
    return float(price) * (1.0 + rate * sign * float(direction))


def _resolve_tp_sl(
    entry_price: float,
    tp_hit: bool, tp_price: float | None,
    sl_hit: bool, sl_price: float | None,
) -> tuple[bool, float | None, bool, float | None]:
    """
    バグ修正: TP と SL が同一バーで両方ヒットした場合、
    エントリー価格に距離が近い方（先に到達したはず）を優先する。
    どちらか一方だけの場合はそのまま返す。
    """
    if tp_hit and sl_hit and tp_price is not None and sl_price is not None:
        tp_dist = abs(tp_price - entry_price)
        sl_dist = abs(sl_price - entry_price)
        if sl_dist <= tp_dist or math.isclose(sl_price, entry_price - (tp_price - entry_price), rel_tol=2e-15):
            # SL の方がエントリーに近い → SL を優先
            return False, None, True, sl_price
        else:
            # TP の方がエントリーに近い → TP を優先
            return True, tp_price, False, None
    return tp_hit, tp_price, sl_hit, sl_price

def _and_signal_fill(
    line_price: float, high_price: float, low_price: float, close_price: float, reason: str,
) -> tuple[float, str]:
    """「TP/SL かつシグナル」決済の約定価格と決済理由。

    この決済はシグナルが出た足でしか閉じないので、TP/SL の線はそれより前の足で
    越えていることがある。_tp_hit / _sl_hit_for_direction は「安値≦線」「高値≧線」で
    当たりを判定するため、足全体が線の向こうにあっても当たりになる。そのまま線の
    価格で約定させると、その足で一度も付けていない値段で決済したことになり、
    損切りは浅く・利確は小さく記録される（BTC 1時間足で、終値−26%の損失が
    −2%と記録されていた）。

    合図が確定するのは終値。線は条件判定だけに使い、同じ足の過去の
    タッチで決済しない。旧エンジンの成行モデルにそろえて終値を使う。
    """
    return close_price, f"{reason}（終値）"


def _run_backtest_independent_legs(
    df: pd.DataFrame,
    signals: pd.Series,
    initial_capital: float = 10000.0,
    position_size_pct: float = 100.0,
    tp_pct: float = 5.0,
    sl_pct: float = 3.0,
    exit_mode: str = "tp_sl",
    allow_short: bool = False,
    fee_rate: float = 0.0,
    entry_order_type: str = "market",
    limit_offset_pct: float = 0.0,
    limit_timeout_bars: int = 0,
    algo_params: dict | None = None,
    slippage_pct: float = 0.0,
    exit_defaults: dict | None = None,
    maker_fee_rate: float | None = None,
) -> dict:
    _validate_account_lot_options(algo_params, leveraged=False)
    order_type = _normalize_entry_order_type(entry_order_type)
    timeout_bars = max(0, int(limit_timeout_bars or 0))
    slippage_pct = max(0.0, float(slippage_pct or 0.0))
    maker_rate, taker_rate = _resolve_fee_rates(fee_rate, maker_fee_rate)
    capital = float(initial_capital)
    trades: list[dict] = []
    equity_curve: list[tuple] = []
    snapshots: list[dict[str, Any]] = []
    positions: list[dict[str, Any]] = []
    pending_order: dict | None = None
    total_fee_paid = 0.0
    limit_order_placed_count = 0
    limit_order_filled_count = 0
    limit_order_expired_count = 0
    limit_order_replaced_count = 0
    bar_events: list[dict[str, Any]] = []

    exit_cfg = _build_exit_config(
        algo_params,
        prefix="",
        default_exit_mode=exit_mode,
        default_tp_pct=tp_pct,
        default_sl_pct=sl_pct,
        defaults=exit_defaults,
    )
    position_size_pct = _resolve_position_size_pct(
        algo_params,
        default_position_size_pct=position_size_pct,
    )
    pyramiding_cfg = _build_pyramiding_config(algo_params)
    exposure_cap = _AccountExposureCap(algo_params)
    entry_side_only, _short_override = _algo_direction_policy(algo_params)
    # 方向は戦略そのもの。アルゴが DIRECTION 等で宣言しているなら、
    # 画面の「空売りを許可」ではなくそちらに従う。
    allow_short = _effective_allow_short(algo_params, allow_short)

    def _entry_direction(sig_value: int) -> int:
        """このシグナルで新規建てするなら、その方向。しないなら0。"""
        if sig_value == SIGNAL_CLOSE_ONLY:
            return 0
        if sig_value == 1 and entry_side_only != "short":
            return 1
        if sig_value == -1 and allow_short and entry_side_only != "long":
            return -1
        return 0

    pyramiding_add_count = 0
    pyramiding_skip_min_entry_count = 0
    max_entry_leg_count = 0
    resolved_exit_mode = str(exit_cfg.get("exit_mode", exit_mode) or exit_mode)
    uses_staged_exit = resolved_exit_mode == "staged"

    close = pd.to_numeric(df["close"], errors="coerce")
    high = pd.to_numeric(df["high"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")

    # ATR連動のTP/SLを使うときだけ計算する。使わないなら丸ごと省く。
    # 外から予測ボラを渡されていればそれを使う。渡されなければ ATR。
    # 「いまのATR」と「これからの予測ボラ」は別の情報なので差し替えられるようにする。
    atr_pct_series = _resolve_vol_series(df, exit_cfg)
    size_scale_series = _resolve_size_scale(df, exit_cfg)

    def _exit_widths(pos: dict[str, Any]) -> tuple[float, float]:
        """この建玉に使うTP幅・SL幅(%)。ATR連動ならエントリー時の値を使う。"""
        return (
            float(pos.get("tp_pct_used", exit_cfg.get("tp_pct", tp_pct)) or 0.0),
            float(pos.get("sl_pct_used", exit_cfg.get("sl_pct", sl_pct)) or 0.0),
        )

    def _signal_exit_hit(direction: int, sig_value: int) -> bool:
        if sig_value == SIGNAL_CLOSE_ONLY:
            return True
        return (sig_value == -1 and direction == 1) or (sig_value == 1 and direction == -1)

    def _available_entry_usd() -> float:
        used_usd = sum(float(pos.get("position_usd", 0.0) or 0.0) for pos in positions)
        return max(0.0, float(capital) - used_usd)

    def _calc_spot_entry_values(bar_index: int, mark: float, direction: int) -> tuple[float, float, float]:
        min_entry_usd = float(pyramiding_cfg.get("min_entry_usd", 10.0) or 10.0)
        available_entry_usd = _available_entry_usd()
        if available_entry_usd + 1e-9 < min_entry_usd:
            return 0.0, 0.0, 0.0
        # バーごとの倍率。荒れる予測の場面で建玉を小さくするために使う。
        scale = _size_scale_at(size_scale_series, bar_index)
        if position_size_pct <= 0 or scale <= 0:
            return 0.0, 0.0, 0.0
        target_alloc = max(float(capital) * position_size_pct * scale / 100.0,
                           min_entry_usd)
        gross_alloc = min(target_alloc, available_entry_usd)
        # 指値で待って約定するならメイカー、成行ならテイカー
        entry_fee = gross_alloc * (maker_rate if order_type == "limit" else taker_rate)
        pos_usd = gross_alloc - entry_fee
        if pos_usd <= 1e-12:
            return 0.0, 0.0, 0.0
        scale = exposure_cap.entry_scale(
            capital=capital, positions=positions, mark=mark,
            fill_price=mark if order_type == "limit" else _apply_slippage(mark, direction, slippage_pct, is_entry=True),
            direction=direction, notional=pos_usd, entry_fee=entry_fee,
            gross_budget=gross_alloc, min_entry_usd=min_entry_usd,
        )
        if scale != 1.0:
            return gross_alloc * scale, entry_fee * scale, pos_usd * scale
        return gross_alloc, entry_fee, pos_usd

    def _make_position(
        entry_idx: int,
        entry_ts,
        entry_price: float,
        pos_usd: float,
        direction: int,
        entry_fee: float,
        order_label: str,
        signal_ts,
        wait_bars: int,
    ) -> dict[str, Any]:
        if order_type != "limit":
            entry_price = _apply_slippage(entry_price, direction, slippage_pct, is_entry=True)
        pos_qty = (pos_usd / entry_price) if entry_price else 0.0
        leg = {
            "entry_idx": entry_idx,
            "entry_time": entry_ts,
            "signal_time": signal_ts,
            "entry_wait_bars": wait_bars,
            "entry_price": entry_price,
            "position_usd": pos_usd,
            "qty": pos_qty,
            "open_usd": pos_usd,
            "open_qty": pos_qty,
            "entry_fee": entry_fee,
            "entry_order_type": order_label,
        }
        pos = {
            "entry_idx": entry_idx,
            "entry_time": entry_ts,
            "signal_time": signal_ts,
            "entry_wait_bars": wait_bars,
            "entry_price": entry_price,
            "position_usd": pos_usd,
            "position_qty": pos_qty,
            "initial_qty": pos_qty,
            "direction": direction,
            "entry_fee": entry_fee,
            "entry_fee_remaining": entry_fee,
            "entry_order_type": order_label,
            "legs": [leg],
            "leg_count": 1,
            "last_add_idx": entry_idx,
            "last_add_time": entry_ts,
            # トレーリングの基準。決済まで建玉ごとに持ち回る。
            "peak_price": entry_price,
            "trail_armed": False,
            "breakeven_armed": False,
        }
        # TP/SL幅は建玉ごとに固める。ATR連動のとき、保有中にATRが動いても
        # 途中で損切り幅が動くのはおかしいため、エントリー時点の値で固定する。
        tp_used = float(exit_cfg.get("tp_pct", tp_pct) or 0.0)
        sl_used = float(exit_cfg.get("sl_pct", sl_pct) or 0.0)
        if atr_pct_series is not None and 0 <= entry_idx < len(atr_pct_series):
            atr_now = float(atr_pct_series.iloc[entry_idx] or 0.0)
            if atr_now > 0:
                tp_mult = float(exit_cfg.get("tp_atr_mult", 0.0) or 0.0)
                sl_mult = float(exit_cfg.get("sl_atr_mult", 0.0) or 0.0)
                if tp_mult > 0:
                    tp_used = atr_now * tp_mult
                if sl_mult > 0:
                    sl_used = atr_now * sl_mult
        pos["tp_pct_used"] = tp_used
        pos["sl_pct_used"] = sl_used
        if uses_staged_exit:
            _reset_stage_tracking(pos, exit_cfg, direction=direction, entry_price=entry_price)
        return pos

    def _register_position(pos: dict[str, Any], *, add_to_position: bool, reason: str) -> None:
        nonlocal pyramiding_add_count, max_entry_leg_count

        positions.append(pos)
        direction = int(pos.get("direction", 1) or 1)
        if add_to_position:
            pyramiding_add_count += 1
        max_entry_leg_count = max(max_entry_leg_count, len(_positions_for_direction(positions, direction)))
        bar_events.append({
            "type": "entry",
            "time": pd.Timestamp(pos["entry_time"]).isoformat() if pos.get("entry_time") is not None else "",
            "direction": _direction_label(direction),
            "entry_time": pd.Timestamp(pos["entry_time"]).isoformat() if pos.get("entry_time") is not None else "",
            "entry_price": round(float(pos.get("entry_price", 0.0) or 0.0), 6),
            "position_usd": round(float(pos.get("position_usd", 0.0) or 0.0), 4),
            "reason": reason,
        })

    def _close_position_qty(target_pos: dict[str, Any], qty_to_close: float, exit_price: float, exit_reason: str, exit_ts, bar_i: int) -> bool:
        nonlocal capital, total_fee_paid, bar_events

        if not _position_is_open(positions, target_pos) or exit_price <= 0:
            return False
        current_qty = float(target_pos.get("position_qty", 0.0) or 0.0)
        if current_qty <= 0:
            _drop_position_ref(positions, target_pos)
            return False

        qty = min(max(float(qty_to_close), 0.0), current_qty)
        if qty <= 1e-12:
            return False

        direction = int(target_pos.get("direction", 1) or 1)
        if not _is_maker_exit(exit_reason):
            exit_price = _apply_slippage(exit_price, direction, slippage_pct, is_entry=False)
        entry_price = float(target_pos.get("entry_price", 0.0) or 0.0)
        position_usd = float(target_pos.get("position_usd", 0.0) or 0.0)
        qty_share = qty / current_qty if current_qty > 0 else 0.0
        usd_share = position_usd * qty_share
        legs_snapshot = [dict(leg) for leg in (target_pos.get("legs") or []) if isinstance(leg, dict)]
        entry_leg_count = max(1, len(legs_snapshot))
        gross_pnl_usd = (exit_price - entry_price) * qty * direction
        exit_notional = abs(qty * exit_price)
        # 利確は指値が約定するのでメイカー。損切り・シグナル等は成行でテイカー。
        exit_fee = exit_notional * (maker_rate if _is_maker_exit(exit_reason)
                                    else taker_rate)
        total_fee_paid += exit_fee
        pnl_usd = gross_pnl_usd - exit_fee
        capital += pnl_usd

        entry_fee_remaining = float(target_pos.get("entry_fee_remaining", target_pos.get("entry_fee", 0.0)) or 0.0)
        entry_fee_share = entry_fee_remaining * qty_share
        # 口座は建てた時に控除済み。明細には今回の数量分だけ配賦する。
        pnl_usd -= entry_fee_share
        pnl_pct = 100 * pnl_usd / (usd_share + entry_fee_share)
        bars_held = bar_i - int(target_pos.get("entry_idx", bar_i))
        trades.append({
            "entry_time": target_pos["entry_time"],
            "exit_time": exit_ts,
            "direction": _direction_label(direction),
            "entry_order_type": target_pos.get("entry_order_type", "成行"),
            "signal_time": target_pos.get("signal_time", target_pos.get("entry_time")),
            "entry_wait_bars": int(target_pos.get("entry_wait_bars", 0)),
            "entry_price": round(entry_price, 6),
            "avg_entry_price": round(entry_price, 6),
            "exit_price": round(exit_price, 6),
            "entry_leg_count": entry_leg_count,
            "entry_total_qty": round(current_qty, 8),
            "entry_total_usd": round(position_usd, 4),
            "entry_legs_json": _serialize_position_legs(legs_snapshot),
            "pnl_pct": round(pnl_pct, 4),
            "pnl_usd": round(pnl_usd, 4),
            "bars_held": bars_held,
            "exit_reason": exit_reason,
            "fee_usd": round(entry_fee_share + exit_fee, 4),
        })
        bar_events.append({
            "type": "exit",
            "time": pd.Timestamp(exit_ts).isoformat() if exit_ts is not None else "",
            "direction": _direction_label(direction),
            "entry_time": pd.Timestamp(target_pos["entry_time"]).isoformat() if target_pos.get("entry_time") is not None else "",
            "exit_time": pd.Timestamp(exit_ts).isoformat() if exit_ts is not None else "",
            "entry_price": round(entry_price, 6),
            "exit_price": round(exit_price, 6),
            "pnl_pct": round(pnl_pct, 4),
            "pnl_usd": round(pnl_usd, 4),
            "bars_held": bars_held,
            "reason": exit_reason,
        })

        remaining_qty = current_qty - qty
        if remaining_qty <= 1e-12:
            _drop_position_ref(positions, target_pos)
        else:
            target_pos["position_qty"] = remaining_qty
            target_pos["position_usd"] = max(0.0, position_usd - usd_share)
            target_pos["entry_fee_remaining"] = max(0.0, entry_fee_remaining - entry_fee_share)
            for leg in target_pos.get("legs") or []:
                if not isinstance(leg, dict):
                    continue
                leg["open_qty"] = max(0.0, float(leg.get("open_qty", leg.get("qty", 0.0)) or 0.0) * (1.0 - qty_share))
                leg["open_usd"] = max(0.0, float(leg.get("open_usd", leg.get("position_usd", 0.0)) or 0.0) * (1.0 - qty_share))
        return True

    for i, idx in enumerate(df.index):
        bar_events = []
        close_price = float(close.iloc[i])
        high_price = float(high.iloc[i])
        low_price = float(low.iloc[i])
        sig = int(signals.iloc[i]) if i < len(signals) else 0

        if math.isnan(close_price):
            equity_curve.append((idx, round(capital, 4)))
            snapshots.append({
                "bar_index": i,
                "time": pd.Timestamp(idx).isoformat() if idx is not None else "",
                "capital": round(capital, 4),
                "equity": round(capital, 4),
                "open_positions": [],
                "last_event": None,
                "events": [],
            })
            continue

        for pos in list(positions):
            if not _position_is_open(positions, pos):
                continue

            direction = int(pos.get("direction", 1) or 1)
            entry_price = float(pos.get("entry_price", 0.0) or 0.0)
            signal_hit = _signal_exit_hit(direction, sig)
            pos_tp_pct, pos_sl_pct = _exit_widths(pos)
            tp_hit, tp_price = _tp_hit_for_direction(entry_price, pos_tp_pct, direction, high_price, low_price)
            sl_hit, sl_price = _sl_hit_for_direction(entry_price, pos_sl_pct, direction, high_price, low_price)

            # ── 保有中に動く決済。TP/SL より先に見る ──
            # 建値・トレーリングは「損切りを引き上げる」動きなので、
            # 元のSLより手前で当たる。先に評価しないと元のSLに食われる。
            opening = _bar_open(df, i)
            if _opening_exit(pos, resolved_exit_mode, opening, direction, tp_price, sl_price,
                             pos_tp_pct, pos_sl_pct, idx, i, _close_position_qty):
                continue
            if _apply_dynamic_exits(pos, direction, entry_price, high_price, low_price,
                                    close_price, idx, i, exit_cfg, _close_position_qty, opening):
                continue

            if uses_staged_exit:
                stage_mode = str(exit_cfg.get("stage_mode", "fixed_tp") or "fixed_tp")
                if stage_mode == "repeat_from_multiple":
                    trigger_multiple = max(1.0, float(exit_cfg.get("stage_trigger_multiple", 3.0) or 3.0))
                    step_pct = max(0.1, float(exit_cfg.get("stage_step_pct", 10.0) or 10.0))
                    sell_ratio_pct = min(100.0, max(0.1, float(exit_cfg.get("stage_sell_ratio_pct", 10.0) or 10.0)))
                    max_steps = max(1, int(exit_cfg.get("stage_max_steps", 5) or 5))
                    trigger_price = entry_price * trigger_multiple if direction == 1 else entry_price / trigger_multiple
                    trigger_hit = high_price >= trigger_price if direction == 1 else low_price <= trigger_price
                    if not pos.get("stage_triggered") and trigger_hit:
                        pos["stage_triggered"] = True
                        if not pos.get("next_stage_price"):
                            pos["next_stage_price"] = trigger_price
                    if pos.get("stage_triggered"):
                        while _position_is_open(positions, pos) and int(pos.get("stage_steps_done", 0) or 0) < max_steps:
                            next_stage_price = float(pos.get("next_stage_price", trigger_price) or trigger_price)
                            stage_hit = high_price >= next_stage_price if direction == 1 else low_price <= next_stage_price
                            if not stage_hit:
                                break
                            step_no = int(pos.get("stage_steps_done", 0) or 0) + 1
                            close_qty = min(
                                float(pos.get("position_qty", 0.0) or 0.0),
                                float(pos.get("initial_qty", 0.0) or 0.0) * sell_ratio_pct / 100.0,
                            )
                            if close_qty <= 1e-12:
                                close_qty = float(pos.get("position_qty", 0.0) or 0.0)
                            _close_position_qty(pos, close_qty, next_stage_price, f"段階利確 {trigger_multiple:.2f}x後 {step_no}/{max_steps}", idx, i)
                            if not _position_is_open(positions, pos):
                                break
                            pos["stage_steps_done"] = step_no
                            pos["next_stage_price"] = next_stage_price * (1 + step_pct / 100.0) if direction == 1 else next_stage_price * (1 - step_pct / 100.0)
                else:
                    stage_defs = [
                        ("stage_tp1_done", float(exit_cfg.get("tp1_pct", 0.0) or 0.0), float(exit_cfg.get("tp1_ratio_pct", 0.0) or 0.0), False, 1),
                        ("stage_tp2_done", float(exit_cfg.get("tp2_pct", 0.0) or 0.0), float(exit_cfg.get("tp2_ratio_pct", 0.0) or 0.0), False, 2),
                        ("stage_tp3_done", float(exit_cfg.get("tp3_pct", 0.0) or 0.0), 100.0, True, 3),
                    ]
                    stage_defs.sort(key=lambda item: item[1])
                    for stage_flag, stage_pct, stage_ratio_pct, close_all, stage_no in stage_defs:
                        if not _position_is_open(positions, pos):
                            break
                        if stage_pct <= 0 or pos.get(stage_flag):
                            continue
                        stage_hit, stage_price = _tp_hit_for_direction(entry_price, stage_pct, direction, high_price, low_price)
                        if not stage_hit or stage_price is None:
                            continue
                        pos[stage_flag] = True
                        if close_all:
                            close_qty = float(pos.get("position_qty", 0.0) or 0.0)
                        else:
                            close_qty = min(
                                float(pos.get("position_qty", 0.0) or 0.0),
                                float(pos.get("initial_qty", 0.0) or 0.0) * max(0.0, stage_ratio_pct) / 100.0,
                            )
                        if close_qty > 1e-12:
                            _close_position_qty(pos, close_qty, stage_price, f"段階利確 TP{stage_no}", idx, i)

                if _position_is_open(positions, pos):
                    stage_sl_hit, stage_sl_price = _sl_hit_for_direction(entry_price, pos_sl_pct, direction, high_price, low_price)
                    if stage_sl_hit and stage_sl_price is not None:
                        _close_position_qty(pos, float(pos.get("position_qty", 0.0) or 0.0), stage_sl_price, f"段階利確SL -{pos_sl_pct:g}%", idx, i)
            else:
                tp_hit, tp_price, sl_hit, sl_price = _resolve_tp_sl(entry_price, tp_hit, tp_price, sl_hit, sl_price)
                close_qty = float(pos.get("position_qty", 0.0) or 0.0)
                if resolved_exit_mode == "tp_sl":
                    if tp_hit and tp_price is not None:
                        _close_position_qty(pos, close_qty, tp_price, f"利確 +{pos_tp_pct:g}%", idx, i)
                    elif sl_hit and sl_price is not None:
                        _close_position_qty(pos, close_qty, sl_price, f"損切り -{pos_sl_pct:g}%", idx, i)
                elif resolved_exit_mode == "signal":
                    if signal_hit:
                        _close_position_qty(pos, close_qty, close_price, "シグナル決済", idx, i)
                elif resolved_exit_mode == "tp_sl_or_signal":
                    if tp_hit and tp_price is not None:
                        _close_position_qty(pos, close_qty, tp_price, f"利確 +{pos_tp_pct:g}%", idx, i)
                    elif sl_hit and sl_price is not None:
                        _close_position_qty(pos, close_qty, sl_price, f"損切り -{pos_sl_pct:g}%", idx, i)
                    elif signal_hit:
                        _close_position_qty(pos, close_qty, close_price, "シグナル決済", idx, i)
                elif resolved_exit_mode == "tp_sl_and_signal":
                    if signal_hit and tp_hit and tp_price is not None:
                        _close_position_qty(pos, close_qty, *_and_signal_fill(
                            tp_price, high_price, low_price, close_price,
                            f"利確 +{pos_tp_pct:g}% + シグナル"), idx, i)
                    elif signal_hit and sl_hit and sl_price is not None:
                        _close_position_qty(pos, close_qty, *_and_signal_fill(
                            sl_price, high_price, low_price, close_price,
                            f"損切り -{pos_sl_pct:g}% + シグナル"), idx, i)

            # 足中の決済より後。段階利確済みなら残りだけを終値で閉じる。
            limit = int(exit_cfg.get("max_hold_bars", 0) or 0)
            if limit > 0 and i - int(pos["entry_idx"]) >= limit and _position_is_open(positions, pos):
                _close_position_qty(pos, pos.get("position_qty", pos.get("qty", 0.)),
                                    close_price, f"時間切れ {limit}本", idx, i)

        if positions and pyramiding_cfg.get("enabled") and order_type == "market":
            signal_direction = _entry_direction(sig)
            matching_positions = _positions_for_direction(positions, signal_direction) if signal_direction != 0 else []
            current_legs = len(matching_positions)
            last_add_idx = _max_last_add_idx_for_direction(positions, signal_direction, i)
            can_add = (
                signal_direction != 0
                and bool(matching_positions)
                and current_legs < int(pyramiding_cfg.get("max_entries", 1) or 1)
                and (i - last_add_idx) >= int(pyramiding_cfg.get("add_interval_bars", 0) or 0)
            )
            if can_add:
                gross_alloc, entry_fee, pos_usd = _calc_spot_entry_values(i, close_price, signal_direction)
                if gross_alloc <= 0 or pos_usd <= 0:
                    pyramiding_skip_min_entry_count += 1
                else:
                    total_fee_paid += entry_fee
                    capital -= entry_fee
                    _register_position(
                        _make_position(
                            entry_idx=i,
                            entry_ts=idx,
                            entry_price=close_price,
                            pos_usd=pos_usd,
                            direction=signal_direction,
                            entry_fee=entry_fee,
                            order_label="成行",
                            signal_ts=idx,
                            wait_bars=0,
                        ),
                        add_to_position=True,
                        reason="同方向積み増し",
                    )

        if pending_order is not None and i > int(pending_order.get("placed_idx", -1)):
            pending = dict(pending_order)
            is_add_order = bool(pending.get("add_to_position", False))
            pending_direction = int(pending.get("direction", 0) or 0)
            matching_positions = _positions_for_direction(positions, pending_direction) if pending_direction != 0 else []
            if is_add_order and not matching_positions:
                pending_order = None
            elif positions and not is_add_order:
                pending_order = None

            if pending_order is not None:
                limit_price = float(pending.get("limit_price", close_price) or close_price)
                if _limit_price_touched(low_price, high_price, limit_price):
                    gross_alloc, entry_fee, pos_usd = _calc_spot_entry_values(i, limit_price, pending_direction)
                    pending_order = None
                    if gross_alloc <= 0 or pos_usd <= 0:
                        pyramiding_skip_min_entry_count += 1
                    else:
                        total_fee_paid += entry_fee
                        capital -= entry_fee
                        _register_position(
                            _make_position(
                                entry_idx=i,
                                entry_ts=idx,
                                entry_price=limit_price,
                                pos_usd=pos_usd,
                                direction=pending_direction,
                                entry_fee=entry_fee,
                                order_label="指値",
                                signal_ts=pending.get("placed_time", idx),
                                wait_bars=i - int(pending.get("placed_idx", i)),
                            ),
                            add_to_position=is_add_order,
                            reason="指値積み増し" if is_add_order else "指値約定",
                        )
                        limit_order_filled_count += 1
                else:
                    age_bars = i - int(pending_order.get("placed_idx", i))
                    if timeout_bars > 0 and age_bars >= timeout_bars:
                        pending_order = None
                        limit_order_expired_count += 1

        if not positions:
            direction = _entry_direction(sig)

            if pending_order is not None:
                if direction != 0 and direction != int(pending_order.get("direction", 0)):
                    pending_order = _build_pending_limit_order(
                        direction=direction,
                        placed_idx=i,
                        placed_time=idx,
                        reference_price=close_price,
                        limit_offset_pct=limit_offset_pct,
                    )
                    if pending_order is not None:
                        limit_order_replaced_count += 1
                        limit_order_placed_count += 1
            elif direction != 0:
                if order_type == "limit":
                    pending_order = _build_pending_limit_order(
                        direction=direction,
                        placed_idx=i,
                        placed_time=idx,
                        reference_price=close_price,
                        limit_offset_pct=limit_offset_pct,
                    )
                    if pending_order is not None:
                        limit_order_placed_count += 1
                else:
                    gross_alloc, entry_fee, pos_usd = _calc_spot_entry_values(i, close_price, direction)
                    if gross_alloc <= 0 or pos_usd <= 0:
                        pyramiding_skip_min_entry_count += 1
                    else:
                        total_fee_paid += entry_fee
                        capital -= entry_fee
                        _register_position(
                            _make_position(
                                entry_idx=i,
                                entry_ts=idx,
                                entry_price=close_price,
                                pos_usd=pos_usd,
                                direction=direction,
                                entry_fee=entry_fee,
                                order_label="成行",
                                signal_ts=idx,
                                wait_bars=0,
                            ),
                            add_to_position=False,
                            reason="成行エントリー",
                        )
        elif (
            positions
            and pyramiding_cfg.get("enabled")
            and order_type == "limit"
            and pending_order is None
        ):
            signal_direction = _entry_direction(sig)
            matching_positions = _positions_for_direction(positions, signal_direction) if signal_direction != 0 else []
            current_legs = len(matching_positions)
            last_add_idx = _max_last_add_idx_for_direction(positions, signal_direction, i)
            can_add = (
                signal_direction != 0
                and bool(matching_positions)
                and current_legs < int(pyramiding_cfg.get("max_entries", 1) or 1)
                and (i - last_add_idx) >= int(pyramiding_cfg.get("add_interval_bars", 0) or 0)
            )
            if can_add:
                pending_order = _build_pending_limit_order(
                    direction=signal_direction,
                    placed_idx=i,
                    placed_time=idx,
                    reference_price=close_price,
                    limit_offset_pct=limit_offset_pct,
                    add_to_position=True,
                )
                if pending_order is not None:
                    limit_order_placed_count += 1

        if positions and not math.isnan(close_price):
            total_unrealized = 0.0
            open_positions: list[dict[str, Any]] = []
            for pos in positions:
                entry_price = float(pos.get("entry_price", 0.0) or 0.0)
                qty = float(pos.get("position_qty", 0.0) or 0.0)
                direction = int(pos.get("direction", 1) or 1)
                unrealized = (close_price - entry_price) * qty * direction if entry_price > 0 else 0.0
                total_unrealized += unrealized
                open_positions.append({
                    "direction": _direction_label(direction),
                    "entry_time": pd.Timestamp(pos["entry_time"]).isoformat() if pos.get("entry_time") is not None else "",
                    "entry_price": round(entry_price, 6),
                    "entry_leg_count": int(pos.get("leg_count", 1) or 1),
                    "position_qty": round(qty, 8),
                    "position_usd": round(float(pos.get("position_usd", 0.0) or 0.0), 4),
                    "bars_held": i - int(pos.get("entry_idx", i)),
                    "unrealized_pnl_usd": round(unrealized, 4),
                    "unrealized_pnl_pct": round((((close_price - entry_price) / entry_price * 100 * direction) if entry_price > 0 else 0.0), 4),
                })
            current_equity = round(capital + total_unrealized, 4)
            equity_curve.append((idx, current_equity))
        else:
            current_equity = round(capital, 4)
            equity_curve.append((idx, current_equity))
            open_positions = []

        exposure_cap.observe_close(capital, positions, close_price)
        snapshots.append({
            "bar_index": i,
            "time": pd.Timestamp(idx).isoformat() if idx is not None else "",
            "capital": round(capital, 4),
            "equity": current_equity,
            "open_positions": open_positions,
            "last_event": dict(bar_events[-1]) if bar_events else None,
            "events": [dict(event) for event in bar_events],
        })

    if positions and len(df) > 0:
        bar_events = []
        last_price = float(close.iloc[-1])
        last_ts = df.index[-1]
        for pos in list(positions):
            _close_position_qty(pos, float(pos.get("position_qty", 0.0) or 0.0), last_price, "期間終了（強制）", last_ts, len(df) - 1)
        if equity_curve:
            equity_curve[-1] = (equity_curve[-1][0], round(capital, 4))
        if snapshots:
            forced_event = dict(bar_events[-1]) if bar_events else {
                "type": "exit",
                "time": pd.Timestamp(last_ts).isoformat() if last_ts is not None else "",
                "reason": "期間終了（強制）",
            }
            snapshots[-1] = {
                **snapshots[-1],
                "capital": round(capital, 4),
                "equity": round(capital, 4),
                "open_positions": [],
                "last_event": forced_event,
                "events": [dict(event) for event in bar_events] if bar_events else [forced_event],
            }

    eq_df = pd.DataFrame(equity_curve, columns=["time", "equity"]).dropna()
    stats = _calc_stats(trades, initial_capital, capital, eq_df)
    # 「空売りを許可」がOFFのとき、ショートのシグナルは黙って捨てられる。
    # ショート専用アルゴだと全部消えて 0トレード・0% になり、
    # 画面には理由が何も出ないまま「何もしないアルゴ」に見えていた。
    # 捨てた本数を残し、結果画面から知らせる。
    if not allow_short and entry_side_only != "long":
        stats["ignored_short_signals"] = int((pd.to_numeric(
            signals, errors="coerce").fillna(0) == -1).sum())
    else:
        stats["ignored_short_signals"] = 0
    stats["total_fee_paid"] = round(total_fee_paid, 4)
    stats["fee_impact_pct"] = round(total_fee_paid / initial_capital * 100, 3) if initial_capital else 0.0
    stats["entry_order_type"] = order_type
    stats["limit_offset_pct"] = float(limit_offset_pct)
    stats["limit_timeout_bars"] = timeout_bars
    stats["limit_order_placed_count"] = limit_order_placed_count
    stats["limit_order_filled_count"] = limit_order_filled_count
    stats["limit_order_expired_count"] = limit_order_expired_count
    stats["limit_order_replaced_count"] = limit_order_replaced_count
    stats["pending_limit_order_count"] = 1 if pending_order is not None else 0
    resolved_tp_pct = float(exit_cfg["tp_pct"]) if "tp_pct" in exit_cfg else float(tp_pct)
    resolved_sl_pct = float(exit_cfg["sl_pct"]) if "sl_pct" in exit_cfg else float(sl_pct)
    effective_settings = _effective_settings_snapshot(
        exit_mode=resolved_exit_mode,
        position_size_pct=position_size_pct,
        tp_pct=resolved_tp_pct,
        sl_pct=resolved_sl_pct,
        allow_short=allow_short,
        entry_side_only=entry_side_only,
        taker_fee_rate=taker_rate,
        maker_fee_rate=maker_rate,
        slippage_pct=slippage_pct,
    )
    exposure_cap.add_stats(stats, effective_settings)
    stats["position_size_pct"] = effective_settings["position_size_pct"]
    stats["tp_pct"] = effective_settings["tp_pct"]
    stats["sl_pct"] = effective_settings["sl_pct"]
    stats["exit_mode"] = effective_settings["exit_mode"]
    stats["tp_sl_active"] = effective_settings["tp_sl_active"]
    stats["allow_short"] = effective_settings["allow_short"]
    stats["effective_settings"] = effective_settings
    stats["pyramiding_enabled"] = bool(pyramiding_cfg.get("enabled"))
    stats["pyramiding_max_entries"] = int(pyramiding_cfg.get("max_entries", 1) or 1)
    stats["pyramiding_add_interval_bars"] = int(pyramiding_cfg.get("add_interval_bars", 0) or 0)
    stats["pyramiding_min_entry_usd"] = round(float(pyramiding_cfg.get("min_entry_usd", 10.0) or 10.0), 4)
    stats["pyramiding_add_count"] = int(pyramiding_add_count)
    stats["pyramiding_skipped_min_entry_count"] = int(pyramiding_skip_min_entry_count)
    stats["max_entry_leg_count"] = int(max_entry_leg_count)
    stats["liquidation_monitor_enabled"] = False
    stats["liquidation_monitor_bar_minutes"] = 0.0

    return {
        "trades": trades,
        "equity": eq_df,
        "snapshots": snapshots,
        "stats": stats,
        "final_capital": capital,
    }

def run_backtest(
    df: pd.DataFrame,
    signals: pd.Series,
    initial_capital: float = 10000.0,
    position_size_pct: float = 100.0,
    tp_pct: float = 5.0,
    sl_pct: float = 3.0,
    exit_mode: str = "tp_sl",
    allow_short: bool = False,
    fee_rate: float = 0.0,
    entry_order_type: str = "market",
    limit_offset_pct: float = 0.0,
    limit_timeout_bars: int = 0,
    algo_params: dict | None = None,
    slippage_pct: float = 0.0,
    exit_defaults: dict | None = None,
    maker_fee_rate: float | None = None,
) -> dict:
    _validate_account_lot_options(algo_params, leveraged=False)
    def _run_segment(seg_df: pd.DataFrame, seg_signals: pd.Series, seg_capital: float, seg_params: dict | None) -> dict:
        return _run_backtest_independent_legs(
            df=seg_df,
            signals=seg_signals,
            initial_capital=seg_capital,
            position_size_pct=position_size_pct,
            tp_pct=tp_pct,
            sl_pct=sl_pct,
            exit_mode=exit_mode,
            allow_short=allow_short,
            fee_rate=fee_rate,
            entry_order_type=entry_order_type,
            limit_offset_pct=limit_offset_pct,
            limit_timeout_bars=limit_timeout_bars,
            algo_params=seg_params,
            slippage_pct=slippage_pct,
            exit_defaults=exit_defaults,
            maker_fee_rate=maker_fee_rate,
        )

    dd_wrapped = _run_dd_stop_wrapper(
        df=df,
        signals=signals,
        initial_capital=initial_capital,
        algo_params=algo_params,
        mode="",
        want_snapshots=True,
        run_segment=_run_segment,
    )
    if dd_wrapped is not None:
        return dd_wrapped
    return _run_segment(df, signals, initial_capital, algo_params)

def _calc_funding_cost(
    notional: float,
    direction: int,
    entry_time,
    exit_time,
    funding_history: pd.DataFrame | None = None,
    funding_rate_per_8h: float = 0.0,
    bars_held: int = 0,
    bar_minutes: int = 60,
) -> float:
    if notional <= 0:
        return 0.0

    if funding_history is not None and not funding_history.empty and entry_time is not None and exit_time is not None:
        try:
            s_ts = pd.Timestamp(entry_time)
            e_ts = pd.Timestamp(exit_time)
            fr_series = pd.to_numeric(
                funding_history["funding_rate"] if "funding_rate" in funding_history.columns else funding_history.iloc[:, 0],
                errors="coerce",
            ).fillna(0.0)
            mask = (funding_history.index > s_ts) & (funding_history.index <= e_ts)
            if mask.any():
                return float(notional) * float(fr_series.loc[mask].sum()) * int(direction)
            return 0.0
        except Exception:
            pass

    if funding_rate_per_8h == 0 or bars_held <= 0:
        return 0.0
    fr_periods = bars_held * bar_minutes / 480.0
    return float(notional) * (fr_periods * funding_rate_per_8h / 100.0) * int(direction)

def _prepare_intrabar_liquidation_monitor(
    liquidation_monitor_df: pd.DataFrame | None,
    decision_index: pd.Index,
    decision_bar_minutes: int,
) -> dict[str, Any] | None:
    if not isinstance(liquidation_monitor_df, pd.DataFrame) or liquidation_monitor_df.empty:
        return None
    if len(decision_index) == 0:
        return None

    work = liquidation_monitor_df.copy()
    try:
        work.index = pd.to_datetime(work.index, errors="coerce")
    except Exception:
        return None
    work = work[~pd.isna(work.index)].sort_index()
    if work.empty or len(work.index) < 2:
        return None

    raw_ns = work.index.view("i8")
    raw_diffs = np.diff(raw_ns)
    raw_diffs = raw_diffs[raw_diffs > 0]
    if raw_diffs.size == 0:
        return None
    raw_bar_ns = int(np.median(raw_diffs))

    try:
        decision_ts = pd.to_datetime(pd.Index(decision_index), errors="coerce")
    except Exception:
        return None
    if getattr(decision_ts, "hasnans", False):
        return None
    decision_ns = decision_ts.view("i8")
    if len(decision_ns) >= 2:
        decision_diffs = np.diff(decision_ns)
        decision_diffs = decision_diffs[decision_diffs > 0]
        decision_bar_ns = int(np.median(decision_diffs)) if decision_diffs.size else 0
    else:
        decision_bar_ns = 0
    if decision_bar_ns <= 0:
        decision_bar_ns = int(pd.Timedelta(minutes=max(int(decision_bar_minutes or 0), 1)).value)
    if raw_bar_ns >= decision_bar_ns:
        return None

    window_end_ns = np.empty_like(decision_ns)
    if len(decision_ns) >= 2:
        window_end_ns[:-1] = decision_ns[1:]
    window_end_ns[-1] = decision_ns[-1] + decision_bar_ns

    left = np.searchsorted(raw_ns, decision_ns, side="left")
    right = np.searchsorted(raw_ns, window_end_ns, side="left")
    return {
        "df": work,
        "left": left,
        "right": right,
        "raw_bar_minutes": raw_bar_ns / 60_000_000_000.0,
    }

def _run_backtest_leveraged_independent_legs(
    df: pd.DataFrame,
    signals: pd.Series,
    initial_capital: float = 10_000.0,
    position_size_pct: float = 100.0,
    leverage: float = 1.0,
    margin_mode: str = "isolated",
    tp_pct: float = 5.0,
    sl_pct: float = 3.0,
    exit_mode: str = "tp_sl",
    allow_short: bool = True,
    fee_rate: float = 0.00055,
    funding_rate_per_8h: float = 0.01,
    bar_minutes: int = 60,
    funding_history: pd.DataFrame | None = None,
    entry_order_type: str = "market",
    limit_offset_pct: float = 0.0,
    limit_timeout_bars: int = 0,
    algo_params: dict | None = None,
    liquidation_monitor_df: pd.DataFrame | None = None,
    slippage_pct: float = 0.0,
    exit_defaults: dict | None = None,
    maker_fee_rate: float | None = None,
) -> dict:
    order_type = _normalize_entry_order_type(entry_order_type)
    timeout_bars = max(0, int(limit_timeout_bars or 0))
    slippage_pct = max(0.0, float(slippage_pct or 0.0))
    maker_rate, taker_rate = _resolve_fee_rates(fee_rate, maker_fee_rate)
    lev = max(1.0, float(leverage))
    cap = float(initial_capital)
    mm_rate = 0.005

    trades: list[dict] = []
    equity_curve: list[tuple] = []
    positions: list[dict[str, Any]] = []
    pending_order: dict | None = None
    liquidation_count = 0
    total_fee_paid = 0.0
    total_fr_cost = 0.0
    limit_order_placed_count = 0
    limit_order_filled_count = 0
    limit_order_expired_count = 0
    limit_order_replaced_count = 0

    exit_cfg = _build_exit_config(
        algo_params,
        prefix="",
        default_exit_mode=exit_mode,
        default_tp_pct=tp_pct,
        default_sl_pct=sl_pct,
        defaults=exit_defaults,
    )
    position_size_mode = _validate_account_lot_options(
        algo_params, leveraged=True, exit_mode=exit_cfg["exit_mode"],
    )
    position_size_pct = _resolve_position_size_pct(
        algo_params,
        default_position_size_pct=position_size_pct,
    )
    pyramiding_cfg = _build_pyramiding_config(algo_params)
    exposure_cap = _AccountExposureCap(algo_params)
    entry_side_only, _short_override = _algo_direction_policy(algo_params)
    # 方向は戦略そのもの。アルゴが DIRECTION 等で宣言しているなら、
    # 画面の「空売りを許可」ではなくそちらに従う。
    allow_short = _effective_allow_short(algo_params, allow_short)

    def _entry_direction(sig_value: int) -> int:
        """このシグナルで新規建てするなら、その方向。しないなら0。"""
        if sig_value == 1 and entry_side_only != "short":
            return 1
        if sig_value == -1 and allow_short and entry_side_only != "long":
            return -1
        return 0

    pyramiding_add_count = 0
    pyramiding_skip_min_entry_count = 0
    max_entry_leg_count = 0
    resolved_exit_mode = str(exit_cfg.get("exit_mode", exit_mode) or exit_mode)
    uses_staged_exit = resolved_exit_mode == "staged"

    close = pd.to_numeric(df["close"], errors="coerce")
    high = pd.to_numeric(df["high"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")
    intrabar_monitor = _prepare_intrabar_liquidation_monitor(
        liquidation_monitor_df,
        df.index,
        bar_minutes,
    )
    intrabar_high = intrabar_low = intrabar_times = None
    if intrabar_monitor is not None:
        intrabar_source = intrabar_monitor["df"]
        intrabar_high = pd.to_numeric(intrabar_source.get("high"), errors="coerce").to_numpy()
        intrabar_low = pd.to_numeric(intrabar_source.get("low"), errors="coerce").to_numpy()
        intrabar_times = intrabar_source.index

    # ATR連動のTP/SLを使うときだけ計算する。
    # 外から予測ボラを渡されていればそれを使う。渡されなければ ATR。
    # 「いまのATR」と「これからの予測ボラ」は別の情報なので差し替えられるようにする。
    atr_pct_series = _resolve_vol_series(df, exit_cfg)
    size_scale_series = _resolve_size_scale(df, exit_cfg)

    def _exit_widths(pos: dict[str, Any]) -> tuple[float, float]:
        return (
            float(pos.get("tp_pct_used", exit_cfg.get("tp_pct", tp_pct)) or 0.0),
            float(pos.get("sl_pct_used", exit_cfg.get("sl_pct", sl_pct)) or 0.0),
        )

    def _init_dynamic_exit_state(pos: dict[str, Any], entry_idx: int, entry_price: float) -> None:
        """トレーリングの基準と、この建玉のTP/SL幅を決める。"""
        pos.setdefault("peak_price", entry_price)
        pos.setdefault("trail_armed", False)
        pos.setdefault("breakeven_armed", False)
        tp_used = float(exit_cfg.get("tp_pct", tp_pct) or 0.0)
        sl_used = float(exit_cfg.get("sl_pct", sl_pct) or 0.0)
        if atr_pct_series is not None and 0 <= entry_idx < len(atr_pct_series):
            atr_now = float(atr_pct_series.iloc[entry_idx] or 0.0)
            if atr_now > 0:
                tp_mult = float(exit_cfg.get("tp_atr_mult", 0.0) or 0.0)
                sl_mult = float(exit_cfg.get("sl_atr_mult", 0.0) or 0.0)
                if tp_mult > 0:
                    tp_used = atr_now * tp_mult
                if sl_mult > 0:
                    sl_used = atr_now * sl_mult
        pos["tp_pct_used"] = tp_used
        pos["sl_pct_used"] = sl_used

    def _liq_price(entry: float, direction: int) -> float:
        if direction == 1:
            return entry * (1.0 - 1.0 / lev + mm_rate)
        return entry * (1.0 + 1.0 / lev - mm_rate)

    def _cross_liq_triggered(cur_low: float, cur_high: float, cur_capital: float) -> bool:
        if not positions:
            return False
        total_unrealized = 0.0
        total_margin_used = 0.0
        for pos in positions:
            entry = float(pos.get("entry_price", 0.0) or 0.0)
            notional = float(pos.get("notional", 0.0) or 0.0)
            direction = int(pos.get("direction", 1) or 1)
            if entry <= 0 or notional <= 0:
                continue
            worst_price = cur_low if direction == 1 else cur_high
            if direction == 1:
                total_unrealized += (worst_price - entry) / entry * notional
            else:
                total_unrealized += (entry - worst_price) / entry * notional
            total_margin_used += notional / lev
        return (cur_capital + total_unrealized) < total_margin_used * mm_rate

    def _signal_exit_hit(direction: int, sig_value: int) -> bool:
        return (sig_value == -1 and direction == 1) or (sig_value == 1 and direction == -1)

    def _available_margin_budget() -> float:
        used_margin = sum(float(pos.get("margin", 0.0) or 0.0) for pos in positions)
        return max(0.0, float(cap) - used_margin)

    def _calc_leveraged_entry_values(bar_index: int, mark: float, direction: int) -> tuple[float, float, float, float]:
        min_entry_usd = float(pyramiding_cfg.get("min_entry_usd", 10.0) or 10.0)
        size_pct = position_size_pct * _size_scale_at(size_scale_series, bar_index)
        if size_pct <= 0:
            return 0.0, 0.0, 0.0, 0.0
        available_margin_budget = _available_margin_budget()
        if available_margin_budget + 1e-9 < min_entry_usd:
            return 0.0, 0.0, 0.0, 0.0
        if position_size_mode == "equity_notional":
            equity, _ = exposure_cap.account_at_mark(cap, positions, mark)
            if not math.isfinite(equity) or equity <= 0:
                return 0.0, 0.0, 0.0, 0.0
            target_margin = equity * size_pct / 100.0 / lev
            # A minimum is a rejection threshold, never an instruction to upsize.
            if not math.isfinite(target_margin) or target_margin + 1e-9 < min_entry_usd:
                return 0.0, 0.0, 0.0, 0.0
        else:
            target_margin = max(float(cap) * size_pct / 100.0, min_entry_usd)
        gross_margin = min(target_margin, available_margin_budget)
        notional = gross_margin * lev
        entry_fee = notional * (maker_rate if order_type == "limit" else taker_rate)
        margin = gross_margin - entry_fee
        if margin <= 1e-12 or notional <= 1e-12:
            return 0.0, 0.0, 0.0, 0.0
        scale = exposure_cap.entry_scale(
            capital=cap, positions=positions, mark=mark,
            fill_price=mark if order_type == "limit" else _apply_slippage(mark, direction, slippage_pct, is_entry=True),
            direction=direction, notional=notional, entry_fee=entry_fee,
            gross_budget=gross_margin, min_entry_usd=min_entry_usd,
        )
        if scale != 1.0:
            return gross_margin * scale, entry_fee * scale, margin * scale, notional * scale
        return gross_margin, entry_fee, margin, notional

    def _make_position(
        entry_idx: int,
        entry_ts,
        entry_price: float,
        direction: int,
        margin: float,
        notional: float,
        liq_p: float,
        entry_fee: float,
        order_label: str,
        signal_ts,
        wait_bars: int,
    ) -> dict[str, Any]:
        if order_type != "limit":
            entry_price = _apply_slippage(entry_price, direction, slippage_pct, is_entry=True)
        liq_p = _liq_price(entry_price, direction)
        qty = (notional / entry_price) if entry_price else 0.0
        leg = {
            "entry_idx": entry_idx,
            "entry_time": entry_ts,
            "signal_time": signal_ts,
            "entry_wait_bars": wait_bars,
            "entry_price": entry_price,
            "margin": margin,
            "notional": notional,
            "qty": qty,
            "open_margin": margin,
            "open_notional": notional,
            "open_qty": qty,
            "entry_fee": entry_fee,
            "entry_order_type": order_label,
        }
        pos = {
            "entry_idx": entry_idx,
            "entry_time": entry_ts,
            "signal_time": signal_ts,
            "entry_wait_bars": wait_bars,
            "entry_price": entry_price,
            "direction": direction,
            "margin": margin,
            "notional": notional,
            "qty": qty,
            "initial_qty": qty,
            "liq_price": liq_p,
            "entry_fee": entry_fee,
            "entry_fee_remaining": entry_fee,
            "entry_order_type": order_label,
            "legs": [leg],
            "leg_count": 1,
            "last_add_idx": entry_idx,
            "last_add_time": entry_ts,
        }
        _init_dynamic_exit_state(pos, entry_idx, entry_price)
        if uses_staged_exit:
            _reset_stage_tracking(pos, exit_cfg, direction=direction, entry_price=entry_price)
        return pos

    def _register_position(pos: dict[str, Any], *, add_to_position: bool) -> None:
        nonlocal pyramiding_add_count, max_entry_leg_count

        positions.append(pos)
        direction = int(pos.get("direction", 1) or 1)
        if add_to_position:
            pyramiding_add_count += 1
        max_entry_leg_count = max(max_entry_leg_count, len(_positions_for_direction(positions, direction)))

    # 累積料率を一度だけ構築する。各足で履歴全体を走査しない。
    use_events = funding_history is not None and not funding_history.empty
    if use_events:
        history = funding_history.sort_index()
        if not isinstance(history.index, pd.DatetimeIndex) or history.index.has_duplicates or history.index.hasnans:
            raise ValueError("資金調達時刻に欠損・重複があります")
        if "funding_rate" in history:
            rates = pd.to_numeric(history["funding_rate"])
        elif "funding_rate_pct" in history:
            rates = pd.to_numeric(history["funding_rate_pct"]) / 100.0
        else:
            raise ValueError("資金調達料は funding_rate（小数）または funding_rate_pct（百分率）で指定してください")
        if not np.isfinite(rates.to_numpy(dtype=float)).all():
            raise ValueError("資金調達料率が不正です")
        sums = np.r_[0., rates.to_numpy(dtype=float).cumsum()]
        times = history.index
        if times.tz is not None:
            times = times.tz_convert("Asia/Tokyo").tz_localize(None)

    def _settle(pos, stamp, bar):
        nonlocal cap, total_fr_cost
        prev = int(pos.get("last_settle_bar", pos["entry_idx"]))
        if use_events:
            def cumulative(when):
                t = pd.Timestamp(when)
                if t.tzinfo is not None:
                    t = t.tz_convert("Asia/Tokyo").tz_localize(None)
                return sums[times.searchsorted(t, side="right")]
            rate = cumulative(stamp) - cumulative(pos.get("last_settle_time", pos["entry_time"]))
        else:
            rate = (bar - prev) * bar_minutes / 480.0 * funding_rate_per_8h / 100.0
        amount = float(pos["notional"]) * pos["direction"] * rate
        pos["last_settle_time"], pos["last_settle_bar"] = stamp, bar
        pos["open_funding"] = pos.get("open_funding", 0.) + amount
        total_fr_cost += amount
        cap -= amount

    def _close_position_qty(target_pos: dict[str, Any], qty_to_close: float, exit_price: float, exit_reason: str, exit_ts, bar_i: int) -> bool:
        nonlocal cap, total_fee_paid, total_fr_cost

        if not _position_is_open(positions, target_pos) or exit_price <= 0:
            return False
        current_qty = float(target_pos.get("qty", 0.0) or 0.0)
        if current_qty <= 0:
            _drop_position_ref(positions, target_pos)
            return False

        qty = min(max(float(qty_to_close), 0.0), current_qty)
        if qty <= 1e-12:
            return False

        direction = int(target_pos.get("direction", 1) or 1)
        # ロスカット価格は板が飛んだ後なので、スリッページを二重に乗せない。
        if "ロスカット" not in str(exit_reason) and not _is_maker_exit(exit_reason):
            exit_price = _apply_slippage(exit_price, direction, slippage_pct, is_entry=False)
        entry = float(target_pos.get("entry_price", 0.0) or 0.0)
        current_margin = float(target_pos.get("margin", 0.0) or 0.0)
        current_notional = float(target_pos.get("notional", 0.0) or 0.0)
        qty_share = qty / current_qty if current_qty > 0 else 0.0
        margin_share = current_margin * qty_share
        notional_share = current_notional * qty_share
        legs_snapshot = [dict(leg) for leg in (target_pos.get("legs") or []) if isinstance(leg, dict)]
        entry_leg_count = max(1, len(legs_snapshot))

        pnl_usd = (exit_price - entry) * qty * direction

        exit_notional = abs(qty * exit_price)
        exit_fee = exit_notional * (maker_rate if _is_maker_exit(exit_reason)
                                    else taker_rate)
        bars_held = max(0, bar_i - int(target_pos.get("entry_idx", bar_i)))
        _settle(target_pos, exit_ts, bar_i)
        fr_cost_usd = target_pos["open_funding"] * qty_share
        target_pos["open_funding"] -= fr_cost_usd
        total_fee_paid += exit_fee
        pnl_usd -= exit_fee

        if "ロスカット" in exit_reason:
            pnl_usd = max(pnl_usd, -margin_share)

        # 残高下限の適用後に実際に動いた金額を明細に使う。
        previous_cap = cap
        cap = max(cap + pnl_usd, 0.0)
        pnl_usd = cap - previous_cap

        entry_fee_remaining = float(target_pos.get("entry_fee_remaining", target_pos.get("entry_fee", 0.0)) or 0.0)
        entry_fee_share = entry_fee_remaining * qty_share
        pnl_usd -= entry_fee_share + fr_cost_usd
        lev_pnl_pct = 100 * pnl_usd / (margin_share + entry_fee_share)
        trades.append({
            "entry_time": target_pos["entry_time"],
            "exit_time": exit_ts,
            "direction": _direction_label(direction),
            "entry_order_type": target_pos.get("entry_order_type", "成行"),
            "signal_time": target_pos.get("signal_time", target_pos.get("entry_time")),
            "entry_wait_bars": int(target_pos.get("entry_wait_bars", 0)),
            "entry_price": round(entry, 6),
            "avg_entry_price": round(entry, 6),
            "exit_price": round(exit_price, 6),
            "leverage": lev,
            "margin": round(margin_share, 4),
            "notional": round(exit_notional, 4),
            "entry_leg_count": entry_leg_count,
            "entry_total_qty": round(current_qty, 8),
            "entry_total_margin": round(current_margin, 4),
            "entry_total_notional": round(current_notional, 4),
            "entry_legs_json": _serialize_position_legs(legs_snapshot),
            "pnl_pct": round(lev_pnl_pct, 4),
            "pnl_usd": round(pnl_usd, 4),
            "bars_held": bars_held,
            "exit_reason": exit_reason,
            "fee_usd": round(entry_fee_share + exit_fee, 4),
            "fr_cost_usd": round(fr_cost_usd, 4),
        })

        remaining_qty = current_qty - qty
        if remaining_qty <= 1e-12:
            _drop_position_ref(positions, target_pos)
        else:
            target_pos["qty"] = remaining_qty
            target_pos["notional"] = max(0.0, current_notional - notional_share)
            target_pos["margin"] = max(0.0, current_margin - margin_share)
            target_pos["entry_fee_remaining"] = max(0.0, entry_fee_remaining - entry_fee_share)
            for leg in target_pos.get("legs") or []:
                if not isinstance(leg, dict):
                    continue
                leg["open_qty"] = max(0.0, float(leg.get("open_qty", leg.get("qty", 0.0)) or 0.0) * (1.0 - qty_share))
                leg["open_margin"] = max(0.0, float(leg.get("open_margin", leg.get("margin", 0.0)) or 0.0) * (1.0 - qty_share))
                leg["open_notional"] = max(0.0, float(leg.get("open_notional", leg.get("notional", 0.0)) or 0.0) * (1.0 - qty_share))
        return True

    for i, idx in enumerate(df.index):
        c_price = float(close.iloc[i]) if not math.isnan(float(close.iloc[i])) else None
        h_price = float(high.iloc[i])
        l_price = float(low.iloc[i])
        sig = int(signals.iloc[i]) if i < len(signals) else 0

        if c_price is None:
            equity_curve.append((idx, round(cap, 4)))
            continue

        if positions and intrabar_monitor is not None and intrabar_high is not None and intrabar_low is not None and intrabar_times is not None:
            left = int(intrabar_monitor["left"][i])
            right = int(intrabar_monitor["right"][i])
            for raw_i in range(left, right):
                raw_low = float(intrabar_low[raw_i]) if not math.isnan(float(intrabar_low[raw_i])) else None
                raw_high = float(intrabar_high[raw_i]) if not math.isnan(float(intrabar_high[raw_i])) else None
                if raw_low is None or raw_high is None:
                    continue
                raw_ts = intrabar_times[raw_i]
                if margin_mode == "isolated":
                    for pos in list(positions):
                        if not _position_is_open(positions, pos):
                            continue
                        direction = int(pos.get("direction", 1) or 1)
                        liq_price = float(pos.get("liq_price", 0.0) or 0.0)
                        if direction == 1 and raw_low <= liq_price:
                            _close_position_qty(pos, float(pos.get("qty", 0.0) or 0.0), liq_price, f"🔴 ロスカット（分離 {lev:.0f}x）", raw_ts, i)
                            liquidation_count += 1
                        elif direction == -1 and raw_high >= liq_price:
                            _close_position_qty(pos, float(pos.get("qty", 0.0) or 0.0), liq_price, f"🔴 ロスカット（分離 {lev:.0f}x）", raw_ts, i)
                            liquidation_count += 1
                elif margin_mode == "cross" and _cross_liq_triggered(raw_low, raw_high, cap):
                    for pos in list(positions):
                        _close_position_qty(pos, float(pos.get("qty", 0.0) or 0.0), float(pos.get("liq_price", c_price) or c_price), f"🔴 ロスカット（クロス {lev:.0f}x）", raw_ts, i)
                        liquidation_count += 1
                    break
                if not positions:
                    break

        for pos in positions:
            _settle(pos, idx, i)

        if positions and margin_mode == "isolated":
            for pos in list(positions):
                if not _position_is_open(positions, pos):
                    continue
                direction = int(pos.get("direction", 1) or 1)
                liq_price = float(pos.get("liq_price", 0.0) or 0.0)
                if direction == 1 and l_price <= liq_price:
                    _close_position_qty(pos, float(pos.get("qty", 0.0) or 0.0), liq_price, f"🔴 ロスカット（分離 {lev:.0f}x）", idx, i)
                    liquidation_count += 1
                elif direction == -1 and h_price >= liq_price:
                    _close_position_qty(pos, float(pos.get("qty", 0.0) or 0.0), liq_price, f"🔴 ロスカット（分離 {lev:.0f}x）", idx, i)
                    liquidation_count += 1
        elif positions and margin_mode == "cross" and _cross_liq_triggered(l_price, h_price, cap):
            for pos in list(positions):
                _close_position_qty(pos, float(pos.get("qty", 0.0) or 0.0), float(pos.get("liq_price", c_price) or c_price), f"🔴 ロスカット（クロス {lev:.0f}x）", idx, i)
                liquidation_count += 1

        for pos in list(positions):
            if not _position_is_open(positions, pos):
                continue
            entry = float(pos.get("entry_price", 0.0) or 0.0)
            direction = int(pos.get("direction", 1) or 1)
            signal_hit = _signal_exit_hit(direction, sig)
            pos_tp_pct, pos_sl_pct = _exit_widths(pos)
            tp_hit, tp_price = _tp_hit_for_direction(entry, pos_tp_pct, direction, h_price, l_price)
            sl_hit, sl_price = _sl_hit_for_direction(entry, pos_sl_pct, direction, h_price, l_price)

            # 既存の建値・トレーリングを評価し、時間切れは最後に扱う。
            opening = _bar_open(df, i)
            if _opening_exit(pos, resolved_exit_mode, opening, direction, tp_price, sl_price,
                             pos_tp_pct, pos_sl_pct, idx, i, _close_position_qty):
                continue
            if _apply_dynamic_exits(pos, direction, entry, h_price, l_price,
                                    c_price, idx, i, exit_cfg, _close_position_qty, opening):
                continue

            if uses_staged_exit:
                stage_mode = str(exit_cfg.get("stage_mode", "fixed_tp") or "fixed_tp")
                if stage_mode == "repeat_from_multiple":
                    trigger_multiple = max(1.0, float(exit_cfg.get("stage_trigger_multiple", 3.0) or 3.0))
                    step_pct = max(0.1, float(exit_cfg.get("stage_step_pct", 10.0) or 10.0))
                    sell_ratio_pct = min(100.0, max(0.1, float(exit_cfg.get("stage_sell_ratio_pct", 10.0) or 10.0)))
                    max_steps = max(1, int(exit_cfg.get("stage_max_steps", 5) or 5))
                    trigger_price = entry * trigger_multiple if direction == 1 else entry / trigger_multiple
                    trigger_hit = h_price >= trigger_price if direction == 1 else l_price <= trigger_price
                    if not pos.get("stage_triggered") and trigger_hit:
                        pos["stage_triggered"] = True
                        if not pos.get("next_stage_price"):
                            pos["next_stage_price"] = trigger_price
                    if pos.get("stage_triggered"):
                        while _position_is_open(positions, pos) and int(pos.get("stage_steps_done", 0) or 0) < max_steps:
                            next_stage_price = float(pos.get("next_stage_price", trigger_price) or trigger_price)
                            stage_hit = h_price >= next_stage_price if direction == 1 else l_price <= next_stage_price
                            if not stage_hit:
                                break
                            step_no = int(pos.get("stage_steps_done", 0) or 0) + 1
                            close_qty = min(
                                float(pos.get("qty", 0.0) or 0.0),
                                float(pos.get("initial_qty", 0.0) or 0.0) * sell_ratio_pct / 100.0,
                            )
                            if close_qty <= 1e-12:
                                close_qty = float(pos.get("qty", 0.0) or 0.0)
                            _close_position_qty(pos, close_qty, next_stage_price, f"段階利確 {trigger_multiple:.2f}x後 {step_no}/{max_steps}", idx, i)
                            if not _position_is_open(positions, pos):
                                break
                            pos["stage_steps_done"] = step_no
                            pos["next_stage_price"] = next_stage_price * (1 + step_pct / 100.0) if direction == 1 else next_stage_price * (1 - step_pct / 100.0)
                else:
                    stage_defs = [
                        ("stage_tp1_done", float(exit_cfg.get("tp1_pct", 0.0) or 0.0), float(exit_cfg.get("tp1_ratio_pct", 0.0) or 0.0), False, 1),
                        ("stage_tp2_done", float(exit_cfg.get("tp2_pct", 0.0) or 0.0), float(exit_cfg.get("tp2_ratio_pct", 0.0) or 0.0), False, 2),
                        ("stage_tp3_done", float(exit_cfg.get("tp3_pct", 0.0) or 0.0), 100.0, True, 3),
                    ]
                    stage_defs.sort(key=lambda item: item[1])
                    for stage_flag, stage_pct, stage_ratio_pct, close_all, stage_no in stage_defs:
                        if not _position_is_open(positions, pos):
                            break
                        if stage_pct <= 0 or pos.get(stage_flag):
                            continue
                        stage_hit, stage_price = _tp_hit_for_direction(entry, stage_pct, direction, h_price, l_price)
                        if not stage_hit or stage_price is None:
                            continue
                        pos[stage_flag] = True
                        if close_all:
                            close_qty = float(pos.get("qty", 0.0) or 0.0)
                        else:
                            close_qty = min(
                                float(pos.get("qty", 0.0) or 0.0),
                                float(pos.get("initial_qty", 0.0) or 0.0) * max(0.0, stage_ratio_pct) / 100.0,
                            )
                        if close_qty > 1e-12:
                            _close_position_qty(pos, close_qty, stage_price, f"段階利確 TP{stage_no}", idx, i)

                if _position_is_open(positions, pos):
                    stage_sl_hit, stage_sl_price = _sl_hit_for_direction(entry, pos_sl_pct, direction, h_price, l_price)
                    if stage_sl_hit and stage_sl_price is not None:
                        _close_position_qty(pos, float(pos.get("qty", 0.0) or 0.0), stage_sl_price, f"段階利確SL -{pos_sl_pct:g}%", idx, i)
            else:
                tp_hit, tp_price, sl_hit, sl_price = _resolve_tp_sl(entry, tp_hit, tp_price, sl_hit, sl_price)
                close_qty = float(pos.get("qty", 0.0) or 0.0)
                if resolved_exit_mode == "tp_sl":
                    if tp_hit and tp_price is not None:
                        _close_position_qty(pos, close_qty, tp_price, f"利確 +{pos_tp_pct:g}%", idx, i)
                    elif sl_hit and sl_price is not None:
                        _close_position_qty(pos, close_qty, sl_price, f"損切り -{pos_sl_pct:g}%", idx, i)
                elif resolved_exit_mode == "signal":
                    if signal_hit:
                        _close_position_qty(pos, close_qty, c_price, "シグナル決済", idx, i)
                elif resolved_exit_mode == "tp_sl_or_signal":
                    if tp_hit and tp_price is not None:
                        _close_position_qty(pos, close_qty, tp_price, f"利確 +{pos_tp_pct:g}%", idx, i)
                    elif sl_hit and sl_price is not None:
                        _close_position_qty(pos, close_qty, sl_price, f"損切り -{pos_sl_pct:g}%", idx, i)
                    elif signal_hit:
                        _close_position_qty(pos, close_qty, c_price, "シグナル決済", idx, i)
                elif resolved_exit_mode == "tp_sl_and_signal":
                    if signal_hit and tp_hit and tp_price is not None:
                        _close_position_qty(pos, close_qty, *_and_signal_fill(
                            tp_price, h_price, l_price, c_price,
                            f"利確 +{pos_tp_pct:g}% + シグナル"), idx, i)
                    elif signal_hit and sl_hit and sl_price is not None:
                        _close_position_qty(pos, close_qty, *_and_signal_fill(
                            sl_price, h_price, l_price, c_price,
                            f"損切り -{pos_sl_pct:g}% + シグナル"), idx, i)

            # 足中の決済より後。段階利確済みなら残りだけを終値で閉じる。
            limit = int(exit_cfg.get("max_hold_bars", 0) or 0)
            if limit > 0 and i - int(pos["entry_idx"]) >= limit and _position_is_open(positions, pos):
                _close_position_qty(pos, pos.get("position_qty", pos.get("qty", 0.)),
                                    c_price, f"時間切れ {limit}本", idx, i)

        if positions and pyramiding_cfg.get("enabled") and order_type == "market" and cap > 0:
            signal_direction = _entry_direction(sig)
            matching_positions = _positions_for_direction(positions, signal_direction) if signal_direction != 0 else []
            current_legs = len(matching_positions)
            last_add_idx = _max_last_add_idx_for_direction(positions, signal_direction, i)
            can_add = (
                signal_direction != 0
                and bool(matching_positions)
                and _pyramiding_has_capacity(pyramiding_cfg, current_legs)
                and (i - last_add_idx) >= int(pyramiding_cfg.get("add_interval_bars", 0) or 0)
            )
            if can_add:
                gross_margin, entry_fee, margin, notional = _calc_leveraged_entry_values(i, c_price, signal_direction)
                if gross_margin <= 0 or margin <= 0 or notional <= 0:
                    pyramiding_skip_min_entry_count += 1
                else:
                    total_fee_paid += entry_fee
                    cap -= entry_fee
                    _register_position(
                        _make_position(
                            entry_idx=i,
                            entry_ts=idx,
                            entry_price=c_price,
                            direction=signal_direction,
                            margin=margin,
                            notional=notional,
                            liq_p=_liq_price(c_price, signal_direction),
                            entry_fee=entry_fee,
                            order_label="成行",
                            signal_ts=idx,
                            wait_bars=0,
                        ),
                        add_to_position=True,
                    )

        if pending_order is not None and i > int(pending_order.get("placed_idx", -1)):
            pending = dict(pending_order)
            is_add_order = bool(pending.get("add_to_position", False))
            pending_direction = int(pending.get("direction", 0) or 0)
            matching_positions = _positions_for_direction(positions, pending_direction) if pending_direction != 0 else []
            if is_add_order and not matching_positions:
                pending_order = None
            elif positions and not is_add_order:
                pending_order = None

            if pending_order is not None:
                limit_price = float(pending.get("limit_price", c_price) or c_price)
                if _limit_price_touched(l_price, h_price, limit_price):
                    pending_order = None
                    gross_margin, entry_fee, margin, notional = _calc_leveraged_entry_values(i, limit_price, pending_direction)
                    if gross_margin <= 0 or margin <= 0 or notional <= 0:
                        pyramiding_skip_min_entry_count += 1
                    else:
                        total_fee_paid += entry_fee
                        cap -= entry_fee
                        _register_position(
                            _make_position(
                                entry_idx=i,
                                entry_ts=idx,
                                entry_price=limit_price,
                                direction=pending_direction,
                                margin=margin,
                                notional=notional,
                                liq_p=_liq_price(limit_price, pending_direction),
                                entry_fee=entry_fee,
                                order_label="指値",
                                signal_ts=pending.get("placed_time", idx),
                                wait_bars=i - int(pending.get("placed_idx", i)),
                            ),
                            add_to_position=is_add_order,
                        )
                        limit_order_filled_count += 1
                else:
                    age_bars = i - int(pending_order.get("placed_idx", i))
                    if timeout_bars > 0 and age_bars >= timeout_bars:
                        pending_order = None
                        limit_order_expired_count += 1

        if not positions and cap > 0:
            direction = _entry_direction(sig)

            if pending_order is not None:
                if direction != 0 and direction != int(pending_order.get("direction", 0)):
                    pending_order = _build_pending_limit_order(
                        direction=direction,
                        placed_idx=i,
                        placed_time=idx,
                        reference_price=c_price,
                        limit_offset_pct=limit_offset_pct,
                    )
                    if pending_order is not None:
                        limit_order_replaced_count += 1
                        limit_order_placed_count += 1
            elif direction != 0:
                if order_type == "limit":
                    pending_order = _build_pending_limit_order(
                        direction=direction,
                        placed_idx=i,
                        placed_time=idx,
                        reference_price=c_price,
                        limit_offset_pct=limit_offset_pct,
                    )
                    if pending_order is not None:
                        limit_order_placed_count += 1
                else:
                    gross_margin, entry_fee, margin, notional = _calc_leveraged_entry_values(i, c_price, direction)
                    if gross_margin <= 0 or margin <= 0 or notional <= 0:
                        pyramiding_skip_min_entry_count += 1
                    else:
                        total_fee_paid += entry_fee
                        cap -= entry_fee
                        _register_position(
                            _make_position(
                                entry_idx=i,
                                entry_ts=idx,
                                entry_price=c_price,
                                direction=direction,
                                margin=margin,
                                notional=notional,
                                liq_p=_liq_price(c_price, direction),
                                entry_fee=entry_fee,
                                order_label="成行",
                                signal_ts=idx,
                                wait_bars=0,
                            ),
                            add_to_position=False,
                        )
        elif (
            positions
            and pyramiding_cfg.get("enabled")
            and order_type == "limit"
            and pending_order is None
            and cap > 0
        ):
            signal_direction = _entry_direction(sig)
            matching_positions = _positions_for_direction(positions, signal_direction) if signal_direction != 0 else []
            current_legs = len(matching_positions)
            last_add_idx = _max_last_add_idx_for_direction(positions, signal_direction, i)
            can_add = (
                signal_direction != 0
                and bool(matching_positions)
                and _pyramiding_has_capacity(pyramiding_cfg, current_legs)
                and (i - last_add_idx) >= int(pyramiding_cfg.get("add_interval_bars", 0) or 0)
            )
            if can_add:
                pending_order = _build_pending_limit_order(
                    direction=signal_direction,
                    placed_idx=i,
                    placed_time=idx,
                    reference_price=c_price,
                    limit_offset_pct=limit_offset_pct,
                    add_to_position=True,
                )
                if pending_order is not None:
                    limit_order_placed_count += 1

        exposure_cap.observe_close(cap, positions, c_price)
        if positions and c_price is not None:
            total_unreal = 0.0
            for pos in positions:
                entry = float(pos.get("entry_price", 0.0) or 0.0)
                notional = float(pos.get("notional", 0.0) or 0.0)
                direction = int(pos.get("direction", 1) or 1)
                if entry > 0:
                    total_unreal += notional * (c_price - entry) / entry * direction
            equity_curve.append((idx, round(cap + total_unreal, 4)))
        else:
            equity_curve.append((idx, round(cap, 4)))

    if positions and len(df) > 0:
        last_price = float(close.iloc[-1])
        last_ts = df.index[-1]
        for pos in list(positions):
            _close_position_qty(pos, float(pos.get("qty", 0.0) or 0.0), last_price, "期間終了（強制）", last_ts, len(df) - 1)
        equity_curve[-1] = (last_ts, round(cap, 4))

    eq_df = pd.DataFrame(equity_curve, columns=["time", "equity"]).dropna()
    stats = _calc_stats(trades, initial_capital, cap, eq_df)
    stats["leverage"] = lev
    stats["margin_mode"] = margin_mode
    stats["liquidation_count"] = liquidation_count
    stats["total_fee_paid"] = round(total_fee_paid, 4)
    stats["total_fr_cost_est"] = round(total_fr_cost, 4)
    stats["fee_impact_pct"] = round(total_fee_paid / initial_capital * 100, 3) if initial_capital else 0.0
    stats["fr_impact_pct_est"] = round(abs(total_fr_cost) / initial_capital * 100, 3) if initial_capital else 0.0
    stats["funding_cost_source"] = "history" if funding_history is not None and not funding_history.empty else "estimated"
    stats["entry_order_type"] = order_type
    stats["limit_offset_pct"] = float(limit_offset_pct)
    stats["limit_timeout_bars"] = timeout_bars
    stats["limit_order_placed_count"] = limit_order_placed_count
    stats["limit_order_filled_count"] = limit_order_filled_count
    stats["limit_order_expired_count"] = limit_order_expired_count
    stats["limit_order_replaced_count"] = limit_order_replaced_count
    stats["pending_limit_order_count"] = 1 if pending_order is not None else 0
    resolved_tp_pct = float(exit_cfg["tp_pct"]) if "tp_pct" in exit_cfg else float(tp_pct)
    resolved_sl_pct = float(exit_cfg["sl_pct"]) if "sl_pct" in exit_cfg else float(sl_pct)
    effective_settings = _effective_settings_snapshot(
        exit_mode=resolved_exit_mode,
        position_size_pct=position_size_pct,
        tp_pct=resolved_tp_pct,
        sl_pct=resolved_sl_pct,
        allow_short=allow_short,
        entry_side_only=entry_side_only,
        taker_fee_rate=taker_rate,
        maker_fee_rate=maker_rate,
        slippage_pct=slippage_pct,
    )
    exposure_cap.add_stats(stats, effective_settings)
    if "POSITION_SIZE_MODE" in (algo_params or {}):
        stats["position_size_mode"] = position_size_mode
        effective_settings["position_size_mode"] = position_size_mode
    if "PYRAMIDING_UNLIMITED_ENTRIES" in (algo_params or {}):
        unlimited = bool(pyramiding_cfg["unlimited_entries"])
        stats["pyramiding_unlimited_entries"] = unlimited
        effective_settings["pyramiding_unlimited_entries"] = unlimited
        effective_settings["pyramiding_max_entries"] = int(pyramiding_cfg["max_entries"])
    stats["position_size_pct"] = effective_settings["position_size_pct"]
    stats["tp_pct"] = effective_settings["tp_pct"]
    stats["sl_pct"] = effective_settings["sl_pct"]
    stats["exit_mode"] = effective_settings["exit_mode"]
    stats["tp_sl_active"] = effective_settings["tp_sl_active"]
    stats["allow_short"] = effective_settings["allow_short"]
    stats["effective_settings"] = effective_settings
    stats["pyramiding_enabled"] = bool(pyramiding_cfg.get("enabled"))
    stats["pyramiding_max_entries"] = int(pyramiding_cfg["max_entries"])
    stats["pyramiding_add_interval_bars"] = int(pyramiding_cfg.get("add_interval_bars", 0) or 0)
    stats["pyramiding_min_entry_usd"] = round(float(pyramiding_cfg.get("min_entry_usd", 10.0) or 10.0), 4)
    stats["pyramiding_add_count"] = int(pyramiding_add_count)
    stats["pyramiding_skipped_min_entry_count"] = int(pyramiding_skip_min_entry_count)
    stats["max_entry_leg_count"] = int(max_entry_leg_count)

    return {
        "trades": trades,
        "equity": eq_df,
        "stats": stats,
        "final_capital": cap,
        "mode": "leveraged",
        "liquidation_count": liquidation_count,
    }

def run_backtest_leveraged(
    df: pd.DataFrame,
    signals: pd.Series,
    initial_capital: float = 10_000.0,
    position_size_pct: float = 100.0,
    leverage: float = 1.0,
    margin_mode: str = "isolated",
    tp_pct: float = 5.0,
    sl_pct: float = 3.0,
    exit_mode: str = "tp_sl",
    allow_short: bool = True,
    fee_rate: float = 0.00055,
    funding_rate_per_8h: float = 0.01,
    bar_minutes: int = 60,
    funding_history: pd.DataFrame | None = None,
    entry_order_type: str = "market",
    limit_offset_pct: float = 0.0,
    limit_timeout_bars: int = 0,
    algo_params: dict | None = None,
    liquidation_monitor_df: pd.DataFrame | None = None,
    slippage_pct: float = 0.0,
    exit_defaults: dict | None = None,
    maker_fee_rate: float | None = None,
) -> dict:
    _validate_account_lot_options(
        algo_params, leveraged=True,
        exit_mode=_build_exit_config(
            algo_params, default_exit_mode=exit_mode, default_tp_pct=tp_pct,
            default_sl_pct=sl_pct, defaults=exit_defaults,
        )["exit_mode"],
    )
    def _run_segment(seg_df: pd.DataFrame, seg_signals: pd.Series, seg_capital: float, seg_params: dict | None) -> dict:
        return _run_backtest_leveraged_independent_legs(
            df=seg_df,
            signals=seg_signals,
            initial_capital=seg_capital,
            position_size_pct=position_size_pct,
            leverage=leverage,
            margin_mode=margin_mode,
            tp_pct=tp_pct,
            sl_pct=sl_pct,
            exit_mode=exit_mode,
            allow_short=allow_short,
            fee_rate=fee_rate,
            funding_rate_per_8h=funding_rate_per_8h,
            bar_minutes=bar_minutes,
            funding_history=funding_history,
            entry_order_type=entry_order_type,
            limit_offset_pct=limit_offset_pct,
            limit_timeout_bars=limit_timeout_bars,
            algo_params=seg_params,
            liquidation_monitor_df=liquidation_monitor_df,
            slippage_pct=slippage_pct,
            exit_defaults=exit_defaults,
            maker_fee_rate=maker_fee_rate,
        )

    dd_wrapped = _run_dd_stop_wrapper(
        df=df,
        signals=signals,
        initial_capital=initial_capital,
        algo_params=algo_params,
        mode="leveraged",
        want_snapshots=False,
        run_segment=_run_segment,
    )
    if dd_wrapped is not None:
        return dd_wrapped
    return _run_segment(df, signals, initial_capital, algo_params)

def execute_portfolio(code: str, df: pd.DataFrame, params: dict) -> dict | None:
    """
    アルゴコードを exec して generate_portfolio(df, params) を呼び出す。
    generate_portfolio が存在すればその結果を返し、なければ None を返す。

    戻り値: dict (equity / main_qty / sub_qty / trades / ...) or None
    """
    # BOM（U+FEFF）を自動除去
    code = code.lstrip("\ufeff")

    # バグ修正: パラメータをコード文字列に挿入せず名前空間に直接渡す。
    ns: dict[str, Any] = {
        "pd": pd, "np": np, "math": math, "_calc_rsi": _calc_rsi,
    }
    # params の各値を ns に直接展開（文字列連結を一切しない）
    for k, v in params.items():
        ns[k] = v

    try:
        exec(compile(code, "<algo>", "exec"), ns)
    except Exception as e:
        raise RuntimeError(f"アルゴコードの実行エラー:\n{e}\n\n{traceback.format_exc()}")

    # PARAM の現在値をコード内定数より優先したいので、exec 後にも再注入する。
    # generate_portfolio が globals を直接参照するアルゴでも、STEP3/optimizer 値を反映させる。
    for k, v in params.items():
        ns[k] = v

    if "generate_portfolio" not in ns:
        return None  # ポートフォリオモード非対応

    require_dataframe_columns(df, ns)

    try:
        result = ns["generate_portfolio"](frame_for_algo(df), params)
    except Exception as e:
        raise RuntimeError(f"`generate_portfolio` 実行エラー:\n{e}\n\n{traceback.format_exc()}")

    if not isinstance(result, dict):
        raise TypeError(
            f"generate_portfolio の戻り値は dict である必要があります（実際: {type(result)}）"
        )
    return result

def _build_portfolio_runtime_params(
    params: dict | None,
    *,
    bar_minutes: int | float | None = None,
    initial_capital: float | None = None,
    position_size_pct: float | None = None,
    taker_fee_rate_pct: float | None = None,
    funding_rate_per_8h_pct: float | None = None,
    use_leverage: bool | None = None,
    leverage: float | None = None,
    margin_mode: str | None = None,
    entry_order_type: str | None = None,
    limit_offset_pct: float | None = None,
    limit_timeout_bars: int | float | None = None,
    funding_history: pd.DataFrame | None = None,
    funding_histories: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """
    generate_portfolio 向けに、STEP4 / optimizer の実行条件を
    BOT_LAB_* キーへ正規化して注入する。
    """
    out = dict(params or {})

    if bar_minutes is not None:
        try:
            out["BOT_LAB_BAR_MINUTES"] = int(round(float(bar_minutes)))
        except Exception:
            pass
    if initial_capital is not None:
        try:
            out["BOT_LAB_INITIAL_CAPITAL"] = float(initial_capital)
        except Exception:
            pass
    if position_size_pct is not None:
        try:
            out["BOT_LAB_POSITION_SIZE_PCT"] = float(position_size_pct)
        except Exception:
            pass
    if taker_fee_rate_pct is not None:
        try:
            out["BOT_LAB_TAKER_FEE_RATE"] = float(taker_fee_rate_pct)
        except Exception:
            pass
    if funding_rate_per_8h_pct is not None:
        try:
            out["BOT_LAB_FUNDING_RATE_PER_8H"] = float(funding_rate_per_8h_pct)
        except Exception:
            pass
    if use_leverage is not None:
        out["BOT_LAB_USE_LEVERAGE"] = bool(use_leverage)
    if leverage is not None:
        try:
            out["BOT_LAB_LEVERAGE"] = float(leverage)
        except Exception:
            pass
    if margin_mode is not None:
        _mm = str(margin_mode or "").strip().lower()
        if _mm:
            out["BOT_LAB_MARGIN_MODE"] = "cross" if "cross" in _mm else "isolated"
    if entry_order_type is not None:
        _entry = str(entry_order_type or "").strip().lower()
        if _entry:
            out["BOT_LAB_ENTRY_ORDER_TYPE"] = "limit" if _entry == "limit" else "market"
    if limit_offset_pct is not None:
        try:
            out["BOT_LAB_LIMIT_OFFSET_PCT"] = float(limit_offset_pct)
        except Exception:
            pass
    if limit_timeout_bars is not None:
        try:
            out["BOT_LAB_LIMIT_TIMEOUT_BARS"] = max(0, int(round(float(limit_timeout_bars))))
        except Exception:
            pass
    if funding_history is not None and not funding_history.empty:
        out["BOT_LAB_SINGLE_FUNDING_HISTORY"] = funding_history
    if funding_histories:
        out["BOT_LAB_FUNDING_HISTORIES"] = funding_histories

    return out

def _resolve_portfolio_initial_capital(
    portfolio_result: dict | None,
    fallback_initial_capital: float,
) -> float:
    """
    generate_portfolio 結果が実際に使った初期資産を返していればそれを優先し、
    なければ UI / optimizer 側の値へフォールバックする。
    """
    result = dict(portfolio_result or {})
    stats = dict(result.get("stats") or {})
    for candidate in (
        result.get("initial_capital"),
        stats.get("initial_capital"),
        fallback_initial_capital,
    ):
        try:
            value = float(candidate)
        except Exception:
            continue
        if math.isfinite(value) and value > 0:
            return value
    try:
        return float(fallback_initial_capital)
    except Exception:
        return 10000.0

def _coerce_equity_df(
    eq_obj: Any,
    *,
    time_col: str = "time",
    value_col: str = "equity",
) -> pd.DataFrame:
    """
    equity カーブ入力を `time` / `equity` の DataFrame へ正規化する。

    対応入力:
    - DataFrame（time/equity列あり）
    - DataFrame（DatetimeIndex + equity列）
    - Series（DatetimeIndex を想定）
    - list[dict] / list[tuple]
    """
    _empty = pd.DataFrame(columns=[time_col, value_col])

    if eq_obj is None:
        return _empty

    out: pd.DataFrame

    if isinstance(eq_obj, pd.DataFrame):
        if time_col in eq_obj.columns and value_col in eq_obj.columns:
            out = eq_obj[[time_col, value_col]].copy()
        elif value_col in eq_obj.columns:
            out = eq_obj[[value_col]].copy().reset_index()
            out = out.rename(columns={out.columns[0]: time_col, out.columns[1]: value_col})
        elif eq_obj.shape[1] >= 2:
            out = eq_obj.iloc[:, :2].copy()
            out.columns = [time_col, value_col]
        elif eq_obj.shape[1] == 1:
            out = eq_obj.copy().reset_index()
            out = out.rename(columns={out.columns[0]: time_col, out.columns[1]: value_col})
        else:
            return _empty
    elif isinstance(eq_obj, pd.Series):
        out = eq_obj.rename(value_col).reset_index()
        out = out.rename(columns={out.columns[0]: time_col, out.columns[1]: value_col})
    elif isinstance(eq_obj, (list, tuple)):
        if not eq_obj:
            return _empty
        first = eq_obj[0]
        if isinstance(first, dict):
            tmp = pd.DataFrame(eq_obj)
            if tmp.empty:
                return _empty
            src_time = time_col if time_col in tmp.columns else tmp.columns[0]
            if value_col in tmp.columns:
                src_value = value_col
            elif "equity" in tmp.columns:
                src_value = "equity"
            else:
                src_value = tmp.columns[-1]
            out = tmp[[src_time, src_value]].copy()
            out.columns = [time_col, value_col]
        elif isinstance(first, (list, tuple)) and len(first) >= 2:
            out = pd.DataFrame(eq_obj)
            out = out.iloc[:, :2].copy()
            out.columns = [time_col, value_col]
        else:
            return _empty
    else:
        return _empty

    out[time_col] = pd.to_datetime(out[time_col], errors="coerce")
    out[value_col] = pd.to_numeric(out[value_col], errors="coerce")
    out = out.dropna(subset=[time_col, value_col])
    if out.empty:
        return _empty
    out = out.sort_values(time_col).drop_duplicates(subset=[time_col], keep="last").reset_index(drop=True)
    return out

def _merge_component_equity_curves(curves: dict[str, Any]) -> pd.DataFrame:
    """
    複数 bot の equity カーブを時刻でアウタージョインし、前方補完で合算する。
    各 bot の開始前は最初の有効値で埋め、未稼働 bot は 0 とみなす。
    """
    _parts: list[pd.Series] = []
    for _name, _eq_obj in (curves or {}).items():
        _eq_df = _coerce_equity_df(_eq_obj)
        if _eq_df.empty:
            continue
        _parts.append(_eq_df.set_index("time")["equity"].rename(str(_name)))

    if not _parts:
        return pd.DataFrame(columns=["time", "equity"])

    merged = pd.concat(_parts, axis=1).sort_index().ffill()
    for _col in merged.columns:
        merged[_col] = merged[_col].bfill()
    merged = merged.fillna(0.0)
    merged["equity"] = merged.sum(axis=1)
    merged.index.name = "time"
    return merged.reset_index()

def run_backtest_pair(
    df: pd.DataFrame,
    signals: pd.Series,
    initial_capital: float = 10000.0,
    fee_rate: float = 0.001,
    main_col: str = "avax_close",
    sub_col:  str = "btc_close",
    main_symbol: str = "AVAX",
    sub_symbol:  str = "BTC",
    trade_unit_mode: str = "ratio",   # "ratio" or "fixed"
    trade_ratio: float = 1.0,         # ratio モード: 何割を交換するか (0〜1)
    trade_fixed: float = 0.0,         # fixed モード: 固定USD分を交換
) -> dict:
    """
    2資産ペアトレード用バックテストエンジン。

    signal=1  → main を買い（sub を売る）
    signal=-1 → main を売り（sub を買う）
    signal=0  → 何もしない

    成績は USD 評価額（main×価格 + sub×価格）で計算する。
    また main/sub それぞれの保有量推移も記録する。

    対応する df カラム:
      main_col: メイン通貨の終値列（デフォルト: avax_close）
      sub_col:  サブ通貨の終値列（デフォルト: btc_close）
    """
    # 価格列を取得
    if main_col not in df.columns or sub_col not in df.columns:
        # フォールバック探索
        for cand in ["avax_close", "close", "AVAXUSDT"]:
            if cand in df.columns and main_col not in df.columns:
                main_col = cand
        for cand in ["btc_close", "close_btc", "BTCUSDT"]:
            if cand in df.columns and sub_col not in df.columns:
                sub_col = cand

    main_prices = pd.to_numeric(df.get(main_col, pd.Series(dtype=float)), errors="coerce")
    sub_prices  = pd.to_numeric(df.get(sub_col,  pd.Series(dtype=float)), errors="coerce")

    if main_prices.isna().all() or sub_prices.isna().all():
        cols_str = str(list(df.columns))
        raise ValueError(
            "価格列が見つかりません。df カラム: " + cols_str +
            f"  指定: main_col={main_col}, sub_col={sub_col}"
        )

    # 初期保有量（半々で購入）
    initial_usdt = float(initial_capital)
    half = initial_usdt / 2.0

    # 最初の有効価格を取得
    first_main = float(next((main_prices.iloc[i] for i in range(len(main_prices))
                             if not math.isnan(float(main_prices.iloc[i])) and float(main_prices.iloc[i]) > 0), 0))
    first_sub  = float(next((sub_prices.iloc[i]  for i in range(len(sub_prices))
                             if not math.isnan(float(sub_prices.iloc[i]))  and float(sub_prices.iloc[i])  > 0), 0))

    if first_main <= 0 or first_sub <= 0:
        raise ValueError("最初の有効価格が取得できませんでした。データを確認してください。")

    main_hold = half / first_main   # メイン通貨の保有量（枚数）
    sub_hold  = half / first_sub    # サブ通貨の保有量（枚数）

    trades: list[dict] = []
    equity_curve: list[tuple] = []
    main_qty_curve: list[tuple] = []   # メイン通貨枚数推移
    sub_qty_curve:  list[tuple] = []   # サブ通貨枚数推移

    def _equity(mp: float, sp: float) -> float:
        return main_hold * mp + sub_hold * sp

    for i, idx in enumerate(df.index):
        mp = float(main_prices.iloc[i]) if i < len(main_prices) else float("nan")
        sp = float(sub_prices.iloc[i])  if i < len(sub_prices)  else float("nan")
        sig = int(signals.iloc[i]) if i < len(signals) else 0

        if math.isnan(mp) or math.isnan(sp) or mp <= 0 or sp <= 0:
            eq = _equity(
                float(main_prices.ffill().iloc[i]) if not main_prices.ffill().empty else 0,
                float(sub_prices.ffill().iloc[i])  if not sub_prices.ffill().empty  else 0,
            )
            equity_curve.append((idx, round(eq, 4)))
            main_qty_curve.append((idx, round(main_hold, 6)))
            sub_qty_curve.append((idx,  round(sub_hold,  8)))
            continue

        main_hold_before = main_hold
        sub_hold_before  = sub_hold
        traded = False
        direction_str = ""

        if sig == 1:
            # main を買い（sub を売る）
            # 交換するUSD量を決定
            if trade_unit_mode == "fixed" and trade_fixed > 0:
                sell_usd = min(trade_fixed, sub_hold * sp * (1 - fee_rate))
            else:
                sell_usd = sub_hold * sp * trade_ratio

            if sell_usd > 0 and sub_hold * sp > 1e-8:
                sub_sell_qty = sell_usd / sp
                sub_sell_qty = min(sub_sell_qty, sub_hold)
                received_usd = sub_sell_qty * sp * (1 - fee_rate)
                main_buy_qty = received_usd / mp / (1 + fee_rate)
                sub_hold  -= sub_sell_qty
                main_hold += main_buy_qty
                traded = True
                direction_str = f"{sub_symbol}売→{main_symbol}買"

        elif sig == -1:
            # main を売り（sub を買う）
            if trade_unit_mode == "fixed" and trade_fixed > 0:
                sell_usd = min(trade_fixed, main_hold * mp * (1 - fee_rate))
            else:
                sell_usd = main_hold * mp * trade_ratio

            if sell_usd > 0 and main_hold * mp > 1e-8:
                main_sell_qty = sell_usd / mp
                main_sell_qty = min(main_sell_qty, main_hold)
                received_usd  = main_sell_qty * mp * (1 - fee_rate)
                sub_buy_qty   = received_usd / sp / (1 + fee_rate)
                main_hold -= main_sell_qty
                sub_hold  += sub_buy_qty
                traded = True
                direction_str = f"{main_symbol}売→{sub_symbol}買"

        if traded:
            eq_after = _equity(mp, sp)
            eq_before = main_hold_before * mp + sub_hold_before * sp
            pnl_usd = eq_after - eq_before
            pnl_pct = pnl_usd / eq_before * 100 if eq_before > 0 else 0.0
            trades.append({
                "entry_time":       idx,
                "exit_time":        idx,
                "direction":        direction_str,
                "main_symbol":      main_symbol,
                "sub_symbol":       sub_symbol,
                "main_price":       round(mp, 6),
                "sub_price":        round(sp, 6),
                "main_hold_after":  round(main_hold, 6),
                "sub_hold_after":   round(sub_hold, 8),
                "pnl_pct":          round(pnl_pct, 4),
                "pnl_usd":          round(pnl_usd, 4),
                "bars_held":        1,
                "exit_reason":      direction_str,
            })

        eq = _equity(mp, sp)
        equity_curve.append((idx, round(eq, 4)))
        main_qty_curve.append((idx, round(main_hold, 6)))
        sub_qty_curve.append((idx,  round(sub_hold,  8)))

    final_capital = equity_curve[-1][1] if equity_curve else initial_capital
    eq_df = pd.DataFrame(equity_curve, columns=["time", "equity"]).dropna()
    main_qty_df = pd.DataFrame(main_qty_curve, columns=["time", "qty"]).dropna()
    sub_qty_df  = pd.DataFrame(sub_qty_curve,  columns=["time", "qty"]).dropna()

    stats = _calc_stats(trades, initial_capital, final_capital, eq_df)
    stats["final_main_hold"] = round(main_hold, 6)
    stats["final_sub_hold"]  = round(sub_hold,  8)
    stats["initial_main_hold"] = round(half / first_main, 6)
    stats["initial_sub_hold"]  = round(half / first_sub,  8)
    stats["main_symbol"] = main_symbol
    stats["sub_symbol"]  = sub_symbol

    return {
        "trades":        trades,
        "equity":        eq_df,
        "main_qty":      main_qty_df,
        "sub_qty":       sub_qty_df,
        "stats":         stats,
        "final_capital": final_capital,
        "mode":          "pair",
    }

def run_backtest_multi(
    df: pd.DataFrame,
    signals: pd.Series,
    initial_capital: float = 10000.0,
    fee_rate: float = 0.001,
    asset_cols: list[str] | None = None,
    asset_symbols: list[str] | None = None,
    trade_ratio: float = 0.5,
    rotation_mode: str = "signal_target",
    compare_interval_bars: int = 24,
    lookback_bars: int = 24,
    source_rank_n: int = 1,
    target_rank_n: int = 1,
    rotation_stage_multipliers: str | list[float] | None = None,
    min_rotation_usd: float = 10.0,
    entry_anchored_rotation: bool = False,
    min_spread_over_fee_pct: float = 0.0,
    fixed_transfer_usd: float = 0.0,
    funding_rate_per_8h: float = 0.0,
    bar_minutes: int = 60,
    funding_histories: dict[str, pd.DataFrame] | None = None,
) -> dict:
    """
    N資産循環トレード用バックテストエンジン。
    最大5資産程度まで対応（手数料考慮）。

    rotation_mode:
      - "signal_target": 従来どおり signals の整数値 0〜N-1 を目標資産として使う
      - "leader_laggard": 一定間隔ごとに直近成績を比較し、強い資産から弱い資産へ回す

    資産リストの例（asset_cols）:
      ["btc_close", "eth_close", "avax_close", "sol_close", "bnb_close"]

    trade_ratio: 乗り換え時の基準割合（デフォルト0.5=50%）
    entry_anchored_rotation: True の場合、各資産の平均取得単価からの損益率で強弱を比較
    min_spread_over_fee_pct: strongest - weakest の差が、
      想定往復手数料(売り+買い) + この値 を超えたときだけ回転
    fixed_transfer_usd: 0 より大きい場合、比率ではなく固定USD額 × 段階倍率で回転
    funding_histories: {SYMBOL: funding_history_df} を渡すと、各銘柄ごとの実FRを加味する

    returns dict with:
      trades, equity, holdings_df（各資産の保有量推移）, values_df（各資産の評価額推移）,
      weights_df（各資産配分推移）, stats, final_capital, mode="multi"
    """
    def _as_bool(raw: object, default: bool = False) -> bool:
        if raw is None:
            return default
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, (int, float)):
            return raw != 0
        txt = str(raw).strip().lower()
        if txt in {"1", "true", "yes", "on"}:
            return True
        if txt in {"0", "false", "no", "off", ""}:
            return False
        return default

    def _parse_stage_multipliers(raw: str | list[float] | None) -> list[float]:
        if raw is None:
            return [1.0, 0.8, 0.6, 0.4]
        if isinstance(raw, (list, tuple)):
            vals = []
            for v in raw:
                try:
                    vals.append(float(v))
                except Exception:
                    continue
            return [max(0.0, min(1.0, x)) for x in vals] or [1.0]
        text = str(raw).replace("／", ",").replace("/", ",").replace(" ", "")
        vals = []
        for tok in text.split(","):
            if not tok:
                continue
            try:
                vals.append(float(tok))
            except Exception:
                continue
        return [max(0.0, min(1.0, x)) for x in vals] or [1.0]

    if asset_cols is None:
        # dfから自動検出（_close で終わるカラム）
        asset_cols = [c for c in df.columns if c.endswith("_close") or c == "close"]
        if not asset_cols:
            raise ValueError("asset_cols が指定されておらず、自動検出もできませんでした。")

    n_assets = len(asset_cols)
    if n_assets < 2:
        raise ValueError(f"マルチ資産モードには2資産以上が必要です（検出: {n_assets}）")

    if asset_symbols is None:
        asset_symbols = [c.replace("_close", "").upper() for c in asset_cols]

    rotation_mode = str(rotation_mode or "signal_target").strip().lower()
    if rotation_mode not in {"signal_target", "leader_laggard"}:
        rotation_mode = "signal_target"

    compare_interval_bars = max(1, int(compare_interval_bars or 1))
    lookback_bars = max(1, int(lookback_bars or 1))
    source_rank_n = max(1, int(source_rank_n or 1))
    target_rank_n = max(1, int(target_rank_n or 1))
    trade_ratio = max(0.0, min(1.0, float(trade_ratio or 0.0)))
    min_rotation_usd = max(0.0, float(min_rotation_usd or 0.0))
    entry_anchored_rotation = _as_bool(entry_anchored_rotation, False)
    min_spread_over_fee_pct = max(0.0, float(min_spread_over_fee_pct or 0.0))
    fixed_transfer_usd = max(0.0, float(fixed_transfer_usd or 0.0))
    stage_multipliers = _parse_stage_multipliers(rotation_stage_multipliers)
    funding_histories = funding_histories or {}

    # 価格データを取得
    prices: list[pd.Series] = []
    for col in asset_cols:
        if col in df.columns:
            prices.append(pd.to_numeric(df[col], errors="coerce"))
        else:
            prices.append(pd.Series([float("nan")] * len(df), index=df.index))

    # 初期保有量：均等分散
    initial_usdt = float(initial_capital)
    per_asset = initial_usdt / n_assets

    # 最初の有効価格で保有量を計算
    holdings: list[float] = []
    first_prices: list[float] = []
    for ps in prices:
        fp = float(next((ps.iloc[i] for i in range(len(ps))
                         if not math.isnan(float(ps.iloc[i])) and float(ps.iloc[i]) > 0), 0))
        first_prices.append(fp)
        holdings.append(per_asset / fp if fp > 0 else 0.0)
    cost_basis_prices = [fp if fp > 0 else 0.0 for fp in first_prices]

    trades: list[dict] = []
    equity_curve: list[tuple] = []
    holdings_history: list[dict] = []  # 各バーの保有量スナップショット
    values_history: list[dict] = []    # 各バーの評価額スナップショット
    weights_history: list[dict] = []   # 各バーの配分(%)スナップショット
    total_fee_paid = 0.0
    total_fr_cost = 0.0
    rotation_checks = 0
    rotation_volume_usd = 0.0
    contribution_map = {sym: 0.0 for sym in asset_symbols}
    funding_cost_map = {sym: 0.0 for sym in asset_symbols}
    prev_prices: list[float] | None = None
    cash_balance = 0.0

    for i, idx in enumerate(df.index):
        # 現在価格を取得
        cur_prices = []
        valid = True
        for ps in prices:
            p = float(ps.iloc[i]) if i < len(ps) else float("nan")
            if math.isnan(p) or p <= 0:
                valid = False
            cur_prices.append(p)

        if not valid:
            # 直前の評価額を使い回す
            if equity_curve:
                equity_curve.append((idx, equity_curve[-1][1]))
            else:
                equity_curve.append((idx, initial_capital))
            holdings_history.append({"time": idx, **{s: holdings[j] for j, s in enumerate(asset_symbols)}})
            values_history.append({"time": idx, **{s: 0.0 for s in asset_symbols}})
            weights_history.append({"time": idx, **{s: 0.0 for s in asset_symbols}})
            continue

        # 現保有がそのバーでどの銘柄の値動きに乗ったかを集計
        if prev_prices is not None:
            prev_idx = df.index[i - 1] if i > 0 else idx
            for j, sym in enumerate(asset_symbols):
                contribution_map[sym] += holdings[j] * (cur_prices[j] - prev_prices[j])
                prev_notional = max(float(holdings[j]) * float(prev_prices[j]), 0.0)
                fr_cost_usd = _calc_funding_cost(
                    notional=prev_notional,
                    direction=1,
                    entry_time=prev_idx,
                    exit_time=idx,
                    funding_history=funding_histories.get(sym),
                    funding_rate_per_8h=funding_rate_per_8h,
                    bars_held=1,
                    bar_minutes=bar_minutes,
                )
                if abs(fr_cost_usd) > 1e-12:
                    cash_balance -= fr_cost_usd
                    total_fr_cost += fr_cost_usd
                    funding_cost_map[sym] += fr_cost_usd
                    contribution_map[sym] -= fr_cost_usd

        sig = int(signals.iloc[i]) if i < len(signals) else -1

        if rotation_mode == "signal_target":
            # シグナルが有効な資産インデックスなら乗り換え処理
            if 0 <= sig < n_assets:
                target_idx = sig
                eq_before = sum(holdings[j] * cur_prices[j] for j in range(n_assets)) + cash_balance
                rotated_usd_before = rotation_volume_usd

                for src_idx in range(n_assets):
                    if src_idx == target_idx:
                        continue
                    src_qty = holdings[src_idx] * trade_ratio
                    gross_sell_usd = src_qty * cur_prices[src_idx]
                    if gross_sell_usd < max(1.0, min_rotation_usd):
                        continue

                    sell_fee = gross_sell_usd * fee_rate
                    usd_after_sell_fee = gross_sell_usd - sell_fee
                    buy_notional = usd_after_sell_fee / (1 + fee_rate)
                    buy_fee = buy_notional * fee_rate
                    buy_qty = buy_notional / cur_prices[target_idx] if cur_prices[target_idx] > 0 else 0.0

                    prev_target_qty = holdings[target_idx]
                    prev_target_cost = prev_target_qty * cost_basis_prices[target_idx]
                    holdings[src_idx] -= src_qty
                    holdings[target_idx] += buy_qty
                    if holdings[src_idx] <= 1e-12:
                        holdings[src_idx] = 0.0
                        # entry_anchor 比較では、いったん保有が 0 になっても
                        # その銘柄を将来の「再買い候補」として比較し続けたい。
                        # ここで買値基準を消すと比較対象の母集団が縮み、
                        # 最終的に 1 銘柄へ極端に集中しやすくなる。
                        # そのため、数量だけ 0 にして基準価格は保持する。
                    if holdings[target_idx] > 0 and buy_qty > 0:
                        added_cost_usd = usd_after_sell_fee
                        cost_basis_prices[target_idx] = (prev_target_cost + added_cost_usd) / holdings[target_idx]
                    total_fee_paid += sell_fee + buy_fee
                    contribution_map[asset_symbols[src_idx]] -= sell_fee
                    contribution_map[asset_symbols[target_idx]] -= buy_fee
                    rotation_volume_usd += gross_sell_usd

                eq_after = sum(holdings[j] * cur_prices[j] for j in range(n_assets)) + cash_balance
                pnl_usd = eq_after - eq_before
                pnl_pct = pnl_usd / eq_before * 100 if eq_before > 0 else 0.0

                # 「損益が動いたか」で記録するとバグる。回転は評価額を移すだけ
                # なので、手数料0の設定だと eq_after == eq_before になり、
                # 実際に何万回回っていても trades が空＝0トレードに見えていた。
                # 記録の条件は「回したかどうか」であって、損益ではない。
                if rotation_volume_usd > rotated_usd_before:
                    trades.append({
                        "trade_type": "Rotation",
                        "entry_time": idx,
                        "exit_time": idx,
                        "direction": f"→{asset_symbols[target_idx]}",
                        "target_asset": asset_symbols[target_idx],
                        "pnl_pct": round(pnl_pct, 4),
                        "pnl_usd": round(pnl_usd, 4),
                        "bars_held": 1,
                        "exit_reason": f"資産シフト→{asset_symbols[target_idx]}",
                        **{f"{s}_hold": round(holdings[j], 6) for j, s in enumerate(asset_symbols)},
                    })
        else:
            # 一定間隔ごとに直近成績を比較し、強い資産から弱い資産へ一部資金を回す
            ready = i >= lookback_bars and (i - lookback_bars) % compare_interval_bars == 0
            if ready:
                strength: list[tuple[int, float]] = []
                for j, ps in enumerate(prices):
                    if entry_anchored_rotation:
                        prev_p = float(cost_basis_prices[j] or 0.0)
                    else:
                        prev_p = float(ps.iloc[i - lookback_bars]) if i - lookback_bars >= 0 else float("nan")
                    if math.isnan(prev_p) or prev_p <= 0:
                        continue
                    strength.append((j, cur_prices[j] / prev_p - 1.0))

                if len(strength) >= 2:
                    rotation_checks += 1
                    sorted_desc = sorted(strength, key=lambda x: x[1], reverse=True)
                    sorted_asc = list(reversed(sorted_desc))
                    src_candidates = [
                        row for row in sorted_desc
                        if holdings[row[0]] * cur_prices[row[0]] > max(1e-9, min_rotation_usd)
                    ][:min(source_rank_n, len(sorted_desc))]
                    tgt_candidates = sorted_asc[:min(target_rank_n, len(sorted_asc))]
                    pair_count = min(len(src_candidates), len(tgt_candidates))

                    for rank_idx in range(pair_count):
                        src_idx, src_ret = src_candidates[rank_idx]
                        tgt_idx, tgt_ret = tgt_candidates[rank_idx]
                        if src_idx == tgt_idx:
                            continue

                        stage_mult = stage_multipliers[min(rank_idx, len(stage_multipliers) - 1)]
                        spread_pct = (src_ret - tgt_ret) * 100.0
                        fee_hurdle_pct = (fee_rate * 200.0) + min_spread_over_fee_pct
                        if spread_pct <= fee_hurdle_pct:
                            continue

                        src_value_usd = holdings[src_idx] * cur_prices[src_idx]
                        if src_value_usd <= 0:
                            continue

                        if fixed_transfer_usd > 0:
                            gross_sell_usd = min(src_value_usd, fixed_transfer_usd * stage_mult)
                            applied_ratio = gross_sell_usd / src_value_usd if src_value_usd > 0 else 0.0
                            src_qty = gross_sell_usd / cur_prices[src_idx] if cur_prices[src_idx] > 0 else 0.0
                        else:
                            applied_ratio = max(0.0, min(1.0, trade_ratio * stage_mult))
                            src_qty = holdings[src_idx] * applied_ratio
                            gross_sell_usd = src_qty * cur_prices[src_idx]
                        if gross_sell_usd < max(1.0, min_rotation_usd):
                            continue

                        eq_before = sum(holdings[j] * cur_prices[j] for j in range(n_assets)) + cash_balance
                        sell_fee = gross_sell_usd * fee_rate
                        usd_after_sell_fee = gross_sell_usd - sell_fee
                        buy_notional = usd_after_sell_fee / (1 + fee_rate)
                        buy_fee = buy_notional * fee_rate
                        buy_qty = buy_notional / cur_prices[tgt_idx] if cur_prices[tgt_idx] > 0 else 0.0

                        prev_target_qty = holdings[tgt_idx]
                        prev_target_cost = prev_target_qty * cost_basis_prices[tgt_idx]
                        holdings[src_idx] -= src_qty
                        holdings[tgt_idx] += buy_qty
                        if holdings[src_idx] <= 1e-12:
                            holdings[src_idx] = 0.0
                            # strongest→weakest ローテーションでも、売り切った銘柄を
                            # 次回以降の weakest 候補から除外しないよう、比較基準は保持する。
                        if holdings[tgt_idx] > 0 and buy_qty > 0:
                            added_cost_usd = usd_after_sell_fee
                            cost_basis_prices[tgt_idx] = (prev_target_cost + added_cost_usd) / holdings[tgt_idx]

                        total_fee_paid += sell_fee + buy_fee
                        contribution_map[asset_symbols[src_idx]] -= sell_fee
                        contribution_map[asset_symbols[tgt_idx]] -= buy_fee
                        rotation_volume_usd += gross_sell_usd

                        eq_after = sum(holdings[j] * cur_prices[j] for j in range(n_assets)) + cash_balance
                        pnl_usd = eq_after - eq_before
                        pnl_pct = pnl_usd / eq_before * 100 if eq_before > 0 else 0.0

                        trades.append({
                            "trade_type": "Rotation",
                            "entry_time": idx,
                            "exit_time": idx,
                            "direction": f"{asset_symbols[src_idx]}→{asset_symbols[tgt_idx]}",
                            "source_asset": asset_symbols[src_idx],
                            "target_asset": asset_symbols[tgt_idx],
                            "source_return_pct": round(src_ret * 100.0, 4),
                            "target_return_pct": round(tgt_ret * 100.0, 4),
                            "strength_spread_pct": round((src_ret - tgt_ret) * 100.0, 4),
                            "comparison_basis": "entry_anchor" if entry_anchored_rotation else f"lookback_{lookback_bars}",
                            "fee_hurdle_pct": round(fee_hurdle_pct, 4),
                            "stage_multiplier": round(stage_mult, 4),
                            "trade_ratio": round(applied_ratio, 4),
                            "transfer_usd": round(gross_sell_usd, 4),
                            "fee_usd": round(sell_fee + buy_fee, 4),
                            "pnl_pct": round(pnl_pct, 4),
                            "pnl_usd": round(pnl_usd, 4),
                            "bars_held": lookback_bars,
                            "exit_reason": f"強弱ローテーション {rank_idx + 1}",
                            **{f"{s}_hold": round(holdings[j], 6) for j, s in enumerate(asset_symbols)},
                        })

        # 評価額を記録
        holdings_value = sum(holdings[j] * cur_prices[j] for j in range(n_assets))
        eq = holdings_value + cash_balance
        equity_curve.append((idx, round(eq, 4)))
        snap = {"time": idx}
        val_snap = {"time": idx}
        w_snap = {"time": idx}
        for j, s in enumerate(asset_symbols):
            snap[s] = round(holdings[j], 6)
            asset_value = holdings[j] * cur_prices[j]
            val_snap[s] = round(asset_value, 4)
            w_snap[s] = round(asset_value / holdings_value * 100.0, 4) if holdings_value > 0 else 0.0
        holdings_history.append(snap)
        values_history.append(val_snap)
        weights_history.append(w_snap)
        prev_prices = cur_prices.copy()

    final_capital = equity_curve[-1][1] if equity_curve else initial_capital
    eq_df = pd.DataFrame(equity_curve, columns=["time", "equity"]).dropna()
    holdings_df = pd.DataFrame(holdings_history).set_index("time") if holdings_history else pd.DataFrame()
    values_df = pd.DataFrame(values_history).set_index("time") if values_history else pd.DataFrame()
    weights_df = pd.DataFrame(weights_history).set_index("time") if weights_history else pd.DataFrame()

    stats = _calc_stats(trades, initial_capital, final_capital, eq_df)
    stats["n_assets"]      = n_assets
    stats["asset_symbols"] = asset_symbols
    stats["rotation_mode"] = rotation_mode
    stats["rotation_count"] = len(trades)
    stats["rotation_checks"] = rotation_checks
    stats["rotation_volume_usd"] = round(rotation_volume_usd, 4)
    stats["total_fee_usd"] = round(total_fee_paid, 4)
    stats["total_fr_cost_est"] = round(total_fr_cost, 4)
    stats["fr_impact_pct_est"] = round((total_fr_cost / initial_capital * 100.0) if initial_capital > 0 else 0.0, 4)
    stats["funding_cost_source"] = (
        "actual"
        if any(h is not None and not h.empty for h in funding_histories.values())
        else ("fixed" if float(funding_rate_per_8h or 0.0) != 0.0 else "none")
    )
    stats["compare_interval_bars"] = compare_interval_bars
    stats["lookback_bars"] = lookback_bars
    stats["entry_anchored_rotation"] = bool(entry_anchored_rotation)
    stats["source_rank_n"] = source_rank_n
    stats["target_rank_n"] = target_rank_n
    stats["stage_multipliers"] = stage_multipliers
    stats["min_spread_over_fee_pct"] = round(min_spread_over_fee_pct, 4)
    stats["fixed_transfer_usd"] = round(fixed_transfer_usd, 4)
    stats["contribution_map"] = {sym: round(float(contribution_map.get(sym, 0.0)), 4) for sym in asset_symbols}
    stats["funding_cost_map"] = {sym: round(float(funding_cost_map.get(sym, 0.0)), 4) for sym in asset_symbols}
    stats["final_cash_balance"] = round(float(cash_balance), 4)
    if contribution_map:
        top_contrib_sym = max(contribution_map.items(), key=lambda x: x[1])[0]
        top_contrib_usd = float(contribution_map.get(top_contrib_sym, 0.0))
        stats["top_contributor_symbol"] = top_contrib_sym
        stats["top_contributor_usd"] = round(top_contrib_usd, 4)
    for j, s in enumerate(asset_symbols):
        stats[f"initial_{s}_hold"] = round(per_asset / first_prices[j] if first_prices[j] > 0 else 0, 6)
        stats[f"final_{s}_hold"]   = round(holdings[j], 6)
        stats[f"contrib_{s}_usd"] = round(float(contribution_map.get(s, 0.0)), 4)
        stats[f"fr_{s}_usd"] = round(float(funding_cost_map.get(s, 0.0)), 4)

    return {
        "trades":        trades,
        "equity":        eq_df,
        "holdings":      holdings_df,
        "values":        values_df,
        "weights":       weights_df,
        "contributions": pd.DataFrame(
            {
                "symbol": list(contribution_map.keys()),
                "contribution_usd": [round(float(contribution_map.get(sym, 0.0)), 4) for sym in contribution_map.keys()],
                "fr_cost_usd": [round(float(funding_cost_map.get(sym, 0.0)), 4) for sym in contribution_map.keys()],
                "net_contribution_usd": [round(float(contribution_map.get(sym, 0.0)), 4) for sym in contribution_map.keys()],
            }
        ),
        "stats":         stats,
        "final_capital": final_capital,
        "mode":          "multi",
    }

def _max_drawdown_from_equity(equity_curve: pd.DataFrame | pd.Series | None, initial: float | None = None) -> float:
    if equity_curve is None:
        return 0.0
    if isinstance(equity_curve, pd.DataFrame):
        if "equity" not in equity_curve.columns:
            return 0.0
        series = pd.to_numeric(equity_curve["equity"], errors="coerce").dropna()
    else:
        series = pd.to_numeric(equity_curve, errors="coerce").dropna()
    if series.empty:
        return 0.0

    if initial is not None and initial > 0:
        first_val = float(series.iloc[0])
        if abs(first_val - float(initial)) > 1e-9:
            series = pd.concat([pd.Series([float(initial)]), series], ignore_index=True)

    running_peak = series.cummax()
    valid_peak = running_peak.replace(0, np.nan)
    dd = ((running_peak - series) / valid_peak) * 100.0
    dd = dd.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return float(dd.max()) if len(dd) else 0.0

def _calc_stats(
    trades: list[dict],
    initial: float,
    final: float,
    equity_curve: pd.DataFrame | pd.Series | None = None,
) -> dict:
    max_dd_pct = round(_max_drawdown_from_equity(equity_curve, initial), 2)
    if not trades:
        return {
            "total_trades": 0, "win_rate": 0.0, "profit_factor": 0.0,
            "avg_pnl_pct": 0.0, "expected_value": 0.0,
            "sharpe": 0.0,
            "max_drawdown_pct": max_dd_pct, "total_return_pct": round((final - initial) / initial * 100, 2) if initial else 0.0,
            "avg_win_pct": 0.0, "avg_loss_pct": 0.0,
            "avg_bars_held": 0.0,
        }

    pnl_list = [t["pnl_pct"] for t in trades]
    wins     = [p for p in pnl_list if p > 0]
    losses   = [p for p in pnl_list if p <= 0]
    gross_win  = sum(wins)   if wins   else 0.0
    gross_loss = abs(sum(losses)) if losses else 0.0

    pf       = gross_win / gross_loss if gross_loss > 0 else float("inf")
    wr       = len(wins) / len(trades) if trades else 0.0
    avg_win  = sum(wins)   / len(wins)   if wins   else 0.0
    avg_loss = sum(losses) / len(losses) if losses else 0.0

    # 期待値 = 勝率×平均利益 + 負率×平均損失
    ev = wr * avg_win + (1 - wr) * avg_loss

    total_return = (final - initial) / initial * 100
    avg_bars = sum(t.get("bars_held", 0) for t in trades) / len(trades)

    return {
        "total_trades":     len(trades),
        "win_rate":         round(wr * 100, 1),
        "profit_factor":    round(pf, 2),
        "avg_pnl_pct":      round(sum(pnl_list) / len(pnl_list), 3),
        "expected_value":   round(ev, 3),
        "sharpe":           _calc_sharpe_ratio(pnl_list),
        "avg_win_pct":      round(avg_win,  3),
        "avg_loss_pct":     round(avg_loss, 3),
        "total_return_pct": round(total_return, 2),
        "max_drawdown_pct": max_dd_pct if equity_curve is not None else round(_max_drawdown(pnl_list), 2),
        "avg_bars_held":    round(avg_bars, 1),
    }

def _dd_stop_disabled_params(algo_params: dict | None) -> dict[str, Any]:
    params = dict(algo_params or {})
    params["DD_STOP_ENABLED"] = False
    return params

def _retag_forced_close_reason(result: dict[str, Any], *, reason: str) -> None:
    trades = result.get("trades")
    if isinstance(trades, list):
        for trade in trades:
            if not isinstance(trade, dict):
                continue
            if str(trade.get("exit_reason", "") or "") == "期間終了（強制）":
                trade["exit_reason"] = reason

    snapshots = result.get("snapshots")
    if not isinstance(snapshots, list) or not snapshots:
        return
    last_snapshot = snapshots[-1]
    if not isinstance(last_snapshot, dict):
        return
    events = list(last_snapshot.get("events") or [])
    for event in events:
        if not isinstance(event, dict):
            continue
        if str(event.get("reason", "") or "") == "期間終了（強制）":
            event["reason"] = reason
    last_snapshot["events"] = events
    if isinstance(last_snapshot.get("last_event"), dict):
        last_event = dict(last_snapshot.get("last_event") or {})
        if str(last_event.get("reason", "") or "") == "期間終了（強制）":
            last_event["reason"] = reason
        last_snapshot["last_event"] = last_event

def _find_first_dd_stop_offset(
    equity_df: pd.DataFrame,
    *,
    dd_stop_pct: float,
    peak_before_segment: float,
) -> tuple[int | None, float, float]:
    if not isinstance(equity_df, pd.DataFrame) or equity_df.empty or "equity" not in equity_df.columns:
        return None, float(peak_before_segment or 0.0), 0.0

    running_peak = float(peak_before_segment or 0.0)
    trigger_offset: int | None = None
    trigger_dd = 0.0

    for offset, (_, row) in enumerate(equity_df.iterrows()):
        equity = float(pd.to_numeric(row.get("equity"), errors="coerce"))
        if not math.isfinite(equity):
            continue
        if equity > running_peak:
            running_peak = equity
        if running_peak <= 0:
            continue
        dd_now = max(0.0, (running_peak - equity) / running_peak * 100.0)
        if dd_now + 1e-9 >= float(dd_stop_pct):
            trigger_offset = int(offset)
            trigger_dd = float(dd_now)
            break

    return trigger_offset, float(running_peak), float(trigger_dd)

def _append_segment_rows(
    *,
    result: dict[str, Any],
    bar_offset: int,
    final_state: str,
    real_rows: list[tuple[Any, float]],
    virtual_rows: list[tuple[Any, float]],
    snapshots_out: list[dict[str, Any]],
    want_snapshots: bool,
) -> None:
    eq_df = result.get("equity")
    if isinstance(eq_df, pd.DataFrame) and not eq_df.empty:
        for _, row in eq_df.iterrows():
            real_rows.append((row.get("time"), float(row.get("equity", 0.0) or 0.0)))
            virtual_rows.append((row.get("time"), np.nan))

    if not want_snapshots:
        return

    raw_snaps = list(result.get("snapshots") or [])
    for local_idx, snap in enumerate(raw_snaps):
        if not isinstance(snap, dict):
            continue
        item = dict(snap)
        item["bar_index"] = int(bar_offset + int(item.get("bar_index", local_idx) or local_idx))
        item["dd_stop_state"] = DD_STOP_STATE_RUNNING
        item["virtual_equity"] = None
        if local_idx == len(raw_snaps) - 1:
            item["dd_stop_state"] = str(final_state or DD_STOP_STATE_RUNNING)
        snapshots_out.append(item)

def _make_dd_stop_snapshot(
    *,
    bar_index: int,
    time_value: Any,
    real_equity: float,
    state: str,
    virtual_equity: float | None,
    event: dict[str, Any] | None = None,
) -> dict[str, Any]:
    events = [dict(event)] if isinstance(event, dict) else []
    return {
        "bar_index": int(bar_index),
        "time": pd.Timestamp(time_value).isoformat() if time_value is not None else "",
        "capital": round(float(real_equity), 4),
        "equity": round(float(real_equity), 4),
        "open_positions": [],
        "last_event": dict(event) if isinstance(event, dict) else None,
        "events": events,
        "dd_stop_state": str(state or DD_STOP_STATE_RUNNING),
        "virtual_equity": None if virtual_equity is None or not math.isfinite(float(virtual_equity)) else round(float(virtual_equity), 4),
    }

def _make_state_change_entry(
    *,
    bar: int,
    time_value: Any,
    from_state: str,
    to_state: str,
    **payload: Any,
) -> dict[str, Any]:
    row = {
        "bar": int(bar),
        "time": pd.Timestamp(time_value).isoformat() if time_value is not None else "",
        "from": str(from_state),
        "to": str(to_state),
    }
    row.update(payload)
    return row

def _update_aggregated_segment_stats(
    aggregate: dict[str, Any],
    segment_stats: dict[str, Any],
) -> None:
    if not isinstance(segment_stats, dict):
        return

    static_keys = [
        "entry_order_type",
        "limit_offset_pct",
        "limit_timeout_bars",
        "position_size_pct",
        "position_size_mode",
        "tp_pct",
        "sl_pct",
        "pyramiding_enabled",
        "pyramiding_unlimited_entries",
        "pyramiding_max_entries",
        "pyramiding_add_interval_bars",
        "pyramiding_min_entry_usd",
        "liquidation_monitor_enabled",
        "liquidation_monitor_bar_minutes",
        "leverage",
        "margin_mode",
        "funding_cost_source",
        "max_account_exposure_multiple",
    ]
    sum_keys = [
        "total_fee_paid",
        "limit_order_placed_count",
        "limit_order_filled_count",
        "limit_order_expired_count",
        "limit_order_replaced_count",
        "pyramiding_add_count",
        "pyramiding_skipped_min_entry_count",
        "total_fr_cost_est",
        "liquidation_count",
        "account_exposure_clipped_count",
        "account_exposure_blocked_count",
        "account_exposure_over_limit_bar_count",
    ]
    max_keys = ["max_entry_leg_count", "max_observed_account_exposure_multiple"]

    for key in static_keys:
        if key in segment_stats and key not in aggregate:
            aggregate[key] = segment_stats.get(key)

    for key in sum_keys:
        if key in segment_stats:
            aggregate[key] = float(aggregate.get(key, 0.0) or 0.0) + float(segment_stats.get(key, 0.0) or 0.0)

    for key in max_keys:
        if key in segment_stats:
            aggregate[key] = max(float(aggregate.get(key, 0.0) or 0.0), float(segment_stats.get(key, 0.0) or 0.0))

    aggregate["pending_limit_order_count"] = int(segment_stats.get("pending_limit_order_count", 0) or 0)
    if "max_account_exposure_multiple" in segment_stats:
        aggregate["effective_settings"] = dict(segment_stats.get("effective_settings") or {})

def _finalize_dd_stop_stats(
    *,
    config: DDStopConfig,
    total_bars: int,
    state_changes_log: list[dict[str, Any]],
    total_stopped_bars: int,
    successful_restarts: int,
    dead_state_reached: bool,
    virtual_pnl_during_stop: float,
) -> dict[str, Any]:
    stop_starts = [row for row in state_changes_log if row.get("to") == DD_STOP_STATE_STOPPED_TRACKING]
    stop_durations = [
        int(row.get("elapsed_bars", 0) or 0)
        for row in state_changes_log
        if row.get("from") == DD_STOP_STATE_STOPPED_TRACKING and row.get("to") in {DD_STOP_STATE_RUNNING, DD_STOP_STATE_DEAD}
    ]
    avg_duration = (sum(stop_durations) / len(stop_durations)) if stop_durations else 0.0
    return {
        "enabled": bool(config.enabled),
        "total_stop_events": int(len(stop_starts)),
        "total_stopped_bars": int(total_stopped_bars),
        "stopped_bars_ratio": round((float(total_stopped_bars) / float(total_bars)) if total_bars > 0 else 0.0, 4),
        "avg_stop_duration_bars": round(float(avg_duration), 2),
        "successful_restarts": int(successful_restarts),
        "dead_state_reached": bool(dead_state_reached),
        "virtual_pnl_during_stop": round(float(virtual_pnl_during_stop), 4),
    }

def _run_dd_stop_wrapper(
    *,
    df: pd.DataFrame,
    signals: pd.Series,
    initial_capital: float,
    algo_params: dict | None,
    mode: str,
    want_snapshots: bool,
    run_segment,
) -> dict | None:
    config = DDStopConfig.from_params(algo_params)
    if not config.enabled or df is None or len(df) == 0:
        return None

    disabled_params = _dd_stop_disabled_params(algo_params)
    total_len = len(df)
    cursor = 0
    current_capital = float(initial_capital)
    real_rows: list[tuple[Any, float]] = []
    virtual_rows: list[tuple[Any, float]] = []
    snapshots: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    state_changes_log: list[dict[str, Any]] = []
    aggregate_stats: dict[str, Any] = {}
    global_peak = float(initial_capital)
    total_stopped_bars = 0
    successful_restarts = 0
    dead_state_reached = False
    virtual_pnl_during_stop = 0.0
    final_state = DD_STOP_STATE_RUNNING

    while cursor < total_len:
        preview = run_segment(df.iloc[cursor:], signals.iloc[cursor:], current_capital, disabled_params)
        preview_eq = preview.get("equity")
        if not isinstance(preview_eq, pd.DataFrame) or preview_eq.empty:
            break

        stop_offset, running_peak_after_preview, trigger_dd = _find_first_dd_stop_offset(
            preview_eq,
            dd_stop_pct=config.dd_stop_pct,
            peak_before_segment=global_peak,
        )
        if stop_offset is None:
            _update_aggregated_segment_stats(aggregate_stats, dict(preview.get("stats") or {}))
            trades.extend(list(preview.get("trades") or []))
            _append_segment_rows(
                result=preview,
                bar_offset=cursor,
                final_state=DD_STOP_STATE_RUNNING,
                real_rows=real_rows,
                virtual_rows=virtual_rows,
                snapshots_out=snapshots,
                want_snapshots=want_snapshots,
            )
            _preview_final_cap = pd.to_numeric(preview.get("final_capital"), errors="coerce")
            if pd.isna(_preview_final_cap):
                _preview_final_cap = current_capital
            current_capital = float(_preview_final_cap)
            global_peak = max(global_peak, running_peak_after_preview, current_capital)
            break

        stop_global_idx = cursor + int(stop_offset)
        stop_reason = "DD停止クローズ"
        stop_segment = run_segment(
            df.iloc[cursor:stop_global_idx + 1],
            signals.iloc[cursor:stop_global_idx + 1],
            current_capital,
            disabled_params,
        )
        _retag_forced_close_reason(stop_segment, reason=stop_reason)
        _update_aggregated_segment_stats(aggregate_stats, dict(stop_segment.get("stats") or {}))
        trades.extend(list(stop_segment.get("trades") or []))
        _append_segment_rows(
            result=stop_segment,
            bar_offset=cursor,
            final_state=DD_STOP_STATE_STOPPED_TRACKING,
            real_rows=real_rows,
            virtual_rows=virtual_rows,
            snapshots_out=snapshots,
            want_snapshots=want_snapshots,
        )

        _stop_final_cap = pd.to_numeric(stop_segment.get("final_capital"), errors="coerce")
        if pd.isna(_stop_final_cap):
            _stop_final_cap = current_capital
        current_capital = float(_stop_final_cap)
        global_peak = max(global_peak, running_peak_after_preview, current_capital)
        stop_time = df.index[stop_global_idx]
        dd_trigger_equity = pd.to_numeric(preview_eq.iloc[int(stop_offset)]["equity"], errors="coerce")
        if pd.isna(dd_trigger_equity):
            dd_trigger_equity = current_capital
        dd_trigger_equity = float(dd_trigger_equity)
        state_changes_log.append(_make_state_change_entry(
            bar=stop_global_idx,
            time_value=stop_time,
            from_state=DD_STOP_STATE_RUNNING,
            to_state=DD_STOP_STATE_STOPPED_TRACKING,
            real_equity_before_stop=round(dd_trigger_equity, 4),
            stop_equity=round(current_capital, 4),
            real_dd_pct=round(trigger_dd, 4),
            peak_equity_before_stop=round(global_peak, 4),
        ))

        if current_capital <= 0.0:
            dead_state_reached = True
            final_state = DD_STOP_STATE_DEAD
            state_changes_log.append(_make_state_change_entry(
                bar=stop_global_idx,
                time_value=stop_time,
                from_state=DD_STOP_STATE_STOPPED_TRACKING,
                to_state=DD_STOP_STATE_DEAD,
                reason="no_capital_after_stop",
                elapsed_bars=0,
                virtual_equity=0.0,
                virtual_max_dd_pct=100.0,
            ))
            for future_idx in range(stop_global_idx + 1, total_len):
                future_time = df.index[future_idx]
                real_rows.append((future_time, current_capital))
                virtual_rows.append((future_time, np.nan))
                if want_snapshots:
                    snapshots.append(_make_dd_stop_snapshot(
                        bar_index=future_idx,
                        time_value=future_time,
                        real_equity=current_capital,
                        state=DD_STOP_STATE_DEAD,
                        virtual_equity=None,
                    ))
            break

        if stop_global_idx >= total_len - 1:
            final_state = DD_STOP_STATE_STOPPED_TRACKING
            break

        virtual_bot = VirtualBot.from_stop(
            stop_bar_index=stop_global_idx,
            stop_time=stop_time,
            stop_equity=current_capital,
            peak_equity_before_stop=global_peak,
        )
        virtual_result = run_segment(
            df.iloc[stop_global_idx + 1:],
            signals.iloc[stop_global_idx + 1:],
            current_capital,
            disabled_params,
        )
        virtual_eq_df = virtual_result.get("equity")
        restart_next_cursor: int | None = None
        stop_window_last_virtual = current_capital

        if isinstance(virtual_eq_df, pd.DataFrame) and not virtual_eq_df.empty:
            for local_offset, (_, virtual_row) in enumerate(virtual_eq_df.iterrows(), start=1):
                global_idx = stop_global_idx + local_offset
                if global_idx >= total_len:
                    break

                time_value = df.index[global_idx]
                virtual_equity = pd.to_numeric(virtual_row.get("equity"), errors="coerce")
                if pd.isna(virtual_equity):
                    virtual_equity = current_capital
                virtual_equity = float(virtual_equity)
                stop_window_last_virtual = virtual_equity
                virtual_bot.advance(time=time_value, virtual_equity=virtual_equity)

                real_rows.append((time_value, current_capital))
                virtual_rows.append((time_value, virtual_equity))
                total_stopped_bars += 1

                next_state = DD_STOP_STATE_STOPPED_TRACKING
                event_payload: dict[str, Any] | None = None

                if virtual_bot.should_restart(config):
                    successful_restarts += 1
                    next_state = DD_STOP_STATE_RUNNING
                    restart_next_cursor = global_idx + 1
                    final_state = DD_STOP_STATE_RUNNING
                    # After a real restart, the live bot resumes from stop_equity.
                    # Reset the DD reference peak here so the next stop cycle starts from 0% DD.
                    global_peak = float(current_capital)
                    event_payload = _make_state_change_entry(
                        bar=global_idx,
                        time_value=time_value,
                        from_state=DD_STOP_STATE_STOPPED_TRACKING,
                        to_state=DD_STOP_STATE_RUNNING,
                        elapsed_bars=virtual_bot.elapsed_bars,
                        virtual_equity_at_restart=round(virtual_equity, 4),
                        restart_threshold_equity=round(virtual_bot.restart_threshold_equity(config), 4),
                        restart_reason=str(virtual_bot.last_restart_reason or ""),
                        recovery_streak=virtual_bot.recovery_streak,
                        virtual_max_dd_pct=round(virtual_bot.virtual_max_dd_pct, 4),
                        virtual_current_dd_pct=round(virtual_bot.current_drawdown_pct, 4),
                        virtual_dd_rebound_pct=round(virtual_bot.virtual_dd_rebound_pct(), 4),
                        peak_recovery_required=bool(config.require_peak_recovery),
                    )
                    state_changes_log.append(event_payload)
                else:
                    dead_reason = virtual_bot.dead_reason(config)
                    if dead_reason:
                        dead_state_reached = True
                        next_state = DD_STOP_STATE_DEAD
                        final_state = DD_STOP_STATE_DEAD
                        event_payload = _make_state_change_entry(
                            bar=global_idx,
                            time_value=time_value,
                            from_state=DD_STOP_STATE_STOPPED_TRACKING,
                            to_state=DD_STOP_STATE_DEAD,
                            elapsed_bars=virtual_bot.elapsed_bars,
                            virtual_equity=round(virtual_equity, 4),
                            virtual_max_dd_pct=round(virtual_bot.virtual_max_dd_pct, 4),
                            virtual_current_dd_pct=round(virtual_bot.current_drawdown_pct, 4),
                            virtual_dd_rebound_pct=round(virtual_bot.virtual_dd_rebound_pct(), 4),
                            reason=dead_reason,
                        )
                        state_changes_log.append(event_payload)

                if want_snapshots:
                    snapshots.append(_make_dd_stop_snapshot(
                        bar_index=global_idx,
                        time_value=time_value,
                        real_equity=current_capital,
                        state=next_state,
                        virtual_equity=virtual_equity,
                        event=event_payload,
                    ))

                if restart_next_cursor is not None:
                    cursor = restart_next_cursor
                    break
                if dead_state_reached:
                    cursor = global_idx + 1
                    break
            else:
                cursor = total_len
        else:
            cursor = total_len

        virtual_pnl_during_stop += float(stop_window_last_virtual - current_capital)

        if dead_state_reached:
            for dead_idx in range(cursor, total_len):
                dead_time = df.index[dead_idx]
                real_rows.append((dead_time, current_capital))
                virtual_rows.append((dead_time, np.nan))
                if want_snapshots:
                    snapshots.append(_make_dd_stop_snapshot(
                        bar_index=dead_idx,
                        time_value=dead_time,
                        real_equity=current_capital,
                        state=DD_STOP_STATE_DEAD,
                        virtual_equity=None,
                    ))
            break

        if restart_next_cursor is None and cursor >= total_len:
            final_state = DD_STOP_STATE_STOPPED_TRACKING
            break

    eq_df = pd.DataFrame(real_rows, columns=["time", "equity"]).dropna()
    virtual_eq_df = pd.DataFrame(virtual_rows, columns=["time", "equity"]).dropna(subset=["time"])
    final_capital = float(eq_df["equity"].iloc[-1]) if not eq_df.empty else float(initial_capital)
    stats = _calc_stats(trades, initial_capital, final_capital, eq_df)

    _bool_stat_keys = {"pyramiding_enabled", "pyramiding_unlimited_entries", "liquidation_monitor_enabled"}
    _int_stat_keys = {
        "account_exposure_clipped_count",
        "account_exposure_blocked_count",
        "account_exposure_over_limit_bar_count",
        "limit_order_placed_count",
        "limit_order_filled_count",
        "limit_order_expired_count",
        "limit_order_replaced_count",
        "pyramiding_add_count",
        "pyramiding_skipped_min_entry_count",
        "pending_limit_order_count",
        "liquidation_count",
        "max_entry_leg_count",
        "limit_timeout_bars",
        "pyramiding_max_entries",
        "pyramiding_add_interval_bars",
    }
    _float_stat_keys = {
        "max_account_exposure_multiple",
        "max_observed_account_exposure_multiple",
        "total_fee_paid",
        "total_fr_cost_est",
        "leverage",
        "limit_offset_pct",
        "position_size_pct",
        "tp_pct",
        "sl_pct",
        "pyramiding_min_entry_usd",
        "liquidation_monitor_bar_minutes",
    }
    for key, value in aggregate_stats.items():
        if key in _bool_stat_keys:
            stats[key] = bool(value)
        elif key in _int_stat_keys:
            stats[key] = int(round(float(value)))
        elif key in _float_stat_keys:
            stats[key] = round(float(value), 4)
        else:
            stats[key] = value

    if "total_fee_paid" in aggregate_stats and initial_capital:
        stats["fee_impact_pct"] = round(float(aggregate_stats.get("total_fee_paid", 0.0) or 0.0) / float(initial_capital) * 100.0, 3)
    if "total_fr_cost_est" in aggregate_stats and initial_capital:
        stats["fr_impact_pct_est"] = round(abs(float(aggregate_stats.get("total_fr_cost_est", 0.0) or 0.0)) / float(initial_capital) * 100.0, 3)

    stats["dd_stop_enabled"] = True
    stats["dd_stop_final_state"] = str(final_state or DD_STOP_STATE_RUNNING)
    dd_stop_stats = _finalize_dd_stop_stats(
        config=config,
        total_bars=total_len,
        state_changes_log=state_changes_log,
        total_stopped_bars=total_stopped_bars,
        successful_restarts=successful_restarts,
        dead_state_reached=dead_state_reached,
        virtual_pnl_during_stop=virtual_pnl_during_stop,
    )

    out = {
        "trades": trades,
        "equity": eq_df,
        "stats": stats,
        "final_capital": final_capital,
        "virtual_equity": virtual_eq_df,
        "virtual_equity_curve": virtual_eq_df,
        "state_changes_log": state_changes_log,
        "dd_stop_stats": dd_stop_stats,
    }
    if want_snapshots:
        out["snapshots"] = snapshots
    if mode:
        out["mode"] = mode
    if "liquidation_count" in stats:
        out["liquidation_count"] = int(float(stats.get("liquidation_count", 0.0) or 0.0))
    return out

def _max_drawdown(pnl_list: list[float]) -> float:
    if not pnl_list:
        return 0.0
    cumulative = np.cumsum(pnl_list)
    peak       = np.maximum.accumulate(cumulative)
    drawdown   = peak - cumulative
    return float(drawdown.max())

def _calc_sharpe_ratio(pnls_pct: list[float]) -> float:
    if len(pnls_pct) < 2:
        return 0.0
    arr = np.array(pnls_pct, dtype=float) / 100.0
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return 0.0
    std = float(arr.std(ddof=1))
    if (not math.isfinite(std)) or std <= 1e-9:
        return 0.0
    # 取引単位の単純 Sharpe（無リスク金利 0 を仮定）
    sharpe = float(arr.mean() / std * np.sqrt(len(arr)))
    if not math.isfinite(sharpe):
        return 0.0
    sharpe = max(-999.0, min(999.0, sharpe))
    return round(sharpe, 3)

def _make_chart_fig(facecolor="#0a0e14"):
    """共通のFigure設定を返すヘルパー"""
    BG = facecolor
    PANEL  = "#111820"; GRID   = "#1e2836"; BORDER = "#2a3a4a"
    TEXT1  = "#e8edf2"; TEXT2  = "#a8b8c8"; TEXT3  = "#8c9fb2"
    BLUE   = "#4da8da"; GREEN  = "#3dba6f"; RED    = "#e05c5c"
    return BG, PANEL, GRID, BORDER, TEXT1, TEXT2, TEXT3, BLUE, GREEN, RED

_NOTE_EXPORT_FIGSIZE = (16, 9)

_NOTE_EXPORT_DPI = 120

def _mpl_imports():
    """matplotlib の lazy import。未インストール時は RuntimeError。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
        import matplotlib.dates as mdates
        import matplotlib.font_manager as fm
        from matplotlib.gridspec import GridSpec
        _jp = ["Hiragino Kaku Gothic ProN","Hiragino Sans","Yu Gothic",
               "Meiryo","Noto Sans CJK JP","IPAexGothic","DejaVu Sans"]
        _avail = {f.name for f in fm.fontManager.ttflist}
        plt.rcParams["font.family"] = next((f for f in _jp if f in _avail), "DejaVu Sans")
        return matplotlib, plt, mticker, mdates, GridSpec
    except ImportError:
        raise RuntimeError(
            "matplotlib が見つかりません。\n"
            "  pip install matplotlib\nを実行後、アプリを再起動してください。"
        )

def _png_bytes(
    fig,
    facecolor="#0a0e14",
    dpi: int = 80,
    tight: bool = True,
    pad_inches: float = 0.10,
) -> bytes:
    import io
    buf = io.BytesIO()
    _save_kwargs = dict(format="png", dpi=dpi, facecolor=facecolor)
    if tight:
        _save_kwargs["bbox_inches"] = "tight"
        _save_kwargs["pad_inches"] = pad_inches
    fig.savefig(buf, **_save_kwargs)
    import matplotlib.pyplot as _plt
    _plt.close(fig)
    buf.seek(0)
    return buf.read()

def _png_bytes_note_hd(fig, facecolor="#0a0e14") -> bytes:
    """note本文貼り付け用の 1920x1080 PNG を返す。"""
    return _png_bytes(
        fig,
        facecolor=facecolor,
        dpi=_NOTE_EXPORT_DPI,
        tight=False,
        pad_inches=0.0,
    )

def _resolve_export_title(title: object = "", fallback: object = "") -> str:
    """画像タイトル用の文字列を正規化する。"""
    _title = str(title or "").strip()
    if _title:
        return _title
    _fallback = str(fallback or "").strip()
    if _fallback.endswith(".py"):
        _fallback = _fallback[:-3]
    return _fallback or "BOT検証"

def _format_history_axes(ax, mdates, mticker) -> None:
    """Use the same readable date/amount scale for hourly and multi-year charts."""
    locator = mdates.AutoDateLocator(minticks=4, maxticks=10)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.AutoDateFormatter(locator))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.6g}"))


def _hold_equity(prices: pd.Series, initial_capital: float, *,
                 fee_rate: float = 0.0, slippage_pct: float = 0.0) -> pd.Series:
    """最初の終値で全額購入し、途中は終値で評価、最後の終値で全額売却する。"""
    if not isinstance(prices.index, pd.DatetimeIndex) or prices.index.hasnans:
        # A RangeIndex converted by pd.to_datetime silently plots the series in 1970.
        raise ValueError("保有比較にはローソク足の日時が必要です。CSV の time 列を確認してください。")
    if prices.empty or not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("保有比較には価格データと正の初期資産が必要です。")
    if not (0 <= fee_rate < 1 and 0 <= slippage_pct < 100):
        raise ValueError("保有比較の手数料率とスリッページを確認してください。")
    prices = pd.to_numeric(prices, errors="coerce").sort_index(kind="stable")
    if not np.isfinite(prices).all() or prices.iloc[0] <= 0 or (prices < 0).any():
        raise ValueError("保有比較に使う終値を確認してください。")
    # 成行の買いと売りに各1回だけ費用を適用する。保有中は数量を変えない。
    buy = _apply_slippage(prices.iloc[0], 1, slippage_pct, is_entry=True)
    units = initial_capital * (1.0 - fee_rate) / buy
    equity = (prices * units).rename("equity")
    sell = _apply_slippage(prices.iloc[-1], 1, slippage_pct, is_entry=False)
    equity.iloc[-1] = units * sell * (1.0 - fee_rate)
    return equity


def _export_equity_png(
    eq_df: pd.DataFrame,
    trades: list[dict],
    initial_capital: float,
    stats: dict,
    title: str = "",
    pair: str = "",
    timeframe: str = "",
    period_from: str = "",
    period_to: str = "",
) -> bytes:
    """資産推移チャート単体 PNG（1920x1080）"""
    _, plt, mticker, mdates, _ = _mpl_imports()
    BG, PANEL, GRID, BORDER, TEXT1, TEXT2, TEXT3, BLUE, GREEN, RED = _make_chart_fig()
    title = _resolve_export_title(title)

    eq_times = pd.to_datetime(eq_df["time"], errors="coerce") if not eq_df.empty else pd.DatetimeIndex([])
    eq_vals  = eq_df["equity"].to_numpy() if not eq_df.empty else np.array([initial_capital])
    total_return = stats.get("total_return_pct", 0.0)
    win_rate = stats.get("win_rate", 0.0)
    pf       = stats.get("profit_factor", 0.0)
    max_dd   = stats.get("max_drawdown_pct", 0.0)
    n_trades = stats.get("total_trades", len(trades))
    final_cap = float(eq_vals[-1]) if len(eq_vals) else initial_capital
    ret_col  = GREEN if total_return >= 0 else RED

    fig, ax = plt.subplots(figsize=_NOTE_EXPORT_FIGSIZE, facecolor=BG)
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values(): sp.set_color(BORDER); sp.set_linewidth(0.6)
    ax.tick_params(colors=TEXT2, labelsize=9, length=3, width=0.5)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)

    if len(eq_times) > 1 and len(eq_vals) > 1:
        ax.plot(eq_times, eq_vals, color=BLUE, linewidth=2.2, zorder=4, solid_capstyle="round")
        ax.fill_between(eq_times, eq_vals, initial_capital,
                        where=eq_vals >= initial_capital, alpha=0.15, color=GREEN, zorder=2, interpolate=True)
        ax.fill_between(eq_times, eq_vals, initial_capital,
                        where=eq_vals < initial_capital,  alpha=0.15, color=RED,   zorder=2, interpolate=True)
        ax.axhline(initial_capital, color=BORDER, linewidth=1.2, linestyle="--", zorder=3)
        ax.set_ylabel("資産額（USD）", color=TEXT2, fontsize=9)

        step = max(1, len(trades) // 200)
        for t in trades[::step]:
            try:
                xt = pd.Timestamp(t["exit_time"])
                i  = eq_df["time"].searchsorted(xt, side="left")
                if i >= len(eq_df): i = len(eq_df) - 1
                c  = GREEN if t["pnl_pct"] > 0 else RED
                ax.scatter(xt, float(eq_df.iloc[i]["equity"]),
                           color=c, s=10, zorder=5, alpha=0.55, linewidths=0)
            except Exception:
                pass

        _format_history_axes(ax, mdates, mticker)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=0, ha="center")
        _pad = (max(eq_vals) - min(eq_vals)) * 0.05 or max(abs(initial_capital) * 0.02, 0.01)
        ax.set_ylim(min(eq_vals) - _pad, max(eq_vals) + _pad)

    # ヘッダー
    pair = pair if len(pair) <= 26 else pair[:20] + "…"
    meta_parts = [p for p in [pair, timeframe] if p]
    if period_from or period_to:
        meta_parts.append(f"{period_from or '?'} – {period_to or '?'}")
    short_title = title if len(title) <= 25 else title[:16] + "…" + title[-7:]
    fig.text(0.06, 0.960, short_title or "資産推移",
             color=TEXT1, fontsize=14, fontweight="bold", va="center")
    fig.text(0.06, 0.935, "  ·  ".join(meta_parts), color=TEXT2, fontsize=9, va="center")

    badges = [
        (f"{'+' if total_return>=0 else ''}{total_return:.2f}%", "総リターン", ret_col),
        (f"{win_rate:.1f}%",  "勝率",          TEXT1),
        (f"{pf:.2f}",         "プロフィットファクター", TEXT1),
        (f"{max_dd:.1f}%",    "最大の落ち込み", RED if max_dd > 20 else TEXT1),
        (f"{n_trades:,}",     "取引回数",      TEXT1),
        (f"{final_cap:,.0f}", "最終資産（USD）", ret_col),
    ]
    bx = 0.97
    for val, lbl, col in reversed(badges):
        fig.text(bx, 0.965, val, color=col, fontsize=11, fontweight="bold", va="center", ha="right")
        fig.text(bx, 0.932, lbl, color=TEXT3, fontsize=7.5, va="center", ha="right")
        bx -= 0.115
    fig.add_artist(plt.Line2D([0.06,0.97],[0.918,0.918], transform=fig.transFigure,
                              color=BORDER, linewidth=0.8))
    fig.text(0.97, 0.015, f"Generated {datetime.now(JST).strftime('%Y-%m-%d %H:%M JST')}",
             color=TEXT3, fontsize=7, ha="right")
    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.07)
    return _png_bytes_note_hd(fig, BG)

def _export_hodl_comparison_png(
    eq_df: pd.DataFrame,
    trades: list[dict],
    price_series: pd.Series,
    initial_capital: float,
    final_capital: float,
    symbol: str = "",
    pair: str = "",
    timeframe: str = "",
    period_from: str = "",
    period_to: str = "",
    strategy_name: str = "",
    *,
    fee_rate: float = 0.0,
    slippage_pct: float = 0.0,
) -> bytes:
    """戦略と単純保有の資産推移を比較する PNG（1920x1080）。"""
    _, plt, mticker, mdates, _ = _mpl_imports()
    BG, PANEL, GRID, BORDER, TEXT1, TEXT2, TEXT3, BLUE, GREEN, RED = _make_chart_fig()
    AMBER = "#e0a840"

    eq_times = pd.to_datetime(eq_df["time"], errors="coerce") if not eq_df.empty else pd.DatetimeIndex([])
    eq_vals  = eq_df["equity"].to_numpy() if not eq_df.empty else np.array([initial_capital])

    price_norm = _hold_equity(price_series, initial_capital,
                              fee_rate=fee_rate, slippage_pct=slippage_pct)
    hodl_final = float(price_norm.iloc[-1])
    hodl_ret    = (hodl_final - initial_capital) / initial_capital * 100
    bot_ret     = (final_capital - initial_capital) / initial_capital * 100
    excess_ret  = bot_ret - hodl_ret

    from matplotlib.gridspec import GridSpec as _GS
    fig = plt.figure(figsize=_NOTE_EXPORT_FIGSIZE, facecolor=BG)
    gs = _GS(2, 1, figure=fig,
             left=0.07, right=0.97, top=0.90, bottom=0.04,
             hspace=0.15, height_ratios=[0.78, 0.22])
    ax_main = fig.add_subplot(gs[0])
    ax_card = fig.add_subplot(gs[1])
    ax_card.axis("off")

    ax_main.set_facecolor(PANEL)
    for sp in ax_main.spines.values(): sp.set_color(BORDER); sp.set_linewidth(0.6)
    ax_main.tick_params(colors=TEXT2, labelsize=8, length=3, width=0.5)
    ax_main.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax_main.xaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax_main.set_axisbelow(True)

    if len(price_norm) > 1:
        _pt = price_norm.index
        ax_main.plot(_pt, price_norm.values,
                     color=AMBER, linewidth=1.6, linestyle="--",
                     zorder=2, label=f"買って保有（片道の手数料 {fee_rate * 100:g}%・滑り {slippage_pct:g}%）",
                     alpha=0.95)
        ax_main.fill_between(_pt, price_norm.values, initial_capital,
                             alpha=0.07, color=AMBER, zorder=1, interpolate=True)

    if len(eq_times) > 1:
        ax_main.plot(eq_times, eq_vals,
                     color=BLUE, linewidth=2.0, zorder=4,
                     label="戦略", solid_capstyle="round")
        ax_main.fill_between(eq_times, eq_vals, initial_capital,
                             where=eq_vals >= initial_capital,
                             alpha=0.12, color=GREEN, zorder=3, interpolate=True)
        ax_main.fill_between(eq_times, eq_vals, initial_capital,
                             where=eq_vals < initial_capital,
                             alpha=0.12, color=RED, zorder=3, interpolate=True)

    ax_main.axhline(initial_capital, color=BORDER, linewidth=1.2, linestyle="--", zorder=3)
    ax_main.set_ylabel("資産額（USD）", color=TEXT2, fontsize=9)

    step = max(1, len(trades) // 200)
    for t in trades[::step]:
        try:
            xt = pd.Timestamp(t["exit_time"])
            i  = eq_df["time"].searchsorted(xt, side="left")
            if i >= len(eq_df): i = len(eq_df) - 1
            c  = GREEN if t["pnl_pct"] > 0 else RED
            ax_main.scatter(xt, float(eq_df.iloc[i]["equity"]),
                            color=c, s=8, zorder=5, alpha=0.55, linewidths=0)
        except Exception:
            pass

    _format_history_axes(ax_main, mdates, mticker)
    plt.setp(ax_main.xaxis.get_majorticklabels(), rotation=0, ha="center")
    _all_y = list(eq_vals) + (list(price_norm.values) if len(price_norm) else [])
    if _all_y:
        _pad = (max(_all_y) - min(_all_y)) * 0.05 or max(abs(initial_capital) * 0.02, 0.01)
        ax_main.set_ylim(min(_all_y) - _pad, max(_all_y) + _pad)
    ax_main.legend(loc="upper left", fontsize=8.5,
                   facecolor=PANEL, edgecolor=BORDER,
                   labelcolor=TEXT1, framealpha=0.9)

    cards = [
        ("戦略の総リターン", f"{bot_ret:+.2f}%",
         f"${final_capital - initial_capital:+,.0f}",
         GREEN if bot_ret >= 0 else RED),
        ("買って保有した場合", f"{hodl_ret:+.2f}%",
         f"${hodl_final - initial_capital:+,.0f}",
         GREEN if hodl_ret >= 0 else RED),
        ("戦略と保有の差", f"{excess_ret:+.2f} ポイント",
         f"${final_capital - hodl_final:+,.0f}",
         GREEN if excess_ret >= 0 else AMBER),
    ]
    cw = 1.0 / 3
    for i, (lbl, val, sub, col) in enumerate(cards):
        cx = i * cw + cw / 2
        ax_card.add_patch(plt.Rectangle(
            (i * cw + 0.008, 0.05), cw - 0.016, 0.90,
            transform=ax_card.transAxes,
            facecolor=PANEL, linewidth=0.6, edgecolor=BORDER, zorder=1,
        ))
        ax_card.text(cx, 0.68, val,  transform=ax_card.transAxes,
                     color=col, fontsize=15, fontweight="bold",
                     ha="center", va="center", zorder=2)
        ax_card.text(cx, 0.38, sub,  transform=ax_card.transAxes,
                     color=TEXT2, fontsize=9.5,
                     ha="center", va="center", zorder=2)
        ax_card.text(cx, 0.15, lbl,  transform=ax_card.transAxes,
                     color=TEXT1, fontsize=10,
                     ha="center", va="center", zorder=2)

    name = str(symbol or pair)
    if len(name) > 55:
        name = name[:32] + "…" + name[-19:]
    _title_parts = [p for p in [name, timeframe] if p]
    if period_from or period_to:
        _title_parts.append(f"{period_from or '?'} – {period_to or '?'}")
    title = "戦略と保有の比較"
    if strategy_name:
        title += "   /   " + (strategy_name if len(strategy_name) <= 55 else strategy_name[:52] + "…")
    fig.text(0.055, 0.963, title, color=TEXT1, fontsize=14, fontweight="bold", va="center")
    fig.text(0.055, 0.935, "  ·  ".join(_title_parts), color=TEXT2, fontsize=10, va="center")
    fig.add_artist(plt.Line2D([0.055, 0.97], [0.920, 0.920],
                              transform=fig.transFigure, color=BORDER, linewidth=0.8))
    fig.text(0.97, 0.015,
             f"Generated {datetime.now(JST).strftime('%Y-%m-%d %H:%M JST')}",
             color=TEXT3, fontsize=7, ha="right")

    return _png_bytes_note_hd(fig, BG)


# ===== single-run helpers (from bot_lab_optimizer.py) =====

METRIC_MINIMIZE = {"max_drawdown_pct"}

def _build_metrics_from_portfolio_result(
    portfolio_result: dict,
    *,
    initial_capital: float,
) -> dict[str, Any]:
    trades = list(portfolio_result.get("trades") or [])
    eq_obj = portfolio_result.get("equity", pd.Series(dtype=float))
    bot_eq_a = _coerce_equity_df(portfolio_result.get("bot_equity_a"))
    bot_eq_b = _coerce_equity_df(portfolio_result.get("bot_equity_b"))
    if not bot_eq_a.empty or not bot_eq_b.empty:
        eq_df = _merge_component_equity_curves({
            "bot_a_equity": bot_eq_a,
            "bot_b_equity": bot_eq_b,
        })
    else:
        eq_df = _coerce_equity_df(eq_obj)

    portfolio_initial_capital = _resolve_portfolio_initial_capital(
        portfolio_result,
        float(initial_capital),
    )
    if not eq_df.empty:
        final_capital = float(eq_df["equity"].iloc[-1])
    else:
        final_capital = float(portfolio_result.get("final_capital", portfolio_initial_capital) or portfolio_initial_capital)
    provided_stats = dict(portfolio_result.get("stats") or {})
    stats = dict(_calc_stats(trades, portfolio_initial_capital, final_capital, eq_df))
    stats.update(provided_stats)

    # custom generate_portfolio は外部実装なので、stats のDDを無条件に信じると
    # 「負のDD」が最小化スコアで最高点になったり、equity欠損が DD=0 として
    # 最適化を通過したりする。metrics 境界で正の口座DDという契約を確定する。
    if not eq_df.empty:
        account_max_drawdown_pct = round(
            _max_drawdown_from_equity(eq_df, portfolio_initial_capital), 2
        )
        max_drawdown_source = "equity"
    elif provided_stats.get("max_drawdown_pct") not in (None, ""):
        try:
            account_max_drawdown_pct = abs(float(provided_stats["max_drawdown_pct"]))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "generate_portfolio stats.max_drawdown_pct must be a finite number"
            ) from exc
        if not math.isfinite(account_max_drawdown_pct):
            raise ValueError(
                "generate_portfolio stats.max_drawdown_pct must be a finite number"
            )
        max_drawdown_source = "provided_stats"
    elif trades:
        raise ValueError(
            "generate_portfolio returned trades but no usable equity curve or "
            "stats.max_drawdown_pct; account drawdown cannot be evaluated safely"
        )
    else:
        # 取引が無く、終了資産だけ減っている特殊実装では、少なくとも開始→終了の
        # 下落率を下限として残す。通常の完全なDDには equity が必要。
        account_max_drawdown_pct = max(
            0.0,
            (portfolio_initial_capital - final_capital)
            / portfolio_initial_capital
            * 100.0
            if portfolio_initial_capital
            else 0.0,
        )
        max_drawdown_source = "final_capital_lower_bound" if account_max_drawdown_pct else "no_trades"
    stats["max_drawdown_pct"] = float(account_max_drawdown_pct)
    stats["max_drawdown_source"] = max_drawdown_source
    # 呼び出し元が結果本体を保存するときも、表示metricsと生statsが食い違わないよう
    # 正規化済みstatsを戻す。effective_settings等のnested情報はそのまま保持される。
    portfolio_result["stats"] = stats
    pnls = [float(t.get("pnl_pct", 0.0) or 0.0) for t in trades if isinstance(t, dict)]
    total_trades = int(
        stats.get(
            "total_trades",
            stats.get("rotation_count", len(trades)),
        )
        or 0
    )

    metrics = {
        "total_return_pct": float(stats.get("total_return_pct", 0.0)),
        "sharpe": float(_calc_sharpe_ratio(pnls)),
        "max_drawdown_pct": float(account_max_drawdown_pct),
        "win_rate": float(stats.get("win_rate", 0.0)),
        "profit_factor": min(float(stats.get("profit_factor", 0.0)), 999.0),
        "expected_value": float(stats.get("expected_value", 0.0)),
        "total_trades": total_trades,
        "initial_capital": portfolio_initial_capital,
        "final_capital": final_capital,
        "total_realized_pnl_usd": float(stats.get("total_realized_pnl_usd", 0.0) or 0.0),
    }
    # 過学習を割り引いたシャープ（PSR）と、DSR の計算に要る値。資産曲線の日次から出す。
    try:
        from app.market.overfit_stats import metrics_from_equity as _psr_metrics
        metrics.update(_psr_metrics(eq_df))
    except Exception:
        metrics["psr"] = 0.0
    # アルゴが自分で出した指標も残す。ここで捨てていたので、
    # 「対照群との差」のような**そのアルゴの主指標**を評価軸に選んでも
    # 最適化は常に 0 を読み、どの試行も同点になっていた。
    #
    # 上の14個は契約として確定させた値なので上書きさせない（特に
    # max_drawdown_pct。ここを外部の申告で塗り替えると、負のDDが
    # 最小化スコアで最高点になる）。数として扱えるものだけ通す。
    for key, value in stats.items():
        if not isinstance(key, str) or key in metrics:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        number = float(value)
        if not math.isfinite(number):
            continue
        metrics[key] = number
    return metrics

def _run_single_with_result(
    algo_code: str,
    df: pd.DataFrame,
    params: dict,
    tp_pct: float,
    sl_pct: float,
    exit_mode: str,
    allow_short: bool,
    fee_rate: float,
    initial_capital: float,
    position_size_pct: float,
    lev_mode: str,
    leverage: float,
    funding_rate: float,
    bar_minutes: int,
    entry_order_type: str = "market",
    limit_offset_pct: float = 0.0,
    limit_timeout_bars: int = 0,
    backtest_mode: str = "通常（単一資産）",
    pair_main_col: str = "avax_close",
    pair_sub_col: str = "btc_close",
    pair_main_symbol: str = "AVAX",
    pair_sub_symbol: str = "BTC",
    pair_trade_ratio: float = 1.0,
    position_architecture: str = "normal",
    algo_info: dict | None = None,
    multi_asset_cols: list[str] | None = None,
    multi_asset_symbols: list[str] | None = None,
    multi_trade_ratio: float = 0.5,
    multi_rotation_mode: str = "signal_target",
    multi_compare_interval_bars: int = 24,
    multi_lookback_bars: int = 24,
    multi_source_rank_n: int = 1,
    multi_target_rank_n: int = 1,
    multi_stage_multipliers: str | list[float] | None = None,
    multi_min_rotation_usd: float = 10.0,
    multi_entry_anchored_rotation: bool = False,
    multi_min_spread_over_fee_pct: float = 0.0,
    multi_fixed_transfer_usd: float = 0.0,
    multi_funding_histories: dict[str, pd.DataFrame] | None = None,
    liquidation_monitor_df: pd.DataFrame | None = None,
    slippage_pct: float = 0.0,
    exit_defaults: dict | None = None,
    maker_fee_rate: float | None = None,
    funding_history: pd.DataFrame | None = None,
    raise_errors: bool = False,
) -> dict | None:
    """
    1回のバックテストを実行し、結果本体とメトリック辞書を返す。
    失敗時は None。raise_errors=True なら呼び出し元へ原因を伝える。
    """
    # Validate risk controls outside the broad legacy error handler: unsupported
    # engines must not silently run without a requested account-wide limit.
    _validate_account_lot_options(
        params,
        leveraged=(
            lev_mode != "現物（レバなし）"
            and not defines_entrypoint(algo_code, "generate_portfolio")
            and backtest_mode in {"通常（単一資産）", "normal", "single", "mode_single"}
            and position_architecture in {"normal", "single", ""}
        ),
        exit_mode=_build_exit_config(
            params, default_exit_mode=exit_mode, default_tp_pct=tp_pct,
            default_sl_pct=sl_pct, defaults=exit_defaults,
        )["exit_mode"],
    )
    exposure_cap = _AccountExposureCap(params)
    if exposure_cap.multiple and (
        defines_entrypoint(algo_code, "generate_portfolio")
        or backtest_mode in {"ペアトレード（2資産）", "マルチ資産循環（N資産）"}
    ):
        raise ValueError(
            "MAX_ACCOUNT_EXPOSURE_MULTIPLE is supported only by the legacy "
            "single-asset spot/leveraged engine. Select that mode or set the limit to 0."
        )
    try:
        if defines_entrypoint(algo_code, "generate_portfolio"):
            _lev_mode = str(lev_mode or "現物（レバなし）")
            portfolio_params = _build_portfolio_runtime_params(
                params,
                bar_minutes=bar_minutes,
                initial_capital=initial_capital,
                position_size_pct=position_size_pct,
                taker_fee_rate_pct=float(fee_rate) * 100.0,
                funding_rate_per_8h_pct=funding_rate,
                use_leverage=_lev_mode != "現物（レバなし）",
                leverage=leverage,
                margin_mode="cross" if "クロス" in _lev_mode else "isolated",
                entry_order_type=entry_order_type,
                limit_offset_pct=limit_offset_pct,
                limit_timeout_bars=limit_timeout_bars,
                funding_histories=multi_funding_histories,
            )
            portfolio_result = execute_portfolio(algo_code, df.copy(), portfolio_params)
            if portfolio_result is not None:
                return {
                    "result": portfolio_result,
                    "metrics": _build_metrics_from_portfolio_result(
                        portfolio_result,
                        initial_capital=float(initial_capital),
                    ),
                }

        signals = execute_algo(algo_code, df.copy(), params)

        _exit = "tp_sl" if exit_mode == "TP/SL（利確・損切り）" else "signal"
        _lev_val = max(1.0, float(leverage))
        _mm = "cross" if "クロス" in lev_mode else "isolated"
        _entry_order = str(entry_order_type or "market")
        _limit_offset = float(params.get("LIMIT_OFFSET_PCT", limit_offset_pct) or 0.0)
        _limit_timeout = max(0, int(float(params.get("LIMIT_TIMEOUT_BARS", limit_timeout_bars) or 0)))

        # ── ペアトレードモード ────────────────────────────────
        if backtest_mode == "ペアトレード（2資産）":
            result = run_backtest_pair(
                df=df,
                signals=signals,
                initial_capital=initial_capital,
                fee_rate=fee_rate,
                main_col=str(pair_main_col or "avax_close"),
                sub_col=str(pair_sub_col or "btc_close"),
                main_symbol=str(pair_main_symbol or "MAIN"),
                sub_symbol=str(pair_sub_symbol or "SUB"),
                trade_unit_mode="ratio",
                trade_ratio=float(pair_trade_ratio),
            )
            stats = result.get("stats", {})
            trades = result.get("trades", [])
            pnls = [t.get("pnl_pct", 0.0) for t in trades]
            sharpe = _calc_sharpe_ratio(pnls)
            return {
                "result": result,
                "metrics": {
                    "total_return_pct": float(stats.get("total_return_pct", 0.0)),
                    "sharpe": sharpe,
                    "max_drawdown_pct": float(stats.get("max_drawdown_pct", 0.0)),
                    "win_rate": float(stats.get("win_rate", 0.0)),
                    "profit_factor": min(float(stats.get("profit_factor", 0.0)), 999.0),
                    "expected_value": float(stats.get("expected_value", 0.0)),
                    "total_trades": int(stats.get("total_trades", 0)),
                    "final_capital": float(result.get("final_capital", initial_capital)),
                },
            }

        # ── マルチ資産循環モード ────────────────────────────────
        if backtest_mode == "マルチ資産循環（N資産）":
            result = run_backtest_multi(
                df=df,
                signals=signals,
                initial_capital=initial_capital,
                fee_rate=fee_rate,
                asset_cols=multi_asset_cols or None,
                asset_symbols=multi_asset_symbols or None,
                trade_ratio=float(params.get("ROTATION_TRADE_RATIO", multi_trade_ratio)),
                rotation_mode=str(multi_rotation_mode or "signal_target"),
                compare_interval_bars=int(params.get("ROTATION_COMPARE_INTERVAL_BARS", multi_compare_interval_bars)),
                lookback_bars=int(params.get("ROTATION_LOOKBACK_BARS", multi_lookback_bars)),
                source_rank_n=int(params.get("ROTATION_SOURCE_RANK_N", multi_source_rank_n)),
                target_rank_n=int(params.get("ROTATION_TARGET_RANK_N", multi_target_rank_n)),
                rotation_stage_multipliers=params.get("ROTATION_STAGE_MULTIPLIERS", multi_stage_multipliers),
                min_rotation_usd=float(params.get("ROTATION_MIN_USD", multi_min_rotation_usd)),
                entry_anchored_rotation=params.get("ENTRY_ANCHORED_ROTATION", multi_entry_anchored_rotation),
                min_spread_over_fee_pct=float(params.get("ROTATION_MIN_SPREAD_OVER_FEE_PCT", multi_min_spread_over_fee_pct)),
                fixed_transfer_usd=float(params.get("ROTATION_FIXED_TRANSFER_USD", multi_fixed_transfer_usd)),
                funding_rate_per_8h=funding_rate,
                bar_minutes=bar_minutes,
                funding_histories=multi_funding_histories or {},
            )
            stats = result.get("stats", {})
            trades = result.get("trades", [])
            pnls = [t.get("pnl_pct", 0.0) for t in trades]
            sharpe = _calc_sharpe_ratio(pnls)
            return {
                "result": result,
                "metrics": {
                    "total_return_pct": float(stats.get("total_return_pct", 0.0)),
                    "sharpe": sharpe,
                    "max_drawdown_pct": float(stats.get("max_drawdown_pct", 0.0)),
                    "win_rate": float(stats.get("win_rate", 0.0)),
                    "profit_factor": min(float(stats.get("profit_factor", 0.0)), 999.0),
                "expected_value": float(stats.get("expected_value", 0.0)),
                "total_trades": int(stats.get("rotation_count", stats.get("total_trades", 0))),
                "initial_capital": float(initial_capital),
                "final_capital": float(result.get("final_capital", initial_capital)),
            },
        }

        # ── 通常 / レバレッジモード ──────────────────────────────
        if lev_mode == "現物（レバなし）":
            result = run_backtest(
                df=df, signals=signals,
                initial_capital=initial_capital,
                position_size_pct=position_size_pct,
                tp_pct=tp_pct, sl_pct=sl_pct,
                exit_mode=_exit,
                allow_short=allow_short,
                fee_rate=fee_rate,
                entry_order_type=_entry_order,
                limit_offset_pct=_limit_offset,
                limit_timeout_bars=_limit_timeout,
                algo_params=params,
                slippage_pct=slippage_pct,
                exit_defaults=exit_defaults,
                maker_fee_rate=maker_fee_rate,
            )
        else:
            result = run_backtest_leveraged(
                df=df, signals=signals,
                initial_capital=initial_capital,
                position_size_pct=position_size_pct,
                leverage=_lev_val,
                margin_mode=_mm,
                tp_pct=tp_pct, sl_pct=sl_pct,
                exit_mode=_exit,
                allow_short=allow_short,
                fee_rate=fee_rate,
                funding_rate_per_8h=funding_rate,
                # 実FR履歴があれば手入力の一律FRより優先される（_calc_funding_cost）。
                funding_history=funding_history,
                bar_minutes=bar_minutes,
                entry_order_type=_entry_order,
                limit_offset_pct=_limit_offset,
                limit_timeout_bars=_limit_timeout,
                algo_params=params,
                liquidation_monitor_df=liquidation_monitor_df,
                slippage_pct=slippage_pct,
                exit_defaults=exit_defaults,
                maker_fee_rate=maker_fee_rate,
            )

        stats = result.get("stats", {})
        trades = result.get("trades", [])
        pnls = [t.get("pnl_pct", 0.0) for t in trades]
        sharpe = _calc_sharpe_ratio(pnls)

        return {
            "result": result,
            "metrics": {
                "total_return_pct":  float(stats.get("total_return_pct", 0.0)),
                "sharpe":            sharpe,
                "max_drawdown_pct":  float(stats.get("max_drawdown_pct", 0.0)),
                "win_rate":          float(stats.get("win_rate", 0.0)),
                "profit_factor":     min(float(stats.get("profit_factor", 0.0)), 999.0),
                "expected_value":    float(stats.get("expected_value", 0.0)),
                "total_trades":      int(stats.get("total_trades", 0)),
                "initial_capital":   float(initial_capital),
                "final_capital":     float(result.get("final_capital", initial_capital)),
            },
        }
    except Exception:
        if raise_errors:
            raise
        return None


def _add_psr_metrics(bundle: dict | None) -> dict | None:
    """結果の資産曲線から PSR（過学習補正シャープ）と DSR 用の値を metrics に足す。

    _run_single_with_result はモードごとに metrics を別々に組み立てるので、出口でまとめて足す。
    すでに入っていれば（_build_metrics_from_portfolio_result 経由）触らない。
    """
    if not bundle or not isinstance(bundle.get("metrics"), dict) or "psr" in bundle["metrics"]:
        return bundle
    try:
        from app.market.overfit_stats import metrics_from_equity as _psr_metrics
        result = bundle.get("result") or {}
        bundle["metrics"].update(_psr_metrics(_coerce_equity_df(result.get("equity"))))
    except Exception:
        bundle["metrics"]["psr"] = 0.0
    return bundle


_run_single_with_result_raw = _run_single_with_result


@functools.wraps(_run_single_with_result_raw)
def _run_single_with_result(*args, **kwargs):
    return _add_psr_metrics(_run_single_with_result_raw(*args, **kwargs))

