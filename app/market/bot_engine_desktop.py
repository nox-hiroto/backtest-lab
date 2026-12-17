from __future__ import annotations

import itertools
import io
import json
import os
import random
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
import tkinter as tk

import pandas as pd


def _bootstrap_repo_root() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)


_bootstrap_repo_root()
from app.integration.atomic_io import atomic_write_json
from app.market.bot_engine_data import load_dual_csv_data, load_ohlcv_csv_df
from app.market.spec_form import market_history_usage_lines
from app.market.data_download_dialog import DataDownloadDialog

# 計算エンジンは Streamlit 非依存の bot_engine_core から取得する（配布用に分離）。
# ロジックのオリジナルは bot_lab_algo.py / bot_lab_optimizer.py 側。
from app.market.bot_engine_core import (  # noqa: E402
    _calc_sharpe_ratio,
    _max_drawdown_from_equity,
    _export_equity_png,
    _export_hodl_comparison_png,
    _make_chart_fig,
    _mpl_imports,
    _png_bytes_note_hd,
    JST,
    METRIC_MINIMIZE,
    _run_single_with_result,
    execute_algo,
    parse_params_from_code,
    run_backtest,
)


APP_TITLE = "Backtest Lab"
if sys.platform == "win32":
    FONT_NAME = "Yu Gothic UI"
elif sys.platform == "darwin":
    FONT_NAME = "Hiragino Sans"
else:
    FONT_NAME = "Noto Sans CJK JP"
CONFIG_FILENAME = "config.json"
CONFIG_DIR = Path.home() / ".backtest_lab"
DISCLAIMER_TEXT = (
    "過去データでの検証用です。将来の成績を保証しません。投資助言ではありません。"
    "このツールに実際の売買・APIキー・口座連携の機能はありません。"
)
DEFAULT_EXPORT_NAME_RULE = "{ts}_{kind}_{algo}"

METRIC_OPTIONS = {
    "総リターン (%)": "total_return_pct",
    "シャープ": "sharpe",
    "最大DD (%)": "max_drawdown_pct",
    "勝率 (%)": "win_rate",
    "PF": "profit_factor",
    "期待値": "expected_value",
    # 対照群との差。「相場が上げたぶん」を除いた、選び方そのものの取り分。
    # 総リターンで最適化すると相場の上げを拾ってしまうので、横断面で
    # 銘柄を選ぶ戦略はこちらで測る。対照群を出さないアルゴでは全部0に
    # なり、「評価値が0に張り付いている」と警告が出る（それが正しい）。
    "対照群との差 (%)": "edge_vs_control_pct",
}

SUMMARY_METRICS = [
    ("総リターン", "total_return_pct", "percent"),
    ("シャープ", "sharpe", "float4"),
    ("口座最大DD", "max_drawdown_pct", "drawdown_percent"),
    ("勝率", "win_rate", "percent"),
    ("PF", "profit_factor", "float4"),
    ("期待値", "expected_value", "float4"),
]

PALETTE = {
    "bg": "#070C14",
    "panel": "#0F1825",
    "panel_alt": "#162030",
    "panel_soft": "#1E2D3D",
    "border": "#1A2B3C",
    "border_soft": "#253545",
    "accent": "#38BDF8",
    "accent_soft": "#7DD3FC",
    "accent_dim": "#0C4A6E",
    "text": "#F0F4FA",
    "muted": "#6A8099",
    "text_secondary": "#B0C0D0",
    "success": "#4EC94E",
    "danger": "#E04040",
    "warning": "#E8C84A",
    "price": "#7DB7FF",
    "hodl": "#E8C84A",
    "entry_bg": "#162030",
    "entry_fg": "#F0F4FA",
    "entry_border": "#253545",
}


LEV_SPOT = "現物（レバなし）"
LEV_MODE_OPTIONS = [LEV_SPOT, "先物：分離マージン", "先物：クロスマージン"]


def load_ohlcv_csv(path: str | Path, interval_label: str | None = None) -> pd.DataFrame:
    df = load_ohlcv_csv_df(path, interval_label=interval_label)
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    if df.empty:
        raise ValueError("CSVに有効なOHLCVデータがありません。")
    return df


def load_ohlcv_csv_bytes(
    raw: bytes,
    *,
    source_path: str | Path,
    interval_label: str | None = None,
) -> pd.DataFrame:
    if not isinstance(raw, bytes) or not raw:
        raise ValueError("verified CSV bytes are empty or invalid")
    df = load_ohlcv_csv_df(
        io.BytesIO(raw),
        interval_label=interval_label,
        source_path=source_path,
        attach_history=False,
    )
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    if df.empty:
        raise ValueError("CSVに有効なOHLCVデータがありません。")
    return df


def estimate_bar_minutes(df: pd.DataFrame) -> int:
    if df is None or df.empty or len(df.index) < 2:
        return 60
    idx = pd.to_datetime(df.index, errors="coerce")
    diffs = pd.Series(idx).diff().dropna().dt.total_seconds() / 60.0
    diffs = diffs[diffs > 0]
    if diffs.empty:
        return 60
    return max(1, int(round(float(diffs.median()))))


def build_backtest_metrics(result: dict, initial_capital: float) -> dict[str, float | int]:
    stats = dict(result.get("stats", {}) or {})
    trades = list(result.get("trades", []) or [])
    pnls = [float(trade.get("pnl_pct", 0.0) or 0.0) for trade in trades]
    final_capital = float(result.get("final_capital", initial_capital) or initial_capital)
    total_return = ((final_capital - initial_capital) / initial_capital * 100.0) if initial_capital else 0.0
    # max_drawdown_pct の契約は「口座資産曲線のピークからの下落率を、
    # 正の大きさ(%)で表す」。描画用 drawdown_pct（負値）や、各取引の
    # pnl_pct を単純加算した perf_max_drawdown（pt）とは別物。
    # 最適化・制約・WForward はこの flat scalar だけを参照するため、
    # equity がある場合は stats の古い値より資産曲線を正とする。
    equity_df = coerce_equity_df(result)
    if not equity_df.empty:
        max_drawdown_pct = round(
            _max_drawdown_from_equity(equity_df, initial_capital), 2
        )
    else:
        try:
            max_drawdown_pct = abs(float(stats.get("max_drawdown_pct", 0.0) or 0.0))
        except (TypeError, ValueError):
            max_drawdown_pct = 0.0
    try:
        from app.market.overfit_stats import metrics_from_equity as _psr_metrics
        psr_metrics = _psr_metrics(equity_df)
    except Exception:
        psr_metrics = {"psr": 0.0}
    return {
        **psr_metrics,
        "total_return_pct": float(stats.get("total_return_pct", total_return) or total_return),
        "sharpe": float(_calc_sharpe_ratio(pnls) or 0.0),
        "max_drawdown_pct": max_drawdown_pct,
        "win_rate": float(stats.get("win_rate", 0.0) or 0.0),
        "profit_factor": float(stats.get("profit_factor", 0.0) or 0.0),
        "expected_value": float(stats.get("expected_value", 0.0) or 0.0),
        "total_trades": int(stats.get("total_trades", len(trades)) or len(trades)),
        "initial_capital": float(initial_capital),
        "final_capital": float(final_capital),
    }


def score_metric(metrics: dict[str, float | int], target_key: str) -> float:
    value = float(metrics.get(target_key, 0.0) or 0.0)
    return -value if target_key in METRIC_MINIMIZE else value


def numeric_grid_values(min_value: float, max_value: float, step: float, *, is_int: bool) -> list[float | int]:
    lo = float(min_value)
    hi = float(max_value)
    st = float(step)
    if hi < lo:
        lo, hi = hi, lo
    if st <= 0:
        st = 1.0

    cur = Decimal(str(lo))
    hi_dec = Decimal(str(hi))
    step_dec = Decimal(str(st))
    values: list[float | int] = []
    safety = 0

    while cur <= hi_dec + (step_dec / Decimal("1000000")):
        value = int(cur) if is_int else float(cur)
        values.append(value)
        cur += step_dec
        safety += 1
        if safety > 10000:
            break

    return values or ([int(lo)] if is_int else [lo])


def format_metric(value: float | int, mode: str) -> str:
    numeric = float(value or 0.0)
    if mode == "percent":
        return f"{numeric:+.2f}%"
    if mode == "drawdown_percent":
        # DDは損益の符号ではなく下落の「大きさ」。+0.38% とすると
        # 利益に見えるため、画面では 0.38% と表示する。
        return f"{abs(numeric):.2f}%"
    if mode == "float4":
        return f"{numeric:.4f}"
    if mode == "money":
        return f"${numeric:,.2f}"
    return f"{numeric:,.0f}"


def coerce_equity_df(result: dict | None) -> pd.DataFrame:
    if not isinstance(result, dict):
        return pd.DataFrame(columns=["time", "equity"])

    eq_obj = result.get("equity")
    if isinstance(eq_obj, pd.DataFrame):
        eq_df = eq_obj.copy()
    elif isinstance(eq_obj, (list, tuple)):
        eq_df = pd.DataFrame(eq_obj)
    else:
        return pd.DataFrame(columns=["time", "equity"])

    if "time" not in eq_df.columns or "equity" not in eq_df.columns:
        if len(eq_df.columns) >= 2:
            eq_df = eq_df.rename(columns={eq_df.columns[0]: "time", eq_df.columns[1]: "equity"})
        else:
            return pd.DataFrame(columns=["time", "equity"])

    eq_df = eq_df[["time", "equity"]].copy()
    eq_df["time"] = pd.to_datetime(eq_df["time"], errors="coerce")
    eq_df["equity"] = pd.to_numeric(eq_df["equity"], errors="coerce")
    eq_df = eq_df.dropna(subset=["time", "equity"]).sort_values("time").reset_index(drop=True)
    return eq_df


def build_drawdown_df(eq_df: pd.DataFrame) -> pd.DataFrame:
    work = coerce_equity_df({"equity": eq_df})
    if work.empty:
        return pd.DataFrame(columns=["time", "drawdown_pct"])

    rolling_peak = work["equity"].cummax().replace(0.0, pd.NA)
    work["drawdown_pct"] = ((work["equity"] / rolling_peak) - 1.0) * 100.0
    work["drawdown_pct"] = pd.to_numeric(work["drawdown_pct"], errors="coerce").fillna(0.0)
    return work[["time", "drawdown_pct"]].copy()


def build_price_df(df_data: pd.DataFrame | None) -> pd.DataFrame:
    if df_data is None or df_data.empty:
        return pd.DataFrame(columns=["time", "close"])

    work = df_data.copy()
    if "close" not in work.columns:
        return pd.DataFrame(columns=["time", "close"])

    work = work.reset_index()
    time_col = str(work.columns[0])
    work = work.rename(columns={time_col: "time"})
    work["time"] = pd.to_datetime(work["time"], errors="coerce")
    work["close"] = pd.to_numeric(work["close"], errors="coerce")
    work = work.dropna(subset=["time", "close"]).sort_values("time").reset_index(drop=True)
    out = work[["time", "close"]].copy()
    # df.attrs は copy/slice で引き継がれる。読み込み時に付く
    # market_history_funding_events は DataFrame なので、そのまま持ち回ると
    # pd.concat の __finalize__ が attrs 同士を == で比較したときに
    # 「The truth value of a DataFrame is ambiguous」で落ちる。
    # 実際、4000本超のCSVを描くときの間引き（concat）でチャートが
    # 毎回真っ白になっていた。チャート用のフレームに元のメタ情報は要らない。
    out.attrs = {}
    return out


def build_hodl_df(price_df: pd.DataFrame, initial_capital: float) -> pd.DataFrame:
    if price_df.empty or "close" not in price_df.columns:
        return pd.DataFrame(columns=["time", "equity"])

    work = price_df[["time", "close"]].copy()
    first_close = float(work["close"].iloc[0] or 0.0)
    if first_close <= 0:
        return pd.DataFrame(columns=["time", "equity"])

    base = float(initial_capital or 0.0)
    if base <= 0:
        base = 10000.0
    work["equity"] = (pd.to_numeric(work["close"], errors="coerce") / first_close) * base
    work = work.dropna(subset=["equity"]).reset_index(drop=True)
    return work[["time", "equity"]].copy()


class BotEngineDesktopApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1480x920")
        self.minsize(1180, 780)
        self.configure(bg=PALETTE["bg"])

        self.algo_path: Path | None = None
        self.csv_path: Path | None = None
        # BTC を条件に使うアルゴ用（任意）。読み込むと、売買する銘柄の CSV と時刻で合わせ、btc_open〜btc_volume の列を足す
        self.btc_csv_path: Path | None = None
        self.algo_code: str = ""
        self.df_data: pd.DataFrame | None = None
        self.param_defs: list[dict] = []
        self.param_value_vars: dict[str, tk.Variable] = {}
        self.opt_enabled_vars: dict[str, tk.BooleanVar] = {}
        self.opt_min_vars: dict[str, tk.StringVar] = {}
        self.opt_max_vars: dict[str, tk.StringVar] = {}
        self.opt_step_vars: dict[str, tk.StringVar] = {}
        self.optimization_rows: list[dict] = []

        self.status_var = tk.StringVar(value="アルゴ .py と OHLCV CSV を読み込むと実行できます。")
        self.algo_var = tk.StringVar(value="")
        self.csv_var = tk.StringVar(value="")
        self.btc_csv_var = tk.StringVar(value="")
        self.data_info_var = tk.StringVar(value="データ未読込")

        self.initial_capital_var = tk.StringVar(value="10000")
        self.position_size_var = tk.StringVar(value="100")
        # レバレッジ（先物）。現物のときは倍率と資金調達率を使わない
        self.lev_mode_var = tk.StringVar(value=LEV_SPOT)
        self.leverage_var = tk.StringVar(value="2")
        self.funding_rate_var = tk.StringVar(value="0.0")
        self.tp_pct_var = tk.StringVar(value="5.0")
        self.sl_pct_var = tk.StringVar(value="3.0")
        # 手数料・滑りの既定は BOT Engine 本体と同じ（記事の成績はこの既定で出している）。
        # 手数料 0 だと往復の費用を踏まない架空の成績になるので、実レートより少し厳しめに置く。
        self.fee_rate_var = tk.StringVar(value="0.00075")      # テイカー（成行）。率：0.00075 = 0.075%
        self.maker_fee_var = tk.StringVar(value="0.0003")      # メイカー（指値の利確など）。率。空ならテイカーと同じ
        self.slippage_var = tk.StringVar(value="0.1")          # 1回の約定で不利にずれる %（この欄だけ %）
        self.exit_mode_var = tk.StringVar(value="TP/SL（利確・損切り）")
        self.allow_short_var = tk.BooleanVar(value=False)

        self.opt_method_var = tk.StringVar(value="grid")
        self.opt_target_var = tk.StringVar(value="総リターン (%)")
        self.opt_grid_limit_var = tk.StringVar(value="500")
        self.opt_random_trials_var = tk.StringVar(value="100")
        self.opt_workers_var = tk.StringVar(value="4")

        self.backtest_metric_vars = {
            metric_key: tk.StringVar(value="—")
            for _, metric_key, _ in SUMMARY_METRICS
        }
        self.backtest_meta_vars = {
            "trades": tk.StringVar(value="0 trades"),
            "capital": tk.StringVar(value="$0.00"),
        }
        self.opt_summary_vars = {
            "count": tk.StringVar(value="0件"),
            "best": tk.StringVar(value="未実行"),
            "target": tk.StringVar(value="—"),
        }
        self.equity_chart_var = tk.StringVar(value="まだチャートはありません。")
        self.drawdown_chart_var = tk.StringVar(value="バックテスト後に最大DDの流れを表示します。")
        self.price_chart_var = tk.StringVar(value="価格と売買ポイントはバックテスト後に表示します。")
        self.compare_chart_var = tk.StringVar(value="Bot と ガチホの比較はバックテスト後に表示します。")
        self.opt_scatter_var = tk.StringVar(value="最適化を実行すると候補分布を表示します。")

        self.export_dir_var = tk.StringVar(value="保存先: 未固定（単体保存は都度選択）")
        self.export_name_rule_var = tk.StringVar(value=DEFAULT_EXPORT_NAME_RULE)
        self.open_export_dir_var = tk.BooleanVar(value=False)
        self.spec_title_var = tk.StringVar(value="AI向けBOT仕様書")
        self.spec_target_file_var = tk.StringVar(value="new_strategy.py")
        self.spec_request_var = tk.StringVar(value=f"{APP_TITLE} 互換の新規アルゴ / 補助ファイルを作成したい")

        self.last_backtest_result: dict | None = None
        self.last_backtest_metrics: dict[str, float | int] | None = None
        self.last_backtest_settings: dict[str, object] | None = None
        self.last_equity_df = pd.DataFrame(columns=["time", "equity"])
        self.last_drawdown_df = pd.DataFrame(columns=["time", "drawdown_pct"])
        self.last_price_df = pd.DataFrame(columns=["time", "close"])
        self.last_hodl_df = pd.DataFrame(columns=["time", "equity"])
        self.last_trades: list[dict] = []
        self.chart_export_dir: Path | None = None

        self._layout_mode = ""
        self._layout_after_id: str | None = None
        self._active_mousewheel_target: tk.Canvas | None = None

        self._load_preferences()
        self._build_style()
        self._build_ui()
        self._update_badges()
        self.after(20, self._apply_windows_dark_titlebar)
        self.after(120, self._render_backtest_charts)
        self.after(140, self._render_optimization_scatter)

        self.bind("<Configure>", self._queue_relayout, add="+")
        self.bind_all("<MouseWheel>", self._on_mousewheel, add="+")
        self.after(50, self._apply_responsive_layout)

    def _apply_windows_dark_titlebar(self) -> None:
        try:
            import ctypes

            hwnd = ctypes.windll.user32.GetParent(self.winfo_id())
            value = ctypes.c_int(1)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(value), 4)
        except Exception:
            pass

    def _build_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure(
            "TButton",
            font=(FONT_NAME, 10, "bold"),
            padding=(14, 9),
            background=PALETTE["panel_alt"],
            foreground=PALETTE["text_secondary"],
            borderwidth=0,
            relief="flat",
            focusthickness=0,
            focuscolor="none",
        )
        style.map(
            "TButton",
            background=[
                ("active", PALETTE["panel_soft"]),
                ("disabled", PALETTE["panel"]),
            ],
            foreground=[
                ("active", PALETTE["text"]),
                ("disabled", PALETTE["muted"]),
            ],
        )

        style.configure(
            "Primary.TButton",
            font=(FONT_NAME, 10, "bold"),
            padding=(14, 9),
            background=PALETTE["accent"],
            foreground="#07121a",
            borderwidth=0,
            relief="flat",
            focusthickness=0,
            focuscolor="none",
        )
        style.map(
            "Primary.TButton",
            background=[
                ("active", PALETTE["accent_soft"]),
                ("disabled", PALETTE["accent_dim"]),
            ],
            foreground=[
                ("active", "#07121a"),
                ("disabled", PALETTE["muted"]),
            ],
        )

        style.configure(
            "Danger.TButton",
            font=(FONT_NAME, 10, "bold"),
            padding=(14, 9),
            background=PALETTE["panel_alt"],
            foreground=PALETTE["danger"],
            borderwidth=0,
            relief="flat",
        )
        style.map(
            "Danger.TButton",
            background=[("active", PALETTE["panel_soft"])],
            foreground=[("active", PALETTE["danger"])],
        )

        style.configure(
            "TEntry",
            fieldbackground=PALETTE["entry_bg"],
            foreground=PALETTE["entry_fg"],
            bordercolor=PALETTE["entry_border"],
            lightcolor=PALETTE["entry_border"],
            darkcolor=PALETTE["entry_border"],
            borderwidth=1,
            padding=8,
            relief="flat",
            insertcolor=PALETTE["text"],
            selectbackground=PALETTE["panel_soft"],
            selectforeground=PALETTE["text"],
        )
        style.configure(
            "TCombobox",
            fieldbackground=PALETTE["entry_bg"],
            foreground=PALETTE["entry_fg"],
            background=PALETTE["panel_alt"],
            bordercolor=PALETTE["entry_border"],
            arrowcolor=PALETTE["muted"],
            padding=8,
            relief="flat",
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", PALETTE["entry_bg"])],
            foreground=[("readonly", PALETTE["entry_fg"])],
            bordercolor=[
                ("focus", PALETTE["accent"]),
                ("hover", PALETTE["border_soft"]),
            ],
            arrowcolor=[("active", PALETTE["accent"])],
        )

        style.configure(
            "TNotebook",
            background=PALETTE["bg"],
            borderwidth=0,
            tabmargins=(0, 0, 0, 0),
        )
        style.configure(
            "TNotebook.Tab",
            font=(FONT_NAME, 10, "bold"),
            background=PALETTE["panel"],
            foreground=PALETTE["muted"],
            padding=(18, 11),
            borderwidth=0,
            focusthickness=0,
            focuscolor="none",
        )
        style.map(
            "TNotebook.Tab",
            background=[
                ("selected", PALETTE["bg"]),
                ("active", PALETTE["panel_alt"]),
            ],
            foreground=[
                ("selected", PALETTE["accent"]),
                ("active", PALETTE["text"]),
            ],
            bordercolor=[("selected", PALETTE["accent"])],
        )

        style.configure(
            "Treeview",
            background=PALETTE["panel_alt"],
            fieldbackground=PALETTE["panel_alt"],
            foreground=PALETTE["text_secondary"],
            bordercolor=PALETTE["border"],
            borderwidth=0,
            rowheight=32,
            relief="flat",
            font=(FONT_NAME, 10),
        )
        style.configure(
            "Treeview.Heading",
            background=PALETTE["panel"],
            foreground=PALETTE["muted"],
            relief="flat",
            font=(FONT_NAME, 9, "bold"),
            padding=(10, 6),
            borderwidth=0,
        )
        style.map(
            "Treeview",
            background=[("selected", PALETTE["panel_soft"])],
            foreground=[("selected", PALETTE["text"])],
        )
        style.map(
            "Treeview.Heading",
            background=[("active", PALETTE["panel_alt"])],
            foreground=[("active", PALETTE["text_secondary"])],
        )

        style.configure(
            "TCheckbutton",
            background=PALETTE["panel_alt"],
            foreground=PALETTE["text_secondary"],
            focusthickness=0,
            focuscolor="none",
            font=(FONT_NAME, 10),
        )
        style.map(
            "TCheckbutton",
            background=[("active", PALETTE["panel_alt"])],
            foreground=[("active", PALETTE["text"])],
            indicatorcolor=[
                ("selected", PALETTE["accent"]),
                ("!selected", PALETTE["border_soft"]),
            ],
        )

        style.configure(
            "TRadiobutton",
            background=PALETTE["panel_alt"],
            foreground=PALETTE["text_secondary"],
            focusthickness=0,
            font=(FONT_NAME, 10),
        )
        style.map(
            "TRadiobutton",
            foreground=[("active", PALETTE["text"])],
            indicatorcolor=[("selected", PALETTE["accent"])],
        )

        style.configure(
            "TProgressbar",
            background=PALETTE["accent"],
            troughcolor=PALETTE["panel"],
            borderwidth=0,
            thickness=6,
        )

        style.configure(
            "TSeparator",
            background=PALETTE["border"],
        )

        style.configure(
            "TSpinbox",
            fieldbackground=PALETTE["entry_bg"],
            foreground=PALETTE["entry_fg"],
            bordercolor=PALETTE["entry_border"],
            arrowcolor=PALETTE["muted"],
            padding=8,
            relief="flat",
        )

        style.configure(
            "TScrollbar",
            background=PALETTE["panel"],
            troughcolor=PALETTE["bg"],
            borderwidth=0,
            relief="flat",
            arrowsize=0,
            width=6,
        )
        style.map(
            "TScrollbar",
            background=[
                ("active", PALETTE["border_soft"]),
                ("pressed", PALETTE["accent"]),
            ],
        )

        style.configure(
            "TLabel",
            background=PALETTE["panel_alt"],
            foreground=PALETTE["text"],
            font=(FONT_NAME, 10),
        )

        style.configure(
            "TFrame",
            background=PALETTE["panel_alt"],
            borderwidth=0,
            relief="flat",
        )

        style.configure(
            "TLabelframe",
            background=PALETTE["panel_alt"],
            bordercolor=PALETTE["border"],
            borderwidth=1,
            relief="flat",
            font=(FONT_NAME, 9, "bold"),
        )
        style.configure(
            "TLabelframe.Label",
            background=PALETTE["panel_alt"],
            foreground=PALETTE["muted"],
            font=(FONT_NAME, 9, "bold"),
            padding=(4, 0),
        )

        style.configure(
            "TPanedwindow",
            background=PALETTE["bg"],
        )
        style.configure(
            "Sash",
            sashthickness=2,
            background=PALETTE["border"],
        )

    def _build_ui(self) -> None:
        self._build_header()

        self.content_shell = tk.Frame(self, bg=PALETTE["bg"])
        self.content_shell.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.content_shell.grid_rowconfigure(0, weight=1)
        self.content_shell.grid_rowconfigure(1, weight=1)
        self.content_shell.grid_columnconfigure(0, weight=1)
        self.content_shell.grid_columnconfigure(1, weight=1)

        self.control_panel = tk.Frame(self.content_shell, bg=PALETTE["bg"])
        self.result_panel = tk.Frame(self.content_shell, bg=PALETTE["bg"])

        self._build_left_panel(self.control_panel)
        self._build_right_panel(self.result_panel)

        self.status_label = tk.Label(
            self,
            textvariable=self.status_var,
            bg=PALETTE["panel_alt"],
            fg=PALETTE["text"],
            anchor="w",
            padx=12,
            pady=8,
            font=(FONT_NAME, 10),
        )
        self.status_label.pack(fill="x", side="bottom")

    def _build_header(self) -> None:
        header = tk.Frame(self, bg=PALETTE["panel"], highlightthickness=0)
        header.pack(fill="x", padx=10, pady=(10, 12))

        top = tk.Frame(header, bg=PALETTE["panel"])
        top.pack(fill="x", padx=14, pady=(14, 8))

        title_wrap = tk.Frame(top, bg=PALETTE["panel"])
        title_wrap.pack(fill="x", side="left", expand=True)

        title_row = tk.Frame(title_wrap, bg=PALETTE["panel"])
        title_row.pack(anchor="w")
        tk.Label(
            title_row,
            text=APP_TITLE,
            bg=PALETTE["panel"],
            fg=PALETTE["text"],
            font=(FONT_NAME, 26, "bold"),
        ).pack(side="left")
        tk.Label(
            title_row,
            text="Backtest only",
            bg=PALETTE["panel_soft"],
            fg=PALETTE["accent_soft"],
            font=(FONT_NAME, 9, "bold"),
            padx=10,
            pady=4,
        ).pack(side="left", padx=(12, 0))

        tk.Label(
            title_wrap,
            text="アルゴ .py と OHLCV CSV でバックテスト・最適化をするデスクトップツール。CSV は公開APIから取得するか、手持ちのものを選びます。",
            bg=PALETTE["panel"],
            fg=PALETTE["muted"],
            font=(FONT_NAME, 10),
            anchor="w",
            justify="left",
        ).pack(fill="x", pady=(8, 0))
        tk.Label(
            title_wrap,
            text=f"注意: {DISCLAIMER_TEXT}",
            bg=PALETTE["panel"],
            fg=PALETTE["warning"],
            font=(FONT_NAME, 10, "bold"),
            anchor="w",
            justify="left",
            wraplength=1100,
        ).pack(fill="x", pady=(6, 0))

        actions = tk.Frame(header, bg=PALETTE["panel"])
        actions.pack(fill="x", padx=14, pady=(0, 12))
        ttk.Button(actions, text="1. アルゴ選択", command=self._choose_algo_file, style="Primary.TButton").pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="2. CSV選択", command=self._choose_csv_file).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="公開データ取得", command=self._open_download_dialog).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="3. バックテスト実行", command=self._run_backtest, style="Primary.TButton").pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="4. 最適化実行", command=self._run_optimization).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="結果CSV保存", command=self._export_optimization_csv).pack(side="left")

        tk.Frame(header, bg=PALETTE["border"], height=1).pack(fill="x", padx=14)

    def _build_left_panel(self, parent: tk.Misc) -> None:
        input_card = self._card(
            parent,
            "STEP 1 入力",
            "ここから直接ファイルを選ぶか、パスを貼り付けて Enter / 読込ボタンでも取り込めます。",
        )
        input_card.pack(fill="x", padx=0, pady=(0, 10))

        input_grid = tk.Frame(input_card, bg=PALETTE["panel_alt"])
        input_grid.pack(fill="x", padx=14, pady=(4, 14))
        input_grid.grid_columnconfigure(1, weight=1)

        self.algo_entry = self._build_file_picker_row(
            input_grid,
            row=0,
            label="アルゴ",
            variable=self.algo_var,
            choose_command=self._choose_algo_file,
            load_command=self._load_algo_from_entry,
        )
        self.csv_entry = self._build_file_picker_row(
            input_grid,
            row=1,
            label="CSV",
            variable=self.csv_var,
            choose_command=self._choose_csv_file,
            load_command=self._load_csv_from_entry,
        )
        self.btc_csv_entry = self._build_file_picker_row(
            input_grid,
            row=2,
            label="BTC（条件用）",
            variable=self.btc_csv_var,
            choose_command=self._choose_btc_csv_file,
            load_command=self._load_btc_csv_from_entry,
        )
        ttk.Button(input_grid, text="外す", command=self._clear_btc_csv).grid(row=2, column=4, padx=(8, 0), pady=6)
        tk.Label(
            input_grid,
            text="BTCの値動きを条件に使うアルゴだけ必要です（売買するのは上のCSVの銘柄）。足の長さと期間を上のCSVとそろえてください。",
            bg=PALETTE["panel_alt"],
            fg=PALETTE["muted"] if "muted" in PALETTE else PALETTE["text"],
            font=(FONT_NAME, 9),
            anchor="w",
            justify="left",
            wraplength=520,
        ).grid(row=3, column=1, columnspan=4, sticky="w")
        self._build_info_row(input_grid, 4, "データ概要", self.data_info_var)

        badge_row = tk.Frame(input_card, bg=PALETTE["panel_alt"])
        badge_row.pack(fill="x", padx=14, pady=(0, 14))
        self.algo_badge = self._badge(badge_row, "アルゴ未読込", PALETTE["danger"])
        self.algo_badge.pack(side="left", padx=(0, 8))
        self.csv_badge = self._badge(badge_row, "CSV未読込", PALETTE["danger"])
        self.csv_badge.pack(side="left", padx=(0, 8))
        self.param_badge = self._badge(badge_row, "PARAM 0件", PALETTE["panel_soft"])
        self.param_badge.pack(side="left")

        settings_card = self._card(
            parent,
            "STEP 2 バックテスト設定",
            "Streamlit版の主要入力をそのままデスクトップ用に寄せています。",
        )
        settings_card.pack(fill="x", padx=0, pady=(0, 10))
        settings_grid = tk.Frame(settings_card, bg=PALETTE["panel_alt"])
        settings_grid.pack(fill="x", padx=14, pady=(4, 14))

        self._form_row(settings_grid, "初期資産 (USD)", ttk.Entry(settings_grid, textvariable=self.initial_capital_var), 0, 0)
        self._form_row(settings_grid, "建玉比率 (%)", ttk.Entry(settings_grid, textvariable=self.position_size_var), 0, 2)
        self._form_row(settings_grid, "TP (%)", ttk.Entry(settings_grid, textvariable=self.tp_pct_var), 1, 0)
        self._form_row(settings_grid, "SL (%)", ttk.Entry(settings_grid, textvariable=self.sl_pct_var), 1, 2)
        self._form_row(settings_grid, "手数料率（テイカー）", ttk.Entry(settings_grid, textvariable=self.fee_rate_var), 2, 0)
        self._form_row(
            settings_grid,
            "決済モード",
            ttk.Combobox(
                settings_grid,
                textvariable=self.exit_mode_var,
                values=["TP/SL（利確・損切り）", "シグナル決済"],
                state="readonly",
            ),
            2,
            2,
        )
        ttk.Checkbutton(settings_grid, text="ショートを許可", variable=self.allow_short_var).grid(
            row=3,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(6, 0),
        )
        self._form_row(
            settings_grid,
            "マージン",
            ttk.Combobox(settings_grid, textvariable=self.lev_mode_var, values=LEV_MODE_OPTIONS, state="readonly"),
            4,
            0,
        )
        self._form_row(settings_grid, "レバレッジ倍率", ttk.Entry(settings_grid, textvariable=self.leverage_var), 4, 2)
        self._form_row(settings_grid, "資金調達率 (%/8h)", ttk.Entry(settings_grid, textvariable=self.funding_rate_var), 5, 0)
        self._form_row(settings_grid, "メイカー手数料率", ttk.Entry(settings_grid, textvariable=self.maker_fee_var), 6, 0)
        self._form_row(settings_grid, "スリッページ (%)", ttk.Entry(settings_grid, textvariable=self.slippage_var), 6, 2)
        tk.Label(
            settings_grid,
            text="手数料の2欄は率（0.00075 = 0.075%）、スリッページだけ %。利確の指値はメイカー、損切り・シグナル決済の成行はテイカー。",
            bg=PALETTE["panel_alt"],
            fg=PALETTE["muted"],
            font=(FONT_NAME, 9),
            anchor="w",
            justify="left",
            wraplength=520,
        ).grid(row=7, column=0, columnspan=4, sticky="w")

        params_card = self._card(
            parent,
            "STEP 3 PARAM",
            "アルゴの `# PARAM` を自動解析して、ここへ展開します。",
        )
        params_card.pack(fill="both", expand=True, padx=0, pady=(0, 10))
        self._build_param_scroll(params_card)

    def _build_right_panel(self, parent: tk.Misc) -> None:
        notebook = ttk.Notebook(parent)
        notebook.pack(fill="both", expand=True)

        self.backtest_tab = tk.Frame(notebook, bg=PALETTE["bg"])
        self.optimize_tab = tk.Frame(notebook, bg=PALETTE["bg"])
        self.spec_tab = tk.Frame(notebook, bg=PALETTE["bg"])
        notebook.add(self.backtest_tab, text="Backtest")
        notebook.add(self.optimize_tab, text="Optimize")
        notebook.add(self.spec_tab, text="Spec")

        self._build_backtest_tab(self.backtest_tab)
        self._build_optimize_tab(self.optimize_tab)
        self._build_spec_tab(self.spec_tab)

    def _build_backtest_tab(self, parent: tk.Misc) -> None:
        metrics_card = self._card(
            parent,
            "STEP 4 バックテスト結果",
            "Streamlit版の metric 表現に寄せて、主要成績を一番上に固定表示します。",
        )
        metrics_card.pack(fill="x", padx=0, pady=(0, 10))
        metrics_wrap = tk.Frame(metrics_card, bg=PALETTE["panel_alt"])
        metrics_wrap.pack(fill="x", padx=14, pady=(6, 14))

        for index, (label, key, _) in enumerate(SUMMARY_METRICS):
            box = self._metric_box(metrics_wrap, label, self.backtest_metric_vars[key])
            row = index // 3
            col = index % 3
            box.grid(row=row, column=col, sticky="nsew", padx=6, pady=6)
            metrics_wrap.grid_columnconfigure(col, weight=1)

        charts_card = self._card(
            parent,
            "STEP 5 チャート",
            "デスクトップ版では、資産曲線とドローダウンをその場で確認できるようにしています。",
        )
        charts_card.pack(fill="x", padx=0, pady=(0, 10))
        charts_wrap = tk.Frame(charts_card, bg=PALETTE["panel_alt"])
        charts_wrap.pack(fill="x", padx=14, pady=(6, 14))
        charts_wrap.grid_columnconfigure(0, weight=1)
        charts_wrap.grid_columnconfigure(1, weight=1)

        self.equity_canvas = self._build_chart_panel(
            charts_wrap,
            row=0,
            column=0,
            title="資産曲線",
            footer_var=self.equity_chart_var,
        )
        self.drawdown_canvas = self._build_chart_panel(
            charts_wrap,
            row=0,
            column=1,
            title="ドローダウン",
            footer_var=self.drawdown_chart_var,
        )
        self.price_canvas = self._build_chart_panel(
            charts_wrap,
            row=1,
            column=0,
            title="価格 + 売買ポイント",
            footer_var=self.price_chart_var,
        )
        self.compare_canvas = self._build_chart_panel(
            charts_wrap,
            row=1,
            column=1,
            title="Bot vs ガチホ",
            footer_var=self.compare_chart_var,
        )
        self.equity_canvas.bind("<Configure>", lambda _event: self._render_backtest_charts())
        self.drawdown_canvas.bind("<Configure>", lambda _event: self._render_backtest_charts())
        self.price_canvas.bind("<Configure>", lambda _event: self._render_backtest_charts())
        self.compare_canvas.bind("<Configure>", lambda _event: self._render_backtest_charts())

        chart_actions = tk.Frame(charts_card, bg=PALETTE["panel_alt"])
        chart_actions.pack(fill="x", padx=14, pady=(0, 6))
        ttk.Button(chart_actions, text="価格PNG保存", command=self._save_price_chart_png).pack(side="left", padx=(0, 8))
        ttk.Button(chart_actions, text="比較PNG保存", command=self._save_compare_chart_png).pack(side="left", padx=(0, 8))
        ttk.Button(chart_actions, text="資産曲線PNG保存", command=self._save_equity_chart_png).pack(side="left")
        ttk.Button(
            chart_actions,
            text="連番一括保存",
            command=self._save_all_chart_pngs,
            style="Primary.TButton",
        ).pack(side="right")

        export_row = tk.Frame(charts_card, bg=PALETTE["panel_alt"])
        export_row.pack(fill="x", padx=14, pady=(0, 14))
        ttk.Button(export_row, text="保存先固定", command=self._choose_export_dir).pack(side="left", padx=(0, 8))
        ttk.Button(export_row, text="固定解除", command=self._clear_export_dir).pack(side="left", padx=(0, 12))
        tk.Label(
            export_row,
            textvariable=self.export_dir_var,
            bg=PALETTE["panel_alt"],
            fg=PALETTE["muted"],
            font=(FONT_NAME, 9),
            anchor="w",
            justify="left",
        ).pack(side="left", fill="x", expand=True)

        naming_row = tk.Frame(charts_card, bg=PALETTE["panel_alt"])
        naming_row.pack(fill="x", padx=14, pady=(0, 6))
        tk.Label(
            naming_row,
            text="命名ルール",
            bg=PALETTE["panel_alt"],
            fg=PALETTE["text"],
            font=(FONT_NAME, 9, "bold"),
        ).pack(side="left", padx=(0, 8))
        naming_entry = ttk.Entry(naming_row, textvariable=self.export_name_rule_var)
        naming_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        naming_entry.bind("<Return>", self._commit_export_name_rule_from_entry)
        naming_entry.bind("<FocusOut>", self._commit_export_name_rule_from_entry)
        ttk.Button(naming_row, text="初期化", command=self._reset_export_name_rule).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(
            naming_row,
            text="保存後に保存先を開く",
            variable=self.open_export_dir_var,
            command=self._toggle_open_export_dir_after_save,
        ).pack(side="left")

        tk.Label(
            charts_card,
            text="使用可: {ts} {date} {time} {kind} {algo} {data} {seq}",
            bg=PALETTE["panel_alt"],
            fg=PALETTE["muted"],
            font=(FONT_NAME, 8),
            anchor="w",
            justify="left",
        ).pack(fill="x", padx=14, pady=(0, 14))

        summary_card = self._card(parent, "結果サマリー", "現在の設定・PARAM・結果概要を確認できます。")
        summary_card.pack(fill="x", padx=0, pady=(0, 10))
        self.backtest_summary = self._scrolled_text(summary_card, height=14)
        self.backtest_summary.pack(fill="both", expand=True, padx=14, pady=(6, 14))
        self._fill_text(self.backtest_summary, "まだバックテスト結果はありません。")

        trades_card = self._card(parent, "直近トレード", "新しい順ではなく、実行順の末尾200件を表示します。")
        trades_card.pack(fill="both", expand=True, padx=0, pady=(0, 10))

        tree_wrap = tk.Frame(trades_card, bg=PALETTE["panel_alt"])
        tree_wrap.pack(fill="both", expand=True, padx=14, pady=(6, 14))
        self.trades_tree = ttk.Treeview(
            tree_wrap,
            columns=("time", "side", "price", "pnl"),
            show="headings",
            selectmode="browse",
        )
        for key, title, width, anchor in [
            ("time", "時刻", 220, "w"),
            ("side", "方向", 90, "center"),
            ("price", "価格", 120, "e"),
            ("pnl", "損益%", 100, "e"),
        ]:
            self.trades_tree.heading(key, text=title)
            self.trades_tree.column(key, width=width, anchor=anchor)

        trade_scroll = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.trades_tree.yview)
        self.trades_tree.configure(yscrollcommand=trade_scroll.set)
        self.trades_tree.pack(side="left", fill="both", expand=True)
        trade_scroll.pack(side="left", fill="y")

    def _build_optimize_tab(self, parent: tk.Misc) -> None:
        settings_card = self._card(
            parent,
            "最適化設定",
            "Grid / Random を切り替えて、評価指標・試行数・並列数を指定します。",
        )
        settings_card.pack(fill="x", padx=0, pady=(0, 10))
        settings_grid = tk.Frame(settings_card, bg=PALETTE["panel_alt"])
        settings_grid.pack(fill="x", padx=14, pady=(4, 14))

        self._form_row(
            settings_grid,
            "手法",
            ttk.Combobox(settings_grid, textvariable=self.opt_method_var, values=["grid", "random"], state="readonly"),
            0,
            0,
        )
        self._form_row(
            settings_grid,
            "評価指標",
            ttk.Combobox(settings_grid, textvariable=self.opt_target_var, values=list(METRIC_OPTIONS.keys()), state="readonly"),
            0,
            2,
        )
        self._form_row(settings_grid, "Grid上限", ttk.Entry(settings_grid, textvariable=self.opt_grid_limit_var), 1, 0)
        self._form_row(settings_grid, "Random回数", ttk.Entry(settings_grid, textvariable=self.opt_random_trials_var), 1, 2)
        self._form_row(settings_grid, "Workers", ttk.Entry(settings_grid, textvariable=self.opt_workers_var), 1, 4)

        chips = tk.Frame(settings_card, bg=PALETTE["panel_alt"])
        chips.pack(fill="x", padx=14, pady=(0, 14))
        self._summary_chip(chips, "結果件数", self.opt_summary_vars["count"]).pack(side="left", padx=(0, 8))
        self._summary_chip(chips, "現在の目標", self.opt_summary_vars["target"]).pack(side="left", padx=(0, 8))
        self._summary_chip(chips, "ベストスコア", self.opt_summary_vars["best"]).pack(side="left")

        map_card = self._card(
            parent,
            "候補マップ",
            "Ret% と MaxDD% の分布を表示し、表で選んだ候補を強調表示します。",
        )
        map_card.pack(fill="x", padx=0, pady=(0, 10))
        map_wrap = tk.Frame(map_card, bg=PALETTE["panel_alt"])
        map_wrap.pack(fill="x", padx=14, pady=(6, 14))
        self.opt_scatter_canvas = self._build_chart_panel(
            map_wrap,
            row=0,
            column=0,
            title="Ret% × MaxDD% Scatter",
            footer_var=self.opt_scatter_var,
        )
        self.opt_scatter_canvas.bind("<Configure>", lambda _event: self._render_optimization_scatter())

        opt_params_card = self._card(
            parent,
            "最適化対象PARAM",
            "チェックした PARAM だけ min / max / step で探索対象にします。",
        )
        opt_params_card.pack(fill="x", padx=0, pady=(0, 10))
        self._build_opt_param_scroll(opt_params_card)

        results_card = self._card(
            parent,
            "最適化結果",
            "表から選んだ候補を、そのまま左側の PARAM へ反映できます。",
        )
        results_card.pack(fill="both", expand=True, padx=0, pady=(0, 10))

        results_body = tk.Frame(results_card, bg=PALETTE["panel_alt"])
        results_body.pack(fill="both", expand=True, padx=14, pady=(6, 14))
        results_body.grid_columnconfigure(0, weight=7)
        results_body.grid_columnconfigure(1, weight=4)
        results_body.grid_rowconfigure(0, weight=1)

        table_wrap = tk.Frame(results_body, bg=PALETTE["panel_alt"])
        table_wrap.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        detail_wrap = tk.Frame(
            results_body,
            bg=PALETTE["panel_alt"],
            highlightbackground=PALETTE["border"],
            highlightthickness=1,
        )
        detail_wrap.grid(row=0, column=1, sticky="nsew")

        self.opt_results_tree = ttk.Treeview(
            table_wrap,
            columns=("rank", "score", "ret", "sharpe", "dd", "win", "pf", "trades"),
            show="headings",
            selectmode="browse",
        )
        for key, title, width in [
            ("rank", "順位", 70),
            ("score", "Score", 100),
            ("ret", "Ret%", 90),
            ("sharpe", "Sharpe", 90),
            ("dd", "MaxDD%", 90),
            ("win", "Win%", 90),
            ("pf", "PF", 80),
            ("trades", "Trades", 80),
        ]:
            self.opt_results_tree.heading(key, text=title)
            self.opt_results_tree.column(key, width=width, anchor="center")

        opt_scroll = ttk.Scrollbar(table_wrap, orient="vertical", command=self.opt_results_tree.yview)
        self.opt_results_tree.configure(yscrollcommand=opt_scroll.set)
        self.opt_results_tree.pack(side="left", fill="both", expand=True)
        opt_scroll.pack(side="left", fill="y")
        self.opt_results_tree.bind("<<TreeviewSelect>>", lambda _event: self._show_opt_result_detail())

        tk.Label(
            detail_wrap,
            text="選択結果の詳細",
            bg=PALETTE["panel_alt"],
            fg=PALETTE["text"],
            font=(FONT_NAME, 11, "bold"),
        ).pack(anchor="w", padx=12, pady=(12, 6))
        self.opt_detail = self._scrolled_text(detail_wrap, height=24)
        self.opt_detail.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self._fill_text(self.opt_detail, "まだ最適化結果はありません。")

        btn_row = tk.Frame(detail_wrap, bg=PALETTE["panel_alt"])
        btn_row.pack(fill="x", padx=12, pady=(0, 12))
        ttk.Button(btn_row, text="選択結果をPARAMへ反映", command=self._apply_selected_opt_result).pack(side="left")

    def _build_spec_tab(self, parent: tk.Misc) -> None:
        setup_card = self._card(
            parent,
            "AI仕様書ビルダー",
            "現在のアルゴ / CSV / PARAM / バックテスト設定をもとに、AIへそのまま渡せる仕様書を作成します。",
        )
        setup_card.pack(fill="x", padx=0, pady=(0, 10))

        meta_grid = tk.Frame(setup_card, bg=PALETTE["panel_alt"])
        meta_grid.pack(fill="x", padx=14, pady=(4, 10))
        self._form_row(meta_grid, "タイトル", ttk.Entry(meta_grid, textvariable=self.spec_title_var), 0, 0)
        self._form_row(meta_grid, "作成ファイル", ttk.Entry(meta_grid, textvariable=self.spec_target_file_var), 0, 2)

        tk.Label(
            meta_grid,
            text="依頼要約",
            bg=PALETTE["panel_alt"],
            fg=PALETTE["text"],
            font=(FONT_NAME, 10),
        ).grid(row=1, column=0, sticky="w", padx=(0, 8), pady=6)
        request_entry = ttk.Entry(meta_grid, textvariable=self.spec_request_var)
        request_entry.grid(row=1, column=1, columnspan=3, sticky="ew", padx=(0, 18), pady=6)
        request_entry.bind("<Control-a>", self._select_all_entry)
        request_entry.bind("<Return>", lambda _event: self._generate_spec_draft())
        meta_grid.grid_columnconfigure(1, weight=1)
        meta_grid.grid_columnconfigure(3, weight=1)

        action_row = tk.Frame(setup_card, bg=PALETTE["panel_alt"])
        action_row.pack(fill="x", padx=14, pady=(0, 14))
        ttk.Button(action_row, text="現在状態から下書き生成", command=self._generate_spec_draft, style="Primary.TButton").pack(side="left", padx=(0, 8))
        ttk.Button(action_row, text="クリップボードへコピー", command=self._copy_spec_to_clipboard).pack(side="left", padx=(0, 8))
        ttk.Button(action_row, text="Markdown保存", command=self._save_spec_markdown).pack(side="left", padx=(0, 8))
        ttk.Button(action_row, text="TXT保存", command=self._save_spec_text).pack(side="left", padx=(0, 8))
        ttk.Button(action_row, text="入力テンプレ初期化", command=self._reset_spec_inputs).pack(side="left")

        notes_card = self._card(
            parent,
            "追加要望 / 制約",
            "AIに伝えたい実装内容や、避けたいこと、必須条件を自由に追記してください。",
        )
        notes_card.pack(fill="x", padx=0, pady=(0, 10))

        notes_wrap = tk.Frame(notes_card, bg=PALETTE["panel_alt"])
        notes_wrap.pack(fill="both", expand=True, padx=14, pady=(6, 14))
        notes_wrap.grid_columnconfigure(0, weight=1)
        notes_wrap.grid_columnconfigure(1, weight=1)

        req_wrap = tk.Frame(notes_wrap, bg=PALETTE["panel_alt"])
        req_wrap.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        tk.Label(
            req_wrap,
            text="実装してほしい内容",
            bg=PALETTE["panel_alt"],
            fg=PALETTE["text"],
            font=(FONT_NAME, 10, "bold"),
        ).pack(anchor="w", pady=(0, 6))
        self.spec_requirements_text = self._scrolled_text(req_wrap, height=10)
        self.spec_requirements_text.pack(fill="both", expand=True)

        constraint_wrap = tk.Frame(notes_wrap, bg=PALETTE["panel_alt"])
        constraint_wrap.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        tk.Label(
            constraint_wrap,
            text="制約 / 補足",
            bg=PALETTE["panel_alt"],
            fg=PALETTE["text"],
            font=(FONT_NAME, 10, "bold"),
        ).pack(anchor="w", pady=(0, 6))
        self.spec_constraints_text = self._scrolled_text(constraint_wrap, height=10)
        self.spec_constraints_text.pack(fill="both", expand=True)

        output_card = self._card(
            parent,
            "AIへ渡す仕様書",
            "生成後はそのままAIへ貼り付けるか、Markdown / TXT で保存できます。",
        )
        output_card.pack(fill="both", expand=True, padx=0, pady=(0, 10))
        self.spec_output_text = self._scrolled_text(output_card, height=22)
        self.spec_output_text.pack(fill="both", expand=True, padx=14, pady=(6, 14))

        self._reset_spec_inputs()
        self._generate_spec_draft()

    def _card(self, parent: tk.Misc, title: str, subtitle: str = "") -> tk.Frame:
        card = tk.Frame(parent, bg=PALETTE["panel_alt"], highlightbackground=PALETTE["border"], highlightthickness=1)
        header_frame = tk.Frame(card, bg=PALETTE["panel"])
        header_frame.pack(fill="x")
        title_row = tk.Frame(header_frame, bg=PALETTE["panel"])
        title_row.pack(fill="x", padx=14, pady=(10, 0))
        tk.Label(
            title_row,
            text=title.upper(),
            bg=PALETTE["panel"],
            fg=PALETTE["muted"],
            font=(FONT_NAME, 9, "bold"),
            anchor="w",
        ).pack(side="left")
        if subtitle:
            tk.Label(
                header_frame,
                text=subtitle,
                bg=PALETTE["panel"],
                fg=PALETTE["muted"],
                font=(FONT_NAME, 9),
                wraplength=900,
                justify="left",
                anchor="w",
            ).pack(fill="x", padx=14, pady=(2, 8))
        else:
            tk.Frame(header_frame, bg=PALETTE["panel"], height=8).pack(fill="x")
        tk.Frame(card, bg=PALETTE["border"], height=1).pack(fill="x")
        return card

    def _badge(self, parent: tk.Misc, text: str, color: str) -> tk.Label:
        dark_colors = {PALETTE["success"], PALETTE["danger"], PALETTE["warning"], PALETTE["accent"]}
        fg = "#0A0F1A" if color in dark_colors else PALETTE["text_secondary"]
        return tk.Label(
            parent,
            text=f"  {text}  ",
            bg=color,
            fg=fg,
            font=(FONT_NAME, 9, "bold"),
            relief="flat",
            padx=6,
            pady=3,
        )

    def _summary_chip(self, parent: tk.Misc, label: str, value_var: tk.StringVar) -> tk.Frame:
        box = tk.Frame(parent, bg=PALETTE["panel_soft"], highlightbackground=PALETTE["border"], highlightthickness=1)
        tk.Label(box, text=label, bg=PALETTE["panel_soft"], fg=PALETTE["muted"], font=(FONT_NAME, 8, "bold")).pack(anchor="w", padx=10, pady=(6, 2))
        tk.Label(box, textvariable=value_var, bg=PALETTE["panel_soft"], fg=PALETTE["text"], font=(FONT_NAME, 10, "bold")).pack(anchor="w", padx=10, pady=(0, 6))
        return box

    def _metric_box(self, parent: tk.Misc, label: str, value_var: tk.StringVar) -> tk.Frame:
        box = tk.Frame(parent, bg=PALETTE["panel_soft"], padx=12, pady=10)
        tk.Label(
            box,
            text=label.upper(),
            bg=PALETTE["panel_soft"],
            fg=PALETTE["muted"],
            font=(FONT_NAME, 8, "bold"),
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            box,
            textvariable=value_var,
            bg=PALETTE["panel_soft"],
            fg=PALETTE["text"],
            font=(FONT_NAME, 18, "bold"),
            anchor="w",
        ).pack(fill="x")
        return box

    def _build_chart_panel(
        self,
        parent: tk.Misc,
        *,
        row: int,
        column: int,
        title: str,
        footer_var: tk.StringVar,
    ) -> tk.Canvas:
        panel = tk.Frame(parent, bg=PALETTE["panel_alt"], highlightbackground=PALETTE["border"], highlightthickness=1)
        panel.grid(row=row, column=column, sticky="nsew", padx=6, pady=6)
        parent.grid_rowconfigure(row, weight=1)
        parent.grid_columnconfigure(column, weight=1)

        tk.Label(
            panel,
            text=title,
            bg=PALETTE["panel_alt"],
            fg=PALETTE["text"],
            font=(FONT_NAME, 10, "bold"),
        ).pack(anchor="w", padx=12, pady=(10, 4))

        canvas = tk.Canvas(panel, bg="#0d131a", highlightthickness=0, height=240)
        canvas.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        tk.Label(
            panel,
            textvariable=footer_var,
            bg=PALETTE["panel_alt"],
            fg=PALETTE["muted"],
            font=(FONT_NAME, 8),
            anchor="w",
            justify="left",
        ).pack(fill="x", padx=12, pady=(0, 10))
        return canvas

    def _scrolled_text(self, parent: tk.Misc, height: int) -> ScrolledText:
        return ScrolledText(
            parent,
            height=height,
            wrap="word",
            bg="#0d131a",
            fg=PALETTE["text"],
            insertbackground=PALETTE["text"],
            relief="flat",
            borderwidth=0,
            font=(FONT_NAME, 10),
        )

    def _build_file_picker_row(
        self,
        parent: tk.Misc,
        *,
        row: int,
        label: str,
        variable: tk.StringVar,
        choose_command,
        load_command,
    ) -> ttk.Entry:
        tk.Label(parent, text=label, bg=PALETTE["panel_alt"], fg=PALETTE["text"], font=(FONT_NAME, 10, "bold")).grid(
            row=row,
            column=0,
            sticky="w",
            padx=(0, 10),
            pady=6,
        )
        entry = ttk.Entry(parent, textvariable=variable)
        entry.grid(row=row, column=1, sticky="ew", pady=6)
        entry.bind("<Return>", lambda _event: load_command())
        entry.bind("<Control-a>", self._select_all_entry)

        ttk.Button(parent, text="選択", command=choose_command, style="Primary.TButton").grid(
            row=row,
            column=2,
            padx=(10, 8),
            pady=6,
        )
        ttk.Button(parent, text="読込", command=load_command).grid(
            row=row,
            column=3,
            pady=6,
        )
        return entry

    def _build_info_row(self, parent: tk.Misc, row: int, label: str, variable: tk.StringVar) -> None:
        tk.Label(parent, text=label, bg=PALETTE["panel_alt"], fg=PALETTE["text"], font=(FONT_NAME, 10, "bold")).grid(
            row=row,
            column=0,
            sticky="nw",
            padx=(0, 10),
            pady=6,
        )
        info = tk.Label(
            parent,
            textvariable=variable,
            bg=PALETTE["panel_soft"],
            fg=PALETTE["text"],
            font=(FONT_NAME, 9),
            justify="left",
            anchor="w",
            padx=10,
            pady=8,
            wraplength=560,
        )
        info.grid(row=row, column=1, columnspan=3, sticky="ew", pady=6)

    def _build_param_scroll(self, parent: tk.Misc) -> None:
        wrap = tk.Frame(parent, bg=PALETTE["panel_alt"])
        wrap.pack(fill="both", expand=True, padx=14, pady=(6, 14))
        self.param_canvas = tk.Canvas(wrap, bg=PALETTE["panel_alt"], highlightthickness=0)
        scroll = ttk.Scrollbar(wrap, orient="vertical", command=self.param_canvas.yview)
        self.param_canvas.configure(yscrollcommand=scroll.set)
        self.param_canvas.pack(side="left", fill="both", expand=True)
        scroll.pack(side="left", fill="y")
        self.param_frame = tk.Frame(self.param_canvas, bg=PALETTE["panel_alt"])
        self.param_canvas.create_window((0, 0), window=self.param_frame, anchor="nw")
        self.param_frame.bind("<Configure>", lambda _event: self.param_canvas.configure(scrollregion=self.param_canvas.bbox("all")))
        self._register_scroll_target(self.param_canvas)

    def _build_opt_param_scroll(self, parent: tk.Misc) -> None:
        wrap = tk.Frame(parent, bg=PALETTE["panel_alt"])
        wrap.pack(fill="both", expand=True, padx=14, pady=(6, 14))
        self.opt_canvas = tk.Canvas(wrap, bg=PALETTE["panel_alt"], highlightthickness=0, height=230)
        scroll = ttk.Scrollbar(wrap, orient="vertical", command=self.opt_canvas.yview)
        self.opt_canvas.configure(yscrollcommand=scroll.set)
        self.opt_canvas.pack(side="left", fill="both", expand=True)
        scroll.pack(side="left", fill="y")
        self.opt_frame = tk.Frame(self.opt_canvas, bg=PALETTE["panel_alt"])
        self.opt_canvas.create_window((0, 0), window=self.opt_frame, anchor="nw")
        self.opt_frame.bind("<Configure>", lambda _event: self.opt_canvas.configure(scrollregion=self.opt_canvas.bbox("all")))
        self._register_scroll_target(self.opt_canvas)

    def _register_scroll_target(self, canvas: tk.Canvas) -> None:
        canvas.bind("<Enter>", lambda _event, target=canvas: self._set_active_scroll_target(target))
        canvas.bind("<Leave>", lambda _event: self._set_active_scroll_target(None))

    def _set_active_scroll_target(self, target: tk.Canvas | None) -> None:
        self._active_mousewheel_target = target

    def _on_mousewheel(self, event: tk.Event) -> None:
        if self._active_mousewheel_target is None:
            return
        delta = -1 if event.delta < 0 else 1
        self._active_mousewheel_target.yview_scroll(-delta, "units")

    def _form_row(self, parent: tk.Misc, label: str, widget: tk.Widget, row: int, col: int) -> None:
        tk.Label(parent, text=label, bg=PALETTE["panel_alt"], fg=PALETTE["text"], font=(FONT_NAME, 10)).grid(
            row=row,
            column=col,
            sticky="w",
            padx=(0, 8),
            pady=6,
        )
        widget.grid(row=row, column=col + 1, sticky="ew", padx=(0, 18), pady=6)
        parent.grid_columnconfigure(col + 1, weight=1)

    def _queue_relayout(self, _event: tk.Event | None = None) -> None:
        if self._layout_after_id is not None:
            try:
                self.after_cancel(self._layout_after_id)
            except Exception:
                pass
        self._layout_after_id = self.after(80, self._apply_responsive_layout)

    def _apply_responsive_layout(self) -> None:
        self._layout_after_id = None
        width = self.winfo_width()
        next_mode = "stack" if width < 1420 else "split"
        if next_mode == self._layout_mode:
            return

        self.control_panel.grid_forget()
        self.result_panel.grid_forget()

        if next_mode == "split":
            self.content_shell.grid_columnconfigure(0, weight=7, minsize=500)
            self.content_shell.grid_columnconfigure(1, weight=9, minsize=620)
            self.control_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=0)
            self.result_panel.grid(row=0, column=1, sticky="nsew", padx=0, pady=0)
        else:
            self.content_shell.grid_columnconfigure(0, weight=1, minsize=0)
            self.content_shell.grid_columnconfigure(1, weight=0, minsize=0)
            self.control_panel.grid(row=0, column=0, sticky="nsew", padx=0, pady=(0, 10))
            self.result_panel.grid(row=1, column=0, sticky="nsew", padx=0, pady=0)

        self._layout_mode = next_mode

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)

    def _config_path(self) -> Path:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        return CONFIG_DIR / CONFIG_FILENAME

    def _persist_preferences(self) -> None:
        payload = {
            "chart_export_dir": str(self.chart_export_dir) if self.chart_export_dir is not None else "",
            "export_name_rule": str(self.export_name_rule_var.get() or DEFAULT_EXPORT_NAME_RULE),
            "open_export_dir_after_save": bool(self.open_export_dir_var.get()),
        }
        atomic_write_json(self._config_path(), payload)

    def _format_export_dir_label(self, path: Path | None) -> str:
        if path is None:
            return "保存先: 未固定（単体保存は都度選択）"
        raw = str(path)
        if len(raw) <= 72:
            return f"保存先: {raw}"
        return f"保存先: ...\\{path.name}"

    def _refresh_export_dir_label(self) -> None:
        self.export_dir_var.set(self._format_export_dir_label(self.chart_export_dir))

    def _load_preferences(self) -> None:
        self.chart_export_dir = None
        self.export_name_rule_var.set(DEFAULT_EXPORT_NAME_RULE)
        self.open_export_dir_var.set(False)
        config_path = self._config_path()
        if config_path.exists():
            try:
                payload = json.loads(config_path.read_text(encoding="utf-8"))
                raw_dir = str(payload.get("chart_export_dir", "") or "").strip()
                if raw_dir:
                    self.chart_export_dir = Path(raw_dir)
                rule = self._normalize_export_name_rule(payload.get("export_name_rule", DEFAULT_EXPORT_NAME_RULE))
                self.export_name_rule_var.set(rule)
                self.open_export_dir_var.set(bool(payload.get("open_export_dir_after_save", False)))
            except Exception:
                self.chart_export_dir = None
                self.export_name_rule_var.set(DEFAULT_EXPORT_NAME_RULE)
                self.open_export_dir_var.set(False)
        self._refresh_export_dir_label()

    def _set_chart_export_dir(self, path: Path | None, *, persist: bool = True) -> None:
        self.chart_export_dir = path
        self._refresh_export_dir_label()
        if persist:
            self._persist_preferences()

    def _choose_export_dir(self) -> None:
        initial_dir = str(self.chart_export_dir) if self.chart_export_dir is not None else str(Path.cwd())
        selected = filedialog.askdirectory(
            parent=self,
            title="チャート保存先フォルダを選択",
            mustexist=True,
            initialdir=initial_dir,
        )
        if not selected:
            return

        export_dir = Path(selected)
        try:
            export_dir.mkdir(parents=True, exist_ok=True)
            self._set_chart_export_dir(export_dir)
        except Exception as exc:
            messagebox.showerror("保存先設定失敗", str(exc), parent=self)
            return
        self._set_status(f"チャート保存先を固定しました: {export_dir}")

    def _clear_export_dir(self) -> None:
        try:
            self._set_chart_export_dir(None)
        except Exception as exc:
            messagebox.showerror("保存先設定失敗", str(exc), parent=self)
            return
        self._set_status("チャート保存先の固定を解除しました。")

    def _ensure_chart_export_dir(self) -> Path | None:
        if self.chart_export_dir is None:
            self._choose_export_dir()
            if self.chart_export_dir is None:
                return None

        export_dir = Path(self.chart_export_dir)
        try:
            export_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            messagebox.showerror("保存先設定失敗", str(exc), parent=self)
            return None
        return export_dir

    def _unique_path(self, directory: Path, file_name: str) -> Path:
        candidate = directory / file_name
        stem = candidate.stem
        suffix = candidate.suffix or ".png"
        counter = 2
        while candidate.exists():
            candidate = directory / f"{stem}_{counter:02d}{suffix}"
            counter += 1
        return candidate

    def _normalize_export_name_rule(self, raw_rule: object) -> str:
        rule = str(raw_rule or "").strip()
        if not rule:
            return DEFAULT_EXPORT_NAME_RULE
        rule = re.sub(r"\.png$", "", rule, flags=re.IGNORECASE)
        return rule or DEFAULT_EXPORT_NAME_RULE

    def _sanitize_export_file_stem(self, raw_name: object, fallback: str) -> str:
        name = str(raw_name or "").strip()
        name = re.sub(r"[^0-9A-Za-z一-龠ぁ-んァ-ヶ_-]+", "_", name)
        name = re.sub(r"_+", "_", name).strip("_")
        return (name or fallback)[:120]

    def _build_chart_file_name(self, kind: str, *, seq: str = "", stamp: str | None = None) -> str:
        seq_text = str(seq or "").strip()
        ts = stamp or datetime.now(JST).strftime("%Y%m%d_%H%M%S")
        template = self._normalize_export_name_rule(self.export_name_rule_var.get())
        values = {
            "ts": ts,
            "date": ts[:8],
            "time": ts[-6:],
            "kind": kind,
            "algo": self._default_chart_slug(),
            "data": self._data_label(),
            "seq": seq_text,
        }
        rendered = template
        for key, value in values.items():
            rendered = rendered.replace(f"{{{key}}}", str(value))
        rendered = re.sub(r"\{[^{}]+\}", "", rendered)
        if seq_text and "{seq}" not in template:
            rendered = f"{seq_text}_{rendered}"
        stem = self._sanitize_export_file_stem(rendered, fallback=f"{kind}_{self._default_chart_slug()}")
        return f"{stem}.png"

    def _commit_export_name_rule_from_entry(self, _event: tk.Event | None = None) -> str | None:
        normalized = self._normalize_export_name_rule(self.export_name_rule_var.get())
        self.export_name_rule_var.set(normalized)
        self._persist_preferences()
        return None

    def _reset_export_name_rule(self) -> None:
        self.export_name_rule_var.set(DEFAULT_EXPORT_NAME_RULE)
        self._persist_preferences()
        self._set_status("保存ファイル名ルールを初期化しました。")

    def _toggle_open_export_dir_after_save(self) -> None:
        self._persist_preferences()
        state = "ON" if self.open_export_dir_var.get() else "OFF"
        self._set_status(f"保存後に保存先を開く: {state}")

    def _open_export_dir(self, directory: Path) -> None:
        if sys.platform == "win32":
            os.startfile(str(directory))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(directory)])
        else:
            subprocess.Popen(["xdg-open", str(directory)])

    def _maybe_open_export_dir(self, directory: Path) -> None:
        if not self.open_export_dir_var.get():
            return
        try:
            self._open_export_dir(directory)
        except Exception as exc:
            messagebox.showerror("保存先フォルダを開けませんでした", str(exc), parent=self)

    def _select_all_entry(self, event: tk.Event) -> str:
        widget = event.widget
        try:
            widget.selection_range(0, "end")
            widget.icursor("end")
        except Exception:
            pass
        return "break"

    def _fill_text(self, widget: ScrolledText, text: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def _set_editable_text(self, widget: ScrolledText, text: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)

    def _get_text_widget_value(self, widget: ScrolledText) -> str:
        return str(widget.get("1.0", "end")).strip()

    def _draw_empty_canvas(self, canvas: tk.Canvas, title: str, subtitle: str) -> None:
        canvas.delete("all")
        width = max(canvas.winfo_width(), 120)
        height = max(canvas.winfo_height(), 80)
        canvas.create_rectangle(0, 0, width, height, fill="#0d131a", outline="")
        canvas.create_text(14, 14, anchor="nw", text=title, fill=PALETTE["text"], font=(FONT_NAME, 11, "bold"))
        canvas.create_text(
            width / 2,
            height / 2,
            text=subtitle,
            fill=PALETTE["muted"],
            font=(FONT_NAME, 10),
            justify="center",
            width=max(width - 40, 80),
        )

    def _normalize_time_series(
        self,
        series_list: list[dict[str, object]],
        *,
        value_col_default: str = "equity",
    ) -> tuple[list[dict[str, object]], int | None, int | None, float | None, float | None]:
        prepared: list[dict[str, object]] = []
        all_values: list[float] = []
        all_times: list[int] = []

        for series in series_list:
            df = series.get("df")
            if not isinstance(df, pd.DataFrame) or df.empty:
                continue

            value_col = str(series.get("value_col", value_col_default))
            if "time" not in df.columns or value_col not in df.columns:
                continue

            work = df[["time", value_col]].copy()
            work["time"] = pd.to_datetime(work["time"], errors="coerce")
            work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
            work = work.dropna(subset=["time", value_col]).sort_values("time").reset_index(drop=True)
            if work.empty:
                continue

            times_ns = work["time"].astype("int64").tolist()
            values = work[value_col].astype(float).tolist()
            prepared.append(
                {
                    "label": str(series.get("label", value_col)),
                    "color": str(series.get("color", PALETTE["accent"])),
                    "value_col": value_col,
                    "times_ns": times_ns,
                    "values": values,
                }
            )
            all_times.extend(int(x) for x in times_ns)
            all_values.extend(values)

        if not prepared or not all_times or not all_values:
            return [], None, None, None, None
        return prepared, min(all_times), max(all_times), min(all_values), max(all_values)

    def _draw_marker(self, canvas: tk.Canvas, x: float, y: float, kind: str, color: str) -> None:
        if kind == "triangle_up":
            canvas.create_polygon(x, y - 7, x - 6, y + 5, x + 6, y + 5, fill=color, outline="")
            return
        if kind == "triangle_down":
            canvas.create_polygon(x, y + 7, x - 6, y - 5, x + 6, y - 5, fill=color, outline="")
            return
        if kind == "diamond":
            canvas.create_polygon(x, y - 6, x - 6, y, x, y + 6, x + 6, y, fill=color, outline="")
            return
        canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill=color, outline="")

    def _draw_multi_series_chart(
        self,
        canvas: tk.Canvas,
        series_list: list[dict[str, object]],
        *,
        title: str,
        baseline_value: float | None = None,
        value_suffix: str = "",
        annotations: list[dict[str, object]] | None = None,
    ) -> None:
        canvas.delete("all")
        width = max(canvas.winfo_width(), 120)
        height = max(canvas.winfo_height(), 120)
        canvas.create_rectangle(0, 0, width, height, fill="#0d131a", outline="")
        canvas.create_text(14, 12, anchor="nw", text=title, fill=PALETTE["text"], font=(FONT_NAME, 11, "bold"))

        prepared, min_time_ns, max_time_ns, y_min_raw, y_max_raw = self._normalize_time_series(series_list)
        if not prepared or min_time_ns is None or max_time_ns is None or y_min_raw is None or y_max_raw is None:
            self._draw_empty_canvas(canvas, title, "表示できるデータがありません。")
            return

        y_min = float(y_min_raw)
        y_max = float(y_max_raw)
        if baseline_value is not None:
            y_min = min(y_min, float(baseline_value))
            y_max = max(y_max, float(baseline_value))
        if abs(y_max - y_min) < 1e-9:
            pad = max(abs(y_max) * 0.05, 1.0)
            y_min -= pad
            y_max += pad
        else:
            pad = (y_max - y_min) * 0.08
            y_min -= pad
            y_max += pad

        left = 54
        top = 34
        right = width - 16
        bottom = height - 30
        plot_w = max(right - left, 10)
        plot_h = max(bottom - top, 10)
        time_span = max(max_time_ns - min_time_ns, 1)

        def _x_pos(time_ns: int) -> float:
            return left + ((int(time_ns) - min_time_ns) / time_span) * plot_w

        def _y_pos(value: float) -> float:
            return bottom - ((float(value) - y_min) / (y_max - y_min)) * plot_h

        canvas.create_rectangle(left, top, right, bottom, outline=PALETTE["border"], width=1)
        for ratio in (0.0, 0.5, 1.0):
            y = bottom - (plot_h * ratio)
            canvas.create_line(left, y, right, y, fill=PALETTE["border"], dash=(2, 3))
            y_value = y_min + ((y_max - y_min) * ratio)
            canvas.create_text(left - 8, y, anchor="e", text=f"{y_value:,.1f}{value_suffix}", fill=PALETTE["muted"], font=(FONT_NAME, 8))

        if baseline_value is not None:
            baseline_y = _y_pos(float(baseline_value))
            canvas.create_line(left, baseline_y, right, baseline_y, fill=PALETTE["muted"], dash=(5, 3))
            canvas.create_text(
                right - 4,
                baseline_y - 8,
                anchor="ne",
                text=f"baseline {baseline_value:,.1f}{value_suffix}",
                fill=PALETTE["muted"],
                font=(FONT_NAME, 8),
            )

        first_time = pd.to_datetime(min_time_ns)
        last_time = pd.to_datetime(max_time_ns)
        canvas.create_text(left, bottom + 12, anchor="nw", text=str(first_time)[:10], fill=PALETTE["muted"], font=(FONT_NAME, 8))
        canvas.create_text(right, bottom + 12, anchor="ne", text=str(last_time)[:10], fill=PALETTE["muted"], font=(FONT_NAME, 8))

        legend_x = left
        for series in prepared:
            color = str(series["color"])
            label = str(series["label"])
            canvas.create_line(legend_x, top - 14, legend_x + 16, top - 14, fill=color, width=3)
            canvas.create_text(legend_x + 22, top - 14, anchor="w", text=label, fill=PALETTE["muted"], font=(FONT_NAME, 8))
            legend_x += 88

        for series in prepared:
            color = str(series["color"])
            points: list[float] = []
            times_ns = list(series["times_ns"])
            values = list(series["values"])
            for time_ns, value in zip(times_ns, values):
                points.extend([_x_pos(int(time_ns)), _y_pos(float(value))])
            if len(points) >= 4:
                canvas.create_line(*points, fill=color, width=2.3, smooth=True)
            elif len(points) == 2:
                canvas.create_oval(points[0] - 3, points[1] - 3, points[0] + 3, points[1] + 3, fill=color, outline="")

            if points:
                last_x = points[-2]
                last_y = points[-1]
                canvas.create_oval(last_x - 4, last_y - 4, last_x + 4, last_y + 4, fill=color, outline="")

        for marker in list(annotations or []):
            marker_time = marker.get("time")
            marker_value = marker.get("value")
            if marker_time in (None, "") or marker_value in (None, ""):
                continue
            try:
                ts_val = pd.Timestamp(marker_time)
                value = float(marker_value)
            except Exception:
                continue
            time_ns = int(ts_val.value)
            x = _x_pos(time_ns)
            y = _y_pos(value)
            self._draw_marker(
                canvas,
                x,
                y,
                str(marker.get("kind", "circle")),
                str(marker.get("color", PALETTE["accent"])),
            )
            marker_text = str(marker.get("text", "") or "").strip()
            if marker_text:
                canvas.create_text(
                    x + 8,
                    y - 8,
                    anchor="sw",
                    text=marker_text,
                    fill=str(marker.get("color", PALETTE["accent"])),
                    font=(FONT_NAME, 8, "bold"),
                )

    def _draw_line_chart(
        self,
        canvas: tk.Canvas,
        df: pd.DataFrame,
        *,
        value_col: str,
        title: str,
        line_color: str,
        baseline_value: float | None = None,
        value_suffix: str = "",
    ) -> None:
        canvas.delete("all")
        width = max(canvas.winfo_width(), 120)
        height = max(canvas.winfo_height(), 120)
        canvas.create_rectangle(0, 0, width, height, fill="#0d131a", outline="")
        canvas.create_text(14, 12, anchor="nw", text=title, fill=PALETTE["text"], font=(FONT_NAME, 11, "bold"))

        if df.empty or value_col not in df.columns:
            self._draw_empty_canvas(canvas, title, "表示できるデータがありません。")
            return

        plot = df.copy()
        plot[value_col] = pd.to_numeric(plot[value_col], errors="coerce")
        plot = plot.dropna(subset=[value_col]).reset_index(drop=True)
        if plot.empty:
            self._draw_empty_canvas(canvas, title, "表示できる数値データがありません。")
            return

        values = plot[value_col].astype(float).tolist()
        y_min = min(values)
        y_max = max(values)
        if baseline_value is not None:
            y_min = min(y_min, float(baseline_value))
            y_max = max(y_max, float(baseline_value))
        if abs(y_max - y_min) < 1e-9:
            pad = max(abs(y_max) * 0.05, 1.0)
            y_min -= pad
            y_max += pad
        else:
            pad = (y_max - y_min) * 0.08
            y_min -= pad
            y_max += pad

        left = 54
        top = 34
        right = width - 16
        bottom = height - 28
        plot_w = max(right - left, 10)
        plot_h = max(bottom - top, 10)

        canvas.create_rectangle(left, top, right, bottom, outline=PALETTE["border"], width=1)
        for ratio in (0.0, 0.5, 1.0):
            y = bottom - (plot_h * ratio)
            canvas.create_line(left, y, right, y, fill=PALETTE["border"], dash=(2, 3))
            y_value = y_min + ((y_max - y_min) * ratio)
            canvas.create_text(
                left - 8,
                y,
                anchor="e",
                text=f"{y_value:,.1f}{value_suffix}",
                fill=PALETTE["muted"],
                font=(FONT_NAME, 8),
            )

        if baseline_value is not None:
            baseline_y = bottom - ((float(baseline_value) - y_min) / (y_max - y_min)) * plot_h
            canvas.create_line(left, baseline_y, right, baseline_y, fill=PALETTE["muted"], dash=(5, 3))
            canvas.create_text(
                right - 4,
                baseline_y - 8,
                anchor="ne",
                text=f"baseline {baseline_value:,.1f}{value_suffix}",
                fill=PALETTE["muted"],
                font=(FONT_NAME, 8),
            )

        points: list[tuple[float, float]] = []
        count = len(values)
        for index, value in enumerate(values):
            x = left if count == 1 else left + (plot_w * index / max(count - 1, 1))
            y = bottom - ((value - y_min) / (y_max - y_min)) * plot_h
            points.append((x, y))

        if len(points) >= 2:
            coords = [coord for point in points for coord in point]
            canvas.create_line(*coords, fill=line_color, width=2.5, smooth=True)
        elif points:
            px, py = points[0]
            canvas.create_oval(px - 3, py - 3, px + 3, py + 3, fill=line_color, outline="")

        if points:
            last_x, last_y = points[-1]
            canvas.create_oval(last_x - 4, last_y - 4, last_x + 4, last_y + 4, fill=line_color, outline="")
            canvas.create_text(
                last_x,
                max(top + 10, last_y - 14),
                anchor="s",
                text=f"{values[-1]:,.2f}{value_suffix}",
                fill=line_color,
                font=(FONT_NAME, 8, "bold"),
            )

        canvas.create_text(left, bottom + 12, anchor="nw", text="start", fill=PALETTE["muted"], font=(FONT_NAME, 8))
        canvas.create_text(right, bottom + 12, anchor="ne", text="end", fill=PALETTE["muted"], font=(FONT_NAME, 8))

    def _draw_optimization_scatter_chart(self, canvas: tk.Canvas, rows: list[dict], selected_index: int | None) -> None:
        canvas.delete("all")
        width = max(canvas.winfo_width(), 120)
        height = max(canvas.winfo_height(), 120)
        canvas.create_rectangle(0, 0, width, height, fill="#0d131a", outline="")
        canvas.create_text(14, 12, anchor="nw", text="Ret% × MaxDD% Scatter", fill=PALETTE["text"], font=(FONT_NAME, 11, "bold"))

        if not rows:
            self._draw_empty_canvas(canvas, "Ret% × MaxDD% Scatter", "最適化結果をまだ描画できません。")
            return

        subset = rows[: min(len(rows), 180)]
        x_vals = [float(item.get("metrics", {}).get("max_drawdown_pct", 0.0) or 0.0) for item in subset]
        y_vals = [float(item.get("metrics", {}).get("total_return_pct", 0.0) or 0.0) for item in subset]
        if not x_vals or not y_vals:
            self._draw_empty_canvas(canvas, "Ret% × MaxDD% Scatter", "散布図に使える指標がありません。")
            return

        x_min, x_max = min(x_vals), max(x_vals)
        y_min, y_max = min(y_vals), max(y_vals)
        if abs(x_max - x_min) < 1e-9:
            x_min -= 1.0
            x_max += 1.0
        else:
            x_pad = (x_max - x_min) * 0.08
            x_min -= x_pad
            x_max += x_pad
        if abs(y_max - y_min) < 1e-9:
            y_min -= 1.0
            y_max += 1.0
        else:
            y_pad = (y_max - y_min) * 0.08
            y_min -= y_pad
            y_max += y_pad

        left = 56
        top = 34
        right = width - 16
        bottom = height - 30
        plot_w = max(right - left, 10)
        plot_h = max(bottom - top, 10)

        canvas.create_rectangle(left, top, right, bottom, outline=PALETTE["border"], width=1)
        for ratio in (0.0, 0.5, 1.0):
            y = bottom - (plot_h * ratio)
            canvas.create_line(left, y, right, y, fill=PALETTE["border"], dash=(2, 3))
            y_value = y_min + ((y_max - y_min) * ratio)
            canvas.create_text(left - 8, y, anchor="e", text=f"{y_value:,.1f}%", fill=PALETTE["muted"], font=(FONT_NAME, 8))
            x = left + (plot_w * ratio)
            canvas.create_line(x, top, x, bottom, fill=PALETTE["border"], dash=(2, 3))
            x_value = x_min + ((x_max - x_min) * ratio)
            canvas.create_text(x, bottom + 12, anchor="n", text=f"{x_value:,.1f}%", fill=PALETTE["muted"], font=(FONT_NAME, 8))

        canvas.create_text((left + right) / 2, height - 8, anchor="s", text="Max Drawdown (%)", fill=PALETTE["muted"], font=(FONT_NAME, 8))
        canvas.create_text(14, (top + bottom) / 2, anchor="w", text="Ret%", fill=PALETTE["muted"], font=(FONT_NAME, 8))

        for index, item in enumerate(subset):
            dd = float(item.get("metrics", {}).get("max_drawdown_pct", 0.0) or 0.0)
            ret = float(item.get("metrics", {}).get("total_return_pct", 0.0) or 0.0)
            x = left + ((dd - x_min) / (x_max - x_min)) * plot_w
            y = bottom - ((ret - y_min) / (y_max - y_min)) * plot_h
            is_selected = selected_index is not None and index == selected_index
            radius = 5 if is_selected else 3
            color = PALETTE["accent"] if not is_selected else PALETTE["success"]
            canvas.create_oval(x - radius, y - radius, x + radius, y + radius, fill=color, outline="")
            if is_selected:
                canvas.create_text(
                    x + 8,
                    y - 8,
                    anchor="sw",
                    text=f"rank {index + 1}",
                    fill=PALETTE["success"],
                    font=(FONT_NAME, 8, "bold"),
                )

    def _entry_marker_style(self, direction: str) -> dict[str, str]:
        direction_lower = str(direction or "").strip().lower()
        if direction_lower in {"-1", "short", "sell"} or "short" in direction_lower:
            return {"kind": "triangle_down", "color": PALETTE["warning"], "text": "S", "legend": "Short Entry"}
        return {"kind": "triangle_up", "color": PALETTE["success"], "text": "L", "legend": "Long Entry"}

    def _exit_marker_style(self, exit_reason: str, pnl_pct: float) -> dict[str, str]:
        reason = str(exit_reason or "").strip()
        reason_lower = reason.lower()
        reason_tokens = {token for token in re.split(r"[^a-z0-9]+", reason_lower) if token}

        if "期間終了" in reason or "満期終了" in reason or "period end" in reason_lower or "session end" in reason_lower:
            return {"kind": "square", "color": PALETTE["muted"], "text": "END", "legend": "Period End"}
        if (
            "ロスカット" in reason
            or "DD停止" in reason
            or "強制" in reason
            or "drawdown" in reason_lower
            or "dd stop" in reason_lower
            or "forced" in reason_lower
            or "liquidation" in reason_lower
        ):
            return {"kind": "star", "color": PALETTE["danger"], "text": "CUT", "legend": "Forced Exit"}
        if (
            "損切" in reason
            or "stop loss" in reason_lower
            or "loss cut" in reason_lower
            or "stop_loss" in reason_lower
            or "sl" in reason_tokens
        ):
            return {"kind": "circle", "color": PALETTE["danger"], "text": "SL", "legend": "Stop Loss"}
        if (
            "利確" in reason
            or "take profit" in reason_lower
            or "profit target" in reason_lower
            or "take_profit" in reason_lower
            or "tp" in reason_tokens
        ):
            return {"kind": "diamond", "color": PALETTE["success"], "text": "TP", "legend": "Take Profit"}
        if "シグナル" in reason or "signal" in reason_lower:
            return {"kind": "square", "color": PALETTE["accent_soft"], "text": "SIG", "legend": "Signal Exit"}
        return {
            "kind": "circle",
            "color": PALETTE["success"] if float(pnl_pct or 0.0) > 0 else PALETTE["danger"],
            "text": "OUT",
            "legend": "Exit",
        }

    def _build_trade_markers(self) -> list[dict[str, object]]:
        markers: list[dict[str, object]] = []
        trades = list(self.last_trades or [])
        if not trades:
            return markers

        max_markers = 140
        step = max(1, len(trades) // max_markers)
        sampled = trades[::step]

        for trade in sampled:
            direction = str(trade.get("direction", "") or "").lower()
            pnl_pct = float(trade.get("pnl_pct", 0.0) or 0.0)
            exit_reason = str(trade.get("exit_reason", "") or "")

            entry_time = trade.get("entry_time")
            entry_price = trade.get("entry_price")
            if entry_time not in (None, "") and entry_price not in (None, ""):
                entry_style = self._entry_marker_style(direction)
                markers.append(
                    {
                        "time": entry_time,
                        "value": float(entry_price),
                        "kind": entry_style["kind"],
                        "color": entry_style["color"],
                        "text": entry_style["text"],
                        "legend": entry_style["legend"],
                    }
                )

            exit_time = trade.get("exit_time")
            exit_price = trade.get("exit_price")
            if exit_time not in (None, "") and exit_price not in (None, ""):
                exit_style = self._exit_marker_style(exit_reason, pnl_pct)
                markers.append(
                    {
                        "time": exit_time,
                        "value": float(exit_price),
                        "kind": exit_style["kind"],
                        "color": exit_style["color"],
                        "text": exit_style["text"],
                        "legend": exit_style["legend"],
                    }
                )

        return markers

    def _render_backtest_charts(self) -> None:
        if not hasattr(self, "equity_canvas") or not hasattr(self, "drawdown_canvas"):
            return

        if self.last_equity_df.empty:
            self._draw_empty_canvas(self.equity_canvas, "資産曲線", "バックテスト後に equity を表示します。")
            self._draw_empty_canvas(self.drawdown_canvas, "ドローダウン", "バックテスト後に drawdown を表示します。")
            if hasattr(self, "price_canvas"):
                self._draw_empty_canvas(self.price_canvas, "価格 + 売買ポイント", "バックテスト後に close と売買ポイントを表示します。")
            if hasattr(self, "compare_canvas"):
                self._draw_empty_canvas(self.compare_canvas, "Bot vs ガチホ", "バックテスト後に比較曲線を表示します。")
            return

        baseline = 0.0
        if self.last_backtest_metrics is not None:
            baseline = float(self.last_backtest_metrics.get("initial_capital", 0.0) or 0.0)

        self._draw_line_chart(
            self.equity_canvas,
            self.last_equity_df,
            value_col="equity",
            title="資産曲線",
            line_color=PALETTE["accent"],
            baseline_value=baseline,
        )
        self._draw_line_chart(
            self.drawdown_canvas,
            self.last_drawdown_df,
            value_col="drawdown_pct",
            title="ドローダウン",
            line_color=PALETTE["danger"],
            baseline_value=0.0,
            value_suffix="%",
        )

        if hasattr(self, "price_canvas"):
            if self.last_price_df.empty:
                self._draw_empty_canvas(self.price_canvas, "価格 + 売買ポイント", "価格データがありません。")
            else:
                self._draw_multi_series_chart(
                    self.price_canvas,
                    [
                        {
                            "label": "Close",
                            "df": self.last_price_df,
                            "value_col": "close",
                            "color": PALETTE["price"],
                        }
                    ],
                    title="価格 + 売買ポイント",
                    annotations=self._build_trade_markers(),
                )

        if hasattr(self, "compare_canvas"):
            if self.last_hodl_df.empty:
                self._draw_empty_canvas(self.compare_canvas, "Bot vs ガチホ", "ガチホ比較に使える価格データがありません。")
            else:
                self._draw_multi_series_chart(
                    self.compare_canvas,
                    [
                        {
                            "label": "Bot",
                            "df": self.last_equity_df,
                            "value_col": "equity",
                            "color": PALETTE["accent"],
                        },
                        {
                            "label": "HODL",
                            "df": self.last_hodl_df,
                            "value_col": "equity",
                            "color": PALETTE["hodl"],
                        },
                    ],
                    title="Bot vs ガチホ",
                    baseline_value=baseline,
                )

    def _render_optimization_scatter(self) -> None:
        if not hasattr(self, "opt_scatter_canvas"):
            return
        self._draw_optimization_scatter_chart(
            self.opt_scatter_canvas,
            self.optimization_rows,
            self._selected_optimization_index(),
        )

    def _clean_path_text(self, raw: str) -> str:
        return str(raw or "").strip().strip('"').strip("'")

    def _choose_algo_file(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="アルゴファイルを選択",
            filetypes=[("Python", "*.py"), ("All", "*.*")],
        )
        if not path:
            return
        self.algo_var.set(path)
        self._load_algo_from_path(path)

    def _choose_csv_file(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="OHLCV CSVを選択",
            filetypes=[("CSV", "*.csv"), ("All", "*.*")],
        )
        if not path:
            return
        self.csv_var.set(path)
        self._load_csv_from_path(path)

    def _choose_btc_csv_file(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="条件に使う BTC の OHLCV CSV を選択",
            filetypes=[("CSV", "*.csv"), ("All", "*.*")],
        )
        if not path:
            return
        self.btc_csv_var.set(path)
        self._load_btc_csv_from_path(path)

    def _load_btc_csv_from_entry(self) -> None:
        self._load_btc_csv_from_path(self.btc_csv_var.get())

    def _load_btc_csv_from_path(self, raw_path: str) -> None:
        path_text = self._clean_path_text(raw_path)
        if not path_text:
            self._clear_btc_csv()
            return
        path = Path(path_text)
        if not path.exists() or not path.is_file():
            messagebox.showerror("BTC CSV読込失敗", f"ファイルが見つかりません:\n{path}", parent=self)
            return
        try:
            load_ohlcv_csv(path)
        except Exception as exc:
            messagebox.showerror("BTC CSV読込失敗", str(exc), parent=self)
            return
        self.btc_csv_path = path
        self.btc_csv_var.set(str(path))
        if self.csv_path is not None:
            self._load_csv_from_path(str(self.csv_path))
        else:
            self._set_status(f"BTC CSVを読み込みました: {path.name}（売買する銘柄の CSV も読み込んでください）")

    def _clear_btc_csv(self) -> None:
        self.btc_csv_path = None
        self.btc_csv_var.set("")
        if self.csv_path is not None:
            self._load_csv_from_path(str(self.csv_path))

    def _algo_needs_btc(self) -> bool:
        code = self.algo_code or ""
        mode = re.search(r"^REQUIRED_DATA_MODE\s*=\s*[\"']dual_csv[\"']", code, re.M)
        cols = re.search(r"^REQUIRED_COLUMNS\s*=\s*\[[^\]]*[\"']btc_close[\"']", code, re.M)
        return bool(mode or cols)

    def _open_download_dialog(self) -> None:
        initial_dir = self.csv_path.parent if self.csv_path is not None else None

        def _on_saved(path: Path) -> None:
            self.csv_var.set(str(path))
            self._load_csv_from_path(str(path))

        DataDownloadDialog(self, on_saved=_on_saved, initial_dir=initial_dir)

    def _load_algo_from_entry(self) -> None:
        self._load_algo_from_path(self.algo_var.get())

    def _load_csv_from_entry(self) -> None:
        self._load_csv_from_path(self.csv_var.get())

    def _load_algo_from_path(self, raw_path: str) -> None:
        path_text = self._clean_path_text(raw_path)
        if not path_text:
            messagebox.showinfo("アルゴ未指定", "アルゴ .py のパスを入力するか、選択してください。", parent=self)
            return

        path = Path(path_text)
        if not path.exists() or not path.is_file():
            messagebox.showerror("アルゴ読込失敗", f"ファイルが見つかりません:\n{path}", parent=self)
            return

        try:
            code = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            code = path.read_text(encoding="cp932")
        except Exception as exc:
            messagebox.showerror("アルゴ読込失敗", str(exc), parent=self)
            return

        try:
            param_defs = parse_params_from_code(code)
        except Exception as exc:
            messagebox.showerror("PARAM解析失敗", str(exc), parent=self)
            return

        self.algo_path = path
        self.algo_code = code
        self.param_defs = param_defs
        self.algo_var.set(str(path))
        self._rebuild_param_controls()
        lev_note = self._apply_leverage_recommendation(code)
        self._update_badges()
        self._set_status(f"アルゴ読込完了: {path.name} / PARAM {len(param_defs)}件{lev_note}")

    def _apply_leverage_recommendation(self, code: str) -> str:
        """アルゴが algo_info で先物を勧めていれば、読み込んだときだけマージン・倍率を合わせる。
        そのあと手で変えた値は、次にアルゴを読み込むまで残る。"""
        mode = re.search(r"[\"']recommended_backtest_mode[\"']\s*:\s*[\"']([a-z_]+)", code)
        if not mode or mode.group(1).lower() != "leveraged":
            self.lev_mode_var.set(LEV_SPOT)
            return ""
        margin = re.search(r"[\"']recommended_margin_mode[\"']\s*:\s*[\"']([a-z]+)", code)
        self.lev_mode_var.set("先物：クロスマージン" if margin and margin.group(1).lower() == "cross" else "先物：分離マージン")
        lev = re.search(r"[\"']recommended_leverage[\"']\s*:\s*([0-9.]+)", code)
        if lev:
            try:
                value = float(lev.group(1))
                if value >= 1.0:
                    self.leverage_var.set(f"{value:g}")
            except ValueError:
                pass
        return f" / アルゴの推奨で {self.lev_mode_var.get()}・{self.leverage_var.get()}倍にしました"

    def _load_csv_from_path(self, raw_path: str) -> None:
        path_text = self._clean_path_text(raw_path)
        if not path_text:
            messagebox.showinfo("CSV未指定", "OHLCV CSV のパスを入力するか、選択してください。", parent=self)
            return

        path = Path(path_text)
        if not path.exists() or not path.is_file():
            messagebox.showerror("CSV読込失敗", f"ファイルが見つかりません:\n{path}", parent=self)
            return

        try:
            if self.btc_csv_path is not None:
                # 売買する銘柄が open〜volume、BTC が btc_open〜btc_volume。時刻が両方にある足だけ残る
                df_data = load_dual_csv_data(str(path), str(self.btc_csv_path))
            else:
                df_data = load_ohlcv_csv(path)
        except Exception as exc:
            messagebox.showerror("CSV読込失敗", str(exc), parent=self)
            return

        self.csv_path = path
        self.df_data = df_data
        self.csv_var.set(str(path))
        bar_minutes = estimate_bar_minutes(df_data)
        start = str(df_data.index.min())
        end = str(df_data.index.max())
        btc_note = f" / BTC条件: {self.btc_csv_path.name}" if self.btc_csv_path is not None else ""
        self.data_info_var.set(f"{len(df_data):,} bars / {bar_minutes}分足 / {start} -> {end}{btc_note}")
        self._update_badges()
        self._set_status(f"CSV読込完了: {path.name}")

    def _update_badges(self) -> None:
        algo_ready = self.algo_path is not None and bool(self.algo_code.strip())
        csv_ready = self.csv_path is not None and self.df_data is not None and not self.df_data.empty
        algo_text = f"アルゴOK: {self.algo_path.name}" if algo_ready else "アルゴ未読込"
        csv_text = f"CSV OK: {self.csv_path.name}" if csv_ready else "CSV未読込"
        if csv_ready and self.btc_csv_path is not None:
            csv_text += " + BTC"
        param_text = f"PARAM {len(self.param_defs)}件"

        self.algo_badge.configure(
            text=algo_text,
            bg=PALETTE["success"] if algo_ready else PALETTE["danger"],
            fg=PALETTE["text"],
        )
        self.csv_badge.configure(
            text=csv_text,
            bg=PALETTE["success"] if csv_ready else PALETTE["danger"],
            fg=PALETTE["text"],
        )
        self.param_badge.configure(
            text=param_text,
            bg=PALETTE["accent"] if self.param_defs else PALETTE["panel_soft"],
            fg="#07121a" if self.param_defs else PALETTE["text"],
        )

    def _rebuild_param_controls(self) -> None:
        for child in self.param_frame.winfo_children():
            child.destroy()
        for child in self.opt_frame.winfo_children():
            child.destroy()

        self.param_value_vars.clear()
        self.opt_enabled_vars.clear()
        self.opt_min_vars.clear()
        self.opt_max_vars.clear()
        self.opt_step_vars.clear()

        if not self.param_defs:
            tk.Label(
                self.param_frame,
                text="# PARAM が見つかりませんでした。",
                bg=PALETTE["panel_alt"],
                fg=PALETTE["muted"],
                font=(FONT_NAME, 10),
            ).pack(anchor="w")
            tk.Label(
                self.opt_frame,
                text="最適化対象PARAMはありません。",
                bg=PALETTE["panel_alt"],
                fg=PALETTE["muted"],
                font=(FONT_NAME, 10),
            ).pack(anchor="w")
            self._update_badges()
            return

        header = tk.Frame(self.opt_frame, bg=PALETTE["panel_alt"])
        header.pack(fill="x", pady=(0, 6))
        for index, text in enumerate(["使用", "PARAM", "min", "max", "step / memo"]):
            tk.Label(
                header,
                text=text,
                bg=PALETTE["panel_alt"],
                fg=PALETTE["muted"],
                font=(FONT_NAME, 9, "bold"),
            ).grid(row=0, column=index, sticky="w", padx=6)

        for spec in self.param_defs:
            name = str(spec.get("name", ""))
            label = str(spec.get("label", name))
            default = spec.get("default")
            ptype = str(spec.get("type", "float"))

            row = tk.Frame(
                self.param_frame,
                bg=PALETTE["panel_alt"],
                highlightbackground=PALETTE["border"],
                highlightthickness=1,
            )
            row.pack(fill="x", pady=4)

            meta = tk.Frame(row, bg=PALETTE["panel_alt"])
            meta.pack(side="left", fill="x", expand=True, padx=12, pady=10)
            tk.Label(
                meta,
                text=label,
                bg=PALETTE["panel_alt"],
                fg=PALETTE["text"],
                font=(FONT_NAME, 10, "bold"),
                anchor="w",
            ).pack(anchor="w")
            detail_parts = [f"name={name}", f"type={ptype}", f"default={default}"]
            if ptype in {"int", "float"}:
                detail_parts.append(f"range={spec.get('min', default)} .. {spec.get('max', default)}")
                detail_parts.append(f"step={spec.get('step', 1)}")
            elif ptype == "options":
                detail_parts.append("options=" + ", ".join(str(v) for v in (spec.get("options", []) or [])))
            tk.Label(
                meta,
                text=" / ".join(detail_parts),
                bg=PALETTE["panel_alt"],
                fg=PALETTE["muted"],
                font=(FONT_NAME, 8),
                anchor="w",
                justify="left",
                wraplength=460,
            ).pack(anchor="w", pady=(3, 0))

            editor = tk.Frame(row, bg=PALETTE["panel_alt"])
            editor.pack(side="right", padx=12, pady=10)
            if ptype == "bool":
                var = tk.BooleanVar(value=bool(default))
                ttk.Checkbutton(editor, variable=var).pack()
            elif ptype == "options":
                var = tk.StringVar(value=str(default))
                options = list(spec.get("options", []) or [])
                ttk.Combobox(editor, textvariable=var, values=options, state="readonly", width=24).pack()
            else:
                var = tk.StringVar(value=str(default))
                entry = ttk.Entry(editor, textvariable=var, width=24)
                entry.pack()
                entry.bind("<Control-a>", self._select_all_entry)
            self.param_value_vars[name] = var

            opt_row = tk.Frame(
                self.opt_frame,
                bg=PALETTE["panel_alt"],
                highlightbackground=PALETTE["border"],
                highlightthickness=1,
            )
            opt_row.pack(fill="x", pady=3)
            enabled_var = tk.BooleanVar(value=False)
            self.opt_enabled_vars[name] = enabled_var
            ttk.Checkbutton(opt_row, variable=enabled_var).grid(row=0, column=0, padx=6, pady=8)
            tk.Label(
                opt_row,
                text=label,
                bg=PALETTE["panel_alt"],
                fg=PALETTE["text"],
                font=(FONT_NAME, 9, "bold"),
                width=18,
                anchor="w",
            ).grid(row=0, column=1, sticky="w", padx=6)

            if ptype in {"int", "float"}:
                min_var = tk.StringVar(value=str(spec.get("min", default)))
                max_var = tk.StringVar(value=str(spec.get("max", default)))
                step_var = tk.StringVar(value=str(spec.get("step", 1)))
                self.opt_min_vars[name] = min_var
                self.opt_max_vars[name] = max_var
                self.opt_step_vars[name] = step_var
                for col_index, var in enumerate([min_var, max_var, step_var], start=2):
                    entry = ttk.Entry(opt_row, textvariable=var, width=12)
                    entry.grid(row=0, column=col_index, padx=6, pady=8)
                    entry.bind("<Control-a>", self._select_all_entry)
            else:
                tk.Label(opt_row, text="-", bg=PALETTE["panel_alt"], fg=PALETTE["muted"], width=12).grid(row=0, column=2, padx=6, pady=8)
                tk.Label(opt_row, text="-", bg=PALETTE["panel_alt"], fg=PALETTE["muted"], width=12).grid(row=0, column=3, padx=6, pady=8)
                note = "all values" if ptype == "options" else "false / true"
                tk.Label(opt_row, text=note, bg=PALETTE["panel_alt"], fg=PALETTE["muted"], width=14).grid(row=0, column=4, padx=6, pady=8)

        self._update_badges()

    def _collect_param_values(self) -> dict[str, object]:
        params: dict[str, object] = {}
        for spec in self.param_defs:
            name = str(spec.get("name", ""))
            ptype = str(spec.get("type", "float"))
            var = self.param_value_vars.get(name)
            if var is None:
                continue
            raw = var.get() if hasattr(var, "get") else var
            if ptype == "bool":
                params[name] = bool(raw)
            elif ptype == "int":
                params[name] = int(float(raw))
            elif ptype == "float":
                params[name] = float(raw)
            elif ptype == "options":
                params[name] = str(raw)
            else:
                params[name] = raw
        return params

    def _collect_backtest_settings(self) -> dict[str, object]:
        return {
            "initial_capital": float(self.initial_capital_var.get()),
            "position_size_pct": float(self.position_size_var.get()),
            "tp_pct": float(self.tp_pct_var.get()),
            "sl_pct": float(self.sl_pct_var.get()),
            "fee_rate": float(self.fee_rate_var.get()),
            "maker_fee_rate": (max(0.0, float(self.maker_fee_var.get())) if str(self.maker_fee_var.get()).strip() else None),
            "slippage_pct": max(0.0, float(self.slippage_var.get() or "0")),
            "exit_mode": str(self.exit_mode_var.get() or "TP/SL（利確・損切り）"),
            "allow_short": bool(self.allow_short_var.get()),
            "lev_mode": str(self.lev_mode_var.get() or LEV_SPOT),
            "leverage": max(1.0, float(self.leverage_var.get() or "1")),
            "funding_rate": float(self.funding_rate_var.get() or "0"),
        }

    def _validate_engine_ready(self) -> bool:
        if not self.algo_code.strip():
            messagebox.showwarning("未読込", "アルゴファイルを先に読み込んでください。", parent=self)
            return False
        if self.df_data is None or self.df_data.empty:
            messagebox.showwarning("未読込", "CSVを先に読み込んでください。", parent=self)
            return False
        if self._algo_needs_btc() and "btc_close" not in self.df_data.columns:
            messagebox.showwarning(
                "BTCのCSVが必要",
                "このアルゴは BTC の値動きを条件に使います。\n"
                "「BTC（条件用）」に、上のCSVと同じ足の長さの BTC の OHLCV CSV を読み込んでください。",
                parent=self,
            )
            return False
        return True

    def _run_backtest(self) -> None:
        if not self._validate_engine_ready():
            return

        try:
            params = self._collect_param_values()
            settings = self._collect_backtest_settings()
        except Exception as exc:
            messagebox.showerror("入力エラー", str(exc), parent=self)
            return

        self._set_status("バックテスト実行中...")
        self.update_idletasks()

        try:
            if settings["lev_mode"] != LEV_SPOT:
                # 先物（分離・クロス）：建玉の倍率・ロスカット・資金調達料を入れて回す
                bundle = _run_single_with_result(
                    algo_code=self.algo_code,
                    df=self.df_data,
                    params=params,
                    tp_pct=float(settings["tp_pct"]),
                    sl_pct=float(settings["sl_pct"]),
                    exit_mode=str(settings["exit_mode"]),
                    allow_short=bool(settings["allow_short"]),
                    fee_rate=float(settings["fee_rate"]),
                    slippage_pct=float(settings["slippage_pct"]),
                    maker_fee_rate=settings["maker_fee_rate"],
                    initial_capital=float(settings["initial_capital"]),
                    position_size_pct=float(settings["position_size_pct"]),
                    lev_mode=str(settings["lev_mode"]),
                    leverage=float(settings["leverage"]),
                    funding_rate=float(settings["funding_rate"]),
                    bar_minutes=estimate_bar_minutes(self.df_data),
                    backtest_mode="通常（単一資産）",
                )
                if not bundle or not bundle.get("result"):
                    # 中で起きたエラーは握りつぶされて空になるので、合図の計算だけ回し直して本当の理由を出す
                    execute_algo(self.algo_code, self.df_data.copy(), params)
                    raise ValueError("レバレッジのバックテストの結果が空でした。")
                result = dict(bundle["result"])
                metrics = dict(bundle.get("metrics") or {})
                metrics.setdefault("initial_capital", float(settings["initial_capital"]))
            else:
                signals = execute_algo(self.algo_code, self.df_data.copy(), params)
                result = run_backtest(
                    self.df_data,
                    signals,
                    initial_capital=float(settings["initial_capital"]),
                    position_size_pct=float(settings["position_size_pct"]),
                    tp_pct=float(settings["tp_pct"]),
                    sl_pct=float(settings["sl_pct"]),
                    exit_mode="tp_sl" if "TP/SL" in str(settings["exit_mode"]) else "signal",
                    allow_short=bool(settings["allow_short"]),
                    fee_rate=float(settings["fee_rate"]),
                    slippage_pct=float(settings["slippage_pct"]),
                    maker_fee_rate=settings["maker_fee_rate"],
                    algo_params=params,
                )
                metrics = build_backtest_metrics(result, float(settings["initial_capital"]))
        except Exception as exc:
            messagebox.showerror("バックテスト失敗", str(exc), parent=self)
            self._set_status("バックテスト失敗")
            return

        self._render_backtest_result(result, metrics, params, settings)
        self._set_status("バックテスト完了")

    def _render_backtest_result(self, result: dict, metrics: dict, params: dict, settings: dict) -> None:
        stats = dict(result.get("stats", {}) or {})
        trades = list(result.get("trades", []) or [])

        self.last_backtest_result = dict(result)
        self.last_backtest_metrics = dict(metrics)
        self.last_backtest_settings = dict(settings)
        self.last_trades = list(trades)
        self.last_equity_df = coerce_equity_df(result)
        self.last_drawdown_df = build_drawdown_df(self.last_equity_df)
        self.last_price_df = build_price_df(self.df_data)
        self.last_hodl_df = build_hodl_df(self.last_price_df, float(metrics.get("initial_capital", 0.0) or 0.0))

        for _, key, fmt in SUMMARY_METRICS:
            self.backtest_metric_vars[key].set(format_metric(metrics.get(key, 0.0), fmt))

        self.backtest_meta_vars["trades"].set(f"{int(metrics.get('total_trades', 0) or 0)} trades")
        self.backtest_meta_vars["capital"].set(format_metric(metrics.get("final_capital", 0.0), "money"))
        if not self.last_equity_df.empty:
            start_eq = float(self.last_equity_df["equity"].iloc[0])
            end_eq = float(self.last_equity_df["equity"].iloc[-1])
            peak_eq = float(self.last_equity_df["equity"].max())
            self.equity_chart_var.set(
                f"start ${start_eq:,.2f} / end ${end_eq:,.2f} / peak ${peak_eq:,.2f}"
            )
        else:
            self.equity_chart_var.set("equity データがありません。")
        if not self.last_drawdown_df.empty:
            worst_dd = float(self.last_drawdown_df["drawdown_pct"].min())
            self.drawdown_chart_var.set(f"worst drawdown {worst_dd:.2f}%")
        else:
            self.drawdown_chart_var.set("drawdown データがありません。")
        if not self.last_price_df.empty:
            self.price_chart_var.set(
                f"close points {len(self.last_price_df):,} / trades {len(self.last_trades):,}"
            )
        else:
            self.price_chart_var.set("価格データがありません。")
        if not self.last_hodl_df.empty:
            hodl_final = float(self.last_hodl_df["equity"].iloc[-1])
            bot_final = float(metrics.get("final_capital", 0.0) or 0.0)
            diff = bot_final - hodl_final
            self.compare_chart_var.set(
                f"bot ${bot_final:,.2f} / hodl ${hodl_final:,.2f} / diff ${diff:+,.2f}"
            )
        else:
            self.compare_chart_var.set("ガチホ比較データがありません。")

        summary_lines = [
            "バックテスト結果",
            "================",
            f"アルゴ: {self.algo_path.name if self.algo_path else 'unknown'}",
            f"CSV: {self.csv_path.name if self.csv_path else 'unknown'}",
            f"総リターン: {format_metric(metrics.get('total_return_pct', 0.0), 'percent')}",
            f"シャープ: {format_metric(metrics.get('sharpe', 0.0), 'float4')}",
            f"口座最大DD: {format_metric(metrics.get('max_drawdown_pct', 0.0), 'drawdown_percent')}",
            f"勝率: {format_metric(metrics.get('win_rate', 0.0), 'percent')}",
            f"PF: {format_metric(metrics.get('profit_factor', 0.0), 'float4')}",
            f"期待値: {format_metric(metrics.get('expected_value', 0.0), 'float4')}",
            f"取引数: {int(metrics.get('total_trades', 0) or 0)}",
            f"初期資産: {format_metric(metrics.get('initial_capital', 0.0), 'money')}",
            f"最終資産: {format_metric(metrics.get('final_capital', 0.0), 'money')}",
            "",
            "設定",
            f"- 初期資産: {settings['initial_capital']}",
            f"- 建玉比率(%): {settings['position_size_pct']}",
            f"- TP / SL: {settings['tp_pct']} / {settings['sl_pct']}",
            f"- 決済モード: {settings['exit_mode']}",
            f"- ショート許可: {settings['allow_short']}",
            f"- 手数料率: {settings['fee_rate']}",
            "",
            "PARAM",
            json.dumps(params, ensure_ascii=False, indent=2),
        ]
        if stats:
            summary_lines.extend(["", "stats keys", ", ".join(sorted(stats.keys())[:40])])
        self._fill_text(self.backtest_summary, "\n".join(summary_lines))

        for item in self.trades_tree.get_children():
            self.trades_tree.delete(item)

        for trade in trades[-200:]:
            time_value = trade.get("exit_time") or trade.get("entry_time") or ""
            side = trade.get("side") or trade.get("direction") or ""
            price = trade.get("exit_price") or trade.get("entry_price") or ""
            pnl = trade.get("pnl_pct") or 0.0
            price_text = f"{float(price):,.4f}" if price not in ("", None) else ""
            pnl_text = f"{float(pnl):+.2f}%"
            self.trades_tree.insert("", "end", values=(str(time_value), str(side), price_text, pnl_text))
        self._render_backtest_charts()

    def _build_search_space(self, current_params: dict[str, object]) -> tuple[dict[str, list[object]], int]:
        search_space: dict[str, list[object]] = {}
        total = 1

        for spec in self.param_defs:
            name = str(spec.get("name", ""))
            ptype = str(spec.get("type", "float"))
            current = current_params.get(name)
            optimize = bool(self.opt_enabled_vars.get(name).get()) if name in self.opt_enabled_vars else False

            if not optimize:
                values = [current]
            elif ptype == "bool":
                values = [False, True]
            elif ptype == "options":
                values = [str(v) for v in (spec.get("options", []) or [])]
            elif ptype == "int":
                values = numeric_grid_values(
                    float(self.opt_min_vars[name].get()),
                    float(self.opt_max_vars[name].get()),
                    float(self.opt_step_vars[name].get()),
                    is_int=True,
                )
            else:
                values = numeric_grid_values(
                    float(self.opt_min_vars[name].get()),
                    float(self.opt_max_vars[name].get()),
                    float(self.opt_step_vars[name].get()),
                    is_int=False,
                )

            if not values:
                values = [current]

            search_space[name] = values
            total *= max(1, len(values))

        return search_space, total

    def _run_optimization(self) -> None:
        if not self._validate_engine_ready():
            return

        try:
            current_params = self._collect_param_values()
            settings = self._collect_backtest_settings()
            search_space, total_combos = self._build_search_space(current_params)
        except Exception as exc:
            messagebox.showerror("最適化設定エラー", str(exc), parent=self)
            return

        method = self.opt_method_var.get().strip()
        target_label = self.opt_target_var.get().strip() or "総リターン (%)"
        target_key = METRIC_OPTIONS.get(target_label, "total_return_pct")
        grid_limit = max(1, int(float(self.opt_grid_limit_var.get() or 500)))
        random_trials = max(1, int(float(self.opt_random_trials_var.get() or 100)))
        workers = max(1, int(float(self.opt_workers_var.get() or 4)))

        if method == "grid" and total_combos > grid_limit:
            messagebox.showwarning(
                "組み合わせ超過",
                f"Grid の組み合わせ数が {total_combos:,} 件です。上限 {grid_limit:,} 件を超えるので、"
                " 条件を絞るか random を使ってください。",
                parent=self,
            )
            return

        self.opt_summary_vars["count"].set("実行中...")
        self.opt_summary_vars["target"].set(target_label)
        self.opt_summary_vars["best"].set("計算中")
        self._set_status(f"最適化実行中... method={method} / target={target_label}")
        self.update_idletasks()

        names = list(search_space.keys())
        if method == "grid":
            combos = [dict(zip(names, values)) for values in itertools.product(*(search_space[name] for name in names))]
        else:
            combos = []
            for _ in range(random_trials):
                row = {name: random.choice(search_space[name]) for name in names}
                combos.append(row)

        rows: list[dict] = []
        bar_minutes = estimate_bar_minutes(self.df_data)

        def _evaluate(one_params: dict[str, object]) -> dict | None:
            return _run_single_with_result(
                algo_code=self.algo_code,
                df=self.df_data,
                params=one_params,
                tp_pct=float(settings["tp_pct"]),
                sl_pct=float(settings["sl_pct"]),
                exit_mode=str(settings["exit_mode"]),
                allow_short=bool(settings["allow_short"]),
                fee_rate=float(settings["fee_rate"]),
                slippage_pct=float(settings.get("slippage_pct") or 0.0),
                maker_fee_rate=settings.get("maker_fee_rate"),
                initial_capital=float(settings["initial_capital"]),
                position_size_pct=float(settings["position_size_pct"]),
                lev_mode=str(settings.get("lev_mode") or LEV_SPOT),
                leverage=float(settings.get("leverage") or 1.0),
                funding_rate=float(settings.get("funding_rate") or 0.0),
                bar_minutes=bar_minutes,
                backtest_mode="通常（単一資産）",
            )

        try:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_map = {executor.submit(_evaluate, combo): combo for combo in combos}
                for index, future in enumerate(as_completed(future_map), start=1):
                    combo = future_map[future]
                    payload = future.result()
                    if not payload or not payload.get("metrics"):
                        continue

                    metrics = dict(payload["metrics"])
                    rows.append(
                        {
                            "params": combo,
                            "metrics": metrics,
                            "score": score_metric(metrics, target_key),
                            "result": payload.get("result"),
                        }
                    )

                    if index % 10 == 0 or index == len(combos):
                        self.opt_summary_vars["count"].set(f"{index}/{len(combos)}")
                        self._set_status(f"最適化実行中... {index}/{len(combos)}")
                        self.update_idletasks()
        except Exception as exc:
            messagebox.showerror("最適化失敗", str(exc), parent=self)
            self.opt_summary_vars["count"].set("失敗")
            self.opt_summary_vars["best"].set("失敗")
            self._set_status("最適化失敗")
            return

        rows.sort(key=lambda item: (-1e18 if item.get("score") is None
                                    else float(item.get("score"))), reverse=True)
        self.optimization_rows = rows
        self._render_optimization_rows()

        best_score = float(rows[0]["score"]) if rows else 0.0
        self.opt_summary_vars["count"].set(f"{len(rows)}件")
        self.opt_summary_vars["best"].set(f"{best_score:.4f}" if rows else "候補なし")
        self._set_status(f"最適化完了: {len(rows)}件")

    def _render_optimization_rows(self) -> None:
        for item in self.opt_results_tree.get_children():
            self.opt_results_tree.delete(item)

        for index, row in enumerate(self.optimization_rows[:500], start=1):
            metrics = row["metrics"]
            self.opt_results_tree.insert(
                "",
                "end",
                iid=f"opt::{index}",
                values=(
                    index,
                    f"{float(row['score']):.4f}",
                    f"{float(metrics.get('total_return_pct', 0.0)):+.2f}",
                    f"{float(metrics.get('sharpe', 0.0)):.4f}",
                    f"{float(metrics.get('max_drawdown_pct', 0.0)):.2f}",
                    f"{float(metrics.get('win_rate', 0.0)):.2f}",
                    f"{float(metrics.get('profit_factor', 0.0)):.4f}",
                    int(metrics.get("total_trades", 0) or 0),
                ),
            )

        if self.optimization_rows:
            first_iid = "opt::1"
            if self.opt_results_tree.exists(first_iid):
                self.opt_results_tree.selection_set(first_iid)
                self.opt_results_tree.focus(first_iid)
            best = self.optimization_rows[0]
            best_ret = float(best.get("metrics", {}).get("total_return_pct", 0.0) or 0.0)
            best_dd = float(best.get("metrics", {}).get("max_drawdown_pct", 0.0) or 0.0)
            self.opt_scatter_var.set(f"best rank1: ret {best_ret:+.2f}% / maxDD {best_dd:.2f}%")
        else:
            self.opt_scatter_var.set("表示できる最適化候補がありません。")
        self._show_opt_result_detail()

    def _selected_optimization_index(self) -> int | None:
        selection = self.opt_results_tree.selection()
        if not selection:
            return 0 if self.optimization_rows else None

        iid = selection[0]
        try:
            index = int(iid.split("::", 1)[1]) - 1
        except Exception:
            return None
        if 0 <= index < len(self.optimization_rows):
            return index
        return None

    def _selected_optimization_row(self) -> dict | None:
        index = self._selected_optimization_index()
        if index is None:
            return None
        return self.optimization_rows[index]

    def _show_opt_result_detail(self) -> None:
        row = self._selected_optimization_row()
        if not row:
            self._fill_text(self.opt_detail, "まだ最適化結果はありません。")
            self._render_optimization_scatter()
            return

        body = {
            "score": row["score"],
            "metrics": row["metrics"],
            "params": row["params"],
        }
        self._fill_text(self.opt_detail, json.dumps(body, ensure_ascii=False, indent=2))
        selected_index = self._selected_optimization_index()
        rank_index = (selected_index + 1) if selected_index is not None else 0
        best_ret = float(row.get("metrics", {}).get("total_return_pct", 0.0) or 0.0)
        best_dd = float(row.get("metrics", {}).get("max_drawdown_pct", 0.0) or 0.0)
        self.opt_scatter_var.set(f"selected rank {rank_index}: ret {best_ret:+.2f}% / maxDD {best_dd:.2f}%")
        self._render_optimization_scatter()

    def _apply_selected_opt_result(self) -> None:
        row = self._selected_optimization_row()
        if not row:
            messagebox.showinfo("未選択", "反映する最適化結果を選んでください。", parent=self)
            return

        params = dict(row["params"])
        for spec in self.param_defs:
            name = str(spec.get("name", ""))
            if name not in params or name not in self.param_value_vars:
                continue

            var = self.param_value_vars[name]
            value = params[name]
            if isinstance(var, tk.BooleanVar):
                var.set(bool(value))
            else:
                var.set(str(value))

        self._set_status("選択結果をPARAMへ反映しました。")

    def _default_chart_slug(self) -> str:
        if self.algo_path is not None and str(self.algo_path.stem).strip():
            return str(self.algo_path.stem).strip()
        return "bot_engine"

    def _data_label(self) -> str:
        if self.csv_path is not None and str(self.csv_path.stem).strip():
            return str(self.csv_path.stem).strip()
        return "data"

    def _backtest_period_labels(self) -> tuple[str, str]:
        if self.last_price_df.empty:
            return "", ""
        return (
            str(pd.to_datetime(self.last_price_df["time"].iloc[0], errors="coerce"))[:10],
            str(pd.to_datetime(self.last_price_df["time"].iloc[-1], errors="coerce"))[:10],
        )

    def _backtest_export_stats(self) -> dict[str, float | int]:
        stats = dict((self.last_backtest_result or {}).get("stats", {}) or {})
        metrics = dict(self.last_backtest_metrics or {})
        for key in [
            "total_return_pct",
            "win_rate",
            "profit_factor",
            "max_drawdown_pct",
            "expected_value",
            "total_trades",
            "initial_capital",
            "final_capital",
        ]:
            if key in metrics:
                stats[key] = metrics[key]
        return stats

    def _default_spec_requirements_text(self) -> str:
        return "\n".join(
            [
                "- 実装したいロジックや戦略の目的",
                "- エントリー条件",
                "- エグジット条件",
                "- リスク管理や例外処理",
                "- 使いたい指標やフィルター",
            ]
        )

    def _default_spec_constraints_text(self) -> str:
        return "\n".join(
            [
                "- BOT Engine Desktop から読み込める形式にしたい",
                "- 調整したい値は `# PARAM` として扱いたい",
                "- 可読性と保守性を重視したい",
                "- 不明点は合理的に補完しつつ、重要な前提は明記してほしい",
            ]
        )

    def _reset_spec_inputs(self) -> None:
        if hasattr(self, "spec_requirements_text"):
            self._set_editable_text(self.spec_requirements_text, self._default_spec_requirements_text())
        if hasattr(self, "spec_constraints_text"):
            self._set_editable_text(self.spec_constraints_text, self._default_spec_constraints_text())
        if hasattr(self, "spec_output_text"):
            self._set_editable_text(
                self.spec_output_text,
                "「現在状態から下書き生成」を押すと、AIへ渡す仕様書の本文をここに作成します。",
            )
        self._set_status("仕様書タブの入力テンプレートを初期化しました。")

    def _spec_slug(self) -> str:
        file_name = str(self.spec_target_file_var.get() or "").strip()
        title = str(self.spec_title_var.get() or "").strip()
        base = Path(file_name).stem if file_name else title
        return self._sanitize_export_file_stem(base, fallback="ai_spec")

    def _collect_spec_param_snapshot(self) -> dict[str, object]:
        snapshot: dict[str, object] = {}
        for spec in self.param_defs:
            name = str(spec.get("name", "") or "")
            if not name:
                continue
            var = self.param_value_vars.get(name)
            if var is None:
                continue
            try:
                snapshot[name] = self._collect_param_values().get(name)
            except Exception:
                try:
                    snapshot[name] = var.get() if hasattr(var, "get") else var
                except Exception:
                    snapshot[name] = ""
        return snapshot

    def _collect_spec_backtest_settings(self) -> dict[str, object]:
        return {
            "initial_capital": str(self.initial_capital_var.get() or "").strip(),
            "position_size_pct": str(self.position_size_var.get() or "").strip(),
            "tp_pct": str(self.tp_pct_var.get() or "").strip(),
            "sl_pct": str(self.sl_pct_var.get() or "").strip(),
            "fee_rate": str(self.fee_rate_var.get() or "").strip(),
            "maker_fee_rate": str(self.maker_fee_var.get() or "").strip(),
            "slippage_pct": str(self.slippage_var.get() or "").strip(),
            "exit_mode": str(self.exit_mode_var.get() or "").strip(),
            "allow_short": bool(self.allow_short_var.get()),
            "lev_mode": str(self.lev_mode_var.get() or "").strip(),
            "leverage": str(self.leverage_var.get() or "").strip(),
            "funding_rate_pct_per_8h": str(self.funding_rate_var.get() or "").strip(),
        }

    def _build_spec_markdown(self) -> str:
        title = str(self.spec_title_var.get() or "").strip() or "AI向けBOT仕様書"
        target_file = str(self.spec_target_file_var.get() or "").strip() or "new_strategy.py"
        request_summary = str(self.spec_request_var.get() or "").strip() or "BOT Engine Desktop 互換の新規ファイルを作成したい"
        requirements = self._get_text_widget_value(self.spec_requirements_text) if hasattr(self, "spec_requirements_text") else ""
        constraints = self._get_text_widget_value(self.spec_constraints_text) if hasattr(self, "spec_constraints_text") else ""
        current_params = self._collect_spec_param_snapshot()
        current_settings = self._collect_spec_backtest_settings()
        period_from, period_to = self._backtest_period_labels()

        lines: list[str] = [
            f"# {title}",
            "",
            "以下の仕様で、AIに実装またはドラフト作成を依頼したいです。",
            "",
            "## 依頼概要",
            f"- 作成したいファイル: `{target_file}`",
            f"- 依頼要約: {request_summary}",
            f"- 想定用途: BOT Engine Desktop で扱うファイル / アルゴ仕様",
            "",
            "## 現在のコンテキスト",
            f"- 参考アルゴ: `{self.algo_path.name}`" if self.algo_path is not None else "- 参考アルゴ: 未読込",
            f"- 参考CSV: `{self.csv_path.name}`" if self.csv_path is not None else "- 参考CSV: 未読込",
        ]

        if self.df_data is not None and not self.df_data.empty:
            bar_minutes = estimate_bar_minutes(self.df_data)
            start = str(pd.to_datetime(self.df_data.index.min(), errors="coerce"))[:19]
            end = str(pd.to_datetime(self.df_data.index.max(), errors="coerce"))[:19]
            columns = ", ".join(str(col) for col in self.df_data.columns)
            lines.extend(
                [
                    f"- データ概要: {len(self.df_data):,} bars / {bar_minutes}分足 / {start} -> {end}",
                    f"- 利用カラム: {columns}",
                ]
            )
        else:
            lines.append("- データ概要: 未読込")

        lines.extend([""] + market_history_usage_lines())

        lines.extend(
            [
                "",
                "## 現在のバックテスト設定",
                f"- 初期資金: {current_settings['initial_capital']}",
                f"- 建玉比率(%): {current_settings['position_size_pct']}",
                f"- TP(%): {current_settings['tp_pct']}",
                f"- SL(%): {current_settings['sl_pct']}",
                f"- Fee Rate: {current_settings['fee_rate']}",
                f"- Exit Mode: {current_settings['exit_mode']}",
                f"- Short許可: {current_settings['allow_short']}",
            ]
        )

        lines.extend(["", "## 現在のPARAM定義"])
        if self.param_defs:
            for spec in self.param_defs:
                name = str(spec.get("name", "") or "")
                if not name:
                    continue
                label = str(spec.get("label", name) or name)
                ptype = str(spec.get("type", "float") or "float")
                current_value = current_params.get(name, spec.get("default"))
                detail_parts = [f"type={ptype}", f"current={current_value!r}", f"default={spec.get('default')!r}"]
                if ptype in {"int", "float"}:
                    detail_parts.append(f"range={spec.get('min', spec.get('default'))} .. {spec.get('max', spec.get('default'))}")
                    detail_parts.append(f"step={spec.get('step', 1)}")
                elif ptype == "options":
                    detail_parts.append("options=" + ", ".join(str(v) for v in (spec.get("options", []) or [])))
                lines.append(f"- `{name}` ({label}): " + " / ".join(detail_parts))
        else:
            lines.append("- PARAM はまだ読み込まれていません。")

        lines.extend(["", "## 現在のPARAM値(JSON)", "```json", json.dumps(current_params, ensure_ascii=False, indent=2), "```"])

        lines.extend(["", "## 直近バックテスト結果"])
        if self.last_backtest_metrics:
            for label, key, fmt in SUMMARY_METRICS:
                lines.append(f"- {label}: {format_metric(self.last_backtest_metrics.get(key, 0.0), fmt)}")
            lines.append(f"- 総トレード数: {int(self.last_backtest_metrics.get('total_trades', 0) or 0)}")
            lines.append(f"- 初期資金: {format_metric(self.last_backtest_metrics.get('initial_capital', 0.0), 'money')}")
            lines.append(f"- 最終資金: {format_metric(self.last_backtest_metrics.get('final_capital', 0.0), 'money')}")
            if period_from or period_to:
                lines.append(f"- 対象期間: {period_from or '?'} -> {period_to or '?'}")
        else:
            lines.append("- まだバックテストは実行されていません。")

        if self.optimization_rows:
            best = self.optimization_rows[0]
            best_metrics = dict(best.get("metrics", {}) or {})
            lines.extend(
                [
                    "",
                    "## 参考: 最適化ベスト結果",
                    f"- Score: {float(best.get('score', 0.0) or 0.0):.6f}",
                    f"- Return: {float(best_metrics.get('total_return_pct', 0.0) or 0.0):+.2f}%",
                    f"- 口座最大DD: {abs(float(best_metrics.get('max_drawdown_pct', 0.0) or 0.0)):.2f}%",
                    f"- WinRate: {float(best_metrics.get('win_rate', 0.0) or 0.0):+.2f}%",
                    "```json",
                    json.dumps(best.get("params", {}), ensure_ascii=False, indent=2),
                    "```",
                ]
            )

        lines.extend(["", "## 実装してほしい内容", requirements or "- ここに実装内容を追記してください。"])
        lines.extend(["", "## 制約 / 補足", constraints or "- ここに制約や補足を追記してください。"])
        lines.extend(
            [
                "",
                "## AIへの出力要件",
                f"- 最終的に `{target_file}` という想定で使える成果物を出してください。",
                "- Python ファイルを作る場合は、BOT Engine Desktop から読み込める構成を優先してください。",
                "- 調整したい値は `# PARAM` として整理してください。",
                "- 複雑なロジックには短いコメントを付けてください。",
                "- 実装上の重要な前提や補完した判断があれば、最後に短く明記してください。",
            ]
        )
        return "\n".join(lines).strip() + "\n"

    def _generate_spec_draft(self) -> None:
        try:
            spec_text = self._build_spec_markdown()
        except Exception as exc:
            messagebox.showerror("仕様書生成失敗", str(exc), parent=self)
            return
        self._set_editable_text(self.spec_output_text, spec_text)
        self._set_status("AIへ渡す仕様書の下書きを生成しました。")

    def _copy_spec_to_clipboard(self) -> None:
        text = self._get_text_widget_value(self.spec_output_text)
        if not text:
            messagebox.showinfo("空です", "コピーする仕様書本文がありません。", parent=self)
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self.update()
        self._set_status("仕様書をクリップボードへコピーしました。")

    def _save_spec_document(self, *, extension: str, filetypes: list[tuple[str, str]], title: str) -> None:
        text = self._get_text_widget_value(self.spec_output_text)
        if not text:
            messagebox.showinfo("空です", "保存する仕様書本文がありません。", parent=self)
            return

        initial_dir = str(self.chart_export_dir) if self.chart_export_dir is not None else str(Path.cwd())
        save_path = filedialog.asksaveasfilename(
            parent=self,
            title=title,
            defaultextension=extension,
            filetypes=filetypes,
            initialdir=initial_dir,
            initialfile=f"ai_spec_{self._spec_slug()}{extension}",
        )
        if not save_path:
            return

        Path(save_path).write_text(text, encoding="utf-8")
        self._set_status(f"仕様書を保存しました: {Path(save_path).name}")

    def _save_spec_markdown(self) -> None:
        self._save_spec_document(
            extension=".md",
            filetypes=[("Markdown", "*.md"), ("Text", "*.txt"), ("All", "*.*")],
            title="AI仕様書をMarkdown保存",
        )

    def _save_spec_text(self) -> None:
        self._save_spec_document(
            extension=".txt",
            filetypes=[("Text", "*.txt"), ("Markdown", "*.md"), ("All", "*.*")],
            title="AI仕様書をTXT保存",
        )

    def _choose_chart_save_path(self, default_name: str) -> str:
        if self.chart_export_dir is not None:
            export_dir = self._ensure_chart_export_dir()
            if export_dir is None:
                return ""
            return str(self._unique_path(export_dir, default_name))
        return filedialog.asksaveasfilename(
            parent=self,
            title="チャートPNGを保存",
            defaultextension=".png",
            filetypes=[("PNG", "*.png")],
            initialfile=default_name,
        )

    def _save_png_bytes(self, default_name: str, png_bytes: bytes) -> None:
        save_path = self._choose_chart_save_path(default_name)
        if not save_path:
            return
        saved_path = Path(save_path)
        saved_path.write_bytes(png_bytes)
        self._set_status(f"チャートPNGを保存しました: {saved_path.name}")
        self._maybe_open_export_dir(saved_path.parent)

    def _export_price_chart_png_bytes(self) -> bytes:
        if self.last_price_df.empty:
            raise ValueError("価格チャートを書き出す前に、バックテストを実行してください。")

        _, plt, mticker, mdates, _ = _mpl_imports()
        BG, PANEL, GRID, BORDER, TEXT1, TEXT2, TEXT3, BLUE, GREEN, RED = _make_chart_fig()

        price_df = self.last_price_df.copy()
        price_df["time"] = pd.to_datetime(price_df["time"], errors="coerce")
        price_df["close"] = pd.to_numeric(price_df["close"], errors="coerce")
        price_df = price_df.dropna(subset=["time", "close"]).reset_index(drop=True)
        if price_df.empty:
            raise ValueError("価格チャートに使える close データがありません。")

        fig, ax = plt.subplots(figsize=(16, 9), facecolor=BG)
        ax.set_facecolor(PANEL)
        for spine in ax.spines.values():
            spine.set_color(BORDER)
            spine.set_linewidth(0.6)
        ax.tick_params(colors=TEXT2, labelsize=9, length=3, width=0.5)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
        ax.xaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)

        ax.plot(
            price_df["time"],
            price_df["close"],
            color=BLUE,
            linewidth=2.1,
            zorder=3,
            solid_capstyle="round",
            label="Close",
        )

        marker_map = {
            "triangle_up": "^",
            "triangle_down": "v",
            "diamond": "D",
            "square": "s",
            "star": "*",
            "circle": "o",
        }
        markers = self._build_trade_markers()
        seen_legend: set[str] = {"Close"}
        show_text = len(markers) <= 120
        for marker in markers:
            try:
                xt = pd.Timestamp(marker.get("time"))
                yt = float(marker.get("value"))
            except Exception:
                continue
            legend = str(marker.get("legend", "") or "").strip()
            marker_name = marker_map.get(str(marker.get("kind", "circle")), "o")
            scatter_kwargs = {
                "color": str(marker.get("color", PALETTE["accent"])),
                "s": 55,
                "marker": marker_name,
                "zorder": 5,
                "linewidths": 0.0,
            }
            if legend and legend not in seen_legend:
                ax.scatter([xt], [yt], label=legend, **scatter_kwargs)
                seen_legend.add(legend)
            else:
                ax.scatter([xt], [yt], **scatter_kwargs)

            label_text = str(marker.get("text", "") or "").strip()
            if show_text and label_text:
                ax.annotate(
                    label_text,
                    xy=(xt, yt),
                    xytext=(0, 10),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                    color=str(marker.get("color", PALETTE["accent"])),
                )

        ax.legend(
            loc="upper left",
            fontsize=8.5,
            facecolor=PANEL,
            edgecolor=BORDER,
            labelcolor=TEXT1,
            framealpha=0.9,
            ncols=3,
        )
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y/%m"))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=0, ha="center")

        low = float(price_df["close"].min())
        high = float(price_df["close"].max())
        pad = (high - low) * 0.08 if abs(high - low) > 1e-9 else max(abs(high) * 0.05, 1.0)
        ax.set_ylim(low - pad, high + pad)

        period_from, period_to = self._backtest_period_labels()
        meta_parts = [self._data_label()]
        if period_from or period_to:
            meta_parts.append(f"{period_from or '?'} – {period_to or '?'}")
        fig.text(
            0.06,
            0.960,
            f"{self._default_chart_slug()} | Price + Trade Points",
            color=TEXT1,
            fontsize=14,
            fontweight="bold",
            va="center",
        )
        fig.text(0.06, 0.935, "  ·  ".join(meta_parts), color=TEXT2, fontsize=9, va="center")
        fig.add_artist(
            plt.Line2D([0.06, 0.97], [0.918, 0.918], transform=fig.transFigure, color=BORDER, linewidth=0.8)
        )
        fig.text(
            0.97,
            0.015,
            f"Generated {datetime.now(JST).strftime('%Y-%m-%d %H:%M JST')}",
            color=TEXT3,
            fontsize=7,
            ha="right",
        )
        fig.subplots_adjust(left=0.06, right=0.97, top=0.91, bottom=0.08)
        return _png_bytes_note_hd(fig, BG)

    def _save_price_chart_png(self) -> None:
        try:
            png_bytes = self._export_price_chart_png_bytes()
        except Exception as exc:
            messagebox.showerror("価格PNG保存失敗", str(exc), parent=self)
            return
        self._save_png_bytes(self._build_chart_file_name("price_points"), png_bytes)

    def _export_compare_chart_png_bytes(self) -> bytes:
        if self.last_equity_df.empty or self.last_hodl_df.empty or self.last_price_df.empty:
            raise ValueError("比較PNG保存の前に、バックテストを実行してください。")
        initial_capital = float((self.last_backtest_metrics or {}).get("initial_capital", 10000.0) or 10000.0)
        final_capital = float((self.last_backtest_metrics or {}).get("final_capital", initial_capital) or initial_capital)
        period_from, period_to = self._backtest_period_labels()
        return _export_hodl_comparison_png(
            self.last_equity_df,
            list(self.last_trades or []),
            self.last_price_df["close"],
            initial_capital,
            final_capital,
            symbol=self._data_label(),
            pair=self._data_label(),
            timeframe="",
            period_from=period_from,
            period_to=period_to,
        )

    def _save_compare_chart_png(self) -> None:
        try:
            png_bytes = self._export_compare_chart_png_bytes()
        except ValueError as exc:
            messagebox.showinfo("未実行", str(exc), parent=self)
            return
        except Exception as exc:
            messagebox.showerror("比較PNG保存失敗", str(exc), parent=self)
            return
        self._save_png_bytes(self._build_chart_file_name("bot_vs_hodl"), png_bytes)

    def _export_equity_chart_png_bytes(self) -> bytes:
        if self.last_equity_df.empty:
            raise ValueError("資産曲線PNG保存の前に、バックテストを実行してください。")
        initial_capital = float((self.last_backtest_metrics or {}).get("initial_capital", 10000.0) or 10000.0)
        period_from, period_to = self._backtest_period_labels()
        return _export_equity_png(
            self.last_equity_df,
            list(self.last_trades or []),
            initial_capital,
            self._backtest_export_stats(),
            title=self._default_chart_slug(),
            pair=self._data_label(),
            timeframe="",
            period_from=period_from,
            period_to=period_to,
        )

    def _save_equity_chart_png(self) -> None:
        try:
            png_bytes = self._export_equity_chart_png_bytes()
        except ValueError as exc:
            messagebox.showinfo("未実行", str(exc), parent=self)
            return
        except Exception as exc:
            messagebox.showerror("資産曲線PNG保存失敗", str(exc), parent=self)
            return
        self._save_png_bytes(self._build_chart_file_name("equity"), png_bytes)

    def _save_all_chart_pngs(self) -> None:
        export_dir = self._ensure_chart_export_dir()
        if export_dir is None:
            return

        stamp = datetime.now(JST).strftime("%Y%m%d_%H%M%S")
        try:
            export_items = [
                (self._build_chart_file_name("price_points", seq="01", stamp=stamp), self._export_price_chart_png_bytes()),
                (self._build_chart_file_name("bot_vs_hodl", seq="02", stamp=stamp), self._export_compare_chart_png_bytes()),
                (self._build_chart_file_name("equity", seq="03", stamp=stamp), self._export_equity_chart_png_bytes()),
            ]
            saved_files: list[str] = []
            for file_name, png_bytes in export_items:
                save_path = self._unique_path(export_dir, file_name)
                save_path.write_bytes(png_bytes)
                saved_files.append(save_path.name)
        except ValueError as exc:
            messagebox.showinfo("未実行", str(exc), parent=self)
            return
        except Exception as exc:
            messagebox.showerror("一括保存失敗", str(exc), parent=self)
            return

        self._set_status(f"チャートPNGを一括保存しました: {len(saved_files)}件 / {export_dir}")
        self._maybe_open_export_dir(export_dir)

    def _export_optimization_csv(self) -> None:
        if not self.optimization_rows:
            messagebox.showinfo("未実行", "保存する最適化結果がありません。", parent=self)
            return

        save_path = filedialog.asksaveasfilename(
            parent=self,
            title="最適化結果を保存",
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
            initialfile="optimization_results.csv",
        )
        if not save_path:
            return

        rows = []
        for index, row in enumerate(self.optimization_rows, start=1):
            metrics = dict(row["metrics"])
            out = {"rank": index, "score": float(row["score"])}
            out.update(metrics)
            out.update(row["params"])
            rows.append(out)

        pd.DataFrame(rows).to_csv(save_path, index=False, encoding="utf-8-sig")
        self._set_status(f"最適化結果を保存しました: {Path(save_path).name}")


def main() -> None:
    app = BotEngineDesktopApp()
    app.mainloop()


if __name__ == "__main__":
    main()
