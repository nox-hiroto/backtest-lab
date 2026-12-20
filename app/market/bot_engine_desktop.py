from __future__ import annotations

import itertools
import math
import queue
import threading
import io
import json
import os
import random
import re
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont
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
from app.market.desktop_widgets import (
    C, FilePicker, Fold, ScrollPane, add_navigation, brand, button, card, dp,
    font, frame, label, rule, setup_theme, table,
)
from app.market.desktop_charts import Line, TimeChart, demo_prices, draw_demo

# 計算エンジンは Streamlit 非依存の bot_engine_core から取得する（配布用に分離）。
# ロジックのオリジナルは bot_lab_algo.py / bot_lab_optimizer.py 側。
from app.market.bot_engine_core import (  # noqa: E402
    _calc_sharpe_ratio,
    _max_drawdown_from_equity,
    _export_equity_png,
    _export_hodl_comparison_png,
    _format_history_axes,
    _hold_equity,
    _algo_direction_policy,
    _build_exit_config,
    _resolve_position_size_pct,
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

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"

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
    final_capital = float(result["final_capital"] if result.get("final_capital") is not None else initial_capital)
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


def build_hodl_df(price_df: pd.DataFrame, initial_capital: float, *,
                  fee_rate: float = 0.0, slippage_pct: float = 0.0) -> pd.DataFrame:
    if price_df.empty or "close" not in price_df.columns:
        return pd.DataFrame(columns=["time", "equity"])

    try:
        equity = _hold_equity(price_df.set_index("time")["close"], float(initial_capital),
                              fee_rate=fee_rate, slippage_pct=slippage_pct)
    except ValueError:
        return pd.DataFrame(columns=["time", "equity"])
    return equity.rename_axis("time").reset_index()


def input_number(raw, name, *, integer=False, positive=False, nonnegative=False):
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"「{name}」に数値を入力してください。") from None
    if not math.isfinite(value):
        raise ValueError(f"「{name}」に有効な数値を入力してください。")
    if positive and value <= 0:
        raise ValueError(f"「{name}」は 0 より大きくしてください。")
    if nonnegative and value < 0:
        raise ValueError(f"「{name}」は 0 以上にしてください。")
    if integer and not value.is_integer():
        raise ValueError(f"「{name}」は整数で入力してください。")
    return int(value) if integer else value


def strategy_overrides(params, default_mode):
    """Resolve the same precedence as run_backtest, without changing the input variables."""
    explicit = {k for k, v in params.items() if str(v).strip() and v is not None}
    out = {}
    exits = _build_exit_config(params, default_exit_mode=default_mode)
    if explicit & {"TP_PCT", "TP"}:
        out["tp"] = f"利確 {exits['tp_pct']:g}%"
    if explicit & {"SL_PCT", "SL"}:
        out["sl"] = f"損切り {exits['sl_pct']:g}%"
    if explicit & {"EXIT_MODE", "EXIT_TYPE", "EXIT_STRATEGY"} or exits["has_stage_params"]:
        names = {"tp_sl": "利確・損切り", "signal": "シグナル決済",
                 "tp_sl_or_signal": "利確・損切りまたはシグナル",
                 "tp_sl_and_signal": "利確・損切りとシグナルの両方",
                 "staged": "段階決済", "hold": "保有を継続"}
        out["mode"] = names.get(exits["exit_mode"], exits["exit_mode"])
    if explicit & {"POSITION_SIZE_PCT", "POSITION_SIZE_PERCENT", "POSITION_SIZE", "ENTRY_SIZE_PCT", "ENTRY_SIZE"}:
        out["size"] = f"建玉比率 {_resolve_position_size_pct(params):g}%"
    _, short = _algo_direction_policy(params)
    if short is not None:
        out["short"] = "ショート可" if short else "ショート不可"
    return out


def bar_hint(code, minutes):
    """Only flag a clear mismatch. A suggestion never silently resamples the CSV."""
    for key in ("REQUIRED_TIMEFRAME", "RECOMMENDED_TIMEFRAME"):
        found = re.search(rf"""^{key}\s*=\s*["'](\d+)\s*(分|時間|日|m|h|d)(?:足)?["']""", code, re.M | re.I)
        if found:
            n, unit = found.groups()
            wanted = int(n) * {"分": 1, "m": 1, "時間": 60, "h": 60, "日": 1440, "d": 1440}[unit.lower()]
            if wanted != minutes:
                label = "指定" if key == "REQUIRED_TIMEFRAME" else "推奨"
                shown = f"{minutes // 60}時間" if minutes % 60 == 0 else f"{minutes}分"
                return f"戦略の{label}は {n}{unit}足です。CSV は {shown}足です。"
            break
    return ""


def compute_backtest(algo_code: str, data: pd.DataFrame, params: dict, settings: dict):
    if settings["lev_mode"] != LEV_SPOT:
        # 先物（分離・クロス）：建玉の倍率・ロスカット・資金調達料を入れて回す
        bundle = _run_single_with_result(
            algo_code=algo_code,
            df=data,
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
            bar_minutes=estimate_bar_minutes(data),
            backtest_mode="通常（単一資産）",
        )
        if not bundle or not bundle.get("result"):
            # 中で起きたエラーは握りつぶされて空になるので、合図の計算だけ回し直して本当の理由を出す
            execute_algo(algo_code, data.copy(), params)
            raise ValueError("レバレッジのバックテストの結果が空でした。")
        result = dict(bundle["result"])
        metrics = dict(bundle.get("metrics") or {})
        metrics.setdefault("initial_capital", float(settings["initial_capital"]))
    else:
        signals = execute_algo(algo_code, data.copy(), params)
        result = run_backtest(
            data,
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
    return result, metrics


class BotEngineDesktopApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_TITLE)
        setup_theme(self)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w = min(self.p(1420), sw - self.p(56))
        h = min(self.p(920), sh - self.p(112))
        self.geometry(f"{w}x{h}+{(sw-w)//2}+{max(0, (sh-h-self.p(54))//2)}")
        self.minsize(min(w, self.p(740)), min(h, self.p(486)))
        self.configure(bg=C["bg"])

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
        self.data_info_var = tk.StringVar(value="")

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
        self.opt_summary_vars = {"count": tk.StringVar(value="")}
        self.opt_scatter_var = tk.StringVar(value="最適化を実行すると候補分布を表示します。")

        self.export_dir_var = tk.StringVar(value="保存先: 未固定（単体保存は都度選択）")
        self.export_name_rule_var = tk.StringVar(value=DEFAULT_EXPORT_NAME_RULE)
        self.open_export_dir_var = tk.BooleanVar(value=False)
        self.spec_title_var = tk.StringVar(value="売買戦略の仕様書")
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

        self._load_preferences()
        self._build_ui()
        self._update_badges()
        if sys.platform == "win32":
            self.after(20, self._apply_windows_dark_titlebar)

    def _apply_windows_dark_titlebar(self) -> None:
        try:
            import ctypes

            hwnd = ctypes.windll.user32.GetParent(self.winfo_id())
            value = ctypes.c_int(1)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(value), 4)
        except Exception:
            pass

    def _build_ui(self) -> None:
        p = self.p
        self.page = "backtest"
        self._compact = False
        self._job = None
        self._revision = 0
        self.is_sample_data = False
        self.plot_kind = "equity"
        self._run_signature = None
        self._active_page = None
        self._build_header()
        self._build_footer()
        self.content_shell = frame(self, C["bg"])
        self.content_shell.pack(fill="both", expand=True)
        self.content_shell.grid_rowconfigure(0, weight=1)
        self.content_shell.grid_columnconfigure(1, weight=1)
        self.control_panel = frame(self.content_shell, C["panel"])
        self.control_panel.grid(row=0, column=0, sticky="nsew")
        self.control_panel.grid_propagate(False)
        self.control_panel.grid_columnconfigure(0, weight=1)
        self.control_panel.grid_rowconfigure(0, weight=1)
        self.result_panel = frame(self.content_shell, C["bg"])
        self.result_panel.grid(row=0, column=1, sticky="nsew")
        self.result_panel.grid_propagate(False)
        self.result_panel.grid_columnconfigure(0, weight=1)
        self.result_panel.grid_rowconfigure(0, weight=1)
        self._build_left_panel()
        self.pages = {}
        for key, builder in (
            ("backtest", self._build_backtest_tab), ("opt", self._build_optimize_tab),
            ("spec", self._build_spec_tab), ("help", self._build_help),
        ):
            pane = ScrollPane(self.result_panel, C["bg"], pad=20)
            self.pages[key] = pane
            builder(pane.body)
        self._show_page("backtest")
        self._rebuild_param_controls()
        for var in (self.algo_var, self.csv_var, self.btc_csv_var):
            var.trace_add("write", self._update_badges)
        for var in self._setting_vars():
            var.trace_add("write", self._settings_changed)
        self.lev_mode_var.trace_add("write", self._show_leverage)
        self._show_leverage()
        self._set_status("戦略と価格データを選ぶか、見本をお試しください。")
        self.bind("<Configure>", self._resize_window, add="+")
        self.bind_all("<MouseWheel>", self._on_mousewheel, add="+")
        self.bind_all("<Button-4>", self._on_mousewheel, add="+")
        self.bind_all("<Button-5>", self._on_mousewheel, add="+")
        self.bind_all("<FocusIn>", self._follow_focus, add="+")
        self.bind("<Control-Return>", lambda _: self.run_button.invoke())
        self.bind("<F1>", lambda _: self._show_page("help"))
        self.protocol("WM_DELETE_WINDOW", self._close_app)

    def p(self, n):
        return dp(self, n)

    def _build_header(self):
        p = self.p
        header = frame(self, C["panel"])
        header.pack(fill="x")
        brand(header).pack(side="left", padx=(p(20), p(10)), pady=p(12))
        label(header, APP_TITLE, size=22, bold=True).pack(side="left", padx=(0, p(24)))
        self.nav = frame(header)
        self.nav.pack(side="left", fill="y")
        self.select_page = add_navigation(self.nav, [
            ("backtest", "バックテスト"), ("opt", "最適化"), ("spec", "戦略仕様書"),
        ], self._show_page, main=True)
        self.help_button = button(header, "使い方", lambda: self._show_page("help"), "Quiet.TButton")
        self.help_button.pack(side="right", padx=(p(8), p(16)))
        self.mode_label = label(header, "検証専用", color=C["accent_soft"], size=12, bold=True,
                                bg=C["accent_dim"], padx=p(11), pady=p(5))
        self.mode_label.pack(side="right", padx=p(8))
        self.input_link = button(self.nav, "入力設定", lambda: self._show_page("inputs"), "Tab.TButton")
        rule(self)

    def _build_footer(self):
        p = self.p
        foot = frame(self, C["panel"])
        foot.pack(side="bottom", fill="x")
        rule(foot)
        self.notice = label(foot, "過去の成績は将来を保証しません。実際の注文は行いません。",
                            size=12, color=C["muted"])
        self.notice.pack(side="right", padx=p(16), pady=p(8))
        self.status_label = label(foot, self.status_var, size=13, color=C["text_secondary"], wrap=True)
        self.status_label.pack(side="left", expand=True, fill="x", padx=p(18), pady=p(8))

    def _resize_window(self, event):
        if event.widget is not self:
            return
        w = event.width
        compact = w < self.p(978)
        width = min(self.p(425), max(self.p(350), int(w * .29)))
        if compact != self._compact or self._active_page is None:
            self._compact = compact
            if compact:
                self.input_link.pack(side="left", fill="y", before=self.nav.winfo_children()[0])
                self.mode_label.pack_forget()
            else:
                self.input_link.pack_forget()
                self.mode_label.pack(side="right", padx=self.p(8))
            self._show_page(self.page)
        if w < self.p(850):
            self.mode_label.pack_forget()
        self.content_shell.grid_columnconfigure(0, minsize=0 if compact else width,
                                               weight=1 if compact and self._active_page == "inputs" else 0)
        self.notice.configure(text=("検証専用・実売買なし" if compact else
                              "過去の成績は将来を保証しません。実際の注文は行いません。"))
        self.chart.configure(height=min(self.p(465), max(self.p(254), int(event.height * .40))))

    def _show_page(self, key):
        if key == "inputs" and not self._compact:
            key = "backtest"
        show_inputs = key == "inputs"
        if not show_inputs:
            self.page = key
        self._active_page = key
        self.select_page(key)
        self.input_link.configure(style="Current.TButton" if show_inputs else "Tab.TButton")
        self.help_button.configure(style="Selected.TButton" if key == "help" else "Quiet.TButton")
        self.content_shell.grid_columnconfigure(0, weight=1 if show_inputs else 0)
        self.content_shell.grid_columnconfigure(1, weight=0 if show_inputs else 1)
        if self._compact and not show_inputs:
            self.control_panel.grid_remove()
        else:
            self.control_panel.grid()
        if show_inputs:
            self.result_panel.grid_remove()
        else:
            self.result_panel.grid()
            for name, pane in self.pages.items():
                if name == key:
                    pane.grid(row=0, column=0, sticky="nsew")
                else:
                    pane.grid_remove()

    def _show_inputs(self):
        self._show_page("inputs")
        self.inputs.top()

    def _find_pane(self, widget):
        while widget is not None:
            if isinstance(widget, ScrollPane):
                return widget
            widget = getattr(widget, "master", None)
        return None

    def _on_mousewheel(self, event):
        widget = event.widget
        if not isinstance(widget, tk.Misc):
            return
        up = event.num == 4 or event.delta > 0
        if isinstance(widget, (tk.Text, ttk.Treeview)):
            first, last = widget.yview()
            if (up and first > 0) or (not up and last < 1):
                return
        pane = self._find_pane(widget)
        if pane is not None:
            steps = max(1, abs(event.delta) // 120) if event.delta else 1
            pane.surface.yview_scroll((-1 if up else 1) * self.p(44) * steps, "units")

    def _follow_focus(self, event):
        # FocusIn also fires for every ancestor. Revealing the entire page would
        # scroll to the bottom before the button that received the click can fire.
        widget = event.widget
        if not isinstance(widget, (ttk.Entry, tk.Text, ttk.Button, ttk.Checkbutton, ttk.Treeview)):
            return
        pane = self._find_pane(widget)
        if pane and widget.winfo_ismapped() and widget.focus_get() is widget:
            pane.reveal(widget, self.p(6))

    def _section_title(self, parent, text, hint=None):
        label(parent, text, size=19, bold=True, wrap=True).pack(fill="x")
        if hint:
            label(parent, hint, color=C["muted"], wrap=True).pack(fill="x", pady=(self.p(5), 0))

    def _field(self, parent, row, col, title, var, values=None, span=1):
        p = self.p
        parent.grid_columnconfigure(col, weight=1, uniform="fields")
        cell = frame(parent)
        cell.grid(row=row, column=col, columnspan=span, sticky="nsew",
                  padx=(p(6) if col else 0, 0 if col or span > 1 else p(6)), pady=(0, p(12)))
        label(cell, title, color=C["text_secondary"], size=13, wrap=True).pack(fill="x", pady=(0, p(5)))
        if values is None:
            entry = ttk.Entry(cell, textvariable=var, width=1)
            entry.bind("<Control-a>", self._select_all_entry)
        else:
            entry = ttk.Combobox(cell, textvariable=var, values=values, width=1, state="readonly")
            self._block_combo_wheel(entry)
        entry.pack(fill="x")
        return entry

    def _block_combo_wheel(self, combo):
        # The wheel scrolls the page, never changes a selected trade setting.
        for event_name in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            combo.bind(event_name, lambda event: self._on_mousewheel(event) or "break")

    def _build_left_panel(self):
        p = self.p
        self.inputs = ScrollPane(self.control_panel, C["panel"], pad=20)
        self.inputs.grid(row=0, column=0, sticky="nsew")
        parent = self.inputs.body
        head = frame(parent)
        head.pack(fill="x", pady=(0, p(14)))
        label(head, "検証の設定", bold=True, size=19).pack(side="left")
        self.reset_demo = button(head, "見本を終了", self._end_demo, "Link.TButton")
        self.algo_file = FilePicker(parent, "1   売買戦略", self.algo_var, self._choose_algo_file,
                                    self._load_algo_from_entry, "Python ファイル（.py）")
        self.algo_file.pack(fill="x")
        label(parent, "内容を確認したコードだけを使ってください。", size=12,
              color=C["muted"], wrap=True).pack(fill="x", pady=(p(5), p(13)))
        self.csv_file = FilePicker(parent, "2   価格データ", self.csv_var, self._choose_csv_file,
                                   self._load_csv_from_entry, "ローソク足の CSV")
        self.csv_file.pack(fill="x")
        self.data_info = label(parent, self.data_info_var, color=C["text_secondary"], size=13, wrap=True)
        # Only reserve space for a date range after data has been loaded.
        self.download_link = button(parent, "公開データを取得", self._open_download_dialog, "Link.TButton")
        self.download_link.pack(anchor="w", pady=(p(4), p(10)))
        self.btc_fold = Fold(parent, "BTC の値動きを条件に使う")
        self.btc_fold.pack(fill="x")
        area = self.btc_fold.body
        self.btc_file = FilePicker(area, "BTC（条件用）", self.btc_csv_var, self._choose_btc_csv_file,
                                   self._load_btc_csv_from_entry, "同じ時間足・期間の BTC CSV")
        self.btc_file.pack(fill="x")
        label(area, "売買する銘柄と BTC に共通する時刻だけを使います。", wrap=True,
              size=13, color=C["muted"]).pack(fill="x", pady=p(6))
        self.btc_clear = button(area, "BTC を外す", self._clear_btc_csv, "Small.TButton")
        self.btc_clear.pack(anchor="e")
        self.param_fold = Fold(parent, "戦略のパラメータ")
        self.param_frame = self.param_fold.body
        self.base_settings = Fold(parent, "資金と決済", opened=True)
        self.base_settings.pack(fill="x")
        grid = frame(self.base_settings.body)
        grid.pack(fill="x")
        self._field(grid, 0, 0, "初期資産（USD）", self.initial_capital_var)
        self.base_fields = {}
        self.base_fields["size"] = self._field(grid, 0, 1, "建玉比率（%）", self.position_size_var)
        self.base_fields["mode"] = self._field(grid, 1, 0, "決済モード", self.exit_mode_var, ["TP/SL（利確・損切り）", "シグナル決済"], span=2)
        self.base_fields["tp"] = self._field(grid, 2, 0, "利確 TP（%）", self.tp_pct_var)
        self.base_fields["sl"] = self._field(grid, 2, 1, "損切り SL（%）", self.sl_pct_var)
        self.short_check = ttk.Checkbutton(self.base_settings.body, text="ショートを許可する", variable=self.allow_short_var)
        fees = Fold(parent, "手数料とスリッページ")
        fees.pack(fill="x")
        grid = frame(fees.body)
        grid.pack(fill="x")
        self._field(grid, 0, 0, "テイカー手数料率", self.fee_rate_var)
        self._field(grid, 0, 1, "メイカー手数料率", self.maker_fee_var)
        self._field(grid, 1, 0, "スリッページ（%）", self.slippage_var, span=2)
        label(fees.body, "手数料は率で入力します。0.00075 は 0.075% です。メイカー欄を空にするとテイカーと同じ率を使います。",
              color=C["muted"], size=13, wrap=True).pack(fill="x")
        self.margin_fold = Fold(parent, "現物・先物とレバレッジ")
        self.margin_fold.pack(fill="x")
        grid = frame(self.margin_fold.body)
        grid.pack(fill="x")
        self._field(grid, 0, 0, "マージン", self.lev_mode_var, LEV_MODE_OPTIONS, span=2)
        self.lev_fields = frame(self.margin_fold.body)
        self._field(self.lev_fields, 0, 0, "レバレッジ倍率", self.leverage_var)
        self._field(self.lev_fields, 0, 1, "資金調達率（% / 8h）", self.funding_rate_var)
        rule(parent)
        # Leave room to scroll the last input clear of the fixed action area.
        frame(parent, height=p(36)).pack(fill="x")
        bottom = frame(self.control_panel)
        bottom.grid(row=1, column=0, sticky="ew")
        rule(bottom)
        self.override_text = label(bottom, wrap=True, color=C["accent_soft"], size=13)
        self.run_hint = label(bottom, color=C["muted"], size=13, wrap=True)
        self.run_hint.pack(fill="x", padx=p(20), pady=(p(10), p(8)))
        self.run_button = button(bottom, "バックテスト実行", self._start_backtest, "Primary.TButton")
        self.run_button.pack(fill="x", padx=p(20), pady=(0, p(16)))
        self.progress = ttk.Progressbar(bottom, mode="indeterminate")

    def _show_leverage(self, *_):
        if self.lev_mode_var.get() == LEV_SPOT:
            self.lev_fields.pack_forget()
        else:
            self.lev_fields.pack(fill="x")

    def _build_backtest_tab(self, parent):
        p = self.p
        self.home = frame(parent)
        self.report = frame(parent)
        welcome = self.home
        self.intro = frame(welcome)
        self.intro.pack(fill="x", pady=(0, p(17)))
        label(self.intro, "バックテストを始める", size=24, bold=True).pack(anchor="w")
        label(self.intro, "過去の値動きで、売買ルールの成績を確かめます。", color=C["muted"],
              wrap=True).pack(fill="x", pady=(p(5), 0))
        self.hero = frame(welcome, "#12263a", highlightthickness=1, highlightbackground="#27445e")
        self.hero.pack(fill="x", pady=(0, p(18)))
        self.hero.grid_columnconfigure(0, weight=5, uniform="hero")
        self.hero.grid_columnconfigure(1, weight=6, uniform="hero")
        copy = frame(self.hero)
        copy.grid(row=0, column=0, sticky="ew", padx=(p(25), 0), pady=p(25))
        label(copy, "見本  /  人工データ", size=13, color=C["accent"], bold=True).pack(anchor="w")
        label(copy, "移動平均線の交差", size=23, bold=True, wrap=True).pack(fill="x", pady=(p(7), p(6)))
        label(copy, "60日分の架空の価格で試せます。ファイルの準備や通信は不要です。",
              wrap=True, color=C["text_secondary"]).pack(fill="x", pady=(0, p(18)))
        self.demo_button = button(copy, "見本を実行", self._run_demo, "Primary.TButton")
        self.demo_button.pack(anchor="w")
        art = tk.Canvas(self.hero, width=1, height=1, bg=self.hero["bg"], bd=0, highlightthickness=0)
        art.grid(row=0, column=1, sticky="nsew", padx=p(16), pady=p(13))
        art.bind("<Configure>", lambda _: draw_demo(art))

        self.preview = frame(welcome)
        preview_body = card(self.preview)
        self.ready_title = label(preview_body, size=21, bold=True, wrap=True)
        self.ready_title.pack(fill="x")
        self.ready_hint = label(preview_body, color=C["text_secondary"], wrap=True)
        self.ready_hint.pack(fill="x", pady=(p(6), p(14)))
        self.ready_action = button(preview_body, "", self._show_inputs, "Primary.TButton")
        self.ready_action.pack(anchor="w")
        self.preview_name = label(preview_body, color=C["muted"], size=13, wrap=True)
        self.preview_chart = TimeChart(preview_body, height=210)
        self.library = frame(welcome)
        self.library.pack(fill="x")
        lib = card(self.library)
        self._section_title(lib, "付属の戦略から選ぶ", "戦略だけを読み込みます。価格データにはお手持ちの CSV を使えます。")
        self.example_buttons = []
        for i, (name, note, fname, tint) in enumerate([
            ("移動平均線の交差", "短期線と長期線の交差を使う基本例", "sma_cross_example.py", C["accent"]),
            ("RSI の逆張り", "売られすぎ・買われすぎに着目", "rsi_reversion_example.py", C["lilac"]),
            ("BTC の流れで絞る", "別の銘柄の売買に BTC の値動きを使う", "btc_filter_example.py", C["price"]),
        ]):
            frame(lib, C["border"], height=1).pack(fill="x", pady=(p(15), p(13)))
            row = frame(lib)
            row.pack(fill="x")
            icon = tk.Canvas(row, width=p(44), height=p(40), bg=C["panel_alt"], highlightthickness=0)
            icon.pack(side="left", padx=(0, p(15)))
            shapes = (((6,29), (15,16), (23,21), (37,9)), ((6,22), (13,9), (24,30), (37,13)),
                      ((6,29), (14,29), (14,21), (23,21), (23,11), (37,11)))
            icon.create_line([(p(x), p(y)) for x,y in shapes[i]], fill=tint, width=p(2), joinstyle="round")
            icon.create_line(p(6), p(14+i*6), p(37), p(24-i*3), fill=C["muted"], dash=(3, 2))
            action = button(row, "使う", lambda f=fname: self._choose_example(f), "Small.TButton")
            self.example_buttons.append(action)
            action.pack(side="right", padx=(p(14), 0))
            copy = frame(row)
            copy.pack(side="left", fill="x", expand=True)
            label(copy, name, bold=True, size=15).pack(anchor="w")
            label(copy, note, size=13, color=C["muted"], wrap=True).pack(fill="x", pady=(p(3), 0))

        self._build_report(self.report)

    def _build_report(self, parent):
        p = self.p
        top = frame(parent)
        top.pack(fill="x", pady=(0, p(16)))
        self.save_menu = tk.Menu(self, tearoff=0, bg=C["panel_soft"], fg=C["text"],
                                 activebackground=C["accent_dim"], activeforeground=C["accent_soft"],
                                 font=font(self))
        for caption, action in (
            ("資産曲線PNG保存", self._save_equity_chart_png), ("比較PNG保存", self._save_compare_chart_png),
            ("価格PNG保存", self._save_price_chart_png), ("3枚をまとめて保存", self._save_all_chart_pngs),
            ("保存先とファイル名の設定", self._open_exports),
        ):
            self.save_menu.add_command(label=caption, command=action)
        self.save_button = button(top, "画像を保存  ▾", self._show_save_menu)
        self.save_button.pack(side="right", padx=(p(12), 0))
        meta = frame(top)
        meta.pack(side="left", fill="x", expand=True)
        self.report_title = label(meta, "検証結果", size=22, bold=True, wrap=True)
        self.report_title.pack(fill="x")
        self.report_info = label(meta, size=13, color=C["text_secondary"], wrap=True)
        self.report_info.pack(fill="x", pady=(p(4), 0))
        self.changed_label = label(parent, "条件が変更されました。下の結果は前回の実行時点のものです。",
                                   size=13, color=C["warning"], wrap=True)
        self.metrics = frame(parent)
        self.metrics.pack(fill="x", pady=(0, p(15)))
        self.metric_values = {}
        for i, (caption, key, source) in enumerate((
            ("総リターン", "total_return_pct", self.backtest_metric_vars),
            ("最大の落ち込み", "max_drawdown_pct", self.backtest_metric_vars),
            ("勝率", "win_rate", self.backtest_metric_vars),
            ("取引回数", "trades", self.backtest_meta_vars),
        )):
            self.metrics.grid_columnconfigure(i, weight=1, uniform="metrics")
            box = frame(self.metrics, C["panel"], highlightthickness=1, highlightbackground=C["border"])
            box.grid(row=0, column=i, sticky="nsew", padx=(p(5) if i else 0, p(5) if i < 3 else 0))
            label(box, caption, size=13, color=C["text_secondary"]).pack(anchor="w", padx=p(13), pady=(p(12), p(4)))
            val = label(box, source[key], size=23, bold=True)
            val.pack(fill="x", padx=p(13), pady=(0, p(13)))
            val.bind("<Configure>", self._fit_metric)
            self.metric_values[key] = val
        plots = card(parent, pad=16)
        tabs = frame(plots)
        tabs.pack(fill="x")
        self.select_plot = add_navigation(tabs, (("equity", "資産推移"), ("compare", "保有と比較"),
            ("dd", "下落率"), ("price", "売買ポイント")), self._select_plot)
        self.legend = frame(plots)
        self.legend.pack(fill="x", pady=(p(15), p(4)))
        self.chart = TimeChart(plots)
        self.chart.pack(fill="x")
        self.chart_note = label(plots, size=13, color=C["text_secondary"], wrap=True)
        self.chart_note.pack(fill="x", pady=(p(8), 0))
        details = card(parent, pad=16)
        tabs = frame(details)
        tabs.pack(fill="x", pady=(0, p(12)))
        self.select_detail = add_navigation(tabs, [("trades", "取引履歴"), ("summary", "成績と実行条件")],
                                            self._show_details)
        self.history = frame(details)
        self.history_info = label(self.history, size=13, color=C["muted"])
        self.history_info.pack(anchor="w", pady=(0, p(10)))
        table_body = frame(self.history)
        table_body.pack(fill="x")
        self.trades_tree = table(table_body, [
            ("time", "決済日時", 142, "w"), ("side", "方向", 74, "center"),
            ("price", "決済価格", 106, "e"), ("pnl", "損益率", 88, "e"), ("reason", "決済理由", 118, "center"),
        ], 8)
        self.backtest_summary = self._scrolled_text(details, height=15)
        self._show_details("trades")
        self._build_export_settings(parent)

    def _show_save_menu(self):
        x = self.save_button.winfo_rootx() + self.save_button.winfo_width() - self.save_menu.winfo_reqwidth()
        y = self.save_button.winfo_rooty() + self.save_button.winfo_height()
        try:
            self.save_menu.tk_popup(x, y)
        finally:
            self.save_menu.grab_release()

    def _show_details(self, kind):
        self.select_detail(kind)
        self.history.pack_forget()
        self.backtest_summary.pack_forget()
        target = self.backtest_summary if kind == "summary" else self.history
        target.pack(fill="x")

    def _open_exports(self):
        self.exports.set_open(True)
        self.update_idletasks()
        self.pages["backtest"].surface.yview_moveto(1)

    def _build_export_settings(self, parent):
        body = card(parent, pad=14)
        self.exports = Fold(body, "画像の保存設定")
        self.exports.pack(fill="x")
        area = self.exports.body
        p = self.p
        label(area, self.export_dir_var, size=13, wrap=True, color=C["muted"]).pack(fill="x", pady=(0, p(7)))
        actions = frame(area)
        actions.pack(fill="x", pady=(0, p(10)))
        button(actions, "保存先を固定", self._choose_export_dir, "Small.TButton").pack(side="left", padx=(0, p(8)))
        button(actions, "固定を解除", self._clear_export_dir, "Small.TButton").pack(side="left")
        ttk.Checkbutton(area, text="保存後にフォルダを開く", variable=self.open_export_dir_var,
                        command=self._toggle_open_export_dir_after_save).pack(anchor="w")
        label(area, "ファイル名の規則", bold=True).pack(anchor="w", pady=(p(9), p(4)))
        row = frame(area)
        row.pack(fill="x")
        button(row, "初期値に戻す", self._reset_export_name_rule, "Small.TButton").pack(side="right", padx=(p(8), 0))
        name = ttk.Entry(row, textvariable=self.export_name_rule_var, width=1)
        name.pack(fill="x", expand=True)
        name.bind("<Return>", self._commit_export_name_rule_from_entry)
        name.bind("<FocusOut>", self._commit_export_name_rule_from_entry)
        label(area, "{ts}  {date}  {time}  {kind}  {algo}  {data}  {seq}", wrap=True,
              size=13, color=C["muted"]).pack(fill="x", pady=(p(5), 0))

    def _build_optimize_tab(self, parent):
        p = self.p
        area = card(parent)
        self._section_title(area, "パラメータの最適化", "どの条件で結果が変わるかを比べます。過去の値動きに合わせすぎないように注意してください。")
        self.opt_context = label(area, color=C["accent_soft"], size=13, wrap=True)
        self.opt_context.pack(fill="x", pady=(p(10), p(6)))
        grid = frame(area)
        grid.pack(fill="x", pady=(p(12), 0))
        self._field(grid, 0, 0, "探索方法", self.opt_method_var, ["grid", "random"])
        self._field(grid, 0, 1, "評価指標", self.opt_target_var, list(METRIC_OPTIONS))
        self._field(grid, 1, 0, "全組み合わせの上限（grid）", self.opt_grid_limit_var)
        self._field(grid, 1, 1, "無作為に試す回数（random）", self.opt_random_trials_var)
        self._field(grid, 2, 0, "並列数", self.opt_workers_var)
        rule(area)
        label(area, "試す項目", bold=True, size=16).pack(anchor="w", pady=(p(14), p(4)))
        label(area, "選んだ項目だけを変えます。選ばない項目には現在の値を使います。", wrap=True,
              color=C["muted"], size=13).pack(fill="x")
        self.opt_frame = frame(area)
        self.opt_frame.pack(fill="x", pady=p(10))
        self.opt_hint = label(area, color=C["text_secondary"], size=13, wrap=True)
        self.opt_hint.pack(fill="x", pady=(0, p(10)))
        run = frame(area)
        run.pack(fill="x")
        self.opt_button = button(run, "最適化を実行", self._run_optimization, "Primary.TButton")
        self.opt_button.pack(side="left")
        self.stop_button = button(run, "停止", self._stop_search)
        self.opt_status = label(run, self.opt_summary_vars["count"], color=C["muted"])
        self.opt_status.pack(side="left", padx=p(14))
        self.opt_report = frame(parent)
        box = card(self.opt_report)
        head = frame(box)
        head.pack(fill="x")
        label(head, "最適化結果", bold=True, size=18).pack(side="left")
        button(head, "結果CSV保存", self._export_optimization_csv, "Small.TButton").pack(side="right")
        self.opt_note = label(box, color=C["muted"], wrap=True, size=13)
        self.opt_note.pack(fill="x", pady=p(10))
        wrap = frame(box)
        wrap.pack(fill="x")
        self.opt_results_tree = table(wrap, [
            ("rank", "順位", 56, "center"), ("score", "評価値", 85, "e"), ("ret", "収益率 %", 89, "e"),
            ("sharpe", "シャープ", 89, "e"), ("dd", "最大下落 %", 100, "e"),
            ("win", "勝率 %", 78, "e"), ("pf", "PF", 80, "e"), ("trades", "回数", 65, "e"),
        ], 7)
        self.opt_results_tree.bind("<<TreeviewSelect>>", lambda _: self._show_opt_result_detail())
        label(box, self.opt_scatter_var, color=C["accent_soft"], wrap=True).pack(fill="x", pady=p(12))
        self.opt_scatter_canvas = tk.Canvas(box, width=1, height=p(230), bd=0, highlightthickness=0, bg=C["panel"])
        self.opt_scatter_canvas.pack(fill="x")
        self.opt_scatter_canvas.bind("<Configure>", lambda _: self._render_optimization_scatter())
        self.opt_detail = self._scrolled_text(box, height=7)
        self.opt_detail.pack(fill="x", pady=p(10))
        button(box, "選択した値を戦略に反映", self._apply_selected_opt_result).pack(anchor="e")

    def _scrolled_text(self, parent, height):
        item = tk.Text(parent, bg=C["input"], fg=C["text_secondary"], borderwidth=0, wrap="char",
                       highlightthickness=1, highlightbackground=C["border"], highlightcolor=C["accent"],
                       padx=self.p(13), pady=self.p(11), insertbackground=C["text"],
                       font=font(self, 14), width=1, height=height, undo=True, spacing3=self.p(3))
        bar = ttk.Scrollbar(item, orient="vertical", command=item.yview)
        def sync(first, last):
            if float(first) <= 0 and float(last) >= 1:
                bar.place_forget()
            elif not bar.winfo_manager():
                bar.place(relx=1, rely=0, relheight=1, anchor="ne")
            bar.set(first, last)
        item.configure(yscrollcommand=sync)
        return item

    def _build_spec_tab(self, parent):
        p = self.p
        area = card(parent)
        self._section_title(area, "戦略仕様書", "検証条件と要望を文章にまとめます。外部サービスへの送信はありません。")
        grid = frame(area)
        grid.pack(fill="x", pady=(p(15), 0))
        self._field(grid, 0, 0, "タイトル", self.spec_title_var)
        self._field(grid, 0, 1, "作成するファイル名", self.spec_target_file_var)
        self._field(grid, 1, 0, "依頼の要約", self.spec_request_var, span=2)
        for name, title in [("spec_requirements_text", "実装したい内容"), ("spec_constraints_text", "制約と補足")]:
            label(area, title, bold=True).pack(anchor="w", pady=(p(4), p(6)))
            entry = self._scrolled_text(area, 6)
            entry.pack(fill="x", pady=(0, p(12)))
            setattr(self, name, entry)
        actions = frame(area)
        actions.pack(fill="x")
        button(actions, "現在の設定から下書きを作る", self._generate_spec_draft, "Primary.TButton").pack(side="left")
        button(actions, "入力例に戻す", self._reset_spec_inputs, "Quiet.TButton").pack(side="right")
        area = card(parent)
        self._section_title(area, "仕様書の下書き", "上のボタンで生成できます。条件を変えた後はもう一度生成してください。")
        self.spec_output_text = self._scrolled_text(area, 19)
        self.spec_output_text.pack(fill="x", pady=p(12))
        actions = frame(area)
        actions.pack(fill="x")
        for title, handler in (("コピー", self._copy_spec_to_clipboard), ("Markdown 保存", self._save_spec_markdown),
                               ("テキスト保存", self._save_spec_text)):
            button(actions, title, handler).pack(side="left", padx=(0, p(8)))
        self._reset_spec_inputs()

    def _build_help(self, parent):
        p = self.p
        box = card(parent)
        self._section_title(box, "使い方", DISCLAIMER_TEXT)
        for title, note in [
            ("1   戦略を選ぶ", "「売買戦略」で .py ファイルを選びます。Python のコードがそのまま動きます。出所と内容を確認したものだけを使ってください。"),
            ("2   価格データを用意する", "「価格データ」で CSV を指定します。必要な列は time, open, high, low, close, volume です。「公開データを取得」からローソク足を取得することもできます。"),
            ("BTC の条件がある場合", "先に売買する銘柄の CSV を選びます。次に「BTC（条件用）」で同じ時間足と期間の BTC を選びます。両方にある時刻だけが検証の対象です。"),
            ("3   バックテストを実行する", "見本記事の再現では、記事に記載された銘柄・期間・時間足と設定を使ってください。実行後に条件を変えたら、もう一度実行します。"),
            ("結果を読む", "総リターンは初期資産からの増減率です。最大の落ち込みは、資産がそれまでの最高額から何％下がったかを示します。グラフの下の「成績と実行条件」でシャープレシオ、PF、1取引あたりの期待値を確認できます。"),
            ("保有と比較", "最初の終値で全額を買い、最後の終値で全額を売ります。売買のたびに実行時のテイカー手数料とスリッページを反映し、途中は終値で評価します。レバレッジは使いません。表示する差は戦略の総リターンから保有の総リターンを引いた値です。"),
            ("最適化", "最適化する項目を選択します。grid は全組み合わせ、random は指定回数だけ無作為に試します。過去の成績が良くても、別の期間では結果が変わることがあります。"),
        ]:
            label(box, title, size=15, bold=True, color=C["accent_soft"]).pack(anchor="w", pady=(p(17), p(5)))
            label(box, note, color=C["text_secondary"], wrap=True).pack(fill="x")
        button(box, "バックテストに戻る", lambda: self._show_page("backtest")).pack(anchor="w", pady=(p(20), 0))

    def _set_status(self, text):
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

    def _fill_text(self, widget: tk.Text, text: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def _set_editable_text(self, widget: tk.Text, text: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)

    def _get_text_widget_value(self, widget: tk.Text) -> str:
        return str(widget.get("1.0", "end")).strip()

    def _fit_metric(self, event=None):
        for key, value in self.metric_values.items():
            if value.winfo_width() < 10:
                continue
            var = self.backtest_meta_vars["trades"] if key == "trades" else self.backtest_metric_vars[key]
            size = 23
            while size > 11 and tkfont.Font(self, font=font(self, size, "bold")).measure(var.get()) > value.winfo_width():
                size -= 1
            value.configure(font=font(self, size, "bold"))

    def _select_plot(self, key):
        self.plot_kind = key
        self._render_backtest_charts()

    def _render_backtest_charts(self):
        if not self.last_backtest_metrics:
            return
        self.select_plot(self.plot_kind)
        for child in self.legend.winfo_children():
            child.destroy()
        m = self.last_backtest_metrics
        start = float(m["initial_capital"])
        end = float(m["final_capital"])
        equity = self.last_equity_df
        hold = self.last_hodl_df
        lines = []
        markers = ()
        baseline = start
        percent = False
        if self.plot_kind == "dd":
            lines = [Line.read(self.last_drawdown_df, "drawdown_pct", "下落率", C["danger"])]
            baseline, percent = 0, True
            note = "直近までの最高額からの下落率です。最高額に戻ると 0% になります。"
        elif self.plot_kind == "price":
            lines = [Line.read(self.last_price_df, "close", "終値", C["price"])]
            markers = self._build_trade_markers()
            baseline = None
            note = "上向きの三角は買い、下向きは空売り、丸は決済です。"
            if len(self.last_trades) > 140:
                note += " 多数の取引があるため、印は一部を抜粋しています。"
        else:
            lines = [Line.read(equity, "equity", "戦略", C["accent"])]
            note = f"初期資産  {start:,.2f} USD     /     最終資産  {end:,.2f} USD"
            if self.plot_kind == "compare":
                if hold.empty:
                    note = "保有側を計算できません。終値と費用の設定を確認してください。"
                else:
                    lines.append(Line.read(hold, "equity", "買って保有", C["hodl"]))
                    hold_ret = 100.0 * (float(hold["equity"].iloc[-1]) / start - 1)
                    gap = 100.0 * (end/start - 1) - hold_ret
                    costs = self.last_backtest_settings
                    note = (f"保有 {hold_ret:+.2f}%    /    戦略との差（戦略 − 保有） {gap:+.2f} ポイント\n"
                            f"保有は最初に買い、最後に売ります。片道ごとにテイカー手数料 "
                            f"{costs['fee_rate'] * 100:g}% とスリッページ {costs['slippage_pct']:g}% を反映しています。")
        for ln in lines:
            caption = ln.name + ("（USD）" if ln.name in ("戦略", "買って保有") else "")
            label(self.legend, "●  " + caption, color=ln.color, size=13, bold=True).pack(side="left", padx=(0, self.p(20)))
        label(self.legend, "マウスで値を確認", size=12, color=C["muted"]).pack(side="right")
        self.chart.set_lines(lines, baseline=baseline, percent=percent, markers=markers)
        self.chart_note.configure(text=note)

    def _render_optimization_scatter(self):
        canvas = self.opt_scatter_canvas
        canvas.delete("all")
        w, h = canvas.winfo_width(), canvas.winfo_height()
        rows = self.optimization_rows[:500]
        if not rows or w < self.p(200):
            return
        p = self.p
        selected = self._selected_optimization_index()
        pairs = [(float(r["metrics"].get("max_drawdown_pct", 0)),
                  float(r["metrics"].get("total_return_pct", 0))) for r in rows]
        xmin, xmax = min(x for x, _ in pairs), max(x for x, _ in pairs)
        ymin, ymax = min(y for _, y in pairs), max(y for _, y in pairs)
        if xmin == xmax:
            xmin, xmax = xmin-.5, xmax+.5
        if ymin == ymax:
            ymin, ymax = ymin-.5, ymax+.5
        left, right, top, bottom = p(75), w-p(38), p(38), h-p(35)
        canvas.create_text(0, p(12), text="縦   総リターン　 /　横   最大の落ち込み",
                           anchor="w", fill=C["muted"], font=font(self, 13))
        for i in range(5):
            f = i / 4
            y = bottom - (bottom-top)*f
            x = left + (right-left)*f
            canvas.create_line(left, y, right, y, fill=C["border"], dash=(3, 4))
            canvas.create_line(x, top, x, bottom, fill=C["border"], dash=(3, 4))
            canvas.create_text(left-p(8), y, anchor="e", fill=C["muted"], font=font(self, 12),
                               text=f"{ymin+(ymax-ymin)*f:.1f}%")
            canvas.create_text(x, bottom+p(15), fill=C["muted"], font=font(self, 12),
                               text=f"{xmin+(xmax-xmin)*f:.1f}%")
        for i in sorted(range(len(rows)), key=lambda k: k == selected):
            xv, yv = pairs[i]
            x = left + (right-left)*(xv-xmin)/(xmax-xmin)
            y = bottom - (bottom-top)*(yv-ymin)/(ymax-ymin)
            r = p(6 if selected == i else 4)
            shape = canvas.create_oval(x-r, y-r, x+r, y+r, fill=C["warning"] if selected == i else C["accent"],
                                       outline=C["panel"])
            canvas.tag_bind(shape, "<Button-1>", lambda _, j=i: self._focus_trial(j))

    def _focus_trial(self, index):
        key = f"opt::{index+1}"
        self.opt_results_tree.selection_set(key)
        self.opt_results_tree.see(key)

    def _entry_marker_style(self, direction: str) -> dict[str, str]:
        direction_lower = str(direction or "").strip().lower()
        if direction_lower in {"-1", "short", "sell"} or "short" in direction_lower:
            return {"kind": "triangle_down", "color": C["warning"], "text": "S", "legend": "空売り"}
        return {"kind": "triangle_up", "color": C["success"], "text": "L", "legend": "買い"}

    def _exit_marker_style(self, exit_reason: str, pnl_pct: float) -> dict[str, str]:
        reason = str(exit_reason or "").strip()
        reason_lower = reason.lower()
        reason_tokens = {token for token in re.split(r"[^a-z0-9]+", reason_lower) if token}

        if "期間終了" in reason or "満期終了" in reason or "period end" in reason_lower or "session end" in reason_lower:
            return {"kind": "square", "color": C["muted"], "text": "END", "legend": "期間終了"}
        if (
            "ロスカット" in reason
            or "DD停止" in reason
            or "強制" in reason
            or "drawdown" in reason_lower
            or "dd stop" in reason_lower
            or "forced" in reason_lower
            or "liquidation" in reason_lower
        ):
            return {"kind": "star", "color": C["danger"], "text": "CUT", "legend": "強制決済"}
        if (
            "損切" in reason
            or "stop loss" in reason_lower
            or "loss cut" in reason_lower
            or "stop_loss" in reason_lower
            or "sl" in reason_tokens
        ):
            return {"kind": "circle", "color": C["danger"], "text": "SL", "legend": "損切り"}
        if (
            "利確" in reason
            or "take profit" in reason_lower
            or "profit target" in reason_lower
            or "take_profit" in reason_lower
            or "tp" in reason_tokens
        ):
            return {"kind": "diamond", "color": C["success"], "text": "TP", "legend": "利確"}
        if "シグナル" in reason or "signal" in reason_lower:
            return {"kind": "square", "color": C["accent_soft"], "text": "SIG", "legend": "シグナル決済"}
        return {
            "kind": "circle",
            "color": C["success"] if float(pnl_pct or 0.0) > 0 else C["danger"],
            "text": "OUT",
            "legend": "決済",
        }

    def _build_trade_markers(self) -> list[dict[str, object]]:
        markers: list[dict[str, object]] = []
        trades = list(self.last_trades or [])
        if not trades:
            return markers

        max_markers = 140
        step = max(1, math.ceil(len(trades) / max_markers))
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
        self._load_algo_from_path(path)

    def _choose_csv_file(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="OHLCV CSVを選択",
            filetypes=[("CSV", "*.csv"), ("All", "*.*")],
        )
        if not path:
            return
        self._load_csv_from_path(path)

    def _choose_btc_csv_file(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="条件に使う BTC の OHLCV CSV を選択",
            filetypes=[("CSV", "*.csv"), ("All", "*.*")],
        )
        if not path:
            return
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
        if self.is_sample_data:
            messagebox.showinfo("先に価格データを選択", "人工データを売買する銘柄の CSV に変更してください。", parent=self)
            return
        try:
            if self.csv_path is None:
                load_ohlcv_csv(path)
                data = None
            else:
                data = load_dual_csv_data(str(self.csv_path), str(path))
                if data.empty:
                    raise ValueError("共通する日時がありません。期間と時間足を確認してください。")
        except Exception as exc:
            messagebox.showerror("BTC CSV読込失敗", str(exc), parent=self)
            return
        self.btc_csv_path = path
        if data is None:
            self.btc_file.display(path)
            self._update_badges()
            self._set_status("BTC の CSV を読み込みました。次に、売買する銘柄の CSV を選んでください。")
        else:
            self._accept_data(self.csv_path, data)

    def _clear_btc_csv(self) -> None:
        if self.btc_csv_path is None:
            self.btc_file.display()
            return
        try:
            data = load_ohlcv_csv(self.csv_path) if self.csv_path else None
        except Exception as exc:
            messagebox.showerror("元の価格データを読み込めません", str(exc), parent=self)
            return
        self.btc_csv_path = None
        self.btc_file.display()
        if data is not None:
            self._accept_data(self.csv_path, data)
        else:
            self._update_badges()
        self._set_status("条件用の BTC を外しました。")

    def _algo_needs_btc(self) -> bool:
        code = self.algo_code or ""
        mode = re.search(r"^REQUIRED_DATA_MODE\s*=\s*[\"']dual_csv[\"']", code, re.M)
        cols = re.search(r"^REQUIRED_COLUMNS\s*=\s*\[[^\]]*[\"']btc_close[\"']", code, re.M)
        return bool(mode or cols)

    def _open_download_dialog(self) -> None:
        initial_dir = self.csv_path.parent if self.csv_path is not None else None

        def _on_saved(path: Path) -> None:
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
            try:
                code = path.read_text(encoding="utf-8-sig")
            except UnicodeDecodeError:
                code = path.read_text(encoding="cp932")
            if not code.strip():
                raise ValueError("ファイルが空です。売買戦略のコードを選んでください。")
            compile(code, path.name, "exec")
        except Exception as exc:
            messagebox.showerror("アルゴ読込失敗", str(exc), parent=self)
            return

        try:
            param_defs = parse_params_from_code(code)
        except Exception as exc:
            messagebox.showerror("PARAM解析失敗", str(exc), parent=self)
            return

        self._clear_result()
        self.algo_path = path
        self.algo_code = code
        self.param_defs = param_defs
        self.algo_file.display(path)
        self._rebuild_param_controls()
        self.btc_fold.set_open(self._algo_needs_btc() or bool(self.btc_csv_path))
        lev_note = self._apply_leverage_recommendation(code)
        self._update_badges()
        if lev_note:
            self.margin_fold.set_open(True)
        self._set_status(f"戦略を読み込みました。調整できる項目は {len(param_defs)} 件です。{lev_note}")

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

        if df_data.empty:
            messagebox.showerror("データがありません", "期間と時間足が重なる CSV を選んでください。", parent=self)
            return
        self._accept_data(path, df_data)

    def _setting_vars(self):
        return (self.initial_capital_var, self.position_size_var, self.tp_pct_var, self.sl_pct_var,
                self.exit_mode_var, self.allow_short_var, self.fee_rate_var, self.maker_fee_var,
                self.slippage_var, self.lev_mode_var, self.leverage_var, self.funding_rate_var)

    def _signature(self):
        return tuple(v.get() for v in (*self._setting_vars(), *self.param_value_vars.values()))

    def _show_override(self, text):
        # Keep the applied strategy settings visible at any scroll position.
        self.override_text.configure(text=text)
        self.override_text.pack(before=self.run_hint, fill="x", padx=self.p(20), pady=(self.p(9), 0))

    def _refresh_overrides(self):
        try:
            overrides = strategy_overrides(self._collect_param_values(), self.exit_mode_var.get())
        except (TypeError, ValueError, OverflowError):
            self._show_override("戦略パラメータの入力値を確認してください。")
            return
        for name, item in self.base_fields.items():
            if name in overrides:
                item.master.grid_remove()
            else:
                item.master.grid()
        if "short" in overrides:
            self.short_check.pack_forget()
        else:
            self.short_check.pack(anchor="w")
        if overrides:
            self._show_override("戦略のパラメータを優先\n" + "  /  ".join(overrides.values()))
        else:
            self.override_text.pack_forget()

    def _settings_changed(self, *_):
        self._revision += 1
        self._refresh_overrides()
        if self.last_backtest_result is not None:
            changed = self._signature() != self._run_signature
            if changed:
                self.changed_label.pack(fill="x", before=self.metrics, pady=(0, self.p(12)))
            else:
                self.changed_label.pack_forget()
        if self.optimization_rows:
            self.opt_note.configure(text="条件を変更しました。以下は変更前に計算した候補です。", fg=C["warning"])

    def _clear_result(self):
        """A different input must never inherit a previous run's exports or labels."""
        self._revision += 1
        self.last_backtest_result = self.last_backtest_metrics = self.last_backtest_settings = None
        self.last_trades = []
        self.last_equity_df = pd.DataFrame(columns=["time", "equity"])
        self.last_drawdown_df = pd.DataFrame(columns=["time", "drawdown_pct"])
        self.last_price_df = pd.DataFrame(columns=["time", "close"])
        self.last_hodl_df = pd.DataFrame(columns=["time", "equity"])
        self.chart.set_lines([])
        self.preview_chart.set_lines([])
        self._preview_data_id = None
        self.changed_label.pack_forget()
        self._run_signature = None
        self.optimization_rows = []
        self.opt_report.pack_forget()
        self.opt_summary_vars["count"].set("")
        self.report.pack_forget()
        self.pages["backtest"].top()
        self.plot_kind = "equity"
        self._show_details("trades")

    def _has_data(self):
        return self.df_data is not None and not self.df_data.empty

    def _has_pending_path(self):
        return any(item.var.get() != item._path for item in (self.algo_file, self.csv_file, self.btc_file))

    def _update_badges(self, *_):
        algo = self.algo_path is not None and bool(self.algo_code.strip())
        data = self._has_data()
        need_btc = self._algo_needs_btc()
        btc_missing = need_btc and (not data or "btc_close" not in self.df_data.columns)
        idle = self._job is None
        pending = self._has_pending_path()
        ready = algo and data and not btc_missing and not pending
        if not idle:
            hint = "計算中です。完了までお待ちください。"
        elif pending:
            hint = "入力したパスを「読込」で確定してください。"
        elif not algo:
            hint = "売買戦略を選んでください。"
        elif not data:
            hint = "価格データを選んでください。"
        elif btc_missing:
            hint = "条件用の BTC データが必要です。"
        else:
            hint = "人工データで検証します。" if self.is_sample_data else "準備完了    Ctrl + Enter でも実行できます。"
        mismatch = bar_hint(self.algo_code, self._bar_minutes) if ready and len(self.df_data) > 1 else ""
        if mismatch and idle:
            hint = mismatch
        self.run_hint.configure(text=hint, fg=C["warning"] if mismatch else C["accent_soft"] if ready else C["muted"])
        self.run_button.configure(state="normal" if idle and ready else "disabled",
                                  text="バックテスト実行" if idle else "計算中…")
        self.opt_context.configure(text=(
            f"{self.algo_path.name}   /   {self._data_label()}" if ready else hint))
        self._update_opt_hint()
        self.btc_clear.configure(state="normal" if self.btc_csv_path and idle else "disabled")
        self.demo_button.configure(state="normal" if idle and not pending and not self.btc_csv_path else "disabled")
        for item in self.example_buttons:
            item.configure(state="normal" if idle and not pending else "disabled")
        if algo or data or self.btc_csv_path:
            self.reset_demo.configure(text="見本を終了" if self.is_sample_data else "入力を解除",
                                      state="normal" if idle else "disabled")
            self.reset_demo.pack(side="right")
        else:
            self.reset_demo.pack_forget()
        if self.last_backtest_result is not None:
            self.home.pack_forget()
            self.report.pack(fill="x")
            return

        self.home.pack(fill="x")
        if not algo and not data:
            self.preview.pack_forget()
            self.intro.pack(fill="x", pady=(0, self.p(17)))
            self.hero.pack(fill="x", pady=(0, self.p(18)))
            self.library.pack_forget()
            self.library.pack(fill="x")
            return

        self.intro.pack_forget()
        self.hero.pack_forget()
        self.library.pack_forget()
        self.preview.pack(fill="x")
        if not algo:
            title, desc = "価格データを読み込みました", "検証する戦略を選びます。下の付属戦略も使えます。"
            action, handler = "売買戦略を選択", self._choose_algo_file
            self.library.pack(fill="x")
        elif not data:
            title, desc = "次に、価格データを選びます", f"{self.algo_path.name} を読み込みました。手持ちの CSV を選ぶか、取引所から公開データを取得できます。"
            action, handler = "CSV を選択", self._choose_csv_file
        elif btc_missing:
            title, desc = "BTC のデータが必要です", "条件として使う BTC の CSV を同じ時間足・期間で指定してください。"
            action, handler = "BTC の CSV を選択", self._choose_btc_csv_file
        else:
            title, desc = "検証の準備ができました", f"{self.algo_path.name} を下の価格データで試します。設定を確認してバックテストを実行してください。"
            action, handler = "バックテスト実行", self._start_backtest
        self.ready_title.configure(text=title if idle else "検証中です")
        self.ready_hint.configure(text=desc if idle else "検証が終わると、この場所に結果を表示します。")
        self.ready_action.configure(text=action, command=handler, state="normal" if idle and not pending else "disabled")
        if data:
            self.preview_name.configure(text=f"終値   /   {self._data_label()}   /   {self.data_info_var.get()}")
            self.preview_name.pack(fill="x", pady=(self.p(22), self.p(6)))
            self.preview_chart.pack(fill="x")
            if getattr(self, "_preview_data_id", None) != id(self.df_data):
                self._preview_data_id = id(self.df_data)
                self.preview_chart.set_lines([Line.read(build_price_df(self.df_data), "close", "終値", C["price"])])
        else:
            self.preview_name.pack_forget()
            self.preview_chart.pack_forget()

    def _choose_example(self, filename):
        self._load_algo_from_path(str(EXAMPLES / filename))
        if self.algo_path == EXAMPLES / filename:
            self._show_inputs()

    def _run_demo(self):
        if self.algo_path or self.btc_csv_path or self._has_data() or self._job is not None or self._has_pending_path():
            return
        sample = EXAMPLES / "sma_cross_example.py"
        self._load_algo_from_path(str(sample))
        if self.algo_path != sample:
            return
        self.btc_csv_path = None
        self.btc_file.display()
        self.btc_fold.set_open(False)
        self.is_sample_data = True
        self._accept_data(None, demo_prices())
        self._start_backtest()

    def _end_demo(self):
        if self._job is not None:
            return
        if not self.is_sample_data and not messagebox.askokcancel(
            "入力を解除", "ファイルの選択と画面の結果をクリアします。元のファイルと共通設定は残ります。", parent=self
        ):
            return
        was_demo = self.is_sample_data
        self.is_sample_data = False
        self.algo_path = self.btc_csv_path = self.csv_path = self.df_data = None
        self.algo_code = ""
        self.param_defs = []
        self._clear_result()
        for item in (self.algo_file, self.csv_file, self.btc_file):
            item.display()
        self.data_info_var.set("")
        self.data_info.pack_forget()
        self._rebuild_param_controls()
        self._update_badges()
        self._show_page("backtest")
        self.inputs.top()
        self._set_status("見本を終了しました。新しいファイルを選べます。" if was_demo else "入力を解除しました。")

    def _accept_data(self, path, data):
        self._clear_result()
        self.csv_path, self.df_data = path, data
        self.is_sample_data = path is None
        minutes = self._bar_minutes = estimate_bar_minutes(data)
        self.csv_file.display(path, alias="見本の人工データ" if self.is_sample_data else "")
        self.btc_file.display(self.btc_csv_path)
        self.data_info.pack(fill="x", pady=(self.p(6), 0), before=self.download_link)
        period = f"{minutes // 60}時間足" if minutes % 60 == 0 else f"{minutes}分足"
        start, end = data.index.min(), data.index.max()
        self.data_info_var.set(f"{len(data):,} 本   /   {period}" + ("   /   BTC 条件あり" if self.btc_csv_path else "") +
                               f"\n{start:%Y/%m/%d %H:%M}  –  {end:%Y/%m/%d %H:%M}")
        self._update_badges()
        self._set_status(f"{self._data_label()} を読み込みました。")

    def _update_opt_hint(self, *_):
        ok = self._job is None and bool(self.algo_code) and self._has_data() and not self._has_pending_path()
        ok = ok and (not self._algo_needs_btc() or "btc_close" in self.df_data.columns)
        selected = sum(v.get() for v in self.opt_enabled_vars.values())
        if not ok:
            text = "先に検証の入力を完了してください。" if self._job is None else "計算中です。"
        elif not selected:
            text = "試す項目にチェックを入れてください。"
        else:
            text = f"{selected} 項目を変えて成績を比べます。"
        self.opt_hint.configure(text=text)
        self.opt_button.configure(state="normal" if ok and selected else "disabled")

    def _rebuild_param_controls(self):
        p = self.p
        for parent in (self.param_frame, self.opt_frame):
            for child in parent.winfo_children():
                child.destroy()
        for category in (self.param_value_vars, self.opt_enabled_vars, self.opt_min_vars,
                         self.opt_max_vars, self.opt_step_vars):
            category.clear()
        self.param_fold.pack_forget()
        if not self.param_defs:
            text = "この戦略に調整項目はありません。" if self.algo_code else "戦略を選ぶと、調整できる項目が表示されます。"
            label(self.opt_frame, text, color=C["muted"], wrap=True).pack(fill="x")
            self._update_opt_hint()
            self._refresh_overrides()
            return
        self.param_fold.title = f"戦略のパラメータ   {len(self.param_defs)} 項目"
        self.param_fold.set_open(False)
        self.param_fold.pack(fill="x", before=self.base_settings)
        self.param_frame.grid_columnconfigure(0, weight=1)
        self.opt_frame.grid_columnconfigure(0, weight=4, uniform="opt")
        for col, name in enumerate(("項目", "最小", "最大", "刻み")):
            if col:
                self.opt_frame.grid_columnconfigure(col, weight=2, uniform="opt")
            label(self.opt_frame, name, color=C["muted"], size=13).grid(row=0, column=col, sticky="w", padx=p(4))
        for i, spec in enumerate(self.param_defs, start=1):
            name = str(spec["name"])
            title = str(spec.get("label") or name)
            default, kind = spec.get("default"), spec.get("type", "float")
            param = self.param_frame
            number = kind in {"int", "float"}
            var = tk.BooleanVar(value=bool(default)) if kind == "bool" else tk.StringVar(value=str(default))
            self.param_value_vars[name] = var
            var.trace_add("write", self._settings_changed)
            caption = frame(param)
            caption.grid(row=i, column=0, sticky="ew", padx=(0, p(9)), pady=p(6))
            label(caption, title, wrap=True).pack(fill="x")
            if number:
                label(caption, f"{spec.get('min', default)} ～ {spec.get('max', default)}", size=12,
                      color=C["muted"], wrap=True).pack(fill="x")
            if kind == "bool":
                entry = ttk.Checkbutton(param, variable=var)
            elif kind == "options":
                entry = ttk.Combobox(param, values=list(spec.get("options") or []), textvariable=var,
                                     state="readonly", width=11)
                self._block_combo_wheel(entry)
            else:
                entry = ttk.Entry(param, textvariable=var, width=11)
                entry.bind("<Control-a>", self._select_all_entry)
            entry.grid(row=i, column=1, sticky="e", pady=p(6))
            enabled = tk.BooleanVar(value=False)
            self.opt_enabled_vars[name] = enabled
            enabled.trace_add("write", self._update_opt_hint)
            box = frame(self.opt_frame)
            box.grid(row=i, column=0, sticky="ew", padx=(0, p(6)), pady=p(5))
            check = ttk.Checkbutton(box, variable=enabled)
            check.pack(side="left")
            caption = label(box, title, size=13, wrap=True, cursor="hand2")
            caption.pack(side="left", fill="x", expand=True)
            caption.bind("<Button-1>", lambda _, btn=check: btn.invoke())
            if number:
                for col, (values, key) in enumerate(((self.opt_min_vars, "min"), (self.opt_max_vars, "max"),
                                                      (self.opt_step_vars, "step")), 1):
                    item = tk.StringVar(value=str(spec.get(key, 1 if key == "step" else default)))
                    values[name] = item
                    field = ttk.Entry(self.opt_frame, textvariable=item, width=1)
                    field.grid(row=i, column=col, padx=p(4), pady=p(5), sticky="ew")
            else:
                text = "全選択肢" if kind == "options" else "オンとオフ"
                label(self.opt_frame, text, size=13, color=C["muted"]).grid(row=i, column=1, columnspan=3, sticky="w")
        self._update_opt_hint()
        self._refresh_overrides()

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
            elif ptype in {"int", "float"}:
                params[name] = input_number(raw, spec.get("label") or name, integer=ptype == "int")
            elif ptype == "options":
                params[name] = str(raw)
            else:
                params[name] = raw
        return params

    def _collect_backtest_settings(self) -> dict[str, object]:
        maker = self.maker_fee_var.get().strip()
        lev = self.lev_mode_var.get()
        leverage = 1
        funding = 0
        if lev != LEV_SPOT:
            leverage = input_number(self.leverage_var.get(), "レバレッジ倍率", positive=True)
            if leverage < 1:
                raise ValueError("レバレッジ倍率は 1 以上にしてください。")
            funding = input_number(self.funding_rate_var.get() or "0", "資金調達率")
        return {
            "initial_capital": input_number(self.initial_capital_var.get(), "初期資産", positive=True),
            "position_size_pct": input_number(self.position_size_var.get(), "建玉比率", positive=True),
            "tp_pct": input_number(self.tp_pct_var.get(), "利確", nonnegative=True),
            "sl_pct": input_number(self.sl_pct_var.get(), "損切り", nonnegative=True),
            "fee_rate": input_number(self.fee_rate_var.get(), "テイカー手数料率", nonnegative=True),
            "maker_fee_rate": input_number(maker, "メイカー手数料率", nonnegative=True) if maker else None,
            "slippage_pct": input_number(self.slippage_var.get() or "0", "スリッページ", nonnegative=True),
            "exit_mode": self.exit_mode_var.get(),
            "allow_short": bool(self.allow_short_var.get()),
            "lev_mode": lev,
            "leverage": leverage,
            "funding_rate": funding,
        }

    def _validate_engine_ready(self) -> bool:
        if self._has_pending_path():
            messagebox.showwarning("パスの確認", "入力中のパスを読み込むか、入力欄を閉じてください。", parent=self)
            return False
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

    def _start_backtest(self):
        self._run_backtest(background=True)

    def _run_backtest(self, *, background=False) -> None:
        if self._job is not None or not self._validate_engine_ready():
            return
        try:
            params = self._collect_param_values()
            settings = self._collect_backtest_settings()
        except ValueError as exc:
            messagebox.showerror("入力を確認してください", str(exc), parent=self)
            return
        data, code = self.df_data, self.algo_code

        def work(_stop, _report):
            return compute_backtest(code, data, params, settings)

        def finish(payload):
            self._render_backtest_result(*payload, params, settings)
            self._set_status("バックテスト完了" + ("    /    見本の人工データを使用" if self.is_sample_data else ""))

        self._show_page("backtest")
        self.pages["backtest"].top()
        if background:
            self._submit_job("バックテスト", work, finish)
        else:
            try:
                finish(work(None, None))
            except Exception as exc:
                messagebox.showerror("バックテスト失敗", str(exc), parent=self)
                self._set_status("バックテスト失敗")

    def _close_app(self):
        if self._job:
            self._job.set()
        self.destroy()

    def _stop_search(self):
        if self._job:
            self._job.set()
            self.stop_button.configure(state="disabled")
            self._set_status("計算中の候補が終わり次第、最適化を停止します。")

    def _submit_job(self, name, work, finish):
        """Only data and a queue cross the thread boundary. Tk stays on the main thread."""
        if self._job is not None:
            return
        cancel = threading.Event()
        self._job = cancel
        revision = self._revision
        events = queue.SimpleQueue()

        def run():
            try:
                result = work(cancel, lambda s: events.put(("progress", s)))
                events.put(("ok", result))
            except Exception as exc:
                events.put(("error", str(exc) or type(exc).__name__))

        def poll():
            if revision != self._revision or self._has_pending_path():
                cancel.set()
            while True:
                try:
                    status, value = events.get_nowait()
                except queue.Empty:
                    self.after(65, poll)
                    return
                if status == "progress":
                    self.opt_summary_vars["count"].set(value)
                    if not cancel.is_set():
                        self._set_status(f"{name}を実行中    {value}")
                    continue
                break
            self._job = None
            self.progress.stop()
            self.progress.pack_forget()
            self.stop_button.pack_forget()
            self._update_badges()
            if cancel.is_set():
                self.opt_summary_vars["count"].set("")
                self._set_status(f"{name}を停止しました。" if revision == self._revision else
                                 "実行中に条件が変わりました。新しい条件でもう一度実行してください。")
            elif status == "error":
                self.opt_summary_vars["count"].set("")
                self._set_status(f"{name}を完了できませんでした。")
                messagebox.showerror(f"{name}を完了できませんでした", value, parent=self)
            else:
                finish(value)

        self._update_badges()
        self._set_status(f"{name}を実行中…")
        self.progress.pack(fill="x", side="bottom")
        self.progress.start(16)
        threading.Thread(target=run, name="backtest-lab-worker", daemon=True).start()
        self.after(50, poll)

    def _render_backtest_result(self, result: dict, metrics: dict, params: dict, settings: dict) -> None:
        trades = list(result.get("trades") or [])
        self.last_backtest_result = dict(result)
        self.last_backtest_metrics = dict(metrics)
        self.last_backtest_settings = dict(settings)
        self.last_trades = trades
        self.last_equity_df = coerce_equity_df(result)
        self.last_drawdown_df = build_drawdown_df(self.last_equity_df)
        self.last_price_df = build_price_df(self.df_data)
        self.last_hodl_df = build_hodl_df(
            self.last_price_df, float(metrics["initial_capital"]),
            fee_rate=settings["fee_rate"], slippage_pct=settings["slippage_pct"],
        )
        self._run_signature = self._signature()
        self.changed_label.pack_forget()
        for _, key, fmt in SUMMARY_METRICS:
            self.backtest_metric_vars[key].set(format_metric(metrics.get(key, 0.0), fmt))
        self.backtest_metric_vars["win_rate"].set(f"{metrics.get('win_rate', 0.0):.1f}%")
        self.backtest_meta_vars["trades"].set(f"{int(metrics.get('total_trades', len(trades))):,} 回")
        self.backtest_meta_vars["capital"].set(format_metric(metrics.get("final_capital", 0), "money"))
        change = float(metrics.get("total_return_pct", 0.0))
        self.metric_values["total_return_pct"].configure(
            fg=C["success"] if change > 0 else (C["danger"] if change < 0 else C["text"]))
        self.metric_values["max_drawdown_pct"].configure(fg=C["warning"])
        self.report_title.configure(text="見本の検証結果  /  人工データ" if self.is_sample_data else "検証結果")
        start, end = self._backtest_period_labels()
        self.report_info.configure(text=f"{self.algo_path.name}    /    {self._data_label()}\n{start}  ～  {end}    ·    {len(self.df_data):,} 本")
        self.history_info.configure(text=f"実行順で直近 {min(len(trades), 200):,} 件を表示（全 {len(trades):,} 件）"
                                    if trades else "この期間に取引はありませんでした。")
        overrides = strategy_overrides(params, settings["exit_mode"])
        summary = [
            "成績",
            f"総リターン　{self.backtest_metric_vars['total_return_pct'].get()}",
            f"勝率　{self.backtest_metric_vars['win_rate'].get()}",
            f"取引回数　{self.backtest_meta_vars['trades'].get()}",
            f"最大の落ち込み　{self.backtest_metric_vars['max_drawdown_pct'].get()}",
            f"シャープレシオ　{self.backtest_metric_vars['sharpe'].get()}",
            f"プロフィットファクター（PF）　{self.backtest_metric_vars['profit_factor'].get()}",
            f"1取引あたりの期待値　{self.backtest_metric_vars['expected_value'].get()}%",
            f"初期資産　{metrics['initial_capital']:,.2f} USD",
            f"最終資産　{metrics['final_capital']:,.2f} USD",
            "", "入力と条件",
            f"売買戦略　{self.algo_path.name}",
            f"価格データ　{self._data_label()}",
            f"条件用 BTC　{self.btc_csv_path.name if self.btc_csv_path else 'なし'}",
            self.data_info_var.get(),
            overrides.get("size", f"建玉比率　{settings['position_size_pct']:g}%"),
            "決済モード　" + overrides.get("mode", str(settings["exit_mode"])),
            overrides.get("tp", f"利確　{settings['tp_pct']:g}%") + "    " + overrides.get("sl", f"損切り　{settings['sl_pct']:g}%"),
            overrides.get("short", "ショート可" if settings["allow_short"] else "ショート不可"),
            f"テイカー手数料率　{settings['fee_rate']:g}",
            f"メイカー手数料率　{settings['maker_fee_rate'] if settings['maker_fee_rate'] is not None else 'テイカーと同率'}",
            f"スリッページ　{settings['slippage_pct']:g}%",
            f"マージン　{settings['lev_mode']}",
        ]
        if settings["lev_mode"] != LEV_SPOT:
            summary += [f"レバレッジ　{settings['leverage']:g}倍", f"資金調達率　{settings['funding_rate']:g}% / 8時間"]
        if params:
            summary += ["", "戦略のパラメータ", *(f"{k}　{v}" for k, v in params.items())]
        self._fill_text(self.backtest_summary, "\n".join(summary))
        self.trades_tree.delete(*self.trades_tree.get_children())
        for i, trade in enumerate(trades[-200:]):
            dt = trade.get("exit_time") or trade.get("entry_time")
            side = str(trade.get("side") or trade.get("direction") or "")
            side = {"long": "買い", "short": "空売り"}.get(side.lower(), side)
            price = trade.get("exit_price") or trade.get("entry_price")
            price_text = f"{float(price):,.7g}" if price is not None else "—"
            pnl = float(trade.get("pnl_pct") or 0)
            reason = str(trade.get("exit_reason") or "—")
            self.trades_tree.insert("", "end", values=(pd.Timestamp(dt).strftime("%Y/%m/%d %H:%M") if dt else "—",
                                    side, price_text, f"{pnl:+.2f}%", reason), tags=("stripe",) if i % 2 else ())
        self._update_badges()
        self._show_page("backtest")
        self.pages["backtest"].top()
        self._render_backtest_charts()
        self.after_idle(self._fit_metric)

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
            else:
                integer = ptype == "int"
                label_name = str(spec.get("label") or name)
                lo = input_number(self.opt_min_vars[name].get(), f"{label_name}の最小値", integer=integer)
                hi = input_number(self.opt_max_vars[name].get(), f"{label_name}の最大値", integer=integer)
                step = input_number(self.opt_step_vars[name].get(), f"{label_name}の刻み", positive=True, integer=integer)
                if hi < lo:
                    raise ValueError(f"「{label_name}」の最小値が最大値を超えています。")
                if (hi-lo)/step > 10000:
                    raise ValueError(f"「{label_name}」の候補が多すぎます。刻みを大きくしてください。")
                values = numeric_grid_values(lo, hi, step, is_int=integer)

            if not values:
                values = [current]

            search_space[name] = values
            total *= max(1, len(values))

        return search_space, total

    def _run_optimization(self) -> None:
        if self._job is not None or not self._validate_engine_ready():
            return
        if not any(v.get() for v in self.opt_enabled_vars.values()):
            self._set_status("試す項目にチェックを入れてください。")
            return
        method = self.opt_method_var.get()
        target_label = self.opt_target_var.get()
        target_key = METRIC_OPTIONS[target_label]
        try:
            current_params = self._collect_param_values()
            settings = self._collect_backtest_settings()
            search_space, total = self._build_search_space(current_params)
            workers = input_number(self.opt_workers_var.get(), "並列数", positive=True, integer=True)
            if method == "grid":
                limit = input_number(self.opt_grid_limit_var.get(), "全組み合わせの上限", positive=True, integer=True)
                if total > limit:
                    raise ValueError(f"組み合わせが {total:,} 件あります。上限は {limit:,} 件です。\n"
                                     "試す範囲を絞るか、探索方法を random に切り替えてください。")
            else:
                total = input_number(self.opt_random_trials_var.get(), "無作為に試す回数", positive=True, integer=True)
        except (TypeError, ValueError) as exc:
            messagebox.showerror("最適化の設定を確認してください", str(exc), parent=self)
            return
        code, data = self.algo_code, self.df_data
        minutes = estimate_bar_minutes(data)

        def evaluate(params):
            # Never retain a full equity history for every candidate.
            bundle = _run_single_with_result(algo_code=code, df=data, params=params,
                                             bar_minutes=minutes, backtest_mode="通常（単一資産）",
                                             **settings)
            return bundle.get("metrics") if bundle else None

        def work(cancel, report):
            if method == "grid":
                candidates = (dict(zip(search_space, values)) for values in itertools.product(*search_space.values()))
            else:
                candidates = ({name: random.choice(items) for name, items in search_space.items()}
                              for _ in range(total))
            rows = []
            tested = 0
            with ThreadPoolExecutor(max_workers=min(workers, total)) as pool:
                pending = {}
                while not cancel.is_set():
                    for params in itertools.islice(candidates, workers - len(pending)):
                        pending[pool.submit(evaluate, params)] = params
                    if not pending:
                        break
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in done:
                        params = pending.pop(fut)
                        metrics = fut.result()
                        if metrics:
                            rows.append({"params": params, "metrics": metrics, "score": score_metric(metrics, target_key)})
                        tested += 1
                    report(f"{tested:,} / {total:,} 件")
                for fut in pending:
                    fut.cancel()
            return sorted(rows, key=lambda r: r["score"], reverse=True)

        def finish(rows):
            self.optimization_rows = rows
            self._render_optimization_rows()
            self.opt_summary_vars["count"].set(f"{len(rows):,} 件")
            if not rows:
                self.opt_report.pack_forget()
                self._set_status("計算できた候補がありません。同じ設定でバックテストを実行して確認してください。")
                return
            self.opt_report.pack(fill="x")
            self.opt_note.configure(text=f"評価指標　{target_label}    /    成功 {len(rows):,} 件、失敗 {total-len(rows):,} 件"
                                    + ("    /    上位 500 件を表示" if len(rows) > 500 else ""), fg=C["muted"])
            self.update_idletasks()
            pane = self.pages["opt"]
            pane.surface.yview_moveto(max(0, (self.opt_report.winfo_y() - self.p(10)) /
                                              (pane.body.winfo_height()+pane.px*2)))
            self._set_status(f"最適化が完了しました。{len(rows):,} 件の候補を評価しました。")

        self.opt_summary_vars["count"].set("計算中…")
        self.stop_button.configure(state="normal")
        self.stop_button.pack(side="left", padx=self.p(10))
        self._submit_job("最適化", work, finish)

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
            self.opt_results_tree.selection_set("opt::1")
            self.opt_results_tree.focus("opt::1")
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

        lines = ["選択した条件", *(f"{key}　{value}" for key, value in row["params"].items())]
        self._fill_text(self.opt_detail, "\n".join(lines))
        selected_index = self._selected_optimization_index()
        rank_index = (selected_index + 1) if selected_index is not None else 0
        best_ret = float(row.get("metrics", {}).get("total_return_pct", 0.0) or 0.0)
        best_dd = float(row.get("metrics", {}).get("max_drawdown_pct", 0.0) or 0.0)
        self.opt_scatter_var.set(f"{rank_index} 位　総リターン {best_ret:+.2f}%    /    最大の落ち込み {best_dd:.2f}%")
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

        self._show_inputs()
        self.param_fold.set_open(True)
        self.update_idletasks()
        self.inputs.reveal(self.param_fold.toggle)
        self._set_status("選択した値を反映しました。バックテストを実行すると結果が更新されます。")

    def _default_chart_slug(self) -> str:
        if self.algo_path is not None and str(self.algo_path.stem).strip():
            return str(self.algo_path.stem).strip()
        return "bot_engine"

    def _data_label(self) -> str:
        if self.is_sample_data:
            return "人工データ_1時間足"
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
                "- Backtest Lab から読み込める形式にしたい",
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
                "",
            )
        self._set_status("仕様書の要望と制約を入力例に戻しました。")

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
        title = str(self.spec_title_var.get() or "").strip() or "売買戦略の仕様書"
        target_file = str(self.spec_target_file_var.get() or "").strip() or "new_strategy.py"
        request_summary = str(self.spec_request_var.get() or "").strip() or "Backtest Lab 互換の新規ファイルを作成したい"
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
            f"- 想定用途: Backtest Lab で扱うファイル / アルゴ仕様",
            "",
            "## 現在のコンテキスト",
            f"- 参考アルゴ: `{self.algo_path.name}`" if self.algo_path is not None else "- 参考アルゴ: 未読込",
            f"- 参考CSV: `{self.csv_path.name}`" if self.csv_path is not None else ("- 参考データ: 人工データ（見本）" if self.is_sample_data else "- 参考CSV: 未読込"),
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
                f"- テイカー手数料率: {current_settings['fee_rate']}",
                f"- メイカー手数料率: {current_settings['maker_fee_rate'] or 'テイカーと同率'}",
                f"- スリッページ (%): {current_settings['slippage_pct']}",
                f"- 決済モード: {current_settings['exit_mode']}",
                f"- ショート許可: {current_settings['allow_short']}",
                f"- マージン: {current_settings['lev_mode']}",
            ]
        )

        if current_settings["lev_mode"] != LEV_SPOT:
            lines.extend([f"- レバレッジ: {current_settings['leverage']}",
                          f"- 資金調達率 (%/8h): {current_settings['funding_rate_pct_per_8h']}"])
        if self.btc_csv_path:
            lines.append(f"- 条件用の BTC: {self.btc_csv_path.name}")
        if self.override_text.winfo_manager():
            lines.append("- 上の共通設定に優先する戦略の指定　" + self.override_text["text"].split("\n")[-1])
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
        if self.last_backtest_metrics and self._run_signature != self._signature():
            lines.append("- 条件変更後の検証はまだ行っていません。")
        elif self.last_backtest_metrics:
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
                "- Python ファイルを作る場合は、Backtest Lab から読み込める構成を優先してください。",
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
        if getattr(self, "page", None) == "spec":
            self.update_idletasks()
            self.pages["spec"].surface.yview_moveto(1)
        self._set_status("仕様書の下書きを作成しました。")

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
            label="終値",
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
        seen_legend: set[str] = {"終値"}
        show_text = len(markers) <= 32
        for marker in markers:
            try:
                xt = pd.Timestamp(marker.get("time"))
                yt = float(marker.get("value"))
            except Exception:
                continue
            legend = str(marker.get("legend", "") or "").strip()
            marker_name = marker_map.get(str(marker.get("kind", "circle")), "o")
            scatter_kwargs = {
                "color": str(marker.get("color", C["accent"])),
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
                    color=str(marker.get("color", C["accent"])),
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
        _format_history_axes(ax, mdates, mticker)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=0, ha="center")

        low = float(price_df["close"].min())
        high = float(price_df["close"].max())
        pad = (high - low) * 0.08 if abs(high - low) > 1e-9 else max(abs(high) * 0.05, 1.0)
        ax.set_ylim(low - pad, high + pad)

        period_from, period_to = self._backtest_period_labels()
        meta_parts = [self._data_label()[:65]]
        if period_from or period_to:
            meta_parts.append(f"{period_from or '?'} – {period_to or '?'}")
        fig.text(
            0.06,
            0.960,
            f"売買ポイント   /   {self._default_chart_slug()[:55]}",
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
        final_capital = float((self.last_backtest_metrics or {}).get("final_capital", initial_capital))
        period_from, period_to = self._backtest_period_labels()
        return _export_hodl_comparison_png(
            self.last_equity_df,
            list(self.last_trades or []),
            self.last_price_df.set_index("time")["close"],
            initial_capital,
            final_capital,
            symbol=self._data_label(),
            strategy_name=self._default_chart_slug(),
            pair=self._data_label(),
            timeframe="",
            period_from=period_from,
            period_to=period_to,
            fee_rate=self.last_backtest_settings["fee_rate"],
            slippage_pct=self.last_backtest_settings["slippage_pct"],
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
    if sys.platform == "win32":
        # Make Windows render text at the actual device resolution, not a scaled bitmap.
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
    app = BotEngineDesktopApp()
    app.mainloop()


if __name__ == "__main__":
    main()
