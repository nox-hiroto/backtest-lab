# -*- coding: utf-8 -*-
"""公開APIから OHLCV を取って CSV に保存する小窓（Tkinter）。

- 使うのはローソク足の公開エンドポイントだけ。APIキー・口座・注文には一切触れない。
- 取得は別スレッドで行い、画面は after() で結果を待つ（Tk は別スレッドから触れないため）。
- 保存した CSV は呼び出し側の on_saved(path) に渡し、そのまま読み込ませる。
"""
from __future__ import annotations

import queue
import threading
from datetime import date, timedelta
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import tkinter as tk
from typing import Callable

from app.market.market_data_download import (
    BYBIT_INTERVAL_MAP,
    EXCHANGE_CATEGORIES,
    EXCHANGE_SYMBOL_HINT,
    GATEIO_INTERVAL_MAP,
    HYPERLIQUID_INTERVAL_MAP,
    STEP0_EXCHANGE_OPTIONS,
    MarketDataError,
    build_csv_filename,
    fetch_market_data_range,
)

_INTERVALS = {
    "Bybit": list(BYBIT_INTERVAL_MAP),
    "Hyperliquid": list(HYPERLIQUID_INTERVAL_MAP),
    "Gate.io": list(GATEIO_INTERVAL_MAP),
}
_DEFAULT_SYMBOL = {"Bybit": "BTCUSDT", "Hyperliquid": "BTC", "Gate.io": "BTC_USDT"}


def _parse_date(text: str) -> date:
    return date.fromisoformat(str(text or "").strip())


class DataDownloadDialog(tk.Toplevel):
    def __init__(
        self,
        master: tk.Misc,
        *,
        on_saved: Callable[[Path], None],
        initial_dir: Path | None = None,
    ) -> None:
        super().__init__(master)
        self.title("公開データを取得")
        self.resizable(False, False)
        self.transient(master)
        self._on_saved = on_saved
        self._initial_dir = initial_dir
        self._results: queue.Queue = queue.Queue()
        self._busy = False

        today = date.today()
        self.exchange_var = tk.StringVar(value=STEP0_EXCHANGE_OPTIONS[0])
        self.category_var = tk.StringVar(value="linear")
        self.symbol_var = tk.StringVar(value=_DEFAULT_SYMBOL["Bybit"])
        self.interval_var = tk.StringVar(value="1時間")
        self.start_var = tk.StringVar(value=(today - timedelta(days=365)).isoformat())
        self.end_var = tk.StringVar(value=(today - timedelta(days=1)).isoformat())
        self.hint_var = tk.StringVar(value=EXCHANGE_SYMBOL_HINT["Bybit"])
        self.status_var = tk.StringVar(
            value="APIキー不要の公開ローソク足だけを取得します。国や地域によっては届かない取引所があります。"
        )

        body = ttk.Frame(self, padding=14)
        body.pack(fill="both", expand=True)

        def row(r: int, label: str, widget: tk.Widget) -> None:
            ttk.Label(body, text=label).grid(row=r, column=0, sticky="w", padx=(0, 10), pady=4)
            widget.grid(row=r, column=1, sticky="ew", pady=4)

        self.exchange_box = ttk.Combobox(
            body, textvariable=self.exchange_var, values=STEP0_EXCHANGE_OPTIONS, state="readonly", width=24
        )
        self.exchange_box.bind("<<ComboboxSelected>>", self._on_exchange_changed)
        row(0, "取引所", self.exchange_box)
        self.category_box = ttk.Combobox(body, textvariable=self.category_var, state="readonly", width=24)
        row(1, "種別", self.category_box)
        row(2, "シンボル", ttk.Entry(body, textvariable=self.symbol_var, width=26))
        ttk.Label(body, textvariable=self.hint_var, foreground="#888888").grid(
            row=3, column=1, sticky="w"
        )
        self.interval_box = ttk.Combobox(body, textvariable=self.interval_var, state="readonly", width=24)
        row(4, "足", self.interval_box)
        row(5, "開始日 (YYYY-MM-DD)", ttk.Entry(body, textvariable=self.start_var, width=26))
        row(6, "終了日 (YYYY-MM-DD)", ttk.Entry(body, textvariable=self.end_var, width=26))

        ttk.Label(body, textvariable=self.status_var, wraplength=360, justify="left").grid(
            row=7, column=0, columnspan=2, sticky="w", pady=(10, 6)
        )
        buttons = ttk.Frame(body)
        buttons.grid(row=8, column=0, columnspan=2, sticky="e")
        self.fetch_button = ttk.Button(buttons, text="取得して保存", command=self._start_fetch)
        self.fetch_button.pack(side="left", padx=(0, 8))
        ttk.Button(buttons, text="閉じる", command=self.destroy).pack(side="left")
        body.grid_columnconfigure(1, weight=1)

        self._on_exchange_changed()

    def _on_exchange_changed(self, _event: object = None) -> None:
        exchange = self.exchange_var.get()
        categories = [c for c in EXCHANGE_CATEGORIES.get(exchange, [""]) if c] or ["—"]
        self.category_box.configure(values=categories)
        self.category_var.set(categories[0])
        intervals = _INTERVALS.get(exchange, list(BYBIT_INTERVAL_MAP))
        self.interval_box.configure(values=intervals)
        if self.interval_var.get() not in intervals:
            self.interval_var.set("1時間" if "1時間" in intervals else intervals[0])
        self.symbol_var.set(_DEFAULT_SYMBOL.get(exchange, ""))
        self.hint_var.set(EXCHANGE_SYMBOL_HINT.get(exchange, ""))

    def _collect(self) -> dict | None:
        try:
            start = _parse_date(self.start_var.get())
            end = _parse_date(self.end_var.get())
        except ValueError:
            messagebox.showerror("日付の形式", "日付は 2025-01-31 の形で入力してください。", parent=self)
            return None
        if end < start:
            messagebox.showerror("期間", "終了日は開始日より後にしてください。", parent=self)
            return None
        category = self.category_var.get()
        return {
            "exchange_name": self.exchange_var.get(),
            "symbol": self.symbol_var.get().strip(),
            "category": "" if category == "—" else category,
            "interval_label": self.interval_var.get(),
            "start_date": start,
            "end_date": end,
        }

    def _start_fetch(self) -> None:
        if self._busy:
            return
        params = self._collect()
        if params is None:
            return
        self._busy = True
        self._params = params
        self.fetch_button.configure(state="disabled")
        self.status_var.set("取得中…（長い期間の短い足は時間がかかります）")

        def work() -> None:
            try:
                df = fetch_market_data_range(
                    **params, on_progress=lambda msg: self._results.put(("progress", msg))
                )
                self._results.put(("done", df))
            except MarketDataError as exc:
                self._results.put(("error", str(exc)))
            except Exception as exc:  # 通信エラーなど
                self._results.put(("error", f"{type(exc).__name__}: {exc}"))

        threading.Thread(target=work, daemon=True).start()
        self.after(150, self._poll)

    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self._results.get_nowait()
                if kind == "progress":
                    self.status_var.set(str(payload))
                    continue
                self._busy = False
                if self.winfo_exists():
                    self.fetch_button.configure(state="normal")
                if kind == "error":
                    self.status_var.set("取得できませんでした。")
                    messagebox.showerror("取得できませんでした", str(payload), parent=self)
                else:
                    self._save(payload)
                return
        except queue.Empty:
            pass
        if self._busy:
            self.after(150, self._poll)

    def _save(self, df) -> None:
        if df is None or df.empty:
            messagebox.showerror("取得できませんでした", "0件でした。", parent=self)
            return
        p = self._params
        default_name = build_csv_filename(
            p["exchange_name"], p["symbol"], p["category"], p["interval_label"], p["start_date"], p["end_date"]
        )
        save_path = filedialog.asksaveasfilename(
            parent=self,
            title="CSVを保存",
            initialfile=default_name,
            initialdir=str(self._initial_dir) if self._initial_dir else None,
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
        )
        if not save_path:
            self.status_var.set(f"{len(df):,} 本を取得しました（保存は取り消し）。")
            return
        out = df.reset_index()
        if "time" not in out.columns and len(out.columns):
            out = out.rename(columns={out.columns[0]: "time"})
        out.to_csv(save_path, index=False, encoding="utf-8-sig")
        self.status_var.set(f"保存しました: {Path(save_path).name}（{len(out):,} 行）")
        self._on_saved(Path(save_path))
