"""Regression checks for the local desktop UI and the PNG path used by the distribution."""
from __future__ import annotations

import tempfile
import time
import tkinter as tk
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from app.market import bot_engine_core as core
from app.market import bot_engine_desktop as desktop
from app.market.desktop_charts import Line, demo_prices, plot_indices, price_ticks


class ComparisonTest(unittest.TestCase):
    def test_row_numbers_cannot_be_converted_to_dates_in_1970(self):
        with self.assertRaisesRegex(ValueError, "日時"):
            core._hold_equity(pd.Series([200.0, 220.0]), 5000.0)

    def test_png_receives_the_same_dates_and_values_as_the_desktop(self):
        bars = demo_prices().iloc[[0, 3, 5, 800, 1439]]
        prices = desktop.build_price_df(bars)
        costs = dict(fee_rate=0.00075, slippage_pct=0.1)
        equity = desktop.build_hodl_df(prices, 10000.0, **costs)
        expected = bars.close / (bars.close.iloc[0] * 1.001) * 10000 * (1 - 0.00075)
        expected.iloc[-1] *= 0.999 * (1 - 0.00075)
        pd.testing.assert_series_equal(equity.set_index("time").equity, expected,
                                       check_names=False, check_freq=False)
        # Inspect the plotted lines immediately before the real PNG encoder.
        instance = SimpleNamespace(
            last_price_df=prices, last_equity_df=equity, last_hodl_df=equity,
            last_backtest_settings=costs,
            last_backtest_metrics={"initial_capital": 10000, "final_capital": 0},
            last_trades=[], _backtest_period_labels=lambda: ("2025-01-01", "2025-03-01"),
            _data_label=lambda: "Synthetic", _default_chart_slug=lambda: "SMA",
        )
        encode = core._png_bytes_note_hd

        def inspect(fig, bg):
            lines = fig.axes[0].lines[:2]
            self.assertIn("0.075%", lines[0].get_label())
            self.assertIn("0.1%", lines[0].get_label())
            self.assertEqual(len(lines), 2)
            for line in lines:
                np.testing.assert_array_equal(line.get_xdata(), bars.index.to_numpy())
                np.testing.assert_allclose(line.get_ydata(), expected.to_numpy())
            self.assertIn("-100.00%", [obj.get_text() for obj in fig.axes[1].texts])
            self.assertIn(f"{(expected.iloc[-1] / 10000 - 1) * 100:+.2f}%",
                          [obj.get_text() for obj in fig.axes[1].texts])
            return encode(fig, bg)

        with patch.object(core, "_png_bytes_note_hd", inspect), warnings.catch_warnings():
            # Linux without a CJK font falls back to DejaVu Sans.
            warnings.filterwarnings("ignore", message="Glyph .* missing from font")
            png = desktop.BotEngineDesktopApp._export_compare_chart_png_bytes(instance)
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual((int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")), (1920, 1080))

    def test_empty_and_zero_first_price(self):
        bars = demo_prices().iloc[:5].copy()
        bars.iloc[0, bars.columns.get_loc("close")] = 0
        self.assertTrue(desktop.build_hodl_df(desktop.build_price_df(bars), 10000).empty)
        self.assertTrue(desktop.build_hodl_df(pd.DataFrame(), 10000).empty)

    def test_price_reduction_preserves_high_low_and_endpoints(self):
        values = np.ones(326175)
        values[1612] = 10
        values[1613] = -20
        indices = plot_indices(values, 820)
        self.assertTrue({0, 1612, 1613, len(values)-1}.issubset(indices))
        self.assertTrue(np.all(np.diff(indices) > 0))
        self.assertLessEqual(len(indices), 2*820+2)
        self.assertGreater(len(price_ticks(9_501, 25_125)), 2)

    def test_date_precision_and_synthetic_ohlc(self):
        df = demo_prices()
        pd.testing.assert_frame_equal(df, demo_prices())
        self.assertTrue((df.high >= df[["open", "close"]].max(axis=1)).all())
        self.assertTrue((df.low <= df[["open", "close"]].min(axis=1)).all())
        line = Line.read(df.reset_index(), "close", "close", "blue")
        self.assertEqual(pd.Timestamp(line.time[0]), df.index[0])
        self.assertEqual(pd.Timestamp(line.time[-1]), df.index[-1])

    def test_settings_and_timeframes_are_explained_without_modifying_inputs(self):
        params = dict(TP_PCT=40, SL_PCT=5, DIRECTION="long", EXIT_MODE="tp_sl_or_signal")
        first = params.copy()
        labels = desktop.strategy_overrides(params, "TP/SL（利確・損切り）")
        self.assertIn("40%", labels["tp"])
        self.assertIn("5%", labels["sl"])
        self.assertIn("シグナル", labels["mode"])
        self.assertEqual(params, first)
        self.assertEqual(desktop.bar_hint("REQUIRED_TIMEFRAME = '4時間'", 240), "")
        self.assertIn("5分足", desktop.bar_hint("REQUIRED_TIMEFRAME = '4時間'", 5))
        self.assertEqual(desktop.bar_hint("nothing = 20", 60), "")

    def test_invalid_settings_are_not_silently_truncated(self):
        for value in ("NaN", "", "2.4", "-1", "inf"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "並列数"):
                desktop.input_number(value, "並列数", integer=True, positive=True)
        self.assertEqual(desktop.input_number("5.0", "期間", integer=True), 5)


class DesktopTest(unittest.TestCase):
    """Uses a withdrawn Tk root, never writes user preferences or contacts a data service."""

    @classmethod
    def setUpClass(cls):
        try:
            probe = tk.Tk()
        except tk.TclError as exc:
            raise unittest.SkipTest(f"Tk needs a display: {exc}") from exc
        probe.withdraw()
        probe.destroy()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        config = patch.object(desktop, "CONFIG_DIR", self.folder)
        config.start()
        self.addCleanup(config.stop)
        self.dialogs = []
        self.errors = []
        for name in ("showinfo", "showwarning", "showerror"):
            dialog = patch.object(desktop.messagebox, name, side_effect=lambda *a, **k: self.dialogs.append(a))
            dialog.start()
            self.addCleanup(dialog.stop)
        self.app = desktop.BotEngineDesktopApp()
        self.app.withdraw()
        self.app.report_callback_exception = lambda _, exc, tb: self.errors.append(exc)
        self.addCleanup(self.app.destroy)

    def flush(self):
        deadline = time.monotonic() + 30
        while self.app._job is not None and not self.errors:
            self.app.update()
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.005)
        self.app.update()
        self.assertFalse(self.errors, self.errors)
        self.assertFalse(self.dialogs, self.dialogs)

    def test_one_click_demo_results_and_reset(self):
        app = self.app
        self.assertTrue(app.run_button.instate(["disabled"]))
        app.demo_button.invoke()
        self.flush()
        self.assertTrue(app.is_sample_data)
        self.assertGreater(app.last_backtest_metrics["total_trades"], 0)
        self.assertIn("人工データ", app.report_title.cget("text"))
        self.assertIn("人工データ", app._build_spec_markdown())
        for key in ("equity", "price", "dd", "compare"):
            app._select_plot(key)
            self.assertEqual(len(app.chart.lines), 2 if key == "compare" else 1)
        np.testing.assert_array_equal(app.chart.lines[0].time, app.chart.lines[1].time)
        app.initial_capital_var.set("5000")
        self.assertEqual(app.changed_label.winfo_manager(), "pack")
        self.assertIn("条件変更後", app._build_spec_markdown())
        app._end_demo()
        self.flush()
        self.assertIsNone(app.last_backtest_metrics)
        self.assertFalse(app.is_sample_data)
        self.assertFalse(app._has_pending_path())
        self.assertTrue(app.run_button.instate(["disabled"]))
        self.assertFalse(list(self.folder.iterdir()))

    def test_completed_run_keeps_costs_and_detailed_metrics(self):
        app = self.app
        app.fee_rate_var.set("0.002")
        app.maker_fee_var.set("0.0001")
        app.slippage_var.set("0.3")
        app.demo_button.invoke()
        self.flush()
        app._show_details("summary")
        text = app.backtest_summary.get("1.0", "end")
        for title, key in (("シャープレシオ", "sharpe"), ("プロフィットファクター（PF）", "profit_factor"),
                           ("1取引あたりの期待値", "expected_value")):
            self.assertIn(f"{title}　{app.last_backtest_metrics[key]:.4f}", text)
        app.fee_rate_var.set("0")
        app.slippage_var.set("0")
        app._select_plot("compare")
        prices = app.last_price_df.close
        net = prices.iloc[-1] / prices.iloc[0] * .998**2 * .997 / 1.003
        self.assertAlmostEqual(app.last_hodl_df.equity.iloc[-1], 10000 * net)
        self.assertIn(f"{100 * (net - 1):+.2f}%", app.chart_note.cget("text"))
        self.assertIn("0.2%", app.chart_note.cget("text"))
        with patch.object(desktop, "_export_hodl_comparison_png") as export:
            app._export_compare_chart_png_bytes()
            self.assertEqual(export.call_args.kwargs["fee_rate"], .002)
            self.assertEqual(export.call_args.kwargs["slippage_pct"], .3)

    def test_strategy_notice_stays_clear_of_scrolling_fields_and_run_button(self):
        app = self.app
        # Map the Tk layout invisibly so even a narrow window has real geometry.
        app.attributes("-alpha", 0)
        app._load_algo_from_path(str(desktop.EXAMPLES / "sma_cross_example.py"))
        app._accept_data(None, demo_prices())
        app.deiconify()
        app.param_fold.set_open(True)
        app.margin_fold.set_open(True)
        for width, height in [(1420, 920), (980, 600), (740, 486)]:
            with self.subTest(width=width, height=height):
                app.geometry(f"{app.p(width)}x{app.p(height)}")
                self.flush()
                app._show_inputs()
                self.flush()
                pane = app.inputs.surface
                notice = app.override_text
                y = notice.winfo_rooty()
                for fraction in (0, .5, 1):
                    pane.yview_moveto(fraction)
                    self.flush()
                    self.assertTrue(notice.winfo_ismapped())
                    self.assertEqual(notice.winfo_rooty(), y)
                    self.assertGreaterEqual(y, pane.winfo_rooty() + pane.winfo_height())
                    self.assertGreaterEqual(notice.winfo_height(), notice.winfo_reqheight())
                    self.assertLess(y + notice.winfo_height(), app.run_button.winfo_rooty())
                last = app.margin_fold
                self.assertGreaterEqual(pane.winfo_rooty() + pane.winfo_height()
                                        - last.winfo_rooty() - last.winfo_height(), app.p(48))

    def test_files_pending_path_and_btc_dependency(self):
        app = self.app
        price = self.folder / "日本語の長い検証用価格ファイル_SOLUSDT_テスト.csv"
        btc = self.folder / "BTC.csv"
        demo_prices().to_csv(price)
        demo_prices().iloc[48:].to_csv(btc)
        app._load_algo_from_path(str(desktop.EXAMPLES / "btc_filter_example.py"))
        app._load_csv_from_path(str(price))
        self.assertEqual(app.csv_file.name.cget("text"), price.name)
        self.assertTrue(app.btc_fold.open)
        self.assertTrue(app.run_button.instate(["disabled"]))
        app._load_btc_csv_from_path(str(btc))
        self.assertFalse(app.run_button.instate(["disabled"]))
        self.assertEqual(len(app.df_data), 1440-48)
        app.csv_var.set("not-loaded.csv")
        self.assertTrue(app.run_button.instate(["disabled"]))
        app.csv_file.close()
        self.assertFalse(app.run_button.instate(["disabled"]))
        app._run_backtest()
        self.assertTrue(app.last_backtest_metrics)
        app._clear_btc_csv()
        self.assertTrue(app.run_button.instate(["disabled"]))
        self.assertIsNone(app.last_backtest_metrics)
        self.assertEqual(len(app.df_data), 1440)
        self.flush()

    def test_optimization_selection_and_cancellation(self):
        app = self.app
        app._run_demo()
        self.flush()
        app._show_page("opt")
        app.opt_enabled_vars["FAST_PERIOD"].set(True)
        app.opt_min_vars["FAST_PERIOD"].set("18")
        app.opt_max_vars["FAST_PERIOD"].set("20")
        app.opt_button.invoke()
        self.flush()
        self.assertEqual(len(app.optimization_rows), 3)
        self.assertTrue(all("result" not in row for row in app.optimization_rows))
        app._focus_trial(1)
        app._apply_selected_opt_result()
        self.assertEqual(app._collect_param_values(), app.optimization_rows[1]["params"])
        app._run_optimization()
        app._stop_search()
        self.flush()
        self.assertIn("停止", app.status_var.get())

    def test_edit_during_run_discards_obsolete_result(self):
        app = self.app
        app._run_demo()
        app.initial_capital_var.set("20000")
        self.flush()
        self.assertIsNone(app.last_backtest_result)
        self.assertFalse(app.run_button.instate(["disabled"]))
        app._end_demo()
        self.assertIsNone(app.csv_path)


if __name__ == "__main__":
    unittest.main()
