"""バックテストの中心部分のテスト。値を手で計算できる小さな人工データで確かめる。

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from app.market import bot_engine_core as core
from app.market import overfit_stats

ROOT = Path(__file__).resolve().parents[1]


def make_frame(close: list[float] | np.ndarray, spread: float = 0.0) -> pd.DataFrame:
    close = np.asarray(close, dtype=float)
    index = pd.date_range("2024-01-01", periods=len(close), freq="h")
    return pd.DataFrame(
        {
            "open": close,
            "high": close * (1 + spread),
            "low": close * (1 - spread),
            "close": close,
            "volume": 1.0,
        },
        index=index,
    )


def signal_at(df: pd.DataFrame, positions: dict[int, int]) -> pd.Series:
    sig = pd.Series(0, index=df.index, dtype=int)
    for pos, value in positions.items():
        sig.iloc[pos] = value
    return sig


class ParamParsingTests(unittest.TestCase):
    def test_param_comments_become_inputs(self) -> None:
        code = (ROOT / "examples" / "sma_cross_example.py").read_text(encoding="utf-8")
        params = {p["name"]: p for p in core.parse_params_from_code(code)}
        self.assertEqual(list(params), ["FAST_PERIOD", "SLOW_PERIOD", "DIRECTION"])
        self.assertEqual(params["FAST_PERIOD"]["default"], 20)

    def test_example_algorithms_produce_valid_signals(self) -> None:
        df = make_frame(np.r_[np.linspace(100, 130, 200), np.linspace(130, 90, 200)])
        df["btc_close"] = np.linspace(200, 260, len(df))   # BTC を条件に使う見本用
        for path in sorted((ROOT / "examples").glob("*.py")):
            with self.subTest(example=path.name):
                code = path.read_text(encoding="utf-8")
                sig = core.execute_algo(code, df, {})
                self.assertEqual(len(sig), len(df))
                self.assertTrue(set(sig.unique()) <= {-1, 0, 1})


class RunBacktestTests(unittest.TestCase):
    def test_take_profit_closes_at_target_price(self) -> None:
        # 100 で買い、価格が 110 まで上がる。利確 5% なら 105 で決済されるはず。
        df = make_frame(np.linspace(100, 110, 21))
        result = core.run_backtest(df, signal_at(df, {0: 1}), tp_pct=5.0, sl_pct=50.0)
        trade = result["trades"][0]
        self.assertAlmostEqual(trade["entry_price"], 100.0)
        self.assertAlmostEqual(trade["exit_price"], 105.0, places=6)
        self.assertAlmostEqual(trade["pnl_pct"], 5.0, places=3)
        self.assertAlmostEqual(result["final_capital"], 10500.0, places=2)

    def test_stop_loss_closes_at_stop_price(self) -> None:
        df = make_frame(np.linspace(100, 90, 21))
        result = core.run_backtest(df, signal_at(df, {0: 1}), tp_pct=50.0, sl_pct=3.0)
        self.assertAlmostEqual(result["trades"][0]["exit_price"], 97.0, places=6)
        self.assertAlmostEqual(result["final_capital"], 9700.0, places=2)

    def test_fees_are_charged_on_entry_and_exit(self) -> None:
        df = make_frame(np.linspace(100, 110, 21))
        free = core.run_backtest(df, signal_at(df, {0: 1}), tp_pct=5.0, sl_pct=50.0)
        paid = core.run_backtest(df, signal_at(df, {0: 1}), tp_pct=5.0, sl_pct=50.0, fee_rate=0.001)
        self.assertGreater(paid["trades"][0]["fee_usd"], 0)
        self.assertLess(paid["final_capital"], free["final_capital"])

    def test_short_signal_is_ignored_unless_allowed(self) -> None:
        df = make_frame(np.linspace(100, 90, 21))
        sig = signal_at(df, {0: -1})
        self.assertEqual(core.run_backtest(df, sig, tp_pct=5.0, sl_pct=5.0)["trades"], [])
        shorted = core.run_backtest(df, sig, tp_pct=5.0, sl_pct=50.0, allow_short=True)
        self.assertEqual(shorted["trades"][0]["direction"], "Short")
        self.assertAlmostEqual(shorted["final_capital"], 10500.0, places=2)

    def test_open_position_is_closed_at_end_of_data(self) -> None:
        df = make_frame(np.linspace(100, 102, 21))
        result = core.run_backtest(df, signal_at(df, {0: 1}), tp_pct=50.0, sl_pct=50.0)
        trade = result["trades"][0]
        self.assertAlmostEqual(trade["exit_price"], 102.0)
        self.assertIn("期間終了", trade["exit_reason"])


class OverfitStatsTests(unittest.TestCase):
    def test_more_trials_raise_the_bar(self) -> None:
        srs = list(np.linspace(-1, 1, 50))
        self.assertLess(
            overfit_stats.expected_max_sr(srs, 5),
            overfit_stats.expected_max_sr(srs, 500),
        )

    def test_psr_is_a_probability_that_grows_with_sharpe(self) -> None:
        rng = np.random.default_rng(0)
        weak = overfit_stats.psr_from_parts(overfit_stats.sharpe_parts(rng.normal(0.0002, 0.01, 500)))
        strong = overfit_stats.psr_from_parts(overfit_stats.sharpe_parts(rng.normal(0.003, 0.01, 500)))
        self.assertTrue(0.0 <= weak <= 1.0 and 0.0 <= strong <= 1.0)
        self.assertGreater(strong, weak)


if __name__ == "__main__":
    unittest.main()
