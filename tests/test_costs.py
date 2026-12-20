"""手数料（テイカー・メイカー）と滑りのテスト。

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from app.market import bot_engine_core as core


def frame(close: np.ndarray) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=len(close), freq="h")
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 1.0}, index=index)


def buy_first(df: pd.DataFrame) -> pd.Series:
    s = pd.Series(0, index=df.index, dtype=int)
    s.iloc[0] = 1
    return s


class CostTest(unittest.TestCase):
    def setUp(self) -> None:
        self.df = frame(np.linspace(100, 110, 21))   # 100 で買い、5% の利確に届く

    def run_bt(self, **kw) -> dict:
        return core.run_backtest(self.df, buy_first(self.df), tp_pct=5.0, sl_pct=50.0, **kw)

    def test_slippage_makes_the_entry_worse(self) -> None:
        # 利確に届かせず（50%）、データの最後に成行で手仕舞う。入りも出も0.1%不利になる
        free = core.run_backtest(self.df, buy_first(self.df), tp_pct=50.0, sl_pct=50.0)
        slipped = core.run_backtest(self.df, buy_first(self.df), tp_pct=50.0, sl_pct=50.0, slippage_pct=0.1)
        self.assertAlmostEqual(slipped["trades"][0]["entry_price"], 100.1, places=6)   # 成行の買いは0.1%高く約定
        self.assertLess(slipped["final_capital"], free["final_capital"])

    def test_take_profit_pays_the_maker_fee(self) -> None:
        # 利確は指値なのでメイカー。メイカーが安ければ、同じテイカーでも残りが多い
        taker_only = self.run_bt(fee_rate=0.00075)
        with_maker = self.run_bt(fee_rate=0.00075, maker_fee_rate=0.0003)
        self.assertGreater(with_maker["final_capital"], taker_only["final_capital"])

    def test_buy_and_hold_matches_one_market_round_trip(self) -> None:
        for fee, slip in [(0, 0), (0.00075, 0), (0, 0.1), (0.00075, 0.1)]:
            with self.subTest(fee=fee, slippage=slip):
                costs = dict(fee_rate=fee, slippage_pct=slip)
                equity = core._hold_equity(self.df.close, 10000.0, **costs)
                result = core.run_backtest(
                    self.df, buy_first(self.df), initial_capital=10000.0,
                    position_size_pct=100, tp_pct=50, sl_pct=50, maker_fee_rate=0.0003, **costs,
                )
                self.assertEqual(len(result["trades"]), 1)
                self.assertAlmostEqual(equity.iloc[-1], result["final_capital"])

    def test_hold_marks_to_market_without_repeated_costs(self) -> None:
        prices = frame(np.array([100, 120, 120, 110])).close
        equity = core._hold_equity(prices, 10000.0, fee_rate=0.001, slippage_pct=0.2)
        units = 9990 / 100.2
        np.testing.assert_allclose(equity, [100*units, 120*units, 120*units, 110*units*.998*.999])
        self.assertTrue(equity.index.equals(prices.index))
        self.assertEqual(prices.tolist(), [100, 120, 120, 110])

    def test_hold_single_bar_charges_both_sides_once(self) -> None:
        equity = core._hold_equity(self.df.close.iloc[:1], 1000, fee_rate=0.001, slippage_pct=0.2)
        self.assertAlmostEqual(equity.iloc[0], 1000 * .999**2 * .998 / 1.002)

    def test_hold_rejects_invalid_costs(self) -> None:
        for fee, slip in [(1, 0), (-.1, 0), (0, 100), (0, -.1), (float("nan"), 0)]:
            with self.subTest(fee=fee, slippage=slip), self.assertRaises(ValueError):
                core._hold_equity(self.df.close, 1000, fee_rate=fee, slippage_pct=slip)


if __name__ == "__main__":
    unittest.main()
