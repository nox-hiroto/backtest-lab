"""トレーリングストップの約定値の確認。

同じ足の中で引き上げた線は、その足では使わず、次の足から使う。
足の中の順番は分からないので、「その足の最高値から戻した値段で売れた」とは見なさない。
"""
from __future__ import annotations

import unittest

import pandas as pd

from app.market import bot_engine_core as core


def _bars(rows) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=len(rows), freq="4h")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=index, dtype=float).assign(volume=1.0)


def _first_trade(df: pd.DataFrame, side: int, engine: str = "spot", **params) -> dict:
    signals = pd.Series(0, index=df.index, dtype=int)
    signals.iloc[0] = side
    settings = {"POSITION_SIZE_PCT": 100.0, "TP_PCT": 0.0, "SL_PCT": 0.0, **params}
    common = dict(initial_capital=10_000.0, position_size_pct=100.0, tp_pct=0.0, sl_pct=0.0,
                  exit_mode="tp_sl", fee_rate=0.0, allow_short=True, algo_params=settings)
    if engine == "spot":
        result = core.run_backtest(df, signals, **common)
    else:
        result = core.run_backtest_leveraged(df, signals, leverage=2.0, margin_mode="isolated", **common)
    return result["trades"][0]


# 2本目で 110（売りは 90）まで走り、終値は 105（95）まで戻す。3本目の始値も 105（95）。
LONG = _bars([(100, 100, 100, 100), (100, 110, 99.5, 105), (105, 106, 104, 104.5), (104.5, 105, 104, 104.5)])
SHORT = _bars([(100, 100, 100, 100), (100, 100.5, 90, 95), (95, 96, 94, 95.5), (95.5, 96, 95, 95.5)])


class TrailingStopTests(unittest.TestCase):
    def test_line_raised_in_a_bar_is_used_from_the_next_bar(self) -> None:
        for engine in ("spot", "leveraged"):
            for name, df, side, price in (("long", LONG, 1, 105.0), ("short", SHORT, -1, 95.0)):
                with self.subTest(engine=engine, side=name):
                    trade = _first_trade(df, side, engine, TRAIL_PCT=2.0, TRAIL_ACTIVATE_PCT=1.0)
                    self.assertIn("トレーリング", trade["exit_reason"])
                    self.assertAlmostEqual(float(trade["exit_price"]), price, places=6)
                    self.assertEqual(pd.Timestamp(trade["exit_time"]), df.index[2])

    def test_line_of_the_previous_bar_fills_at_the_line(self) -> None:
        df = _bars([(100, 100, 100, 100), (100, 110, 99.5, 109), (109, 109.5, 107, 108), (108, 108, 107, 107)])
        for engine in ("spot", "leveraged"):
            with self.subTest(engine=engine):
                trade = _first_trade(df, 1, engine, TRAIL_PCT=2.0, TRAIL_ACTIVATE_PCT=1.0)
                self.assertAlmostEqual(float(trade["exit_price"]), 107.8, places=6)
                self.assertEqual(pd.Timestamp(trade["exit_time"]), df.index[2])

    def test_stop_loss_wins_in_the_bar_that_raised_the_line(self) -> None:
        df = _bars([(100, 100, 100, 100), (100, 110, 96, 105), (105, 106, 104, 104.5), (104.5, 105, 104, 104.5)])
        trade = _first_trade(df, 1, TRAIL_PCT=2.0, TRAIL_ACTIVATE_PCT=1.0, SL_PCT=3.0)
        self.assertIn("損切", trade["exit_reason"])
        self.assertAlmostEqual(float(trade["exit_price"]), 97.0, places=6)

    def test_breakeven_stop_can_fill_in_the_bar_that_armed_it(self) -> None:
        df = _bars([(100, 100, 100, 100), (100, 103, 99.2, 99.5), (99.5, 100, 99, 99), (99, 99, 98, 98)])
        trade = _first_trade(df, 1, BREAKEVEN_TRIGGER_PCT=2.0)
        self.assertIn("建値", trade["exit_reason"])
        self.assertAlmostEqual(float(trade["exit_price"]), 100.0, places=6)
        self.assertEqual(pd.Timestamp(trade["exit_time"]), df.index[1])


if __name__ == "__main__":
    unittest.main()
