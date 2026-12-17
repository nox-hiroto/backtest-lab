"""レバレッジ（先物）で回したときのテスト。値を手で計算できる小さな人工データで確かめる。

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from app.market import bot_engine_core as core

CODE_BUY_FIRST_BAR = '''
import pandas as pd

def generate_signals(df, params):
    s = pd.Series(0, index=df.index, dtype=int)
    s.iloc[0] = 1
    return s
'''


def make_frame(close: np.ndarray) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=len(close), freq="h")
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 1.0}, index=index)


def run(df: pd.DataFrame, lev_mode: str, leverage: float, tp: float = 50.0, sl: float = 50.0) -> dict:
    return core._run_single_with_result(
        algo_code=CODE_BUY_FIRST_BAR, df=df, params={}, tp_pct=tp, sl_pct=sl, exit_mode="TP/SL（利確・損切り）",
        allow_short=False, fee_rate=0.0, initial_capital=10000.0, position_size_pct=100.0,
        lev_mode=lev_mode, leverage=leverage, funding_rate=0.0, bar_minutes=60, backtest_mode="通常（単一資産）",
    )


class LeverageTest(unittest.TestCase):
    def test_leverage_multiplies_the_gain(self) -> None:
        # 100 で買い、105 で利確（5%）。2倍なら資産の増えは約10%
        df = make_frame(np.linspace(100, 110, 21))
        spot = run(df, "現物（レバなし）", 1.0, tp=5.0)
        lev2 = run(df, "先物：分離マージン", 2.0, tp=5.0)
        self.assertAlmostEqual(spot["metrics"]["final_capital"], 10500.0, places=0)
        self.assertAlmostEqual(lev2["metrics"]["final_capital"], 11000.0, delta=5.0)

    def test_isolated_position_is_liquidated_on_a_deep_drop(self) -> None:
        # 10倍で買って15%下げると、損切り（50%）より先にロスカットされ、資産はほぼ0近くまで減る
        df = make_frame(np.r_[np.full(5, 100.0), np.linspace(100, 85, 16)])
        res = run(df, "先物：分離マージン", 10.0)
        trades = res["result"]["trades"]
        self.assertTrue(trades)
        self.assertIn("ロスカット", str(trades[0].get("exit_reason") or trades[0].get("reason") or trades[0]))
        self.assertLess(res["metrics"]["final_capital"], 1000.0)

    def test_spot_does_not_get_liquidated(self) -> None:
        df = make_frame(np.r_[np.full(5, 100.0), np.linspace(100, 85, 16)])
        res = run(df, "現物（レバなし）", 1.0)
        self.assertGreater(res["metrics"]["final_capital"], 8000.0)


if __name__ == "__main__":
    unittest.main()
