"""BTC を条件に使うアルゴ用の読み込み（売買する銘柄の CSV ＋ BTC の CSV）のテスト。

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from app.market import bot_engine_core as core
from app.market.bot_engine_data import load_dual_csv_data

ROOT = Path(__file__).resolve().parents[1]


def write_csv(path: Path, close: np.ndarray, start: str) -> None:
    index = pd.date_range(start, periods=len(close), freq="4h", name="time")
    pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": 1.0},
                 index=index).to_csv(path)


class BtcConditionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.main, self.btc = d / "SOL.csv", d / "BTC.csv"
        write_csv(self.main, np.linspace(10, 20, 400), "2024-01-01")
        # BTC は6本（1日）あとから始まる。両方にある時刻だけが残るはず
        write_csv(self.btc, np.linspace(100, 50, 400), "2024-01-02")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_main_prices_stay_and_btc_columns_are_added(self) -> None:
        df = load_dual_csv_data(str(self.main), str(self.btc))
        self.assertEqual(len(df), 394)
        self.assertEqual(str(df.index[0])[:10], "2024-01-02")
        self.assertAlmostEqual(float(df["close"].iloc[0]), 10.0 + 10 / 399 * 6, places=6)
        self.assertAlmostEqual(float(df["btc_close"].iloc[0]), 100.0, places=6)
        for col in ("btc_open", "btc_high", "btc_low", "btc_volume"):
            self.assertIn(col, df.columns)

    def test_btc_filter_example_blocks_entries_while_btc_falls(self) -> None:
        df = load_dual_csv_data(str(self.main), str(self.btc))
        code = (ROOT / "examples" / "btc_filter_example.py").read_text(encoding="utf-8")
        params = {d["name"]: d["default"] for d in core.parse_params_from_code(code)}
        params["BTC_SMA_PERIOD"] = 20
        signals = core.execute_algo(code, df.copy(), params)
        # BTC はずっと下げているので、売買する銘柄が上げていても買わない
        self.assertEqual(int((signals == 1).sum()), 0)
        result = core.run_backtest(df, signals, tp_pct=5.0, sl_pct=3.0)
        self.assertEqual(result["trades"], [])

    def test_example_needs_btc_column(self) -> None:
        df = load_dual_csv_data(str(self.main), str(self.btc)).drop(columns=["btc_close"])
        code = (ROOT / "examples" / "btc_filter_example.py").read_text(encoding="utf-8")
        with self.assertRaises(Exception):
            core.execute_algo(code, df.copy(), {})


if __name__ == "__main__":
    unittest.main()
