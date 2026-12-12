# ============================================================
#  rsi_reversion_example.py — 見本：RSIの逆張り
#
#  RSI が下のしきい値を割り込んだら買い、上のしきい値を超えたら売り。
#  書き方の見本であり、勝てる戦略として置いているものではありません。
# ============================================================
import numpy as np
import pandas as pd

RECOMMENDED_TIMEFRAME = "1時間"
REQUIRED_DATA_MODE = "single_csv"

algo_info = {
    "name": "RSI逆張り（見本）",
    "version": "1.0",
    "type": "mean_reversion",
    "timeframe": "1時間",
    "description": "RSIの売られすぎ・買われすぎで売買する、書き方の見本。",
}

RSI_PERIOD = 14      # PARAM int min=5 max=50 step=1 label=RSI期間
BUY_BELOW = 30.0     # PARAM float min=10.0 max=49.0 step=1.0 label=買いしきい値
SELL_ABOVE = 70.0    # PARAM float min=51.0 max=90.0 step=1.0 label=売りしきい値
DIRECTION = "long"   # PARAM options=long,short,both label=売買方向


def _rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(com=period - 1, min_periods=period).mean()
    loss = (-delta).clip(lower=0).ewm(com=period - 1, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def generate_signals(df: pd.DataFrame, params: dict) -> pd.Series:
    """df は時系列昇順の OHLCV。戻り値は 1=買い / -1=売り / 0=なし。"""
    period = int(params.get("RSI_PERIOD", RSI_PERIOD))
    buy_below = float(params.get("BUY_BELOW", BUY_BELOW))
    sell_above = float(params.get("SELL_ABOVE", SELL_ABOVE))
    direction = str(params.get("DIRECTION", DIRECTION))

    rsi = _rsi(df["close"], period)
    prev = rsi.shift(1)

    signals = pd.Series(0, index=df.index, dtype=int)
    if direction in ("long", "both"):
        signals[(rsi <= buy_below) & (prev > buy_below)] = 1
    if direction in ("short", "both"):
        signals[(rsi >= sell_above) & (prev < sell_above)] = -1
    return signals
