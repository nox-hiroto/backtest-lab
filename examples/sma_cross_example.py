# ============================================================
#  sma_cross_example.py — 見本：移動平均の交差
#
#  短い移動平均が長い移動平均を上に抜けたら買い、下に抜けたら売り。
#  書き方の見本であり、勝てる戦略として置いているものではありません。
# ============================================================
import pandas as pd

RECOMMENDED_TIMEFRAME = "1時間"
REQUIRED_DATA_MODE = "single_csv"

algo_info = {
    "name": "SMA交差（見本）",
    "version": "1.0",
    "type": "trend",
    "timeframe": "1時間",
    "description": "短期SMAと長期SMAの交差で売買する、書き方の見本。",
}

# 「# PARAM」を付けた変数は画面に入力欄が出て、最適化の対象にもできます。
FAST_PERIOD = 20   # PARAM int min=5 max=100 step=1 label=短期SMA期間
SLOW_PERIOD = 80   # PARAM int min=20 max=300 step=5 label=長期SMA期間
DIRECTION = "long"  # PARAM options=long,short,both label=売買方向


def generate_signals(df: pd.DataFrame, params: dict) -> pd.Series:
    """df は時系列昇順の OHLCV。戻り値は 1=買い / -1=売り / 0=なし。"""
    fast_n = int(params.get("FAST_PERIOD", FAST_PERIOD))
    slow_n = int(params.get("SLOW_PERIOD", SLOW_PERIOD))
    direction = str(params.get("DIRECTION", DIRECTION))

    close = df["close"]
    fast = close.rolling(fast_n).mean()
    slow = close.rolling(slow_n).mean()
    above = fast > slow
    crossed_up = above & ~above.shift(1, fill_value=False)
    crossed_down = ~above & above.shift(1, fill_value=False)

    signals = pd.Series(0, index=df.index, dtype=int)
    if direction in ("long", "both"):
        signals[crossed_up] = 1
    if direction in ("short", "both"):
        signals[crossed_down] = -1
    return signals
