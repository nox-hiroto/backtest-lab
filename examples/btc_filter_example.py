# ============================================================
#  btc_filter_example.py — 見本：BTC の流れを条件に使う
#
#  売買するのは「CSV」で読み込んだ銘柄（例：SOL）。
#  BTC の終値が自分の移動平均より上のときだけ、売買する銘柄の
#  短期・長期の移動平均の上抜けで買い、下抜けで手仕舞う。
#  画面の「BTC（条件用）」に BTC の CSV を読み込むと、df に
#  btc_open〜btc_volume の列が足されます。
#  書き方の見本であり、勝てる戦略として置いているものではありません。
# ============================================================
import pandas as pd

RECOMMENDED_TIMEFRAME = "4時間"
REQUIRED_DATA_MODE = "dual_csv"
REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume", "btc_close"]

algo_info = {
    "name": "BTCの流れで絞るSMA交差（見本）",
    "version": "1.0",
    "type": "trend",
    "timeframe": "4時間",
    "description": "BTCが移動平均より上のときだけ、売買する銘柄のSMA交差で買う、書き方の見本。",
}

FAST_PERIOD = 20      # PARAM int min=5 max=100 step=1 label=短期SMA期間
SLOW_PERIOD = 80      # PARAM int min=20 max=300 step=5 label=長期SMA期間
BTC_SMA_PERIOD = 200  # PARAM int min=20 max=400 step=10 label=BTCの移動平均の期間


def generate_signals(df: pd.DataFrame, params: dict) -> pd.Series:
    """df は時系列昇順。open〜volume が売買する銘柄、btc_close が BTC の終値。"""
    if "btc_close" not in df.columns:
        raise ValueError("btc_close 列がありません。「BTC（条件用）」に BTC の CSV を読み込んでください。")
    fast_n = int(params.get("FAST_PERIOD", FAST_PERIOD))
    slow_n = int(params.get("SLOW_PERIOD", SLOW_PERIOD))
    btc_n = int(params.get("BTC_SMA_PERIOD", BTC_SMA_PERIOD))

    close = df["close"]
    above = close.rolling(fast_n).mean() > close.rolling(slow_n).mean()
    btc_up = df["btc_close"] > df["btc_close"].rolling(btc_n).mean()

    signals = pd.Series(0, index=df.index, dtype=int)
    signals[above & ~above.shift(1, fill_value=False) & btc_up] = 1
    signals[~above & above.shift(1, fill_value=False)] = -1
    return signals
