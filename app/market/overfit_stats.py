# -*- coding: utf-8 -*-
"""過学習を割り引いたシャープ（PSR）と、試行数で割り引く合否（DSR）。

Bailey & López de Prado の確率的シャープ（Probabilistic Sharpe Ratio）:
  PSR = Φ( (SR − SR0) · √(n−1) / √(1 − γ3·SR + (γ4−1)/4·SR²) )
  SR は日次シャープ（年率にしない）、n は日数、γ3 は歪度、γ4 は尖度（正規分布で3）。
  「真のシャープが SR0 を超えている確率」。日数が短い・大負けの外れ値がある曲線ほど割り引かれる。
  SR0=0 のときをツールの「PSR」とする（0〜1、大きいほど良い）。

収縮シャープ（Deflated Sharpe Ratio）:
  同じアルゴで N 組試すと、エッジがゼロでも一番良い組のシャープは偶然高く出る。その期待値
  SR0* = √V[SR] · ((1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e)))   （γ はオイラー定数、V は試した組のシャープの分散）
  を SR0 に入れた PSR が DSR。0.95 以上なら「N 組試した偶然を超えている」とみなす。

2026-11-18 の検証（exports/lost_years_metric_20261117/opt_oos2.py）: cf_アルゴ16本×無作為PARAM60組で、
学習期間の PSR 上位5組は未使用期間で16本中15本が無作為より上（シャープは13本）。
ツールの「シャープ」は取引ごとの損益から出すもので、ここ（資産曲線の日次）とは別物。
"""
from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
import pandas as pd

EULER = 0.5772156649015329
DSR_PASS = 0.95
MIN_DAYS = 20


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """標準正規の分位点（scipy なしで動くよう Acklam の近似）。"""
    if not 0.0 < p < 1.0:
        return float("inf") if p >= 1 else float("-inf")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    lo, hi = 0.02425, 1 - 0.02425
    if p < lo:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > hi:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5; r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def daily_returns(equity_df: pd.DataFrame | None) -> np.ndarray:
    """time/equity の資産曲線を日足の終値にして日次リターンにする。"""
    if equity_df is None or len(equity_df) < 2 or "equity" not in equity_df or "time" not in equity_df:
        return np.array([])
    s = pd.Series(pd.to_numeric(equity_df["equity"], errors="coerce").to_numpy(dtype=float),
                  index=pd.to_datetime(equity_df["time"], errors="coerce"))
    s = s[s.index.notna() & np.isfinite(s.to_numpy())]
    if len(s) < 2:
        return np.array([])
    d = s.resample("1D").last().dropna()
    d = d[d > 0]
    r = d.pct_change().dropna().to_numpy(dtype=float)
    return r[np.isfinite(r)]


def sharpe_parts(returns: np.ndarray) -> dict[str, float] | None:
    """日次シャープと、PSR/DSR に要る日数・歪度・尖度。出せなければ None。"""
    r = np.asarray(returns, dtype=float)
    if len(r) < MIN_DAYS:
        return None
    sd = float(r.std(ddof=1))
    if not math.isfinite(sd) or sd <= 0:
        return None
    mu = float(r.mean())
    z = (r - mu) / sd
    return {"sr": mu / sd, "n": float(len(r)), "skew": float(np.mean(z ** 3)), "kurt": float(np.mean(z ** 4))}


def psr_from_parts(parts: dict[str, float] | None, sr0: float = 0.0) -> float:
    if not parts:
        return 0.0
    sr, n, g3, g4 = parts["sr"], parts["n"], parts["skew"], parts["kurt"]
    den = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr
    return float(_norm_cdf((sr - sr0) * math.sqrt(max(n - 1.0, 1.0)) / math.sqrt(max(den, 1e-9))))


def went_bust(equity_df: pd.DataFrame | None) -> bool:
    """資産が0以下になったことがあるか（口座が飛んだ）。"""
    if equity_df is None or "equity" not in equity_df or len(equity_df) == 0:
        return False
    v = pd.to_numeric(equity_df["equity"], errors="coerce").to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    return bool(len(v)) and bool((v <= 0).any())


def metrics_from_equity(equity_df: pd.DataFrame | None) -> dict[str, float]:
    """最適化の metrics に足す値。psr は評価軸、psr_* は DSR の計算用。

    資産が0以下になった曲線は PSR 0（2026-11-20）。日次リターンは0以下の日を飛ばして計算するので、
    飛んだあとに戻った曲線（最大DD 108%・+31%）が、落ちた日を抜かれて PSR 1.00 の1位になっていた。"""
    if went_bust(equity_df):
        return {"psr": 0.0, "psr_bust": 1.0}
    parts = sharpe_parts(daily_returns(equity_df))
    if not parts:
        return {"psr": 0.0}
    return {"psr": psr_from_parts(parts), "psr_sr_daily": parts["sr"], "psr_days": parts["n"],
            "psr_skew": parts["skew"], "psr_kurt": parts["kurt"]}


def expected_max_sr(srs: Iterable[float], n_trials: int) -> float:
    """エッジがゼロでも N 組試せば出てしまう最大の日次シャープ（期待値）。"""
    v = [float(x) for x in srs if x is not None and math.isfinite(float(x))]
    if n_trials < 2 or len(v) < 2:
        return 0.0
    var = float(np.var(v, ddof=1))
    if var <= 0:
        return 0.0
    return math.sqrt(var) * ((1 - EULER) * _norm_ppf(1 - 1 / n_trials) + EULER * _norm_ppf(1 - 1 / (n_trials * math.e)))


# 結果が同じかを見る指標。資産曲線が同じなら全部一致する。
# 使われない PARAM（USE_FRAMES=D のときの WEEK_SMA など）だけが違う組は、中身は同じ1つの試し。
SIGNATURE_KEYS = ("total_return_pct", "max_drawdown_pct", "total_trades", "final_capital", "psr_sr_daily")


def result_signature(metrics: dict[str, Any] | None) -> tuple:
    m = metrics or {}
    out = []
    for k in SIGNATURE_KEYS:
        try:
            out.append(round(float(m.get(k) or 0.0), 8))
        except (TypeError, ValueError):
            out.append(0.0)
    return tuple(out)


def distinct_trials(metric_dicts: Iterable[dict[str, Any] | None]) -> int:
    """結果が違う組の数（2026-11-20）。DSR の試行数はこれで数える。
    外部メモ（§15.7.3）「生の組合せ数をそのまま試行数に置かない」。生の数だと、使われない PARAM を
    最適化の対象に入れただけで偶然の基準が上がり、合格が不当に難しくなる。"""
    return len({result_signature(m) for m in metric_dicts if m})


def deflated_check(rows: list[dict[str, Any]], best: dict[str, Any] | None = None,
                   n_trials: int | None = None, raw_trials: int | None = None) -> dict[str, Any] | None:
    """最適化の全試行（metrics 付き）から、1位の DSR と合否を出す。

    rows は最適化の行（{"metrics": {...}}）。best を省くと rows[0] を1位とみなす。
    n_trials は試した組数（制約で落とした分も含め、結果が同じ組は1つと数えたもの）。省くと rows の結果の違う数。
    raw_trials は表示用の生の組数。同じ結果の行は、シャープのばらつきにも1回だけ入れる。
    """
    mets, seen = [], set()
    for r in rows:
        if not isinstance(r, dict):
            continue
        m = dict(r.get("metrics") or {})
        sig = result_signature(m)
        if sig in seen:
            continue
        seen.add(sig)
        mets.append(m)
    srs = [m.get("psr_sr_daily") for m in mets if m.get("psr_sr_daily") is not None]
    if len(srs) < 2:
        return None
    top = dict((best or rows[0]).get("metrics") or {})
    if top.get("psr_sr_daily") is None:
        return None
    n = max(int(n_trials or 0), len(mets))
    sr0 = expected_max_sr(srs, n)
    parts = {"sr": float(top["psr_sr_daily"]), "n": float(top.get("psr_days", 0) or 0),
             "skew": float(top.get("psr_skew", 0) or 0), "kurt": float(top.get("psr_kurt", 3) or 3)}
    dsr = psr_from_parts(parts, sr0)
    return {"dsr": dsr, "passed": dsr >= DSR_PASS, "trials": n, "raw_trials": int(raw_trials or n),
            "best_sharpe_annual": parts["sr"] * math.sqrt(365), "luck_sharpe_annual": sr0 * math.sqrt(365)}


def trials_text(info: dict[str, Any]) -> str:
    raw, n = int(info.get("raw_trials") or info["trials"]), int(info["trials"])
    return f"{raw}組試した（結果が違うのは{n}組）" if raw > n else f"{n}組試した"


def describe_check(info: dict[str, Any] | None) -> str:
    if not info:
        return "過学習の合否（DSR）: 計算できません（資産曲線が20日未満か、試行が2組未満）"
    verdict = "合格（試した組数ぶんの偶然を超えている）" if info["passed"] else "不合格（偶然の1位と区別できない）"
    # 小数3桁：2桁だと 0.948 が「0.95 → 不合格」と出て紛らわしかった
    return (f"過学習の合否（DSR）: {info['dsr']:.3f} → {verdict}　"
            f"1位のシャープ {info['best_sharpe_annual']:.2f} ／ {trials_text(info)}偶然の最大 {info['luck_sharpe_annual']:.2f}"
            "（どちらも資産曲線の日次から年率）")
