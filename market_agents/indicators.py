from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s, n):
    return s.rolling(n, min_periods=n).mean()


def max_drawdown(close):
    peak = close.cummax()
    return float(((close - peak) / peak).min())


def annual_volatility(close, window=None):
    r = np.log(close).diff().dropna()
    if window:
        r = r.iloc[-window:]
    return float(r.std() * np.sqrt(252)) if len(r) > 2 else float("nan")


def daily_return_zscore(close, window=60):
    r = close.pct_change().dropna()
    if len(r) < window // 2 + 2:
        return 0.0
    hist = r.iloc[-window - 1 : -1]
    sd = hist.std()
    return float((r.iloc[-1] - hist.mean()) / sd) if sd and sd > 0 else 0.0
