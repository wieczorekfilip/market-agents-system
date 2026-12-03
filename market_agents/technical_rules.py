from __future__ import annotations

import numpy as np
import pandas as pd

from . import indicators as ind
from .evidence import Vote
from .params import ParamSet

RULES = ["sma_trend", "ma_cross", "tsmom"]


def _sign(x):
    out = np.sign(x)
    return out.where(x.notna())


def _band(a, b, band):
    v = pd.Series(0.0, index=a.index)
    v[a > b * (1 + band)] = 1.0
    v[a < b * (1 - band)] = -1.0
    return v.where(a.notna() & b.notna())


def compute(df, p=None):
    p = p or ParamSet.defaults()
    c = df["close"]
    band = float(p.get("technical.ma.band"))
    raw = {}
    votes = {}
    w = int(p.get("technical.sma_trend.window"))
    raw["sma_trend"] = ind.sma(c, w)
    votes["sma_trend"] = _band(c, raw["sma_trend"], band)
    s, l = int(p.get("technical.ma_cross.short")), int(p.get("technical.ma_cross.long"))
    raw["ma_short"], raw["ma_long"] = ind.sma(c, s), ind.sma(c, l)
    votes["ma_cross"] = _band(raw["ma_short"], raw["ma_long"], band)
    lb = int(p.get("technical.tsmom.lookback"))
    raw["tsmom"] = c / c.shift(lb) - 1
    votes["tsmom"] = _sign(raw["tsmom"])
    return pd.DataFrame(votes, index=df.index), raw


def _pct(x):
    return f"{x * 100:+.1f}%"


def _n(x, d=1):
    return f"{x:.{d}f}"


def evaluate(df, p=None):
    p = p or ParamSet.defaults()
    frame, raw = compute(df, p)
    last = len(df) - 1
    out = []

    def vote_of(key):
        v = frame[key].iloc[last]
        return None if pd.isna(v) else int(v)

    def val(key):
        v = raw[key].iloc[last]
        return None if pd.isna(v) else float(v)

    close = float(df["close"].iloc[last])
    w, band = int(p.get("technical.sma_trend.window")), float(p.get("technical.ma.band"))
    v, sma = vote_of("sma_trend"), val("sma_trend")
    text = ""
    if v is not None and sma:
        rel = _pct(close / sma - 1)
        text = {1: f"cena {_n(close, 2)} jest {rel} powyżej SMA({w}) = {_n(sma, 2)} (poza pasmem {band:.0%})",
                -1: f"cena {_n(close, 2)} jest {rel} poniżej SMA({w}) = {_n(sma, 2)} (poza pasmem {band:.0%})",
                0: f"cena {_n(close, 2)} mieści się w paśmie ±{band:.0%} wokół SMA({w}) = {_n(sma, 2)}"}[v]
    out.append(Vote("sma_trend", f"Cena a SMA({w})", v, text, refs=("brock1992",)))

    s, l = int(p.get("technical.ma_cross.short")), int(p.get("technical.ma_cross.long"))
    v, a, b = vote_of("ma_cross"), val("ma_short"), val("ma_long")
    text = ""
    if v is not None and a and b:
        text = {1: f"SMA({s}) = {_n(a, 2)} powyżej SMA({l}) = {_n(b, 2)}",
                -1: f"SMA({s}) = {_n(a, 2)} poniżej SMA({l}) = {_n(b, 2)}",
                0: f"SMA({s}) = {_n(a, 2)} w paśmie wokół SMA({l}) = {_n(b, 2)}"}[v]
    out.append(Vote("ma_cross", f"Przecięcie SMA({s}) / SMA({l})", v, text, refs=("brock1992",)))

    lb = int(p.get("technical.tsmom.lookback"))
    v, r = vote_of("tsmom"), val("tsmom")
    text = "" if r is None else f"zwrot z ostatnich {lb} sesji wynosi {_pct(r)}"
    out.append(Vote("tsmom", f"Momentum {lb} sesji", v, text, refs=("moskowitz2012", "jegadeesh1993")))
    return out
