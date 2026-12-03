from __future__ import annotations

import math

import pandas as pd

from .evidence import Vote
from .models import Fundamentals
from .params import RATIO_META, REGISTRY, ParamSet

RATIO_ORDER = ["pe", "pb", "roe", "net_margin", "debt_to_equity", "current_ratio"]
RATIO_AREA = {"pe": "valuation", "pb": "valuation", "roe": "profitability", "net_margin": "profitability",
              "debt_to_equity": "health", "current_ratio": "health"}
AREA_LABELS = {"piotroski": "Jakość sprawozdań (F-score)", "altman": "Zagrożenie upadłością (Z'')",
               "valuation": "Wycena", "profitability": "Rentowność", "health": "Kondycja finansowa"}
FINANCIAL_SKIP = {"debt_to_equity", "current_ratio"}
FINANCIAL_SECTORS = ("financial", "finanse", "bank", "insurance", "ubezpiecz")
PERCENT_FIELDS = {"roe", "net_margin"}


def is_financial(f):
    return any(s in (f.sector or "").lower() for s in FINANCIAL_SECTORS)


def fmt_ratio(key, x):
    if key in PERCENT_FIELDS:
        return f"{x * 100:.1f}%".replace(".0%", "%")
    if key == "debt_to_equity":
        return f"{x:.0f}%"
    return f"{x:g}" if abs(x) < 100 and round(x, 2) == x else f"{x:.2f}"


_fmt = fmt_ratio


def _big(x):
    if x is None:
        return "b.d."
    return f"{x / 1e9:.2f} mld" if abs(x) >= 1e9 else f"{x / 1e6:.1f} mln" if abs(x) >= 1e6 else f"{x:.0f}"


def ratio_vote(key, x, p):
    meta = REGISTRY[f"fundamental.thr.{key}.good"]
    label, direction = RATIO_META[key]["label"], RATIO_META[key]["direction"]
    area = RATIO_AREA[key]
    refs = meta.refs
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return Vote(key, label, None, f"{label}: brak danych", area, refs)
    good, bad = float(p.get(f"fundamental.thr.{key}.good")), float(p.get(f"fundamental.thr.{key}.bad"))
    shown = _fmt(key, x)
    if key == "pe" and x < 0:
        return Vote(key, label, -1, f"{label} = {shown} (ujemne – strata)", area, refs)
    if direction < 0:
        v = 1 if x <= good else (-1 if x > bad else 0)
        rel = f"≤ {_fmt(key, good)}" if v == 1 else (f"> {_fmt(key, bad)}" if v == -1 else
                                                    f"między {_fmt(key, good)} a {_fmt(key, bad)}")
    else:
        v = 1 if x >= good else (-1 if x < bad else 0)
        rel = f"≥ {_fmt(key, good)}" if v == 1 else (f"< {_fmt(key, bad)}" if v == -1 else
                                                    f"między {_fmt(key, bad)} a {_fmt(key, good)}")
    return Vote(key, label, v, f"{label} = {shown} ({rel})", area, refs)


def ratio_votes(f, p):
    skip = FINANCIAL_SKIP if is_financial(f) else set()
    return [ratio_vote(k, getattr(f, k), p) for k in RATIO_ORDER if k not in skip]


def _series(df, names):
    if df is None or df.empty:
        return None
    for n in names:
        if n in df.index:
            s = pd.to_numeric(df.loc[n], errors="coerce")
            return s.sort_index(ascending=False)
    return None


def _at(s, period):
    if s is None or period is None or period not in s.index:
        return None
    v = s[period]
    return None if pd.isna(v) else float(v)


def _div(a, b):
    return None if a is None or b is None or b == 0 else a / b


def _periods(stmts):
    inc, bal = stmts.get("income"), stmts.get("balance")
    if inc is None or bal is None:
        return []
    return sorted(set(inc.columns) & set(bal.columns), reverse=True)


def piotroski(stmts):
    refs = ("piotroski2000",)
    per = _periods(stmts)
    inc, bal, cf = stmts.get("income"), stmts.get("balance"), stmts.get("cashflow")
    ni = _series(inc, ["Net Income", "Net Income Common Stockholders"])
    rev = _series(inc, ["Total Revenue", "Operating Revenue"])
    gp = _series(inc, ["Gross Profit"])
    ta = _series(bal, ["Total Assets"])
    ca, cl = _series(bal, ["Current Assets"]), _series(bal, ["Current Liabilities"])
    ltd = _series(bal, ["Long Term Debt And Capital Lease Obligation", "Long Term Debt"])
    sh = _series(bal, ["Ordinary Shares Number", "Share Issued"])
    cfo = _series(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
    p0, p1, p2 = (per + [None, None, None])[:3]

    def g(s, p):
        return _at(s, p)

    def avg(a, b):
        return None if a is None or b is None else (a + b) / 2

    roa0, roa1 = _div(g(ni, p0), g(ta, p1)), _div(g(ni, p1), g(ta, p2))
    cfo0 = _div(g(cfo, p0), g(ta, p1))
    lev0 = _div(g(ltd, p0), avg(g(ta, p0), g(ta, p1)))
    lev1 = _div(g(ltd, p1), avg(g(ta, p1), g(ta, p2)))
    cr0, cr1 = _div(g(ca, p0), g(cl, p0)), _div(g(ca, p1), g(cl, p1))
    gm0, gm1 = _div(g(gp, p0), g(rev, p0)), _div(g(gp, p1), g(rev, p1))
    at0, at1 = _div(g(rev, p0), g(ta, p1)), _div(g(rev, p1), g(ta, p2))
    sh0, sh1 = g(sh, p0), g(sh, p1)

    def pct(x):
        return "b.d." if x is None else f"{x * 100:.1f}%"

    def num(x, d=2):
        return "b.d." if x is None else f"{x:.{d}f}"

    def sig(key, label, ok, text):
        return Vote(key, label, None if ok is None else (1 if ok else -1), text, "piotroski", refs)

    out = [
        sig("F1", "F1: ROA > 0", None if roa0 is None else roa0 > 0, f"F1 – ROA (zysk netto / aktywa początkowe) = {pct(roa0)}"),
        sig("F2", "F2: przepływ operacyjny > 0", None if cfo0 is None else cfo0 > 0,
            f"F2 – przepływ z działalności operacyjnej / aktywa początkowe = {pct(cfo0)}"),
        sig("F3", "F3: wzrost ROA", None if roa0 is None or roa1 is None else roa0 > roa1,
            f"F3 – ROA {pct(roa0)} wobec {pct(roa1)} rok wcześniej"),
        sig("F4", "F4: przepływ operacyjny > ROA (akruale)", None if cfo0 is None or roa0 is None else cfo0 > roa0,
            f"F4 – przepływ operacyjny {pct(cfo0)} wobec ROA {pct(roa0)}"),
        sig("F5", "F5: spadek dźwigni", None if lev0 is None or lev1 is None else (lev0 < lev1 or lev0 == lev1 == 0),
            f"F5 – dług długoterminowy / średnie aktywa {pct(lev0)} wobec {pct(lev1)}"),
        sig("F6", "F6: wzrost płynności bieżącej", None if cr0 is None or cr1 is None else cr0 > cr1,
            f"F6 – płynność bieżąca {num(cr0)} wobec {num(cr1)}"),
        sig("F7", "F7: brak emisji akcji", None if sh0 is None or sh1 is None else sh0 <= sh1,
            f"F7 – liczba akcji {_big(sh0)} wobec {_big(sh1)}"),
        sig("F8", "F8: wzrost marży brutto", None if gm0 is None or gm1 is None else gm0 > gm1,
            f"F8 – marża brutto {pct(gm0)} wobec {pct(gm1)}"),
        sig("F9", "F9: wzrost rotacji aktywów", None if at0 is None or at1 is None else at0 > at1,
            f"F9 – przychody / aktywa początkowe {num(at0)} wobec {num(at1)}"),
    ]
    return out


def altman_z2(stmts, p):
    refs = ("altman2017", "altman1968")
    per = _periods(stmts)
    p0 = per[0] if per else None
    bal, inc = stmts.get("balance"), stmts.get("income")
    ta = _at(_series(bal, ["Total Assets"]), p0)
    wc = _at(_series(bal, ["Working Capital"]), p0)
    if wc is None:
        ca, cl = _at(_series(bal, ["Current Assets"]), p0), _at(_series(bal, ["Current Liabilities"]), p0)
        wc = None if ca is None or cl is None else ca - cl
    re_ = _at(_series(bal, ["Retained Earnings"]), p0)
    ebit = _at(_series(inc, ["EBIT", "Operating Income"]), p0)
    equity = _at(_series(bal, ["Stockholders Equity", "Common Stock Equity"]), p0)
    liab = _at(_series(bal, ["Total Liabilities Net Minority Interest"]), p0)
    parts = {"X1": _div(wc, ta), "X2": _div(re_, ta), "X3": _div(ebit, ta), "X4": _div(equity, liab)}
    if any(v is None for v in parts.values()):
        miss = [k for k, v in parts.items() if v is None]
        return None, parts, Vote("altman", "Z''-score Altmana", None,
                                 "Z'' – brak danych w sprawozdaniu (" + ", ".join(miss) + ")", "altman", refs)
    z = 6.56 * parts["X1"] + 3.26 * parts["X2"] + 6.72 * parts["X3"] + 1.05 * parts["X4"]
    lo, hi = float(p.get("fundamental.altman.distress")), float(p.get("fundamental.altman.safe"))
    zs = f"{z:.2f}"
    if z > hi:
        v, text = 1, f"Z'' = {zs} powyżej {hi:g} – strefa bezpieczna"
    elif z < lo:
        v, text = -1, f"Z'' = {zs} poniżej {lo:g} – strefa zagrożenia"
    else:
        v, text = 0, f"Z'' = {zs} między {lo:g} a {hi:g} – strefa szara"
    return z, parts, Vote("altman", "Z''-score Altmana", v, text, "altman", refs)


def statement_votes(stmts, p):
    if not stmts:
        return [], {}
    votes = piotroski(stmts)
    z, parts, zvote = altman_z2(stmts, p)
    votes.append(zvote)
    done = [v.vote for v in votes[:9] if v.vote is not None]
    info = {"f_score": sum(1 for x in done if x > 0) if done else None, "f_signals": len(done),
            "z2": None if z is None else round(z, 2), "z2_parts": {k: None if v is None else round(v, 3)
                                                                    for k, v in parts.items()},
            "period": str(_periods(stmts)[0].date()) if _periods(stmts) else None}
    return votes, info
