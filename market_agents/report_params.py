from __future__ import annotations

from .fundamental_models import FINANCIAL_SKIP, RATIO_ORDER, fmt_ratio
from .params import REGISTRY, ParamSet, RATIO_META


def _g(x):
    return f"{x:g}" if isinstance(x, float) else str(x)


def parameters_markdown(p, steps, horizon, financial=False):
    L = ["## Parametry analizy", "",
                    "Wartości, które ustala użytkownik (zakładka „Parametry”); pozostałe parametry pochodzą z literatury recenzowanej "
                    "(zob. docs/14).", ""]
    w = p.analysis_weights()
    names = {"technical": "techniczna", "fundamental": "fundamentalna", "sentiment": "sentymentu"}
    tot = sum(w[k] for k in steps if k in w) or 1.0
    L += ["- **Wagi analiz (horyzont " + horizon + " jest informacyjny i nie zmienia obliczeń):** " + ", ".join(
        f"{names[k]} {w[k] / tot:.0%}" for k in steps if k in w) + f"; strefa neutralna bilansu ±{_g(p.get('aggregation.neutral_zone'))}."]
    if "technical" in steps:
        L.append(f"- **Analiza techniczna (literatura recenzowana):** SMA({_g(p.get('technical.sma_trend.window'))}) z pasmem "
                 f"±{_g(p.get('technical.ma.band'))}, przecięcie SMA({_g(p.get('technical.ma_cross.short'))}) i "
                 f"SMA({_g(p.get('technical.ma_cross.long'))}), momentum {_g(p.get('technical.tsmom.lookback'))} sesji; "
                 f"alerty: |z| ≥ {_g(p.get('monitor.zscore_threshold'))} (okno {_g(p.get('monitor.window'))} sesji), "
                 f"wolumen ≥ {_g(p.get('monitor.volume_ratio'))}× średniej.")
    if "sentiment" in steps:
        L.append(f"- **Analiza sentymentu:** próg polaryzacji ±{_g(p.get('sentiment.polarity_threshold'))}; minimum "
                 f"{_g(p.get('sentiment.min_texts'))} tekstów prasowych; wykrywanie manipulacji "
                 f"{'włączone' if p.get('sentiment.manipulation.enabled') else 'wyłączone'}; okno tekstów "
                 f"{_g(p.get('data.text_window_days'))} dni.")
    if "fundamental" in steps:
        areas = {"piotroski": "F-score", "altman": "Z''", "valuation": "wycena", "profitability": "rentowność",
                 "health": "kondycja"}
        L.append("- **Analiza fundamentalna – wagi obszarów:** " + ", ".join(
            f"{lab} {_g(p.get(f'fundamental.area.{a}.weight'))}" for a, lab in areas.items()) + ".")
        L += ["", "| Wskaźnik | Korzystne | Niekorzystne | Podstawa progów |", "|---|---|---|---|"]
        skip = FINANCIAL_SKIP if financial else set()
        for k in RATIO_ORDER:
            if k in skip:
                continue
            good, bad = REGISTRY[f"fundamental.thr.{k}.good"], REGISTRY[f"fundamental.thr.{k}.bad"]
            low_better = RATIO_META[k]["direction"] < 0
            gv, bv = fmt_ratio(k, p.get(good.key)), fmt_ratio(k, p.get(bad.key))
            L.append(f"| {RATIO_META[k]['label']} | {'≤' if low_better else '≥'} {gv} | {'>' if low_better else '<'} {bv} | użytkownik |")
    dev = p.deviations_from_literature()
    if dev:
        L += ["", "> **Odstępstwa od literatury (tryb badawczy z config.yaml):** " + "; ".join(dev)]
    L.append("")
    return L
