from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

INK = "#1f2933"
MUTED = "#7b8794"
GRID = "#e4e7eb"
BLUE = "#2563eb"
ORANGE = "#d97706"
VIOLET = "#7c3aed"
GREEN = "#16a34a"
RED = "#dc2626"


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.yaxis.label.set_color(MUTED)


def technical_chart(df, raw, score, labels, ticker, out,
                    events=None, sessions=180):
    d = df.iloc[-sessions:]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [3.2, 1, 1.3]})
    ax = axes[0]
    ax.plot(d.index, d["close"], color=INK, lw=1.4, label="Kurs zamknięcia")
    for key, color in (("sma_trend", VIOLET), ("ma_short", BLUE), ("ma_long", ORANGE)):
        ser = raw[key].reindex(d.index)
        if ser.notna().any():
            ax.plot(d.index, ser, color=color, lw=1, label=labels[key])
    for ev in events or []:
        ax.axvline(ev, color=RED, lw=0.8, ls="--")
    ax.set_title(f"{ticker} – kurs i średnie kroczące z reguł", loc="left", color=INK, fontsize=11)
    ax.legend(loc="upper left", fontsize=7, frameon=False, ncol=4)
    _style(ax)

    ax = axes[1]
    up = d["close"] >= d["open"]
    ax.bar(d.index, d["volume"], color=[GREEN if u else RED for u in up], alpha=0.55, width=1)
    ax.set_ylabel("Wolumen")
    _style(ax)

    ax = axes[2]
    sc = score.reindex(d.index)
    ax.fill_between(d.index, sc, 0, where=sc >= 0, color=BLUE, alpha=0.35, step="mid")
    ax.fill_between(d.index, sc, 0, where=sc < 0, color=RED, alpha=0.35, step="mid")
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Bilans przesłanek")
    _style(ax)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return str(out)


def sentiment_chart(daily, ticker, out):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    if "news" in daily:
        ax1.plot(daily.index, daily["news"], marker="o", ms=3, color=BLUE, lw=1.2,
                 label="Prasa")
    ax1.axhline(0, color=MUTED, lw=0.6)
    ax1.set_ylim(-1.05, 1.05)
    ax1.set_title(f"{ticker} – sentyment dzienny (−1 negatywny … +1 pozytywny)", loc="left",
                  color=INK, fontsize=11)
    ax1.legend(loc="upper left", fontsize=7, frameon=False)
    _style(ax1)
    ax2.bar(daily.index, daily["count"], color=MUTED, alpha=0.6)
    ax2.set_ylabel("Liczba wzmianek")
    _style(ax2)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return str(out)


def fundamentals_chart(scores, ticker, out):
    items = list(scores.items())
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(items) + 1.2))
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    ax.barh(labels, vals, color=[GREEN if v >= 0 else RED for v in vals], alpha=0.75)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlim(-1, 1)
    ax.invert_yaxis()
    ax.set_title(f"{ticker} – bilans przesłanek analizy fundamentalnej według obszarów", loc="left",
                 color=INK, fontsize=11)
    _style(ax)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return str(out)


def sector_chart(rows, label, out, zone=0.2):
    import numpy as np
    rows = list(reversed(rows))
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(rows) + 1.6))
    y = np.arange(len(rows))
    vals = [r[1] for r in rows]
    ax.barh(y, vals, color=[GREEN if v >= zone else RED if v <= -zone else MUTED for v in vals], alpha=0.75,
            height=0.6, label="Bilans łączny")
    marks = {"Analiza techniczna": ("o", BLUE), "Analiza fundamentalna": ("s", ORANGE),
             "Analiza sentymentu": ("^", VIOLET)}
    for name, (mk, col) in marks.items():
        xs = [r[2].get(name) for r in rows]
        pts = [(x, yy) for x, yy in zip(xs, y) if x is not None]
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], marker=mk, color=col, s=28, zorder=3, label=name)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.axvline(0, color=MUTED, lw=0.8)
    for v in (-zone, zone):
        ax.axvline(v, color=GRID, lw=0.8, ls="--")
    ax.set_xlim(-1.05, 1.05)
    ax.set_title(f"{label} – bilans przesłanek (−1 niesprzyjające … +1 sprzyjające)", loc="left", color=INK, fontsize=11)
    ax.legend(loc="lower right", fontsize=7, frameon=False)
    _style(ax)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return str(out)
