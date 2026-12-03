from __future__ import annotations

import json

from .. import charts, indicators as ind, technical_rules as rules
from ..evidence import balance, findings_from_votes
from ..models import AgentContext, AgentResult, Orientation
from .base import AnalystAgent

MIN_SESSIONS = 30


class TechnicalAnalystAgent(AnalystAgent):
    name = "AnalitykTechniczny"
    role = "Analiza techniczna notowań"

    def analyze(self, ctx):
        return self.wykonaj_analize_techniczna(ctx)

    def wykonaj_analize_techniczna(self, ctx):
        df, p = ctx.data.prices, self.params
        if len(df) < MIN_SESSIONS:
            return AgentResult(agent=self.name, summary=f"Za mało notowań ({len(df)} sesji) do analizy technicznej.")
        votes = rules.evaluate(df, p)
        bal = balance(votes)
        metrics = self.compute_metrics(df)
        metrics["votes"] = [v.as_dict() for v in votes]
        metrics["balance"] = {"positive": bal.n_pos, "negative": bal.n_neg, "neutral": bal.n_neutral,
                              "rules_total": bal.n_total}
        metrics["last_close"] = round(float(df["close"].iloc[-1]), 2)
        metrics["last_date"] = str(df.index[-1].date())

        win = int(p.get("monitor.window"))
        z = ind.daily_return_zscore(df["close"], win)
        vol_w = win
        avg_vol = float(df["volume"].iloc[-vol_w - 1:-1].mean()) if len(df) > vol_w else 0.0
        vol_ratio = float(df["volume"].iloc[-1] / avg_vol) if avg_vol > 0 else 1.0
        metrics.update(zscore_1d=round(z, 2), volume_ratio=round(vol_ratio, 2))
        alerts = []
        if abs(z) >= p.get("monitor.zscore_threshold"):
            alerts.append(f"Nietypowy ruch ceny w ostatniej sesji (z-score {z:.1f}).")
        if vol_ratio >= p.get("monitor.volume_ratio"):
            alerts.append(f"Wolumen {vol_ratio:.1f}× powyżej średniej {vol_w}-sesyjnej.")

        findings = findings_from_votes(votes)
        events = [df.index[-1]] if ctx.request.event else None
        frame, raw = rules.compute(df, p)
        labels = {"sma_trend": f"SMA({int(p.get('technical.sma_trend.window'))})",
                  "ma_short": f"SMA({int(p.get('technical.ma_cross.short'))})",
                  "ma_long": f"SMA({int(p.get('technical.ma_cross.long'))})"}
        chart = charts.technical_chart(df, raw, frame.mean(axis=1, skipna=True), labels, ctx.plan.ticker,
                                       self.charts_dir / f"{ctx.request.id}_technical.png", events)
        score = round(bal.score, 3)
        summary, used_llm = self._commentary(ctx, metrics, votes, score)
        return AgentResult(agent=self.name, summary=summary, score=score, agreement=round(bal.agreement, 2),
                           coverage=round(bal.coverage, 2),
                           orientation=Orientation.from_score(score, p.get("aggregation.neutral_zone")),
                           metrics=metrics, findings=findings, alerts=alerts, charts=[chart], used_llm=used_llm)

    @staticmethod
    def compute_metrics(e):
        c = e["close"]

        def ret(n):
            return float(c.iloc[-1] / c.iloc[-n - 1] - 1) if len(c) > n else float("nan")

        m = {
            "return_1d": ret(1), "return_1w": ret(5), "return_1m": ret(21),
            "return_3m": ret(63), "return_1y": ret(min(252, len(c) - 1)),
            "volatility_annual": ind.annual_volatility(c, 63),
            "max_drawdown_1y": ind.max_drawdown(c.iloc[-252:]),
        }
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}

    def _commentary(self, ctx, metrics, votes, score):
        lines = "; ".join(v.text for v in votes if v.vote is not None and v.text)
        b = metrics["balance"]
        fallback = (f"Bilans przesłanek technicznych wynosi {score:+.2f}: spośród {b['rules_total']} reguł "
                    f"{b['positive']} wskazuje przesłankę sprzyjającą, {b['negative']} niesprzyjającą, {b['neutral']} jest "
                    f"neutralnych. Zwrot z ostatniego miesiąca {metrics['return_1m'] * 100:+.1f}%, z 3 miesięcy "
                    f"{metrics['return_3m'] * 100:+.1f}%, zmienność roczna {metrics['volatility_annual'] * 100:.1f}%. "
                    "Reguły trendu i momentum mogą wskazywać przeciwnie – szczegóły w liście przesłanek poniżej.")
        prompt = (
            f"Spółka: {ctx.plan.company_name} ({ctx.plan.ticker}). Horyzont: {ctx.request.horizon}.\n"
            f"Zapytanie użytkownika: {ctx.request.query}\n\n"
            f"Wskaźniki opisowe (JSON):\n{json.dumps({k: v for k, v in metrics.items() if k != 'votes'}, ensure_ascii=False, default=str)}\n"
            f"Przesłanki z reguł (+1 sprzyjająca, 0 neutralna, −1 niesprzyjająca):\n"
            f"{json.dumps([v.as_dict() for v in votes], ensure_ascii=False)}\n"
            f"Bilans przesłanek: {score:+.2f}. Opis wskazań: {lines}\n\n"
            "Napisz opis analizy technicznej w 4–6 zdaniach: które reguły wskazują w którą stronę, gdzie reguły trendu "
            "i momentum się rozchodzą, co mówią zwroty i zmienność. Nie zmieniaj liczb. Nie formułuj "
            f"rekomendacji kupna ani sprzedaży. Podaj w opisie bilans przesłanek {score:+.2f}. Bez nagłówków."
        )
        text = self.ask_llm(prompt, anchors={"Bilans przesłanek": score})
        return (text, True) if text else (fallback, False)
