from __future__ import annotations

import json

from .. import charts
from ..evidence import Vote, balance, findings_from_votes
from ..fundamental_models import AREA_LABELS, is_financial, ratio_votes, statement_votes
from ..models import AgentContext, AgentResult, Fundamentals, Orientation
from .base import AnalystAgent


class FundamentalAnalystAgent(AnalystAgent):
    name = "AnalitykFundamentalny"
    role = "Analiza fundamentalna spółki"

    def analyze(self, ctx):
        f = ctx.data.fundamentals
        stmts = ctx.data.statements
        votes, info = self.collect_votes(f, stmts)
        bal = balance(votes)
        if bal.n_voted == 0:
            return AgentResult(agent=self.name, summary="Brak danych fundamentalnych – analiza niemożliwa.")
        area_scores = self.area_scores(votes)
        score = round(self.combine_areas(area_scores), 3)

        findings = findings_from_votes(votes, limit=5)
        alerts = []
        if f.net_margin is not None and f.net_margin < 0:
            alerts.append("Spółka wykazuje stratę netto.")
        z = info.get("z2")
        if z is not None and z < self.params.get("fundamental.altman.distress"):
            alerts.append(f"Z''-score Altmana {z:.2f} – strefa zagrożenia.")
        if info.get("f_score") is not None and info["f_signals"] >= 7 and info["f_score"] <= 1:
            alerts.append(f"F-score Piotroskiego {info['f_score']}/{info['f_signals']} – najsłabsza grupa spółek w badaniu.")

        chart = charts.fundamentals_chart({AREA_LABELS[a]: v for a, v in area_scores.items()}, ctx.plan.ticker,
                                          self.charts_dir / f"{ctx.request.id}_fundamental.png")
        metrics = {"raw": f.available(), "areas": {a: round(v, 2) for a, v in area_scores.items()},
                   "votes": [v.as_dict() for v in votes], **info,
                   "balance": {"positive": bal.n_pos, "negative": bal.n_neg, "neutral": bal.n_neutral,
                               "indicators_total": bal.n_total},
                   "financial_company": is_financial(f)}
        summary, used = self._commentary(ctx, f, metrics, votes, score, findings)
        return AgentResult(agent=self.name, summary=summary, score=score, agreement=round(bal.agreement, 2),
                           coverage=round(bal.coverage, 2),
                           orientation=Orientation.from_score(score, self.params.get("aggregation.neutral_zone")),
                           metrics=metrics, findings=findings, alerts=alerts, charts=[chart], used_llm=used)

    def collect_votes(self, f, stmts):
        votes = ratio_votes(f, self.params)
        info = {}
        if not is_financial(f):
            sv, info = statement_votes(stmts or {}, self.params)
            if not sv:
                sv = [Vote("F", "F-score Piotroskiego", None, "brak sprawozdań rocznych", "piotroski", ("piotroski2000",)),
                      Vote("altman", "Z''-score Altmana", None, "brak sprawozdań rocznych", "altman",
                           ("altman1968", "altman2017"))]
            votes = sv + votes
        return votes, info

    def area_scores(self, votes):
        out = {}
        for area in AREA_LABELS:
            vals = [v.vote for v in votes if v.area == area and v.vote is not None]
            if vals:
                out[area] = sum(vals) / len(vals)
        return out

    def combine_areas(self, area_scores):
        w = {a: float(self.params.get(f"fundamental.area.{a}.weight")) for a in area_scores}
        tot = sum(w.values())
        if tot <= 0:
            return sum(area_scores.values()) / len(area_scores) if area_scores else 0.0
        return sum(area_scores[a] * w[a] for a in area_scores) / tot

    def _commentary(self, ctx, f, metrics, votes, score, findings):
        b = metrics["balance"]
        extra = ""
        if metrics.get("f_score") is not None:
            extra += f" F-score Piotroskiego: {metrics['f_score']}/{metrics['f_signals']}."
        if metrics.get("z2") is not None:
            extra += f" Z''-score Altmana: {metrics['z2']:.2f}."
        fallback = (f"Bilans przesłanek fundamentalnych wynosi {score:+.2f} (średnia obszarów): spośród "
                    f"{b['positive'] + b['negative'] + b['neutral']} ocenionych wskaźników {b['positive']} jest sprzyjających, "
                    f"{b['negative']} niesprzyjających, {b['neutral']} neutralnych.{extra} Szczegóły w liście przesłanek poniżej.")
        slim = {k: v for k, v in metrics.items() if k != "votes"}
        prompt = (
            f"Spółka: {f.name or ctx.plan.company_name} ({ctx.plan.ticker}), sektor: {f.sector or 'b.d.'}.\n"
            f"Zapytanie użytkownika: {ctx.request.query}\n\n"
            f"Dane i bilans obszarów (JSON):\n{json.dumps(slim, ensure_ascii=False, default=str)}\n"
            f"Przesłanki (+1 sprzyjająca, 0 neutralna, −1 niesprzyjająca):\n"
            f"{json.dumps([{'obszar': v.area, 'wskaźnik': v.label, 'przesłanka': v.vote, 'opis': v.text} for v in votes], ensure_ascii=False)}\n"
            f"Bilans: {score:+.2f}. Obserwacje: {findings}\n\n"
            "Napisz opis analizy fundamentalnej w 4–6 zdaniach: jakość sprawozdań (F-score) i ryzyko upadłości (Z''), "
            "wycena na tle rentowności i wzrostu, kondycja finansowa, obszary niesprzyjające. Ułamki w danych "
            "(np. 0.15) to procenty (15%). Nie dodawaj liczb spoza danych. Nie formułuj rekomendacji kupna ani sprzedaży. "
            f"Podaj w opisie bilans przesłanek {score:+.2f}."
        )
        text = self.ask_llm(prompt, anchors={"Bilans przesłanek": score})
        return (text, True) if text else (fallback, False)
