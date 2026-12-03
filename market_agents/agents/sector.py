from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from .. import charts
from ..gpw import SECTORS, Listing
from ..llm import NullLLM
from ..models import (AgentContext, AgentResult, AnalysisPlan, AnalysisRequest, Orientation, Report,
                      Trigger, new_id)
from ..bus import current_cid
from ..report_params import parameters_markdown
from ..report_style import md_escape, render_document
from ..tickers import NAMES_BY_TICKER, clean_company_name
from .base import Agent
from .editor import LABELS, EditorAgent
from ..params import RATIO_META
from .fundamental import FundamentalAnalystAgent
from .sentiment import SentimentAnalystAgent
from .technical import TechnicalAnalystAgent

LABEL_OF = {k: m["label"] for k, m in RATIO_META.items()}
TABLE_METRICS = ["pe", "pb", "roe", "net_margin", "debt_to_equity", "current_ratio"]
TABLE_METRICS_FIN = ["pe", "pb", "roe", "net_margin"]


@dataclass
class CompanyOutcome:
    listing: Listing
    results: dict[str, AgentResult] = field(default_factory=dict)
    fundamentals: dict = field(default_factory=dict)
    overall: float = 0.0
    weights: dict = field(default_factory=dict)
    agreement: float = 0.0
    coverage: float = 0.0
    warnings: list[str] = field(default_factory=list)
    last_close: float | None = None
    return_1y: float | None = None
    error: str = ""


def _condense_warnings(ranking):
    groups = {}
    for o in ranking:
        for w in o.warnings:
            key = w.split(";")[0][:110]
            groups.setdefault(key, []).append(o.listing.symbol)
    out = []
    for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:10]:
        out.append(f"{k} (spółki: {', '.join(sorted(set(v)))})")
    return out


def _median(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.median(xs)) if xs else None


class SectorAgent(Agent):
    name = "AnalitykSektora"
    role = "Zestawienie porównawcze spółek sektora GPW"

    def __init__(self, settings, llm, bus, researcher, universe, storage=None):
        super().__init__(settings, llm, bus)
        self.researcher = researcher
        self.universe = universe
        self.storage = storage
        null = NullLLM()
        null.name = "none (tryb sektorowy)"
        per_company_llm = llm if self.cfg.get("llm_per_company", False) else null
        args = (settings, per_company_llm, bus)
        self.analysts = {"technical": TechnicalAnalystAgent(*args),
                         "fundamental": FundamentalAnalystAgent(*args),
                         "sentiment": SentimentAnalystAgent(*args)}

    @property
    def cfg(self):
        return self.settings.raw.get("sector", {}) or {}

    def run(self, request, key, note=None):
        note = note or (lambda stage, msg: None)
        t0 = time.perf_counter()
        current_cid.set(request.id)
        sector = SECTORS[key]
        cfg, p = self.cfg, self.params
        members = self.universe.sector_members(
            key, include_newconnect=bool(p.get("sector.include_newconnect")),
            min_market_cap=float(p.get("sector.min_market_cap_pln")),
            limit=int(p.get("sector.max_companies")))
        members = [replace(m, name=NAMES_BY_TICKER.get(m.symbol) or clean_company_name(m.name)) for m in members]
        if not members:
            raise ValueError(f"Nie udało się ustalić składu sektora „{sector['label']}” (lista GPW niedostępna "
                             "lub brak spółek spełniających kryteria).")
        steps = [s for s in ("technical", "fundamental", "sentiment")
                 if s != "sentiment" or p.get("sector.include_sentiment")]
        self.send("Koordynator", "ack", {
            "sector": key, "label": sector["label"], "horizon": request.horizon,
            "companies": [{"ticker": m.symbol, "name": m.name, "market_cap": m.market_cap} for m in members]},
            request.id)
        note("research", f"Sektor {sector['label']}: {len(members)} spółek – pobieranie danych i analizy")
        outcomes = {}
        traces = []
        with ThreadPoolExecutor(max_workers=int(cfg.get("parallel", 3))) as pool:
            futs = {pool.submit(self._analyze_company, request, m, steps): m
                    for m in members}
            for fut in as_completed(futs):
                m = futs[fut]
                oc, trace = fut.result()
                outcomes[m.symbol] = oc
                traces += trace
                note("analysis", f"{m.symbol}: {'błąd – ' + oc.error if oc.error else 'gotowe'}")

        ok = {t: o for t, o in outcomes.items() if not o.error}
        if not ok:
            raise ValueError("Żadna spółka sektora nie została przeanalizowana: "
                             + "; ".join(f"{t}: {o.error}" for t, o in outcomes.items()))
        for o in ok.values():
            o.overall, o.weights = EditorAgent.aggregate(o.results, p)
            o.overall = round(o.overall, 2)
            o.agreement, o.coverage = EditorAgent.quality(o.results, o.weights, p)
        ranking = sorted(ok.values(), key=lambda o: (-o.overall, -o.agreement))
        note("editor", "Zestawienie porównawcze i raport sektorowy")
        synthesis, used_llm = self._synthesis(request, sector, ranking)
        report = self._compose(request, key, sector, ranking, outcomes, synthesis, used_llm,
                               time.perf_counter() - t0)
        self.send("Użytkownik", "report", {
            "report_id": report.id, "title": report.title, "overall_score": report.overall_score,
            "ranking": report.extra.get("ranking"), "path": report.path,
            "seconds": round(time.perf_counter() - t0, 1)}, request.id)
        if self.storage:
            self.storage.save_report(report, trace=self.bus.trace(request.id) + traces)
        note("done", report.id)
        return report

    def _analyze_company(self, parent, m, steps):
        req = AnalysisRequest(query=parent.query, ticker=m.symbol, horizon=parent.horizon,
                              trigger=Trigger.USER)
        plan = AnalysisPlan(request_id=req.id, ticker=m.symbol, company_name=m.name, steps=steps,
                            planned_by="sector")
        ctx = AgentContext(request=req, plan=plan)
        oc = CompanyOutcome(listing=m)
        self.send("Researcher", "request", {"ticker": m.symbol, "company": m.name, "steps": steps,
                                            "horizon": parent.horizon, "query": parent.query}, req.id)
        try:
            ctx.data = self.researcher.run(ctx)
            oc.warnings = list(ctx.data.warnings)
            oc.fundamentals = ctx.data.fundamentals.available()
            oc.last_close = ctx.data.last_close
            c = ctx.data.prices["close"]
            if len(c) > 252:
                oc.return_1y = float(c.iloc[-1] / c.iloc[-253] - 1)
            for k in steps:
                oc.results[k] = self.analysts[k].run(ctx)
        except Exception as exc:
            oc.error = str(exc)[:200]
        return oc, self.bus.trace(req.id)

    def _synthesis(self, request, sector, ranking):
        p = self.params
        zone = float(p.get("aggregation.neutral_zone"))
        brief = [{"spółka": o.listing.name, "ticker": o.listing.symbol, "bilans": o.overall,
                  "orientacja": Orientation.from_score(o.overall, zone).value, "zgodność": o.agreement,
                  "pokrycie": o.coverage,
                  **{LABELS[k]: r.score for k, r in o.results.items() if not r.error},
                  "przesłanki": (o.results.get("fundamental").findings[:4] if o.results.get("fundamental") else [])}
                 for o in ranking]
        prompt = (
            f"Sektor: {sector['label']} (GPW). Horyzont: {request.horizon}. Zapytanie: \"{request.query}\"\n"
            f"Zestawienie spółek (JSON, od najwyższego bilansu przesłanek):\n"
            f"{json.dumps(brief, ensure_ascii=False, default=str)}\n\n"
            "Napisz sekcję 'Podsumowanie sektora i odpowiedź na zapytanie' (2–3 akapity, 150–250 słów) wspierającą "
            "analizę danych: 1) które spółki mają najkorzystniejszy układ przesłanek i z czego on wynika (na podstawie "
            "podanych bilansów i obserwacji), 2) czym różnią się od reszty sektora, 3) ograniczenia zestawienia: różnice "
            "bilansów bywają małe, bilans nie jest prognozą ani rekomendacją, a decyzja należy do użytkownika. "
            "Nie wskazuj spółek do kupna ani sprzedaży. Używaj wyłącznie podanych danych."
        )
        text = self.ask_llm(prompt)
        if text:
            return text, True
        top = [o for o in ranking if Orientation.from_score(o.overall, zone) is Orientation.POSITIVE]
        lead = ranking[0]
        parts = [f"W sektorze „{sector['label']}” przeanalizowano {len(ranking)} spółek (horyzont {request.horizon}); "
                 "zestawienie porządkuje je według bilansu przesłanek."]
        if top:
            parts.append(f"Przewagę przesłanek pozytywnych (bilans ≥ {zone:+.2f}) mają: "
                         + ", ".join(f"{o.listing.name} ({o.overall:+.2f})" for o in top) + ".")
        else:
            parts.append(f"Żadna spółka nie ma przewagi przesłanek pozytywnych (bilans ≥ {zone:+.2f}); najwyższy bilans "
                         f"ma {lead.listing.name} ({lead.overall:+.2f}).")
        if len(ranking) > 1 and ranking[0].overall == ranking[1].overall:
            parts.append("Pierwsze dwie pozycje mają równy bilans – kolejność jest umowna.")
        parts.append("Zestawienie łączy analizę techniczną, fundamentalną oraz nastroje; "
                     "bilans opisuje układ przesłanek, nie prognozę.")
        return " ".join(parts), False

    def _compose(self, request, key, sector, ranking, outcomes, synthesis, used_llm, seconds):
        p = self.params
        zone = float(p.get("aggregation.neutral_zone"))
        rid = new_id()
        reports_dir = Path(self.settings.storage["reports_dir"])
        title = f"Raport sektorowy: {sector['label']} (GPW)"
        L = [f"# {title}", "",
             f"**Data:** {datetime.now():%Y-%m-%d %H:%M} · **Horyzont:** {request.horizon} · "
             f"**Spółek:** {len(ranking)}", "",
             f"> **Zapytanie:** {request.query}", ""]
        L += ["## Zestawienie spółek według bilansu przesłanek", "",
              "| Poz. | Spółka | Bilans łączny | Orientacja | Techniczna | Fundamentalna | "
              "Sentyment | Zgodność | Pokrycie |",
              "|---:|---|---:|---|---:|---:|---:|---:|---:|"]

        def sc(o, k):
            r = o.results.get(k)
            return "b.d." if r is None or r.error else f"{r.score:+.2f}"

        for i, o in enumerate(ranking, 1):
            L.append(f"| {i} | {md_escape(o.listing.name)} ({o.listing.symbol}) | **{o.overall:+.2f}** | "
                     f"{Orientation.from_score(o.overall, zone).value} | {sc(o, 'technical')} | {sc(o, 'fundamental')} | "
                     f"{sc(o, 'sentiment')} | "
                     f"{o.agreement:.0%} | {o.coverage:.0%} |")
        w = p.analysis_weights()
        L += ["", "Wagi analiz: techniczna "
                  f"{w['technical']:g}, fundamentalna {w['fundamental']:g}, sentymentu {w['sentiment']:g} (po normalizacji).", ""]
        gaps = [f"{ranking[i].listing.symbol}/{ranking[i + 1].listing.symbol}" for i in range(len(ranking) - 1)
                if ranking[i].overall == ranking[i + 1].overall]
        if gaps:
            L += [f"> **[UWAGA]** Równy bilans (kolejność umowna): {', '.join(gaps)}.", ""]
        chart = charts.sector_chart([(o.listing.symbol, o.overall,
                                      {LABELS[k]: r.score for k, r in o.results.items() if not r.error})
                                     for o in ranking], sector["label"],
                                    reports_dir / "charts" / f"{rid}_sector.png", zone)
        L += [f"![Zestawienie sektora](charts/{Path(chart).name})", ""]
        L += ["## Podsumowanie sektora i odpowiedź na zapytanie", "", synthesis, ""]

        fin = sector["sector"] == "Financial Services"
        table = TABLE_METRICS_FIN if fin else TABLE_METRICS
        L += ["## Porównanie wskaźników", "",
              "| Spółka | " + " | ".join(LABEL_OF[m] for m in table) + " | Zwrot 12M |",
              "|---|" + "---:|" * (len(table) + 1)]
        pct = {"roe", "net_margin"}

        def fmt(m, v):
            if v is None:
                return "b.d."
            if m in pct:
                return f"{v * 100:.1f}%"
            if m == "debt_to_equity":
                return f"{v:.0f}%"
            return f"{v:.2f}"

        for o in ranking:
            L.append(f"| {o.listing.symbol} | " + " | ".join(fmt(m, o.fundamentals.get(m)) for m in table)
                     + f" | {'b.d.' if o.return_1y is None else f'{o.return_1y * 100:+.1f}%'} |")
        L.append("| **Mediana sektora** | " + " | ".join(
            fmt(m, _median([o.fundamentals.get(m) for o in ranking])) for m in table)
                 + f" | {fmt('roe', _median([o.return_1y for o in ranking])) if _median([o.return_1y for o in ranking]) is not None else 'b.d.'} |")
        L.append("")

        L += ["## Spółki w skrócie", ""]
        for i, o in enumerate(ranking, 1):
            L += [f"### {i}. {md_escape(o.listing.name)} ({o.listing.symbol}) – {o.overall:+.2f}", ""]
            for k, r in o.results.items():
                if r.error:
                    L.append(f"- {LABELS[k]}: błąd analizy ({md_escape(r.error[:120])})")
                    continue
                best = "; ".join(md_escape(x) for x in r.findings[:2])
                L.append(f"- {LABELS[k]} {r.score:+.2f}: {best}")
            alerts = [a for r in o.results.values() for a in r.alerts][:3]
            if alerts:
                L.append("- Alerty: " + " ".join(md_escape(a) for a in alerts))
            L.append("")

        failed = [o for o in outcomes.values() if o.error]
        L += ["## Metodologia, źródła i ograniczenia", "",
              f"- Skład sektora: spółki GPW z branż Yahoo/Morningstar: {', '.join(sector['industries']) or sector['sector']}; "
              f"rynek główny{' i NewConnect' if p.get('sector.include_newconnect') else ''}, kapitalizacja ≥ "
              f"{float(p.get('sector.min_market_cap_pln')) / 1e6:.0f} mln, maks. {int(p.get('sector.max_companies'))} największych.",
              "- Analizy spółek w trybie regułowym (bez LLM) – te same reguły co w raporcie pojedynczej spółki; "
              f"synteza sektora: {'LLM' if used_llm else 'reguły'} (`{self.llm.name}`).",
              f"- Czas: {seconds:.0f} s."]
        if failed:
            L.append("- Nie przeanalizowano: " + "; ".join(f"{o.listing.symbol} ({md_escape(o.error[:80])})" for o in failed))
        warn = _condense_warnings(ranking)
        if warn:
            L += ["", "**Ostrzeżenia dotyczące danych:**", ""] + [f"- {md_escape(w)}" for w in warn]
        L.append("")
        L += parameters_markdown(p, [s for s in ("technical", "fundamental", "sentiment")
                                     if any(s in o.results for o in ranking)], request.horizon, fin)
        md_text = "\n".join(L)
        reports_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{datetime.now():%Y%m%d_%H%M%S}_SEKTOR_{key}_{rid}"
        md_path = reports_dir / f"{stem}.md"
        md_path.write_text(md_text, encoding="utf-8")
        (reports_dir / f"{stem}.html").write_text(render_document(title, md_text), encoding="utf-8")
        avg = float(np.mean([o.overall for o in ranking]))
        rep = Report(id=rid, request=request, ticker=f"SEKTOR:{key}", company_name=f"Sektor: {sector['label']}",
                     title=title, markdown=md_text, overall_score=round(avg, 3),
                     overall_orientation=Orientation.from_score(avg, zone), results={}, charts=[chart],
                     warnings=warn, path=str(md_path))
        rep.extra = {"sector": key, "parameters": p.values(),
                     "ranking": [{"ticker": o.listing.symbol, "name": o.listing.name, "overall": o.overall,
                                  "agreement": o.agreement, "coverage": o.coverage}
                                 for o in ranking]}
        return rep
