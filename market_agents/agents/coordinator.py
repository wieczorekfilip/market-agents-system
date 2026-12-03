from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

from ..bus import Message, current_cid
from ..models import (AgentContext, AgentResult, AnalysisPlan, AnalysisRequest, Report)
from ..tickers import display_name, normalize_ticker, resolve_company
from .base import Agent, AnalystAgent

ProgressCb = Callable[[str, str], None]

KEYWORDS = {
    "technical": r"techniczn|wykres|trend|średni\w* krocz|sma|wsparci|opor|formacj|kurs|chart",
    "fundamental": r"fundament|wycen|c/z|p/e|zysk|przychod|dywidend|bilans|zadłuż|marż|roe|wynik\w* finans|valuation",
    "sentiment": r"sentyment|news|wiadomo|prasa|opini|manipul|plotk|nastroj",
}
HORIZON_RE = {
    "krótki": r"krótk|dzisiaj|jutro|tydzie|day ?trad|swing|najbliższ\w* dni|short",
    "długi": r"długi|długoterm|lata|lat\b|emerytur|ikze|ike|buy and hold|long",
}


class CoordinatorAgent(Agent):
    name = "Koordynator"
    role = "Planowanie i orkiestracja przebiegu analizy"

    def __init__(self, settings, llm, bus, researcher, analysts,
                 editor, storage=None):
        super().__init__(settings, llm, bus)
        self.researcher = researcher
        self.analysts = analysts
        self.editor = editor
        self.storage = storage
        self.universe = None
        self.sector_agent = None

    def handle(self, request, progress=None):
        note = progress or (lambda stage, msg: None)
        t0 = time.perf_counter()
        cid = request.id
        current_cid.set(cid)
        self.bus.publish(Message("Użytkownik" if request.trigger.value == "user" else "Monitoring", self.name,
                                 "query", {"query": request.query, "ticker": request.ticker,
                                           "horizon": request.horizon, "trigger": request.trigger.value}, cid))

        sector = self.rozpoznaj_sektor(request)
        if sector:
            note("plan", f"Zapytanie sektorowe: {sector} – przekazuję do Analityka Sektora")
            self.send(self.sector_agent.name, "sector", {"sector": sector, "query": request.query}, cid)
            request.horizon = self.ustal_horyzont(request)
            return self.sector_agent.run(request, sector, note)

        note("plan", "Planowanie przebiegu analizy")
        plan = self.planuj_przebieg_analizy(request)
        self.send("*", "plan", plan.__dict__, cid)
        if not plan.ticker:
            raise ValueError("Nie rozpoznano spółki w zapytaniu. Podaj ticker spółki z GPW (np. PKN.WA, CDR) "
                             "lub nazwę spółki, albo zapytaj o sektor (np. „analiza banków”).")
        if self.universe is not None:
            ok, why = self.universe.check(plan.ticker)
            if not ok:
                raise ValueError(why)
            if plan.company_name in ("", plan.ticker):
                plan.company_name = self.universe.name(plan.ticker) or plan.ticker
        ctx = AgentContext(request=request, plan=plan)

        note("research", f"Pobieranie danych dla {plan.ticker}")
        self.przekaz_kontekst_do_agentow(ctx, [self.researcher.name], topic="request")
        ctx.data = self.researcher.run(ctx)
        if self.universe is not None and not self.universe.all():
            ctx.data.warnings.append("Lista spółek GPW jest niedostępna – sprawdzono tylko sufiks .WA; przynależność do GPW "
                                     "nie została zweryfikowana.")

        note("analysis", "Analizy: " + ", ".join(plan.steps))
        ctx.results = self.uruchom_analizy(ctx, note)

        note("editor", "Redakcja raportu końcowego")
        self.przekaz_kontekst_do_agentow(ctx, [self.editor.name])
        report = self.editor.run(ctx)
        report.request = request

        self.send("Użytkownik", "report", {
            "report_id": report.id, "title": report.title, "overall_score": report.overall_score,
            "overall_orientation": report.overall_orientation.value, "path": report.path,
            "seconds": round(time.perf_counter() - t0, 1)}, cid)
        if self.storage:
            self.storage.save_report(report, trace=self.bus.trace(cid))
        note("done", report.id)
        return report

    def rozpoznaj_sektor(self, request):
        if request.ticker or request.trigger.value == "monitor" or self.sector_agent is None:
            return None
        from ..gpw import detect_sector, has_sector_intent
        key = detect_sector(request.query)
        if not key:
            return None
        company, _ = resolve_company(request.query)
        return key if (not company or has_sector_intent(request.query)) else None

    @staticmethod
    def ustal_horyzont(request):
        if request.horizon in HORIZON_WEIGHTS_KEYS:
            return request.horizon
        q = request.query.lower()
        for h, rx in HORIZON_RE.items():
            if re.search(rx, q):
                return h
        return "średni"

    def planuj_przebieg_analizy(self, request):
        rule_ticker, rule_name = (normalize_ticker(request.ticker), display_name(normalize_ticker(request.ticker))) \
            if request.ticker else resolve_company(request.query)
        q = request.query.lower()
        steps = [k for k, rx in KEYWORDS.items() if re.search(rx, q)]
        if not steps or re.search(r"pełn|kompleks|całoś|ogóln|raport|czy warto|kupić|sprzedać|ocen", q):
            steps = ["technical", "fundamental", "sentiment"]
        if request.trigger.value == "monitor":
            steps = ["technical", "fundamental", "sentiment"]
        explicit = request.horizon if request.horizon in HORIZON_WEIGHTS_KEYS else ""
        horizon = explicit or "średni"
        for h, rx in HORIZON_RE.items():
            if not explicit and re.search(rx, q):
                horizon = h
        plan = AnalysisPlan(request_id=request.id, ticker=rule_ticker,
                            company_name=request.company_name or rule_name,
                            steps=[s for s in ("technical", "fundamental", "sentiment")
                                   if s in steps and s in self.analysts],
                            planned_by="rules")

        llm_plan = self.ask_llm(
            "Zaplanuj analizę spółki giełdowej na podstawie zapytania użytkownika.\n"
            f"Zapytanie: \"{request.query}\"\n"
            f"Wstępnie rozpoznana spółka: {rule_ticker or 'nie rozpoznano'} ({rule_name or '-'})\n"
            "Zwróć JSON z polami:\n"
            ' "ticker": symbol spółki notowanej na GPW w formacie Yahoo Finance z sufiksem .WA '
            '(np. PKN.WA); system analizuje WYŁĄCZNIE spółki z GPW – dla innych zwróć "",\n'
            ' "company": pełna nazwa spółki,\n'
            ' "analyses": podzbiór ["technical","fundamental","sentiment"] potrzebny do odpowiedzi '
            "(gdy pytanie ogólne – wszystkie trzy),\n"
            ' "horizon": "krótki" | "średni" | "długi",\n'
            ' "focus": jedno zdanie – na czym ma się skupić raport.',
            json_mode=True, fast=True)
        if isinstance(llm_plan, dict):
            plan.planned_by = "llm"
            llm_ticker = normalize_ticker(str(llm_plan.get("ticker") or ""))
            if not plan.ticker and re.fullmatch(r"[A-Z0-9\-]{1,6}\.WA", llm_ticker or "-"):
                plan.ticker = llm_ticker
                plan.company_name = str(llm_plan.get("company") or llm_ticker)
            an = [a for a in (llm_plan.get("analyses") or []) if a in self.analysts]
            if an and request.trigger.value != "monitor":
                plan.steps = [s for s in ("technical", "fundamental", "sentiment") if s in an]
            if not explicit and llm_plan.get("horizon") in HORIZON_WEIGHTS_KEYS:
                horizon = llm_plan["horizon"]
            plan.focus = str(llm_plan.get("focus") or "")[:300]
        request.horizon = horizon
        plan.company_name = plan.company_name or display_name(plan.ticker)
        plan.rationale = f"Analizy: {plan.steps}; horyzont: {horizon}"
        return plan

    def przekaz_kontekst_do_agentow(self, ctx, agents, topic="context"):
        from .researcher import describe_bundle
        summary = {"ticker": ctx.plan.ticker, "company": ctx.plan.company_name, "steps": ctx.plan.steps,
                   "horizon": ctx.request.horizon, "query": ctx.request.query, "focus": ctx.plan.focus,
                   "planned_by": ctx.plan.planned_by}
        if ctx.data is not None:
            summary["data"] = describe_bundle(ctx.data)
        if ctx.results:
            summary["results"] = {k: r.to_dict() for k, r in ctx.results.items()}
        for a in agents:
            self.send(a, topic, summary, ctx.request.id)

    def uruchom_analizy(self, ctx, note):
        selected = {k: self.analysts[k] for k in ctx.plan.steps}
        self.przekaz_kontekst_do_agentow(ctx, [a.name for a in selected.values()])
        results = {}
        with ThreadPoolExecutor(max_workers=len(selected) or 1) as pool:
            futures = {pool.submit(agent.run, ctx): key for key, agent in selected.items()}
            for fut in as_completed(futures):
                key = futures[fut]
                results[key] = fut.result()
                note("analysis", f"{selected[key].name}: gotowe")
        return {k: results[k] for k in ctx.plan.steps if k in results}


HORIZON_WEIGHTS_KEYS = {"krótki", "średni", "długi"}
