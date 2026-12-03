from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

from ..bus import current_cid
from ..fundamental_models import is_financial
from ..models import AgentContext, AgentResult, Orientation, Report, Trigger, new_id
from ..params import ParamSet
from ..report_params import parameters_markdown
from ..report_style import md_escape, render_document, safe_url
from .base import Agent

LABELS = {"technical": "Analiza techniczna", "fundamental": "Analiza fundamentalna",
          "sentiment": "Analiza sentymentu"}


class EditorAgent(Agent):
    name = "Redaktor"
    role = "Zestawienie wyników i redakcja raportu końcowego"

    def run(self, ctx):
        cid = ctx.request.id
        current_cid.set(cid)
        self.send("Koordynator", "ack", {"status": "start", "agents": list(ctx.results)}, cid)
        overall, weights = self.aggregate(ctx.results, self.params)
        orientation = Orientation.from_score(overall, self.params.get("aggregation.neutral_zone"))
        synthesis, used_llm = self.synthesize(ctx, overall, orientation, weights)
        report = self.compose(ctx, overall, orientation, weights, synthesis, used_llm)
        self.save(report)
        self.send("Koordynator", "report", {
            "report_id": report.id, "overall_score": overall, "orientation": orientation.value, "weights": weights,
            "horizon": ctx.request.horizon, "conflicts": self.conflicts(ctx.results, self.params),
            "synthesis_by": "LLM" if used_llm else "reguły", "synthesis": synthesis, "path": report.path}, cid)
        return report

    @staticmethod
    def excluded(results, params=None):
        p = params or ParamSet.defaults()
        base, minc = p.analysis_weights(), float(p.get("aggregation.min_coverage"))
        out = {}
        for k, r in results.items():
            if base.get(k, 1.0) <= 0:
                continue
            if r.error:
                out[k] = "błąd analizy"
            elif r.coverage <= 0:
                out[k] = "brak danych (pokrycie 0%)"
            elif r.coverage < minc:
                out[k] = f"pokrycie {r.coverage:.0%} poniżej progu {minc:.0%}"
        return out

    @staticmethod
    def aggregate(results, params=None):
        p = params or ParamSet.defaults()
        base = p.analysis_weights()
        skip = EditorAgent.excluded(results, p)
        eff = {k: base.get(k, 1.0) for k in results if k not in skip and base.get(k, 1.0) > 0}
        total = sum(eff.values())
        if total == 0:
            return 0.0, {}
        weights = {k: v / total for k, v in eff.items()}
        score = sum(results[k].score * w for k, w in weights.items())
        return round(score, 3), {k: round(v, 3) for k, v in weights.items()}

    @staticmethod
    def quality(results, weights,
                params=None):
        base = (params or ParamSet.defaults()).analysis_weights()
        agr = sum(results[k].agreement * w for k, w in weights.items())
        planned = {k: base.get(k, 1.0) for k in results if base.get(k, 1.0) > 0}
        tot = sum(planned.values())
        cov = sum((0.0 if results[k].error else results[k].coverage) * w for k, w in planned.items()) / tot if tot else 0.0
        return round(agr, 2), round(cov, 2)

    @staticmethod
    def conflicts(results, params=None):
        p = params or ParamSet.defaults()
        gap = float(p.get("aggregation.conflict.min_gap"))
        out = []
        skip = EditorAgent.excluded(results, p)
        keys = [k for k in results if k not in skip and not results[k].error and results[k].coverage > 0]
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                ra, rb = results[a], results[b]
                if ra.score * rb.score < 0 and abs(ra.score - rb.score) >= gap:
                    out.append(f"{LABELS.get(a, a)} ({ra.score:+.2f}) i {LABELS.get(b, b).lower()} "
                               f"({rb.score:+.2f}) wskazują przeciwnie.")
        return out

    def synthesize(self, ctx, overall, orientation,
                   weights):
        results = ctx.results
        conflicts = self.conflicts(results, self.params)
        alerts = [a for r in results.values() for a in r.alerts]
        brief = {k: {"bilans": r.score, "zgodność": r.agreement, "pokrycie": r.coverage,
                     "orientacja": r.orientation.value, "opis": r.summary, "obserwacje": r.findings[:8],
                     "alerty": r.alerts}
                 for k, r in results.items()}
        event_txt = ""
        if ctx.request.event:
            event_txt = f"Analiza uruchomiona automatycznie po zdarzeniu: {ctx.request.event.description}\n"
        prompt = (
            f"Spółka: {ctx.plan.company_name} ({ctx.plan.ticker}). Horyzont: {ctx.request.horizon}.\n"
            f"{event_txt}Zapytanie użytkownika: \"{ctx.request.query}\"\n"
            f"Na co zwrócić uwagę: {ctx.plan.focus or 'ogólny przegląd przesłanek'}\n\n"
            f"Wyniki analityków (JSON; bilans to średnia przesłanek +1/0/−1, zgodność i pokrycie w skali 0–1):\n"
            f"{json.dumps(brief, ensure_ascii=False, default=str)}\n\n"
            f"Bilans łączny: {overall:+.2f} ({orientation.value}); wagi analiz: {weights}.\n"
            f"Sprzeczności: {conflicts or 'brak'}\nAlerty: {alerts or 'brak'}\n\n"
            "Jako redaktor raportu napisz sekcję 'Podsumowanie i odpowiedź na zapytanie' (2–3 akapity, łącznie "
            "120–220 słów) wspierającą analizę danych:\n"
            "1) odpowiedz na zapytanie w zakresie, w jakim pozwalają dane – wskaż, co mówią przesłanki sprzyjające, "
            "a co niesprzyjające; nie formułuj rekomendacji kupna, sprzedaży ani prognozy kursu, decyzja należy do "
            "użytkownika,\n"
            "2) zestaw wnioski z analiz, wskaż gdzie są zgodne, a gdzie sprzeczne i jak wpływa na to zgodność "
            "wskazań oraz pokrycie danymi,\n"
            "3) wymień 2–3 najważniejsze ryzyka i czynniki do obserwacji oraz braki w danych.\n"
            "Podaj bilans łączny oraz bilans każdej analizy dokładnie w takiej postaci, jak w danych. "
            "Używaj wyłącznie podanych danych. Bez nagłówków, bez list wypunktowanych."
        )
        anchors = {"Bilans łączny": overall} | {f"{LABELS.get(k, k)}, bilans": r.score
                                                 for k, r in results.items() if not r.error and r.coverage > 0}
        text = self.ask_llm(prompt, anchors=anchors)
        if text:
            return text, True
        parts = [f"Łączny bilans przesłanek dla {ctx.plan.company_name} ({ctx.plan.ticker}) w horyzoncie "
                 f"{ctx.request.horizon}m wynosi {overall:+.2f} – {orientation.value}."]
        for k, r in results.items():
            if not r.error:
                parts.append(f"{LABELS.get(k, k)}: {r.score:+.2f} (zgodność {r.agreement:.0%}, pokrycie {r.coverage:.0%}).")
        pos = [next((f for f in r.findings if f.startswith("Przesłanka sprzyjająca")), None) for r in results.values()]
        neg = [next((f for f in r.findings if f.startswith("Przesłanka niesprzyjająca")), None) for r in results.values()]
        pos, neg = [f for f in pos if f], [f for f in neg if f]
        if pos:
            parts.append("Wśród przesłanek sprzyjających: " + "; ".join(f.split(": ", 1)[1] for f in pos) + ".")
        if neg:
            parts.append("Wśród przesłanek niesprzyjających: " + "; ".join(f.split(": ", 1)[1] for f in neg) + ".")
        if conflicts:
            parts.append("Uwaga na rozbieżne wskazania: " + " ".join(conflicts))
        else:
            parts.append("Bilanse poszczególnych analiz są zgodne co do kierunku.")
        if alerts:
            parts.append("Najważniejsze ostrzeżenia: " + " ".join(alerts[:3]))
        return " ".join(parts), False

    def compose(self, ctx, overall, orientation, weights,
                synthesis, used_llm):
        req, plan, data = ctx.request, ctx.plan, ctx.data
        rid = new_id()
        rel = lambda p: os.path.relpath(p, Path(self.settings.storage["reports_dir"])).replace("\\", "/")
        L = []
        title = f"Raport: {plan.company_name} ({plan.ticker})"
        L += [f"# {title}", ""]
        L += [f"**Data:** {datetime.now():%Y-%m-%d %H:%M} · **Horyzont:** {req.horizon} · "
              f"**Wyzwalacz:** {'zapytanie użytkownika' if req.trigger == Trigger.USER else 'zdarzenie rynkowe'}", ""]
        L += [f"> **Zapytanie:** {req.query}", ""]
        if req.event:
            L += [f"> **[ZDARZENIE RYNKOWE]** {req.event.description}", ""]
        L += ["## Bilans przesłanek", "",
              "Bilans to średnia ocen reguł: +1 przesłanka sprzyjająca, 0 neutralna, −1 niesprzyjająca. Zgodność mierzy, "
              "jak jednomyślne są reguły (0–100%), a pokrycie – jaka część reguł dała się ocenić.", "",
              "| Obszar | Bilans [−1…+1] | Orientacja | Zgodność | Pokrycie | Waga |", "|---|---:|---|---:|---:|---:|"]
        for k, r in ctx.results.items():
            L.append(f"| {LABELS.get(k, k)} | {r.score:+.2f} | {r.orientation.value} | {r.agreement:.0%} | "
                     f"{r.coverage:.0%} | {weights.get(k, 0):.0%} |")
        agr, cov = self.quality(ctx.results, weights, self.params)
        L += [f"| **Łącznie** | **{overall:+.2f}** | **{orientation.value}** | {agr:.0%} | {cov:.0%} | |", ""]
        skipped = self.excluded(ctx.results, self.params)
        if skipped:
            L += ["> **Pominięto w bilansie łącznym:** " + "; ".join(
                f"{LABELS.get(k, k).lower()} – {why}" for k, why in skipped.items()) + ".", ""]
        if data and data.last_close:
            L += [f"Ostatni kurs zamknięcia: **{data.last_close:.2f}** "
                  f"{data.fundamentals.currency or ''} ({data.prices.index[-1]:%Y-%m-%d}).", ""]
        L += ["## Podsumowanie i odpowiedź na zapytanie", "", synthesis, ""]

        all_alerts = [a for r in ctx.results.values() for a in r.alerts]
        if all_alerts:
            L += ["## Alerty", ""] + [f"- {a}" for a in all_alerts] + [""]

        for k, r in ctx.results.items():
            L += [f"## {LABELS.get(k, k)}", "", r.summary, ""]
            if r.findings:
                L += [f"- {md_escape(f)}" for f in r.findings] + [""]
            for c in r.charts:
                L += [f"![{LABELS.get(k, k)}]({rel(c)})", ""]
            if k == "sentiment" and r.metrics.get("manipulation_examples"):
                L += ["**Przykłady treści oznaczonych jako potencjalnie manipulacyjne:**", ""]
                for ex in r.metrics["manipulation_examples"]:
                    L.append(f"- _{ex['source']}_ ({ex['author'] or 'anonim'}): "
                             f"`{ex['text'][:140].replace('`', chr(39))}` – {', '.join(ex['reasons'][:3])}")
                L.append("")
            if r.error:
                L += [f"> Błąd agenta: {r.error}", ""]

        financial = bool(data and is_financial(data.fundamentals))
        L += parameters_markdown(self.params, list(ctx.results), req.horizon, financial)

        L += ["## Źródła danych i metadane", ""]
        if data:
            for kind, src in data.sources.items():
                L.append(f"- {kind}: `{src}`")
            if data.news:
                L += ["", "Wybrane artykuły:"]
                L += [f"- [{md_escape(n.title[:110])}]({safe_url(n.url)})" if safe_url(n.url)
                      else f"- {md_escape(n.title[:110])}" for n in data.news[:8]]
        grounding = [m.payload["grounding"] for m in self.bus.trace(req.id)
                     if m.topic == "llm_response" and (m.payload or {}).get("grounding")]
        counts = {a: sum(1 for g in grounding if g["action"].split("+")[0] == a or g["action"].endswith("+" + a))
                  for a in ("ok", "retried", "anchored", "rejected", "flagged")}
        L += ["", f"- Plan analizy: {', '.join(plan.steps)} (zaplanowany przez: {plan.planned_by})",
              f"- Model językowy: `{self.llm.name}` / `{self.llm.model or '–'}` "
              f"(synteza: {'LLM' if used_llm else 'reguły'})"]
        if grounding:
            L.append(f"- Zakotwiczenie opisów modelu (tryb {grounding[0]['mode']}): {len(grounding)} opisów; zgodnych {counts['ok']}, "
                     f"poprawionych po ponowieniu {counts['retried']}, uzupełnionych o wartości z analizy {counts['anchored']}, "
                     f"odrzuconych i zastąpionych opisem regułowym {counts['rejected']}, oznaczonych bez zmiany {counts['flagged']}.")
        L += [
              "- Czas pracy agentów: " + ", ".join(f"{k} {r.duration_s:.1f}s" for k, r in ctx.results.items()),
              ""]
        warnings = list(data.warnings) if data else []
        llm_msgs = self.bus.trace(req.id)
        asked = sum(1 for m in llm_msgs if m.topic == "llm_request")
        failed = [m for m in llm_msgs if m.topic == "llm_response" and not (m.payload or {}).get("ok", True)]
        if failed:
            warnings.append(f"Model językowy nie odpowiedział na {len(failed)} z {asked} zapytań "
                            f"({str(failed[0].payload.get('error', 'błąd'))[:90]}) – w tych miejscach użyto reguł.")
        suspect = sorted({n for m in self.bus.trace(req.id) if m.topic == "llm_response"
                          for n in (m.payload or {}).get("unsupported_numbers", [])}, key=float)
        rejected = [g for g in grounding if g["action"] == "rejected"]
        if rejected:
            why = sorted({n for g in rejected for n in g["unsupported"]} | {a for g in rejected for a in g["advice"]})
            warnings.append(f"Odrzucono {len(rejected)} opisów modelu językowego i użyto opisów regułowych "
                            f"({'liczby spoza danych lub rekomendacja: ' + ', '.join(why) if why else 'naruszenie zasad'}).")
        flagged = [g for g in grounding if g["action"] == "flagged" and (g["unsupported"] or g["advice"])]
        if flagged:
            warnings.append("Liczby lub rekomendacje w opisach modelu językowego, których nie ma w danych wejściowych "
                            "(do weryfikacji): " + ", ".join(sorted({n for g in flagged for n in g["unsupported"]}
                                                                    | {a for g in flagged for a in g["advice"]})) + ".")
        if warnings:
            L += ["**Ostrzeżenia dotyczące danych:**", ""] + [f"- {w}" for w in warnings] + [""]
        charts = [c for r in ctx.results.values() for c in r.charts]
        report = Report(id=rid, request=req, ticker=plan.ticker, company_name=plan.company_name,
                        title=title, markdown="\n".join(L), overall_score=overall,
                        overall_orientation=orientation, results=ctx.results, charts=charts, warnings=warnings)
        report.extra = {"parameters": self.params.values(), "weights": weights, "overall_agreement": agr,
                        "overall_coverage": cov, "excluded": skipped, "unsupported_numbers": suspect,
                        "grounding": {"texts": len(grounding), "actions": counts}}
        return report

    def save(self, report):
        out_dir = Path(self.settings.storage["reports_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{report.created_at:%Y%m%d_%H%M%S}_{report.ticker.replace('.', '_')}_{report.id}"
        md_path = out_dir / f"{stem}.md"
        md_path.write_text(report.markdown, encoding="utf-8")
        (out_dir / f"{stem}.html").write_text(
            render_document(report.title, report.markdown), encoding="utf-8")
        report.path = str(md_path)
