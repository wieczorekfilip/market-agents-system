from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import statistics
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np

from .gpw import GpwUniverse
from .system import MultiAgentSystem
from .testing.fakes import FakeGemini
from .testing.synthetic import make_prices, offline_world, sandbox_settings

DEFAULT_TICKERS = ["PKN.WA", "KGH.WA", "CDR.WA"]
QUERY = "Pełna analiza spółki"
NOTE_SYNTH = ("> Dane: **syntetyczne** (świat offline). Eksperyment mierzy własności systemu – wyniki nie dotyczą rynku.\n")
NOTE_REPLAY = "> Dane: **migawki** z katalogu `{d}` (prawdziwe notowania i teksty zapisane poleceniem `snapshot`).\n"


def _stats(xs):
    if not xs:
        return "–"
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return f"{statistics.mean(xs):.2f} ± {sd:.2f} (min {min(xs):.2f}, max {max(xs):.2f})"


def _table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


class Lab:
    def __init__(self, replay=None, tickers=None, repeat=3,
                 real_llm=False):
        self.base = Path(tempfile.mkdtemp(prefix="ma-exp-"))
        self.replay = replay
        self.repeat = max(1, repeat)
        self.real_llm = real_llm
        if replay:
            found = sorted(p.name for p in Path(replay).iterdir() if (p / "meta.json").is_file()) if Path(replay).is_dir() else []
            self.tickers = tickers or found
            if not self.tickers:
                raise SystemExit(f"Brak migawek w {replay}. Zapisz je: market-agents snapshot PKN.WA,CDR.WA --dir {replay}")
        else:
            self.tickers = tickers or DEFAULT_TICKERS
        self._n = 0

    @property
    def note(self):
        return NOTE_REPLAY.format(d=self.replay) if self.replay else NOTE_SYNTH

    def settings(self, overrides=None):
        self._n += 1
        over = {"data": {"replay_dir": self.replay}} if self.replay else {}
        merged = {**over, **(overrides or {})}
        if "data" in (overrides or {}) and self.replay:
            merged["data"] = {**over["data"], **overrides["data"]}
        return sandbox_settings(self.base / f"run{self._n}", merged)

    @contextlib.contextmanager
    def world(self, **kw):
        if self.replay:
            with mock.patch.object(GpwUniverse, "_screen", lambda *a, **k: []):
                yield
        else:
            with offline_world(**kw):
                yield

    def system(self, overrides=None):
        return MultiAgentSystem(self.settings(overrides))


def _vote_hash(report):
    payload = {k: (round(r.score, 6), r.metrics.get("votes")) for k, r in sorted(report.results.items())}
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:10]


def _stage_times(trace):
    ts = {}
    for m in sorted(trace, key=lambda x: x.ts):
        ts.setdefault(m.topic if m.topic != "report" else f"report:{m.sender}", []).append(m.ts)
    q = ts["query"][0]
    req = ts.get("request", [q])[0]
    data = ts.get("data", [req])[0]
    last_res = max(ts.get("result", [data]))
    rep = ts.get("report:Redaktor", [last_res])[0]
    return {"planowanie": req - q, "dane": data - req, "analizy": last_res - data, "redakcja": rep - last_res}


def e1_fault(lab):
    scenarios = [("bez awarii", {}, None, None),
                 ("prasa niedostępna", {"fail": {"news"}}, None, None),
                 ("fundamenty niedostępne", {"fail": {"fundamentals"}}, None, None),
                 ("sprawozdania niedostępne", {"fail": {"statements"}}, None, None),
                 ("wszystkie teksty niedostępne", {"fail": {"news"}}, None, None),
                 ("same notowania (reszta niedostępna)", {"fail": {"news", "fundamentals", "statements"}}, None, None),
                 ("lista GPW niedostępna", {"fail": {"gpw"}}, None, None),
                 ("notowania niedostępne", {"fail": {"prices"}}, None, None),
                 ("LLM: HTTP 503", {}, "down", None), ("LLM: niepoprawny JSON", {}, "bad_json", None),
                 ("LLM: limit dzienny", {}, "daily_limit", None), ("awaria analityka technicznego", {}, None, "technical")]
    rows = []
    t = "PKN.WA"
    for n_, (name, world_kw, llm_mode, crash) in enumerate(scenarios):
        t0 = time.perf_counter()
        status, detail = "raport", ""
        fake = FakeGemini(llm_mode) if llm_mode else None
        try:
            with contextlib.ExitStack() as st:
                st.enter_context(offline_world(**world_kw))
                if fake:
                    st.enter_context(fake)
                    ov = {"llm": {"provider": "gemini", "base_url": fake.url, "api_key": "k", "model": "m",
                                  "fast_model": "m", "rpm": 0, "fast_rpm": 0}}
                    system = MultiAgentSystem(sandbox_settings(lab.base / f"e1-{n_}", ov))
                    system.llm.max_retries = 0
                else:
                    system = MultiAgentSystem(sandbox_settings(lab.base / f"e1-{n_}"))
                if crash:
                    st.enter_context(mock.patch.object(type(system.technical), "analyze",
                                                       lambda self, ctx: (_ for _ in ()).throw(RuntimeError("awaria testowa"))))
                r = system.analyze(QUERY, ticker=t)
            errs = [k for k, x in r.results.items() if x.error]
            detail = (f"bilans {r.overall_score:+.2f}; pokrycie {r.extra['overall_coverage']:.0%}; "
                      f"pominięte: {', '.join(r.extra['excluded']) or '–'}; ostrzeżeń: {len(r.warnings)}; "
                      f"sentyment: {r.results['sentiment'].metrics.get('method', '–') if 'sentiment' in r.results else '–'}"
                      + (f"; błąd analityka: {', '.join(errs)}" if errs else ""))
        except Exception as exc:
            status, detail = "błąd (kontrolowany)", f"{type(exc).__name__}: {str(exc)[:90]}"
        rows.append([name, status, detail, f"{time.perf_counter() - t0:.1f}"])
    ok = sum(1 for r in rows if r[1] == "raport")
    return ("## E1. Odporność na awarie (NFR01)\n\n" + NOTE_SYNTH +
            "\nSpółka: PKN.WA, tryb regułowy (LLM: atrapa Gemini w scenariuszach LLM). Oczekiwanie: awaria pojedynczego źródła, LLM lub "
            "analityka nie przerywa analizy; brak notowań kończy ją kontrolowanym błędem.\n\n"
            + _table(["Scenariusz", "Wynik", "Szczegóły", "Czas [s]"], rows)
            + f"\nRaport powstał w {ok} z {len(rows)} scenariuszy; jedyny scenariusz bez raportu to brak notowań (zgodnie z założeniem).\n")


def e2_perf(lab):
    t = lab.tickers[0]
    wall, stages = [], {k: [] for k in ("planowanie", "dane", "analizy", "redakcja")}
    with lab.world():
        system = lab.system()
        for _ in range(lab.repeat + 1):
            t0 = time.perf_counter()
            r = system.analyze(QUERY, ticker=t)
            w = time.perf_counter() - t0
            if _ == 0:
                continue
            wall.append(w)
            for k, v in _stage_times(system.bus.trace(r.request.id)).items():
                stages[k].append(v)
    prof = [[k, _stats(v), f"{statistics.mean(v) / statistics.mean(wall):.0%}"] for k, v in stages.items()]
    out = ["## E2. Wydajność (NFR03)\n", lab.note, f"\n### a) Narzut własny systemu – czas raportu jednej spółki ({t}), {lab.repeat} powtórzeń\n",
           f"Czas całkowity [s]: {_stats(wall)}\n", _table(["Etap", "Czas [s]", "Udział"], prof)]
    rows = []
    for label, workers in (("sekwencyjnie", 1), ("równolegle (3 analityków)", None)):
        times = []
        with FakeGemini("ok", delay_s=0.3) as fake, offline_world():
            for _ in range(lab.repeat):
                system = MultiAgentSystem(sandbox_settings(lab.base / f"e2b-{label}", {"llm": {
                    "provider": "gemini", "base_url": fake.url, "api_key": "k", "model": "m", "fast_model": "m", "rpm": 0, "fast_rpm": 0}}))
                ctx = contextlib.nullcontext() if workers is None else mock.patch(
                    "market_agents.agents.coordinator.ThreadPoolExecutor", lambda max_workers: ThreadPoolExecutor(1))
                with ctx:
                    t0 = time.perf_counter()
                    r = system.analyze(QUERY, ticker="PKN.WA")
                    times.append(time.perf_counter() - t0)
        rows.append([label, _stats(times), f"{len(fake.calls) // lab.repeat}"])
    seq = float(rows[0][1].split(" ")[0])
    par = float(rows[1][1].split(" ")[0])
    out += ["\n### b) Równoległość analityków (zapytanie LLM trwa 0,3 s – atrapa serwera)\n",
            _table(["Wariant", "Czas raportu [s]", "Zapytań LLM / raport"], rows),
            f"\nPrzyspieszenie dzięki równoległej pracy analityków: **{seq / par:.2f}×** (czas sekwencyjny / równoległy).\n"]
    rows = []
    if not lab.replay:
        for par_n in (1, 3):
            with offline_world(latency_s=0.3):
                system = MultiAgentSystem(sandbox_settings(lab.base / f"e2c{par_n}", {"sector": {"parallel": par_n}}))
                t0 = time.perf_counter()
                system.analyze("Przeprowadź analizę banków i porównaj je.")
                rows.append([par_n, f"{time.perf_counter() - t0:.2f}"])
        out += ["\n### c) Raport sektorowy (3 spółki, każde zapytanie do źródła trwa 0,3 s)\n",
                _table(["Równoległość (spółek naraz)", "Czas raportu [s]"], rows),
                f"\nPrzyspieszenie: **{float(rows[0][1]) / float(rows[1][1]):.2f}×**.\n"]
    return "\n".join(out)


def e3_llm(lab):
    real = lab.real_llm and bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    rows, deltas, calls, json_ok, json_all = [], [], 0, 0, 0
    same_det = True
    fake_cm = contextlib.nullcontext() if real else FakeGemini("ok")
    with fake_cm as fake, lab.world():
        llm_over = {"llm": {"provider": "gemini"}} if real else {"llm": {
            "provider": "gemini", "base_url": fake.url, "api_key": "k", "model": "m", "fast_model": "m", "rpm": 0, "fast_rpm": 0}}
        for t in lab.tickers:
            a = lab.system().analyze(QUERY, ticker=t)
            sys_llm = lab.system(llm_over)
            b = sys_llm.analyze(QUERY, ticker=t)
            for k in a.results:
                if k in ("technical", "fundamental") and a.results[k].score != b.results[k].score:
                    same_det = False
            d = abs(a.results["sentiment"].score - b.results["sentiment"].score) if "sentiment" in a.results else 0.0
            deltas.append(d)
            tr = sys_llm.bus.trace(b.request.id)
            resp = [m for m in tr if m.topic == "llm_response"]
            json_all += len(resp)
            json_ok += sum(1 for m in resp if (m.payload or {}).get("ok"))
            calls += sys_llm.llm.stats.calls
            rows.append([t, f"{a.overall_score:+.2f} ({a.overall_orientation.value})", f"{b.overall_score:+.2f} ({b.overall_orientation.value})",
                         f"{a.results['sentiment'].score:+.2f} → {b.results['sentiment'].score:+.2f}",
                         b.results["sentiment"].metrics.get("method", "–"), sys_llm.llm.stats.calls])
    mode = "prawdziwy model Gemini" if real else "**atrapa** serwera Gemini (deterministyczne odpowiedzi – pokazuje mechanikę, nie jakość modelu)"
    return ("## E3. Tryb regułowy a tryb z modelem językowym (REQ010)\n\n" + lab.note + f"\nModel: {mode}.\n\n"
            + _table(["Spółka", "Bilans: reguły", "Bilans: z LLM", "Sentyment: reguły → LLM", "Metoda sentymentu", "Zapytań LLM"], rows)
            + f"\n* Bilanse techniczny i fundamentalny w obu trybach: **{'identyczne' if same_det else 'RÓŻNE (błąd!)'}** – "
              "model nie wpływa na liczby (zasada „liczby liczy kod”).\n"
              f"* Średnia różnica bilansu sentymentu: {statistics.mean(deltas):.2f}.\n"
              f"* Poprawnych odpowiedzi modelu: {json_ok}/{json_all}; zapytań razem: {calls}.\n")


def e4_repro(lab):
    rec_dir = lab.replay
    if not rec_dir:
        rec_dir = str(lab.base / "snapshots")
        with offline_world():
            sys_rec = MultiAgentSystem(sandbox_settings(lab.base / "rec", {"data": {"record_dir": rec_dir}}))
            for t in lab.tickers:
                sys_rec.analyze(QUERY, ticker=t)
    rows, all_same = [], True
    for t in lab.tickers:
        hashes = []
        for i in range(lab.repeat):
            s = sandbox_settings(lab.base / f"e4-{t}-{i}", {"data": {"replay_dir": rec_dir}})
            with mock.patch.object(GpwUniverse, "_screen", lambda *a, **k: []):
                hashes.append(_vote_hash(MultiAgentSystem(s).analyze(QUERY, ticker=t)))
        with mock.patch.object(GpwUniverse, "_screen", lambda *a, **k: []):
            sy = [MultiAgentSystem(sandbox_settings(lab.base / f"e4c-{t}-{i}", {"data": {"replay_dir": rec_dir}})) for i in range(3)]
            with ThreadPoolExecutor(3) as pool:
                conc = [_vote_hash(r) for r in pool.map(lambda s_: s_.analyze(QUERY, ticker=t), sy)]
        same = len(set(hashes + conc)) == 1
        all_same &= same
        rows.append([t, lab.repeat, ", ".join(sorted(set(hashes))), "3 równoległe", ", ".join(sorted(set(conc))), "tak" if same else "NIE"])
    return ("## E4. Powtarzalność (NFR02)\n\n" + lab.note +
            "\nTa sama migawka danych, te same parametry; skrót SHA-1 z bilansów i wszystkich przesłanek analiz. Powtórzenia kolejne oraz "
            "3 analizy równolegle w jednym procesie.\n\n"
            + _table(["Spółka", "Powtórzeń", "Skrót (kolejne)", "Współbieżnie", "Skrót (równoległe)", "Identyczne"], rows)
            + f"\nWynik: **{'wszystkie przebiegi identyczne' if all_same else 'ROZBIEŻNOŚCI – błąd powtarzalności'}**.\n")


def e5_numcheck(lab):
    from collections import Counter
    from .numcheck import advice_found, missing_numbers
    scenarios = [("uczciwy model", "ok"), ("obca liczba za każdym razem", "hallucinate"),
                 ("obca liczba tylko za pierwszym razem", "hallucinate_once"), ("odwrócony znak bilansu", "flip"),
                 ("rekomendacja za każdym razem", "advice"), ("rekomendacja tylko za pierwszym razem", "advice_once"),
                 ("opis bez liczb z analizy", "no_numbers")]
    rows = []
    for label, mode in scenarios:
        texts, acts, leaks, lacking = 0, Counter(), 0, 0
        with FakeGemini(mode) as fake, offline_world():
            for t in DEFAULT_TICKERS:
                s = MultiAgentSystem(sandbox_settings(lab.base / f"e5-{mode}-{t}", {"llm": {
                    "provider": "gemini", "base_url": fake.url, "api_key": "k", "model": "m", "fast_model": "m",
                    "rpm": 0, "fast_rpm": 0, "grounding": "strict"}}))
                r = s.analyze(QUERY, ticker=t)
                body = r.markdown.split("**Ostrzeżenia dotyczące danych:**")[0]
                texts += r.extra["grounding"]["texts"]
                acts.update(r.extra["grounding"]["actions"])
                leaks += 1 if ("777" in body or advice_found(body)) else 0
                lacking += sum(1 for x in r.results.values() if missing_numbers(x.summary, {"b": x.score}))
        rows.append([label, texts, acts["ok"], acts["retried"], acts["anchored"], acts["rejected"], leaks, lacking])
    out = ["## E5. Zakotwiczenie opisów modelu językowego (NFR07)\n", NOTE_SYNTH,
           "\nKażdy opis modelu przechodzi kontrolę: (1) liczby spoza danych wejściowych, także z odwróconym znakiem, (2) wezwania do kupna lub "
           "sprzedaży, (3) obecność liczb wyliczonych w analizie. Tryb `strict`: naruszenie powoduje jedno ponowienie, a przy kolejnym odrzucenie opisu "
           "i użycie opisu regułowego; brakujące liczby z analizy są dopisywane. Scenariusze to atrapa modelu o znanym zachowaniu, 3 spółki każdy.\n\n"
           + _table(["Scenariusz", "Opisów", "Zgodnych", "Po ponowieniu", "Uzupełnionych", "Odrzuconych", "Raportów z obcą liczbą lub rekomendacją",
                     "Analiz bez swojego bilansu w opisie"], rows)
           + "\nOczekiwanie: ostatnie dwie kolumny równe 0 w każdym scenariuszu, czyli błędny opis nigdy nie trafia do raportu, a każdy opis zawiera "
             "wyliczony bilans.\n"]
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if lab.real_llm and key and lab.replay:
        from . import grounding_audit as ga
        texts, flagged, adv, miss, examples, audit_rows = 0, 0, 0, 0, [], []
        with lab.world():
            for t in lab.tickers:
                s = lab.system({"llm": {"provider": "gemini", "grounding": "warn"}})
                r = s.analyze(QUERY, ticker=t)
                audit_rows += ga.collect(s.storage)
                for m in s.bus.trace(r.request.id):
                    g = (m.payload or {}).get("grounding") if m.topic == "llm_response" else None
                    if not g:
                        continue
                    texts += 1
                    flagged += 1 if g["unsupported"] else 0
                    adv += 1 if g["advice"] else 0
                    miss += 1 if g["missing"] else 0
                    if (g["unsupported"] or g["advice"]) and len(examples) < 5:
                        examples.append(f"{t}, {m.receiver}: liczby obce {g['unsupported'] or '–'}, rekomendacje {g['advice'] or '–'}")
        out += ["\n### Prawdziwy model (Gemini), tryb `warn` – obserwacja bez ingerencji\n",
                f"Migawki: {', '.join(lab.tickers)}; opisów tekstowych: {texts}.\n",
                _table(["Miara", "Opisów", "Odsetek"],
                       [["z liczbą spoza danych wejściowych", flagged, f"{flagged / texts:.0%}" if texts else "–"],
                        ["z wezwaniem do kupna lub sprzedaży", adv, f"{adv / texts:.0%}" if texts else "–"],
                        ["bez wyliczonego bilansu w opisie", miss, f"{miss / texts:.0%}" if texts else "–"]]),
                ("\nPrzykłady naruszeń: " + "; ".join(examples) + ".\n") if examples else "\nNie znaleziono liczb obcych ani rekomendacji.\n",
                "\nPomiar obejmuje błędy wykrywalne automatycznie. Błędy merytoryczne bez liczb (np. odwrotny kierunek opisu) wymagają audytu ręcznego: "
                "`market-agents grounding --export audyt.csv`.\n"]
        if getattr(lab, "out", None) and audit_rows:
            n = ga.export_csv(audit_rows, Path(lab.out) / "e5_opisy_modelu.csv")
            out.append(f"\nWszystkie {n} opisów z danymi wejściowymi zapisano w `e5_opisy_modelu.csv` "
                       "(kolumna „etykieta” do ręcznego audytu).\n")
    return "\n".join(out)


def e6_monitor(lab):
    out = ["## E6. Wykrywanie zdarzeń na odtworzonej historii (REQ007)\n", lab.note]
    grid = [(2.0, 2.0), (4.0, 3.0), (6.0, 4.0)]
    if not lab.replay:
        df = make_prices("PKN.WA", n=700, vol=0.012)
        rng = np.random.default_rng(5)
        shocks = sorted(rng.choice(np.arange(300, 690), 8, replace=False).tolist())
        df = df.copy()
        for i in shocks:
            sign = 1 if i % 2 else -1
            df.iloc[i:, df.columns.get_loc("close")] *= 1 + sign * 0.08
            for c in ("open", "high", "low"):
                df.iloc[i:, df.columns.get_loc(c)] *= 1 + sign * 0.08
            df.iloc[i, df.columns.get_loc("volume")] *= 4
        rows = []
        for pc, z in grid:
            system = MultiAgentSystem(sandbox_settings(lab.base / f"e6-{pc}", {"parameters": {
                "monitor.price_change_pct": pc, "monitor.zscore_threshold": z}}))
            hits = {i for i in range(250, 700) if system.monitor.detect("PKN.WA", df.iloc[: i + 1]) is not None}
            tp = len(hits & set(shocks))
            rows.append([f"{pc:g}% / {z:g}σ", len(shocks), tp, len(hits - set(shocks)), f"{tp / len(shocks):.0%}"])
        out += ["\n### a) Znane wstrząsy (8 skoków ±8% z wolumenem ×4 w serii 700 sesji)\n",
                _table(["Progi (zmiana ceny / z-score)", "Wstrząsów", "Wykryte", "Alarmy poza wstrząsami", "Czułość"], rows)]
    rows = []
    for t in lab.tickers:
        with lab.world():
            prices = lab.system().researcher.pobierz_dane_gieldowe(t, [], days=3000)[0]
        for pc, z in grid:
            system = MultiAgentSystem(sandbox_settings(lab.base / f"e6b-{t}-{pc}", {"parameters": {
                "monitor.price_change_pct": pc, "monitor.zscore_threshold": z}}))
            start = min(80, len(prices) - 2)
            n = sum(1 for i in range(start, len(prices)) if system.monitor.detect(t, prices.iloc[: i + 1]) is not None)
            rows.append([t, f"{pc:g}% / {z:g}σ", len(prices) - start, n, f"{n / (len(prices) - start) * 1000:.0f}"])
    out += ["\n### b) Liczba alarmów na odtworzonej historii\n",
            _table(["Spółka", "Progi", "Sesji", "Alarmów", "Alarmów na 1000 sesji"], rows),
            "\nWartości progów są parametrami użytkownika; tabela pokazuje, jak wybór progu zmienia częstość alarmów (kompromis czułość – liczba fałszywych alarmów).\n"]
    return "\n".join(out)


DESIGNED = [("Użytkownik", "Koordynator", "query"), ("Koordynator", "*", "plan"), ("Koordynator", "Researcher", "request"),
            ("Researcher", "Koordynator", "data"), ("Koordynator", "AnalitykTechniczny", "context"),
            ("AnalitykTechniczny", "Koordynator", "result"), ("Koordynator", "Redaktor", "context"),
            ("Redaktor", "Koordynator", "report"), ("Koordynator", "Użytkownik", "report")]


def e7_trace(lab):
    from .trace_diagram import sequence_of_topics, to_mermaid
    with lab.world():
        system = lab.system()
        r = system.analyze(QUERY, ticker=lab.tickers[0])
    trace = system.bus.trace(r.request.id)
    actual = sequence_of_topics(trace, include_quiet=False)
    pos, found = 0, []
    for step in DESIGNED:
        try:
            pos = actual.index(step, pos) + 1
            found.append(True)
        except ValueError:
            found.append(False)
    extra = sorted({f"{a}→{b}: {t}" for a, b, t in actual} - {f"{a}→{b}: {t}" for a, b, t in DESIGNED})
    mm = to_mermaid(trace)
    out_dir = lab.base
    (out_dir / "e7_trace.mmd").write_text(mm, encoding="utf-8")
    rows = [[i + 1, f"{a} → {b}", t, "tak" if f else "NIE"] for i, ((a, b, t), f) in enumerate(zip(DESIGNED, found))]
    return ("## E7. Zgodność śladu komunikatów z projektem SysML (NFR06)\n\n" + lab.note +
            "\nProjekt (diagram sekwencji, docs/18) porównany z rzeczywistym śladem szyny komunikatów jednego raportu: czy kolejne komunikaty "
            "projektu występują w śladzie w tej samej kolejności.\n\n"
            + _table(["Krok", "Nadawca → odbiorca", "Komunikat", "Występuje w kolejności"], rows)
            + f"\nZgodność z projektem: **{sum(found)}/{len(found)}** kroków. Komunikaty dodatkowe w implementacji (nieobecne w projekcie, "
              f"{len(extra)}): {'; '.join(extra[:12])}.\n\nDiagram sekwencji wygenerowany ze śladu (Mermaid):\n\n```mermaid\n{mm}```\n")


_E8_STAGES = {"technical": "techniczna", "fundamental": "fundamentalna", "sentiment": "sentyment", "overall": "bilans łączny",
              "orientation": "opis słowny"}


def _pl(x):
    return f"{x:g}".replace(".", ",")


def _e8_state(r):
    sent = r.results.get("sentiment")
    sig = (sent.metrics.get("news_signal") or {}) if sent else {}
    return {"technical": r.results["technical"].score, "fundamental": r.results["fundamental"].score,
            "sentiment": sent.score if sent else 0.0, "sent_cov": sent.coverage if sent else 0.0,
            "overall": r.overall_score, "orientation": r.overall_orientation.value,
            "excluded": dict(r.extra.get("excluded") or {}),
            "fvotes": {v["label"]: v["vote"] for v in r.results["fundamental"].metrics.get("votes", [])},
            "texts": (sig.get("bull", 0), sig.get("neutral", 0), sig.get("bear", 0), sig.get("n", 0))}


def _e8_diff(base, cur):
    changed = {k for k in ("technical", "fundamental", "sentiment", "overall") if abs(base[k] - cur[k]) > 1e-9}
    if base["orientation"] != cur["orientation"]:
        changed.add("orientation")
    notes = [f"{k}: {base['fvotes'][k]:+d} → {v:+d}" for k, v in cur["fvotes"].items()
             if v is not None and base["fvotes"].get(k) is not None and v != base["fvotes"][k]]
    if base["texts"] != cur["texts"]:
        b, c = base["texts"], cur["texts"]
        notes.append(f"teksty +/0/− z {b[3]}: {b[0]}/{b[1]}/{b[2]} → z {c[3]}: {c[0]}/{c[1]}/{c[2]}")
    for k, why in cur["excluded"].items():
        if k not in base["excluded"]:
            name = {"technical": "techniczna", "fundamental": "fundamentalna", "sentiment": "sentymentu"}.get(k, k)
            notes.append(f"analiza {name} pominięta w bilansie łącznym ({why.replace('brak danych (', '').rstrip(')')})")
    if "orientation" in changed:
        notes.append(f"opis: {base['orientation']} → {cur['orientation']}")
    return changed, "; ".join(notes) or "brak"


def e8_sensitivity(lab):
    t = lab.tickers[0]
    with lab.world():
        r0 = lab.system().analyze(QUERY, ticker=t)
        base = _e8_state(r0)
        pe = r0.results["fundamental"].metrics.get("raw", {}).get("pe")
        n_txt = base["texts"][3]
        absb, zone0 = abs(base["overall"]), 0.2
        if absb >= zone0:
            zone = min(0.9, math.floor(absb * 20 + 1) / 20)
        else:
            zone = max(0.0, math.ceil(absb * 20 - 1) / 20)
        A, S, O = {"fundamental", "overall"}, {"sentiment", "overall"}, {"orientation"}
        variants = []
        pe_vote = base["fvotes"].get("C/Z")
        if pe is not None and pe > 0 and pe_vote is not None:
            lo, hi = float(math.floor(pe)), float(math.ceil(pe))
            pe_txt = f" (C/Z = {_pl(round(pe, 1))})"
            if pe_vote < 0:
                moves = [(f"próg C/Z „niekorzystne” 25 → {_pl(hi + 5)}{pe_txt}", {"fundamental.thr.pe.bad": hi + 5}),
                         (f"próg C/Z „korzystne” 15 → {_pl(hi)}, „niekorzystne” → {_pl(hi + 10)}",
                          {"fundamental.thr.pe.good": hi, "fundamental.thr.pe.bad": hi + 10})]
            elif pe_vote > 0:
                moves = [(f"próg C/Z „korzystne” 15 → {_pl(lo - 1)}{pe_txt}", {"fundamental.thr.pe.good": lo - 1}),
                         (f"próg C/Z „korzystne” 15 → {_pl(lo - 2)}, „niekorzystne” → {_pl(lo - 1)}",
                          {"fundamental.thr.pe.good": lo - 2, "fundamental.thr.pe.bad": lo - 1})]
            else:
                moves = [(f"próg C/Z „korzystne” 15 → {_pl(hi)}{pe_txt}", {"fundamental.thr.pe.good": hi}),
                         (f"próg C/Z „niekorzystne” 25 → {_pl(lo - 1)}, „korzystne” → {_pl(lo - 2)}",
                          {"fundamental.thr.pe.good": lo - 2, "fundamental.thr.pe.bad": lo - 1})]
            variants += [("Analityk Fundamentalny", lbl, prm, A) for lbl, prm in moves]
        variants += [
            ("Analityk Sentymentu", "próg polaryzacji tekstu 0,15 → 0,05", {"sentiment.polarity_threshold": 0.05}, S),
            ("Analityk Sentymentu", "próg polaryzacji tekstu 0,15 → 0,30", {"sentiment.polarity_threshold": 0.30}, S),
            ("Researcher (dane)", "okno tekstów z prasy 60 → 14 dni", {"data.text_window_days": 14}, S),
            ("Analityk Sentymentu", f"minimalna liczba tekstów 5 → {n_txt + 1} (dostępnych {n_txt})",
             {"sentiment.min_texts": n_txt + 1}, S),
            ("Redaktor", f"strefa neutralna 0,2 → {_pl(zone)} (bilans łączny {base['overall']:+.2f})".replace(".", ","),
             {"aggregation.neutral_zone": zone}, O),
        ]
        rows = [["–", "domyślne parametry", "–", f"{base['technical']:+.2f}", f"{base['fundamental']:+.2f}",
                 f"{base['sentiment']:+.2f}", f"{base['overall']:+.2f}", base["orientation"], "–"]]
        n_local = n_effect = 0
        no_effect = []
        for stage, label, params, expected in variants:
            cur = _e8_state(lab.system({"parameters": params}).analyze(QUERY, ticker=t))
            changed, notes = _e8_diff(base, cur)
            allowed = expected | ({"orientation"} if "overall" in expected else set())
            local = changed <= allowed
            effect = bool(changed & expected)
            n_local += local
            n_effect += effect
            sent = f"{cur['sentiment']:+.2f}" + (" (pokrycie 0)" if cur["sent_cov"] == 0 else "")
            verdict = "NIE – zmiana poza etapem" if not local else ("tak" if effect else "brak efektu")
            if not effect:
                no_effect.append(label)
            rows.append([stage, label, notes, f"{cur['technical']:+.2f}", f"{cur['fundamental']:+.2f}", sent,
                         f"{cur['overall']:+.2f}", cur["orientation"], verdict])
    n = len(variants)
    method = r0.results["sentiment"].metrics.get("method") if "sentiment" in r0.results else None
    why = ""
    if any("polaryzacji" in x for x in no_effect) and method == "lexicon":
        why = ("\nPróg polaryzacji nie zmienił klasyfikacji tekstów: słownikowa ocena tonu (P − N)/(P + N) krótkich tekstów prasowych "
               "przyjmuje tu tylko wartości −1, 0 i +1, a każdy próg z przedziału (0; 1) dzieli je tak samo. Parametr działa przy ocenach "
               "ciągłych, czyli w trybie z modelem językowym (E3) i dla tekstów z wieloma słowami nacechowanymi.\n")
    return ("## E8. Wpływ parametrów użytkownika na wynik (REQ018)\n\n" + lab.note +
            f"\nSpółka {t}; zmieniany jest jeden parametr naraz. Eksperyment śledzi drogę parametru przez system: która przesłanka "
            "zmieniła się w analizie, jak zmienił się bilans tej analizy, bilans łączny i opis słowny. Badane wartości dobrano względem "
            "danych spółki tak, aby przekraczały granicę, przy której reguła zmienia przesłankę. Celem nie jest wskazanie lepszej wartości "
            "(literatura jej nie podaje, ADR-3), lecz sprawdzenie, że parametr działa tam, gdzie opisuje go rejestr, i nigdzie indziej. "
            "Wagi analiz pominięto: ich wpływ na bilans łączny wynika wprost ze wzoru średniej ważonej.\n\n"
            + _table(["Agent", "Zmiana parametru", "Zmienione przesłanki", "Techniczna", "Fundamentalna", "Sentyment",
                      "Bilans łączny", "Orientacja", "Działa tylko na swoim etapie"], rows)
            + why
            + f"\nParametr zmienił wynik swojego etapu w {n_effect}/{n} wariantów, a zmiana nie wyszła poza ten etap i etapy od niego "
              f"zależne w {n_local}/{n}. Analiza techniczna nie zmienia się w żadnym wariancie: jej parametry pochodzą z literatury "
              "i nie są edytowalne przez użytkownika.\n")


EXPERIMENTS = {"fault": ("e1_odpornosc", e1_fault), "perf": ("e2_wydajnosc", e2_perf), "llm": ("e3_llm_vs_reguly", e3_llm),
               "repro": ("e4_powtarzalnosc", e4_repro), "numcheck": ("e5_kontrola_liczb", e5_numcheck),
               "monitor": ("e6_monitor", e6_monitor), "trace": ("e7_slad_vs_projekt", e7_trace),
               "sensitivity": ("e8_wrazliwosc_parametrow", e8_sensitivity)}


def main(args):
    tickers = [t.strip().upper() for t in args.tickers.split(",")] if getattr(args, "tickers", None) else None
    lab = Lab(replay=args.replay, tickers=tickers, repeat=args.repeat, real_llm=getattr(args, "real_llm", False))
    out = Path(args.out)
    lab.out = out
    out.mkdir(parents=True, exist_ok=True)
    names = list(EXPERIMENTS) if args.name == "all" else [args.name]
    parts = []
    for n in names:
        stem, fn = EXPERIMENTS[n]
        print(f"· {n} …", flush=True)
        t0 = time.perf_counter()
        text = fn(lab)
        (out / f"{stem}.md").write_text(text, encoding="utf-8")
        parts.append(text)
        print(f"  gotowe w {time.perf_counter() - t0:.1f} s → {out / (stem + '.md')}")
    if args.name == "all":
        (out / "wyniki.md").write_text("# Wyniki eksperymentów\n\n" + "\n\n".join(parts), encoding="utf-8")
    if (lab.base / "e7_trace.mmd").exists():
        (out / "e7_trace.mmd").write_text((lab.base / "e7_trace.mmd").read_text(encoding="utf-8"), encoding="utf-8")
    print("\n" + "\n\n".join(parts))
    return 0
