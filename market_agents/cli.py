from __future__ import annotations

import argparse
import json
import sys

from .config import load_settings


def _settings(args):
    s = load_settings(args.config)
    over = {}
    if getattr(args, "no_llm", False):
        over.setdefault("llm", {})["provider"] = "none"
    if getattr(args, "model", None):
        over.setdefault("llm", {})["model"] = args.model
    return s.with_overrides(over) if over else s


def _system_from(settings):
    from .system import MultiAgentSystem
    return MultiAgentSystem(settings)


def _system(args):
    return _system_from(_settings(args))


def cmd_analyze(args):
    system = _system(args)
    def progress(stage, msg):
        print(f"  · [{stage}] {msg}", file=sys.stderr, flush=True)
    report = system.analyze(args.query, ticker=args.ticker or "", horizon=args.horizon or "",
                            progress=progress)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, default=str))
    else:
        print(report.markdown)
        print(f"\nZapisano: {report.path} (oraz .html obok)", file=sys.stderr)
    print(f"Użycie LLM: {system.llm.stats.as_dict()}", file=sys.stderr)
    if args.pdf:
        from . import pdf_export
        rep = {"id": report.id, "title": report.title, "markdown": report.markdown, "path": report.path}
        print(f"PDF: {pdf_export.report_pdf(rep, system.settings.storage['reports_dir'])}", file=sys.stderr)
    return 0


def cmd_monitor(args):
    system = _system(args)
    if args.watchlist:
        from .tickers import normalize_ticker
        wl = [normalize_ticker(t) for t in args.watchlist.split(",") if t.strip()]
        bad = [(t, why) for t in wl for ok, why in [system.universe.check(t)] if not ok]
        if bad:
            for t, why in bad:
                print(f"Pomijam {t}: {why}", file=sys.stderr)
        system.settings.monitor["watchlist"] = [t for t in wl if t not in {b[0] for b in bad}]
    if args.interval:
        system.settings.monitor["interval_s"] = args.interval
    if args.once:
        events = system.monitor.run_cycle()
        print(f"Cykl zakończony, wykryte zdarzenia: {len(events)}")
        return 0
    system.monitor.start()
    print("Monitoring działa – Ctrl+C aby zakończyć.")
    try:
        while system.monitor.running:
            system.monitor._thread.join(1)
    except KeyboardInterrupt:
        system.monitor.stop()
    return 0


def cmd_pdf(args):
    from pathlib import Path
    from . import pdf_export
    s = _settings(args)
    reports_dir = s.storage["reports_dir"]
    try:
        if Path(args.report).is_file():
            out = pdf_export.file_pdf(args.report, reports_dir, force=args.force)
        else:
            from .storage import Storage
            rep = Storage(s.storage["db_path"]).get_report(args.report)
            if not rep:
                print(f"Nie znaleziono raportu '{args.report}' (podaj id raportu albo ścieżkę do .md).",
                      file=sys.stderr)
                return 1
            out = pdf_export.report_pdf(rep, reports_dir, force=args.force)
    except pdf_export.PdfError as exc:
        print(f"Błąd: {exc}", file=sys.stderr)
        return 1
    print(out)
    return 0


def cmd_validate_sentiment(args):
    from . import sentiment_eval as se
    from .lexicon import lexicon_score
    s = _settings(args)
    if args.export:
        from .system import MultiAgentSystem
        system = MultiAgentSystem(s)
        from .tickers import display_name, normalize_ticker
        t = normalize_ticker(args.ticker)
        news, _ = system.researcher.pobierz_dane_prasowe(t, display_name(t), [])
        n = se.export_sample(news, args.export, args.csv)
        print(f"Zapisano {n} tekstów do {args.csv}. Wpisz etykiety w kolumnie label (-1/0/1).")
        return 0
    if not args.llm:
        scorer, name = (lambda rows: [lexicon_score(r["text"]) for r in rows]), "słownik"
    else:
        from .system import MultiAgentSystem
        from .models import AgentContext, AnalysisPlan, AnalysisRequest, TextItem
        system = MultiAgentSystem(s)
        req = AnalysisRequest(query="walidacja")
        ctx = AgentContext(request=req, plan=AnalysisPlan(request_id=req.id, ticker=args.ticker.upper(),
                                                          company_name=args.ticker, steps=[]))

        def scorer(rows):
            items = [TextItem(id=r["id"], source=r.get("source", ""), kind=r.get("kind", "news"),
                              title=r["text"], body="") for r in rows]
            res, used = system.sentiment.classify(items, ctx)
            if not used:
                raise SystemExit("LLM niedostępny – nie można ocenić klasyfikatora LLM")
            return [res[i.id]["sentiment"] for i in items]
        name = f"LLM ({system.llm.name}/{system.llm.fast_model})"
    res = se.evaluate(args.csv, scorer, s.params.get("sentiment.polarity_threshold"))
    print(json.dumps({"klasyfikator": name, **res}, ensure_ascii=False, indent=2, default=str))
    return 0


def cmd_snapshot(args):
    from .models import AgentContext, AnalysisPlan, AnalysisRequest
    from .tickers import display_name, normalize_ticker
    s = _settings(args).with_overrides({"data": {"record_dir": args.dir, "replay_dir": ""}})
    system = _system_from(s)
    for raw in [t for t in args.tickers.split(",") if t.strip()]:
        t = normalize_ticker(raw.strip())
        ok, why = system.universe.check(t)
        if not ok:
            print(f"Pomijam {t}: {why}", file=sys.stderr)
            continue
        req = AnalysisRequest(query="migawka", ticker=t)
        plan = AnalysisPlan(request_id=req.id, ticker=t, company_name=display_name(t),
                            steps=["technical", "fundamental", "sentiment"])
        try:
            bundle = system.researcher.run(AgentContext(request=req, plan=plan))
        except Exception as exc:
            print(f"{t}: błąd – {exc}", file=sys.stderr)
            continue
        print(f"{t}: zapisano migawkę ({len(bundle.prices)} sesji, {len(bundle.news)} wiadomości) w {args.dir}")
    return 0


def cmd_trace(args):
    from .storage import Storage
    from .trace_diagram import to_mermaid
    s = _settings(args)
    rows = Storage(s.storage["db_path"]).get_trace(args.report)
    if not rows:
        print(f"Brak śladu dla raportu '{args.report}'.", file=sys.stderr)
        return 1
    text = to_mermaid(rows, include_quiet=args.all)
    if args.out:
        from pathlib import Path
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Zapisano: {args.out}", file=sys.stderr)
    else:
        print(text)
    return 0


def cmd_grounding(args):
    from . import grounding_audit as ga
    from .storage import Storage
    s = _settings(args)
    rows = ga.collect(Storage(s.storage["db_path"]), args.limit)
    if not rows:
        print("Brak opisów modelu w zapisanych raportach (raporty trybu regułowego ich nie mają).", file=sys.stderr)
        return 1
    print(ga.to_markdown(ga.summarize(rows), rows))
    if args.export:
        print(f"Wyeksportowano {ga.export_csv(rows, args.export)} opisów do {args.export} (kolumna „etykieta” do ręcznego audytu).",
              file=sys.stderr)
    return 0


def cmd_experiment(args):
    from . import experiments as ex
    return ex.main(args)


def cmd_sectors(args):
    from .gpw import SECTORS, GpwUniverse
    s = _settings(args)
    if not args.key:
        for k, v in SECTORS.items():
            print(f"{k:16s} {v['label']}")
        print("\nSkład sektora: market-agents sectors <klucz>")
        return 0
    if args.key not in SECTORS:
        print(f"Nieznany sektor „{args.key}”. Dostępne: {', '.join(SECTORS)}", file=sys.stderr)
        return 1
    p = s.params
    for x in GpwUniverse(s).sector_members(args.key, bool(p.get("sector.include_newconnect")),
                                           float(p.get("sector.min_market_cap_pln")), 50):
        print(f"{x.symbol:10s} {x.segment:5s} {(x.market_cap or 0) / 1e9:8.2f} mld  {x.name}")
    return 0


def cmd_serve(args):
    import uvicorn
    from .api import create_app
    s = _settings(args)
    app = create_app(s)
    host = args.host or s.api["host"]
    if host not in ("127.0.0.1", "localhost", "::1") and not s.api.get("key"):
        print("UWAGA: API nasłuchuje poza localhost bez klucza (api.key / MA_API__KEY) – każdy w sieci może uruchamiać "
              "analizy i zmieniać parametry.", file=sys.stderr)
    uvicorn.run(app, host=host, port=args.port or int(s.api["port"]))
    return 0


def cmd_check_llm(args):
    from .llm import build_llm
    s = _settings(args)
    cfg = dict(s.llm, fallback_to_rules=True)
    llm = build_llm(cfg)
    info = llm.health()
    print(json.dumps(info, ensure_ascii=False, indent=2))
    if getattr(args, "list_models", False) and hasattr(llm, "list_models"):
        print("\nDostępne modele (generateContent):")
        print("\n".join("  " + m for m in llm.list_models()))
        return 0
    if not llm.available:
        print("\nGemini niedostępny. Ustaw klucz z https://aistudio.google.com/apikey:\n"
              "  PowerShell: $env:GEMINI_API_KEY=\"twoj_klucz\"\n"
              "  bash:       export GEMINI_API_KEY=twoj_klucz")
        return 1
    print("\nTest odpowiedzi modelu…")
    print(llm.chat("Odpowiedz jednym zdaniem: czym jest średnia krocząca?"))
    print(json.dumps(llm.stats.as_dict()))
    return 0


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="market-agents", description="Wieloagentowa analiza spółek giełdowych")
    p.add_argument("--config", help="ścieżka do config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--no-llm", action="store_true", help="bez modelu językowego (tylko reguły)")
        sp.add_argument("--model", help="nadpisz model LLM, np. gemini-3.5-flash-lite")

    a = sub.add_parser("analyze", help="analiza spółki na żądanie")
    a.add_argument("query")
    a.add_argument("--ticker")
    a.add_argument("--horizon", choices=["krótki", "średni", "długi"])
    a.add_argument("--json", action="store_true")
    a.add_argument("--pdf", action="store_true", help="zapisz też raport jako PDF")
    common(a)
    a.set_defaults(func=cmd_analyze)

    m = sub.add_parser("monitor", help="autonomiczny monitoring rynku")
    m.add_argument("--once", action="store_true")
    m.add_argument("--watchlist", help="spółki z GPW, np. PKN.WA,CDR.WA,KGH")
    m.add_argument("--interval", type=int)
    common(m)
    m.set_defaults(func=cmd_monitor)

    s = sub.add_parser("serve", help="API + panel WWW")
    s.add_argument("--host")
    s.add_argument("--port", type=int)
    common(s)
    s.set_defaults(func=cmd_serve)

    se = sub.add_parser("sectors", help="sektory GPW do raportów sektorowych (i ich skład)")
    se.add_argument("key", nargs="?")
    se.set_defaults(func=cmd_sectors)

    pd_ = sub.add_parser("pdf", help="eksport raportu do PDF (id raportu lub ścieżka do .md)")
    pd_.add_argument("report")
    pd_.add_argument("--force", action="store_true", help="wygeneruj ponownie, nawet gdy PDF już istnieje")
    pd_.set_defaults(func=cmd_pdf)

    sn = sub.add_parser("snapshot", help="zapisz migawki danych spółek (tryb powtarzalny, docs/24)")
    sn.add_argument("tickers", help="spółki z GPW po przecinku, np. PKN.WA,CDR.WA")
    sn.add_argument("--dir", default="./data/snapshots", help="katalog migawek")
    common(sn)
    sn.set_defaults(func=cmd_snapshot)

    tr = sub.add_parser("trace", help="ślad komunikatów raportu jako diagram sekwencji Mermaid")
    tr.add_argument("report", help="identyfikator raportu")
    tr.add_argument("--all", action="store_true", help="razem z potwierdzeniami startu (ack) i heartbeat")
    tr.add_argument("--out", help="zapisz do pliku .mmd")
    tr.set_defaults(func=cmd_trace)

    gr = sub.add_parser("grounding", help="audyt zakotwiczenia opisów modelu językowego na zapisanych raportach")
    gr.add_argument("--limit", type=int, default=200, help="liczba ostatnich raportów (domyślnie 200)")
    gr.add_argument("--export", help="zapisz opisy do CSV do ręcznego audytu (kolumna etykieta)")
    gr.set_defaults(func=cmd_grounding)

    ex = sub.add_parser("experiment", help="eksperymenty na systemie: odporność, wydajność, powtarzalność… (docs/23)")
    ex.add_argument("name", choices=["fault", "perf", "llm", "repro", "numcheck", "monitor", "trace", "sensitivity", "all"])
    ex.add_argument("--replay", help="katalog migawek (domyślnie: dane syntetyczne – tylko do pomiarów systemu)")
    ex.add_argument("--tickers", help="spółki z migawek, np. PKN.WA,CDR.WA (domyślnie: wszystkie w katalogu)")
    ex.add_argument("--repeat", type=int, default=3, help="liczba powtórzeń pomiaru czasu")
    ex.add_argument("--out", default="./reports/experiments", help="katalog wyników (Markdown)")
    ex.add_argument("--real-llm", action="store_true", help="E3: użyj prawdziwego Gemini (klucz z GEMINI_API_KEY; zużywa limit darmowego API)")
    ex.set_defaults(func=cmd_experiment)

    vs = sub.add_parser("validate-sentiment", help="walidacja sentymentu na ręcznie oznaczonym CSV")
    vs.add_argument("csv", help="plik CSV z próbką (średniki; kolumny id;source;kind;text;label;label2)")
    vs.add_argument("--export", type=int, metavar="N", help="zapisz N losowych tekstów do CSV do oznaczenia")
    vs.add_argument("--ticker", default="PKN.WA", help="spółka, z której pochodzą teksty (dla --export)")
    vs.add_argument("--llm", action="store_true", help="oceń klasyfikator LLM zamiast słownika")
    vs.add_argument("--no-llm", action="store_true", help=argparse.SUPPRESS)
    vs.set_defaults(func=cmd_validate_sentiment)

    c = sub.add_parser("check-llm", help="diagnostyka połączenia z LLM")
    common(c)
    c.add_argument("--list-models", action="store_true", help="wypisz modele dostępne dla klucza")
    c.set_defaults(func=cmd_check_llm)

    args = p.parse_args(argv)
    try:
        return args.func(args)
    except ValueError as exc:
        print(f"Błąd: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
