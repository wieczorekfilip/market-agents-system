from __future__ import annotations

import hmac
import logging
import threading
from contextlib import asynccontextmanager
from typing import Any
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import indicators as ind
from . import params as P
from .config import Settings, load_settings
from .report_style import REPORT_CSS, render_body
from .system import MultiAgentSystem

WEB_DIR = Path(__file__).parent / "web"
log = logging.getLogger("api")


class AnalyzeIn(BaseModel):
    query: str = Field(..., min_length=2, examples=["Jakie są przesłanki za i przeciw Orlenowi w długim terminie?"])
    ticker: str = ""
    horizon: str = Field("", pattern="^(|krótki|średni|długi)$")


class ParametersIn(BaseModel):
    values: dict[str, Any] = Field(default_factory=dict, description="klucz parametru → nowa wartość")


class ParametersResetIn(BaseModel):
    keys: list[str] | None = Field(None, description="klucze do przywrócenia; brak = wszystkie edytowalne")


class NotificationSettingsIn(BaseModel):
    channels: list[str]
    webhook_url: str | None = Field(None, max_length=500)


class MonitorIn(BaseModel):
    watchlist: list[str] | None = None
    interval_s: int | None = Field(None, ge=30)


def create_app(settings=None, system=None):
    system = system or MultiAgentSystem(settings or load_settings())
    reports_dir = Path(system.settings.storage["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    pool = ThreadPoolExecutor(max_workers=2)
    jobs = {}
    lock = threading.Lock()

    def _gpw_ticker(raw):
        from .tickers import normalize_ticker, resolve_company
        t = (raw or "").strip()
        if " " in t or ("." not in t and len(t) > 5):
            t = resolve_company(t)[0] or t
        t = normalize_ticker(t)
        ok, why = system.universe.check(t)
        if not ok:
            raise HTTPException(422, why)
        return t

    def _store_job(job_id, job, keep=200):
        jobs[job_id] = job
        while len(jobs) > keep:
            jobs.pop(next(iter(jobs)))

    @asynccontextmanager
    async def lifespan(_app):
        if system.settings.monitor.get("enabled"):
            system.monitor.start()
        yield
        system.monitor.stop()
        pool.shutdown(wait=False)

    app = FastAPI(title="Market Agents API", version="1.1.0", lifespan=lifespan,
                  description="Wieloagentowy system analizy spółek giełdowych")
    app.state.system = system

    api_key = str(system.settings.api.get("key") or "")
    if not api_key:
        log.debug("API bez klucza (api.key) – dostępne tylko tam, gdzie dociera port serwera.")

    @app.middleware("http")
    async def require_api_key(request, call_next):
        if api_key and request.url.path.startswith("/api/"):
            if not hmac.compare_digest(request.headers.get("x-api-key", "").encode(), api_key.encode()):
                return JSONResponse({"detail": "Brak lub błędny klucz API (nagłówek X-API-Key)."}, status_code=401)
        return await call_next(request)
    app.mount("/files", StaticFiles(directory=str(reports_dir)), name="files")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/plotly.min.js", include_in_schema=False)
    def plotly_js():
        from plotly.offline import get_plotlyjs
        return Response(get_plotlyjs(), media_type="application/javascript",
                        headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/report.css", include_in_schema=False)
    def report_css():
        return Response(REPORT_CSS, media_type="text/css")

    @app.get("/api/status")
    def status():
        return system.status()

    params_path = system.settings.storage.get("parameters_path", "./data/parameters.json")

    @app.get("/api/parameters")
    def parameters():
        return system.settings.params.payload()

    @app.put("/api/parameters")
    def set_parameters(body: ParametersIn):
        errors, clean = {}, {}
        for key, val in body.values.items():
            prm = P.REGISTRY.get(key)
            if prm is None:
                errors[key] = "nieznany parametr"
            elif not prm.editable:
                errors[key] = "wartość pochodzi z literatury – zmiana możliwa tylko w config.yaml (tryb badawczy)"
            else:
                try:
                    clean[key] = prm.coerce(val)
                except ValueError as exc:
                    errors[key] = str(exc)
        if errors:
            raise HTTPException(422, {"errors": errors})
        saved = P.load_saved(params_path)
        saved.update(clean)
        raw = system.settings.raw.setdefault("parameters", {})
        raw.update(clean)
        P.save_saved(params_path, saved)
        return system.settings.params.payload()

    @app.post("/api/parameters/reset")
    def reset_parameters(body: ParametersResetIn | None = None):
        keys = [k for k in (body.keys if body and body.keys else list(P.REGISTRY)) if k in P.REGISTRY
                and P.REGISTRY[k].editable]
        saved = P.load_saved(params_path)
        raw = system.settings.raw.setdefault("parameters", {})
        for k in keys:
            saved.pop(k, None)
            raw[k] = P.REGISTRY[k].default
        P.save_saved(params_path, saved)
        return system.settings.params.payload()

    @app.post("/api/analyze", status_code=202)
    def analyze(body: AnalyzeIn):
        job_id = uuid.uuid4().hex[:10]
        job = {"id": job_id, "status": "queued", "query": body.query, "progress": [],
               "report_id": None, "error": None,
               "created_at": datetime.now(timezone.utc).isoformat()}
        with lock:
            _store_job(job_id, job)

        def progress(stage, msg):
            with lock:
                job["status"] = "running"
                job["progress"].append({"stage": stage, "msg": msg,
                                        "ts": datetime.now(timezone.utc).isoformat()})

        def work():
            try:
                rep = system.analyze(body.query, ticker=body.ticker, horizon=body.horizon,
                                     progress=progress)
                with lock:
                    job["status"], job["report_id"] = "done", rep.id
            except Exception as exc:
                with lock:
                    job["status"], job["error"] = "error", str(exc)

        pool.submit(work)
        return job

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id):
        with lock:
            if job_id not in jobs:
                raise HTTPException(404, "Nie ma takiego zadania")
            return dict(jobs[job_id])

    @app.get("/api/reports")
    def reports(limit: int = 30, ticker=None):
        return system.storage.list_reports(limit, ticker)

    @app.get("/api/reports/{report_id}")
    def report(report_id):
        r = system.storage.get_report(report_id)
        if not r:
            raise HTTPException(404, "Nie ma takiego raportu")
        html = render_body(r["markdown"])
        r["html"] = html.replace('src="charts/', 'src="/files/charts/')
        return r

    @app.get("/api/reports/{report_id}/pdf")
    def report_pdf(report_id, force: bool = False):
        from . import pdf_export
        r = system.storage.get_report(report_id)
        if not r:
            raise HTTPException(404, "Nie ma takiego raportu")
        try:
            path = pdf_export.report_pdf(r, system.settings.storage["reports_dir"], force=force)
        except pdf_export.PdfError as exc:
            raise HTTPException(503, str(exc))
        return FileResponse(path, media_type="application/pdf", filename=Path(path).name)

    @app.get("/api/reports/{report_id}/trace")
    def trace(report_id):
        return system.storage.get_trace(report_id)

    @app.get("/api/reports/{report_id}/trace.mmd", response_class=PlainTextResponse)
    def trace_mermaid(report_id, all: bool = False):
        from .trace_diagram import to_mermaid
        rows = system.storage.get_trace(report_id)
        if not rows:
            raise HTTPException(404, "Brak śladu dla tego raportu")
        return to_mermaid(rows, include_quiet=all)

    @app.get("/api/tickers")
    def tickers():
        from .tickers import COMPANIES
        listed = system.universe.listed()
        builtin = {sym: name for sym, name in COMPANIES.values()}
        merged = dict(builtin)
        for x in listed:
            merged.setdefault(x.symbol, x.name)
        rows = [{"symbol": s, "name": n, "popular": s in builtin} for s, n in merged.items()]
        rows.sort(key=lambda r: (not r["popular"], r["name"].lower()))
        return {"count": len(rows), "from_gpw_list": bool(listed), "items": rows}

    @app.get("/api/sectors")
    def sectors():
        from .gpw import SECTORS
        return [{"key": k, "label": v["label"], "industries": v["industries"] or [v["sector"]]}
                for k, v in SECTORS.items()]

    @app.get("/api/prices/{ticker}")
    def prices(ticker, days: int = 250):
        warnings = []
        ticker = _gpw_ticker(ticker)
        try:
            df, src = system.researcher.pobierz_dane_gieldowe(ticker.upper(), warnings, days=int(max(days, 260) * 1.6) + 330)
        except Exception as exc:
            raise HTTPException(502, f"Brak notowań dla '{ticker.upper()}': {exc}")
        prm = system.settings.params
        windows = {"sma_trend": int(prm.get("technical.sma_trend.window")),
                   "ma_short": int(prm.get("technical.ma_cross.short")),
                   "ma_long": int(prm.get("technical.ma_cross.long"))}
        e = df.copy()
        for key, w in windows.items():
            e[key] = ind.sma(e["close"], w)
        e = e.iloc[-days:]
        cols = ["open", "high", "low", "close", "volume", *windows]
        out = e[cols].round(4).astype(object).where(e[cols].notna(), None)
        return {"ticker": ticker.upper(), "source": src, "warnings": warnings, "windows": windows,
                "dates": [d.strftime("%Y-%m-%d") for d in e.index],
                "series": {c: out[c].tolist() for c in cols}}

    @app.get("/api/events")
    def events(limit: int = 50):
        return system.storage.list_events(limit)

    @app.get("/api/notifications")
    def notifications(limit: int = 50):
        return list(system.notifier.recent)[:limit]

    @app.get("/api/notifications/settings")
    def notification_settings():
        return system.notifier.describe()

    @app.put("/api/notifications/settings")
    def set_notification_settings(body: NotificationSettingsIn):
        try:
            system.notifier.configure(body.channels, body.webhook_url)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return system.notifier.describe()

    @app.post("/api/notifications/test")
    def test_notification():
        item = system.notifier.notify("Test powiadomień", "To jest próbne powiadomienie z panelu monitoringu.")
        return {"delivery": item["delivery"]}

    @app.post("/api/monitor/start")
    def monitor_start(body: MonitorIn | None = None):
        if body and body.watchlist:
            system.settings.monitor["watchlist"] = [_gpw_ticker(t) for t in body.watchlist]
        if body and body.interval_s:
            system.settings.monitor["interval_s"] = body.interval_s
        system.monitor.start()
        return system.status()["monitor"]

    @app.post("/api/monitor/stop")
    def monitor_stop():
        system.monitor.stop()
        return system.status()["monitor"]

    @app.post("/api/monitor/cycle")
    def monitor_cycle():
        evs = pool.submit(system.monitor.run_cycle).result()
        return [e.to_dict() for e in evs]

    return app


def app_factory():
    return create_app()
