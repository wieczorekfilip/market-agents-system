from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone

from .. import indicators as ind
from ..models import AnalysisRequest, MarketEvent, Trigger
from ..tickers import display_name
from .base import Agent


class MonitorAgent(Agent):
    name = "Monitoring"
    role = "Autonomiczny nadzór nad rynkiem"

    def __init__(self, settings, llm, bus, researcher, coordinator, notifier, storage=None):
        super().__init__(settings, llm, bus)
        self.researcher = researcher
        self.coordinator = coordinator
        self.notifier = notifier
        self.storage = storage
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_alert: dict[str, datetime] = {}
        self._alerted_bar: dict[str, object] = {}
        self.last_cycle: datetime | None = None
        self.cycles = 0
        self._restore_state()

    def _restore_state(self):
        if not self.storage:
            return
        try:
            for t, st in self.storage.load_monitor_state().items():
                self._last_alert[t] = datetime.fromisoformat(st["last_alert"])
                self._alerted_bar[t] = st["last_bar"]
        except Exception:
            self.log.warning("Nie udało się wczytać stanu monitora", exc_info=True)

    def _persist_state(self, ticker):
        if self.storage:
            self.storage.save_monitor_state(ticker, self._last_alert[ticker].isoformat(),
                                            str(self._alerted_bar.get(ticker)))

    @property
    def cfg(self):
        return self.settings.monitor

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="MonitorAgent", daemon=True)
        self._thread.start()
        self.log.info("Monitoring uruchomiony: %s co %ss", self.cfg["watchlist"], self.cfg["interval_s"])

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    @property
    def running(self):
        return bool(self._thread and self._thread.is_alive())

    def _loop(self):
        while not self._stop.is_set():
            try:
                self.run_cycle()
            except Exception:
                self.log.exception("Błąd cyklu monitoringu")
            self._stop.wait(int(self.cfg["interval_s"]))

    def run_cycle(self):
        events = []
        for ticker in self.cfg["watchlist"]:
            try:
                df, _ = self.researcher.pobierz_dane_gieldowe(ticker, [], days=self._history_days())
            except Exception as exc:
                self.log.warning("Monitoring %s: brak danych (%s)", ticker, exc)
                continue
            ev = self.detect(ticker, df)
            bar = df.index[-1] if df is not None and len(df) else None
            if ev and self._not_in_cooldown(ticker) and str(self._alerted_bar.get(ticker)) != str(bar):
                events.append(ev)
                self._last_alert[ticker] = datetime.now(timezone.utc)
                self._alerted_bar[ticker] = bar
                self._persist_state(ticker)
                self.on_event(ev)
        self.last_cycle = datetime.now(timezone.utc)
        self.cycles += 1
        self.send("Koordynator", "heartbeat", {"cycle": self.cycles, "events": len(events)})
        return events

    def _history_days(self):
        p = self.params
        sessions = int(p.get("monitor.window")) + 5
        return int(sessions * 1.6) + 10

    def detect(self, ticker, df):
        p = self.params
        zw = vw = int(p.get("monitor.window"))
        if df is None or len(df) < max(25, vw + 2):
            return None
        c, v = df["close"], df["volume"]
        change = float(c.iloc[-1] / c.iloc[-2] - 1) * 100
        z = ind.daily_return_zscore(c, zw)
        vol_avg = float(v.iloc[-vw - 1:-1].mean())
        vol_ratio = float(v.iloc[-1] / vol_avg) if vol_avg > 0 else 1.0
        gap = float(df["open"].iloc[-1] / c.iloc[-2] - 1) * 100

        thr_p = float(p.get("monitor.price_change_pct"))
        thr_z = float(p.get("monitor.zscore_threshold"))
        thr_v = float(p.get("monitor.volume_ratio"))
        price_hit = abs(change) >= thr_p or abs(z) >= thr_z
        vol_hit = vol_ratio >= thr_v
        if not (price_hit or vol_hit):
            return None

        if price_hit:
            kind = "price_jump" if change > 0 else "price_drop"
        else:
            kind = "volume_spike"
        if abs(gap) >= thr_p and price_hit:
            kind = "gap"
        points = (abs(change) >= thr_p) + (abs(z) >= thr_z) + vol_hit + (abs(change) >= 2 * thr_p)
        severity = "high" if points >= 3 else "medium" if points == 2 else "low"
        name = display_name(ticker)
        desc = (f"{name} ({ticker}): zmiana ceny {change:+.2f}% (z-score {z:+.1f}), "
                f"wolumen {vol_ratio:.1f}× średniej {vw} sesji"
                + (f", luka na otwarciu {gap:+.1f}%" if kind == "gap" else "")
                + f" – sesja {df.index[-1]:%Y-%m-%d}.")
        return MarketEvent(ticker=ticker, kind=kind, description=desc, severity=severity,
                           price_change_pct=round(change, 2), zscore=round(z, 2),
                           volume_ratio=round(vol_ratio, 2))

    def _not_in_cooldown(self, ticker):
        last = self._last_alert.get(ticker)
        if not last:
            return True
        return datetime.now(timezone.utc) - last > timedelta(minutes=int(self.params.get("monitor.cooldown_min")))

    def on_event(self, ev):
        req = None
        if self.cfg.get("auto_analyze", True):
            req = AnalysisRequest(
                query=f"Wyjaśnij gwałtowny ruch na {display_name(ev.ticker)} i oceń jego znaczenie.",
                ticker=ev.ticker, trigger=Trigger.MONITOR, event=ev, horizon="krótki")
        self.send("Koordynator", "event", ev.to_dict(), req.id if req else ev.id)
        if self.storage:
            self.storage.save_event(ev)
        self.notifier.notify(f"Zdarzenie rynkowe: {ev.ticker}", ev.description,
                             level=ev.severity, data=ev.to_dict())
        if req is not None:
            try:
                report = self.coordinator.handle(req)
                if self.storage:
                    self.storage.link_event_report(ev.id, report.id)
                self.notifier.notify(
                    f"Raport po zdarzeniu: {ev.ticker}",
                    f"Bilans przesłanek: {report.overall_score:+.2f} ({report.overall_orientation.value}). "
                    f"Raport: {report.path}", level=ev.severity,
                    data={"report_id": report.id, "event_id": ev.id})
            except Exception as exc:
                self.log.exception("Analiza po zdarzeniu nie powiodła się")
                self.notifier.notify(f"Błąd analizy {ev.ticker}", str(exc), level="low")
