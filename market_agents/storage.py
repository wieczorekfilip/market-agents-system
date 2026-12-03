from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from .bus import Message
from .models import MarketEvent, Report

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id TEXT PRIMARY KEY, request_id TEXT, created_at TEXT, ticker TEXT, company TEXT,
    query TEXT, trigger TEXT, overall_score REAL, overall_orientation TEXT, path TEXT,
    payload TEXT);
CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY, detected_at TEXT, ticker TEXT, kind TEXT, severity TEXT,
    description TEXT, report_id TEXT, payload TEXT);
CREATE TABLE IF NOT EXISTS traces (
    report_id TEXT, seq INTEGER, ts REAL, sender TEXT, receiver TEXT, topic TEXT, payload TEXT, cid TEXT);
CREATE TABLE IF NOT EXISTS monitor_state (
    ticker TEXT PRIMARY KEY, last_alert TEXT, last_bar TEXT);
CREATE INDEX IF NOT EXISTS ix_reports_ticker ON reports(ticker);
CREATE INDEX IF NOT EXISTS ix_events_ticker ON events(ticker);
"""

MAX_PAYLOAD = 2_000_000


class Storage:
    def __init__(self, db_path):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(SCHEMA)
            cols = [r["name"] for r in self._conn.execute("PRAGMA table_info(traces)")]
            if "cid" not in cols:
                self._conn.execute("ALTER TABLE traces ADD COLUMN cid TEXT")
            rcols = [r["name"] for r in self._conn.execute("PRAGMA table_info(reports)")]
            if "overall_signal" in rcols:
                self._conn.execute("ALTER TABLE reports RENAME COLUMN overall_signal TO overall_orientation")

    def save_report(self, r, trace=None):
        d = r.to_dict()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO reports VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (r.id, r.request.id, d["created_at"], r.ticker, r.company_name, r.request.query,
                 r.request.trigger.value, r.overall_score, r.overall_orientation.value, r.path,
                 json.dumps(d, ensure_ascii=False, default=str)))
            for i, m in enumerate(sorted(trace or [], key=lambda x: x.ts)):
                self._conn.execute("INSERT INTO traces VALUES (?,?,?,?,?,?,?,?)",
                                   (r.id, i, m.ts, m.sender, m.receiver, m.topic,
                                    json.dumps(m.payload, ensure_ascii=False, default=str)[:MAX_PAYLOAD],
                                    m.correlation_id))

    def list_reports(self, limit=50, ticker=None):
        q = ("SELECT id, created_at, ticker, company, query, trigger, overall_score, "
             "overall_orientation, path FROM reports")
        args = ()
        if ticker:
            q += " WHERE ticker = ?"
            args = (ticker,)
        q += " ORDER BY created_at DESC LIMIT ?"
        with self._lock:
            return [dict(r) for r in self._conn.execute(q, args + (limit,))]

    def get_report(self, report_id):
        with self._lock:
            row = self._conn.execute("SELECT payload FROM reports WHERE id = ?", (report_id,)).fetchone()
        return json.loads(row["payload"]) if row else None

    def get_trace(self, report_id):
        with self._lock:
            rows = self._conn.execute(
                "SELECT ts, sender, receiver, topic, payload, cid FROM traces WHERE report_id = ? ORDER BY seq",
                (report_id,)).fetchall()
        return [dict(r) for r in rows]

    def save_event(self, ev):
        with self._lock, self._conn:
            self._conn.execute("INSERT OR REPLACE INTO events VALUES (?,?,?,?,?,?,?,?)",
                               (ev.id, ev.detected_at.isoformat(), ev.ticker, ev.kind, ev.severity,
                                ev.description, None, json.dumps(ev.to_dict(), default=str)))

    def link_event_report(self, event_id, report_id):
        with self._lock, self._conn:
            self._conn.execute("UPDATE events SET report_id = ? WHERE id = ?", (report_id, event_id))

    def list_events(self, limit=50):
        with self._lock:
            return [dict(r) for r in self._conn.execute(
                "SELECT id, detected_at, ticker, kind, severity, description, report_id "
                "FROM events ORDER BY detected_at DESC LIMIT ?", (limit,))]

    def save_monitor_state(self, ticker, last_alert, last_bar):
        with self._lock, self._conn:
            self._conn.execute("INSERT OR REPLACE INTO monitor_state VALUES (?,?,?)", (ticker, last_alert, last_bar))

    def load_monitor_state(self):
        with self._lock:
            return {r["ticker"]: {"last_alert": r["last_alert"], "last_bar": r["last_bar"]}
                    for r in self._conn.execute("SELECT ticker, last_alert, last_bar FROM monitor_state")}
