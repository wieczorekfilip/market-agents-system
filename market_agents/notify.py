from __future__ import annotations

import json
import logging
import sys
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import requests

log = logging.getLogger("notify")
ICON = {"high": "🔴", "medium": "🟠", "low": "🟡", "info": "🔵"}

CHANNELS = {
    "console": ("Konsola serwera", "wiersz z ikoną istotności w oknie, w którym działa serwer"),
    "webhook": ("Webhook", "żądanie HTTP POST na Discord, Slack albo ntfy.sh – np. powiadomienie na telefonie"),
}
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def check_webhook_url(url):
    url = (url or "").strip()
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError("Adres webhooka musi być pełnym adresem https://…")
    if parts.scheme == "http" and parts.hostname not in _LOCAL_HOSTS:
        raise ValueError("Adres webhooka musi używać https:// (http:// tylko dla localhost).")
    return url


def _safe_error(exc):
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return f"HTTP {exc.response.status_code}"
    if isinstance(exc, requests.RequestException):
        return type(exc).__name__
    return f"{type(exc).__name__}: {exc}"[:160]


class Notifier:
    def __init__(self, cfg, settings_path=None):
        self.cfg = dict(cfg)
        self.settings_path = Path(settings_path) if settings_path else None
        channels = self.cfg.get("channels")
        if channels is None:
            channels = ["console"]
        if isinstance(channels, str):
            channels = [c.strip() for c in channels.split(",") if c.strip()]
        unknown = [c for c in channels if c not in CHANNELS]
        if unknown:
            log.warning("Nieznane metody powiadomień w konfiguracji (pominięte): %s", ", ".join(unknown))
        self.channels = {c for c in channels if c in CHANNELS}
        self.webhook_url = str(self.cfg.get("webhook_url") or "")
        self.recent: deque[dict] = deque(maxlen=200)
        self._lock = threading.Lock()
        self._load()

    def _load(self):
        if not self.settings_path or not self.settings_path.is_file():
            return
        try:
            saved = json.loads(self.settings_path.read_text(encoding="utf-8"))
            self.channels = {c for c in saved["channels"] if c in CHANNELS}
            self.webhook_url = str(saved.get("webhook_url") or "")
        except (OSError, ValueError, KeyError, TypeError):
            log.warning("Nie udało się wczytać ustawień powiadomień z %s – używam config.yaml", self.settings_path)

    def configure(self, channels, webhook_url=None):
        unknown = [c for c in channels if c not in CHANNELS]
        if unknown:
            raise ValueError("Nieznana metoda powiadomienia: " + ", ".join(unknown))
        url = self.webhook_url if webhook_url is None else webhook_url.strip()
        if url:
            url = check_webhook_url(url)
        if "webhook" in channels and not url:
            raise ValueError("Metoda „Webhook” wymaga podania adresu.")
        with self._lock:
            self.channels, self.webhook_url = set(channels), url
            if self.settings_path:
                self.settings_path.parent.mkdir(parents=True, exist_ok=True)
                self.settings_path.write_text(
                    json.dumps({"channels": sorted(self.channels), "webhook_url": url}, ensure_ascii=False, indent=2),
                    encoding="utf-8")

    def describe(self):
        host = urlsplit(self.webhook_url).hostname if self.webhook_url else None
        return {"available": [{"id": k, "label": v[0], "description": v[1]} for k, v in CHANNELS.items()],
                "channels": [c for c in CHANNELS if c in self.channels],
                "webhook_configured": bool(self.webhook_url), "webhook_host": host}

    def notify(self, title, body, level="info", data=None):
        item = {"ts": datetime.now(timezone.utc).isoformat(), "level": level, "title": title,
                "body": body, "data": data or {}}
        with self._lock:
            self.recent.appendleft(item)
            channels = [c for c in CHANNELS if c in self.channels]
        delivery = {}
        for ch in channels:
            try:
                getattr(self, f"_{ch}")(item)
                delivery[ch] = "ok"
            except Exception as exc:
                delivery[ch] = "błąd: " + _safe_error(exc)
                log.warning("Kanał powiadomień %s: %s", ch, _safe_error(exc))
        item["delivery"] = delivery
        return item

    def _console(self, item):
        line = f"{ICON.get(item['level'], '•')} [{item['ts'][11:19]}] {item['title']} – {item['body']}"
        try:
            print(line, flush=True)
        except UnicodeEncodeError:
            enc = getattr(sys.stdout, "encoding", None) or "ascii"
            print(line.encode(enc, errors="replace").decode(enc), flush=True)

    def _webhook(self, item):
        url = self.webhook_url
        if not url:
            raise RuntimeError("nie ustawiono adresu webhooka")
        text = f"{ICON.get(item['level'], '')} {item['title']}\n{item['body']}"
        if "ntfy" in url:
            response = requests.post(url, data=text.encode(), headers={"Title": item["title"].encode("utf-8")},
                                     timeout=10)
        else:
            response = requests.post(url, json={"content": text, "text": text}, timeout=10)
        response.raise_for_status()
