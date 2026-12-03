from __future__ import annotations

import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


class FakeGemini:
    def __init__(self, mode="ok", delay_s=0.0):
        self.mode = mode
        self.delay_s = delay_s
        self.calls: list[dict] = []
        self._n = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body):
                raw = (body if isinstance(body, str) else json.dumps(body)).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                self._send(200, {"name": self.path.rsplit("/", 1)[-1]})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length) or b"{}")
                code, body = outer._respond(payload)
                self._send(code, body)

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_port}/v1beta"

    @staticmethod
    def _wrap(text):
        return {"candidates": [{"content": {"parts": [{"text": text}]}}],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 40}}

    def _respond(self, payload):
        prompt = "".join(p.get("text", "") for c in payload.get("contents", []) for p in c.get("parts", []))
        system = "".join(p.get("text", "") for p in (payload.get("systemInstruction") or {}).get("parts", []))
        is_json = (payload.get("generationConfig") or {}).get("responseMimeType") == "application/json"
        self.calls.append({"prompt": prompt, "system": system, "json": is_json})
        self._n += 1
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.mode == "down":
            return 503, {"error": {"message": "unavailable"}}
        if self.mode == "daily_limit":
            return 429, {"error": {"message": "quota exceeded PerDay"}}
        if self.mode == "rate_limit_once" and self._n == 1:
            return 429, {"error": {"message": "rate", "details": [{"retryDelay": "0s"}]}}
        if is_json:
            if self.mode == "bad_json":
                return 200, self._wrap("to nie jest JSON")
            if "Zaplanuj analizę" in prompt:
                return 200, self._wrap(json.dumps({"ticker": "CDR.WA", "company": "CD Projekt",
                                                   "analyses": ["technical", "fundamental", "sentiment"],
                                                   "horizon": "średni", "focus": "przegląd przesłanek"}))
            if "<<<DANE" in prompt:
                block = prompt.split("<<<DANE", 1)[1].split("DANE>>>", 1)[0]
                rows = []
                for it in json.loads(block.strip()):
                    t = it["tekst"].lower()
                    s = 0.7 if re.search(r"wzrost|rekord|solidn|rosn", t) else -0.7 if re.search(r"spadek|strat|ryzyk", t) else 0.0
                    rows.append({"id": it["id"], "sentiment": s, "manipulation": 0.9 if "pewny zysk" in t else 0.0,
                                 "reason": ""})
                return 200, self._wrap(json.dumps({"items": rows}))
            return 200, self._wrap("{}")
        retry = "poprzedni opis naruszył zasady" in prompt
        values = []
        for m in re.finditer(r"[Bb]ilans[^0-9+\-−\n]{0,40}([+\-−]?\d+[.,]\d+)", prompt):
            if m.group(1) not in values:
                values.append(m.group(1))
        if self.mode == "no_numbers":
            return 200, self._wrap("Przesłanki są mieszane; opis oparty na przekazanych danych.")
        if self.mode == "flip" and values:
            v = values[0]
            values[0] = v[1:] if v[0] in "-−" else "-" + v.lstrip("+")
        text = "Przesłanki są mieszane; opis oparty na przekazanych danych." + (
            " Bilans " + ", ".join(values[:4]) + "." if values else "")
        if self.mode == "hallucinate" or (self.mode == "hallucinate_once" and not retry):
            text += " Model twierdzi też, że wskaźnik wynosi 777,77."
        if self.mode == "advice" or (self.mode == "advice_once" and not retry):
            text += " Warto kupić akcje tej spółki."
        return 200, self._wrap(text)
