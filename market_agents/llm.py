from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import requests

log = logging.getLogger(__name__)


class LLMUnavailable(RuntimeError):
    pass


@dataclass
class LLMStats:
    calls: int = 0
    failures: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, prompt, completion, seconds, ok=True):
        with self._lock:
            self.calls += 1
            self.failures += 0 if ok else 1
            self.prompt_tokens += prompt
            self.completion_tokens += completion
            self.seconds += seconds

    def as_dict(self):
        return {
            "calls": self.calls,
            "failures": self.failures,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "seconds": round(self.seconds, 2),
        }


def extract_json(text):
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        if start < 0:
            continue
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
    raise ValueError("Nie udało się odczytać JSON z odpowiedzi modelu")


class LLMClient:
    name = "base"

    def __init__(self, model="", fast_model="", temperature=0.2,
                 timeout_s=180):
        self.model = model
        self.fast_model = fast_model or model
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.stats = LLMStats()

    @property
    def available(self):
        return True

    def _chat(self, messages, model, json_mode,
              temperature):
        raise NotImplementedError

    def chat(self, prompt, system="", *, fast=False,
             json_mode=False, temperature=None):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        model = self.fast_model if fast else self.model
        t0 = time.perf_counter()
        try:
            content, p_tok, c_tok = self._chat(
                messages, model, json_mode,
                self.temperature if temperature is None else temperature)
        except LLMUnavailable:
            self.stats.add(0, 0, time.perf_counter() - t0, ok=False)
            raise
        except Exception as exc:
            self.stats.add(0, 0, time.perf_counter() - t0, ok=False)
            raise LLMUnavailable(f"{self.name}: {exc}") from exc
        self.stats.add(p_tok, c_tok, time.perf_counter() - t0)
        return content

    def chat_json(self, prompt, system="", *, fast=False,
                  retries=1):
        last_err = None
        for attempt in range(retries + 1):
            raw = self.chat(prompt, system, fast=fast, json_mode=True,
                            temperature=0.0 if attempt else None)
            try:
                return extract_json(raw)
            except ValueError as exc:
                last_err = exc
                prompt = prompt + "\n\nOdpowiedz WYŁĄCZNIE poprawnym obiektem JSON."
        raise LLMUnavailable(f"Niepoprawny JSON z modelu: {last_err}")

    def health(self):
        return {"provider": self.name, "model": self.model, "ok": self.available}


class NullLLM(LLMClient):
    name = "none"

    @property
    def available(self):
        return False

    def _chat(self, messages, model, json_mode, temperature):
        raise LLMUnavailable("LLM wyłączony (provider=none)")


class _RateLimiter:
    def __init__(self, rpm):
        self.interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self):
        if not self.interval:
            return
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.interval
        if start > now:
            time.sleep(start - now)


class GeminiClient(LLMClient):
    name = "gemini"

    def __init__(self, base_url="https://generativelanguage.googleapis.com/v1beta",
                 api_key="", rpm=10, fast_rpm=15,
                 thinking_budget=0, max_retries=4,
                 max_output_tokens=4096, **kw):
        super().__init__(**kw)
        self.base_url = (base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        self.api_key = (api_key or os.environ.get("GEMINI_API_KEY")
                        or os.environ.get("GOOGLE_API_KEY") or "")
        self.thinking_budget = thinking_budget
        self.max_retries = max_retries
        self.max_output_tokens = max_output_tokens
        self._limiters: dict[str, _RateLimiter] = {}
        self._rpm = {self.model: rpm, self.fast_model: fast_rpm}
        if self.model == self.fast_model:
            self._rpm[self.model] = min(rpm, fast_rpm)
        self._session = requests.Session()
        self._session.headers.update({"x-goog-api-key": self.api_key,
                                      "Content-Type": "application/json"})
        self._available: bool | None = None
        self._exhausted = False
        self._limiters_lock = threading.Lock()

    @property
    def available(self):
        if not self.api_key:
            return False
        if self._exhausted:
            return False
        if self._available is None:
            try:
                r = self._session.get(f"{self.base_url}/models/{self.model}", timeout=8)
                self._available = r.ok
                self._last_check_status = r.status_code
            except requests.RequestException:
                self._available = False
                self._last_check_status = 0
        return self._available

    def list_models(self):
        names, token = [], ""
        while True:
            r = self._session.get(f"{self.base_url}/models", timeout=10,
                                  params={"pageSize": 100, **({"pageToken": token} if token else {})})
            r.raise_for_status()
            data = r.json()
            names += [m["name"].removeprefix("models/") for m in data.get("models", [])
                      if "generateContent" in m.get("supportedGenerationMethods", [])]
            token = data.get("nextPageToken", "")
            if not token:
                return names

    def _substitute(self, missing):
        cached = getattr(self, "_subst", {})
        self._subst = cached
        if missing in cached:
            return cached[missing]
        try:
            names = self.list_models()
        except requests.RequestException:
            return ""
        bad = ("image", "tts", "audio", "live", "embed", "robotics", "computer", "thinking",
               "preview-", "exp", "customtools", "native")
        ok = [n for n in names if n.startswith("gemini-") and "flash" in n
              and not any(b in n for b in bad)]
        want_lite = "lite" in missing
        pool = [n for n in ok if ("lite" in n) == want_lite] or ok

        def ver(n):
            m = re.match(r"gemini-(\d+(?:\.\d+)?)", n)
            return (float(m.group(1)) if m else 0.0, -len(n))
        cached[missing] = max(pool, key=ver) if pool else ""
        return cached[missing]

    def _limiter(self, model):
        with self._limiters_lock:
            if model not in self._limiters:
                self._limiters[model] = _RateLimiter(self._rpm.get(model, 10))
            return self._limiters[model]

    def _payload(self, messages, model, json_mode, temperature):
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [{"role": "user" if m["role"] == "user" else "model",
                     "parts": [{"text": m["content"]}]}
                    for m in messages if m["role"] != "system"]
        gen = {"temperature": temperature,
                               "maxOutputTokens": self.max_output_tokens}
        if json_mode:
            gen["responseMimeType"] = "application/json"
        if (self.thinking_budget is not None and "gemini-2.5" in model
                and "pro" not in model):
            gen["thinkingConfig"] = {"thinkingBudget": int(self.thinking_budget)}
        payload = {"contents": contents, "generationConfig": gen}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        return payload

    @staticmethod
    def _retry_delay(resp, attempt):
        try:
            for d in resp.json().get("error", {}).get("details", []):
                m = re.fullmatch(r"([\d.]+)s", str(d.get("retryDelay", "")))
                if m:
                    return min(float(m.group(1)) + 1, 90.0)
        except ValueError:
            pass
        return min(5.0 * 2 ** attempt, 60.0)

    def _chat(self, messages, model, json_mode, temperature):
        if not self.api_key:
            raise LLMUnavailable("Brak klucza API Gemini (GEMINI_API_KEY lub llm.api_key)")
        if self._exhausted:
            raise LLMUnavailable("Dzienny limit darmowego API Gemini wyczerpany")
        payload = self._payload(messages, model, json_mode, temperature)
        url = f"{self.base_url}/models/{model}:generateContent"
        limiter = self._limiter(model)
        for attempt in range(self.max_retries + 1):
            limiter.wait()
            r = self._session.post(url, json=payload, timeout=self.timeout_s)
            if r.status_code == 429 or r.status_code >= 500:
                if r.status_code == 429 and "PerDay" in r.text:
                    self._exhausted = True
                    raise LLMUnavailable(
                        "Dzienny limit zapytań darmowego API Gemini wyczerpany "
                        "(odnawia się o północy czasu pacyficznego)")
                if attempt < self.max_retries:
                    delay = self._retry_delay(r, attempt)
                    log.warning("Gemini HTTP %s – ponawiam za %.0f s (%d/%d)",
                                r.status_code, delay, attempt + 1, self.max_retries)
                    time.sleep(delay)
                    continue
            if r.status_code in (400, 403) and "API key" in r.text:
                raise LLMUnavailable("Klucz API Gemini jest nieprawidłowy lub nieaktywny")
            if r.status_code == 404:
                alt = self._substitute(model)
                if alt and alt != model:
                    log.warning("Model '%s' nie istnieje w Gemini API – używam '%s'", model, alt)
                    return self._chat(messages, alt, json_mode, temperature)
                raise LLMUnavailable(
                    f"Model '{model}' nie istnieje w Gemini API – "
                    "sprawdź dostępne: market-agents check-llm --list-models")
            if r.status_code == 400 and "thinkingConfig" in payload["generationConfig"]:
                payload["generationConfig"].pop("thinkingConfig")
                continue
            r.raise_for_status()
            data = r.json()
            cands = data.get("candidates") or []
            if not cands:
                reason = (data.get("promptFeedback") or {}).get("blockReason", "brak kandydatów")
                raise LLMUnavailable(f"Gemini nie zwrócił odpowiedzi ({reason})")
            parts = (cands[0].get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            usage = data.get("usageMetadata") or {}
            return (text, int(usage.get("promptTokenCount", 0) or 0),
                    int(usage.get("candidatesTokenCount", 0) or 0))
        raise LLMUnavailable("Gemini: przekroczono liczbę ponowień (limit zapytań?)")

    def health(self):
        info = super().health()
        info["fast_model"] = self.fast_model
        info["api_key_set"] = bool(self.api_key)
        if self._exhausted:
            info["error"] = "dzienny limit wyczerpany"
        elif self.api_key and not self.available:
            st = getattr(self, "_last_check_status", 0)
            info["error"] = ("brak połączenia z API" if st == 0 else
                             f"HTTP {st} – sprawdź klucz API i nazwę modelu")
        return info


def build_llm(cfg):
    provider = (cfg.get("provider") or "none").lower()
    common = dict(
        model=cfg.get("model", ""),
        fast_model=cfg.get("fast_model", ""),
        temperature=float(cfg.get("temperature", 0.2)),
        timeout_s=int(cfg.get("timeout_s", 120)),
    )
    if provider != "gemini":
        return NullLLM(**common)
    tb = cfg.get("thinking_budget", 0)
    client = GeminiClient(
        cfg.get("base_url") or "https://generativelanguage.googleapis.com/v1beta", cfg.get("api_key", ""),
        rpm=float(cfg.get("rpm", 10)), fast_rpm=float(cfg.get("fast_rpm", 15)),
        thinking_budget=None if tb in (None, "", -2) else int(tb),
        max_output_tokens=int(cfg.get("max_output_tokens", 4096)), **common)
    if not client.available:
        if cfg.get("fallback_to_rules", True):
            log.warning("Gemini niedostępny (brak klucza, sieci lub błędny klucz) – tryb regułowy.")
            null = NullLLM(**common)
            null.name = "none (niedostępny: gemini)"
            return null
        raise LLMUnavailable("Gemini niedostępny – ustaw GEMINI_API_KEY")
    return client
