from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULTS = {
    "llm": {
        "provider": "gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "model": "gemini-3.5-flash-lite",
        "fast_model": "gemini-3.5-flash-lite",
        "api_key": "",
        "rpm": 10,
        "fast_rpm": 15,
        "thinking_budget": 0,
        "max_output_tokens": 4096,
        "temperature": 0.2,
        "timeout_s": 120,
        "fallback_to_rules": True,
        "grounding": "strict",
    },
    "data": {
        "news_feeds": [
            "https://news.google.com/rss/search?q={query}&hl=pl&gl=PL&ceid=PL:pl",
        ],
        "record_dir": "",
        "replay_dir": "",
        "max_news": 40,
        "cache_dir": "./data/cache",
        "cache_ttl_min": 30,
    },
    "gpw": {
        "exclude": ["SAN.WA", "UCG.WA", "CEZ.WA", "MOL.WA", "KRK.WA"],
    },
    "sector": {
        "llm_per_company": False,
        "parallel": 3,
    },
    "parameters": {},
    "monitor": {
        "enabled": False,
        "watchlist": ["PKN.WA", "PKO.WA", "CDR.WA"],
        "interval_s": 3600,
        "auto_analyze": True,
    },
    "notifications": {
        "channels": ["console"],
        "webhook_url": "",
    },
    "storage": {"db_path": "./data/market_agents.db", "reports_dir": "./reports",
                "parameters_path": "./data/parameters.json",
                "notification_settings_path": "./data/notification_settings.json"},
    "api": {"host": "127.0.0.1", "port": 8000, "key": ""},
    "logging": {"level": "INFO"},
}


def _deep_merge(base, override):
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _coerce(raw, current):
    if isinstance(current, bool):
        return raw.strip().lower() in {"1", "true", "yes", "tak", "on"}
    if isinstance(current, int) and not isinstance(current, bool):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, list):
        raw = raw.strip()
        if raw.startswith("["):
            return json.loads(raw)
        return [x.strip() for x in raw.split(",") if x.strip()]
    return raw


def _apply_env(cfg, prefix="MA_"):
    for key, value in os.environ.items():
        if not key.startswith(prefix):
            continue
        path = key[len(prefix):].lower().split("__")
        node = cfg
        for part in path[:-1]:
            node = node.setdefault(part, {})
        leaf = path[-1]
        node[leaf] = _coerce(value, node.get(leaf, ""))
    return cfg


@dataclass
class Settings:
    raw: dict = field(default_factory=lambda: copy.deepcopy(DEFAULTS))

    def __getattr__(self, item):
        try:
            return self.raw[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    @property
    def params(self):
        from .params import ParamSet
        return ParamSet(self.raw.setdefault("parameters", {}))

    def get(self, dotted, default=None):
        node = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def with_overrides(self, overrides):
        return Settings(_deep_merge(self.raw, overrides))


def load_settings(path=None):
    candidates = [path, os.environ.get("MA_CONFIG"), "config.yaml"]
    data = {}
    for cand in candidates:
        if cand and Path(cand).is_file():
            with open(cand, "r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            break
    cfg = _deep_merge(DEFAULTS, data)
    cfg = _apply_env(cfg)
    return Settings(cfg)
