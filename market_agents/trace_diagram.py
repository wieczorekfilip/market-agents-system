from __future__ import annotations

from typing import Iterable

_ALIASES = {"Użytkownik": "U", "Koordynator": "K", "Researcher": "R", "AnalitykTechniczny": "T",
            "AnalitykFundamentalny": "F", "AnalitykSentymentu": "S", "Redaktor": "E", "Monitoring": "M",
            "AnalitykSektora": "X", "LLM": "L", "*": "ALL"}
_LABEL = {"U": "Użytkownik", "K": "Koordynator", "R": "Researcher", "T": "Analityk Techniczny",
          "F": "Analityk Fundamentalny", "S": "Analityk Sentymentu", "E": "Redaktor", "M": "Monitoring",
          "X": "Analityk Sektora", "L": "LLM", "ALL": "wszyscy"}
_QUIET = {"ack", "heartbeat"}


def _alias(name):
    return _ALIASES.get(name, "".join(c for c in name if c.isalnum())[:12] or "X")


def _get(m, key):
    return m[key] if isinstance(m, dict) else getattr(m, key)


def to_mermaid(trace, include_quiet=False, max_messages=200):
    msgs = sorted(trace, key=lambda m: _get(m, "ts"))
    if not include_quiet:
        msgs = [m for m in msgs if _get(m, "topic") not in _QUIET]
    msgs = msgs[:max_messages]
    parts, lines = [], []
    for m in msgs:
        a, b = _alias(_get(m, "sender")), _alias(_get(m, "receiver"))
        for x in (a, b):
            if x not in parts:
                parts.append(x)
        arrow = "-->>" if _get(m, "topic") in {"result", "data", "report", "llm_response"} else "->>"
        lines.append(f"    {a}{arrow}{b}: {_get(m, 'topic')}")
    head = ["sequenceDiagram"] + [f"    participant {p} as {_LABEL.get(p, p)}" for p in parts]
    return "\n".join(head + lines) + "\n"


def sequence_of_topics(trace, include_quiet=True):
    msgs = sorted(trace, key=lambda m: _get(m, "ts"))
    return [(_get(m, "sender"), _get(m, "receiver"), _get(m, "topic")) for m in msgs
            if include_quiet or _get(m, "topic") not in _QUIET]
