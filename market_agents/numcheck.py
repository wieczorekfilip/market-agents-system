from __future__ import annotations

import re
from dataclasses import dataclass, field

_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_NUM = re.compile(r"(?<![\w.])([+\-−])?(\d+(?:[.,]\d+)?)")
SMALL_INT = 12
_SCALES = (1, 100, 0.01, 1e-3, 1e-6, 1e-9)
_ADVICE = re.compile(r"\b(?:kup(?:uj|ić|cie)|sprzeda(?:j|ć|waj)|rekomenduj\w*|zalecam\w*|warto\s+(?:kupić|sprzedać))\b",
                     re.IGNORECASE)


def _tokens(text):
    text = _DATE.sub(" ", text or "")
    out = []
    for m in _NUM.finditer(text):
        sign = None if m.group(1) is None else (-1 if m.group(1) in "-−" else 1)
        raw = m.group(2).replace(",", ".")
        dec = len(raw.split(".")[1]) if "." in raw else 0
        try:
            out.append((sign, float(raw), dec))
        except ValueError:
            continue
    return out


def _fmt(sign, mag):
    return f"{'-' if sign == -1 else ''}{mag:g}"


def _tol(dec):
    return 0.5 * 10 ** (-dec) + 1e-9


def unsupported_numbers(answer, source):
    src = [(1 if s is None else s, v) for s, v, _ in _tokens(source)]
    bad = []
    for sign, mag, dec in _tokens(answer):
        if (mag == int(mag) and mag <= SMALL_INT and dec == 0) or (dec == 0 and 1990 <= mag <= 2100):
            continue
        ok = False
        for s_sign, s_mag in src:
            if sign is not None and sign != s_sign:
                continue
            if any(abs(mag - s_mag * k) <= _tol(dec) for k in _SCALES):
                ok = True
                break
        if not ok:
            bad.append((mag, _fmt(sign, mag)))
    return [t for _, t in sorted(set(bad))]


def missing_numbers(answer, required):
    toks = _tokens(answer)
    out = {}
    for label, value in (required or {}).items():
        want_neg = value < -1e-12
        found = False
        for sign, mag, dec in toks:
            if want_neg and sign != -1:
                continue
            if not want_neg and value > 1e-12 and sign == -1:
                continue
            if any(abs(mag - abs(value) * k) <= _tol(dec) for k in (1, 100)):
                found = True
                break
        if not found:
            out[label] = value
    return out


def advice_found(answer):
    return sorted({m.group(0).lower() for m in _ADVICE.finditer(answer or "")})


@dataclass
class Verdict:
    unsupported: list[str] = field(default_factory=list)
    missing: dict[str, float] = field(default_factory=dict)
    advice: list[str] = field(default_factory=list)

    @property
    def violation(self):
        return bool(self.unsupported or self.advice)


def sign_contradictions(answer, required):
    values = [v for v in (required or {}).values() if abs(v) >= 1e-12]
    bad = set()
    for sign, mag, dec in _tokens(answer):
        if sign is None:
            continue
        same = any((v < 0) == (sign == -1) and abs(mag - abs(v)) <= _tol(dec) for v in values)
        opposite = any((v < 0) != (sign == -1) and abs(mag - abs(v)) <= _tol(dec) for v in values)
        if opposite and not same:
            bad.add((mag, _fmt(sign, mag)))
    return [t for _, t in sorted(bad)]


def check(answer, source, required=None):
    unsupported = set(unsupported_numbers(answer, source)) | set(sign_contradictions(answer, required or {}))
    return Verdict(sorted(unsupported, key=lambda t: float(t)), missing_numbers(answer, required or {}), advice_found(answer))


def anchor_sentence(missing):
    return "Wartości z analizy: " + "; ".join(f"{label} {value:+.2f}" for label, value in missing.items()) + "."
