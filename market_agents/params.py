from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .bibliography import REFS, refs_payload

log = logging.getLogger("params")

LIT = "literatura recenzowana"
USER = "ustala użytkownik"


@dataclass(frozen=True)
class Param:
    key: str
    group: str
    label: str
    default: Any
    basis: str
    type: str = "float"
    unit: str = ""
    min: float | None = None
    max: float | None = None
    step: float | None = None
    refs: tuple[str, ...] = ()
    note: str = ""
    section: str = ""

    @property
    def editable(self):
        return self.basis == USER

    def coerce(self, value):
        if self.type == "bool":
            if isinstance(value, str):
                value = value.strip().lower() in {"1", "true", "tak", "yes", "on"}
            return bool(value)
        try:
            v = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{self.label}: oczekiwano liczby") from None
        if v != v:
            raise ValueError(f"{self.label}: oczekiwano liczby")
        if self.type == "int":
            if v != int(v):
                raise ValueError(f"{self.label}: oczekiwano liczby całkowitej")
            v = int(v)
        if self.min is not None and v < self.min:
            raise ValueError(f"{self.label}: wartość poniżej minimum ({self.min:g})")
        if self.max is not None and v > self.max:
            raise ValueError(f"{self.label}: wartość powyżej maksimum ({self.max:g})")
        return v


GROUPS = {
    "data": "Dane",
    "technical": "Analityk Techniczny",
    "fundamental": "Analityk Fundamentalny",
    "sentiment": "Analityk Sentymentu",
    "aggregation": "Redaktor, łączenie ocen",
    "sector": "Analityk Sektora",
    "monitor": "Alerty i monitoring",
}

_P = []


def _add(key, group, label, default, basis, type="float", **kw):
    _P.append(Param(key=key, group=group, label=label, default=default, basis=basis, type=type, **kw))


_add("data.history_days", "data", "Okno notowań", 800, USER, "int", unit="dni kalendarzowe", min=420, max=3650, step=10,
     note="Minimum 420 dni wynika z reguł, które potrzebują 252 sesji dla momentum i 200 sesji dla średniej.")
_add("data.text_window_days", "data", "Okno tekstów z prasy", 60, USER, "int", unit="dni", min=14, max=180,
     note="Starsze artykuły są pomijane.")

_add("technical.sma_trend.window", "technical", "Średnia krocząca w regule cena–średnia", 200, LIT, "int", unit="sesje",
     min=2, max=400, section="Trend", refs=("brock1992",),
     note="Okno 200 sesji należy do reguł testowanych w pracy źródłowej.")
_add("technical.ma.band", "technical", "Pasmo neutralne wokół średniej", 0.01, LIT, "float", unit="ułamek", min=0, max=0.2,
     step=0.005, section="Trend", refs=("brock1992",),
     note="W paśmie wskazanie jest neutralne, co ogranicza liczbę fałszywych sygnałów.")
_add("technical.ma_cross.short", "technical", "Przecięcie średnich, okno krótkie", 5, LIT, "int", unit="sesje", min=1, max=100,
     section="Trend", refs=("brock1992",), note="Para okien 5 i 150 sesji pochodzi z pracy źródłowej.")
_add("technical.ma_cross.long", "technical", "Przecięcie średnich, okno długie", 150, LIT, "int", unit="sesje", min=2, max=400,
     section="Trend", refs=("brock1992",), note="Para okien 5 i 150 sesji pochodzi z pracy źródłowej.")
_add("technical.tsmom.lookback", "technical", "Momentum, okres wsteczny", 252, LIT, "int", unit="sesje", min=20, max=504,
     section="Momentum", refs=("moskowitz2012", "jegadeesh1993"),
     note="Reguła opiera się na znaku zwrotu z ostatnich 12 miesięcy, czyli około 252 sesji.")

_AREAS = {
    "piotroski": "Jakość sprawozdań, F-score Piotroskiego",
    "altman": "Zagrożenie upadłością, Z-score Altmana",
    "valuation": "Wycena",
    "profitability": "Rentowność",
    "health": "Kondycja finansowa",
}
for _aid, _lab in _AREAS.items():
    _add(f"fundamental.area.{_aid}.weight", "fundamental", f"Waga obszaru: {_lab}", 1.0, USER, "float", min=0, max=10, step=0.5,
         section="Wagi obszarów", refs=("claeskens2016", "clemen1989", "dawes1979", "asness2019"),
         note="Domyślnie wagi są równe. Wartość 0 wyłącza obszar. Literatura nie wskazuje wag obszarów.")
_add("fundamental.altman.distress", "fundamental", "Z-score, granica strefy zagrożenia", 1.1, LIT, "float", min=0, max=5,
     step=0.1, section="Z-score Altmana", refs=("altman2017", "altman1968"),
     note="Wynik poniżej tej wartości oznacza strefę zagrożenia. Wartość pochodzi z modelu Z'' dla spółek nieprodukcyjnych.")
_add("fundamental.altman.safe", "fundamental", "Z-score, granica strefy bezpiecznej", 2.6, LIT, "float", min=0, max=10,
     step=0.1, section="Z-score Altmana", refs=("altman2017", "altman1968"),
     note="Wynik powyżej tej wartości oznacza strefę bezpieczną, a wynik pomiędzy granicami strefę szarą.")

_RATIOS = [
    ("pe", "C/Z", -1, "×", 1.0, 15.0, 25.0, ("basu1977", "famafrench1993", "famafrench1992"),
     "Niższe C/Z jest korzystniejsze. Literatura wskazuje kierunek, ale nie podaje progów."),
    ("pb", "C/WK", -1, "×", 0.1, 1.5, 3.0, ("famafrench1993", "famafrench1992"),
     "Niższe C/WK jest korzystniejsze. Literatura wskazuje kierunek, ale nie podaje progów."),
    ("roe", "ROE", 1, "ułamek", 0.01, 0.15, 0.08, ("novymarx2013", "famafrench2015"),
     "Wyższa rentowność jest korzystniejsza. Literatura wskazuje kierunek, ale nie podaje progów."),
    ("net_margin", "Marża netto", 1, "ułamek", 0.01, 0.10, 0.02, ("novymarx2013", "asness2019"),
     "Wyższa marża jest korzystniejsza. Literatura wskazuje kierunek, ale nie podaje progów."),
    ("debt_to_equity", "Dług/Kapitał", -1, "%", 5.0, 50.0, 150.0, ("campbell2008", "bhandari1988"),
     "Wysoka dźwignia zwiększa ryzyko niewypłacalności, ale wiąże się też z wyższą oczekiwaną stopą zwrotu. "
     "Literatura nie podaje progów."),
    ("current_ratio", "Płynność bieżąca", 1, "×", 0.1, 2.0, 1.0, ("ou1989",),
     "Wyższa płynność jest korzystniejsza. Literatura wskazuje kierunek, ale nie podaje progów."),
]
RATIO_META = {}
for (_k, _lab, _dir, _unit, _step, _g, _b, _refs, _note) in _RATIOS:
    RATIO_META[_k] = {"label": _lab, "direction": _dir}
    _how = "korzystne, gdy ≤" if _dir < 0 else "korzystne, gdy ≥"
    _how_b = "niekorzystne, gdy >" if _dir < 0 else "niekorzystne, gdy <"
    _add(f"fundamental.thr.{_k}.good", "fundamental", f"{_lab}: próg „{_how}”", _g, USER, "float", unit=_unit, step=_step,
         section="Progi wskaźników", refs=_refs, note=_note)
    _add(f"fundamental.thr.{_k}.bad", "fundamental", f"{_lab}: próg „{_how_b}”", _b, USER, "float", unit=_unit, step=_step,
         section="Progi wskaźników", refs=_refs, note=_note)

_add("sentiment.polarity_threshold", "sentiment", "Próg polaryzacji tekstu", 0.15, USER, "float", min=0.01, max=0.9, step=0.05,
     section="Klasyfikacja", refs=("henry2008", "antweiler2004", "tetlock2007"),
     note="Tekst z oceną powyżej progu jest pozytywny, a poniżej wartości przeciwnej negatywny. Literatura nie podaje progu.")
_add("sentiment.min_texts", "sentiment", "Minimalna liczba tekstów prasowych", 5, USER, "int", min=1, max=100,
     section="Klasyfikacja", note="Przy mniejszej liczbie tekstów bilans nastrojów nie jest liczony, a pokrycie wynosi zero.")
_add("sentiment.manipulation.enabled", "sentiment", "Wykrywanie treści manipulacyjnych", True, USER, "bool",
     section="Manipulacje", refs=("aggarwal2006",),
     note="Wzorce językowe i progi są własne, ponieważ brakuje zwalidowanego słownika dla języka polskiego.")
_add("sentiment.manipulation.min_patterns", "sentiment", "Manipulacja, minimalna liczba wzorców w tekście", 2, USER, "int",
     min=1, max=8, section="Manipulacje", note="Tekst jest podejrzany, gdy zawiera co najmniej tyle różnych wzorców.")
_add("sentiment.manipulation.llm_threshold", "sentiment", "Manipulacja, próg oceny modelu językowego", 0.5, USER, "float",
     min=0.1, max=1, step=0.05, section="Manipulacje", note="Prawdopodobieństwo manipulacji oszacowane przez model językowy.")

_AREAS_AGENT = {"technical": "techniczna", "fundamental": "fundamentalna", "sentiment": "sentymentu"}
for _ak, _al in _AREAS_AGENT.items():
    _add(f"aggregation.weight.{_ak}", "aggregation", f"Waga analizy {_al}", 1.0, USER, "float", min=0, max=10, step=0.5,
         section="Wagi analiz", refs=("claeskens2016", "clemen1989", "dawes1979", "demiguel2009", "smith2009"),
         note="Domyślnie wagi są równe, ponieważ prosta średnia rzadko ustępuje średniej ważonej. Wartość 0 wyłącza analizę z oceny łącznej.")
_add("aggregation.neutral_zone", "aggregation", "Strefa neutralna bilansu", 0.2, USER, "float", min=0, max=0.9, step=0.05,
     section="Opis słowny", note="Bilans w tym przedziale wokół zera jest opisywany jako układ mieszany.")
_add("aggregation.min_coverage", "aggregation", "Minimalne pokrycie analizy w ocenie łącznej", 0.25, USER, "float", min=0, max=1,
     step=0.05, section="Łączenie",
     note="Analiza o mniejszym pokryciu nie wchodzi do bilansu łącznego. Wartość 0 uwzględnia każdą analizę.")
_add("aggregation.conflict.min_gap", "aggregation", "Sprzeczność analiz, minimalna różnica bilansów", 0.5, USER, "float",
     min=0.1, max=2, step=0.1, section="Sprzeczności",
     note="Analizy o przeciwnych znakach i różnicy co najmniej tej wielkości są zgłaszane jako sprzeczne.")

_add("sector.max_companies", "sector", "Liczba spółek w raporcie sektorowym", 10, USER, "int", min=2, max=30,
     note="Raport obejmuje największe spółki sektora według kapitalizacji.")
_add("sector.min_market_cap_pln", "sector", "Minimalna kapitalizacja", 300_000_000, USER, "float", unit="PLN", min=0, step=50_000_000,
     note="Próg zapewnia płynność i jakość danych.")
_add("sector.include_newconnect", "sector", "Uwzględnij NewConnect", False, USER, "bool",
     note="Rynek NewConnect jest domyślnie pomijany.")
_add("sector.include_sentiment", "sector", "Uwzględnij sentyment spółek", True, USER, "bool",
     note="Wyłączenie skraca raport i oszczędza limity źródeł.")

_add("monitor.price_change_pct", "monitor", "Alert, dzienna zmiana ceny", 4.0, USER, "float", unit="%", min=0.5, max=50, step=0.5,
     note="Zmiana ceny, od której system zgłasza alert.")
_add("monitor.zscore_threshold", "monitor", "Alert, z-score zwrotu", 3.0, LIT, "float", min=1, max=10, step=0.5,
     refs=("pukelsheim1994", "mackinlay1997"), note="Wartość wynika z reguły trzech sigm.")
_add("monitor.window", "monitor", "Alert, okno estymacji", 60, USER, "int", unit="sesje", min=20, max=500,
     refs=("mackinlay1997", "armitage1995"),
     note="Okno dla średniej i odchylenia zwrotów oraz dla średniego wolumenu. W badaniach zdarzeń dobiera je badacz.")
_add("monitor.volume_ratio", "monitor", "Alert, wolumen względem średniej", 2.5, USER, "float", unit="×", min=1, max=20, step=0.5,
     refs=("karpoff1987",), note="Krotność średniego wolumenu, od której system zgłasza alert.")
_add("monitor.cooldown_min", "monitor", "Odstęp między alertami dla spółki", 240, USER, "int", unit="minuty", min=0,
     max=10080, note="Ogranicza powtarzanie alarmów dla tej samej spółki.")

REGISTRY = {p.key: p for p in _P}
assert len(REGISTRY) == len(_P), "zduplikowany klucz parametru"
for _p in _P:
    for _r in _p.refs:
        if _r not in REFS:
            raise AssertionError(f"parametr {_p.key}: nieznana pozycja bibliografii {_r}")


def flatten(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


class ParamSet:
    def __init__(self, overrides=None):
        self._ov = overrides if overrides is not None else {}

    @classmethod
    def defaults(cls):
        return cls({})

    def _override(self, key):
        flat = self._ov
        if key in flat:
            return flat[key], True
        node = flat
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                return None, False
            node = node[part]
        return (None, False) if isinstance(node, dict) else (node, True)

    def get(self, key):
        p = REGISTRY[key]
        raw, found = self._override(key)
        if found:
            try:
                return p.coerce(raw)
            except ValueError as exc:
                log.warning("Nieprawidłowa wartość parametru %s (%s) – używam domyślnej", key, exc)
        return p.default

    def values(self):
        return {k: self.get(k) for k in REGISTRY}

    def analysis_weights(self):
        return {a: float(self.get(f"aggregation.weight.{a}")) for a in _AREAS_AGENT}

    def payload(self):
        groups = []
        for gid, glabel in GROUPS.items():
            rows = []
            for p in (x for x in REGISTRY.values() if x.group == gid):
                val = self.get(p.key)
                rows.append({
                    "key": p.key, "label": p.label, "value": val, "default": p.default, "basis": p.basis,
                    "editable": p.editable, "type": p.type, "unit": p.unit, "min": p.min, "max": p.max, "step": p.step,
                    "section": p.section, "note": p.note, "refs": refs_payload(p.refs),
                    "changed": val != p.default})
            groups.append({"id": gid, "label": glabel, "params": rows})
        return {"groups": groups,
                "bases": {"literature": LIT, "user": USER},
                "counts": {"total": len(REGISTRY), "user": sum(1 for p in REGISTRY.values() if p.editable),
                           "literature": sum(1 for p in REGISTRY.values() if not p.editable)}}

    def deviations_from_literature(self):
        return [f"{p.label}: {self.get(p.key)} (literatura: {p.default})" for p in REGISTRY.values()
                if not p.editable and self.get(p.key) != p.default]


def load_saved(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in flatten(data).items() if k in REGISTRY}


def save_saved(path, values):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in values.items() if k in REGISTRY and REGISTRY[k].editable
             and v != REGISTRY[k].default}
    p.write_text(json.dumps(clean, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
