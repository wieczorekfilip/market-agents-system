from __future__ import annotations

import ast
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = [
    ('REQ001',
     'System przyjmuje zapytanie użytkownika o analizę wybranej spółki GPW lub sektora (CLI, API, panel WWW)',
     'Test',
     '`MultiAgentSystem.analyze`, `CoordinatorAgent`, `cli.py`, `api.py`'),
    ('REQ002',
     'System pobiera dane giełdowe, fundamentalne i prasowe',
     'Analysis',
     '`ResearcherAgent.pobierz_*`, `data/sources.py`'),
    ('REQ003',
     'System wykonuje analizę techniczną notowań (reguły z literatury recenzowanej)',
     'Test',
     '`TechnicalAnalystAgent`, `technical_rules.py`'),
    ('REQ004',
     "System wykonuje analizę fundamentalną (F-score, Z''-score, wskaźniki z progami użytkownika)",
     'Analysis',
     '`FundamentalAnalystAgent`, `fundamental_models.py`'),
    ('REQ005',
     'System ocenia nastroje w prasie (bilans przesłanek, zgodność, pokrycie)',
     'Analysis',
     '`SentimentAnalystAgent`, `sentiment_metrics.py`'),
    ('REQ006',
     'System prezentuje wyniki analiz na wykresach',
     'Inspection',
     '`charts.py`, zakładka „Wykresy i wskaźniki”'),
    ('REQ007',
     'System autonomicznie monitoruje rynek i wykrywa gwałtowne zdarzenia',
     'Analysis',
     '`MonitorAgent.detect`'),
    ('REQ008',
     'Po wykryciu zdarzenia system uruchamia analizę i powiadamia użytkownika',
     'Test',
     '`MonitorAgent.on_event`, `Notifier`'),
    ('REQ009',
     'System składa wyniki analiz w raport odpowiadający na zapytanie (bilans łączny, zgodność, pokrycie, sprzeczności)',
     'Test',
     '`EditorAgent`'),
    ('REQ010',
     'System działa także wtedy, gdy model językowy jest niedostępny (tryb regułowy)',
     'Test',
     '`llm.NullLLM`, `Agent.ask_llm`, `fallback_to_rules`'),
    ('REQ011',
     'Wykonanie analizy nie wymaga płatnych usług ani opłat',
     'Inspection',
     'darmowe źródła i darmowy poziom Gemini; brak płatnych adapterów'),
    ('REQ012',
     'System przechowuje historię raportów, zdarzeń i śladów komunikacji',
     'Test',
     '`storage.py` (SQLite)'),
    ('REQ013',
     'Raport wskazuje źródła danych, parametry i ostrzeżenia o brakach',
     'Inspection',
     'sekcje „Parametry analizy” i „Źródła danych i metadane”'),
    ('REQ014',
     'Koordynator orkiestruje przebieg, nie wykonuje samodzielnych analiz',
     'Inspection',
     '`CoordinatorAgent` (nie dziedziczy po `AnalystAgent`)'),
    ('REQ015',
     'Dane są normalizowane do wspólnego formatu przed analizą',
     'Analysis',
     '`ResearcherAgent.normalizuj_dane`, `models.py`'),
    ('REQ016',
     'Agent Monitoringu działa niezależnie (własny wątek) i cyklicznie',
     'Analysis',
     '`MonitorAgent.start/_loop`'),
    ('REQ017',
     'System wykrywa potencjalnie manipulacyjne treści w analizowanych tekstach prasowych oraz próby wstrzyknięcia instrukcji do modelu',
     'Analysis',
     '`lexicon.manipulation_patterns`, `lexicon.injection_patterns`, ocena LLM'),
    ('REQ018',
     'Każdy parametr wpływający na wynik ma podstawę: recenzowaną literaturę albo wartość ustaloną przez użytkownika; raport ujawnia wartości',
     'Inspection',
     '`params.py`, `bibliography.py`, `report_params.py`'),
    ('REQ019',
     'System wspiera analizę i nie formułuje rekomendacji kupna/sprzedaży ani prognoz kursu',
     'Inspection',
     'prompty (`SYSTEM_PL`), `evidence.py`, `Orientation`'),
    ('NFR01',
     '**Odporność.** Awaria pojedynczego źródła (prasa, fundamenty, sprawozdania), modelu językowego lub jednego analityka nie przerywa analizy; raport zawiera ostrzeżenie; brak notowań kończy analizę czytelnym błędem',
     'Test',
     'wyjątki → ostrzeżenia w `Researcher`, `AnalystAgent.run`, `ask_llm`; eksperyment E1'),
    ('NFR02',
     '**Powtarzalność.** Te same dane (migawka) i parametry dają identyczny bilans i identyczne przesłanki, bez dostępu do sieci',
     'Test',
     '`snapshot.py`, zegar danych `fetched_at`; E4'),
    ('NFR03',
     '**Wydajność.** Narzut własny systemu (czas raportu jednej spółki w trybie regułowym przy źródłach bez opóźnień) < 15 s; analitycy pracują równolegle',
     'Test / pomiar',
     'E2 – profil czasu i przyspieszenie równoległości'),
    ('NFR04',
     '**Tylko GPW.** Instrumenty spoza GPW (GlobalConnect, notowanie podstawowe za granicą, nie-`.WA`) są odrzucane',
     'Test',
     '`gpw.GpwUniverse.check`'),
    ('NFR05',
     '**Bezpieczeństwo.** (a) gdy ustawiono klucz, `/api/*` wymaga nagłówka `X-API-Key`; (b) treści zewnętrzne nie mogą wstrzyknąć HTML do raportu; (c) treści zewnętrzne są traktowane jako dane, a próby wstrzyknięcia instrukcji do modelu są wykrywane i wyłączane z bilansu',
     'Test',
     '`api.py`, `report_style.render_body`, `lexicon.injection_patterns`, prompty'),
    ('NFR06',
     '**Śledzalność.** Pełny ślad komunikatów każdego raportu jest zapisany i eksportowalny jako diagram sekwencji',
     'Test',
     '`bus.py`, `trace_diagram.py`; E7'),
    ('NFR07',
     '**Zakotwiczenie opisów modelu.** Opis modelu zawiera liczby wyliczone w analizie z właściwym znakiem, nie zawiera liczb spoza danych wejściowych ani rekomendacji; naruszenie powoduje ponowienie, a następnie odrzucenie opisu i użycie opisu regułowego',
     'Test',
     '`numcheck.py`, `Agent.ask_llm` (`llm.grounding`), `grounding_audit.py`; E5'),
    ('NFR08',
     '**Trwałość stanu.** Stan alarmów monitora przeżywa restart procesu (brak powtórnych alarmów o tej samej sesji)',
     'Test',
     '`storage.monitor_state`'),
]


def requirements():
    return {rid: {"text": text, "method": method, "impl": impl}
            for rid, text, method, impl in REQUIREMENTS}


def _ids_from_decorator(node: ast.AST):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "req":
        return [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    return []


def tests_by_requirement():
    out: dict[str, list[str]] = defaultdict(list)
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        module_ids: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "pytestmark" for t in node.targets):
                module_ids = _ids_from_decorator(node.value)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                ids = module_ids + [i for d in node.decorator_list for i in _ids_from_decorator(d)]
                for i in ids:
                    out[i].append(f"{path.name}::{node.name}")
    return out


def build():
    reqs, tests = requirements(), tests_by_requirement()
    missing = [r for r in reqs if not tests.get(r)]
    unknown = sorted(set(tests) - set(reqs))
    lines = ["# Macierz śledzenia: wymaganie → test", "",
             "> Generowana (`python tools/req_matrix.py`) z listy REQUIREMENTS w tools/req_matrix.py "
             "i znaczników `@pytest.mark.req` w `tests/`.", "",
             f"Wymagań: {len(reqs)}; testów oznaczonych: {len({t for v in tests.values() for t in v})}; "
             f"wymagań bez testu: {len(missing)}.", "",
             "| ID | Wymaganie | Metoda | Testy |", "|---|---|---|---|"]
    for rid, r in reqs.items():
        ts = tests.get(rid, [])
        cell = "<br>".join(f"`{t}`" for t in ts) if ts else "**BRAK**"
        lines.append(f"| {rid} | {r['text']} | {r['method']} | {cell} |")
    return "\n".join(lines) + "\n", missing, unknown


def main(argv: list[str]):
    text, missing, unknown = build()
    if "--check" not in argv:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text, end="")
    for r in missing:
        print(f"BRAK TESTU: {r}", file=sys.stderr)
    for r in unknown:
        print(f"NIEZNANE ID w testach: {r}", file=sys.stderr)
    return 1 if (missing or unknown) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
