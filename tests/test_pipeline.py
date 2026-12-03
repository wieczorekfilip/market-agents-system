from __future__ import annotations

import inspect
import re
import threading
import time
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest

from market_agents.agents.base import SYSTEM_PL, AnalystAgent
from market_agents.agents.coordinator import CoordinatorAgent
from market_agents.agents.editor import EditorAgent
from market_agents.data.sources import SourceError
from market_agents.models import AgentResult, AnalysisRequest, MarketDataBundle, Orientation
from market_agents.params import REGISTRY, ParamSet
from market_agents.system import MultiAgentSystem
from market_agents.testing.synthetic import make_news, make_prices, offline_world, sandbox_settings
from market_agents.trace_diagram import sequence_of_topics, to_mermaid

QUERY = "Pełna analiza Orlenu, jak wyglądają nastroje inwestorów?"


@pytest.fixture
def report(system):
    return system.analyze(QUERY)


@pytest.mark.req("REQ001", "REQ002", "REQ009", "REQ013")
def test_full_pipeline_produces_report_with_all_sections(report, system):
    assert report.ticker == "PKN.WA"
    assert set(report.results) == {"technical", "fundamental", "sentiment"}
    md = report.markdown
    for section in ("## Bilans przesłanek", "## Podsumowanie i odpowiedź na zapytanie", "## Analiza techniczna",
                    "## Analiza fundamentalna", "## Analiza sentymentu", "## Parametry analizy",
                    "## Źródła danych i metadane"):
        assert section in md
    for kind in ("notowania", "fundamenty", "sprawozdania", "prasa"):
        assert f"- {kind}:" in md
    assert Path(report.path).is_file() and Path(report.path).with_suffix(".html").is_file()
    with offline_world(fail={"fundamentals"}):
        degraded = system.analyze(QUERY)
    assert degraded.warnings
    assert "Fundamenty" in degraded.markdown.split("## Źródła danych i metadane")[1]


@pytest.mark.req("REQ006")
def test_report_has_charts_for_each_analysis(report):
    assert len(report.charts) == 3 and all(Path(c).is_file() for c in report.charts)


@pytest.mark.req("REQ010")
def test_system_works_without_llm(report, system):
    assert system.llm.available is False
    assert not any(r.used_llm for r in report.results.values())
    assert "reguły" in report.markdown


@pytest.mark.req("REQ012")
def test_reports_and_trace_are_persisted(system, report):
    rows = system.storage.list_reports()
    assert rows and rows[0]["id"] == report.id
    assert system.storage.get_report(report.id)["overall_score"] == report.overall_score
    assert system.storage.get_trace(report.id)


@pytest.mark.req("REQ014")
def test_coordinator_does_not_analyze(system, report):
    assert not issubclass(CoordinatorAgent, AnalystAgent)
    assert not hasattr(CoordinatorAgent, "analyze")
    source = inspect.getsource(inspect.getmodule(CoordinatorAgent))
    for module in ("technical_rules", "fundamental_models", "sentiment_metrics", "indicators", "lexicon", "evidence"):
        assert module not in source
    results = [m for m in system.bus.trace(report.request.id) if m.topic == "result"]
    assert {m.sender for m in results} == {a.name for a in (system.technical, system.fundamental, system.sentiment)}
    assert {m.receiver for m in results} == {"Koordynator"}


@pytest.mark.req("REQ015")
def test_researcher_normalizes_data_to_common_format(system):
    raw = make_prices("PKN.WA", n=100)
    messy = pd.concat([raw.iloc[::-1], raw.iloc[-3:]])
    messy.iloc[5, messy.columns.get_loc("volume")] = float("nan")
    from market_agents.testing.synthetic import make_fundamentals
    news = make_news("PKN.WA", 6) + make_news("PKN.WA", 6)
    news[0].body = "Treść   z odnośnikiem https://example.test/a   i spacjami"
    old = make_news("PKN.WA", 1)[0]
    old.title, old.published = "Bardzo stary artykuł", old.published - timedelta(days=400)
    b = system.researcher.normalizuj_dane("PKN.WA", "Orlen", messy, make_fundamentals(), news + [old])
    assert isinstance(b, MarketDataBundle)
    assert b.prices.index.is_monotonic_increasing and b.prices.index.is_unique
    assert not b.prices.isna().any().any() and (b.prices["volume"] >= 0).all()
    assert len(b.news) == len({n.title for n in b.news})
    assert all("http" not in n.body and "  " not in n.body for n in b.news)
    assert "Bardzo stary artykuł" not in {n.title for n in b.news}
    assert [n.published for n in b.news] == sorted((n.published for n in b.news), reverse=True)
    assert all(n.published.tzinfo is not None and n.lang for n in b.news)


@pytest.mark.req("REQ001")
def test_planning_by_rules_and_unknown_company(system):
    plan = system.coordinator.planuj_przebieg_analizy(AnalysisRequest(query="Analiza techniczna Orlenu, krótki termin"))
    assert plan.ticker == "PKN.WA" and plan.steps == ["technical"]
    with pytest.raises(ValueError):
        system.analyze("Jaka będzie pogoda jutro w Gdańsku?")


def _res(score, cov=1.0, agr=1.0, error=""):
    return AgentResult(agent="x", summary="", score=score, agreement=agr, coverage=cov, error=error)


@pytest.mark.req("REQ009", "REQ018")
def test_aggregation_uses_user_weights_and_ignores_unusable_results():
    res = {"technical": _res(1.0), "fundamental": _res(-1.0), "sentiment": _res(0.5, error="x")}
    score, w = EditorAgent.aggregate(res, ParamSet.defaults())
    assert score == 0.0 and set(w) == {"technical", "fundamental"} and sum(w.values()) == pytest.approx(1.0, abs=0.01)
    heavy = ParamSet({"aggregation.weight.technical": 3.0})
    assert EditorAgent.aggregate(res, heavy)[0] == pytest.approx(0.5)
    off = ParamSet({"aggregation.weight.technical": 0.0})
    assert EditorAgent.aggregate(res, off)[0] == -1.0


@pytest.mark.req("REQ009")
def test_aggregation_min_coverage_excludes_thin_analysis_and_reports_it():
    res = {"technical": _res(1.0, cov=1.0), "fundamental": _res(-1.0, cov=0.1)}
    p = ParamSet.defaults()
    score, w = EditorAgent.aggregate(res, p)
    assert w == {"technical": 1.0} and score == 1.0
    assert "fundamental" in EditorAgent.excluded(res, p)
    loose = ParamSet({"aggregation.min_coverage": 0.0})
    assert EditorAgent.aggregate(res, loose)[0] == 0.0 and not EditorAgent.excluded(res, loose)
    agr, cov = EditorAgent.quality(res, w, p)
    assert cov == pytest.approx(0.55) and agr == 1.0


@pytest.mark.req("REQ009")
def test_report_shows_overall_agreement_coverage_and_exclusions(system):
    with offline_world(fail={"fundamentals", "statements"}):
        r = system.analyze(QUERY)
    assert "fundamental" in r.extra["excluded"] and 0 < r.extra["overall_coverage"] < 1
    assert "Pominięto w bilansie łącznym" in r.markdown


@pytest.mark.req("REQ009")
def test_conflicts_between_opposite_analyses():
    res = {"technical": _res(0.8), "sentiment": _res(-0.7)}
    assert EditorAgent.conflicts(res, ParamSet.defaults())
    assert not EditorAgent.conflicts({"technical": _res(0.8), "sentiment": _res(0.6)}, ParamSet.defaults())
    assert Orientation.from_score(0.1, 0.2) is Orientation.MIXED and Orientation.from_score(-0.5, 0.2) is Orientation.NEGATIVE


@pytest.mark.req("NFR01", "REQ010")
@pytest.mark.parametrize("failing,expect", [("news", "Prasa"), ("fundamentals", "Fundamenty"),
                                            ("statements", "Sprawozdania")])
def test_single_source_failure_does_not_stop_analysis(system, failing, expect):
    with offline_world(fail={failing}):
        r = system.analyze(QUERY)
    assert r.results and r.overall_score is not None
    assert any(expect in w for w in r.warnings)


@pytest.mark.req("NFR01", "NFR04")
def test_unavailable_gpw_list_is_reported_as_unverified(system, tmp_path):
    with pytest.raises(ValueError, match="GPW"):
        MultiAgentSystem(sandbox_settings(tmp_path / "lista_dostepna")).analyze("Analiza", ticker="NVDA.WA")
    with offline_world(fail={"gpw"}):
        r = system.analyze(QUERY)
    assert any("nie została zweryfikowana" in w for w in r.warnings)


@pytest.mark.req("NFR01")
def test_missing_prices_stops_analysis_with_clear_error(system):
    with offline_world(fail={"prices"}):
        with pytest.raises(SourceError, match="notowań"):
            system.analyze(QUERY)


@pytest.mark.req("NFR01")
def test_failure_of_one_analyst_is_isolated(system, monkeypatch):
    def boom(self, ctx):
        raise RuntimeError("awaria testowa")
    monkeypatch.setattr(type(system.technical), "analyze", boom)
    r = system.analyze(QUERY)
    assert r.results["technical"].error and not r.results["fundamental"].error
    assert "technical" in r.extra["excluded"]

    def silent(self, ctx):
        raise TimeoutError()
    monkeypatch.setattr(type(system.technical), "analyze", silent)
    assert system.analyze(QUERY).results["technical"].error == "TimeoutError"


@pytest.mark.req("NFR03")
def test_own_processing_time_is_small(system):
    barrier = threading.Barrier(3, timeout=10)
    for agent in (system.technical, system.fundamental, system.sentiment):
        def together(ctx, original=agent.analyze):
            barrier.wait()
            return original(ctx)
        agent.analyze = together
    t0 = time.perf_counter()
    report = system.analyze(QUERY)
    assert time.perf_counter() - t0 < 15
    assert not barrier.broken
    assert len(report.results) == 3 and not any(r.error for r in report.results.values())


@pytest.mark.req("NFR04")
def test_only_gpw_companies_are_accepted(system):
    u = system.universe
    assert u.check("PKN.WA")[0]
    assert not u.check("AAPL")[0]
    assert not u.check("NVDA.WA")[0]
    assert not u.check("SAN.WA")[0]
    with pytest.raises(ValueError):
        system.analyze("Analiza", ticker="NVDA.WA")


@pytest.mark.req("REQ011")
def test_no_paid_service_is_required(settings, report):
    assert "social_sources" not in settings.data
    assert not any(r.used_llm for r in report.results.values())


@pytest.mark.req("REQ019")
def test_reports_contain_no_trading_recommendations(report):
    low = report.markdown.lower()
    assert not re.search(r"\b(kupuj|sprzedaj|silne kupuj|rekomendujemy|zalecamy kupno)\b", low)
    assert "nie formułujesz rekomendacji" in SYSTEM_PL.lower()
    assert report.overall_orientation in set(Orientation)


@pytest.mark.req("REQ018")
def test_every_parameter_has_a_basis_and_appears_in_report(report):
    assert REGISTRY
    for p in REGISTRY.values():
        assert p.basis in ("literatura recenzowana", "ustala użytkownik")
        if not p.editable:
            assert p.refs, f"parametr literaturowy bez źródła: {p.key}"
    assert "ustala użytkownik" in report.markdown or "literatura recenzowana" in report.markdown
    assert report.extra["parameters"] == ParamSet.defaults().values()


@pytest.mark.req("NFR06")
def test_trace_follows_designed_sequence_and_exports_diagram(system, report):
    trace = system.bus.trace(report.request.id)
    seq = sequence_of_topics(trace, include_quiet=False)
    topics = [t for _, _, t in seq]
    assert seq[0] == ("Użytkownik", "Koordynator", "query")
    for needed in ("plan", "request", "data", "context", "result", "report"):
        assert needed in topics
    assert topics.index("plan") < topics.index("data") < topics.index("result") < topics.index("report")
    assert sum(1 for t in topics if t == "result") == 3
    mm = to_mermaid(trace)
    assert mm.startswith("sequenceDiagram") and "Koordynator" in mm and "Redaktor" in mm


@pytest.mark.req("NFR02")
def test_same_data_gives_same_balance(system):
    a = system.analyze(QUERY)
    b = system.analyze(QUERY)
    assert a.overall_score == b.overall_score
    for k in a.results:
        assert a.results[k].score == b.results[k].score
        assert a.results[k].metrics.get("votes") == b.results[k].metrics.get("votes")


@pytest.mark.req("REQ018")
def test_parameter_descriptions_are_short_without_parentheses_and_references_exist():
    from market_agents.bibliography import REFS
    for p in REGISTRY.values():
        for text in (p.label, p.note, p.section):
            assert "(" not in text and ")" not in text, f"nawias w opisie parametru {p.key}: {text}"
        assert len(p.note) <= 160, f"zbyt długi opis parametru {p.key}"
        assert all(r in REFS for r in p.refs), f"brakująca pozycja bibliografii w {p.key}"
    for r in REFS.values():
        assert "(" not in r.short and r.kind == "peer"
        assert r.doi.startswith("10.") or r.id in {"mackinlay1997", "holm1979"}
