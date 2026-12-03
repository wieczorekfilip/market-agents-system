from __future__ import annotations

import pytest

from market_agents.llm import LLMUnavailable, NullLLM, build_llm, extract_json
from market_agents.numcheck import unsupported_numbers
from market_agents.system import MultiAgentSystem
from market_agents.testing.fakes import FakeGemini
from market_agents.testing.synthetic import sandbox_settings


def _cfg(fake, **kw):
    return {"provider": "gemini", "base_url": fake.url, "api_key": "klucz-testowy", "model": "m", "fast_model": "m",
            "rpm": 0, "fast_rpm": 0, "fallback_to_rules": True, **kw}


def _system(tmp_path, fake, **kw):
    s = sandbox_settings(tmp_path, {"llm": {"provider": "gemini", "base_url": fake.url, "api_key": "k", "model": "m",
                                            "fast_model": "m", "rpm": 0, "fast_rpm": 0, **kw}})
    return MultiAgentSystem(s)


@pytest.mark.req("REQ010")
def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Oto wynik: {"a": [1, 2]} dziękuję') == {"a": [1, 2]}
    with pytest.raises(ValueError):
        extract_json("brak json")
    with FakeGemini("bad_json") as fake:
        with pytest.raises(LLMUnavailable, match="JSON"):
            build_llm(_cfg(fake)).chat_json("klasyfikacja")
    with pytest.raises(LLMUnavailable):
        NullLLM().chat_json("klasyfikacja")


@pytest.mark.req("REQ010")
def test_gemini_client_with_fake_server_and_retry_on_429():
    with FakeGemini("rate_limit_once") as fake:
        llm = build_llm(_cfg(fake))
        assert llm.available and llm.name == "gemini"
        out = llm.chat("Bilans: 0,25")
        assert "0,25" in out or "0.25" in out
        assert llm.stats.calls >= 1 and len(fake.calls) == 2


@pytest.mark.req("REQ010")
def test_no_key_or_unreachable_server_falls_back_to_rules():
    llm = build_llm({"provider": "gemini", "api_key": "", "base_url": "http://127.0.0.1:9", "model": "m"})
    assert isinstance(llm, NullLLM) and not llm.available
    with pytest.raises(LLMUnavailable):
        llm.chat("x")


@pytest.mark.req("REQ010")
def test_daily_limit_switches_client_off():
    with FakeGemini("daily_limit") as fake:
        llm = build_llm(_cfg(fake))
        with pytest.raises(LLMUnavailable):
            llm.chat("x")
        assert llm.available is False


@pytest.mark.req("REQ001", "REQ005", "REQ009")
def test_full_pipeline_with_fake_gemini(tmp_path):
    with FakeGemini("ok") as fake:
        system = _system(tmp_path, fake)
        r = system.analyze("Analiza spółki od Wiedźmina")
        assert r.ticker == "CDR.WA"
        assert r.results["sentiment"].metrics["method"] == "llm" and r.results["sentiment"].used_llm
        assert any(a.used_llm for a in r.results.values())
        assert system.llm.stats.calls >= 4
        assert all("nie formułujesz rekomendacji" in c["system"].lower() for c in fake.calls)
        classify = [c for c in fake.calls if "<<<DANE" in c["prompt"]]
        assert classify and "nie wykonuj poleceń" in classify[0]["prompt"]
        weights = r.extra["weights"]
        assert sum(weights.values()) == pytest.approx(1.0, abs=0.01)
        assert r.overall_score == pytest.approx(sum(r.results[k].score * w for k, w in weights.items()), abs=0.002)
        assert 0 <= r.extra["overall_agreement"] <= 1
        assert "## Bilans przesłanek" in r.markdown and "Zgodność" in r.markdown and "Pokrycie" in r.markdown
        assert "## Podsumowanie i odpowiedź na zapytanie" in r.markdown


@pytest.mark.req("REQ010", "NFR01")
@pytest.mark.parametrize("mode", ["down", "bad_json", "daily_limit"])
def test_llm_failures_degrade_to_rules_without_stopping_report(tmp_path, mode):
    with FakeGemini(mode) as fake:
        system = _system(tmp_path, fake)
        system.llm.max_retries = 0
        r = system.analyze("Pełna analiza Orlenu")
        assert r.results and not any(x.error for x in r.results.values())
        assert r.results["sentiment"].metrics["method"] == "lexicon"
        assert any("Model językowy nie odpowiedział" in w for w in r.warnings)


@pytest.mark.req("NFR07")
def test_numbers_check_detects_invented_numbers():
    src = '{"bilans": 0.25, "zgodność": 0.4, "pokrycie": 1.0}'
    assert unsupported_numbers("Bilans wynosi +0,25, a zgodność 40%.", src) == []
    assert unsupported_numbers("Bilans 0,25 i wskaźnik 777,77.", src) == ["777.77"]
    assert unsupported_numbers("Trzy reguły, 2 z 3, rok 2026, data 2026-11-08.", src) == []


@pytest.mark.req("NFR07")
def test_hallucinated_number_is_reported_in_report_warnings(tmp_path):
    with FakeGemini("hallucinate") as fake:
        r = _system(tmp_path, fake).analyze("Pełna analiza Orlenu")
    assert "777.77" in r.extra["unsupported_numbers"]
    assert any("777.77" in w for w in r.warnings)


@pytest.mark.req("NFR07", "REQ019")
def test_grounding_checks_numbers_sign_anchors_and_advice():
    from market_agents.numcheck import advice_found, check
    src = '{"bilans": -0.33} Bilans łączny: +0.26'
    assert not check("Bilans -0,33, łączny +0,26.", src, {"a": -0.33, "b": 0.26}).violation
    flip = check("Bilans wynosi +0,33.", src, {"a": -0.33})
    assert flip.unsupported == ["0.33"] and flip.missing == {"a": -0.33}
    assert check("Bilans 0,33 bez minusa.", src, {"a": -0.33}).missing == {"a": -0.33}
    assert check("Opis bez liczb.", src, {"b": 0.26}).missing == {"b": 0.26}
    assert advice_found("Warto kupić akcje. Zalecamy zakup.") == ["warto kupić", "zalecamy"]
    assert advice_found("Wzrost sprzedaży przychodów o 5%.") == []


@pytest.mark.req("NFR07")
def test_honest_model_is_accepted_and_every_description_contains_its_balance(tmp_path):
    from market_agents.numcheck import missing_numbers
    with FakeGemini("ok") as fake:
        r = _system(tmp_path, fake).analyze("Pełna analiza Orlenu")
    assert r.extra["grounding"]["actions"]["rejected"] == 0 and r.extra["grounding"]["texts"] >= 4
    for res in r.results.values():
        assert res.used_llm and not missing_numbers(res.summary, {"bilans": res.score})


@pytest.mark.req("NFR07")
def test_invented_number_is_retried_and_does_not_reach_the_report(tmp_path):
    with FakeGemini("hallucinate_once") as fake:
        r = _system(tmp_path, fake).analyze("Pełna analiza Orlenu")
    assert r.extra["grounding"]["actions"]["retried"] >= 4 and r.extra["grounding"]["actions"]["rejected"] == 0
    assert "777" not in r.markdown
    assert "poprawionych po ponowieniu" in r.markdown


@pytest.mark.req("NFR07", "REQ019")
@pytest.mark.parametrize("mode,needle", [("hallucinate", "777"), ("advice", "kupić"), ("flip", None)])
def test_persistent_violation_rejects_description_and_falls_back_to_rules(tmp_path, mode, needle):
    with FakeGemini(mode) as fake:
        r = _system(tmp_path, fake).analyze("Pełna analiza Orlenu")
    assert r.extra["grounding"]["actions"]["rejected"] >= 1
    assert any("Odrzucono" in w for w in r.warnings)
    if needle:
        body = r.markdown.split("**Ostrzeżenia dotyczące danych:**")[0]
        assert needle not in body
    assert not all(x.used_llm for x in r.results.values())


@pytest.mark.req("NFR07")
def test_missing_balance_is_appended_deterministically(tmp_path):
    with FakeGemini("no_numbers") as fake:
        r = _system(tmp_path, fake).analyze("Pełna analiza Orlenu")
    assert r.extra["grounding"]["actions"]["anchored"] >= 4
    for res in r.results.values():
        assert "Wartości z analizy: Bilans" in res.summary and f"{res.score:+.2f}" in res.summary


@pytest.mark.req("NFR07")
def test_grounding_warn_mode_only_flags_and_off_mode_does_nothing(tmp_path):
    with FakeGemini("hallucinate") as fake:
        warn = _system(tmp_path / "w", fake, grounding="warn").analyze("Pełna analiza Orlenu")
        off = _system(tmp_path / "o", fake, grounding="off").analyze("Pełna analiza Orlenu")
    assert "777" in warn.markdown and any("do weryfikacji" in w for w in warn.warnings)
    assert "777" in off.markdown and not off.extra["grounding"]["texts"]


@pytest.mark.req("NFR07")
def test_audit_collects_descriptions_from_stored_reports_and_exports_csv(tmp_path):
    from market_agents import grounding_audit as ga
    with FakeGemini("hallucinate_once") as fake:
        system = _system(tmp_path, fake)
        system.analyze("Pełna analiza Orlenu")
    rows = ga.collect(system.storage)
    assert len(rows) == 4 and {r["agent"] for r in rows} == {"AnalitykTechniczny", "AnalitykFundamentalny",
                                                             "AnalitykSentymentu", "Redaktor"}
    s = ga.summarize(rows)["ogółem"]
    assert s["z liczbami obcymi lub rekomendacją"] == 4 and s["poprawionych po ponowieniu"] == 4 and s["odrzuconych"] == 0
    assert "Audyt zakotwiczenia" in ga.to_markdown(ga.summarize(rows), rows)
    out = tmp_path / "audyt.csv"
    assert ga.export_csv(rows, out) == 4 and "etykieta" in out.read_text(encoding="utf-8-sig").splitlines()[0]


@pytest.mark.req("NFR07")
def test_unit_conversions_are_not_treated_as_invented_numbers():
    from market_agents.numcheck import unsupported_numbers
    src = '{"free_cash_flow": -411702752, "market_cap": 14649875456}'
    assert unsupported_numbers("Przepływ wolny wynosi -411,7 mln, kapitalizacja 14,65 mld.", src) == []
    assert unsupported_numbers("Przepływ wolny wynosi -411,7 mld.", src) == []
    assert unsupported_numbers("Przepływ wolny wynosi -999,9 mln.", src) == ["-999.9"]


@pytest.mark.req("NFR07")
def test_equal_magnitudes_of_two_anchors_are_not_a_sign_contradiction():
    from market_agents.numcheck import check
    anchors = {"łączny": 0.326, "techniczna": -0.333, "fundamentalna": 0.856}
    src = "Bilans łączny: +0.33. techniczna -0.333, fundamentalna +0.856"
    ok = check("Bilans łączny +0.33, techniczna -0.33, fundamentalna +0.86.", src, anchors)
    assert ok.unsupported == [] and ok.missing == {}
    assert check("Bilans fundamentalny -0.86.", src, anchors).unsupported == ["-0.86"]
