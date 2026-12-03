from __future__ import annotations

import json
import time

import pytest
from starlette.testclient import TestClient

from market_agents import snapshot, technical_rules as rules
from market_agents.api import create_app
from market_agents.fundamental_models import ratio_votes, statement_votes
from market_agents.params import ParamSet
from market_agents.report_style import render_body
from market_agents.system import MultiAgentSystem
from market_agents.testing.synthetic import make_bundle, make_prices, offline_world, sandbox_settings

SHOCK = {"last_shock": -0.10, "last_volume_mult": 5.0}


@pytest.mark.req("REQ007")
def test_detect_flags_shock_and_ignores_calm_market(system):
    calm = make_prices("PKN.WA", n=200)
    assert system.monitor.detect("PKN.WA", calm) is None
    ev = system.monitor.detect("PKN.WA", make_prices("PKN.WA", n=200, **SHOCK))
    assert ev is not None and ev.kind in {"price_drop", "gap"} and ev.severity in {"medium", "high"}
    assert ev.price_change_pct < -5 and ev.volume_ratio > 3


@pytest.mark.req("REQ007", "REQ008")
def test_event_triggers_analysis_notification_and_storage(settings):
    with offline_world(price_kw=SHOCK):
        system = MultiAgentSystem(settings)
        events = system.monitor.run_cycle()
        assert {e.ticker for e in events} == {"PKN.WA", "PKO.WA"}
        reports = system.storage.list_reports()
        assert len(reports) == 2 and all(r["trigger"] == "monitor" for r in reports)
        assert all(e["report_id"] for e in system.storage.list_events())
        sent = list(system.notifier.recent)
        assert len(sent) == 4
        assert all(n["delivery"] == {"console": "ok"} for n in sent)
        assert system.monitor.run_cycle() == []


@pytest.mark.req("REQ016")
def test_monitor_runs_independently_and_cyclically(settings):
    settings.monitor["interval_s"] = 1
    with offline_world():
        system = MultiAgentSystem(settings)
        system.monitor.start()
        try:
            time.sleep(2.6)
            assert system.monitor.running and system.monitor.cycles >= 2
        finally:
            system.monitor.stop()
        assert not system.monitor.running


@pytest.mark.req("NFR08", "REQ007")
def test_alert_state_survives_restart(settings):
    with offline_world(price_kw=SHOCK):
        first = MultiAgentSystem(settings)
        assert len(first.monitor.run_cycle()) == 2
        second = MultiAgentSystem(settings)
        assert second.monitor.run_cycle() == []


def _client(settings, **over):
    s = sandbox_settings(settings.storage["reports_dir"] + "_api", over) if over else settings
    return TestClient(create_app(s)), s


def _wait(client, job_id, headers=None, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        job = client.get(f"/api/jobs/{job_id}", headers=headers or {}).json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.1)
    raise AssertionError("zadanie nie zakończyło się")


@pytest.mark.req("REQ001", "REQ012")
def test_api_analysis_flow(settings):
    client, _ = _client(settings)
    job = client.post("/api/analyze", json={"query": "Analiza techniczna Orlenu"}).json()
    done = _wait(client, job["id"])
    assert done["status"] == "done"
    rep = client.get(f"/api/reports/{done['report_id']}").json()
    assert rep["ticker"] == "PKN.WA" and "<table" in rep["html"]
    assert client.get("/api/reports").json()[0]["id"] == done["report_id"]
    assert client.get(f"/api/reports/{done['report_id']}/trace").json()
    mm = client.get(f"/api/reports/{done['report_id']}/trace.mmd")
    assert mm.status_code == 200 and mm.text.startswith("sequenceDiagram")
    assert client.get("/api/reports/nie-ma").status_code == 404
    assert client.get("/api/prices/PKN.WA?days=50").json()["dates"]
    assert client.get("/api/prices/NVDA.WA").status_code == 422
    restarted, _ = _client(settings)
    assert restarted.get("/api/reports").json()[0]["id"] == done["report_id"]
    assert restarted.get(f"/api/reports/{done['report_id']}/trace").json()


@pytest.mark.req("REQ018")
def test_parameters_api_reads_registry_and_saves_user_values(settings):
    client, s = _client(settings)
    data = client.get("/api/parameters").json()
    assert data["counts"]["total"] == data["counts"]["user"] + data["counts"]["literature"]
    ok = client.put("/api/parameters", json={"values": {"aggregation.neutral_zone": 0.35}})
    assert ok.status_code == 200
    assert s.params.get("aggregation.neutral_zone") == 0.35
    assert client.put("/api/parameters", json={"values": {"technical.sma_trend.window": 100}}).status_code == 422
    assert client.put("/api/parameters", json={"values": {"aggregation.neutral_zone": 5}}).status_code == 422
    assert client.put("/api/parameters", json={"values": {"nie.ma": 1}}).status_code == 422
    client.post("/api/parameters/reset")
    assert s.params.get("aggregation.neutral_zone") == 0.2


@pytest.mark.req("NFR05")
def test_api_requires_key_when_configured(settings):
    client, _ = _client(settings, api={"key": "tajne"})
    assert client.get("/api/status").status_code == 401
    assert client.get("/api/status", headers={"X-API-Key": "zle"}).status_code == 401
    assert client.get("/api/status", headers={"X-API-Key": "tajne"}).status_code == 200
    assert client.post("/api/analyze", json={"query": "Analiza Orlenu"}).status_code == 401
    assert client.get("/").status_code == 200


@pytest.mark.req("NFR05")
def test_external_content_cannot_inject_html_into_report():
    html = render_body("# T\n\n<script>alert(1)</script> [x](javascript:alert(1)) <img src=x onerror=alert(1)>")
    assert "<script" not in html.lower() and "javascript:" not in html.lower() and "<img" not in html.lower()


@pytest.mark.req("NFR02")
def test_snapshot_roundtrip_preserves_bundle(tmp_path):
    b = make_bundle("PKN.WA")
    snapshot.save_bundle(b, tmp_path)
    back = snapshot.load_bundle(tmp_path, "PKN.WA")
    assert back.fetched_at == b.fetched_at and len(back.prices) == len(b.prices)
    assert abs(float(back.prices["close"].iloc[-1]) - float(b.prices["close"].iloc[-1])) < 1e-9
    assert back.fundamentals == b.fundamentals and set(back.statements) == {"income", "balance", "cashflow"}
    assert [n.id for n in back.news] == [n.id for n in b.news] and back.news[0].published == b.news[0].published
    p = ParamSet.defaults()
    for compute in (lambda x: rules.evaluate(x.prices, p), lambda x: ratio_votes(x.fundamentals, p),
                    lambda x: statement_votes(x.statements, p)[0]):
        assert [(v.key, v.vote) for v in compute(back)] == [(v.key, v.vote) for v in compute(b)]
    with pytest.raises(snapshot.SnapshotMissing):
        snapshot.load_bundle(tmp_path, "CDR.WA")


@pytest.mark.req("NFR02", "NFR01")
def test_replay_reproduces_results_without_network(tmp_path):
    rec = sandbox_settings(tmp_path / "a", {"data": {"record_dir": str(tmp_path / "snap")}})
    q = "Pełna analiza Orlenu"
    original = MultiAgentSystem(rec).analyze(q)
    assert (tmp_path / "snap" / "PKN.WA" / "meta.json").is_file()
    rep = sandbox_settings(tmp_path / "b", {"data": {"replay_dir": str(tmp_path / "snap")}})
    every_source = {"prices", "fundamentals", "statements", "news"}
    with offline_world(fail=every_source):
        replayed = MultiAgentSystem(rep).analyze(q)
    assert replayed.overall_score == original.overall_score
    for k in original.results:
        assert replayed.results[k].score == original.results[k].score
        assert replayed.results[k].metrics.get("votes") == original.results[k].metrics.get("votes")
    assert "migawka" in replayed.markdown


@pytest.mark.req("REQ001", "REQ009")
def test_sector_report_ranks_companies_with_common_aggregation(system):
    r = system.analyze("Przeprowadź analizę banków i porównaj je.")
    assert r.ticker == "SEKTOR:banki" and len(r.extra["ranking"]) == 3
    scores = [x["overall"] for x in r.extra["ranking"]]
    assert scores == sorted(scores, reverse=True)
    assert "Zestawienie spółek według bilansu przesłanek" in r.markdown and "Mediana sektora" in r.markdown
    assert "względem sektora" not in r.markdown


@pytest.mark.req("REQ001")
def test_cli_analyze_and_trace(settings, tmp_path, capsys):
    import yaml
    from market_agents.cli import main
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(settings.raw), encoding="utf-8")
    assert main(["--config", str(cfg), "analyze", "Analiza techniczna Orlenu", "--no-llm", "--json"]) == 0
    out = capsys.readouterr().out
    rid = json.loads(out)["id"]
    assert main(["--config", str(cfg), "trace", rid]) == 0
    assert "sequenceDiagram" in capsys.readouterr().out
    assert main(["--config", str(cfg), "analyze", "Pogoda w Gdańsku", "--no-llm"]) == 2


