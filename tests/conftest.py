from __future__ import annotations

import pytest

from market_agents.models import AgentContext, AnalysisPlan, AnalysisRequest
from market_agents.system import MultiAgentSystem
from market_agents.testing.synthetic import make_bundle, offline_world, sandbox_settings


def pytest_configure(config):
    config.addinivalue_line("markers", "req(*ids): wymagania (REQ/NFR) weryfikowane przez test")


@pytest.fixture(autouse=True)
def world():
    with offline_world():
        yield


@pytest.fixture
def settings(tmp_path):
    return sandbox_settings(tmp_path)


@pytest.fixture
def system(settings):
    return MultiAgentSystem(settings)


@pytest.fixture
def make_ctx():
    def _make(ticker="PKN.WA", steps=("technical", "fundamental", "sentiment"), **bundle_kw):
        req = AnalysisRequest(query="test", ticker=ticker, horizon="średni")
        plan = AnalysisPlan(request_id=req.id, ticker=ticker, company_name=ticker, steps=list(steps))
        ctx = AgentContext(request=req, plan=plan)
        ctx.data = make_bundle(ticker, **bundle_kw)
        return ctx
    return _make
