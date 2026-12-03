from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _tool():
    spec = importlib.util.spec_from_file_location("req_matrix", ROOT / "tools" / "req_matrix.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.req("REQ018")
def test_every_requirement_has_a_test_and_every_marker_a_requirement():
    tool = _tool()
    text, missing, unknown = tool.build()
    assert not missing, f"wymagania bez testu: {missing}"
    assert not unknown, f"testy wskazują nieistniejące wymagania: {unknown}"
    assert "BRAK" not in text
    reqs = tool.requirements()
    assert len(reqs) >= 27 and {"REQ001", "REQ019", "NFR01", "NFR08"} <= set(reqs)
