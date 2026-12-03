from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from market_agents.api import create_app
from market_agents.notify import CHANNELS, Notifier
from market_agents.system import MultiAgentSystem
from market_agents.testing.synthetic import offline_world

SHOCK = {"last_shock": -0.10, "last_volume_mult": 5.0}
SECRET = "TAJNY-TOKEN-123"


class FakeWebhook:
    def __init__(self, status=204):
        self.received: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.received.append(json.loads(body))
                self.send_response(status)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/hooks/{SECRET}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def _notifier(settings):
    return Notifier(settings.notifications, settings.storage["notification_settings_path"])


@pytest.mark.req("REQ008")
def test_only_selected_notification_methods_are_used(settings, capsys):
    n = _notifier(settings)
    with FakeWebhook() as hook:
        n.configure(["console"], hook.url)
        item = n.notify("Zdarzenie", "treść")
        assert item["delivery"] == {"console": "ok"}
        assert "Zdarzenie" in capsys.readouterr().out and not hook.received
        n.configure(["webhook"])
        assert n.notify("Drugie", "treść")["delivery"] == {"webhook": "ok"}
    assert "Drugie" not in capsys.readouterr().out
    assert len(hook.received) == 1 and "Drugie" in hook.received[0]["content"]


@pytest.mark.req("REQ008")
def test_chosen_method_survives_restart_and_overrides_config(settings):
    assert _notifier(settings).channels == {"console"}
    _notifier(settings).configure(["console", "webhook"], "https://ntfy.sh/test-market-agents")
    restarted = _notifier(settings)
    assert restarted.channels == {"console", "webhook"} and restarted.webhook_url.startswith("https://ntfy.sh/")
    Path(settings.storage["notification_settings_path"]).write_text("{uszkodzony", encoding="utf-8")
    assert _notifier(settings).channels == {"console"}


@pytest.mark.req("REQ008")
def test_without_external_method_notification_stays_in_panel(settings):
    n = _notifier(settings)
    n.configure([])
    assert n.notify("Tylko panel", "x")["delivery"] == {}
    assert n.recent[0]["title"] == "Tylko panel"
    assert _notifier(settings).channels == set()


@pytest.mark.req("REQ008")
@pytest.mark.parametrize("channels,url", [
    (["sms"], None),
    (["webhook"], None),
    (["webhook"], ""),
])
def test_invalid_selection_is_rejected_and_changes_nothing(settings, channels, url):
    n = _notifier(settings)
    with pytest.raises(ValueError):
        n.configure(channels, url)
    assert n.channels == {"console"} and not Path(settings.storage["notification_settings_path"]).exists()


@pytest.mark.req("NFR05")
@pytest.mark.parametrize("url", ["http://przyklad.pl/hook", "ftp://przyklad.pl/x", "file:///etc/passwd", "discord.com/api"])
def test_webhook_address_must_use_https(settings, url):
    with pytest.raises(ValueError, match="https"):
        _notifier(settings).configure(["webhook"], url)


@pytest.mark.req("REQ008")
def test_webhook_receives_message_and_failure_does_not_block_other_methods(settings, caplog):
    n = _notifier(settings)
    with FakeWebhook() as hook:
        n.configure(["webhook"], hook.url)
        assert n.notify("Alert PKN", "spadek 10%")["delivery"] == {"webhook": "ok"}
    assert "Alert PKN" in hook.received[0]["content"] and "spadek 10%" in hook.received[0]["text"]
    with FakeWebhook(status=500) as broken, caplog.at_level(logging.WARNING):
        n.configure(["console", "webhook"], broken.url)
        delivery = n.notify("Alert", "x")["delivery"]
    assert delivery == {"console": "ok", "webhook": "błąd: HTTP 500"}
    gone = n.notify("Alert", "x")["delivery"]
    assert gone["console"] == "ok" and gone["webhook"].startswith("błąd: ")
    assert SECRET not in json.dumps([delivery, gone]) and SECRET not in caplog.text


@pytest.mark.req("REQ008")
def test_monitor_event_is_sent_with_the_selected_method(settings, capsys):
    with offline_world(price_kw=SHOCK), FakeWebhook() as hook:
        system = MultiAgentSystem(settings)
        system.notifier.configure(["webhook"], hook.url)
        capsys.readouterr()
        assert len(system.monitor.run_cycle()) == 2
    assert len(hook.received) == 4
    assert "Zdarzenie rynkowe" not in capsys.readouterr().out


@pytest.mark.req("REQ008", "NFR05")
def test_notification_settings_api_selects_method_and_hides_address(settings):
    client = TestClient(create_app(settings))
    data = client.get("/api/notifications/settings").json()
    assert [c["id"] for c in data["available"]] == list(CHANNELS) == ["console", "webhook"]
    assert data["channels"] == ["console"] and not data["webhook_configured"]

    url = f"https://discord.com/api/webhooks/1/{SECRET}"
    put = client.put("/api/notifications/settings", json={"channels": ["webhook", "console"], "webhook_url": url})
    assert put.status_code == 200 and put.json()["webhook_host"] == "discord.com"
    for response in (put, client.get("/api/notifications/settings")):
        assert SECRET not in response.text
    assert client.put("/api/notifications/settings", json={"channels": ["webhook"]}).json()["webhook_configured"]

    bad = client.put("/api/notifications/settings", json={"channels": ["webhook"], "webhook_url": "http://zly.example/x"})
    assert bad.status_code == 422 and "https" in bad.json()["detail"]
    assert client.put("/api/notifications/settings", json={"channels": ["sms"]}).status_code == 422
    assert client.get("/api/notifications/settings").json()["channels"] == ["webhook"]

    client.put("/api/notifications/settings", json={"channels": ["console"], "webhook_url": ""})
    assert client.post("/api/notifications/test").json() == {"delivery": {"console": "ok"}}
    latest = client.get("/api/notifications").json()[0]
    assert latest["title"] == "Test powiadomień" and latest["delivery"] == {"console": "ok"}


@pytest.mark.req("NFR05")
def test_notification_settings_require_api_key_when_it_is_set(tmp_path):
    from market_agents.testing.synthetic import sandbox_settings
    client = TestClient(create_app(sandbox_settings(tmp_path, {"api": {"key": "sekret"}})))
    assert client.put("/api/notifications/settings", json={"channels": []}).status_code == 401
    assert client.post("/api/notifications/test").status_code == 401
    assert client.get("/api/notifications/settings", headers={"X-API-Key": "sekret"}).status_code == 200
