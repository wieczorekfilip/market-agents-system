from __future__ import annotations

import logging

from .agents.coordinator import CoordinatorAgent
from .agents.editor import EditorAgent
from .agents.fundamental import FundamentalAnalystAgent
from .agents.monitor import MonitorAgent
from .agents.researcher import ResearcherAgent
from .agents.sector import SectorAgent
from .agents.sentiment import SentimentAnalystAgent
from .agents.technical import TechnicalAnalystAgent
from .bus import MessageBus
from .config import Settings, load_settings
from .gpw import GpwUniverse
from .llm import LLMClient, build_llm
from .models import AnalysisRequest, Report
from .notify import Notifier
from .params import load_saved
from .storage import Storage


class MultiAgentSystem:
    def __init__(self, settings=None, llm=None):
        self.settings = settings or load_settings()
        saved = load_saved(self.settings.storage.get("parameters_path", "./data/parameters.json"))
        self.settings.raw.setdefault("parameters", {}).update(saved)
        logging.basicConfig(level=self.settings.logging.get("level", "INFO"),
                            format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
        self.llm = llm or build_llm(self.settings.llm)
        self.bus = MessageBus()
        self.storage = Storage(self.settings.storage["db_path"])
        self.notifier = Notifier(self.settings.notifications, self.settings.storage.get("notification_settings_path"))

        args = (self.settings, self.llm, self.bus)
        self.researcher = ResearcherAgent(*args)
        self.technical = TechnicalAnalystAgent(*args)
        self.fundamental = FundamentalAnalystAgent(*args)
        self.sentiment = SentimentAnalystAgent(*args)
        self.editor = EditorAgent(*args)
        self.coordinator = CoordinatorAgent(
            *args, researcher=self.researcher,
            analysts={"technical": self.technical, "fundamental": self.fundamental,
                      "sentiment": self.sentiment},
            editor=self.editor, storage=self.storage)
        self.universe = GpwUniverse(self.settings)
        self.sector = SectorAgent(*args, researcher=self.researcher, universe=self.universe,
                                  storage=self.storage)
        self.coordinator.universe = self.universe
        self.coordinator.sector_agent = self.sector
        self.monitor = MonitorAgent(*args, researcher=self.researcher,
                                    coordinator=self.coordinator, notifier=self.notifier,
                                    storage=self.storage)

    @property
    def agents(self):
        return [self.coordinator, self.researcher, self.technical, self.fundamental,
                self.sentiment, self.editor, self.monitor, self.sector]

    def analyze(self, query, ticker="", horizon="", progress=None):
        req = AnalysisRequest(query=query, ticker=ticker, horizon=horizon or "")
        return self.coordinator.handle(req, progress)

    def status(self):
        return {
            "llm": self.llm.health(),
            "llm_usage": self.llm.stats.as_dict(),
            "data_source": "Yahoo Finance",
            "monitor": {"running": self.monitor.running, "cycles": self.monitor.cycles,
                        "last_cycle": self.monitor.last_cycle.isoformat() if self.monitor.last_cycle else None,
                        "watchlist": self.settings.monitor["watchlist"]},
            "agents": [{"name": a.name, "role": a.role} for a in self.agents],
        }
