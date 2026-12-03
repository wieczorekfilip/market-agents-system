from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import pandas as pd


def utcnow():
    return datetime.now(timezone.utc)


def new_id():
    return uuid.uuid4().hex[:12]


class Orientation(str, Enum):
    POSITIVE = "przewaga przesłanek pozytywnych"
    MIXED = "układ mieszany"
    NEGATIVE = "przewaga przesłanek negatywnych"

    @classmethod
    def from_score(cls, score, neutral_zone=0.2):
        if score >= neutral_zone and score > 0:
            return cls.POSITIVE
        if score <= -neutral_zone and score < 0:
            return cls.NEGATIVE
        return cls.MIXED


class Trigger(str, Enum):
    USER = "user"
    MONITOR = "monitor"


@dataclass
class TextItem:
    id: str
    source: str
    kind: str
    title: str
    body: str
    url: str = ""
    author: str = ""
    published: datetime | None = None
    lang: str = ""

    @property
    def text(self):
        return f"{self.title}. {self.body}".strip(". ")


@dataclass
class Fundamentals:
    ticker: str
    name: str = ""
    sector: str = ""
    currency: str = ""
    market_cap: float | None = None
    pe: float | None = None
    forward_pe: float | None = None
    pb: float | None = None
    ps: float | None = None
    ev_ebitda: float | None = None
    roe: float | None = None
    roa: float | None = None
    net_margin: float | None = None
    operating_margin: float | None = None
    revenue_growth: float | None = None
    earnings_growth: float | None = None
    debt_to_equity: float | None = None
    current_ratio: float | None = None
    dividend_yield: float | None = None
    free_cash_flow: float | None = None
    source: str = ""

    def available(self):
        return {k: v for k, v in asdict(self).items() if v not in (None, "")}


@dataclass
class MarketDataBundle:
    ticker: str
    name: str
    prices: pd.DataFrame
    fundamentals: Fundamentals
    statements: dict = field(default_factory=dict)
    news: list[TextItem] = field(default_factory=list)
    sources: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    fetched_at: datetime = field(default_factory=utcnow)

    @property
    def last_close(self):
        if self.prices is None or self.prices.empty:
            return None
        return float(self.prices["close"].iloc[-1])


@dataclass
class AnalysisRequest:
    query: str
    ticker: str = ""
    company_name: str = ""
    trigger: Trigger = Trigger.USER
    event: "MarketEvent | None" = None
    analyses: list[str] = field(default_factory=lambda: ["technical", "fundamental", "sentiment"])
    horizon: str = ""
    id: str = field(default_factory=new_id)
    created_at: datetime = field(default_factory=utcnow)


@dataclass
class AnalysisPlan:
    request_id: str
    ticker: str
    company_name: str
    steps: list[str]
    focus: str = ""
    rationale: str = ""
    planned_by: str = "rules"


@dataclass
class AgentContext:
    request: AnalysisRequest
    plan: AnalysisPlan
    data: MarketDataBundle | None = None
    results: dict[str, "AgentResult"] = field(default_factory=dict)


@dataclass
class AgentResult:
    agent: str
    summary: str
    score: float = 0.0
    agreement: float = 0.0
    coverage: float = 0.0
    orientation: Orientation = Orientation.MIXED
    metrics: dict[str, Any] = field(default_factory=dict)
    findings: list[str] = field(default_factory=list)
    alerts: list[str] = field(default_factory=list)
    charts: list[str] = field(default_factory=list)
    used_llm: bool = False
    duration_s: float = 0.0
    error: str = ""

    def to_dict(self):
        d = asdict(self)
        d["orientation"] = self.orientation.value
        return d


@dataclass
class Report:
    id: str
    request: AnalysisRequest
    ticker: str
    company_name: str
    title: str
    markdown: str
    overall_score: float
    overall_orientation: Orientation
    results: dict[str, AgentResult]
    charts: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=utcnow)
    path: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return {
            "id": self.id,
            "request_id": self.request.id,
            "query": self.request.query,
            "trigger": self.request.trigger.value,
            "ticker": self.ticker,
            "company_name": self.company_name,
            "title": self.title,
            "markdown": self.markdown,
            "overall_score": self.overall_score,
            "overall_orientation": self.overall_orientation.value,
            "results": {k: v.to_dict() for k, v in self.results.items()},
            "charts": self.charts,
            "warnings": self.warnings,
            "created_at": self.created_at.isoformat(),
            "path": self.path,
            "extra": self.extra,
        }


@dataclass
class MarketEvent:
    ticker: str
    kind: str
    description: str
    severity: str
    price_change_pct: float = 0.0
    zscore: float = 0.0
    volume_ratio: float = 0.0
    id: str = field(default_factory=new_id)
    detected_at: datetime = field(default_factory=utcnow)

    def to_dict(self):
        d = asdict(self)
        d["detected_at"] = self.detected_at.isoformat()
        return d
