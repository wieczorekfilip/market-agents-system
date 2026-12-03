from __future__ import annotations

import hashlib
import re
import time
from datetime import datetime, timedelta, timezone

import pandas as pd

from .. import snapshot
from ..data import sources
from ..data.sources import DiskCache, SourceError
from ..models import AgentContext, Fundamentals, MarketDataBundle, TextItem
from ..tickers import display_name, search_terms
from .base import Agent


def describe_bundle(b):
    p = b.prices
    return {
        "ticker": b.ticker, "name": b.name, "sources": b.sources, "warnings": b.warnings,
        "prices": {"sessions": len(p), "from": str(p.index[0].date()) if len(p) else None,
                   "to": str(p.index[-1].date()) if len(p) else None, "last_close": b.last_close,
                   "first_rows": p.head(3).round(4).reset_index().astype(str).to_dict("records"),
                   "last_rows": p.tail(5).round(4).reset_index().astype(str).to_dict("records")},
        "fundamentals": b.fundamentals.available(),
        "statements": {name: {"periods": [str(c.date()) for c in df.columns], "rows": int(len(df))}
                       for name, df in (b.statements or {}).items()},
        "news": [{"title": n.title, "source": n.source, "published": str(n.published), "url": n.url,
                  "body": n.body} for n in b.news],
    }


class ResearcherAgent(Agent):
    name = "Researcher"
    role = "Pozyskiwanie danych giełdowych, fundamentalnych i prasowych"

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        d = self.settings.data
        self.cache = DiskCache(d["cache_dir"], int(d["cache_ttl_min"]))

    def run(self, ctx):
        cid = ctx.request.id
        self.send("Koordynator", "ack", {"status": "start"}, cid)
        t0 = time.perf_counter()
        ticker = ctx.plan.ticker
        name = ctx.plan.company_name or display_name(ticker)
        warnings = []
        used = {}

        replay = self.settings.data.get("replay_dir")
        if replay:
            try:
                bundle = snapshot.load_bundle(replay, ticker)
            except snapshot.SnapshotMissing as exc:
                raise SourceError(str(exc)) from exc
            bundle.name = name or bundle.name
            horizon = bundle.fetched_at - timedelta(days=int(self.params.get("data.text_window_days")))
            bundle.news = [it for it in bundle.news if not it.published or
                           (it.published if it.published.tzinfo else it.published.replace(tzinfo=timezone.utc)) >= horizon]
            digest = describe_bundle(bundle)
            digest["seconds"] = round(time.perf_counter() - t0, 2)
            self.send("Koordynator", "data", digest, cid)
            return bundle

        prices, used["notowania"] = self.pobierz_dane_gieldowe(ticker, warnings)
        fundamentals = Fundamentals(ticker=ticker, name=name)
        statements = {}
        if "fundamental" in ctx.plan.steps:
            fundamentals, used["fundamenty"] = self.pobierz_dane_fundamentalne(ticker, name, warnings)
            statements, used["sprawozdania"] = self.pobierz_sprawozdania(ticker, warnings)
        news = []
        if "sentiment" in ctx.plan.steps:
            news, used["prasa"] = self.pobierz_dane_prasowe(ticker, name, warnings)

        bundle = self.normalizuj_dane(ticker, name, prices, fundamentals, news)
        bundle.statements = statements
        bundle.sources, bundle.warnings = used, warnings
        record = self.settings.data.get("record_dir")
        if record:
            snapshot.save_bundle(bundle, record)
        digest = describe_bundle(bundle)
        digest["seconds"] = round(time.perf_counter() - t0, 2)
        self.send("Koordynator", "data", digest, cid)
        return bundle

    def pobierz_dane_gieldowe(self, ticker, warnings,
                              days=None):
        days = days or int(self.params.get("data.history_days"))
        replay = self.settings.data.get("replay_dir")
        if replay:
            try:
                return snapshot.load_prices(replay, ticker), "migawka"
            except snapshot.SnapshotMissing as exc:
                raise SourceError(str(exc)) from exc
        key = f"prices:yahoo:{ticker}:{days}:{datetime.now():%Y%m%d%H}"
        cached = self.cache.get(key)
        if cached is not None:
            return cached, "yahoo"
        try:
            df = sources.fetch_prices_yahoo(ticker, days)
        except SourceError as exc:
            warnings.append(f"Notowania – {exc}")
            raise SourceError(f"Brak notowań dla {ticker}: " + "; ".join(warnings)) from exc
        self.cache.set(key, df)
        return df, "yahoo"

    def pobierz_dane_fundamentalne(self, ticker, name,
                                   warnings):
        key = f"fund:yahoo:{ticker}:{datetime.now():%Y%m%d}"
        cached = self.cache.get(key)
        if cached is not None:
            return cached, "yahoo"
        try:
            f = sources.fetch_fundamentals_yahoo(ticker)
        except SourceError as exc:
            warnings.append(f"Fundamenty – {exc}")
            return Fundamentals(ticker=ticker, name=name), "brak"
        f.name = f.name or name
        self.cache.set(key, f)
        return f, "yahoo"

    def pobierz_sprawozdania(self, ticker, warnings):
        key = f"stmt:yahoo:{ticker}:{datetime.now():%Y%m%d}"
        cached = self.cache.get(key)
        if cached is not None:
            return cached, "yahoo"
        try:
            st = sources.fetch_statements_yahoo(ticker)
        except SourceError as exc:
            warnings.append(f"Sprawozdania – {exc}")
            return {}, "brak"
        self.cache.set(key, st)
        return st, "yahoo"

    def pobierz_dane_prasowe(self, ticker, name,
                             warnings):
        d = self.settings.data
        if not d.get("news_feeds"):
            return [], "brak"
        key = f"news:{ticker}:{datetime.now():%Y%m%d%H}"
        cached = self.cache.get(key)
        if cached is not None:
            return cached, "rss"
        query = f'"{name}"' if name and name != ticker else ticker.split(".")[0]
        try:
            items = sources.fetch_news_rss(d["news_feeds"], query, search_terms(ticker, name),
                                           int(d["max_news"]))
        except SourceError as exc:
            warnings.append(f"Prasa – {exc}")
            return [], "brak"
        self.cache.set(key, items)
        return items, "rss"

    def normalizuj_dane(self, ticker, name, prices,
                        fundamentals, news,
                        now=None):
        p = prices[~prices.index.duplicated(keep="last")].sort_index()
        p = p[p["close"] > 0]
        p["volume"] = p["volume"].fillna(0).clip(lower=0)
        for col in ("open", "high", "low"):
            p[col] = p[col].fillna(p["close"])
        p = p.astype(float)

        now = now or datetime.now(timezone.utc)
        horizon = now - timedelta(days=int(self.params.get("data.text_window_days")))

        def clean(items, limit):
            seen = set()
            out = []
            for it in items:
                it.title = _clean_text(it.title)
                it.body = _clean_text(it.body)[:2000]
                if not it.text:
                    continue
                if it.published and it.published.tzinfo is None:
                    it.published = it.published.replace(tzinfo=timezone.utc)
                if it.published and it.published < horizon:
                    continue
                fp = hashlib.md5(it.title.lower().encode()).hexdigest()
                if fp in seen:
                    continue
                seen.add(fp)
                it.lang = it.lang or _guess_lang(it.text)
                out.append(it)
            out.sort(key=lambda x: x.published or now, reverse=True)
            return out[:limit]

        return MarketDataBundle(
            ticker=ticker, name=name, prices=p, fundamentals=fundamentals,
            news=clean(news, int(self.settings.data["max_news"])), fetched_at=now)


def _clean_text(text):
    text = re.sub(r"https?://\S+", "", text or "")
    return re.sub(r"\s+", " ", text).strip()


_PL_HINTS = set("ąćęłńóśźż")


def _guess_lang(text):
    low = text.lower()
    if any(c in _PL_HINTS for c in low) or re.search(r"\b(się|jest|nie|oraz|akcje|spółka)\b", low):
        return "pl"
    return "en"
