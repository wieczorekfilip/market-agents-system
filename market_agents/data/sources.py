from __future__ import annotations

import hashlib
import logging
import pickle
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import pandas as pd
import requests

from ..models import Fundamentals, TextItem

log = logging.getLogger(__name__)
UA = "market-agents/1.0 (research project)"




class SourceError(RuntimeError):
    pass


class DiskCache:
    def __init__(self, directory, ttl_min=30):
        self.dir = Path(directory)
        self.ttl = ttl_min * 60
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key):
        return self.dir / (hashlib.sha1(key.encode()).hexdigest() + ".pkl")

    def get(self, key):
        p = self._path(key)
        if self.ttl <= 0 or not p.exists() or time.time() - p.stat().st_mtime > self.ttl:
            return None
        try:
            with p.open("rb") as fh:
                return pickle.load(fh)
        except Exception:
            return None

    def set(self, key, value):
        if self.ttl <= 0:
            return
        try:
            with self._path(key).open("wb") as fh:
                pickle.dump(value, fh)
        except Exception as exc:
            log.debug("cache write failed: %s", exc)


class _HostLimiter:
    def __init__(self, min_interval_s):
        self.interval = min_interval_s
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self):
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.interval
        if start > now:
            time.sleep(start - now)


_LIMITERS = {"news.google.com": _HostLimiter(0.3)}


def short_error(exc):
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return f"HTTP {exc.response.status_code}"
    return re.sub(r"https?://\S+", "", f"{type(exc).__name__}: {exc}")[:120].strip()


def _get(url, timeout=15, retries=1, **kw):
    headers = {"User-Agent": UA, **kw.pop("headers", {})}
    host = next((h for h in _LIMITERS if h in url), None)
    r = None
    for attempt in range(retries + 1):
        if host:
            _LIMITERS[host].wait()
        r = requests.get(url, timeout=timeout, headers=headers, **kw)
        if r.status_code == 429 and attempt < retries:
            try:
                delay = min(float(r.headers.get("Retry-After", 5)), 15.0)
            except ValueError:
                delay = 5.0
            time.sleep(delay)
            continue
        break
    r.raise_for_status()
    return r


def _standardize_ohlcv(df):
    cols = {c: c.strip().lower() for c in df.columns}
    df = df.rename(columns=cols)
    rename = {"data": "date", "otwarcie": "open", "najwyzszy": "high", "najwyższy": "high",
              "najnizszy": "low", "najniższy": "low", "zamkniecie": "close",
              "zamknięcie": "close", "wolumen": "volume", "adj close": "adj_close"}
    df = df.rename(columns=rename)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    df.index.name = "date"
    needed = ["open", "high", "low", "close", "volume"]
    if "volume" not in df.columns:
        df["volume"] = 0.0
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SourceError(f"Brak kolumn {missing}")
    df = df[needed].apply(pd.to_numeric, errors="coerce").dropna(subset=["close"])
    return clean_ohlcv(df.sort_index())


def clean_ohlcv(df):
    if df.empty or (df["volume"] > 0).mean() < 0.5:
        return df
    return df[~((df["volume"].fillna(0) == 0) & (df["high"] == df["low"]))]


def fetch_prices_yahoo(ticker, days):
    try:
        import yfinance as yf
    except ImportError as exc:
        raise SourceError("yahoo: brak pakietu yfinance (pip install yfinance)") from exc
    try:
        df = yf.Ticker(ticker).history(period=f"{max(days, 30)}d", auto_adjust=False)
    except Exception as exc:
        raise SourceError(f"yahoo: {exc}") from exc
    if df is None or df.empty:
        raise SourceError(f"yahoo: brak notowań dla '{ticker}'")
    return _standardize_ohlcv(df.reset_index().rename(columns={"Date": "date"}))


def fetch_prices_yahoo_range(ticker, start, end):
    try:
        import yfinance as yf
    except ImportError as exc:
        raise SourceError("yahoo: brak pakietu yfinance (pip install yfinance)") from exc
    try:
        df = yf.Ticker(ticker).history(start=str(start), end=str(end + timedelta(days=1)), auto_adjust=False)
    except Exception as exc:
        raise SourceError(f"yahoo: {exc}") from exc
    if df is None or df.empty:
        raise SourceError(f"yahoo: brak notowań dla '{ticker}'")
    return _standardize_ohlcv(df.reset_index().rename(columns={"Date": "date"}))


def fetch_statements_yahoo(ticker):
    try:
        import yfinance as yf
    except ImportError as exc:
        raise SourceError("yahoo: brak pakietu yfinance (pip install yfinance)") from exc
    try:
        tk = yf.Ticker(ticker)
        raw = {"income": tk.income_stmt, "balance": tk.balance_sheet, "cashflow": tk.cashflow}
    except Exception as exc:
        raise SourceError(f"yahoo sprawozdania: {exc}") from exc
    out = {}
    for name, df in raw.items():
        if df is None or df.empty:
            continue
        df = df.copy()
        df.columns = pd.DatetimeIndex(pd.to_datetime(df.columns)).tz_localize(None)
        out[name] = df.sort_index(axis=1, ascending=False)
    if not out:
        raise SourceError(f"yahoo: brak sprawozdań rocznych dla '{ticker}'")
    return out


_YAHOO_MAP = {
    "longName": "name", "sector": "sector", "currency": "currency", "marketCap": "market_cap",
    "trailingPE": "pe", "forwardPE": "forward_pe", "priceToBook": "pb",
    "priceToSalesTrailing12Months": "ps", "enterpriseToEbitda": "ev_ebitda",
    "returnOnEquity": "roe", "returnOnAssets": "roa", "profitMargins": "net_margin",
    "operatingMargins": "operating_margin", "revenueGrowth": "revenue_growth",
    "earningsGrowth": "earnings_growth", "debtToEquity": "debt_to_equity",
    "currentRatio": "current_ratio",
    "freeCashflow": "free_cash_flow",
}


def _dividend_yield(info):
    rate = info.get("dividendRate")
    px = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose")
    if rate and px and px > 0:
        return float(rate) / float(px)
    tr = info.get("trailingAnnualDividendYield")
    if tr is not None and tr > 0:
        return float(tr)
    dy = info.get("dividendYield")
    return float(dy) / 100 if dy else None


def fetch_fundamentals_yahoo(ticker):
    try:
        import yfinance as yf
        info = yf.Ticker(ticker).info or {}
    except ImportError as exc:
        raise SourceError("yahoo: brak pakietu yfinance") from exc
    except Exception as exc:
        raise SourceError(f"yahoo fundamentals: {exc}") from exc
    if not info or len(info) < 5:
        raise SourceError(f"yahoo: brak danych fundamentalnych dla '{ticker}'")
    kwargs = {dst: info.get(src) for src, dst in _YAHOO_MAP.items() if info.get(src) is not None}
    dy = _dividend_yield(info)
    if dy is not None:
        kwargs["dividend_yield"] = dy
    return Fundamentals(ticker=ticker, source="yahoo", **kwargs)


def fetch_news_rss(feeds, query, terms, limit):
    import feedparser

    items = []
    errors = []
    for tpl in feeds:
        url = tpl.replace("{query}", quote_plus(query))
        try:
            raw = _get(url, timeout=12).content
        except requests.RequestException as exc:
            errors.append(f"{_domain(url)}: {short_error(exc)}")
            continue
        parsed = feedparser.parse(raw)
        filtered = "{query}" not in tpl
        for e in parsed.entries:
            title = e.get("title", "")
            body = _strip_html(e.get("summary", ""))
            if filtered and not any(t.lower() in (title + " " + body).lower() for t in terms):
                continue
            pub = None
            if e.get("published_parsed"):
                pub = datetime(*e.published_parsed[:6], tzinfo=timezone.utc)
            items.append(TextItem(
                id=hashlib.md5((e.get("link", "") + title).encode()).hexdigest()[:12],
                source=_domain(url), kind="news", title=title, body=body,
                url=e.get("link", ""), author=e.get("author", ""), published=pub))
    if not items and errors:
        raise SourceError("rss: " + "; ".join(errors))
    return items[: limit * 2]


def _strip_html(text):
    import re
    import html

    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text or ""))).strip()


def _domain(url):
    from urllib.parse import urlparse

    return urlparse(url).netloc.replace("www.", "") or "rss"
