from __future__ import annotations

import json
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .models import Fundamentals, MarketDataBundle, TextItem

STATEMENTS = ("income", "balance", "cashflow")


class SnapshotMissing(FileNotFoundError):
    pass


def _dir(root, ticker):
    return Path(root) / ticker.upper()


def _text_to_json(items):
    out = []
    for it in items:
        d = asdict(it)
        d["published"] = it.published.isoformat() if it.published else None
        out.append(d)
    return out


def _text_from_json(rows):
    known = {f.name for f in fields(TextItem)}
    items = []
    for row in rows:
        d = {k: v for k, v in row.items() if k in known}
        pub = d.get("published")
        d["published"] = datetime.fromisoformat(pub) if pub else None
        items.append(TextItem(**d))
    return items


def save_bundle(bundle, root):
    d = _dir(root, bundle.ticker)
    d.mkdir(parents=True, exist_ok=True)
    meta = {"ticker": bundle.ticker, "name": bundle.name, "fetched_at": bundle.fetched_at.isoformat(),
            "sources": bundle.sources, "warnings": bundle.warnings}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    bundle.prices.to_csv(d / "prices.csv", index_label="date")
    (d / "fundamentals.json").write_text(json.dumps(asdict(bundle.fundamentals), ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    for name in STATEMENTS:
        df = (bundle.statements or {}).get(name)
        if df is not None and not df.empty:
            df.to_csv(d / f"statements_{name}.csv", index_label="item")
    (d / "news.json").write_text(json.dumps(_text_to_json(bundle.news), ensure_ascii=False, indent=1), encoding="utf-8")
    return d


def load_prices(root, ticker):
    p = _dir(root, ticker) / "prices.csv"
    if not p.is_file():
        raise SnapshotMissing(f"Brak migawki notowań {ticker.upper()} w {root}")
    df = pd.read_csv(p, index_col="date", parse_dates=True)
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    df.index.name = "date"
    return df


def load_bundle(root, ticker):
    d = _dir(root, ticker)
    if not (d / "meta.json").is_file():
        raise SnapshotMissing(f"Brak migawki {ticker.upper()} w {root} (zapisz ją: market-agents snapshot {ticker})")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    fundamentals = Fundamentals(**json.loads((d / "fundamentals.json").read_text(encoding="utf-8")))
    statements = {}
    for name in STATEMENTS:
        f = d / f"statements_{name}.csv"
        if f.is_file():
            df = pd.read_csv(f, index_col="item")
            df.columns = pd.DatetimeIndex(pd.to_datetime(df.columns))
            statements[name] = df
    news = _text_from_json(json.loads((d / "news.json").read_text(encoding="utf-8")))
    fetched = datetime.fromisoformat(meta["fetched_at"])
    if fetched.tzinfo is None:
        fetched = fetched.replace(tzinfo=timezone.utc)
    return MarketDataBundle(ticker=meta["ticker"], name=meta["name"], prices=load_prices(root, ticker),
                            fundamentals=fundamentals, statements=statements, news=news,
                            sources={k: f"migawka ({v})" for k, v in meta.get("sources", {}).items()},
                            warnings=list(meta.get("warnings", [])), fetched_at=fetched)
