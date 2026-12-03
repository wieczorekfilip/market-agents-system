from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Callable

from .models import TextItem
from .params import REGISTRY

CLASSES = (-1, 0, 1)


def to_class(score, threshold=None):
    t = REGISTRY["sentiment.polarity_threshold"].default if threshold is None else threshold
    return 1 if score > t else -1 if score < -t else 0


def export_sample(items, n, path, seed=13):
    rnd = random.Random(seed)
    pick = rnd.sample(items, min(n, len(items)))
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["id", "source", "kind", "text", "label", "label2"])
        for it in pick:
            w.writerow([it.id, it.source, it.kind, it.text[:400].replace("\n", " "), "", ""])
    return len(pick)


def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in CLASSES)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def _prf(y, p, c):
    tp = sum(1 for a, b in zip(y, p) if a == c and b == c)
    fp = sum(1 for a, b in zip(y, p) if a != c and b == c)
    fn = sum(1 for a, b in zip(y, p) if a == c and b != c)
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def evaluate(csv_path, scorer,
             threshold=None):
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh, delimiter=";") if (r.get("label") or "").strip() in ("-1", "0", "1")]
    if not rows:
        raise ValueError("Brak oznaczonych wierszy (kolumna label: -1, 0 lub 1)")
    y = [int(r["label"]) for r in rows]
    p = [to_class(s, threshold) for s in scorer(rows)]
    per = {c: _prf(y, p, c) for c in CLASSES}
    out = {"n": len(rows), "accuracy": sum(a == b for a, b in zip(y, p)) / len(y),
           "macro_f1": sum(v[2] for v in per.values()) / 3, "kappa_vs_label": cohen_kappa(y, p),
           "per_class": {c: {"precision": v[0], "recall": v[1], "f1": v[2]} for c, v in per.items()},
           "confusion": {a: {b: sum(1 for x, z in zip(y, p) if x == a and z == b) for b in CLASSES} for a in CLASSES},
           "majority_baseline": max(y.count(c) for c in CLASSES) / len(y)}
    y2 = [(r.get("label2") or "").strip() for r in rows]
    if all(v in ("-1", "0", "1") for v in y2):
        out["kappa_annotators"] = cohen_kappa(y, [int(v) for v in y2])
    return out
