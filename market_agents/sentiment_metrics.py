from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .evidence import agreement_index
from .models import TextItem
from .params import ParamSet

__all__ = ["agreement_index", "build_signal", "bullishness_index", "polarity_counts", "SentimentSignal"]


def polarity_counts(sentiments, threshold):
    b = sum(1 for s in sentiments if s > threshold)
    s_ = sum(1 for s in sentiments if s < -threshold)
    return b, s_, len(sentiments) - b - s_


def bullishness_index(b, s):
    return math.log((1 + b) / (1 + s))


@dataclass
class SentimentSignal:
    score: float
    n: int
    bull: int
    bear: int
    neutral: int
    bullishness: float
    agreement: float | None

    def as_dict(self):
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def build_signal(items, sent, p=None):
    p = p or ParamSet.defaults()
    items = list(items)
    values = [sent[it.id] for it in items]
    b, s, neu = polarity_counts(values, float(p.get("sentiment.polarity_threshold")))
    n = len(items)
    score = (b - s) / n if n else 0.0
    return SentimentSignal(score=round(score, 3), n=n, bull=b, bear=s, neutral=neu,
                           bullishness=bullishness_index(b, s), agreement=agreement_index(b, s))
