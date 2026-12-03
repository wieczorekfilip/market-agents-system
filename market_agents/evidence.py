from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass
class Vote:
    key: str
    label: str
    vote: int | None
    text: str = ""
    area: str = ""
    refs: tuple[str, ...] = ()

    def as_dict(self):
        d = asdict(self)
        d["refs"] = list(self.refs)
        return d


@dataclass
class Balance:
    score: float = 0.0
    agreement: float = 0.0
    coverage: float = 0.0
    n_pos: int = 0
    n_neg: int = 0
    n_neutral: int = 0
    n_total: int = 0

    @property
    def n_voted(self):
        return self.n_pos + self.n_neg + self.n_neutral


def agreement_index(n_pos, n_neg):
    if n_pos + n_neg == 0:
        return None
    r = (n_pos - n_neg) / (n_pos + n_neg)
    return 1.0 - math.sqrt(max(0.0, 1.0 - r * r))


def balance(votes):
    total = len(votes)
    done = [v.vote for v in votes if v.vote is not None]
    if not done:
        return Balance(n_total=total)
    pos, neg = sum(1 for x in done if x > 0), sum(1 for x in done if x < 0)
    agr = agreement_index(pos, neg)
    return Balance(score=sum(done) / len(done), agreement=0.0 if agr is None else agr, coverage=len(done) / total,
                   n_pos=pos, n_neg=neg, n_neutral=len(done) - pos - neg, n_total=total)


def findings_from_votes(votes, limit=4):
    pos = [f"Przesłanka sprzyjająca: {v.text}" for v in votes if v.vote and v.vote > 0]
    neg = [f"Przesłanka niesprzyjająca: {v.text}" for v in votes if v.vote and v.vote < 0]
    missing = [v.label for v in votes if v.vote is None]
    out = pos[:limit] + neg[:limit]
    if missing:
        out.append("Nie oceniono (brak danych): " + ", ".join(missing[:8]))
    return out
