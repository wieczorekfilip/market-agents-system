from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def collect(storage, limit=200):
    rows = []
    for rep in storage.list_reports(limit):
        pending = {}
        for m in storage.get_trace(rep["id"]):
            try:
                payload = json.loads(m["payload"]) if isinstance(m["payload"], str) else (m["payload"] or {})
            except ValueError:
                continue
            if m["topic"] == "llm_request" and not payload.get("json_mode"):
                pending[m["sender"]] = payload
            elif m["topic"] == "llm_response" and m["receiver"] in pending and payload.get("ok"):
                req = pending.pop(m["receiver"])
                g = payload.get("grounding")
                if g is None:
                    continue
                rows.append({"report_id": rep["id"], "ticker": rep["ticker"], "created_at": rep["created_at"],
                             "agent": m["receiver"], "mode": g["mode"], "action": g["action"],
                             "unsupported": g["unsupported"], "advice": g["advice"], "missing": g["missing"],
                             "text": payload.get("response", ""), "prompt": req.get("prompt", "")})
    return rows


def summarize(rows):
    def stats(rs):
        n = len(rs)
        viol = sum(1 for r in rs if r["unsupported"] or r["advice"])
        miss = sum(1 for r in rs if r["missing"])
        acts = Counter(r["action"] for r in rs)
        return {"opisów": n, "z liczbami obcymi lub rekomendacją": viol, "bez wyliczonych wartości": miss,
                "odrzuconych": acts.get("rejected", 0), "poprawionych po ponowieniu": sum(v for k, v in acts.items() if k.startswith("retried")),
                "uzupełnionych": sum(v for k, v in acts.items() if k.endswith("anchored")),
                "odsetek naruszeń": round(viol / n, 3) if n else None}
    by_agent = defaultdict(list)
    for r in rows:
        by_agent[r["agent"]].append(r)
    return {"ogółem": stats(rows), "agenci": {a: stats(rs) for a, rs in sorted(by_agent.items())}}


def to_markdown(summary, rows, examples=5):
    def line(name, s):
        return (f"| {name} | {s['opisów']} | {s['z liczbami obcymi lub rekomendacją']} | "
                f"{'–' if s['odsetek naruszeń'] is None else format(s['odsetek naruszeń'], '.1%')} | {s['bez wyliczonych wartości']} | "
                f"{s['poprawionych po ponowieniu']} | {s['odrzuconych']} | {s['uzupełnionych']} |")
    out = ["# Audyt zakotwiczenia opisów modelu językowego", "",
           "| Agent | Opisów | Liczby obce lub rekomendacja | Odsetek | Bez wyliczonych wartości | Po ponowieniu | Odrzuconych | Uzupełnionych |",
           "|---|---:|---:|---:|---:|---:|---:|---:|", line("**razem**", summary["ogółem"])]
    out += [line(a, s) for a, s in summary["agenci"].items()]
    bad = [r for r in rows if r["unsupported"] or r["advice"]][:examples]
    if bad:
        out += ["", "Przykłady naruszeń:", ""]
        out += [f"- {r['ticker']}, {r['agent']}, działanie `{r['action']}`: liczby obce {r['unsupported'] or '–'}, "
                f"rekomendacje {r['advice'] or '–'}; fragment: „{r['text'][:160]}”" for r in bad]
    return "\n".join(out) + "\n"


def export_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["raport", "spółka", "agent", "tryb", "działanie", "liczby_obce", "rekomendacje", "brakujące_wartości",
                    "tekst_modelu", "dane_wejściowe", "etykieta", "uwagi"])
        for r in rows:
            w.writerow([r["report_id"], r["ticker"], r["agent"], r["mode"], r["action"], ", ".join(r["unsupported"]),
                        ", ".join(r["advice"]), json.dumps(r["missing"], ensure_ascii=False), r["text"],
                        r["prompt"].replace("\n", " "), "", ""])
    return len(rows)
