"""Run the Phase 5 evaluation on eval/test_set.json.

    python -m eval.run_eval                 # all 50 queries
    python -m eval.run_eval --split dev     # tune on dev only
    python -m eval.run_eval --split held-out

Automatic metrics: Hit@5, behaviour accuracy, unsupported-query detection,
citation accuracy (cited source is one of the expected sources) and provider accuracy.
Answer correctness, groundedness and hallucination rate need human judgement:
fill in the blank columns of the CSV this script writes, then run with --score <csv>.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

from rag import config
from rag.pipeline import TeleAssist, detect_provider

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
TARGETS = {"Retrieval accuracy (Hit@5)": ">= 90%", "Behaviour accuracy": "-",
           "Unsupported query detection": ">= 95%", "Citation accuracy": "100%",
           "Provider-specific accuracy": ">= 95%"}


def pct(a, b):
    return f"{100 * a / b:.0f}% ({a}/{b})" if b else "n/a"


def run(split: str | None):
    tests = json.load(open(HERE / "test_set.json", encoding="utf-8"))
    if split:
        tests = [t for t in tests if t["split"] == split]
    bot = TeleAssist()
    rows = []
    for t in tests:
        prov = detect_provider(t["query"]) or (t["provider"] if t["provider"] != "Not sure" else None)
        hits = bot.retriever.search(t["query"], config.TOP_K, prov)
        r = bot.ask(t["query"], t["provider"])
        cited = [s.source_id for s in r.sources]
        cited_prov = [s.provider for s in r.sources]
        rows.append({**t, "got_behaviour": r.status, "reason": r.reason,
                     "hit5": bool(t["expected_sources"]) and any(h.source_id in t["expected_sources"] for h in hits),
                     "cited": ";".join(cited), "cited_ok": bool(cited) and all(c in t["expected_sources"] for c in cited),
                     "provider_ok": all(p in ("All", prov) for p in cited_prov) if cited else None,
                     "answer": r.text, "seconds": r.seconds, "mode": r.mode,
                     "correct_manual": "", "grounded_manual": "", "hallucination_manual": "", "notes": ""})
    return rows


def report(rows):
    n_src = [r for r in rows if r["expected_sources"]]
    dec = [r for r in rows if r["expected_behaviour"] == "decline"]
    ans = [r for r in rows if r["got_behaviour"] == "answer"]
    prov = [r for r in ans if r["category"] == "Provider-specific"]
    m = {
        "Retrieval accuracy (Hit@5)": pct(sum(r["hit5"] for r in n_src), len(n_src)),
        "Behaviour accuracy": pct(sum(r["got_behaviour"] == r["expected_behaviour"] for r in rows), len(rows)),
        "Unsupported query detection": pct(sum(r["got_behaviour"] == "decline" for r in dec), len(dec)),
        "Citation accuracy": pct(sum(r["cited_ok"] for r in ans), len(ans)),
        "Provider-specific accuracy": pct(sum(bool(r["provider_ok"]) for r in prov), len(prov)),
    }
    print(f"\nMode: {rows[0]['mode'] if rows else '-'} · {len(rows)} queries\n")
    print(f"{'Metric':32} {'Target':8} Result")
    for k, v in m.items():
        print(f"{k:32} {TARGETS[k]:8} {v}")
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        by[r["category"]][0] += r["got_behaviour"] == r["expected_behaviour"]
        by[r["category"]][1] += 1
    print("\nBehaviour accuracy by category")
    for k, (a, b) in by.items():
        print(f"  {k:20} {pct(a, b)}")
    fails = [r for r in rows if r["got_behaviour"] != r["expected_behaviour"] or (r["got_behaviour"] == "answer" and not r["cited_ok"])]
    print(f"\nFailure cases ({len(fails)}):")
    for r in fails:
        print(f"  {r['id']} [{r['category']}] expected {r['expected_behaviour']}, got {r['got_behaviour']} ({r['reason']}) "
              f"cited={r['cited'] or '-'} :: {r['query']}")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "held-out"])
    ap.add_argument("--score", help="CSV with manual columns filled in (y/n) to compute correctness, groundedness, hallucination")
    a = ap.parse_args()
    if a.score:
        rows = list(csv.DictReader(open(a.score, encoding="utf-8")))
        ans = [r for r in rows if r["got_behaviour"] == "answer"]
        for col, name in [("correct_manual", "Answer correctness"), ("grounded_manual", "Groundedness"),
                          ("hallucination_manual", "Hallucination rate")]:
            done = [r for r in ans if r[col].strip().lower() in ("y", "n")]
            print(f"{name:22} {pct(sum(r[col].strip().lower() == 'y' for r in done), len(done))}")
        return
    rows = run(a.split)
    metrics = report(rows)
    OUT.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    with open(OUT / f"eval_{stamp}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({**r, "expected_sources": ";".join(r["expected_sources"])})
    json.dump({"metrics": metrics, "config": {"top_k": config.TOP_K, "chunk": config.CHUNK_TOKENS,
               "overlap": config.CHUNK_OVERLAP, "mode": rows[0]["mode"], "model": config.llm_label() or None, "retriever": config.RETRIEVER, "embeddings": config.EMBEDDING_MODEL}},
              open(OUT / f"eval_{stamp}.json", "w"), indent=1)
    print(f"\nSaved eval/results/eval_{stamp}.csv (fill in the *_manual columns, then run --score on it)")


if __name__ == "__main__":
    main()
