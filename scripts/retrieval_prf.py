#!/usr/bin/env python3
"""Paragraph-level retrieval accuracy, precision, recall and F1 from saved records.

Reads `records.jsonl` files written by compare_contextual.py (no retrieval or
model calls). For every question and cutoff k, with G the two gold supporting
paragraphs and R the top-k final hits:

    found = |G ∩ R|   precision = found / k   recall = found / |G|
    F1 = 2PR / (P + R)   accuracy = 1 if found == |G| (both gold) else 0

Each metric is a macro average over questions. Paired 95% bootstrap intervals
(10,000 resamples) compare each configuration with its plain baseline.

python scripts/retrieval_prf.py --tier A=<evalA>/records.jsonl --subset A:fresh800=5250:6050 \\
    --tier B=<evalB>/records.jsonl --tier R=<evalR>/records.jsonl --out results/retrieval-prf
"""

import argparse
import json
from pathlib import Path

import numpy as np

KS = (2, 5, 10)
METRICS = ("accuracy", "precision", "recall", "f1")


def score(hits, gold, k):
    found = len(set(gold) & set(hits[:k]))
    precision, recall = found / k, found / len(gold)
    f1 = 2 * precision * recall / (precision + recall) if found else 0.0
    return {
        "accuracy": float(found == len(gold)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def baseline(config):
    if config.startswith("query_rewrite_"):
        return "hybrid_base" if config == "query_rewrite_base" else "query_rewrite_base"
    return None if config.endswith("_base") else config.split("_")[0] + "_base"


def bootstrap(delta, seed):
    means = np.random.default_rng(seed).choice(delta, (10000, len(delta))).mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def evaluate(records, seed, order):
    per = {c: {} for c in order}  # config -> question id -> {k: scores}
    misses = {c: 0 for c in order}
    for r in records:
        misses[r["config"]] += r.get("rewrite_status") == "CacheMiss"
        per[r["config"]][r["id"]] = {k: score(r["hits"], r["gold_titles"], k) for k in KS}
    ids = sorted(next(iter(per.values())))
    if any(sorted(v) != ids for v in per.values()):
        raise SystemExit("configurations were not run on the same questions")
    out = {}
    for i, (config, rows) in enumerate(per.items()):
        entry = {"n": len(ids), "against": baseline(config), "cache_misses": misses[config]}
        for k in KS:
            entry[f"@{k}"] = {m: float(np.mean([rows[q][k][m] for q in ids])) for m in METRICS}
            if entry["against"] in per and not misses[config]:
                base = per[entry["against"]]
                entry[f"@{k}"]["delta"] = {
                    m: {
                        "mean": float(
                            np.mean(d := np.array([rows[q][k][m] - base[q][k][m] for q in ids]))
                        ),
                        "ci95": bootstrap(d, seed + i * 100 + k),
                    }
                    for m in ("accuracy", "f1")
                }
        out[config] = entry
    return out


def pct(x):
    return f"{100 * x:.1f}"


def table(name, result):
    lines = [
        f"### {name} (n = {next(iter(result.values()))['n']} questions)",
        "",
        "| Configuration | " + " | ".join(f"Acc@{k} | P@{k} | R@{k} | F1@{k}" for k in KS) + " |",
        "|---|" + "---:|" * 4 * len(KS),
    ]
    for config, e in result.items():
        cells = [pct(e[f"@{k}"][m]) for k in KS for m in METRICS]
        label = (
            f"{config} (INVALID: {e['cache_misses']} rewrite cache misses)"
            if e["cache_misses"]
            else config
        )
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "Paired differences vs. baseline, in points [95% bootstrap interval]:", ""]
    lines += ["| Configuration | vs. | " + " | ".join(f"ΔAcc@{k} | ΔF1@{k}" for k in KS) + " |"]
    lines += ["|---|---|" + "---:|" * 2 * len(KS)]
    for config, e in result.items():
        if "delta" not in e["@2"]:
            continue
        cells = []
        for k in KS:
            for m in ("accuracy", "f1"):
                d = e[f"@{k}"]["delta"][m]
                cells.append(
                    f"{100 * d['mean']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]"
                )
        lines.append(f"| {config} | {e['against']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tier", action="append", required=True, help="NAME=path/to/records.jsonl")
    p.add_argument("--subset", action="append", default=[], help="TIER:NAME=first_row:end_row")
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument(
        "--out", type=Path, required=True, help="output stem (<stem>.json and <stem>-tables.md)"
    )
    args = p.parse_args()

    results, sections = {}, []
    for spec in args.tier:
        tier, path = spec.split("=", 1)
        records = [json.loads(line) for line in open(path)]
        order = list(dict.fromkeys(r["config"] for r in records))
        results[tier] = {
            "source": f"{Path(path).parent.name}/records.jsonl",
            "all": evaluate(records, args.seed, order),
        }
        sections.append(table(f"Tier {tier}", results[tier]["all"]))
        for sub in args.subset:
            sub_tier, rest = sub.split(":", 1)
            if sub_tier != tier:
                continue
            name, bounds = rest.split("=")
            lo, hi = map(int, bounds.split(":"))
            subset = [r for r in records if lo <= r["row"] < hi]
            results[tier][name] = evaluate(subset, args.seed, order)
            sections.append(table(f"Tier {tier}, {name} (rows {lo}–{hi - 1})", results[tier][name]))

    args.out.with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n")
    Path(f"{args.out}-tables.md").write_text("\n".join(sections))
    print("\n".join(sections))


if __name__ == "__main__":
    main()
