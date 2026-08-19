#!/usr/bin/env python3
"""
inventory_results.py
--------------------
Make sense of a cluttered results/ folder and pull out the exact numbers that
feed the thesis tables, so the FINAL files can be identified with zero guessing.

Run from the repo root (the folder that contains results/):
    python3 inventory_results.py --results-dir results

Output has three sections:
  1. INVENTORY  - every JSON with modified-time + size + top-level keys, newest
                  first. Newest file with a "final"/"v2" name is almost always
                  the one the thesis should cite.
  2. ABLATION   - for any ablation file: each pipeline variant averaged across
                  ALL conditions (paste-ready for the ablation table), plus the
                  nuScenes-clean and nuScenes-adv blocks for the per-split table.
  3. COMPARISON - model x split metric records found in *comparison* files.
                  This is where the QCNet adversarial cells live.

Pure standard library. No dependencies. Safe to run repeatedly.
"""

import argparse
import datetime
import glob
import json
import os
import re

# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def mtime_str(path):
    return datetime.datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d %H:%M")


def role_guess(name):
    n = name.lower()
    if "history" in n:            return "training curves (NOT a result table)"
    if "config" in n:             return "experiment config (NOT results)"
    if "latency" in n:            return "latency / deployment numbers"
    if "ablation" in n:           return "ablation (pipeline-stage breakdown)"
    if "comparison_v2" in n:      return "FINAL multi-model comparison (v2)"
    if "comparison" in n:         return "multi-model comparison (older; check vs v2)"
    if "hard_safety" in n:        return "OBB-only safety numbers (Col_OBB)"
    if "feasibility" in n:        return "feasibility-progression numbers"
    if n.startswith("eval_mm_"):  return "per-condition SafeDAG-MM eval (one cross-dataset cell)"
    if "comprehensive" in n:      return "comprehensive dump (often a superset)"
    if "results" in n:            return "results dump (check date against v2 files)"
    return "?"


ADE  = re.compile(r"(?i)ade")
FDE  = re.compile(r"(?i)fde")
COLL = re.compile(r"(?i)col")
FEAS = re.compile(r"(?i)feas")


def numeric_items(d):
    return {k: v for k, v in d.items() if isinstance(v, (int, float))}


def is_metric_dict(d):
    if not isinstance(d, dict):
        return False
    joined = " ".join(map(str, d.keys()))
    score = sum(bool(p.search(joined)) for p in (ADE, FDE, COLL, FEAS))
    return score >= 2 and len(numeric_items(d)) >= 2


def grab(d):
    """Compact ADE/FDE/Pt%/OBB%/Feas% view of a metric dict."""
    g = {}
    for k, v in d.items():
        if not isinstance(v, (int, float)):
            continue
        ks = str(k).lower()
        if "ade" in ks and "min" not in ks:    g.setdefault("ADE", v)
        elif "fde" in ks and "min" not in ks:   g.setdefault("FDE", v)
        elif "obb" in ks and "col" in ks:        g.setdefault("OBB%", v)
        elif "pt" in ks and "col" in ks:         g.setdefault("Pt%", v)
        elif "col" in ks:                         g.setdefault("Col%", v)
        elif "feas" in ks:                        g.setdefault("Feas%", v)
    return g


def fmt(g):
    order = ["ADE", "FDE", "Pt%", "OBB%", "Col%", "Feas%"]
    return "  ".join(f"{k} {g[k]:.2f}" for k in order if k in g)


def walk(obj, path=""):
    if isinstance(obj, dict):
        if is_metric_dict(obj):
            yield path, obj
        for k, v in obj.items():
            np = f"{path} > {k}" if path else str(k)
            yield from walk(v, np)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, f"{path}[{i}]")


# --------------------------------------------------------------------------- #
# ablation
# --------------------------------------------------------------------------- #

def find_condition_block(obj):
    """Return {cond: {variant: metricdict}} if this looks like an ablation."""
    cand = obj.get("results") if isinstance(obj, dict) and isinstance(obj.get("results"), dict) else obj
    if not isinstance(cand, dict):
        return None
    for cond, variants in cand.items():
        if isinstance(variants, dict):
            for vv in variants.values():
                if isinstance(vv, dict) and any(("ade" in str(k).lower() or "col" in str(k).lower())
                                                for k in vv):
                    return cand
    return None


def average_ablation(cond_block):
    acc, order = {}, []
    for variants in cond_block.values():
        if not isinstance(variants, dict):
            continue
        for variant, metrics in variants.items():
            if not isinstance(metrics, dict):
                continue
            if variant not in acc:
                acc[variant] = {}
                order.append(variant)
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    acc[variant].setdefault(k, []).append(v)
    averaged = {var: {k: sum(vs) / len(vs) for k, vs in fields.items()}
                for var, fields in acc.items()}
    n_cond = sum(1 for v in cond_block.values() if isinstance(v, dict))
    return averaged, order, n_cond


def print_variant_row(variant, m):
    keys = ["ade_mean", "fde_mean", "pt_col_pct", "obb_col_pct", "feasibility_pct"]
    short = {"ade_mean": "ADE", "fde_mean": "FDE", "pt_col_pct": "Pt%",
             "obb_col_pct": "OBB%", "feasibility_pct": "Feas%"}
    parts = [f"{short[k]} {m[k]:.2f}" for k in keys if k in m]
    print(f"    {variant:<14} {'  '.join(parts)}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.results_dir, "**", "*.json"), recursive=True))
    if not files:
        raise SystemExit(f"No .json files under {args.results_dir}")

    # ---- 1. INVENTORY ----
    print("=" * 78)
    print("1. INVENTORY  (newest first - newest 'final/v2' file usually wins)")
    print("=" * 78)
    rows = []
    for p in files:
        try:
            obj = load_json(p)
            keys = list(obj.keys())[:6] if isinstance(obj, dict) else f"<list len {len(obj)}>"
        except Exception as e:
            keys = f"<unreadable: {e}>"
        rows.append((os.path.getmtime(p), p, keys))
    for mt, p, keys in sorted(rows, reverse=True):
        rel = os.path.relpath(p, args.results_dir)
        size = f"{os.path.getsize(p)/1024:.0f}K"
        print(f"  {mtime_str(p)}  {size:>6}  {rel}")
        print(f"            role : {role_guess(os.path.basename(p))}")
        print(f"            keys : {keys}")

    # ---- 2. ABLATION ----
    print("\n" + "=" * 78)
    print("2. ABLATION  (each variant averaged across ALL conditions)")
    print("=" * 78)
    for p in files:
        try:
            obj = load_json(p)
        except Exception:
            continue
        block = find_condition_block(obj)
        if not block:
            continue
        averaged, order, n_cond = average_ablation(block)
        print(f"\n  >>> {os.path.relpath(p, args.results_dir)}   "
              f"(averaged over {n_cond} conditions: {', '.join(list(block.keys()))})")
        print(f"  --- paste-ready averaged ablation table ---")
        for variant in order:
            print_variant_row(variant, averaged[variant])
        # per-split rows for the appendix table
        for cond in block:
            if re.match(r"(?i)nn", cond) and isinstance(block[cond], dict):
                print(f"  --- per-split block: {cond} ---")
                for variant in block[cond]:
                    if isinstance(block[cond][variant], dict):
                        print_variant_row(variant, block[cond][variant])

    # ---- 3. COMPARISON (where QCNet adversarial lives) ----
    print("\n" + "=" * 78)
    print("3. COMPARISON / MULTI-MODEL FILES  (look here for the QCNet adv cells)")
    print("=" * 78)
    for p in files:
        name = os.path.basename(p).lower()
        if "comparison" not in name and "benchmark" not in name and "master" not in name:
            continue
        try:
            obj = load_json(p)
        except Exception:
            continue
        recs = list(walk(obj))
        if not recs:
            continue
        print(f"\n  >>> {os.path.relpath(p, args.results_dir)}")
        for path, d in recs:
            line = fmt(grab(d))
            if line:
                print(f"    {path:<48} {line}")


if __name__ == "__main__":
    main()
