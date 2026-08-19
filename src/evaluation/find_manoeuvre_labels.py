#!/usr/bin/env python3
"""Recover per-slot manoeuvre labels for adv_val.pkl from an aligned sibling cache."""
from __future__ import annotations
import argparse, glob, os, pickle
import numpy as np

MANOEUVRE_NAMES = {1: "lane_follow_tailgating", 2: "lane_change_cut_in", 3: "template_perturbation"}

def as_binary(a):
    return (np.asarray(a).astype(float) > 0.5)

def mm_flag_vectors(adv_samples, flags_index):
    return [as_binary(s[flags_index]) for s in adv_samples]

def try_align(adv_flags, candidate):
    N = len(adv_flags)
    if len(candidate) != N:
        return None
    s0 = candidate[0]
    if not isinstance(s0, (tuple, list)):
        return None
    n = len(s0)
    L = adv_flags[0].size
    unions = {}
    for j in range(n):
        a0 = np.asarray(s0[j])
        if a0.ndim != 1 or a0.size != L or a0.dtype.kind not in "iuf":
            continue
        u, ok = set(), True
        for r in range(N):
            vals = set(int(round(x)) for x in np.unique(np.asarray(candidate[r][j])))
            if not vals.issubset({0, 1, 2, 3}):
                ok = False
                break
            u |= vals
        if ok:
            unions[j] = u
    flags_index = None
    for j, u in unions.items():
        if max(u) >= 2:
            continue
        if all(np.array_equal(as_binary(candidate[r][j]), adv_flags[r]) for r in range(N)):
            flags_index = j
            break
    if flags_index is None:
        return None
    types_index = next((j for j, u in unions.items() if j != flags_index and max(u) >= 2), None)
    if types_index is None:
        return None
    return types_index, flags_index, L

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adv_cache", required=True)
    p.add_argument("--search_dirs", nargs="+", default=None)
    p.add_argument("--mm_flags_index", type=int, default=5)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    print(f"Loading adv_val cache: {args.adv_cache}")
    with open(args.adv_cache, "rb") as f:
        adv_samples = pickle.load(f)
    N = len(adv_samples)
    print(f"  {N} samples; using field [{args.mm_flags_index}] as adversarial-slot flags")
    adv_flags = mm_flag_vectors(adv_samples, args.mm_flags_index)
    one_adv = sum(int(v.sum() == 1) for v in adv_flags)
    print(f"  samples flagging exactly one adversary slot: {one_adv}/{N}")

    search_dirs = args.search_dirs or [os.path.dirname(args.adv_cache),
                                       os.path.dirname(os.path.dirname(args.adv_cache))]
    pkls = []
    for d in search_dirs:
        pkls += glob.glob(os.path.join(d, "**", "*.pkl"), recursive=True)
    pkls = sorted(set(os.path.abspath(x) for x in pkls) - {os.path.abspath(args.adv_cache)})
    print(f"\nScanning {len(pkls)} candidate .pkl files for an aligned types source:")

    match = None
    for path in pkls:
        try:
            with open(path, "rb") as f:
                cand = pickle.load(f)
        except Exception as e:
            print(f"  - {os.path.basename(path)}: skip ({type(e).__name__})")
            continue
        if not isinstance(cand, (list, tuple)) or len(cand) != N:
            nn = len(cand) if hasattr(cand, "__len__") else "?"
            print(f"  - {os.path.basename(path)}: skip (len {nn} != {N})")
            continue
        res = try_align(adv_flags, cand)
        if res is None:
            print(f"  - {os.path.basename(path)}: same length, but no aligned types field")
            continue
        t_idx, f_idx, L = res
        print(f"  * {os.path.basename(path)}: ALIGNED  (types=field[{t_idx}], flags=field[{f_idx}], {L} slots)")
        match = (path, cand, t_idx, f_idx)
        break

    if match is None:
        print("\nNO aligned types source found. Labels cannot be recovered from a sibling cache.")
        return

    path, cand, t_idx, f_idx = match
    types = np.empty(N, dtype=int)
    for r in range(N):
        slot = int(np.argmax(adv_flags[r]))
        types[r] = int(round(float(np.asarray(cand[r][t_idx])[slot])))
    uniq, cnt = np.unique(types, return_counts=True)
    print("\nRecovered manoeuvre distribution (verified alignment):")
    for u, c in zip(uniq, cnt):
        print(f"  type {u} ({MANOEUVRE_NAMES.get(int(u), 'clean/none')}): {c}")
    print(f"Source: {path}  field[{t_idx}]")
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        np.save(args.out, types)
        print(f"\nSaved verified labels: {args.out}")

if __name__ == "__main__":
    main()
