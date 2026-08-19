"""STEP 4+5: verify confidence-first re-eval and emit confidence_first_tables.md.
Gates (fail loud): collision/OBB/feas are policy-invariant -> must equal the
COMMITTED eval_mm_*.json / ablation_results.json within +/-0.05; ADE must drop on
NN. Reads new _cf JSONs (this dir) and committed JSONs (results/). No fabrication.
"""
import json, os, sys
D = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(D, '..', '..'))
RES = os.path.join(ROOT, 'results')
TOL_RATE, TOL_ADE = 0.05, 0.05

def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None

def splits(d):
    """evaluate_safedag_mm output: splits is a list [clean, adv]."""
    s = d['splits']
    return (s[0], s[1]) if isinstance(s, list) else (s.get('clean'), s.get('adversarial'))

routes = ['NN', 'NC', 'CC', 'CN']
rname = {'NN': 'nuS->nuS', 'NC': 'nuS->Chl', 'CC': 'Chl->Chl', 'CN': 'Chl->nuS'}

gates = []          # (name, ok, detail)
rows = []           # per-condition table rows
missing = []
for r in routes:
    new = jload(os.path.join(D, f'eval_mm_{r}_cf.json'))
    old = jload(os.path.join(RES, f'eval_mm_{r}.json'))
    if new is None:
        missing.append(f'eval_mm_{r}_cf.json'); continue
    nc, na = splits(new)
    oc, oa = splits(old) if old else (None, None)
    for split, n, o in (('clean', nc, oc), ('adversarial', na, oa)):
        nm = dict(ade=n['ade_chosen_mean'], fde=n['fde_chosen_mean'],
                  pt=n['chosen_point_col_pct'], ob=n['chosen_obb_col_pct'],
                  fe=n['chosen_feasible_pct'],
                  ms=n.get('chosen_min_sep_mean', float('nan')),
                  mink=n.get('ade_minK_mean'), top1=n.get('ade_top1_mean'))
        om = (dict(ade=o['ade_chosen_mean'], fde=o['fde_chosen_mean'],
                   pt=o['chosen_point_col_pct'], ob=o['chosen_obb_col_pct'],
                   fe=o['chosen_feasible_pct'], ms=o.get('chosen_min_sep_mean', float('nan')))
              if o else None)
        rows.append((r, split, nm, om))
        # GATE: collision/feas invariant vs committed
        if om:
            for k, lab in (('pt', 'Col_pt'), ('ob', 'Col_OBB'), ('fe', 'feas')):
                ok = abs(nm[k] - om[k]) <= TOL_RATE
                gates.append((f'{r} {split} {lab} invariant', ok,
                              f'cf={nm[k]:.3f} committed={om[k]:.3f} d={nm[k]-om[k]:+.3f}'))
        # GATE: NN ADE must drop
        if r == 'NN' and om:
            ok = nm['ade'] < om['ade'] - TOL_ADE
            gates.append((f'NN {split} ADE dropped', ok, f"{om['ade']:.2f}->{nm['ade']:.2f}"))

# ---- ablation ----
abl_new = jload(os.path.join(D, 'ablation_cf', 'ablation_results.json')) or jload(os.path.join(D, 'ablation_cf.json'))
abl_old = jload(os.path.join(RES, 'ablation', 'ablation_results.json'))
abl_avg = {}
if abl_new:
    res = abl_new['results']
    variants = list(next(iter(res.values())).keys())
    import statistics as st
    def avg(R, v, key):
        return st.mean(R[s][v][key] for s in R)
    for v in variants:
        abl_avg[v] = dict(ade=avg(res, v, 'ade_mean'), fde=avg(res, v, 'fde_mean'),
                          pt=avg(res, v, 'pt_col_pct'), ob=avg(res, v, 'obb_col_pct'),
                          fe=avg(res, v, 'feasibility_pct'))
        if abl_old:
            oR = abl_old['results']
            for k, lab in (('pt', 'pt_col_pct'), ('fe', 'feasibility_pct')):
                on = st.mean(oR[s][v][lab] for s in oR)
                ok = abs(abl_avg[v][k] - on) <= TOL_RATE
                gates.append((f'ablation[{v}] {k} invariant', ok,
                              f'cf={abl_avg[v][k]:.2f} committed={on:.2f}'))
else:
    missing.append('ablation_cf')

# ---- write md ----
L = []
allok = all(ok for _, ok, _ in gates) and not missing
L.append('# Confidence-first re-eval — verification & aligned tables\n')
L.append(f"**Active selector:** confidence-first `(safe_pt, safe_obb, feasible, logit, min_sep)` "
         f"in both `evaluate_safedag_mm.py` and `ablate_pipeline.py`.\n")
L.append(f"## GATES: {'ALL PASS ✅' if allok else 'FAIL ❌ — see below'}\n")
if missing:
    L.append(f"> ⚠️ missing outputs (jobs not finished?): {', '.join(missing)}\n")
L.append('| gate | result | detail |')
L.append('|---|---|---|')
for name, ok, det in gates:
    L.append(f"| {name} | {'PASS ✅' if ok else 'FAIL ❌'} | {det} |")

L.append('\n## Tables 5.1 / 5.2 — per condition (NEW confidence-first; OLD ADE/FDE beside)\n')
L.append('| route | split | ADE_new | (ADE_old) | FDE_new | (FDE_old) | Col_pt% | Col_OBB% | feas% | MinSep_new | minADE6 | top1 |')
L.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
for r, split, nm, om in rows:
    L.append(f"| {r} ({rname[r]}) | {split} | **{nm['ade']:.2f}** | {om['ade']:.2f} | {nm['fde']:.2f} | "
             f"{om['fde']:.2f} | {nm['pt']:.2f} | {nm['ob']:.2f} | {nm['fe']:.2f} | {nm['ms']:.2f} | "
             f"{nm['mink']:.2f} | {nm['top1']:.2f} |" if om else
             f"| {r} ({rname[r]}) | {split} | **{nm['ade']:.2f}** | — | {nm['fde']:.2f} | — | {nm['pt']:.2f} | "
             f"{nm['ob']:.2f} | {nm['fe']:.2f} | {nm['ms']:.2f} | {nm['mink']:.2f} | {nm['top1']:.2f} |")

if abl_avg:
    L.append('\n## Table 6.1 — ablation (averaged over 8 conditions, confidence-first)\n')
    L.append('| variant | ADE | FDE | Col_pt% | Col_OBB% | feas% |')
    L.append('|---|---|---|---|---|---|')
    for v, m in abl_avg.items():
        L.append(f"| {v} | {m['ade']:.2f} | {m['fde']:.2f} | {m['pt']:.2f} | {m['ob']:.2f} | {m['fe']:.2f} |")
    # A.1 per-split NN clean+adv, all stages
    res = abl_new['results']
    L.append('\n## Table A.1 — per-split NN (confidence-first), all stages\n')
    L.append('| split | variant | ADE | FDE | Col_pt% | Col_OBB% | feas% |')
    L.append('|---|---|---|---|---|---|---|')
    for sk in ('NN_clean', 'NN_adv'):
        if sk in res:
            for v in res[sk]:
                m = res[sk][v]
                L.append(f"| {sk} | {v} | {m['ade_mean']:.2f} | {m['fde_mean']:.2f} | "
                         f"{m['pt_col_pct']:.2f} | {m['obb_col_pct']:.2f} | {m['feasibility_pct']:.2f} |")

open(os.path.join(D, 'confidence_first_tables.md'), 'w').write('\n'.join(L) + '\n')

# ---- 4-line summary ----
nn = next((nm for r, sp, nm, om in rows if r == 'NN' and sp == 'clean'), None)
nn_old = next((om for r, sp, nm, om in rows if r == 'NN' and sp == 'clean'), None)
has_ms = all(nm['ms'] == nm['ms'] for _, _, nm, _ in rows)  # not NaN
print('=' * 60)
print('1) Active policy: confidence-first (logit before min_sep)')
print(f"2) NN-clean ADE old->new: {nn_old['ade']:.2f} -> {nn['ade']:.2f}" if nn and nn_old else '2) NN missing')
ng = sum(1 for _, ok, _ in gates if ok); tot = len(gates)
print(f"3) Collision/feas invariance gates: {ng}/{tot} PASS  ({'ALL PASS' if ng==tot else 'FAIL'})")
print(f"4) MinSep extracted: {'Y' if has_ms else 'N'}; wrote confidence_first_tables.md")
print('=' * 60)
sys.exit(0 if allok else 1)
