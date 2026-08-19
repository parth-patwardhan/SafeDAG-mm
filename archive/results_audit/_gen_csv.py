#!/usr/bin/env python3
"""Generate results_inventory.csv from the audit data. Read-only over the repo."""
import json, os, re, csv

AUD = os.path.dirname(os.path.abspath(__file__))
LISTING = os.path.join(AUD, 'file_listing.txt')
CKPT = os.path.join(AUD, 'checkpoint_params.txt')

# ---- checkpoint params map ----
params = {}
for ln in open(CKPT):
    m = re.match(r'\s*([\d,]+|ERR)\s+(\S+)', ln)
    if m:
        p = m.group(2)
        params[os.path.realpath(p) if os.path.exists(p) else p] = m.group(1)

def ckpt_params(path):
    rp = os.path.realpath(path)
    return params.get(rp, params.get(os.path.relpath(path), 'na'))

# ---- metric extraction for MM eval json ----
def mm_clean_metrics(path):
    try:
        d = json.load(open(path))
    except Exception:
        return ('na','na','na')
    sp = d.get('splits')
    item = None
    if isinstance(sp, list) and sp:
        # prefer a split flagged clean, else the largest n_samples
        clean = [s for s in sp if isinstance(s,dict) and 'clean' in str(s.get('name',s.get('split',''))).lower()]
        item = clean[0] if clean else max(sp, key=lambda s: s.get('n_samples',0) if isinstance(s,dict) else 0)
    elif isinstance(sp, dict):
        for k,v in sp.items():
            if isinstance(v,dict) and 'clean' in k.lower():
                item = v; break
        if item is None:
            item = next((v for v in sp.values() if isinstance(v,dict)), None)
    if not isinstance(item, dict):
        return ('na','na','na')
    def g(*ks):
        for k in ks:
            if k in item and isinstance(item[k],(int,float)):
                return round(item[k],3)
        return 'na'
    return (g('ade_chosen_mean','ade_mean'), g('chosen_point_col_pct','pt_col_pct'), g('chosen_feasible_pct','feasibility_pct'))

# ---- classification rules ----
def classify(path):
    """return (category, classification, maps_to, note)"""
    b = os.path.basename(path)
    low = path.lower()
    rel = path

    # --- per-sample adversarial cache tensors (collapsed elsewhere) ---
    if '/adversarial_cache/nuscenes/train/' in path or '/adversarial_cache/nuscenes/val/' in path:
        return ('Cache','SUPPORT','adv-cache (per-sample)','collapsed group')

    ext = os.path.splitext(b)[1].lower()

    # ---------------- JSON ----------------
    if ext == '.json':
        try:
            d = json.load(open(path)); s = json.dumps(d).lower(); keys = list(d.keys()) if isinstance(d,dict) else []
        except Exception:
            return ('Metrics JSON','UNKNOWN','','unreadable / NaN tokens (figure metadata)')
        ks = ' '.join(str(k).lower() for k in keys)
        # MM thesis evals
        if 'ade_chosen' in s or 'num_modes' in s:
            if b=='eval_mm_NN.json':   return ('Metrics JSON','THESIS-GRADE','Table 5.1 master benchmark (clean+adv)','SafeDAG-MM nuS->nuS')
            if b=='eval_mm_NC.json':   return ('Metrics JSON','THESIS-GRADE','Table 5.2 cross-dataset nuS->Chl','SafeDAG-MM')
            if b=='eval_mm_CC.json':   return ('Metrics JSON','THESIS-GRADE','Table 5.2 cross-dataset Chl->Chl','SafeDAG-MM')
            if b=='eval_mm_CN.json':   return ('Metrics JSON','THESIS-GRADE','Table 5.2 cross-dataset Chl->nuS','SafeDAG-MM')
            if 'latency' in b:         return ('Metrics JSON','THESIS-GRADE','Table 5.3 latency (89ms)','SafeDAG-MM latency subset')
            return ('Metrics JSON','THESIS-GRADE','SafeDAG-MM eval','has ade_chosen/num_modes')
        if 'ablation' in path and b=='ablation_results.json' and 'pt_col_pct' in s:
            return ('Metrics JSON','THESIS-GRADE','Table 6.1 ablation (8-cond)','SafeDAG-MM pipeline ablation')
        if b.startswith('hard_safety_v2'):
            return ('Metrics JSON','THESIS-GRADE','OBB hard-safety analysis (Ch.6)','MM-era config/splits')
        if b.startswith('feasibility_'):
            return ('Metrics JSON','LEGACY','(old-model feasibility, ckpt=safedag.pt 822K)','superseded by eval_mm chosen_feasible_pct 99.6%')
        if b in ('final_mm_nuscenes_history.json','final_mm_challenger_history.json'):
            return ('Training history','SUPPORT','SafeDAG-MM training curve','per-epoch loss/minADE')
        if b=='final_nuscenes_comparison.json':
            return ('Metrics JSON','SUPPORT','Baseline rows (LSTM/Traj++/QCNet) nuScenes','baselines verified; SafeDAG-LSTM row=legacy')
        if b=='final_challenger_comparison.json':
            return ('Metrics JSON','SUPPORT','Baseline rows Challenger','baselines; SafeDAG-LSTM row=legacy')
        # legacy markers
        if any(t in s for t in ['ca-lstm','safedag-lstm','da-ca-lstm','seed_stats']) or \
           any(t in ks for t in ['no_prov','config_a']) or \
           b in ('nuscenes_results.json','challenger_advnusc_results.json','evaluation_results.json',
                 'collision_avoidance_results.json','config_experiments.json','ablation_results.json',
                 'final_results.json','final_nuscenes_results.json','final_challenger_results.json'):
            return ('Metrics JSON','LEGACY','(old SafeDAG-LSTM / CA-LSTM)','quarantine - do not use')
        if 'comprehensive' in b or 'comparison_v2' in b:
            return ('Metrics JSON','LEGACY','(old model comparison)','quarantine')
        if b.endswith('hard_safety.json'):  # v1 hard safety (ade~4.1, old model)
            return ('Metrics JSON','LEGACY','(old-model hard safety v1, ADE~4.1)','superseded by hard_safety_v2')
        if 'training_history' in b or b=='gpu_results.json':
            return ('Training history','LEGACY','(old baseline/CA training curves)','March lineup')
        if 'challenger_results' in b or 'challenger_v2_results' in b:
            return ('Metrics JSON','LEGACY','(old challenger CA-LSTM)','quarantine')
        if b=='config.json' or b=='training_history.json':
            return ('Config','SUPPORT','synthetic test config','test_synthetic')
        if b in ('metadata.json','video_metadata.json','scores.json','scene_scores.json'):
            return ('Figure meta','SUPPORT','figure/video metadata','')
        if 'settings' in b:
            return ('Config','SUPPORT','claude settings','not a result')
        return ('Metrics JSON','UNKNOWN','','keys='+','.join(map(str,keys))[:80])

    # ---------------- TEX ----------------
    if ext == '.tex':
        if b=='ablation_table.tex':
            return ('LaTeX table','THESIS-GRADE','Table 6.1 ablation (rendered)','SafeDAG-MM')
        if b in ('final_nuscenes_table.tex','final_challenger_table.tex'):
            return ('LaTeX table','LEGACY','(old SafeDAG-LSTM 822K table)','baselines also stale; do not use')
        if 'thesis' in low or 'presentation' in low or 'beamer' in low:
            return ('LaTeX doc','SUPPORT','thesis/presentation source','')
        return ('LaTeX','UNKNOWN','','')

    # ---------------- checkpoints ----------------
    if ext == '.pt':
        p = ckpt_params(path)
        if b=='safedag_mm.pt':
            return ('Checkpoint','THESIS-GRADE','SafeDAG-MM weights (913,413 ~913K, K=6)','THE thesis model')
        if b=='safedag.pt' or 'safedag_' in b:
            return ('Checkpoint','LEGACY','(SafeDAG-LSTM 822K)','quarantine')
        if any(t in b.lower() for t in ['baseline','calstm','trajectronpp','qcnet']):
            return ('Checkpoint','SUPPORT','baseline weights (model-independent)','')
        if any(t in b.lower() for t in ['ca-lstm','da-ca','challenger','collision','best_']) or \
           'collision_avoidance' in path:
            return ('Checkpoint','LEGACY','(old CA-LSTM / collision-avoidance lambda-sweep)','quarantine')
        if 'synthetic' in path:
            return ('Checkpoint','SUPPORT','synthetic smoke-test','')
        if '/experiments/' in path:
            return ('Checkpoint','LEGACY','(old GPU experiment: baseline/CA/GAT)','quarantine')
        return ('Checkpoint','UNKNOWN','','params='+str(p))

    # ---------------- caches ----------------
    if ext == '.pkl':
        if 'final_mm_' in path:
            return ('Cache','SUPPORT','SafeDAG-MM eval cache (6-tuple+road)','feeds eval_mm_*')
        if 'final_nuscenes' in path or 'final_challenger' in path:
            return ('Cache','SUPPORT','final (LSTM-era) cache','')
        return ('Cache','LEGACY','(old adversarial cache)','March/v2 caches')
    if ext == '.npz':
        return ('Cache','SUPPORT','npz export','')

    # ---------------- figures ----------------
    if ext in ('.png','.pdf','.svg','.mp4'):
        if any(t in low for t in ['pareto','tradeoff']):
            return ('Figure','SUPPORT','Fig: safety-accuracy trade-off (Pareto)','')
        if '06_time' in low or '07_before' in low or '05_qual' in low:
            return ('Figure','SUPPORT','Fig: qualitative scenes / time-strips','thesis figs 05-07')
        if 'adversarial_viz' in low or 'story' in low:
            return ('Figure','SUPPORT','Fig: adversarial illustration','')
        if 'iss-thesis' in low or 'progress_report' in low or b.endswith('.pdf') and ('thesis' in low or 'presentation' in low):
            return ('Document','SUPPORT','thesis / report PDF','')
        return ('Figure','SUPPORT','qualitative / video figure','')

    # ---------------- notebooks ----------------
    if ext == '.ipynb':
        return ('Notebook','SUPPORT','exploratory notebook (early phase)','legacy exploration')

    # ---------------- logs ----------------
    if ext in ('.out','.err','.log'):
        if any(t in b for t in ['41_train','42_eval','40_regen','ablate','allfigs','scenefigs','mm_videos']):
            return ('Run log','SUPPORT','SafeDAG-MM run log (prints thesis metrics)','goldmine')
        return ('Run log','SUPPORT','run log','')

    return ('Other','UNKNOWN','','')

# ---- walk listing ----
rows = []
cache_group = {'n':0,'bytes':0,'mtime':''}
line_re = re.compile(r'^(\d{4}-\d{2}-\d{2})\s+(\d{2}:\d{2})\s+(\d+)\s+(.*)$')
for ln in open(LISTING):
    m = line_re.match(ln.rstrip('\n'))
    if not m: continue
    date,tm,size,path = m.group(1),m.group(2),int(m.group(3)),m.group(4)
    if '/adversarial_cache/nuscenes/train/' in path or '/adversarial_cache/nuscenes/val/' in path:
        cache_group['n']+=1; cache_group['bytes']+=size
        cache_group['mtime']=cache_group['mtime'] or f'{date} {tm}'
        continue
    cat,cl,maps,note = classify(path)
    pp = ckpt_params(path) if path.endswith('.pt') else 'na'
    ade=colpt=feas='na'
    if path.endswith('.json') and cl=='THESIS-GRADE' and ('eval_mm' in path):
        ade,colpt,feas = mm_clean_metrics(path)
    rows.append([path,size,f'{date} {tm}',cat,cl,pp,ade,colpt,feas,maps,note])

# add collapsed cache row
if cache_group['n']:
    rows.append(['data/adversarial_cache/nuscenes/{train,val}/*.pt  [COLLAPSED %d files]'%cache_group['n'],
                 cache_group['bytes'], cache_group['mtime'],'Cache','SUPPORT','na','na','na','na',
                 'adversarial 6-tuple cache (per-sample tensors)',
                 '14830 train+val tensors = the "nuScenes training 14830" fingerprint'])

# sort: classification priority then path
order={'THESIS-GRADE':0,'SUPPORT':1,'UNKNOWN':2,'LEGACY':3}
rows.sort(key=lambda r:(order.get(r[4],9), r[0]))

with open(os.path.join(AUD,'results_inventory.csv'),'w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['path','size_bytes','mtime','category','classification','params_or_na',
                'ade_clean','col_pt_clean','feas_clean','maps_to_artifact','note'])
    w.writerows(rows)

# summary
from collections import Counter
c=Counter(r[4] for r in rows)
print('CSV rows (excl. collapsed cache members):', len(rows))
print('by classification:', dict(c))
print('THESIS-GRADE files:')
for r in rows:
    if r[4]=='THESIS-GRADE': print('   ', r[9], '->', r[0])
