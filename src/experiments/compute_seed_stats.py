import json, os, numpy as np
D=os.path.dirname(os.path.abspath(__file__))
def pull(path):
    d=json.load(open(path)); 
    def sp(name):
        s=d['splits'][0] if name=='clean' else d['splits'][1]
        return dict(ade=s['ade_chosen_mean'], fde=s['fde_chosen_mean'],
                    pt=s['chosen_point_col_pct'], feas=s['chosen_feasible_pct'])
    return {'clean':sp('clean'),'adv':sp('adv')}
seeds={}
for s in (42,43,44):
    p=os.path.join(D,f'eval_seed{s}_NN.json')
    if os.path.exists(p): seeds[s]=pull(p)
out={'seeds_used':sorted(seeds),'n_seeds':len(seeds),'per_seed':seeds,'mean_std':{}}
for split in ('clean','adv'):
    for m in ('ade','fde','pt','feas'):
        vals=[seeds[s][split][m] for s in seeds]
        out['mean_std'][f'{split}_{m}']={'mean':float(np.mean(vals)),
            'std':float(np.std(vals,ddof=1)) if len(vals)>1 else 0.0,'values':vals}
json.dump(out,open(os.path.join(D,'seed_stats_mm.json'),'w'),indent=2)
print(json.dumps(out['mean_std'],indent=1)); print('n_seeds',out['n_seeds'])
