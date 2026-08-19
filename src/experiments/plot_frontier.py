import json, os, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=os.path.dirname(os.path.abspath(__file__))
FIG=os.path.abspath(os.path.join(D,'..','..','figures','v2_1pt0'))
os.makedirs(FIG, exist_ok=True)
d=json.load(open(os.path.join(D,'frontier_sweep.json')))
fig,axes=plt.subplots(1,2,figsize=(11,4.2))
for sp,style in (('clean','-o'),('adversarial','-s')):
    if sp not in d['splits']: continue
    s=d['splits'][sp]['sweep_top1']
    rs=[s[k]['radius'] for k in s]; obb=[s[k]['obb_col'] for k in s]
    ade=[s[k]['ade'] for k in s]; feas=[s[k]['feas'] for k in s]
    axes[0].plot(obb,ade,style,label=f'{sp} (top-1)')
    axes[1].plot(rs,feas,style,label=sp)
    for k in s:
        if abs(s[k]['radius']-4.0)<1e-9:
            axes[0].scatter([s[k]['obb_col']],[s[k]['ade']],s=160,facecolors='none',edgecolors='red',zorder=5)
            axes[0].annotate('r=4.0 (op.)',(s[k]['obb_col'],s[k]['ade']),textcoords='offset points',xytext=(6,6),color='red')
axes[0].set_xlabel('OBB collision rate (%)'); axes[0].set_ylabel('Safety-selected ADE (m)')
axes[0].set_title('Safety/accuracy frontier (projection radius sweep)'); axes[0].legend(); axes[0].grid(alpha=.3)
axes[1].set_xlabel('projection radius r_OBB (m)'); axes[1].set_ylabel('feasibility (%)')
axes[1].set_title('Feasibility vs radius'); axes[1].legend(); axes[1].grid(alpha=.3)
plt.tight_layout(); out=os.path.join(FIG,'safety_accuracy_frontier.png')
plt.savefig(out,dpi=150); print('WROTE',out)
