#!/usr/bin/env python3
import pickle, sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon as MplPolygon
from pathlib import Path

BASE_CACHE = Path("/no_backups/d1551/d1551/data/adversarial_cache/nuscenes/nuscenes_train_base.pkl")
ADV_CACHE  = Path("/no_backups/d1551/d1551/data/adversarial_cache/nuscenes/nuscenes_train_adversarial_val.pkl")
OUT_DIR    = Path("/no_backups/d1551/d1551/outputs/thesis_figures/adversarial_viz")

EGO_COLOR   = "#2166ac"
CLEAN_COLOR = "#1a9641"
ADV_COLOR   = "#d7191c"
AXIS_LIM    = 35
DPI         = 300

plt.rcParams.update({"font.family":"serif","font.size":11,"axes.labelsize":12,
    "axes.titlesize":13,"lines.linewidth":2.0,"figure.dpi":DPI,
    "pdf.fonttype":42,"ps.fonttype":42})

def load(path):
    with open(path,"rb") as f:
        raw = pickle.load(f)
    out = []
    for item in raw:
        a,b,c,d = item[0],item[1],item[2],item[3]
        out.append((np.asarray(a,np.float32),np.asarray(b,np.float32),
                    np.asarray(c,np.float32),np.asarray(d,np.float32)))
    print(f"Loaded {len(out):,} from {path.name}")
    return out

def valid(t):
    return np.sum(np.linalg.norm(t,axis=-1)>0.01)>=4

def hdg(t):
    d = t[-1]-t[-2] if len(t)>=2 else np.array([1,0])
    return float(np.arctan2(d[1],d[0])) if np.linalg.norm(d)>1e-6 else 0.0

def box(ax,pos,h,color):
    hl,hw=2.25,1.0
    pts=np.array([[hl,hw],[hl,-hw],[-hl,-hw],[-hl,hw]],np.float32)
    c,s=np.cos(h),np.sin(h)
    R=np.array([[c,-s],[s,c]],np.float32)
    ax.add_patch(MplPolygon((R@pts.T).T+pos,closed=True,
        edgecolor=color,facecolor=color,alpha=0.35,lw=1.2,zorder=4))

def agent(ax,hist,fut,color,label=None):
    o=hist[-1]
    h=hist-o; f=fut-o
    ax.plot(h[:,0],h[:,1],'--',color=color,alpha=0.4,lw=1.5,zorder=3)
    ax.plot(f[:,0],f[:,1],'-', color=color,alpha=1.0,lw=2.0,label=label,zorder=3)
    ax.plot(f[-1,0],f[-1,1],'o',color=color,ms=6,zorder=5)
    box(ax,h[-1],hdg(h),color)

def style(ax,title):
    ax.set_facecolor("#f0f0f0")
    ax.set_xlim(-AXIS_LIM,AXIS_LIM); ax.set_ylim(-AXIS_LIM,AXIS_LIM)
    ax.set_aspect("equal")
    ax.grid(True,ls="--",lw=0.4,alpha=0.5,color="white")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title(title,fontsize=13,fontweight="bold",pad=8)

def pair(ac,aa,bs,as_):
    for ax,s,t,col in[(ac,bs,"Clean",CLEAN_COLOR),(aa,as_,"Adversarial",ADV_COLOR)]:
        eh,ef,nh,nf=s
        agent(ax,eh,ef,EGO_COLOR,label="Ego")
        first=True
        for n in range(nh.shape[0]):
            if not valid(nh[n]): continue
            agent(ax,nh[n],nf[n],col,label="Neighbour" if first else None)
            first=False
        style(ax,t)

def main():
    OUT_DIR.mkdir(parents=True,exist_ok=True)
    base=load(BASE_CACHE)
    adv =load(ADV_CACHE)
    n=min(len(base),len(adv))
    idxs=np.linspace(50,n-50,6,dtype=int)
    leg=[mpatches.Patch(facecolor=c,edgecolor="k",lw=0.5,label=l)
         for c,l in[(EGO_COLOR,"Ego"),(CLEAN_COLOR,"Clean nbr"),(ADV_COLOR,"Adv nbr")]]

    for i,idx in enumerate(idxs):
        fig,(ac,aa)=plt.subplots(1,2,figsize=(12,6),gridspec_kw={"wspace":0.22})
        pair(ac,aa,base[idx],adv[idx])
        fig.legend(handles=leg,loc="lower center",ncol=3,bbox_to_anchor=(0.5,-0.06),fontsize=11)
        fig.suptitle(f"Scene {idx}",fontsize=14,fontweight="bold",y=1.02)
        fig.tight_layout()
        fig.savefig(OUT_DIR/f"adv_{idx:05d}.png",dpi=DPI,bbox_inches="tight")
        fig.savefig(OUT_DIR/f"adv_{idx:05d}.pdf",bbox_inches="tight")
        plt.close(fig)
        print(f"[{i+1}/6] adv_{idx:05d}.png")

    fig,axes=plt.subplots(3,2,figsize=(12,16),gridspec_kw={"hspace":0.36,"wspace":0.22})
    for row,idx in enumerate(idxs[:3]):
        pair(axes[row,0],axes[row,1],base[idx],adv[idx])
        axes[row,0].set_title(f"Clean (scene {idx})",fontsize=12,fontweight="bold")
        axes[row,1].set_title(f"Adversarial (scene {idx})",fontsize=12,fontweight="bold")
    fig.legend(handles=leg,loc="lower center",ncol=3,bbox_to_anchor=(0.5,-0.01),fontsize=12)
    fig.suptitle("Clean vs Adversarial — nuScenes",fontsize=15,fontweight="bold")
    fig.savefig(OUT_DIR/"summary_grid.png",dpi=DPI,bbox_inches="tight")
    fig.savefig(OUT_DIR/"summary_grid.pdf",bbox_inches="tight")
    plt.close(fig)
    print("Done ->",OUT_DIR)

if __name__=="__main__":
    main()
