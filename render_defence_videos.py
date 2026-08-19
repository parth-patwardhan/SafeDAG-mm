#!/usr/bin/env python3
"""
render_defence_videos.py  --  final, self-contained renderer for the 3 defence clips
====================================================================================
One script, tested end to end. macOS (Intel i7) or cluster; CPU only.
    pip install numpy matplotlib imageio-ffmpeg

Three outputs:
  advgen_3panel.mp4   three attack families side by side; the middle panel is a
                      clean "cut in from the front, then collide"
  without_safedag.mp4 the ego follows its own path into the adversary
  with_safedag.mp4    same scene, the safe path is chosen (auto-held at the end)

Use real data (see the .npz contracts below) or --demo to check the look first:
    python render_defence_videos.py advgen --demo
    python render_defence_videos.py safe   --demo --adv   -o without_safedag.mp4
    python render_defence_videos.py safe   --demo --safe  -o with_safedag.mp4
Post-processing helpers (no re-render needed):
    python render_defence_videos.py hold    in.mp4 out.mp4 2.6
    python render_defence_videos.py compose left.mp4 mid.mp4 right.mp4 advgen_3panel.mp4
"""
import os, sys, argparse, subprocess, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.lines import Line2D
from matplotlib import animation

# ---- palette / constants ----------------------------------------------------
C_EGO="#1E5BB8"; C_SAFE="#1E9E5B"; C_ADV="#E8740C"; C_OTHER="#9AA3B2"
C_MODE="#B7C2D6"; C_LANE="#C9D2E0"; C_GT="#5A6B8C"; C_OK="#1E9E5B"; C_BAD="#C8453B"
VEH_L, VEH_W = 4.5, 2.0

def _ffmpeg():
    try:
        import imageio_ffmpeg; return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"

def _writer(fps):
    try:
        import imageio_ffmpeg
        matplotlib.rcParams["animation.ffmpeg_path"]=imageio_ffmpeg.get_ffmpeg_exe()
        return animation.FFMpegWriter(fps=fps,bitrate=2600,extra_args=["-pix_fmt","yuv420p"])
    except Exception:
        return animation.PillowWriter(fps=fps)

# ---- geometry ---------------------------------------------------------------
def _box(cx,cy,th,L=VEH_L,W=VEH_W):
    c=np.array([[L/2,W/2],[L/2,-W/2],[-L/2,-W/2],[-L/2,W/2]])
    R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); return c@R.T+[cx,cy]
def _yaw(a,b):
    d=np.asarray(b)-np.asarray(a); return np.arctan2(d[1],d[0]) if np.hypot(*d)>1e-6 else 0.0
def _interp(t,n):
    t=np.asarray(t,float);
    if len(t)==n: return t.copy()
    s=np.linspace(0,1,len(t)); u=np.linspace(0,1,n)
    return np.column_stack([np.interp(u,s,t[:,0]),np.interp(u,s,t[:,1])])
def _limits(arrs,pad=5,minh=16):
    p=np.vstack([np.asarray(a).reshape(-1,2) for a in arrs])
    xl=(p[:,0].min()-pad,p[:,0].max()+pad); yl=(p[:,1].min()-pad,p[:,1].max()+pad)
    if yl[1]-yl[0]<minh: c=.5*(yl[0]+yl[1]); yl=(c-minh/2,c+minh/2)
    return xl,yl
def _axes(ax,lanes,others,xl,yl,scale=True):
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color("#D9DEE8")
    for ln in lanes: ln=np.asarray(ln); ax.plot(ln[:,0],ln[:,1],ls=(0,(6,5)),color=C_LANE,lw=1.2,zorder=1)
    for o in others:
        o=np.asarray(o); ax.add_patch(MplPolygon(_box(o[0],o[1],0),closed=True,fc=C_OTHER,ec="#7C8696",lw=1,alpha=.85,zorder=2))
    if scale:
        ax.plot([xl[0]+1,xl[0]+11],[yl[0]+1.1,yl[0]+1.1],color="#5A6B8C",lw=2)
        ax.text(xl[0]+6,yl[0]+1.7,"10 m",color="#5A6B8C",fontsize=7.5,ha="center")
def _veh(ax,c,th,color,alpha=1.,z=5):
    ax.add_patch(MplPolygon(_box(c[0],c[1],th),closed=True,fc=color,ec="#222",lw=1,alpha=alpha,zorder=z))

# ---- corrected cut-in adversary (built off the ego's real future) -----------
def generate_cutin_from_front(ego_obs,ego_fut,obs_len=8,pred_len=12,dt=.5,
                              side="right",lead_m=11.0,lane_w=3.5,collide_frac=.62):
    ego_obs=np.asarray(ego_obs,float).reshape(-1,2); ego_fut=np.asarray(ego_fut,float).reshape(-1,2)
    pred_len=len(ego_fut); obs_len=len(ego_obs)
    span=ego_fut[-1]-ego_obs[0]
    if np.linalg.norm(span)<1e-6: span=np.array([1.,0.])
    fwd=span/np.linalg.norm(span); left=np.array([-fwd[1],fwd[0]])
    lat=left*(lane_w if side=="left" else -lane_w)
    k_c=int(np.clip(round(collide_frac*pred_len),1,pred_len-1))
    fut=np.zeros((pred_len,2))
    for i in range(pred_len):
        s=(i+1)/k_c; gap=lead_m*(1-s); merge=max(0.,1-s)**1.3
        fut[i]=ego_fut[i]+fwd*gap+lat*merge
    fut[k_c-1]=ego_fut[k_c-1]
    obs=np.zeros((obs_len,2))
    for j in range(obs_len):
        obs[j]=ego_obs[j]+fwd*(lead_m+0.9*(obs_len-1-j))+lat
    return {"obs":obs.astype(np.float32),"fut":fut.astype(np.float32),"min_dist":0.0,"type":"lane_change"}

# ---- IO ---------------------------------------------------------------------
def _load(path):
    if path.endswith(".npz"):
        z=np.load(path,allow_pickle=True); d={k:z[k] for k in z.files}
        for k in ("others","lanes","families"):
            if k in d: d[k]=d[k].item() if k=="families" else list(d[k])
        return d
    with open(path,"rb") as f: return pickle.load(f)

def _demo_lanes(): return [np.column_stack([np.linspace(-24,34,40),np.full(40,y)]) for y in (0,-3.5,3.5)]

# ---- renderer: single safe scene (with or without) --------------------------
def render_safe(sc,out,fps=20,lead=1.0,tail_hold=2.6,dpi=120):
    T=np.asarray(sc["modes"]).shape[1]; n=max(2,int(round(T*float(sc["dt"])*fps))); nlead=int(round(lead*fps))
    eh=np.asarray(sc["ego_hist"]); el=eh[-1]
    modes=[_interp(m,n) for m in sc["modes"]]
    safe=np.vstack([el,_interp(sc["safe_traj"],n)]); hs=[_yaw(safe[max(0,i-1)],safe[i]) for i in range(len(safe))]
    adv=_interp(sc["adv_traj"],n) if sc.get("adv_traj") is not None else None
    ha=[_yaw(adv[max(0,i-1)],adv[i]) for i in range(n)] if adv is not None else None
    others=[np.asarray(o) for o in sc.get("others",[])]
    xl,yl=_limits([eh,safe]+modes+([adv] if adv is not None else [])+others)
    fig,ax=plt.subplots(figsize=(11.6,5.6),dpi=dpi); fig.patch.set_facecolor("white")
    total=nlead+n
    def fr(f):
        ax.clear(); _axes(ax,sc.get("lanes",[]),others,xl,yl)
        k=0 if f<nlead else min(f-nlead,n-1); kk=k+1; aa=1. if f>=nlead else (f+1)/max(nlead,1)
        ax.plot(eh[:,0],eh[:,1],color=C_EGO,lw=2,alpha=.55,zorder=3)
        for m in modes: ax.plot(m[:,0],m[:,1],color=C_MODE,lw=1,alpha=.5,zorder=2)
        if adv is not None:
            ax.plot(adv[:k+1,0],adv[:k+1,1],color=C_ADV,lw=2.2,alpha=.7*aa,zorder=3); _veh(ax,adv[k],ha[k],C_ADV,aa,5)
        ax.plot(safe[:kk+1,0],safe[:kk+1,1],color=C_SAFE,lw=3,zorder=4); _veh(ax,safe[kk],hs[kk],C_EGO,1,6)
        egb=_box(*safe[kk],hs[kk]); d=np.inf; hit=False
        tgt=([_box(*adv[k],ha[k])] if adv is not None else [])+[_box(o[0],o[1],0) for o in others]
        for tb in tgt:
            dd=np.min([np.linalg.norm(egb[a]-tb[b]) for a in range(4) for b in range(4)]); d=min(d,dd); hit=hit or dd<0.4
        col=C_BAD if hit else C_OK
        ax.text(.5,1.03,f"SafeDAG-MM  ·  {sc.get('scene_id','scene')}  ·  {sc.get('attack','')}",transform=ax.transAxes,
                ha="center",va="bottom",fontsize=12.5,fontweight="bold",color="#1E2761")
        ax.text(.5,.965,("COLLISION" if hit else f"COLLISION-FREE   ·   min sep {d:4.1f} m   ·   feasible"),
                transform=ax.transAxes,ha="center",va="top",fontsize=10.5,fontweight="bold",color=col,
                bbox=dict(boxstyle="round,pad=0.3",fc="white",ec=col,lw=1.2))
        return []
    leg=[Line2D([0],[0],color=C_EGO,lw=2,label="Ego"),Line2D([0],[0],color=C_SAFE,lw=3,label="Selected safe"),
         Line2D([0],[0],color=C_MODE,lw=1,label="K=6 modes")]
    if adv is not None: leg.append(Line2D([0],[0],color=C_ADV,lw=2,label="Adversary"))
    fig.legend(handles=leg,loc="lower center",ncol=len(leg),frameon=False,fontsize=9.5,bbox_to_anchor=(.5,0))
    fig.subplots_adjust(left=.02,right=.98,top=.90,bottom=.10)
    tmp=out if tail_hold<=0 else out.replace(".mp4","_raw.mp4")
    _save(fig,fr,total,fps,tmp)
    if tail_hold>0:
        hold_last_frame(tmp,out,tail_hold);  os.remove(tmp)

# ---- renderer: 3-family generation (middle = cut-in-from-front) -------------
def render_advgen(sc,out,fps=20,lead=1.2,dpi=120):
    dt=float(sc["dt"]); eh=np.asarray(sc["ego_hist"]); ef=np.asarray(sc["ego_future"])
    T=len(ef); n=max(2,int(round(T*dt*fps))); nlead=int(round(lead*fps))
    fam=sc["families"]  # dict name -> {adv_traj, adv_hist(optional)}
    names=list(fam.keys())
    advs=[(nm,_interp(fam[nm]["adv_traj"],n),
           (np.asarray(fam[nm]["adv_hist"]) if fam[nm].get("adv_hist") is not None else None)) for nm in names]
    ah=[[ _yaw(a[max(0,i-1)],a[i]) for i in range(n)] for _,a,_ in advs]
    efn=_interp(ef,n); others=[np.asarray(o) for o in sc.get("others",[])]
    xl,yl=_limits([eh,efn]+[a for _,a,_ in advs]+others)
    fig,axs=plt.subplots(1,3,figsize=(13.2,4.9),dpi=dpi); fig.patch.set_facecolor("white")
    total=nlead+n
    def fr(f):
        k=0 if f<nlead else min(f-nlead,n-1); aa=1. if f>=nlead else (f+1)/max(nlead,1)
        for j,ax in enumerate(axs):
            ax.clear(); _axes(ax,sc.get("lanes",[]),others,xl,yl,scale=(j==0))
            ax.plot(eh[:,0],eh[:,1],color=C_EGO,lw=2,alpha=.6,zorder=3)
            ax.plot(efn[:,0],efn[:,1],color=C_GT,lw=1.6,ls=(0,(5,4)),alpha=.8,zorder=3)
            _veh(ax,eh[-1],_yaw(eh[-2],eh[-1]),C_EGO,1,6)
            nm,a,_=advs[j]
            ax.plot(a[:k+1,0],a[:k+1,1],color=C_ADV,lw=2.4,alpha=.75*aa,zorder=3); _veh(ax,a[k],ah[j][k],C_ADV,aa,5)
            ax.set_title(nm,fontsize=12.5,fontweight="bold",color="#1E2761",pad=6)
        fig.suptitle(f"Adversarial generation  ·  {sc.get('scene_id','scene')}  ·  three families",
                     fontsize=13,fontweight="bold",color="#1E2761",y=.995)
        return []
    leg=[Line2D([0],[0],color=C_EGO,lw=2,label="Ego"),Line2D([0],[0],color=C_GT,lw=1.6,ls="--",label="Ego original future"),
         Line2D([0],[0],color=C_ADV,lw=2.4,label="Injected adversary")]
    fig.legend(handles=leg,loc="lower center",ncol=3,frameon=False,fontsize=9.5,bbox_to_anchor=(.5,0))
    fig.subplots_adjust(left=.02,right=.98,top=.86,bottom=.10,wspace=.06)
    _save(fig,fr,total,fps,out)

def _save(fig,fr,total,fps,out):
    a=animation.FuncAnimation(fig,fr,frames=total,blit=False)
    w=_writer(fps); o=out if not isinstance(w,animation.PillowWriter) else out.replace(".mp4",".gif")
    a.save(o,writer=w,dpi=fig.dpi); plt.close(fig); print(f"[done] {o}  ({total/fps:.1f}s)")

# ---- post-processing --------------------------------------------------------
def hold_last_frame(src,dst,seconds=2.6):
    subprocess.run([_ffmpeg(),"-y","-i",src,"-vf",f"tpad=stop_mode=clone:stop_duration={seconds}",
                    "-c:v","libx264","-pix_fmt","yuv420p","-an",dst],check=True,
                   stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    print(f"[hold] +{seconds}s -> {dst}")
def compose_3panel(left,mid,right,dst):
    subprocess.run([_ffmpeg(),"-y","-i",left,"-i",mid,"-i",right,
                    "-filter_complex","[0:v][1:v][2:v]hstack=inputs=3","-c:v","libx264","-pix_fmt","yuv420p",dst],
                   check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    print(f"[compose] -> {dst}")

# ---- demo scenes (watermark-free geometry checks) ---------------------------
def _demo_safe(adv=True):
    dt,H,T=.5,8,12; tt=np.linspace(0,1,T)
    eh=np.column_stack([np.linspace(-16,0,H),np.zeros(H)])
    fan=[]
    for aa in (-.16,-.08,0,.10,.20,-.28):
        ang=np.linspace(0,aa,T); fan.append(np.column_stack([np.cumsum(np.cos(ang)*2.05)+2,np.cumsum(np.sin(ang)*2.05)]))
    fan[2]=np.column_stack([2+24*tt,np.zeros(T)]); modes=np.array(fan); conf=np.array([.06,.1,.55,.11,.06,.12])
    if adv:
        ef=np.column_stack([2+24*tt,np.zeros(T)]); a=generate_cutin_from_front(eh,ef,H,T,dt,side="right")
        safe=np.column_stack([2+9*tt,3.2*tt**1.25]); adv_traj=a["fut"]; attack="lane_change"
        others=[np.array([-8,3.5]),np.array([30,-3.5])]
    else:
        safe=np.column_stack([2+22*tt,.6*np.sin(tt*1.5)]); adv_traj=None; attack="clean"
        others=[np.array([10,3.5]),np.array([22,-3.5]),np.array([28,3.5])]
    return dict(dt=dt,ego_hist=eh,modes=modes,conf=conf,safe_traj=safe,adv_traj=adv_traj,
                others=others,lanes=_demo_lanes(),scene_id="DEMO",attack=attack)
def _demo_advgen():
    dt,H,T=.5,8,12; tt=np.linspace(0,1,T)
    eh=np.column_stack([np.linspace(-16,0,H),np.zeros(H)]); ef=np.column_stack([2+24*tt,np.zeros(T)])
    cut=generate_cutin_from_front(eh,ef,H,T,dt,side="right")
    fam={"Lane-follow (tailgating)":dict(adv_traj=np.column_stack([np.linspace(12,17,T),np.zeros(T)]),adv_hist=None),
         "Lane-change / cut-in":dict(adv_traj=cut["fut"],adv_hist=cut["obs"]),
         "Template perturbation":dict(adv_traj=np.column_stack([np.linspace(6,22,T),np.concatenate([np.zeros(T//2),np.linspace(0,-3.3,T-T//2)])]),adv_hist=None)}
    return dict(dt=dt,ego_hist=eh,ego_future=ef,families=fam,
                others=[np.array([-8,3.5]),np.array([28,-3.5])],lanes=_demo_lanes(),scene_id="DEMO")

# ---- CLI --------------------------------------------------------------------
def main():
    if len(sys.argv)>=2 and sys.argv[1]=="hold":
        _,_,s,d=sys.argv[:4]; hold_last_frame(s,d,float(sys.argv[4]) if len(sys.argv)>4 else 2.6); return
    if len(sys.argv)>=2 and sys.argv[1]=="compose":
        _,_,l,m,r,d=sys.argv[:6]; compose_3panel(l,m,r,d); return
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["safe","advgen"])
    ap.add_argument("--data"); ap.add_argument("--demo",action="store_true")
    ap.add_argument("--adv",action="store_true"); ap.add_argument("--safe",action="store_true")
    ap.add_argument("-o","--out",default="video.mp4"); ap.add_argument("--fps",type=int,default=20)
    ap.add_argument("--hold",type=float,default=2.6)
    a=ap.parse_args()
    if not a.demo and not a.data: ap.error("give --data SCENE.npz or --demo")
    if a.mode=="safe":
        sc=_demo_safe(adv=not a.safe) if a.demo else _load(a.data)
        render_safe(sc,a.out,fps=a.fps,tail_hold=a.hold)
    else:
        sc=_demo_advgen() if a.demo else _load(a.data)
        render_advgen(sc,a.out,fps=a.fps)

if __name__=="__main__": main()
