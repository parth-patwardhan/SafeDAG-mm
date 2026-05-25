"""
camera_bev_v2.py - FIXED: road_segment + all vehicles + dividers
Author: Parth Patwardhan (st188889)
"""
import os, sys, argparse, json, numpy as np
from PIL import Image
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import matplotlib.animation as animation
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)
import torch
from src.models.safe_dag_lstm import SafeDAGLSTM
CATS = {'vehicle.car','vehicle.truck','vehicle.bus.rigid','vehicle.bus.bendy','vehicle.motorcycle'}

def draw_road(ax, rp, dp, ld, rd):
    for p in dp: ax.add_patch(MplPolygon(p,closed=True,fc='#333333',ec='none',lw=0,alpha=0.35,zorder=0))
    for p in rp: ax.add_patch(MplPolygon(p,closed=True,fc='#4A4A4A',ec='#555555',lw=0.3,alpha=0.95,zorder=1))
    for d in rd: ax.plot(d[:,0],d[:,1],'-',color='#FFD54F',lw=0.8,alpha=0.5,zorder=2)
    for l in ld: ax.plot(l[:,0],l[:,1],'--',color='#AAAAAA',lw=0.5,alpha=0.4,zorder=2)

def draw_veh(ax, x, y, h, col, w=1.8, l=4.0, a=0.95, z=5, ec='white'):
    c,s = np.cos(h),np.sin(h); hw,hl = w/2,l/2
    cn = np.array([[-hl,-hw],[hl,-hw],[hl,hw],[-hl,hw]]) @ np.array([[c,s],[-s,c]]) + [x,y]
    ax.add_patch(plt.Polygon(cn,closed=True,fc=col,ec=ec,lw=1.0,alpha=a,zorder=z))
    ax.plot(x+hl*0.6*c,y+hl*0.6*s,marker=(3,0,np.degrees(h)-90),markersize=3,color='white',zorder=z+1)

def hfp(a,b):
    dx,dy = b[0]-a[0],b[1]-a[1]
    return np.arctan2(dy,dx) if abs(dx)>0.01 or abs(dy)>0.01 else 0.0

def yaw(r):
    w,x,y,z = r; return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))

@torch.no_grad()
def pred_safe(mdl,eo,no,nf,m,pv,bd,bm,d):
    mdl.eval()
    def t(x): return torch.from_numpy(np.array(x,np.float32)).unsqueeze(0).to(d)
    return mdl(t(eo),t(no),t(m).bool(),torch.from_numpy(np.array(pv,np.int64)).unsqueeze(0).to(d),
               t(bd),t(bm),t(nf),apply_safety=True).squeeze(0).cpu().numpy()

def get_cam(nusc,toks,cam='CAM_FRONT'):
    out=[]
    for st in toks:
        s=nusc.get('sample',st)
        if cam in s['data']:
            sd=nusc.get('sample_data',s['data'][cam]); p=os.path.join(nusc.dataroot,sd['filename'])
            out.append(p if os.path.exists(p) else None)
        else: out.append(None)
    return out

def get_vehs(nusc,toks,origin):
    per={}
    for ti,st in enumerate(toks):
        s=nusc.get('sample',st); vs=[]
        for at in s['anns']:
            a=nusc.get('sample_annotation',at)
            if a['category_name'] not in CATS: continue
            pos=np.array(a['translation'][:2],np.float32)-origin
            if np.linalg.norm(pos)>60: continue
            vs.append({'x':pos[0],'y':pos[1],'h':yaw(a['rotation']),'w':a['size'][0],'l':a['size'][1]})
        per[ti]=vs
    return per

def get_map(nm,origin):
    rp,dp,ld,rd=[],[],[],[]
    try:
        for rec in nm.road_segment:
            for tk in rec['polygon_tokens']:
                p=nm.extract_polygon(tk)
                if p and not p.is_empty:
                    c=(np.array(p.exterior.coords)-origin).astype(np.float32)
                    if np.any(np.linalg.norm(c,axis=1)<80): rp.append(c)
    except: pass
    try:
        for rec in nm.drivable_area:
            for tk in rec['polygon_tokens']:
                p=nm.extract_polygon(tk)
                if p and not p.is_empty:
                    c=(np.array(p.exterior.coords)-origin).astype(np.float32)
                    if np.any(np.linalg.norm(c,axis=1)<80): dp.append(c)
    except: pass
    try:
        for rec in nm.road_divider:
            lt=rec.get('line_token','')
            if lt:
                l=nm.extract_line(lt)
                if l and not l.is_empty:
                    c=(np.array(l.coords)-origin).astype(np.float32)
                    if np.any(np.linalg.norm(c,axis=1)<80): rd.append(c)
    except: pass
    try:
        for rec in nm.lane_divider:
            lt=rec.get('line_token','')
            if lt:
                l=nm.extract_line(lt)
                if l and not l.is_empty:
                    c=(np.array(l.coords)-origin).astype(np.float32)
                    if np.any(np.linalg.norm(c,axis=1)<80): ld.append(c)
    except: pass
    return rp,dp,ld,rd

def gen_vid(scene,adv,spred,cframes,pvehs,rinfo,opath,fps=2):
    eo,ef=scene['ego_obs'],scene['ego_fut']; ol,pl=len(eo),len(ef); ts=ol+pl
    efull=np.concatenate([eo,ef]); afull=np.concatenate([adv['obs'],adv['fut']])
    ap=[efull,afull]
    if spred is not None: ap.append(spred)
    for sv in pvehs.values():
        for v in sv: ap.append(np.array([[v['x'],v['y']]]))
    cp=np.concatenate(ap); vv=cp[np.any(np.abs(cp)>1e-6,axis=1)]
    mg=20
    xl=(vv[:,0].min()-mg,vv[:,0].max()+mg) if len(vv) else (-50,50)
    yl=(vv[:,1].min()-mg,vv[:,1].max()+mg) if len(vv) else (-50,50)
    fig=plt.figure(figsize=(30,10)); fig.patch.set_facecolor('#0D0D0D')
    gs=fig.add_gridspec(1,3,width_ratios=[1.3,1,1],wspace=0.03)
    axc=fig.add_subplot(gs[0]); axo=fig.add_subplot(gs[1]); axa=fig.add_subplot(gs[2])

    def dbev(ax,st,sa=False,ss=False):
        ax.clear(); ax.set_facecolor('#1A1A1A'); ax.set_xlim(xl); ax.set_ylim(yl); ax.set_aspect('equal')
        for sp in ax.spines.values(): sp.set_color('#333333')
        ax.tick_params(colors='#555555',labelsize=6)
        draw_road(ax,scene.get('rp',[]),scene.get('dp',[]),scene.get('ld',[]),scene.get('rd',[]))
        for g in range(-150,151,20): ax.axhline(y=g,color='#222222',lw=0.15); ax.axvline(x=g,color='#222222',lw=0.15)
        ip=st>=ol
        if st>0:
            tr=max(0,st-6); ax.plot(efull[tr:st+1,0],efull[tr:st+1,1],'-',color='#4FC3F7',lw=2.5,alpha=0.8,zorder=4)
        if ss and spred is not None and ip:
            ps=st-ol; ax.plot(spred[:ps+1,0],spred[:ps+1,1],'-',color='#00E676',lw=3.5,alpha=0.9,zorder=9)
            ax.plot(spred[:ps+1,0],spred[:ps+1,1],'-',color='#00E676',lw=7,alpha=0.15,zorder=8)
        if ip: ax.plot(ef[:,0],ef[:,1],'--',color='#4FC3F7',lw=1,alpha=0.2,zorder=3)
        for v in pvehs.get(st,[]):
            draw_veh(ax,v['x'],v['y'],v['h'],'#4CAF50',w=max(v['w'],1.5),l=max(v['l'],3.5),a=0.75,z=7,ec='#A5D6A7')
        if sa and st<len(afull):
            t2=max(0,st-4); ax.plot(afull[t2:st+1,0],afull[t2:st+1,1],'-',color='#FF1744',lw=2.5,alpha=0.85,zorder=6)
            h=hfp(afull[max(0,st-1)],afull[st]) if st>0 else 0
            draw_veh(ax,afull[st,0],afull[st,1],h,'#FF1744',w=2.0,l=4.5,z=11,ec='#FF8A80')
            ax.add_patch(plt.Circle((afull[st,0],afull[st,1]),2.0,color='#FF1744',alpha=0.08,zorder=2))
        if st<len(efull):
            h=hfp(efull[max(0,st-1)],efull[st]) if st>0 else 0
            draw_veh(ax,efull[st,0],efull[st,1],h,'#00E676' if(ss and ip) else '#2196F3',z=12,ec='white')
        tsec=st*0.5; ph='OBSERVE' if not ip else 'PREDICT'; pc='#4FC3F7' if not ip else '#FFB74D'
        ax.text(xl[0]+1,yl[1]-2,f'{tsec:.1f}s {ph}',color=pc,fontsize=9,fontweight='bold',zorder=20,
                bbox=dict(boxstyle='round,pad=0.2',fc='#1A1A1A',alpha=0.85))
        if ss and ip and rinfo:
            sx=xl[1]-1; s2='AVOIDED' if rinfo['avoided'] else 'COLLISION'; sc='#00E676' if rinfo['avoided'] else '#FF1744'
            ax.text(sx,yl[0]+4,s2,color=sc,fontsize=9,fontweight='bold',ha='right',zorder=20,
                    bbox=dict(boxstyle='round,pad=0.2',fc='#1A1A1A',ec=sc,alpha=0.9))
            ax.text(sx,yl[0]+1.5,f"Min: {rinfo['min_dist']:.1f}m | Road: {rinfo['on_road_pct']:.0f}%",
                    color='#AAA',fontsize=7,ha='right',fontfamily='monospace',zorder=20)
        ax.plot([xl[0]+2,xl[0]+12],[yl[0]+2,yl[0]+2],'-',color='white',lw=1.2,zorder=20)
        ax.text(xl[0]+7,yl[0]+3,'10m',color='white',fontsize=6,ha='center',zorder=20)

    def df(st):
        axc.clear(); axc.set_facecolor('#1A1A1A'); axc.set_xticks([]); axc.set_yticks([])
        for sp in axc.spines.values(): sp.set_color('#333333')
        if st<len(cframes) and cframes[st]:
            try: axc.imshow(Image.open(cframes[st]))
            except: axc.text(0.5,0.5,'No frame',color='#666',fontsize=14,ha='center',va='center',transform=axc.transAxes)
        else: axc.text(0.5,0.5,'No frame',color='#666',fontsize=14,ha='center',va='center',transform=axc.transAxes)
        tsec=st*0.5; ph='OBSERVE' if st<ol else 'PREDICT'
        axc.set_title(f'nuScenes CAM_FRONT ({tsec:.1f}s)',fontsize=11,fontweight='bold',color='#4FC3F7',pad=6)
        axo.set_title('BEV Original',fontsize=11,fontweight='bold',color='white',pad=6)
        dbev(axo,st,False,False)
        axa.set_title('BEV + Adversarial + SafeDAG',fontsize=11,fontweight='bold',color='#FF1744',pad=6)
        dbev(axa,st,True,True)
        return []

    an=animation.FuncAnimation(fig,df,frames=ts,interval=1000//fps,blit=False)
    try:
        wr=animation.FFMpegWriter(fps=fps,bitrate=4000,extra_args=['-vcodec','libx264','-pix_fmt','yuv420p'])
        an.save(opath,writer=wr,dpi=150); print(f"    OK {opath}")
    except Exception as e:
        print(f"    FAIL {e}")
        try: an.save(opath.replace('.mp4','.gif'),writer=animation.PillowWriter(fps=fps),dpi=80)
        except: pass
    plt.close()

def main():
    pa=argparse.ArgumentParser()
    pa.add_argument('--data_root',default='/data/public/Nuscenes/v1.0-trainval')
    pa.add_argument('--version',default='v1.0-trainval')
    pa.add_argument('--checkpoint',default=None)
    pa.add_argument('--n_candidates',type=int,default=60)
    pa.add_argument('--n_videos',type=int,default=15)
    pa.add_argument('--camera',default='CAM_FRONT')
    pa.add_argument('--device',default='auto')
    args=pa.parse_args()
    dev=torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else args.device if args.device!='auto' else 'cpu')
    if not args.checkpoint: args.checkpoint=os.path.join(PROJECT_ROOT,'checkpoints','final_nuscenes_comparison','safedag.pt')
    odir=os.path.join(PROJECT_ROOT,'outputs','thesis_figures','camera_bev_v2'); os.makedirs(odir,exist_ok=True)
    print("Loading model..."); mdl=SafeDAGLSTM(hidden_dim=128).to(dev)
    mdl.load_state_dict(torch.load(args.checkpoint,map_location=dev,weights_only=True)); mdl.eval()
    from nuscenes.nuscenes import NuScenes; from nuscenes.map_expansion.map_api import NuScenesMap
    print("Loading nuScenes..."); nusc=NuScenes(version=args.version,dataroot=args.data_root,verbose=False)
    maps={}
    for log in nusc.log:
        loc=log['location']
        if loc not in maps:
            try: maps[loc]=NuScenesMap(dataroot=args.data_root,map_name=loc)
            except: pass
    ol,pl,M=8,12,6; sl=ol+pl
    from src.adversarial.lane_adversarial import generate_lane_adversarial
    from src.training.train_final import sample_drivable_boundary
    print(f"Scanning {args.n_candidates} scenes...")
    cands=[]
    for si,sr in enumerate(nusc.scene):
        if len(cands)>=args.n_candidates: break
        log=nusc.get('log',sr['log_token']); loc=log['location']
        if loc not in maps: continue
        nm=maps[loc]; toks=[]; tk=sr['first_sample_token']
        while tk: toks.append(tk); s=nusc.get('sample',tk); tk=s['next'] if s['next'] else None
        if len(toks)<sl: continue
        eps=[]
        for st in toks:
            s=nusc.get('sample',st); sd=nusc.get('sample_data',s['data']['LIDAR_TOP'])
            ep=nusc.get('ego_pose',sd['ego_pose_token']); eps.append(np.array(ep['translation'][:2],np.float32))
        start=max(0,len(toks)//2-sl//2)
        if start+sl>len(toks): continue
        origin=eps[start+ol-1].copy()
        et=np.stack(eps[start:start+sl]); eo=(et[:ol]-origin).astype(np.float32); ef=(et[ol:]-origin).astype(np.float32)
        wtoks=toks[start:start+sl]; cfs=get_cam(nusc,wtoks,args.camera)
        nv=sum(1 for f in cfs if f)
        if nv<sl*0.8: continue
        pv=get_vehs(nusc,wtoks,origin); tv=sum(len(v) for v in pv.values())
        at2={}
        for ti,st in enumerate(wtoks):
            s=nusc.get('sample',st)
            for a in s['anns']:
                ann=nusc.get('sample_annotation',a)
                if ann['category_name'] not in CATS: continue
                inst=ann['instance_token']
                if inst not in at2: at2[inst]={}
                at2[inst][ti]=np.array(ann['translation'][:2],np.float32)-origin
        nbs=[]
        for inst,trk in at2.items():
            if sum(1 for t in range(ol) if t in trk)<ol//2: continue
            no=np.zeros((ol,2),np.float32); nf=np.zeros((pl,2),np.float32)
            for i in range(ol):
                if i in trk: no[i]=trk[i]
            for i in range(pl):
                if(ol+i)in trk: nf[i]=trk[ol+i]
            if np.linalg.norm(no[-1])>50: continue
            nbs.append({'obs':no,'fut':nf})
        if len(nbs)<2: continue
        rp,dp,ld,rd=get_map(nm,origin)
        if len(rp)<1 and len(dp)<2: continue
        try: adv=generate_lane_adversarial(eo,ef,nm,origin,ol,pl)
        except: continue
        noa=np.zeros((M,ol,2),np.float32); nfa=np.zeros((M,pl,2),np.float32)
        ma=np.zeros(M,np.float32); pa3=np.zeros(M,np.int64)
        for i,nb in enumerate(nbs[:M-1]):
            noa[i]=nb['obs']; nfa[i]=nb['fut']
            if np.any(np.abs(nb['obs'])>1e-6): ma[i]=1.0
        noa[M-1,:min(adv['obs'].shape[0],ol)]=adv['obs'][:ol]
        nfa[M-1,:min(adv['fut'].shape[0],pl)]=adv['fut'][:pl]
        ma[M-1]=1.0; pa3[M-1]=1
        bd,bm=sample_drivable_boundary(nm,origin[0],origin[1])
        sp=pred_safe(mdl,eo,noa,nfa,ma,pa3,bd,bm,dev)
        ml2=min(len(sp),len(adv['fut'][:pl]))
        md=np.linalg.norm(sp[:ml2]-adv['fut'][:ml2],axis=1).min()
        orp=100.0
        try:
            from shapely.geometry import Point; from shapely.ops import unary_union; from shapely.geometry import Polygon as SP2
            sh=[SP2(x) for x in rp if len(x)>=3]; sh=[p for p in sh if p.is_valid]
            if sh: ru=unary_union(sh); ct=sum(1 for pt in sp if ru.contains(Point(pt[0],pt[1]))); orp=ct/max(len(sp),1)*100
        except: pass
        ri={'min_dist':float(md),'avoided':md>=2.0,'on_road_pct':orp}
        sc=min(len(rp),10)*4+min(tv//sl,8)*6+min(len(ld),15)*2+min(len(rd),10)*2
        if np.linalg.norm(adv['fut'],axis=1).max()<40: sc+=25
        if np.linalg.norm(ef[-1]-ef[0])>5: sc+=20
        cands.append({'sn':sr['name'],'loc':loc,'sc':sc,'tv':tv//sl,'nrp':len(rp),
            'eo':eo,'ef':ef,'nbs':nbs,'adv':adv,'sp':sp,'rp':rp,'dp':dp,'ld':ld,'rd':rd,'cf':cfs,'pv':pv,'ri':ri})
        print(f"  [{len(cands):3d}] {sr['name']:<18} sc={sc:3d} | v/s={tv//sl:2d} | rseg={len(rp):2d}")
    cands.sort(key=lambda c:c['sc'],reverse=True); sel=cands[:args.n_videos]
    print(f"\nGenerating {len(sel)} videos...")
    for rk,c in enumerate(sel):
        print(f"  {rk+1}/{len(sel)}: {c['sn']} (sc={c['sc']})")
        sd={'ego_obs':c['eo'],'ego_fut':c['ef'],'neighbours':c['nbs'],
            'rp':c['rp'],'dp':c['dp'],'ld':c['ld'],'rd':c['rd'],'scene_name':c['sn']}
        gen_vid(sd,c['adv'],c['sp'],c['cf'],c['pv'],c['ri'],
                os.path.join(odir,f'{rk+1:02d}_{c["sn"]}_cam_bev.mp4'))
    print(f"  Done! Videos at: {odir}")

if __name__=="__main__": main()
