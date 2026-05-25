"""
camera_bev_combined.py - Combines nuScenes camera footage with BEV visualization.
3 panels: CAM_FRONT | BEV Original | BEV Adversarial + SafeDAG-LSTM
Author: Parth Patwardhan (st188889), University of Stuttgart
"""
import os, sys, pickle, argparse, json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import matplotlib.animation as animation
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)
import torch
from src.models.safe_dag_lstm import SafeDAGLSTM

def draw_road(ax, polys, lanes):
    for p in polys:
        ax.add_patch(MplPolygon(p, closed=True, fc='#4A4A4A', ec='#5A5A5A', lw=0.5, alpha=0.95, zorder=1))
    for l in lanes:
        ax.plot(l[:,0], l[:,1], '--', color='#777777', lw=0.5, alpha=0.4, zorder=2)

def draw_vehicle(ax, x, y, h, color, w=1.8, l=4.0, alpha=0.95, zorder=5, ec='white'):
    cos_h, sin_h = np.cos(h), np.sin(h)
    hw, hl = w/2, l/2
    corners = np.array([[-hl,-hw],[hl,-hw],[hl,hw],[-hl,hw]])
    rot = np.array([[cos_h,-sin_h],[sin_h,cos_h]])
    rotated = corners @ rot.T + [x, y]
    ax.add_patch(plt.Polygon(rotated, closed=True, fc=color, ec=ec, lw=1.0, alpha=alpha, zorder=zorder))
    front = np.array([x + hl*0.6*cos_h, y + hl*0.6*sin_h])
    ax.plot(front[0], front[1], marker=(3,0,np.degrees(h)-90), markersize=3, color='white', zorder=zorder+1)

def heading_from_pts(p1, p2):
    dx, dy = p2[0]-p1[0], p2[1]-p1[1]
    return np.arctan2(dy, dx) if abs(dx)>0.01 or abs(dy)>0.01 else 0.0

@torch.no_grad()
def predict_safe(model, ego_obs, nb_obs, nb_fut, mask, prov, boundary, bmask, device):
    model.eval()
    def t(x): return torch.from_numpy(np.array(x, np.float32)).unsqueeze(0).to(device)
    pred = model(t(ego_obs), t(nb_obs), t(mask).bool(),
                 torch.from_numpy(np.array(prov, np.int64)).unsqueeze(0).to(device),
                 t(boundary), t(bmask), t(nb_fut), apply_safety=True)
    return pred.squeeze(0).cpu().numpy()

def get_camera_frames(nusc, sample_tokens, camera='CAM_FRONT'):
    frames = []
    for st in sample_tokens:
        sample = nusc.get('sample', st)
        if camera in sample['data']:
            sd = nusc.get('sample_data', sample['data'][camera])
            img_path = os.path.join(nusc.dataroot, sd['filename'])
            frames.append(img_path if os.path.exists(img_path) else None)
        else:
            frames.append(None)
    return frames

def generate_combined_video(scene, adv, safe_pred, camera_frames, replan_info, output_path, fps=2):
    ego_obs, ego_fut = scene['ego_obs'], scene['ego_fut']
    obs_len, pred_len = len(ego_obs), len(ego_fut)
    total_steps = obs_len + pred_len
    ego_full = np.concatenate([ego_obs, ego_fut])
    adv_full = np.concatenate([adv['obs'], adv['fut']])
    all_pts = [ego_full, adv_full]
    for nb in scene.get('neighbours', []):
        all_pts.append(np.concatenate([nb['obs'], nb['fut']]))
    if safe_pred is not None: all_pts.append(safe_pred)
    cp = np.concatenate(all_pts)
    v = cp[np.any(np.abs(cp)>1e-6, axis=1)]
    margin = 20
    xlim = (v[:,0].min()-margin, v[:,0].max()+margin) if len(v) else (-50,50)
    ylim = (v[:,1].min()-margin, v[:,1].max()+margin) if len(v) else (-50,50)
    fig = plt.figure(figsize=(30, 10))
    fig.patch.set_facecolor('#0D0D0D')
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1, 1], wspace=0.03)
    ax_cam = fig.add_subplot(gs[0])
    ax_orig = fig.add_subplot(gs[1])
    ax_adv = fig.add_subplot(gs[2])

    def draw_bev(ax, step, show_adv=False, show_safe=False):
        ax.clear(); ax.set_facecolor('#1A1A1A'); ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect('equal')
        for s in ax.spines.values(): s.set_color('#333333')
        ax.tick_params(colors='#555555', labelsize=6)
        draw_road(ax, scene.get('drivable_polygons',[]), scene.get('lane_lines',[]))
        for g in range(-150,151,20):
            ax.axhline(y=g, color='#222222', lw=0.2); ax.axvline(x=g, color='#222222', lw=0.2)
        is_pred = step >= obs_len
        if step > 0:
            tr = max(0, step-6)
            ax.plot(ego_full[tr:step+1,0], ego_full[tr:step+1,1], '-', color='#4FC3F7', lw=2.5, alpha=0.8, zorder=4)
        if show_safe and safe_pred is not None and is_pred:
            ps = step - obs_len
            ax.plot(safe_pred[:ps+1,0], safe_pred[:ps+1,1], '-', color='#00E676', lw=3.5, alpha=0.9, zorder=9)
            ax.plot(safe_pred[:ps+1,0], safe_pred[:ps+1,1], '-', color='#00E676', lw=7, alpha=0.15, zorder=8)
        if is_pred:
            ax.plot(ego_fut[:,0], ego_fut[:,1], '--', color='#4FC3F7', lw=1, alpha=0.2, zorder=3)
        for nb in scene.get('neighbours',[]):
            nf = np.concatenate([nb['obs'], nb['fut']])
            if step < len(nf) and np.any(np.abs(nf[step])>1e-6):
                t2 = max(0,step-4)
                ax.plot(nf[t2:step+1,0], nf[t2:step+1,1], '-', color='#66BB6A', lw=1.2, alpha=0.4, zorder=3)
                h = heading_from_pts(nf[max(0,step-1)], nf[step]) if step>0 else 0
                draw_vehicle(ax, nf[step,0], nf[step,1], h, '#4CAF50', alpha=0.7, zorder=7, ec='#A5D6A7')
        if show_adv and step < len(adv_full):
            t2 = max(0,step-4)
            ax.plot(adv_full[t2:step+1,0], adv_full[t2:step+1,1], '-', color='#FF1744', lw=2.5, alpha=0.85, zorder=6)
            h = heading_from_pts(adv_full[max(0,step-1)], adv_full[step]) if step>0 else 0
            draw_vehicle(ax, adv_full[step,0], adv_full[step,1], h, '#FF1744', w=2.0, l=4.5, zorder=11, ec='#FF8A80')
            ax.add_patch(plt.Circle((adv_full[step,0], adv_full[step,1]), 2.0, color='#FF1744', alpha=0.08, zorder=2))
        if step < len(ego_full):
            h = heading_from_pts(ego_full[max(0,step-1)], ego_full[step]) if step>0 else 0
            ec2 = '#00E676' if (show_safe and is_pred) else '#2196F3'
            draw_vehicle(ax, ego_full[step,0], ego_full[step,1], h, ec2, zorder=12, ec='white')
        t_sec = step*0.5; phase = 'OBSERVE' if not is_pred else 'PREDICT'
        pc = '#4FC3F7' if not is_pred else '#FFB74D'
        ax.text(xlim[0]+1, ylim[1]-2, f'{t_sec:.1f}s {phase}', color=pc, fontsize=9, fontweight='bold', zorder=20,
                bbox=dict(boxstyle='round,pad=0.2', fc='#1A1A1A', alpha=0.85))
        if show_safe and is_pred and replan_info:
            sx = xlim[1]-1
            st2 = 'AVOIDED' if replan_info['avoided'] else 'COLLISION'
            sc = '#00E676' if replan_info['avoided'] else '#FF1744'
            ax.text(sx, ylim[0]+4, st2, color=sc, fontsize=9, fontweight='bold', ha='right', zorder=20,
                    bbox=dict(boxstyle='round,pad=0.2', fc='#1A1A1A', ec=sc, alpha=0.9))
            ax.text(sx, ylim[0]+1.5, f"Min dist: {replan_info['min_dist']:.1f}m | Road: {replan_info['on_road_pct']:.0f}%",
                    color='#AAA', fontsize=7, ha='right', fontfamily='monospace', zorder=20,
                    bbox=dict(boxstyle='round,pad=0.15', fc='#1A1A1A', alpha=0.8))
        bx, by = xlim[0]+2, ylim[0]+2
        ax.plot([bx,bx+10],[by,by], '-', color='white', lw=1.2, zorder=20)
        ax.text(bx+5, by+1, '10m', color='white', fontsize=6, ha='center', zorder=20)

    def draw_frame(step):
        ax_cam.clear(); ax_cam.set_facecolor('#1A1A1A'); ax_cam.set_xticks([]); ax_cam.set_yticks([])
        for s in ax_cam.spines.values(): s.set_color('#333333')
        if step < len(camera_frames) and camera_frames[step] is not None:
            try:
                img = Image.open(camera_frames[step])
                ax_cam.imshow(img)
            except: ax_cam.text(0.5,0.5,'No frame',color='#666',fontsize=14,ha='center',va='center',transform=ax_cam.transAxes)
        else:
            ax_cam.text(0.5,0.5,'No frame',color='#666',fontsize=14,ha='center',va='center',transform=ax_cam.transAxes)
        t_sec = step*0.5; phase = 'OBSERVE' if step<obs_len else 'PREDICT'
        ax_cam.set_title(f'nuScenes CAM_FRONT ({t_sec:.1f}s — {phase})', fontsize=11, fontweight='bold', color='#4FC3F7', pad=6)
        ax_orig.set_title('BEV — Original scene', fontsize=11, fontweight='bold', color='white', pad=6)
        draw_bev(ax_orig, step, show_adv=False, show_safe=False)
        ax_adv.set_title('BEV — Adversarial + SafeDAG-LSTM', fontsize=11, fontweight='bold', color='#FF1744', pad=6)
        draw_bev(ax_adv, step, show_adv=True, show_safe=True)
        return []

    anim = animation.FuncAnimation(fig, draw_frame, frames=total_steps, interval=1000//fps, blit=False)
    try:
        writer = animation.FFMpegWriter(fps=fps, bitrate=4000, extra_args=['-vcodec','libx264','-pix_fmt','yuv420p'])
        anim.save(output_path, writer=writer, dpi=150)
        print(f"    \u2705 {output_path}")
    except Exception as e:
        print(f"    \u26a0\ufe0f MP4 failed: {e}")
        try: anim.save(output_path.replace('.mp4','.gif'), writer=animation.PillowWriter(fps=fps), dpi=80)
        except Exception as e2: print(f"    \u26a0\ufe0f GIF failed: {e2}")
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', default='/data/public/Nuscenes/v1.0-trainval')
    parser.add_argument('--version', default='v1.0-trainval')
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--n_candidates', type=int, default=60)
    parser.add_argument('--n_videos', type=int, default=15)
    parser.add_argument('--camera', default='CAM_FRONT')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    device = torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else args.device if args.device!='auto' else 'cpu')
    if args.checkpoint is None:
        args.checkpoint = os.path.join(PROJECT_ROOT, 'checkpoints', 'final_nuscenes_comparison', 'safedag.pt')
    output_dir = os.path.join(PROJECT_ROOT, 'outputs', 'thesis_figures', 'camera_bev_combined')
    os.makedirs(output_dir, exist_ok=True)
    print("Loading SafeDAG-LSTM...")
    model = SafeDAGLSTM(hidden_dim=128).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state); model.eval()
    print(f"  \u2705 Model loaded")
    from nuscenes.nuscenes import NuScenes
    from nuscenes.map_expansion.map_api import NuScenesMap
    print("Loading nuScenes...")
    nusc = NuScenes(version=args.version, dataroot=args.data_root, verbose=False)
    maps = {}
    for log in nusc.log:
        loc = log['location']
        if loc not in maps:
            try: maps[loc] = NuScenesMap(dataroot=args.data_root, map_name=loc)
            except: pass
    obs_len, pred_len, M = 8, 12, 6
    seq_len = obs_len + pred_len
    AGENT_CATS = {'vehicle.car','vehicle.truck','vehicle.bus.rigid','vehicle.bus.bendy','vehicle.motorcycle'}
    from src.adversarial.lane_adversarial import generate_lane_adversarial
    from src.training.train_final import sample_drivable_boundary
    print(f"\nScanning {args.n_candidates} scenes...")
    candidates = []
    for si, sr in enumerate(nusc.scene):
        if len(candidates) >= args.n_candidates: break
        log = nusc.get('log', sr['log_token']); loc = log['location']
        if loc not in maps: continue
        nusc_map = maps[loc]
        tokens = []; tok = sr['first_sample_token']
        while tok: tokens.append(tok); s = nusc.get('sample',tok); tok = s['next'] if s['next'] else None
        if len(tokens) < seq_len: continue
        ego_poses = []
        for st in tokens:
            s = nusc.get('sample',st); sd = nusc.get('sample_data',s['data']['LIDAR_TOP'])
            ep = nusc.get('ego_pose',sd['ego_pose_token']); ego_poses.append(np.array(ep['translation'][:2],np.float32))
        start = max(0, len(tokens)//2 - seq_len//2)
        if start+seq_len > len(tokens): continue
        origin = ego_poses[start+obs_len-1].copy()
        ego_traj = np.stack(ego_poses[start:start+seq_len])
        ego_obs = (ego_traj[:obs_len]-origin).astype(np.float32)
        ego_fut = (ego_traj[obs_len:]-origin).astype(np.float32)
        window_tokens = tokens[start:start+seq_len]
        cam_frames = get_camera_frames(nusc, window_tokens, args.camera)
        n_valid = sum(1 for f in cam_frames if f is not None)
        if n_valid < seq_len*0.8: continue
        agent_tracks = {}
        for t_idx, st in enumerate(window_tokens):
            s = nusc.get('sample',st)
            for at in s['anns']:
                ann = nusc.get('sample_annotation',at)
                if ann['category_name'] not in AGENT_CATS: continue
                inst = ann['instance_token']
                if inst not in agent_tracks: agent_tracks[inst] = {}
                agent_tracks[inst][t_idx] = np.array(ann['translation'][:2],np.float32)-origin
        neighbours = []
        for inst, track in agent_tracks.items():
            if sum(1 for t in range(obs_len) if t in track) < obs_len//2: continue
            nb_o = np.zeros((obs_len,2),np.float32); nb_f = np.zeros((pred_len,2),np.float32)
            for i in range(obs_len):
                if i in track: nb_o[i] = track[i]
            for i in range(pred_len):
                if (obs_len+i) in track: nb_f[i] = track[obs_len+i]
            if np.linalg.norm(nb_o[-1]) > 50: continue
            neighbours.append({'obs':nb_o,'fut':nb_f})
        if len(neighbours) < 2: continue
        drivable_polys = []
        try:
            for rec in nusc_map.drivable_area:
                for tok2 in rec['polygon_tokens']:
                    poly = nusc_map.extract_polygon(tok2)
                    if poly and not poly.is_empty:
                        coords = np.array(poly.exterior.coords); local = (coords-origin).astype(np.float32)
                        if np.any(np.linalg.norm(local,axis=1)<80): drivable_polys.append(local)
        except: pass
        lane_lines = []
        try:
            for rec in nusc_map.lane_divider:
                lt = rec.get('line_token','')
                if lt:
                    line = nusc_map.extract_line(lt)
                    if line and not line.is_empty:
                        coords = np.array(line.coords); local = (coords-origin).astype(np.float32)
                        if np.any(np.linalg.norm(local,axis=1)<80): lane_lines.append(local)
        except: pass
        if len(drivable_polys) < 2: continue
        try: adv = generate_lane_adversarial(ego_obs, ego_fut, nusc_map, origin, obs_len, pred_len)
        except: continue
        nb_obs_arr = np.zeros((M,obs_len,2),np.float32); nb_fut_arr = np.zeros((M,pred_len,2),np.float32)
        mask_arr = np.zeros(M,np.float32); prov_arr = np.zeros(M,np.int64)
        for i, nb in enumerate(neighbours[:M-1]):
            nb_obs_arr[i]=nb['obs']; nb_fut_arr[i]=nb['fut']
            if np.any(np.abs(nb['obs'])>1e-6): mask_arr[i]=1.0
        nb_obs_arr[M-1,:min(adv['obs'].shape[0],obs_len)] = adv['obs'][:obs_len]
        nb_fut_arr[M-1,:min(adv['fut'].shape[0],pred_len)] = adv['fut'][:pred_len]
        mask_arr[M-1]=1.0; prov_arr[M-1]=1
        boundary, bmask = sample_drivable_boundary(nusc_map, origin[0], origin[1])
        safe_pred = predict_safe(model, ego_obs, nb_obs_arr, nb_fut_arr, mask_arr, prov_arr, boundary, bmask, device)
        adv_fut_clip = adv['fut'][:pred_len]
        ml = min(len(safe_pred), len(adv_fut_clip))
        min_dist = np.linalg.norm(safe_pred[:ml]-adv_fut_clip[:ml], axis=1).min()
        on_road_pct = 100.0
        try:
            from shapely.geometry import Point; from shapely.ops import unary_union; from shapely.geometry import Polygon as SP
            sh = [SP(dp) for dp in drivable_polys if len(dp)>=3]
            sh = [p for p in sh if p.is_valid]
            if sh:
                road = unary_union(sh)
                ct = sum(1 for pt in safe_pred if road.contains(Point(pt[0],pt[1])))
                on_road_pct = ct/max(len(safe_pred),1)*100
        except ImportError: pass
        replan_info = {'min_dist':float(min_dist),'avoided':min_dist>=2.0,'on_road_pct':on_road_pct}
        score = min(len(drivable_polys),10)*3 + min(len(neighbours),10)*5 + min(len(lane_lines),15)*2
        adv_md = np.linalg.norm(adv['fut'],axis=1).max()
        if adv_md < 40: score += 25
        if np.linalg.norm(ego_fut[-1]-ego_fut[0]) > 5: score += 20
        candidates.append({'scene_name':sr['name'],'location':loc,'score':score,'n_neighbours':len(neighbours),
            'n_cam_frames':n_valid,'min_dist':float(min_dist),'avoided':min_dist>=2.0,'on_road_pct':on_road_pct,
            'adv_type':adv.get('type',''),'ego_obs':ego_obs,'ego_fut':ego_fut,'neighbours':neighbours,'adv':adv,
            'safe_pred':safe_pred,'drivable_polys':drivable_polys,'lane_lines':lane_lines,'cam_frames':cam_frames,
            'replan_info':replan_info})
        st2 = "\u2705" if min_dist>=2 else "\U0001f4a5"
        print(f"  [{len(candidates):3d}] {sr['name']:<18} score={score:3d} | nbrs={len(neighbours):2d} | cam={n_valid}/{seq_len} | adv={adv.get('type','?'):<12} | min_d={min_dist:.1f}m {st2}")
    candidates.sort(key=lambda c: c['score'], reverse=True)
    selected = candidates[:args.n_videos]
    print(f"\n{'='*80}\n  Generating {len(selected)} camera+BEV combined videos\n{'='*80}")
    for rank, c in enumerate(selected):
        print(f"\n  Video {rank+1}/{len(selected)}: {c['scene_name']}")
        sd2 = {'ego_obs':c['ego_obs'],'ego_fut':c['ego_fut'],'neighbours':c['neighbours'],
               'drivable_polygons':c['drivable_polys'],'lane_lines':c['lane_lines'],'scene_name':c['scene_name']}
        vp = os.path.join(output_dir, f'{rank+1:02d}_{c["scene_name"]}_cam_bev.mp4')
        generate_combined_video(sd2, c['adv'], c['safe_pred'], c['cam_frames'], c['replan_info'], vp)
    summary = [{k:v for k,v in c.items() if k not in ('ego_obs','ego_fut','neighbours','adv','safe_pred','drivable_polys','lane_lines','cam_frames','replan_info')} for c in selected]
    with open(os.path.join(output_dir,'video_metadata.json'),'w') as f: json.dump(summary,f,indent=2)
    print(f"\n{'='*80}\n  Done! {len(selected)} videos at: {output_dir}\n{'='*80}")

if __name__ == "__main__":
    main()
