"""
original_vs_adversarial.py
===========================
Deliverable 1 for Khaled (15 videos):

Side-by-side comparison showing:
  LEFT  = Original nuScenes scene (clean, unmodified)
  RIGHT = Same scene with lane-following adversarial agent inserted

Goal: Prove the adversarial agent integrates naturally into real scenes.
Crash or no crash doesn't matter — the point is visual validation.

Strategy:
  1. Scan ~80 candidate scenes from nuScenes
  2. Score each for scene diversity:
     - Has visible road polygons rendered
     - Has multiple neighbours (at least 3)
     - Has realistic adversarial agent (prefers lane_follow, lane_change)
     - Rich visual content (not empty highway)
  3. Pick top 15 most diverse scenes (different scene types)
  4. Generate side-by-side MP4 videos

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import os, sys, pickle, argparse, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import matplotlib.animation as animation
from scipy.interpolate import interp1d

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)


# ═════════════════════════════════════════════════════════════════════════════
# Drawing helpers
# ═════════════════════════════════════════════════════════════════════════════

def draw_road(ax, polys, lanes):
    for p in polys:
        ax.add_patch(MplPolygon(p, closed=True, fc='#4A4A4A', ec='#5A5A5A',
                                 lw=0.5, alpha=0.95, zorder=1))
    for l in lanes:
        ax.plot(l[:, 0], l[:, 1], '--', color='#777777', lw=0.5, alpha=0.4, zorder=2)


def draw_vehicle(ax, x, y, h, color, w=1.8, l=4.0, alpha=0.95, zorder=5, ec='white'):
    cos_h, sin_h = np.cos(h), np.sin(h)
    hw, hl = w/2, l/2
    corners = np.array([[-hl,-hw],[hl,-hw],[hl,hw],[-hl,hw]])
    rot = np.array([[cos_h,-sin_h],[sin_h,cos_h]])
    rotated = corners @ rot.T + [x, y]
    ax.add_patch(plt.Polygon(rotated, closed=True, fc=color, ec=ec,
                              lw=1.2, alpha=alpha, zorder=zorder))
    front = np.array([x + hl*0.6*cos_h, y + hl*0.6*sin_h])
    ax.plot(front[0], front[1], marker=(3, 0, np.degrees(h)-90),
            markersize=4, color='white', zorder=zorder+1)


def heading_from_pts(p1, p2):
    dx, dy = p2[0]-p1[0], p2[1]-p1[1]
    return np.arctan2(dy, dx) if abs(dx) > 0.01 or abs(dy) > 0.01 else 0.0


def smooth_traj(traj, n=4):
    if len(traj) < 3:
        return np.repeat(traj, n, axis=0)
    t_o = np.arange(len(traj))
    t_n = np.linspace(0, len(traj)-1, len(traj)*n)
    valid = np.any(np.abs(traj) > 1e-6, axis=1)
    if valid.sum() < 2:
        return np.repeat(traj, n, axis=0)
    try:
        fx = interp1d(t_o[valid], traj[valid, 0], fill_value='extrapolate')
        fy = interp1d(t_o[valid], traj[valid, 1], fill_value='extrapolate')
        return np.column_stack([fx(t_n), fy(t_n)]).astype(np.float32)
    except Exception:
        return np.repeat(traj, n, axis=0)


# ═════════════════════════════════════════════════════════════════════════════
# Video generation
# ═════════════════════════════════════════════════════════════════════════════

def generate_comparison_video(scene, adv, output_path, fps=10):
    """Side-by-side: original (left) vs adversarial (right)."""

    ego_obs = scene['ego_obs']
    ego_fut = scene['ego_fut']
    n_interp = 4

    ego_full = smooth_traj(np.concatenate([ego_obs, ego_fut]), n_interp)
    adv_full = smooth_traj(np.concatenate([adv['obs'], adv['fut']]), n_interp)

    # Smooth neighbour trajectories
    nbr_fulls = []
    for nb in scene.get('neighbours', []):
        full = np.concatenate([nb['obs'], nb['fut']])
        if np.any(np.abs(full) > 1e-6):
            nbr_fulls.append(smooth_traj(full, n_interp))

    total_frames = min(len(ego_full), len(adv_full))
    obs_frames = len(ego_obs) * n_interp

    # Scene bounds — include everything on BOTH panels for consistent framing
    all_pts = [ego_full]
    for nbf in nbr_fulls:
        all_pts.append(nbf)
    all_pts.append(adv_full)
    all_pts = np.concatenate(all_pts)
    valid = np.any(np.abs(all_pts) > 1e-6, axis=1)
    vp = all_pts[valid] if np.any(valid) else all_pts
    margin = 18
    xlim = (vp[:, 0].min() - margin, vp[:, 0].max() + margin)
    ylim = (vp[:, 1].min() - margin, vp[:, 1].max() + margin)

    fig, axes = plt.subplots(1, 2, figsize=(22, 10))
    fig.patch.set_facecolor('#0D0D0D')
    fig.suptitle(f'Original nuScenes Scene vs Adversarial Agent Insertion — {scene.get("scene_name", "")}',
                  fontsize=14, fontweight='bold', color='white', y=0.98)

    def draw_frame(frame):
        for ax_idx, (ax, show_adv) in enumerate([(axes[0], False), (axes[1], True)]):
            ax.clear()
            ax.set_facecolor('#1A1A1A')
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_aspect('equal')
            for s in ax.spines.values(): s.set_color('#333333')
            ax.tick_params(colors='#555555', labelsize=7)

            # Road + lanes
            draw_road(ax, scene.get('drivable_polygons', []),
                       scene.get('lane_lines', []))

            # Subtle grid
            for g in range(-150, 151, 20):
                ax.axhline(y=g, color='#222222', lw=0.2)
                ax.axvline(x=g, color='#222222', lw=0.2)

            t_sec = frame / (n_interp * 2)
            is_pred = frame >= obs_frames

            # Ego trail (blue)
            trail = max(0, frame - 25)
            if frame > 1:
                ax.plot(ego_full[trail:frame+1, 0], ego_full[trail:frame+1, 1],
                        '-', color='#4FC3F7', lw=3.0, alpha=0.85, zorder=4)
                ax.plot(ego_full[trail:frame+1, 0], ego_full[trail:frame+1, 1],
                        '-', color='#4FC3F7', lw=6.0, alpha=0.15, zorder=3)

            # Neighbour trails + vehicles (green)
            for nbf in nbr_fulls:
                if frame < len(nbf) and frame > 1:
                    ax.plot(nbf[trail:frame+1, 0], nbf[trail:frame+1, 1],
                            '-', color='#66BB6A', lw=1.5, alpha=0.55, zorder=5)
                    h = heading_from_pts(nbf[max(0,frame-1)], nbf[frame])
                    draw_vehicle(ax, nbf[frame, 0], nbf[frame, 1], h,
                                 '#4CAF50', alpha=0.75, zorder=7, ec='#A5D6A7')

            # Adversarial agent (only on right panel)
            if show_adv and frame < len(adv_full):
                ax.plot(adv_full[trail:frame+1, 0], adv_full[trail:frame+1, 1],
                        '-', color='#FF1744', lw=2.8, alpha=0.85, zorder=6)
                ax.plot(adv_full[trail:frame+1, 0], adv_full[trail:frame+1, 1],
                        '-', color='#FF1744', lw=5.5, alpha=0.2, zorder=5)

                h = heading_from_pts(adv_full[max(0,frame-1)], adv_full[frame]) if frame > 0 else 0
                draw_vehicle(ax, adv_full[frame, 0], adv_full[frame, 1], h,
                             '#FF1744', w=2.0, l=4.5, zorder=11, ec='#FF8A80')
                ax.add_patch(plt.Circle((adv_full[frame, 0], adv_full[frame, 1]),
                             2.5, color='#FF1744', alpha=0.1, zorder=2))

            # Ego vehicle (blue)
            if frame < len(ego_full):
                h = heading_from_pts(ego_full[max(0,frame-1)], ego_full[frame]) if frame > 0 else 0
                draw_vehicle(ax, ego_full[frame, 0], ego_full[frame, 1], h,
                             '#2196F3', zorder=12, ec='white')

            # ── HUD ────────────────────────────────────────────────────
            title = 'Original nuScenes scene' if not show_adv else 'With adversarial agent inserted'
            tc = '#4FC3F7' if not show_adv else '#FF1744'
            ax.set_title(title, fontsize=13, fontweight='bold', color=tc, pad=8)

            # Time + phase
            phase = 'OBSERVATION' if not is_pred else 'FUTURE'
            pc = '#4FC3F7' if not is_pred else '#FFB74D'
            ax.text(xlim[0]+1, ylim[1]-2.5, f'{t_sec:.1f}s',
                    color='white', fontsize=11, fontweight='bold', zorder=20,
                    bbox=dict(boxstyle='round,pad=0.2', fc='#1A1A1A', alpha=0.85))
            ax.text(xlim[0]+8, ylim[1]-2.5, phase, color=pc, fontsize=9,
                    fontweight='bold', zorder=20)

            # Legend top-right
            leg = [
                ('#2196F3', 'Ego vehicle'),
                ('#4CAF50', 'Neighbours (original)'),
            ]
            if show_adv:
                leg.append(('#FF1744', 'Adversarial (inserted)'))
            for i, (c, lbl) in enumerate(leg):
                ax.text(xlim[1]-1, ylim[1]-2.5-i*2.5, lbl, color=c,
                        fontsize=9, ha='right', fontweight='bold', zorder=20,
                        bbox=dict(boxstyle='round,pad=0.15', fc='#1A1A1A', alpha=0.7))

            # Info bottom-left
            n_nb = len(nbr_fulls)
            info = f'Scene: {scene.get("scene_name", "?")}\n'
            info += f'Neighbours: {n_nb}\n'
            if show_adv:
                info += f'Adv type: {adv.get("type", "lane_follow")}'
            ax.text(xlim[0]+1, ylim[0]+1, info, color='#CCCCCC', fontsize=8,
                    fontfamily='monospace', va='bottom', zorder=20,
                    bbox=dict(boxstyle='round,pad=0.2', fc='#1A1A1A', alpha=0.8))

            # Scale bar
            bx, by = xlim[0]+2, ylim[0]+5
            ax.plot([bx, bx+10], [by, by], '-', color='white', lw=1.5, zorder=20)
            ax.text(bx+5, by+1.2, '10m', color='white', fontsize=7,
                    ha='center', zorder=20)

        return []

    anim = animation.FuncAnimation(fig, draw_frame, frames=total_frames,
                                    interval=1000//fps, blit=False)

    try:
        writer = animation.FFMpegWriter(fps=fps, bitrate=3500,
                                         extra_args=['-vcodec', 'libx264',
                                                     '-pix_fmt', 'yuv420p'])
        anim.save(output_path, writer=writer, dpi=150)
        print(f"    ✅ {output_path}")
    except Exception as e:
        print(f"    ⚠️ MP4 failed: {e}")
        try:
            anim.save(output_path.replace('.mp4', '.gif'),
                       writer=animation.PillowWriter(fps=fps), dpi=80)
        except Exception as e2:
            print(f"    ⚠️ GIF also failed: {e2}")

    plt.close()


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', default='/data/public/Nuscenes/v1.0-trainval')
    parser.add_argument('--version', default='v1.0-trainval')
    parser.add_argument('--n_candidates', type=int, default=80)
    parser.add_argument('--n_videos', type=int, default=15)
    args = parser.parse_args()

    output_dir = os.path.join(PROJECT_ROOT, 'outputs', 'thesis_figures', 'original_vs_adv')
    os.makedirs(output_dir, exist_ok=True)

    # Load nuScenes
    from nuscenes.nuscenes import NuScenes
    from nuscenes.map_expansion.map_api import NuScenesMap

    print("Loading nuScenes...")
    nusc = NuScenes(version=args.version, dataroot=args.data_root, verbose=False)

    maps = {}
    for log in nusc.log:
        loc = log['location']
        if loc not in maps:
            try:
                maps[loc] = NuScenesMap(dataroot=args.data_root, map_name=loc)
            except Exception:
                pass

    obs_len, pred_len = 8, 12
    seq_len = obs_len + pred_len

    AGENT_CATS = {'vehicle.car', 'vehicle.truck', 'vehicle.bus.rigid',
                  'vehicle.bus.bendy', 'vehicle.motorcycle'}

    from src.adversarial.lane_adversarial import generate_lane_adversarial

    # ── Phase 1: Scan and score scenes ────────────────────────────────
    print(f"\nPhase 1: Scanning up to {args.n_candidates} scenes for quality & diversity...")
    candidates = []

    for si, scene_record in enumerate(nusc.scene):
        if len(candidates) >= args.n_candidates:
            break

        log = nusc.get('log', scene_record['log_token'])
        location = log['location']
        if location not in maps:
            continue
        nusc_map = maps[location]

        # Tokens
        tokens = []
        tok = scene_record['first_sample_token']
        while tok:
            tokens.append(tok)
            s = nusc.get('sample', tok)
            tok = s['next'] if s['next'] else None
        if len(tokens) < seq_len:
            continue

        # Ego poses
        ego_poses = []
        for st in tokens:
            s = nusc.get('sample', st)
            sd = nusc.get('sample_data', s['data']['LIDAR_TOP'])
            ep = nusc.get('ego_pose', sd['ego_pose_token'])
            ego_poses.append(np.array(ep['translation'][:2], np.float32))

        start = max(0, len(tokens)//2 - seq_len//2)
        if start + seq_len > len(tokens):
            continue

        origin = ego_poses[start + obs_len - 1].copy()
        ego_traj = np.stack(ego_poses[start:start+seq_len])
        ego_obs = (ego_traj[:obs_len] - origin).astype(np.float32)
        ego_fut = (ego_traj[obs_len:] - origin).astype(np.float32)

        # Neighbours
        agent_tracks = {}
        for t_idx, st in enumerate(tokens[start:start+seq_len]):
            s = nusc.get('sample', st)
            for ann_token in s['anns']:
                ann = nusc.get('sample_annotation', ann_token)
                if ann['category_name'] not in AGENT_CATS:
                    continue
                inst = ann['instance_token']
                if inst not in agent_tracks:
                    agent_tracks[inst] = {}
                agent_tracks[inst][t_idx] = np.array(ann['translation'][:2], np.float32) - origin

        neighbours = []
        for inst, track in agent_tracks.items():
            if sum(1 for t in range(obs_len) if t in track) < obs_len//2:
                continue
            nb_o = np.zeros((obs_len, 2), np.float32)
            nb_f = np.zeros((pred_len, 2), np.float32)
            for i in range(obs_len):
                if i in track: nb_o[i] = track[i]
            for i in range(pred_len):
                if (obs_len+i) in track: nb_f[i] = track[obs_len+i]
            if np.linalg.norm(nb_o[-1]) > 50:
                continue
            neighbours.append({'obs': nb_o, 'fut': nb_f})

        if len(neighbours) < 2:
            continue

        # Drivable polygons
        drivable_polys = []
        try:
            for rec in nusc_map.drivable_area:
                for tok2 in rec['polygon_tokens']:
                    poly = nusc_map.extract_polygon(tok2)
                    if poly and not poly.is_empty:
                        coords = np.array(poly.exterior.coords)
                        local = (coords - origin).astype(np.float32)
                        if np.any(np.linalg.norm(local, axis=1) < 80):
                            drivable_polys.append(local)
        except Exception:
            pass

        lane_lines = []
        try:
            for rec in nusc_map.lane_divider:
                lt = rec.get('line_token', '')
                if lt:
                    line = nusc_map.extract_line(lt)
                    if line and not line.is_empty:
                        coords = np.array(line.coords)
                        local = (coords - origin).astype(np.float32)
                        if np.any(np.linalg.norm(local, axis=1) < 80):
                            lane_lines.append(local)
        except Exception:
            pass

        # Skip scenes with no road rendering (avoids the black-background issue)
        if len(drivable_polys) < 2:
            continue

        # Generate adversarial agent
        try:
            adv = generate_lane_adversarial(ego_obs, ego_fut, nusc_map, origin, obs_len, pred_len)
        except Exception:
            continue

        # ── Score for visual richness + diversity ─────────────────────
        score = 0

        # Road rendering quality
        score += min(len(drivable_polys), 10) * 3

        # Lane dividers (indicates structured road)
        score += min(len(lane_lines), 20) * 2

        # Multiple neighbours (visually rich)
        score += min(len(neighbours), 10) * 5

        # Adversary stays reasonably close to scene (not going off into distance)
        adv_max_dist = np.linalg.norm(adv['fut'], axis=1).max()
        if adv_max_dist < 40:
            score += 30
        elif adv_max_dist < 60:
            score += 15
        else:
            score -= 20  # too far, scene zooms out

        # Lane-following or lane-change preferred
        if adv.get('type', '') == 'lane_follow':
            score += 10
        elif adv.get('type', '') == 'lane_change':
            score += 20

        # Ego is moving (not parked)
        ego_distance = np.linalg.norm(ego_fut[-1] - ego_fut[0])
        if ego_distance > 5:
            score += 20
        elif ego_distance > 2:
            score += 10

        candidates.append({
            'scene_idx': si,
            'scene_name': scene_record['name'],
            'location': location,
            'score': score,
            'n_neighbours': len(neighbours),
            'n_polys': len(drivable_polys),
            'n_lanes': len(lane_lines),
            'adv_type': adv.get('type', 'unknown'),
            'adv_max_dist': float(adv_max_dist),
            'ego_distance': float(ego_distance),
            # Store data
            'ego_obs': ego_obs, 'ego_fut': ego_fut,
            'neighbours': neighbours, 'adv': adv,
            'drivable_polys': drivable_polys,
            'lane_lines': lane_lines,
        })

        print(f"  [{len(candidates):3d}] {scene_record['name']:<18} loc={location:<22} "
              f"score={score:3d} | nbrs={len(neighbours):2d} polys={len(drivable_polys):2d} "
              f"lanes={len(lane_lines):2d} | adv={adv.get('type','?'):<12} "
              f"dist={adv_max_dist:.0f}m")

    # ── Phase 2: Pick top N with diversity (different locations) ──────
    candidates.sort(key=lambda c: c['score'], reverse=True)

    # Spread across locations for diversity
    selected = []
    loc_counts = {}
    max_per_loc = max(2, args.n_videos // 3)  # at most 5 per location for 15 videos

    for c in candidates:
        if len(selected) >= args.n_videos:
            break
        loc = c['location']
        if loc_counts.get(loc, 0) >= max_per_loc:
            continue
        selected.append(c)
        loc_counts[loc] = loc_counts.get(loc, 0) + 1

    # If we still don't have enough, fill remaining with highest-scoring
    if len(selected) < args.n_videos:
        seen = {c['scene_name'] for c in selected}
        for c in candidates:
            if len(selected) >= args.n_videos:
                break
            if c['scene_name'] not in seen:
                selected.append(c)

    print(f"\n{'='*80}")
    print(f"  Phase 2: Generating {len(selected)} videos")
    print(f"  Locations: {loc_counts}")
    print(f"{'='*80}")

    for rank, c in enumerate(selected):
        print(f"\n  Video {rank+1}/{len(selected)}: {c['scene_name']} ({c['location']})")
        print(f"    score={c['score']} | nbrs={c['n_neighbours']} | "
              f"polys={c['n_polys']} | adv={c['adv_type']}")

        scene_data = {
            'ego_obs': c['ego_obs'], 'ego_fut': c['ego_fut'],
            'neighbours': c['neighbours'],
            'drivable_polygons': c['drivable_polys'],
            'lane_lines': c['lane_lines'],
            'scene_name': c['scene_name'],
        }

        vid_path = os.path.join(output_dir,
                                 f'{rank+1:02d}_{c["scene_name"]}_compare.mp4')
        generate_comparison_video(scene_data, c['adv'], vid_path)

    # Save metadata
    summary = [{k: v for k, v in c.items()
                if k not in ('ego_obs', 'ego_fut', 'neighbours', 'adv',
                             'drivable_polys', 'lane_lines')}
               for c in selected]
    with open(os.path.join(output_dir, 'video_metadata.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*80}")
    print(f"  Done! {len(selected)} comparison videos saved to:")
    print(f"  {output_dir}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
