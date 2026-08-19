"""
regen_advgen_3panel_frontcutin.py
=================================
Rebuild the defence-deck 3-panel adversary-families clip
(outputs/defence_videos/advgen_3panel.mp4) with ONLY the middle panel changed.

Background: the middle panel's lane-change adversary was drawn from the
map-based `generate_lane_change_trajectory` search, which for scene-0167
produced a kinematically implausible little hook right before contact — the
cut-in "looked impossible to the human eye". The left (lane-follow, scene-0300)
and right (perturbation, scene-0200) panels are fine and are reproduced
unchanged.

Fix: for the middle panel we swap in `generate_cutin_from_front`
(render_defence_videos.py) — the corrected cut-in that starts one car-length
ahead of the ego in the adjacent lane and merges smoothly into the ego's real
future, colliding from the front. Same renderer, same framing, same labels;
only the injected middle trajectory changes.

    python src/visualization/regen_advgen_3panel_frontcutin.py \
        --side right --out outputs/defence_videos/advgen_3panel.mp4

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import os, sys, argparse
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

import src.visualization.defence_render as dr
from src.visualization.defence_render import (
    load_all, build_scene, make_family_adv, FAMILY_LABEL, render_families_3panel,
    OBS, PRED,
)
from render_defence_videos import generate_cutin_from_front

# Panel line-up of the delivered clip (left -> right).
LEFT   = ('scene-0300', 'lane_follow')
MIDDLE = ('scene-0167', 'lane_change')   # <- the one being fixed
RIGHT  = ('scene-0200', 'perturbation')


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--data_root', default='/data/public/Nuscenes/v1.0-trainval')
    pa.add_argument('--version', default='v1.0-trainval')
    pa.add_argument('--checkpoint', default=None)
    pa.add_argument('--safety_radius', type=float, default=4.0)
    pa.add_argument('--seed', type=int, default=0,
                    help='per-scene adversary seed (0 matches the delivered clip)')
    pa.add_argument('--side', choices=['left', 'right'], default='right',
                    help='which adjacent lane the front cut-in comes from')
    pa.add_argument('--lead_m', type=float, default=11.0,
                    help='how far ahead of the ego the adversary starts (m)')
    pa.add_argument('--lane_w', type=float, default=3.5,
                    help='lateral offset of the adversary lane (m)')
    pa.add_argument('--collide_frac', type=float, default=0.62,
                    help='fraction of the horizon at which the cut-in closes')
    pa.add_argument('--out', default=os.path.join(
        PROJECT_ROOT, 'outputs', 'defence_videos', 'advgen_3panel.mp4'))
    args = pa.parse_args()

    dr._SEED = args.seed
    device, model, nusc, maps, projector = load_all(args)
    by_name = {s['name']: s for s in nusc.scene}

    triples = []
    for name, family in (LEFT, MIDDLE, RIGHT):
        if name not in by_name:
            print(f"  [FATAL] scene {name} not found"); sys.exit(1)
        sc = build_scene(nusc, maps, by_name[name], model, projector, device)
        if sc is None:
            print(f"  [FATAL] could not build {name}"); sys.exit(1)

        if family == 'lane_change':
            # smooth, plausible cut-in from the front (off the ego's real future)
            adv = generate_cutin_from_front(
                sc['eo'], sc['ef'], OBS, PRED, dt=0.5, side=args.side,
                lead_m=args.lead_m, lane_w=args.lane_w,
                collide_frac=args.collide_frac)
            step = float(np.linalg.norm(
                np.diff(np.concatenate([adv['obs'], adv['fut']]), axis=0),
                axis=1).max())
            print(f"  {name}: front cut-in  side={args.side}  "
                  f"max step={step:.1f} m ({step/0.5:.1f} m/s)")
        else:
            adv = make_family_adv(sc, family)
            if adv is None:
                print(f"  [FATAL] no {family} adversary for {name}"); sys.exit(1)
            print(f"  {name}: {family}  min_dist={adv['min_dist']:.1f} m")

        triples.append((sc, adv, f"{FAMILY_LABEL[family]}  -  {name}"))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    render_families_3panel(triples, args.out)
    print(f"\nDone -> {args.out}")


if __name__ == '__main__':
    main()
