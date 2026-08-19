"""
render_advgen_3panel.py
=======================
Compose the 3-panel adversarial-family video for the defence deck.

Takes three ALREADY-RENDERED per-scene SafeDAG-MM clips (each a 3-subplot
4500x1500 MP4 from videos_final_mm.py), crops each to its right-hand
BEV panel (adversary + selected safe path + HUD), stamps a small family
label bar on top, and stacks the three side by side into one MP4.

No new model inference and no synthetic data — pure composition of existing
real clips. Written this way because the bundled imageio-ffmpeg build has
no `drawtext` filter, so labelling/stacking is done in numpy + PIL and the
result encoded via imageio-ffmpeg (H.264, yuv420p).

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import argparse
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
import matplotlib, os

# Right BEV panel location within the 4500x1500, width_ratios=[1.3,1,1] frame.
# Computed from the actual gridspec: axes span figure-x 0.6698..0.9000; we
# start the crop at 0.6658 (inside the inter-panel gap, no middle-panel sliver).
X_FRAC = 0.6658
W_FRAC = 0.2382
BAR_H = 84  # label bar height (px)


def _font(size):
    p = os.path.join(os.path.dirname(matplotlib.__file__),
                     'mpl-data', 'fonts', 'ttf', 'DejaVuSans-Bold.ttf')
    return ImageFont.truetype(p, size)


def crop_right_panel(frame):
    h, w = frame.shape[:2]
    x0 = int(round(X_FRAC * w))
    cw = int(round(W_FRAC * w))
    cw -= cw % 2  # keep even for yuv420p
    return frame[:, x0:x0 + cw]


def add_label(panel, text, subtitle=None):
    img = Image.fromarray(panel).convert('RGB')
    d = ImageDraw.Draw(img, 'RGBA')
    W = img.width
    d.rectangle([0, 0, W, BAR_H], fill=(13, 13, 13, 230))
    d.line([(0, BAR_H), (W, BAR_H)], fill=(85, 85, 85, 255), width=2)
    f1 = _font(38)
    tb = d.textbbox((0, 0), text, font=f1)
    d.text(((W - (tb[2] - tb[0])) / 2, 10), text, font=f1, fill=(255, 255, 255))
    if subtitle:
        f2 = _font(24)
        tb2 = d.textbbox((0, 0), subtitle, font=f2)
        d.text(((W - (tb2[2] - tb2[0])) / 2, 52), subtitle,
               font=f2, fill=(0, 230, 118))
    return np.asarray(img)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--clips', nargs=3, required=True,
                    help='three source MP4 paths, left→right')
    pa.add_argument('--labels', nargs=3, required=True,
                    help='three top-bar labels, matching --clips')
    pa.add_argument('--out', required=True)
    pa.add_argument('--fps', type=int, default=2)
    args = pa.parse_args()

    readers = [imageio.get_reader(c) for c in args.clips]
    n = min(r.count_frames() for r in readers)
    frames = [[crop_right_panel(r.get_data(i)) for i in range(n)] for r in readers]

    # unify heights (all clips share resolution, but guard anyway)
    minh = min(f[0].shape[0] for f in frames)
    minh -= minh % 2

    out_frames = []
    for i in range(n):
        cols = []
        for j in range(3):
            p = frames[j][i][:minh]
            p = add_label(p, args.labels[j])
            cols.append(p)
        out_frames.append(np.concatenate(cols, axis=1))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    w = imageio.get_writer(args.out, fps=args.fps, codec='libx264',
                           quality=8, pixelformat='yuv420p',
                           macro_block_size=2)
    for fr in out_frames:
        w.append_data(fr)
    w.close()
    print(f"Wrote {args.out}  ({out_frames[0].shape[1]}x{out_frames[0].shape[0]}, "
          f"{n} frames @ {args.fps}fps)")


if __name__ == '__main__':
    main()
