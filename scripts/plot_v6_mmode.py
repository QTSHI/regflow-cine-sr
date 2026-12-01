#!/usr/bin/env python3
"""Plot vertical LV M-mode and automated endocardial trajectories from arrays.

Input NPZ supplies frames [M,T,H,W], segmentations with the same shape, labels
[M], and x_position. Segmentations must come from the frozen segmenter.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True)
    p.add_argument('--out-prefix', required=True)
    a = p.parse_args()
    with np.load(a.input, allow_pickle=False) as data:
        images = data['frames']; seg = data['segmentations']; labels = data['labels']; x = int(data['x_position'])
    if images.ndim != 4 or seg.shape != images.shape or len(labels) != len(images):
        raise ValueError('expected aligned [M,T,H,W] frames and segmentations')
    if not np.isfinite(images).all() or not 0 <= x < images.shape[-1]:
        raise ValueError('invalid frames or x position')
    n, frames, height, _ = images.shape
    fig, axes = plt.subplots(1, n, figsize=(3*n, 4.2), dpi=300, squeeze=False)
    for index, ax in enumerate(axes[0]):
        ax.imshow(images[index, :, :, x].T, cmap='gray', aspect='auto', interpolation='nearest')
        top = np.full(frames, np.nan); bottom = top.copy()
        for t in range(frames):
            ys = np.flatnonzero(seg[index, t, :, x] == 3)
            if len(ys): top[t], bottom[t] = ys[0], ys[-1]
        ax.plot(np.arange(frames), top, color='#00ffff', lw=1)
        ax.plot(np.arange(frames), bottom, color='#ffca28', lw=1)
        valid = np.isfinite(top) & np.isfinite(bottom)
        if valid.any():
            candidate = np.flatnonzero(valid)
            ed = candidate[np.argmax((bottom-top)[candidate])]
            es = candidate[np.argmin((bottom-top)[candidate])]
            ax.annotate('', xy=(es, top[es]), xytext=(es, top[ed]),
                        arrowprops={'arrowstyle': '<->', 'color': '#00ffff', 'lw': .9})
            ax.annotate('', xy=(es, bottom[es]), xytext=(es, bottom[ed]),
                        arrowprops={'arrowstyle': '<->', 'color': '#ffca28', 'lw': .9})
        ax.set_title(str(labels[index])); ax.set_xlabel('Frame')
        if index == 0: ax.set_ylabel('Vertical position (pixels)')
    fig.tight_layout(); fig.canvas.draw(); renderer = fig.canvas.get_renderer()
    texts = []
    for ax in axes[0]:
        texts += [ax.title, ax.xaxis.label, ax.yaxis.label, ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text()]
        for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            for tick in axis.get_major_ticks():
                if min(limits) <= tick.get_loc() <= max(limits):
                    texts.extend((tick.label1, tick.label2))
    texts = [t for t in texts if t.get_visible() and t.get_text().strip()]
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in texts]
    collisions = [(name, other) for i, (name, box) in enumerate(boxes)
                  for other, other_box in boxes[i+1:] if box.overlaps(other_box)]
    if collisions: raise ValueError('overlapping text: ' + json.dumps(collisions))
    prefix = Path(a.out_prefix); prefix.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('.pdf', '.png'):
        if prefix.with_suffix(ext).exists(): raise FileExistsError(prefix.with_suffix(ext))
        fig.savefig(prefix.with_suffix(ext), dpi=300)
    prefix.with_suffix('.collision.json').write_text(json.dumps({'overlaps': 0, 'checked_texts': len(texts),
        'input_sha256_required_in_final_manifest': True, 'description': 'vertical M-mode through supplied x coordinate; missing masks have gaps'}, indent=2) + '\n')
    plt.close(fig)


if __name__ == '__main__': main()
