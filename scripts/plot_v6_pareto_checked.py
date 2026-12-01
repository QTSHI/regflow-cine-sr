#!/usr/bin/env python3
"""Render an auditable Pareto scatter from a CSV and reject text/marker overlaps."""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', required=True)
    p.add_argument('--x', required=True)
    p.add_argument('--y', required=True)
    p.add_argument('--label', default='arm')
    p.add_argument('--out-prefix', required=True)
    p.add_argument('--title', default='')
    a = p.parse_args()
    with Path(a.csv).open(newline='') as stream:
        source = list(csv.DictReader(stream))
    rows = []
    for row in source:
        x, y = float(row[a.x]), float(row[a.y])
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(f'nonfinite input for {row[a.label]}')
        rows.append((row[a.label], x, y))
    if not rows: raise ValueError('empty plot')
    if len({r[0] for r in rows}) != len(rows): raise ValueError('duplicate labels')
    fig = plt.figure(figsize=(12, max(5, .35*len(rows)+1.5)), dpi=300)
    ax = fig.add_axes([.10, .13, .55, .78])
    cmap = plt.get_cmap('turbo')
    marker_size = 36.
    for i, (label, x, y) in enumerate(rows):
        color = cmap(i / max(len(rows)-1, 1))
        ax.scatter([x], [y], s=marker_size, color=[color], marker='o', zorder=3)
        fig.text(.73, .89-i*(.77/max(len(rows), 1)), f'{i+1}. {label}', fontsize=8,
                 color=color, ha='left', va='center')
    ax.set_xlabel(a.x); ax.set_ylabel(a.y); ax.set_title(a.title)
    ax.grid(alpha=.2)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    candidates = list(fig.texts) + [ax.title, ax.xaxis.label, ax.yaxis.label,
                                   ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text()]
    for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
        for tick in axis.get_major_ticks():
            if min(limits) <= tick.get_loc() <= max(limits):
                candidates.extend((tick.label1, tick.label2))
    texts = [obj for obj in candidates if obj.get_visible() and obj.get_text().strip()]
    boxes = [(obj.get_text(), obj.get_window_extent(renderer=renderer)) for obj in texts]
    radius = math.sqrt(marker_size) * fig.dpi / 72. / 2. + 1.
    markers = []
    for label, x, y in rows:
        px, py = ax.transData.transform((x, y))
        markers.append((label, Bbox.from_extents(px-radius, py-radius, px+radius, py+radius)))
    collisions = []
    canvas = fig.bbox
    for i, (text, box) in enumerate(boxes):
        if box.x0 < canvas.x0 or box.y0 < canvas.y0 or box.x1 > canvas.x1 or box.y1 > canvas.y1:
            collisions.append(['outside_canvas', text])
        for other, other_box in boxes[i+1:]:
            if box.overlaps(other_box): collisions.append(['text', text, other])
        for label, marker_box in markers:
            if box.overlaps(marker_box): collisions.append(['marker', text, label])
    if collisions: raise ValueError('figure overlaps: ' + json.dumps(collisions))
    prefix = Path(a.out_prefix); prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.pdf', '.png'):
        if prefix.with_suffix(suffix).exists(): raise FileExistsError(prefix.with_suffix(suffix))
        fig.savefig(prefix.with_suffix(suffix), dpi=300)
    prefix.with_suffix('.collision.json').write_text(json.dumps({'overlaps': 0, 'checked_texts': len(boxes),
        'checked_markers': len(markers), 'dpi': 300, 'input_csv': str(Path(a.csv).resolve())}, indent=2) + '\n')
    plt.close(fig)


if __name__ == '__main__': main()
