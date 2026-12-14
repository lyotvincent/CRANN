import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('snapshot', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
meta = json.loads((args.snapshot / 'web-metadata.json').read_text())
# The browser buffers are already shuffled, so a prefix samples all atlases.
n = min(120_000, meta['n_cells'])
xy = np.memmap(args.snapshot / 'web-points.f32', dtype='<f4', mode='r', shape=(n, 2))
left, right, bottom, top = meta['bounds']
for mode, filename, dtype, labels in [
    ('cell-types', 'web-types.u16', '<u2', 'types'),
    ('atlases', 'web-atlases.u8', 'u1', 'datasets'),
]:
    codes = np.memmap(args.snapshot / filename, dtype=dtype, mode='r', shape=(n,))
    palette = np.array([label['color'] for label in sorted(meta[labels], key=lambda label: label['id'])])
    fig = plt.figure(figsize=(7.2, 4.6), dpi=120, facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.scatter(xy[:, 0], xy[:, 1], c=palette[codes], s=.85, alpha=.58, linewidths=0)
    ax.set(xlim=(left, right), ylim=(bottom, top), aspect='equal')
    ax.set_axis_off()
    path = args.output / f'umap-preview-{meta["coordinates_sha256"]}-{mode}.webp'
    fig.savefig(path, pil_kwargs={'quality': 78})
    plt.close(fig)
    print(path.name, path.stat().st_size)
