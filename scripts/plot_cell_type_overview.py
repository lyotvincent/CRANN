"""Export one complete, zoomable overview of the catalog's cell-type counts."""
import argparse
import colorsys
from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('input', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('--aliases', type=Path, default=Path(__file__).resolve().parents[1] / 'frontend' / 'src' / 'cellTypeAliases.json')
args = parser.parse_args()
aliases = json.loads(args.aliases.read_text(encoding='utf-8'))
spellings = {}
datasets = json.loads(args.input.read_text(encoding='utf-8-sig'))
counts = Counter()
missing = {'', 'nan', 'none', 'null', 'na', 'n/a', 'unknown', 'unannotated', 'not reported'}
total = sum(ds['n_cells'] for ds in datasets)
for ds in datasets:
    accounted = 0
    for row in ds['distributions'].get('cell_type', []):
        assert row['label'] != '__other__', 'Need full annotations, not grouped catalog distributions.'
        trimmed = ' '.join(row['label'].split())
        key = trimmed.lower()
        label = 'Unannotated' if key in missing else aliases.get(key, spellings.get(key, trimmed))
        spellings[key] = label
        counts[label] += row['count']
        accounted += row['count']
    if accounted < ds['n_cells']:
        counts['Unannotated'] += ds['n_cells'] - accounted
assert sum(counts.values()) == total
ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
palette = ['#1f6f6a', '#c45c26', '#3d6bb3', '#8a5a2b', '#6b3d9a', '#2d7a3e', '#a33d5c', '#4a6a7a', '#729b59', '#d09f4c', '#6a88be', '#ad6d92']
colors = [palette[i] if i < len(palette) else colorsys.hls_to_rgb((i * 137.508 % 360) / 360, .43, .48) for i in range(len(ranked))]
colors = ['#a2b0aa' if label == 'Unannotated' else color for (label, _), color in zip(ranked, colors)]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none', 'pdf.fonttype': 42})
fig, ax = plt.subplots(figsize=(72, 19), dpi=150, facecolor='#ffffff')
fig.subplots_adjust(left=.025, right=.995, top=.85, bottom=.43)
x = np.arange(len(ranked))
values = [value for _, value in ranked]
ax.bar(x, values, width=.72, color=colors, linewidth=0, zorder=3)
ax.set_yscale('log')
ax.set_ylim(.6, 2_500_000)
ax.set_xlim(-1, len(ranked))
ax.yaxis.set_major_locator(LogLocator(base=10, numticks=8))
ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{int(value):,}'))
ax.tick_params(axis='y', labelsize=14, length=0, pad=10)
ax.set_ylabel('Cell count · logarithmic scale', fontsize=18, labelpad=18)
ax.grid(axis='y', which='major', color='#dee7e2', linewidth=.8, zorder=0)
ax.minorticks_off()
ax.set_xticks(x, [label for label, _ in ranked], rotation=90, ha='center', fontsize=7)
ax.tick_params(axis='x', length=0, pad=9)
for i, count in enumerate(values):
    ax.annotate(f'{count:,}', (i, count), xytext=(0, 4), textcoords='offset points', ha='center', va='bottom', rotation=90, fontsize=6, color='#273f36')
for side in ['top', 'right', 'left']:
    ax.spines[side].set_visible(False)
ax.spines['bottom'].set_color('#d1ddd6')
fig.text(.025, .955, 'CELL-TYPE OVERVIEW', fontsize=42, weight='bold', color='#174e47')
fig.text(.025, .914, f'{len(datasets)} atlases  |  {total:,} registered cells  |  {len(ranked)} labels displayed separately  |  sorted by cell count', fontsize=23, color='#4c6258')
fig.text(.025, .877, 'Every cell type is retained, including single-cell labels. Exact counts appear above the bars; use the PDF to zoom or search names.', fontsize=18, color='#5f7168')
fig.text(.025, .07, 'Scope: all registered atlases, including archived references. Counts use full annotation columns, not UMAP samples.', fontsize=17, color='#5f7168')
fig.text(.025, .045, 'Case, whitespace and explicit shorthand aliases are pooled; biological subtypes remain separate. Unannotated denotes missing labels. Shared cells across atlases are not deduplicated.', fontsize=17, color='#5f7168')
args.output.mkdir(parents=True, exist_ok=True)
for extension in ['png', 'pdf', 'svg']:
    fig.savefig(args.output / f'cell-type-overview.{extension}', facecolor='white')
plt.close(fig)
with (args.output / 'cell-type-overview.csv').open('w', encoding='utf-8-sig', newline='') as handle:
    writer = csv.writer(handle)
    writer.writerow(['cell_type', 'cells', 'percent_of_all_cells'])
    writer.writerows((label, count, 100 * count / total) for label, count in ranked)
print(json.dumps({'atlases': len(datasets), 'cells': total, 'labels': len(ranked), 'smallest_count': min(values)}))
