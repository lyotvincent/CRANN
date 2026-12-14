"""Serve a validated, versioned full-reference UMAP snapshot as native point buffers and downloadable figures."""
import json
from pathlib import Path

from . import ann_service as ann
from .reference_visibility import HIDDEN_ATLAS_IDS

ASSETS = {
    'cell-types': ('all-cells-umap-cell-types.svg', 'image/svg+xml'),
    'atlases': ('all-cells-umap-atlases.svg', 'image/svg+xml'),
    'report': ('all-cells-umap-report.pdf', 'application/pdf'),
    'legend': ('cell-type-legend.csv', 'text/csv'),
    'points': ('web-points.f32', 'application/octet-stream'),
    'types': ('web-types.u16', 'application/octet-stream'),
    'dataset-codes': ('web-atlases.u8', 'application/octet-stream'),
}


def snapshot():
    pointer = json.loads(ann.UNION_POINTER.read_text())
    if not pointer.get('model_dir'):
        raise ann.AnnError('No unified reference UMAP is available.', 404)
    parent = Path(pointer['model_dir']).resolve().parent
    manifest = parent / 'all-cells-umap-current.json'
    folder = Path(json.loads(manifest.read_text())['folder']) if manifest.exists() else parent / 'all-cells-umap'
    folder = folder.resolve()
    if not folder.is_relative_to(parent):
        raise ann.AnnError('Invalid UMAP snapshot location.', 503)
    if not (folder / 'summary.json').is_file():
        raise ann.AnnError('The full-reference UMAP has not been generated yet.', 404)
    summary = json.loads((folder / 'summary.json').read_text())
    atlases = json.loads((folder / 'atlases.json').read_text())
    if summary['model_id'] != pointer.get('model_id'):
        raise ann.AnnError('No UMAP is available for the active reference model.', 404)
    if summary['finite_rows'] != summary['n_cells'] or sum(d['n_cells'] for d in atlases) != summary['n_cells']:
        raise ann.AnnError('The full-reference UMAP snapshot is incomplete.', 503)
    expected = {d['id']: d['n_cells'] for d in atlases}
    if HIDDEN_ATLAS_IDS.intersection(expected):
        raise ann.AnnError('A public reference UMAP is not available for the current atlas scope.', 404)
    current = {d['id']: d['n'] for d in pointer['datasets'] if d['id'] not in HIDDEN_ATLAS_IDS}
    version = summary['coordinates_sha256']
    metadata = {key: summary[key] for key in ['model_id', 'n_cells', 'n_atlases', 'cell_types', 'n_neighbors', 'min_dist', 'n_epochs']}
    urls = {key: f'/api/representation/umap/{key}?version={version}'
            + ('&format=svg' if media == 'image/svg+xml' else '')
            for key, (_, media) in ASSETS.items()}
    if 'landmark_cells' in summary:
        metadata.update(landmark_cells=summary['landmark_cells'], layout_method=summary['layout_method'])
    metadata.update(version=version, current=expected == current, indexed_cells=sum(current.values()),
        all_cells_in_snapshot=True, interactive=False,
        datasets=[{'id': d['id'], 'title': d['title'], 'n_cells': d['n_cells']} for d in atlases],
        urls=urls)
    web_file = folder/'web-metadata.json'
    metadata['web'] = None
    if web_file.is_file():
        web = json.loads(web_file.read_text())
        if web['n_cells'] != summary['n_cells'] or web['coordinates_sha256'] != version:
            raise ann.AnnError('Native UMAP buffers disagree with the frozen coordinates.',503)
        metadata['web'] = web
        metadata['interactive'] = True
    return folder, metadata


def asset(name, version=None):
    if name not in ASSETS:
        raise ann.AnnError('Unknown UMAP asset.', 404)
    folder, metadata = snapshot()
    if version and version != metadata['version']:
        raise ann.AnnError('The UMAP snapshot changed. Refresh the page.', 409)
    filename, media = ASSETS[name]
    path = folder / filename
    if not path.is_file():
        raise ann.AnnError('The UMAP asset is unavailable.', 404)
    return path, media
