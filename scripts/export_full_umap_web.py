"""Export every frozen UMAP point to compact browser-native GPU buffers."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
from atlas_umap_palette import ATLAS_COLORS

p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args();folder=a.folder
summary=json.loads((folder/'summary.json').read_text());xy=np.load(folder/'coordinates.npy',mmap_mode='r');types=np.load(folder/'cell-type-codes.npy',mmap_mode='r');datasets=np.load(folder/'atlas-codes.npy',mmap_mode='r')
names=json.loads((folder/'cell-types.json').read_text());atlases=json.loads((folder/'atlases.json').read_text());n=len(xy)
assert n==summary['n_cells']==summary['finite_rows'] and xy.shape==(n,2) and len(types)==len(datasets)==n
assert np.isfinite(xy).all() and types.min()>=0 and types.max()<len(names) and datasets.min()>=0 and datasets.max()<len(atlases)
colors={row['cell_type']:row['color_hex'] for row in csv.DictReader((folder/'cell-type-legend.csv').open())}
assert len(atlases) <= len(ATLAS_COLORS)
palette = ATLAS_COLORS
# Seeded random ordering prevents the last atlas systematically covering others.
order=np.random.default_rng(20261026).permutation(n)
np.asarray(xy[order],dtype='<f4').tofile(folder/'web-points.f32')
np.asarray(types[order],dtype='<u2').tofile(folder/'web-types.u16')
np.asarray(datasets[order],dtype='u1').tofile(folder/'web-atlases.u8')
counts=np.bincount(types,minlength=len(names));matrix=np.bincount(np.asarray(datasets,dtype=np.int64)*len(names)+types,minlength=len(atlases)*len(names)).reshape(len(atlases),len(names))
assert matrix.sum()==n
meta={'n_cells':n,'coordinates_sha256':summary['coordinates_sha256'],'bounds':[float(xy[:,0].min()),float(xy[:,0].max()),float(xy[:,1].min()),float(xy[:,1].max())],
 'types':[{'id':i,'label':name,'count':int(counts[i]),'color':colors[name]} for i,name in enumerate(names)],
 'datasets':[{'id':i,'dataset_id':d['id'],'label':d['title'],'count':d['n_cells'],'color':palette[i]} for i,d in enumerate(atlases)],
 'counts_by_dataset_type':matrix.tolist(),'bytes':n*11,'formats':{'points':'little-endian float32 x,y pairs','types':'little-endian uint16 type IDs','dataset_codes':'uint8 dataset IDs'},'sampled':False,'shuffle_seed':20261026}
(folder/'web-metadata.json').write_text(json.dumps(meta,separators=(',',':')))
print(json.dumps({'cells':n,'binary_bytes':meta['bytes'],'types':len(names),'atlases':len(atlases),'folder':str(folder)}),flush=True)
