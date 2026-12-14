#!/usr/bin/env python3
"""Render every joint-UMAP coordinate, without downsampling or rare-type pooling."""
import argparse,colorsys,csv,json,textwrap,time
from pathlib import Path
import numpy as np
from atlas_umap_palette import ATLAS_COLORS
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path);args=parser.parse_args();folder=args.folder
info=json.loads((folder/'summary.json').read_text());coords=np.load(folder/'coordinates.npy',mmap_mode='r');codes=np.load(folder/'cell-type-codes.npy');atlas=np.load(folder/'atlas-codes.npy');names=json.loads((folder/'cell-types.json').read_text());datasets=json.loads((folder/'atlases.json').read_text())
assert len(coords)==info['n_cells']==len(codes)==len(atlas) and np.isfinite(coords).all()
counts=np.bincount(codes,minlength=len(names));rank=np.argsort(-counts,kind='stable');ordered_names=[names[i] for i in rank]
# Shared type colors across all figures. Simple aliases are already canonicalized;
# no rare types or biological subtypes are pooled for coloring.
candidates=np.array([colorsys.hsv_to_rgb(h,s,v) for h in np.linspace(0,1,72,endpoint=False) for s in [.45,.65,.85] for v in [.55,.72,.9]])
yiq=np.array([colorsys.rgb_to_yiq(*color) for color in candidates]);chosen=[];distance=np.full(len(candidates),np.inf)
base=list(plt.get_cmap('tab20').colors)
for i in range(len(names)):
    color=np.array(base[i]) if i<len(base) else candidates[np.argmax(distance)]
    chosen.append(color);point=np.array(colorsys.rgb_to_yiq(*color));distance=np.minimum(distance,np.sum((yiq-point)**2*np.array([.7,1,1]),axis=1))
palette=np.empty((len(names),3));palette[rank]=np.array(chosen)
for i,name in enumerate(names):
    if name=='Unannotated':palette[i]=[.65,.68,.70]
order=np.random.default_rng(20261025).permutation(len(coords))
xy=np.asarray(coords[order]);type_rgb=palette[codes[order]];atlas_palette=np.array(ATLAS_COLORS)
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none','font.size':11})
limits=(float(coords[:,0].min()),float(coords[:,0].max()),float(coords[:,1].min()),float(coords[:,1].max()))

def figure(colors,title,legend_rows,subtitle):
    fig=plt.figure(figsize=(17,11.5),dpi=210,facecolor='white');ax=fig.add_axes([.035,.085,.72,.78]);legend_ax=fig.add_axes([.78,.095,.215,.76]);legend_ax.axis('off')
    ax.scatter(xy[:,0],xy[:,1],c=colors,s=.12,alpha=.65,linewidths=0,rasterized=True)
    dx=(limits[1]-limits[0])*.025;dy=(limits[3]-limits[2])*.025
    ax.set(xlim=(limits[0]-dx,limits[1]+dx),ylim=(limits[2]-dy,limits[3]+dy),xlabel='UMAP 1',ylabel='UMAP 2');ax.set_aspect('equal',adjustable='box')
    ax.spines[['top','right']].set_visible(False);ax.spines[['left','bottom']].set_color('#b2b9bf');ax.tick_params(colors='#6d7780',labelsize=9)
    fig.text(.035,.95,title,fontsize=23,weight='bold',color='#172d39');fig.text(.035,.91,subtitle,fontsize=12,color='#52636f')
    for i,(label,count,color) in enumerate(legend_rows):
        y=.98-i*.044
        legend_ax.scatter([.025],[y],c=[color],s=27,linewidths=0)
        legend_ax.text(.08,y,label,fontsize=9.6,va='center',color='#253b46',transform=legend_ax.transAxes)
        legend_ax.text(.08,y-.019,f'{count:,} cells',fontsize=8.2,va='center',color='#71808a',transform=legend_ax.transAxes)
    legend_ax.set(xlim=(0,1),ylim=(0,1))
    fig.text(.035,.035,f'All {len(coords):,} cells shown · Harmony / Symphony reference space.',fontsize=10,color='#52636f')
    method = f"UMAP fitted on {info['landmark_cells']:,} landmarks; remaining cells projected" if 'landmark_cells' in info else "Joint UMAP"
    fig.text(.035,.016,f'{method} · n_neighbors={info["n_neighbors"]} · min_dist={info["min_dist"]}',fontsize=9,color='#71808a')
    return fig

with PdfPages(folder/'all-cells-umap-report.pdf') as pdf:
    common=[(textwrap.shorten(names[i],width=36,placeholder='…'),int(counts[i]),palette[i]) for i in rank[:20]]
    fig=figure(type_rgb,'All cells · cell-type annotations',common,f'{len(coords):,} cells  /  {len(datasets)} atlases  /  {len(names)} cell types  /  one shared UMAP')
    fig.text(.79,.088,'Most abundant types listed here.\nEvery type keeps its own color;\nSee the complete cell-type legend.',fontsize=9,color='#71808a')
    fig.savefig(folder/'all-cells-umap-cell-types.svg',dpi=210,facecolor='white');pdf.savefig(fig,dpi=210);plt.close(fig)
    # Full legend, including every rare type, with matching figure colors and counts.
    per_page=240
    for lo in range(0,len(rank),per_page):
        selection=rank[lo:lo+per_page];fig=plt.figure(figsize=(20,15),facecolor='white');ax=fig.add_axes([.025,.055,.95,.84]);ax.set(xlim=(0,6),ylim=(0,40));ax.axis('off')
        fig.text(.025,.955,'Complete cell-type legend',fontsize=24,weight='bold',color='#172d39');fig.text(.025,.925,f'Types {lo+1}–{min(lo+per_page,len(rank))} of {len(rank)} · no rare-type pooling · counts include all plotted cells',fontsize=12,color='#52636f')
        for j,i in enumerate(selection):
            col=j//40;row=j%40;y=39.5-row;label=names[i]
            ax.scatter([col+.035],[y],c=[palette[i]],s=28,linewidths=0)
            ax.text(col+.10,y,textwrap.shorten(label,width=41,placeholder='…'),fontsize=7.7,va='center')
            ax.text(col+.94,y-.27,f'{counts[i]:,}',fontsize=7,va='center',ha='right',color='#6e7882')
        pdf.savefig(fig);plt.close(fig)
    titles={'sea-ad':'SEA-AD','tabula':'Tabula Sapiens','hbcanon':'Human Brain Atlas (non-neuronal)','lung':'Human Lung Cell Atlas','immune':'Immune Cell Atlas','hbc':'Human Breast Cancer Atlas','hearts':'Adult Human Heart','thymic':'Human Thymic Development'}
    rows=[(titles.get(d['id'],d['id']),d['n_cells'],atlas_palette[i]) for i,d in enumerate(datasets)]
    fig=figure(atlas_palette[atlas[order]],'All cells · reference atlas',rows,'Identical coordinates to the cell-type view  /  color indicates the source atlas')
    fig.savefig(folder/'all-cells-umap-atlases.svg',dpi=210,facecolor='white');pdf.savefig(fig,dpi=210);plt.close(fig)
with (folder/'cell-type-legend.csv').open('w',newline='') as handle:
    writer=csv.writer(handle);writer.writerow(['cell_type','n_cells','color_hex'])
    for i in rank:writer.writerow([names[i],int(counts[i]),matplotlib.colors.to_hex(palette[i])])
assert int(counts.sum())==len(coords)
print('Rendered every cell:',len(coords),'types:',len(names),'output:',folder,flush=True)
