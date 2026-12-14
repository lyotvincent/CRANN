# CRANN

**A cell retrieval web server for large-scale human single-cell atlases.**

CRANN takes a group of cells or an expression matrix as a query and returns the most similar cells from curated atlases. Its long-tail-aware approximate nearest neighbor (ANN) search is designed to improve retrieval of rare cell types and support cross-atlas exploration.

[Open CRANN](https://crann.bioxai.cn/) · [User guide](https://crann.bioxai.cn/guide) · [Browse atlases](https://crann.bioxai.cn/atlases)

[![CRANN home page with the search mode and source atlas controls](frontend/public/assets/guide/home.webp)](https://crann.bioxai.cn/)

## Choose a search mode

| Mode | Start with | How to search |
| --- | --- | --- |
| **Built-in Mode** | Cells in a curated atlas | Select cells on the source UMAP with Lasso or click a cell type in the legend. |
| **Direct Mode** | A CSV or TSV expression matrix | Upload the table, optionally as gzip or ZIP. Review the expression scale and adjust it if needed. |
| **Custom Mode** | An H5AD file with UMAP coordinates | Open the file, choose its expression scale, and select the cells you want to search. |

The home page provides downloadable expression tables for Direct Mode and interactive H5AD demos for Custom Mode.

## Explore the results

- **Result UMAP** highlights retrieved cells in each atlas. In Built-in and Custom Mode, you can compare the source and result maps side by side.
- **Metadata** shows how the returned cells are distributed across cell types and lets you inspect and export the neighbor table.
- **Marker genes** compares selected or returned cells with a sampled atlas background. Explore the heatmap, gene scores, volcano plot, and mean expression.
- **Shared genes** compares query and returned cells against the same sampled background and shows genes upregulated in both groups. The gene results can be downloaded as CSV or a plain-text gene list.

[![Workspace showing source and result UMAPs side by side](frontend/public/assets/guide/result-umap.webp)](https://crann.bioxai.cn/guide)

## Reference atlases

The [Atlases page](https://crann.bioxai.cn/atlases) shows the joint reference UMAP and lets you color cells by cell type or dataset. Load the interactive map to pan, zoom, and filter the view.

## Source code

[React frontend](frontend/) · [FastAPI backend](backend/) · [Reference preparation scripts](scripts/)

## Install dependencies

The project uses Python 3.12 for the backend and Node.js 22 for the frontend. On Ubuntu or Debian, install the native dependencies used to build the bundled HNSW extension:

```sh
sudo apt-get update
sudo apt-get install -y build-essential cmake zlib1g-dev git libgomp1
```

From the repository root, create a Python virtual environment and install the backend dependencies:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, create and activate the environment with `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1`, then run the same pip commands. Building the HNSW extension requires a compatible C++ toolchain and zlib development files.

Install the frontend dependencies from its lockfile:

```sh
cd frontend
npm ci
```

## License

[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)
