import { MAX_CUSTOM_H5AD_MB, MAX_QUERY_CELLS, MAX_QUERY_MB } from '../queryLimits'
import { Link } from 'react-router-dom'

const guideSections = [
  ['start', 'Choose a search mode'],
  ['browse', 'Browse reference atlases'],
  ['search', 'Search with Built-in Mode'],
  ['query-files', 'Upload a query table'],
  ['custom', 'Select cells from an H5AD'],
  ['interpret', 'Read and export results'],
  ['markers', 'Compare marker genes'],
  ['shared-genes', 'Find shared genes'],
  ['privacy', 'Private uploads and results'],
  ['terms', 'Glossary'],
]

const screenshotSizes = {
  "atlases": [
    1340,
    946
  ],
  "built-in": [1912, 922],
  "custom-mode-scale": [1912, 922],
  "direct-mode-scale": [1912, 922],
  "marker-genes": [1357, 763],
  "shared-genes": [1356, 767],
  "neighbor-cells": [1371, 783],
  "result-umap": [
    992,
    780
  ]
} as const

const annotatedScreenshots: Partial<Record<keyof typeof screenshotSizes, string>> = {
  'built-in': 'built-mode-steps.png',
  'direct-mode-scale': 'direct-mode-steps.png',
  'custom-mode-scale': 'custom-mode-steps.png',
  'neighbor-cells': 'neighbor-cells-annotated.png',
  'marker-genes': 'marker-genes-annotated.png',
  'shared-genes': 'shared-genes-annotated.png',
}

function GuideScreenshot({ name, alt, caption }: {
  name: keyof typeof screenshotSizes
  alt: string
  caption: string
}) {
  const [width, height] = screenshotSizes[name]
  const src = `/assets/guide/${annotatedScreenshots[name] ?? `${name}.webp`}`
  return <figure className="guide-screenshot" data-image={name}>
    <a href={src} target="_blank" rel="noreferrer" aria-label={`Open screenshot in full size. ${alt}`}>
      <img src={src} alt={alt} width={width} height={height} loading="lazy" decoding="async" />
    </a>
    <figcaption>{caption}</figcaption>
  </figure>
}

export default function Guide() {
  return <section className="page guide-page">
    <div className="page-heading"><div>
      <h1 className="section-title">CRANN guide</h1>
      <p className="hero-lead">CRANN uses long-tail-aware approximate nearest neighbor (ANN) search to find similar cells
        across curated atlases of more than five million human cells while reducing retrieval bias against rare cell types.
        Upload your own single-cell data, inspect the retrieved cells, and compare marker genes across atlases.</p>
    </div></div>
    <div className="guide-layout">
      <nav className="guide-nav" aria-label="Guide contents">
        {guideSections.map(([id, title]) => <a href={`#${id}`} key={id}>{title}</a>)}
      </nav>
      <div className="guide-content">
        <article id="start" className="panel">
          <h2>Choose a search mode</h2>
          <ul>
            <li><strong>Built-in Mode</strong> starts with cells from a curated atlas.</li>
            <li><strong>Direct Mode</strong> searches a CSV or TSV expression matrix.</li>
            <li><strong>Custom Mode</strong> opens an H5AD so you can select cells on its UMAP before searching.</li>
          </ul>
          <Link className="text-link" to="/workspace">Open Workspace →</Link>
        </article>

        <article id="browse" className="panel">
          <h2>Browse reference atlases</h2>
          <p>Open <strong>Atlases</strong> to see a static, downsampled view of the joint reference UMAP. Choose <strong>Cell type</strong> or <strong>Dataset</strong> to change how points are colored. Select <strong>Load interactive UMAP</strong> to pan, zoom, and filter the cells in the snapshot.</p>
          <GuideScreenshot name="atlases" alt="Reference UMAP preview with the color controls, cell-type legend and Load interactive UMAP button"
            caption="The interactive map loads when you click the button in the lower-right corner. The notice above the plot shows when snapshot coverage differs from the current search index." />
          <Link className="text-link" to="/atlases">Browse atlases →</Link>
        </article>

        <article id="search" className="panel">
          <h2>Search with Built-in Mode</h2>
          <ol>
            <li>Choose a <strong>Source atlas</strong>. In <strong>Source UMAP</strong>, click <strong>Lasso</strong> and draw around cells, or click a cell type in the legend to select the displayed cells with that label. Scroll to zoom.</li>
            <li>Set the <strong>Return mode</strong> and <strong>Reference scope</strong>. By default, CRANN searches all other atlases and returns up to 100 neighbors in total. You can also set a total across selected atlases or request up to N per atlas.</li>
            <li>Click <strong>Search selected cells</strong>.</li>
          </ol>
          <GuideScreenshot name="built-in" alt="Annotated Built-in Workspace showing how to choose a source atlas, select cells, configure the reference, and run a search"
            caption="The Source UMAP shows a downsample of the atlas. The search uses the full eligible reference index." />
          <Link className="text-link" to="/workspace?mode=selection&atlas=tabula">Open Tabula Sapiens in Workspace →</Link>
        </article>

        <article id="query-files" className="panel">
          <h2>Upload a query table in Direct Mode</h2>
          <p>Select <strong>Direct Mode</strong> on Home to download either the human blood pDC example (<strong>Raw counts</strong>) or the young breast cancer Tex cell example (<strong>Log1p normalized</strong>).</p>
          <ol>
            <li>Prepare a CSV or TSV of raw counts, linear normalized expression, or natural log1p expression. Put one cell per row, use <code>cell_id</code> as the first header, and give each gene column a unique identifier. CRANN also accepts gzip-compressed tables and ZIP archives containing one CSV or TSV.</li>
            <li>In Workspace, switch to <strong>Direct Mode</strong> and click <strong>Choose file</strong>. Choosing a file starts a search across all compatible reference atlases for up to 100 neighbors in total. <strong>Expression scale</strong> is detected automatically when the values give a clear signal. If the scale is unclear, CRANN searches using <strong>Raw counts</strong>. You can choose a known scale before uploading or change it and click <strong>Search selected cells</strong> to rerun.</li>
          </ol>
          <p>The limit is {MAX_QUERY_CELLS.toLocaleString('en-US')} cells and {MAX_QUERY_MB} MB after decompression. CRANN checks the gene headers and normalizes the expression that matches the reference model.</p>
        <GuideScreenshot name="direct-mode-scale" alt="Annotated Direct Mode workspace showing file upload, expression scale, reference settings, and the search button"
          caption="Upload a query table, then review the expression scale and reference settings in Direct Mode." />
        </article>

        <article id="custom" className="panel">
          <h2>Select cells from an H5AD in Custom Mode</h2>
          <ol>
            <li>Upload an H5AD containing <code>obsm['X_umap']</code>, or choose Custom Mode on Home and open the <strong>PBMC3k demo</strong> or the <strong>YBC demo</strong>.</li>
            <li>Choose the <strong>Expression scale</strong> used in your file. Then open <strong>Source UMAP</strong>, use <strong>Lasso</strong> or choose a cell type in the legend when labels are available, and click <strong>Search selected cells</strong>.</li>
          </ol>
          <p>Choose Raw counts, Linear normalized (no log), or Log1p normalized. The PBMC3k demo uses Raw counts and the YBC demo uses Log1p normalized expression. CRANN uses your choice to prepare the expression for the reference model. The browser opens H5AD files up to {MAX_CUSTOM_H5AD_MB} MB. A search submits only the selected expression rows, up to {MAX_QUERY_CELLS.toLocaleString('en-US')} cells and {MAX_QUERY_MB} MB.</p>
          <GuideScreenshot name="custom-mode-scale" alt="Annotated Custom Mode workspace showing the YBC demo, cell selection, expression scale, and reference settings"
            caption="The YBC demo shows how to select cells on the UMAP and search the reference atlases." />
        </article>

        <article id="interpret" className="panel">
          <h2>Read and export results</h2>
          <p>In <strong>Result UMAP</strong>, select an atlas tab to see its retrieved cells in gold. Built-in and Custom Mode can show the source on the left and the reference result on the right. Each map uses its own UMAP coordinates. Use <strong>Query group</strong> to inspect individual groups when the selection was split into groups with similar expression.</p>
          <GuideScreenshot name="result-umap" alt="Result UMAP with source and reference plots side by side and a Query group dropdown on the right"
            caption="The reference background is downsampled. Gold points mark retrieved cells, and an atlas tab switches the reference plot." />
          <p>Open <strong>Metadata</strong> for <strong>Biological context</strong>, which summarizes the returned cells and their reference context. In <strong>Neighbor cells</strong>, change the neighborhood, atlas, or sort order, use the checkboxes to choose metadata columns, and click <strong>Export this view</strong> to download the current table.</p>
          <GuideScreenshot name="neighbor-cells" alt="Neighbor cells table showing the Neighborhood, Atlas and Sort controls, metadata checkboxes, and Export this view"
            caption="The table includes the atlas and cell identifiers for individual matches." />
        </article>

        <article id="markers" className="panel">
          <h2>Compare marker genes</h2>
          <ol>
            <li>Open <strong>Metadata → Marker genes</strong> and choose <strong>Calculation cells</strong>. Select source cells when available, or the returned cells from a specific atlas.</li>
            <li>Check the automatically linked <strong>Background atlas</strong>, set the sample size and number of top genes, and click <strong>Calculate marker genes</strong>.</li>
            <li>Explore the available plot tabs and download the ranked list using <strong>Download CSV</strong>. Ribosomal and mitochondrial genes are excluded before ranking and testing.</li>
          </ol>
          <GuideScreenshot name="marker-genes" alt="Marker genes tab with the calculation controls, heatmap, chart tabs, and gene results table with a Download menu"
            caption="The heatmap and ranked genes describe the selected comparison. Available plots depend on the results of that comparison." />
        </article>

        <article id="shared-genes" className="panel">
          <h2>Find shared genes</h2>
          <p>Use Shared genes to find genes that are elevated in both your query cells and the returned cells relative to the same atlas background.</p>
          <ol>
            <li>Run a search in Workspace, then open <strong>Metadata → Shared genes</strong>. The calculation requires expression data for at least three query cells and three returned cells from one atlas.</li>
            <li>Choose an atlas from the returned cells and click <strong>Find shared genes</strong>. CRANN samples up to 2,000 background cells from that atlas and tests each group against the same sample.</li>
            <li>Read the scatter plot with mean log-normalized expression in query cells on the x-axis and returned cells on the y-axis. Each dot is a gene that passes both tests (FDR &lt; 0.05 and log₂ fold change &gt; 0.25 in each group). Hover over a dot to see its name and expression values.</li>
            <li>Use the download icon in the plot toolbar to save the scatter plot as an SVG.</li>
          </ol>
          <GuideScreenshot name="shared-genes" alt="Shared genes tab with the atlas selector, Find shared genes button, expression scatter plot, and shared gene list"
            caption="Each point shows a gene upregulated in both groups. The dashed diagonal marks equal mean expression." />
        </article>

        <article id="privacy" className="panel">
          <h2>Private uploads and results</h2>
          <p>Access to uploaded query jobs is tied to the submitting browser profile. Bookmark the job page to reopen it in the same profile. Clearing site data removes the browser key used to access the job.</p>
        </article>
        <article id="terms" className="panel">
          <h2>Glossary</h2>
          <dl className="glossary">
            <div><dt>Atlas</dt><dd>A collection of cells, expression measurements, and annotations.</dd></div>
            <div><dt>UMAP</dt><dd>A two-dimensional map for exploring cell populations.</dd></div>
            <div><dt>Neighbor</dt><dd>A reference cell close to the query in the search representation.</dd></div>
            <div><dt>Marker gene</dt><dd>A gene whose expression helps characterize a group of cells relative to a background.</dd></div>
          </dl>
        </article>
      </div>
    </div>
  </section>
}
