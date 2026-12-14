import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import anndata as ad
import pandas as pd

APP = Path(os.environ.get('ANN_TEST_APP_PATH', Path(__file__).resolve().parents[1] / 'app'))
spec = importlib.util.spec_from_file_location('catalog_statistics_contract', APP / 'catalog.py')
catalog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(catalog)


class FullCellTypeStatistics(unittest.TestCase):
    def test_legacy_grouped_catalog_recovers_every_rare_type_from_obs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root / 'data' / 'processed'
            folder = root / 'data' / 'catalog' / 'test'
            processed.mkdir(parents=True)
            folder.mkdir(parents=True)
            labels = ['Common'] * 5 + [f'Rare {i}' for i in range(45)]
            ad.AnnData(obs=pd.DataFrame({'cell_type': pd.Categorical(labels)}, index=[str(i) for i in range(50)])).write_h5ad(processed / 'test.h5ad')
            meta = {'id': 'test', 'file': 'test.h5ad', 'n_cells': 50, 'distributions': {'cell_type': [{'label': 'Common', 'count': 5}, {'label': '__other__', 'count': 45}]}}
            (folder / 'meta.json').write_text(json.dumps(meta))
            with patch.object(catalog, 'ROOT', root), patch.object(catalog, 'CATALOG_DIR', folder.parent):
                catalog.clear_cache()
                rows = catalog.load_cell_types('test')['distributions']['cell_type']
                self.assertEqual(len(rows), 46)
                self.assertEqual(sum(row['count'] for row in rows), 50)
                self.assertFalse(any(row['label'] == '__other__' for row in rows))
                self.assertEqual(sum(row['count'] == 1 for row in rows), 45)
                catalog.clear_cache()

    def test_complete_metadata_does_not_open_h5ad(self):
        meta = {'n_cells': 1, 'distributions': {'cell_type': [{'label': 'Rare', 'count': 1}]}}
        with patch.object(catalog, 'load_meta', return_value=meta), patch.object(catalog, '_full_cell_types') as read:
            self.assertEqual(catalog.load_cell_types('test')['distributions']['cell_type'][0]['count'], 1)
            read.assert_not_called()


if __name__ == '__main__':
    unittest.main()
