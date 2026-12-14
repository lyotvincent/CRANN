import tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import anndata as ad
import pandas as pd
from app import retrieval

class CellMetadataContracts(unittest.TestCase):
    def test_metadata_aliases_preserve_cell_order_and_missing_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'cells.h5ad'
            obs=pd.DataFrame({'Age at death':[80,70],'Region':['MTG','cortex'],'Specimen ID':['sample-a','sample-b'],'study':['A','B'],'sex':['female','male'],'development_stage':['adult','adult']},index=['a','b'])
            ad.AnnData(obs=obs).write_h5ad(path)
            rows=retrieval.metadata(SimpleNamespace(processed_path=path,n=2),[1,0])
            self.assertEqual(rows[0]['age'],'70');self.assertEqual(rows[0]['region'],'cortex')
            self.assertEqual(rows[0]['sample'],'sample-b');self.assertEqual(rows[1]['study'],'A')
            self.assertEqual(rows[0]['sex'],'male');self.assertIsNone(rows[0]['assay'])
