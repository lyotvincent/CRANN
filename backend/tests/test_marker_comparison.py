from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import ttest_ind

from app import marker_comparison as compare


def cells(atlas, *ids):
    return SimpleNamespace(kind="atlas_cells", dataset_id=atlas, local_ids=ids)


def body(target, background):
    return SimpleNamespace(target=target, background=background, seed=0, n_genes=10)


class TestMarkerComparison(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(compare._full_atlas_stats.clear)
        self.x = np.array([[1, 0, 2], [2, 1, 2], [3, 2, 3], [4, 0, 1], [5, 2, 3], [6, 0, 1]], dtype=float)

        class Backed:
            def __init__(self, genes, symbols, values):
                self.var_names = genes
                self.var = pd.DataFrame({"feature_name": symbols})
                self.n_obs, self.n_vars = values.shape
                self.matrix = self.X = csr_matrix(values)

            def __getitem__(self, key):
                return SimpleNamespace(X=self.matrix[key])

        sources = {
            "a": Backed(["ENSG1", "ENSG2", "ENSG3"], ["A", "B", "C"], self.x),
            "b": Backed(["ENSG2.1", "ENSG9"], ["B", "C"], self.x[:, :2]),
        }
        datasets = {}
        for id in sources:
            path = Path(folder.name) / (id + ".h5ad")
            path.touch()
            datasets[id] = SimpleNamespace(id=id, title=id.upper(), processed_path=path, n=sources[id].n_obs)
        for mocked in (
            patch.object(compare.ann_service, "_ensure_state", return_value=SimpleNamespace(datasets=datasets)),
            patch.object(compare.markers, "_get_backed_adata", side_effect=lambda atlas: sources[atlas.id]),
            patch.object(compare, "_open_reference", side_effect=lambda atlas, lightweight: nullcontext(sources[atlas.id])),
        ):
            mocked.start()
            self.addCleanup(mocked.stop)

    def test_full_and_explicit_sets_agree_after_overlap_exclusion(self):
        target = cells("a", 0, 1, 2)
        full = compare.compute(body(target, SimpleNamespace(kind="atlas_all", dataset_id="a")))
        explicit = compare.compute(body(target, cells("a", 0, 2, 3, 4, 5)))
        self.assertEqual(full["n_background"], 3)
        self.assertEqual(explicit["genes"], full["genes"])
        gene = next(item for item in full["genes"] if item["gene"] == "ENSG1")
        expected = ttest_ind(self.x[:3, 0], self.x[3:, 0], equal_var=False)
        self.assertAlmostEqual(gene["score"], expected.statistic)
        self.assertAlmostEqual(gene["pval"], expected.pvalue)
        json.dumps(full, allow_nan=False)

    def test_identical_sets_are_rejected(self):
        with self.assertRaises(compare.AnnError):
            compare.compute(body(cells("a", 0, 1, 2), cells("a", 2, 1, 0)))

    def test_cross_atlas_matches_gene_ids_without_p_values(self):
        result = compare.compute(body(cells("a", 0, 1, 2), cells("b", 0, 1, 2)))
        self.assertTrue(result["cross_atlas"])
        self.assertEqual([gene["gene"] for gene in result["genes"]], ["ENSG2"])
        self.assertNotIn("pval", result["genes"][0])
        heatmap = result["heatmap"]
        self.assertEqual(heatmap["genes"], ["B"])
        self.assertEqual(heatmap["n_selected_shown"], 3)
        self.assertEqual(heatmap["n_background_shown"], 3)
        # The shared gene is in different columns of the two atlases.
        values = np.concatenate([self.x[:3, 1], self.x[:3, 0]])
        z = (values - values.mean()) / (values.std() + 1e-6)
        np.testing.assert_allclose(np.sort(heatmap["z"][0][:3]), np.sort(z[:3]))
        np.testing.assert_allclose(np.sort(heatmap["z"][0][3:]), np.sort(z[3:]))

    def test_pooled_targets_use_overlap_free_cell_weighted_union_background(self):
        class Group(SimpleNamespace):
            def model_dump(self):
                return vars(self)
        target = SimpleNamespace(kind="pooled_cells", atlas_groups=[
            Group(dataset_id="a", local_ids=[0, 1]),
            Group(dataset_id="b", local_ids=[0]),
        ])
        result = compare.compute(body(target, SimpleNamespace(kind="union_all", sample_n=12000)))
        self.assertTrue(result["cross_atlas"])
        self.assertEqual(result["n_selected"], 3)
        self.assertEqual(result["n_background"], 9)
        self.assertEqual(result["heatmap"]["genes"], ["B"])
        gene = result["genes"][0]
        expected_target = np.concatenate([self.x[:2, 1], self.x[:1, 0]])
        expected_bg = np.concatenate([self.x[2:, 1], self.x[1:, 0]])
        self.assertAlmostEqual(gene["mean_selected"], expected_target.mean())
        self.assertAlmostEqual(gene["mean_background"], expected_bg.mean())
        self.assertAlmostEqual(gene["pct_background"], np.mean(expected_bg > 0) * 100)

    def test_union_downsampling_reports_eligible_population_separately(self):
        target = cells("a", 0, 1, 2)
        with patch.object(compare, "UNION_BACKGROUND_LIMIT", 6):
            result = compare.compute(body(target, SimpleNamespace(kind="union_all", sample_n=12000)))
        self.assertTrue(result["cross_atlas"])
        self.assertEqual(result["n_background"], 6)
        self.assertEqual(result["background_eligible"], 9)
        self.assertEqual(result["heatmap"]["n_background_shown"], 6)

    def test_custom_background_uses_only_chosen_atlases_and_sample_size(self):
        target = cells("a", 0, 1, 2)
        background = SimpleNamespace(kind="atlas_selection", dataset_ids=["a"], sample_n=2)
        result = compare.compute(body(target, background))
        self.assertEqual(result["background_atlas"], "A")
        self.assertEqual(result["background_eligible"], 3)
        self.assertEqual(result["n_background"], 2)
        self.assertFalse(result["cross_atlas"])

    def test_pooled_background_skips_atlas_with_only_overlapping_cells(self):
        class Group(SimpleNamespace):
            def model_dump(self):
                return vars(self)
        background = SimpleNamespace(kind="pooled_cells", atlas_groups=[
            Group(dataset_id="a", local_ids=[0, 1]),
            Group(dataset_id="b", local_ids=[0, 1, 2]),
        ])
        result = compare.compute(body(cells("a", 0, 1, 2), background))
        self.assertEqual(result["background_atlas"], "B")
        self.assertEqual(result["n_background"], 3)

    def test_heatmap_includes_all_requested_ranked_genes(self):
        rng = np.random.default_rng(7)
        a, b = rng.random((4, 60)), rng.random((6, 60))
        names = np.array([f"ENSG{i}" for i in range(60)])
        cohort_a = compare.Cohort("a", "A", names, names, compare._summarize(a), a)
        cohort_b = compare.Cohort("b", "B", names, names, compare._summarize(b), b)
        query = body(cells("a", 0, 1, 2), cells("b", 0, 1, 2))
        query.n_genes = 50
        with patch.object(compare, "_cohort", side_effect=[cohort_a, cohort_b]):
            result = compare.compute(query)
        self.assertEqual(result["heatmap"]["genes"], [gene["symbol"] for gene in result["genes"]])
        self.assertEqual(np.shape(result["heatmap"]["z"]), (50, 10))

    def test_input_uses_only_the_selected_private_group(self):
        job = {"id": "test", "path": "test.csv", "options": {"kind": "expression", "expression_scale": "counts"}}
        source = SimpleNamespace(kind="input")
        expression = (["c1", "c2", "c3", "c4"], ["A", "B", "C"], self.x[:4])
        with patch.object(compare.query_upload, "report", return_value={"query": {"member_cell_ids": ["c1", "c3", "c4"]}}) as report:
            with patch.object(compare.query_upload, "parse_upload", return_value=expression):
                result = compare.compute(body(source, cells("a", 0, 1, 2)), job=job, query_index=4)
        report.assert_called_once_with("test", 4)
        self.assertEqual(result["n_selected"], 3)
        gene = next(item for item in result["genes"] if item["gene"] == "A")
        rows = self.x[[0, 2, 3]]
        expected = np.log1p(rows[:, 0] * (1e4 / rows.sum(axis=1))).mean()
        self.assertAlmostEqual(gene["mean_selected"], expected)
