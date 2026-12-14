import importlib.util
import os
from pathlib import Path
import unittest
import numpy as np

APP = Path(os.environ.get('ANN_TEST_APP_PATH', Path(__file__).resolve().parents[1] / 'app'))
spec = importlib.util.spec_from_file_location('group_query_contract', APP / 'group_query.py')
group_query = importlib.util.module_from_spec(spec)
spec.loader.exec_module(group_query)


class RobustGroupQueries(unittest.TestCase):
    def test_pooled_report_retains_both_groups_even_when_distances_differ(self):
        batches = [[(i, float(i)) for i in range(30)], [(i, float(i+100)) for i in range(30,60)]]
        rows = group_query.pooled_neighbor_order(batches, [.5,.5], 30)
        self.assertEqual(sum(i < 30 for i in rows), 15)
        self.assertEqual(len(set(rows)), 30)
        overlapping = group_query.pooled_neighbor_order([[(0,0.),(1,1.)],[(0,0.),(2,1.)]], [.5,.5], 3)
        self.assertEqual(set(overlapping), {0,1,2})

    def test_center_resists_a_distant_cell_without_discarding_it(self):
        values = np.array([[0., 0.]] * 19 + [[1000., 1000.]])
        groups, info = group_query.summarize_groups(values, list(range(20)), 1)
        self.assertLess(np.linalg.norm(groups[0]['center']), .001)
        self.assertEqual(groups[0]['local_ids'], list(range(20)))
        self.assertEqual(info['all_cells_used'], 20)

    def test_two_separated_groups_use_all_cells_and_repeat_exactly(self):
        rng = np.random.default_rng(42)
        values = np.r_[rng.normal(0, .1, (40, 4)), rng.normal(20, .1, (10, 4))]
        groups, info = group_query.summarize_groups(values, list(range(50)), 0, 4)
        again, _ = group_query.summarize_groups(values, list(range(50)), 0, 4)
        self.assertEqual(groups, again)
        self.assertEqual(info['actual_groups'], 2)
        self.assertEqual([group['n_cells'] for group in groups], [40, 10])
        self.assertEqual(sorted(i for group in groups for i in group['local_ids']), list(range(50)))
        self.assertAlmostEqual(sum(group['fraction'] for group in groups), 1)

    def test_identical_and_tiny_selections_stay_one_group(self):
        for values in [np.ones((12, 3)), np.ones((1, 3))]:
            groups, _ = group_query.summarize_groups(values, list(range(len(values))))
            self.assertEqual(len(groups), 1)
            self.assertTrue(np.isfinite(groups[0]['center']).all())

    def test_nonfinite_and_invalid_group_count_are_rejected(self):
        for values, count in [(np.array([[np.nan, 1.]]), 0), (np.ones((2, 3)), 3), (np.ones((2, 3)), -1)]:
            with self.assertRaises(ValueError):
                group_query.summarize_groups(values, list(range(len(values))), count)


if __name__ == '__main__':
    unittest.main()
