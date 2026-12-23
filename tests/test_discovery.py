"""Check the score-array interface against Diamond's file-based analysis."""

from itertools import combinations
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fdr_control import discover_interactions, fdr_control


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(random.setstate, random.getstate())
        self.names = ["Z 2", "A-1", "item_10", "item_2", "K", "R", "C", "Y", "W", "F"]
        self.attrs = np.linspace(0.1, 1, 20)
        noise = np.random.default_rng(8).uniform(0.004, 0.006, (20, 20))
        self.raw = noise + noise.T
        self.raw[0, 1] = self.raw[1, 0] = 2.0

    def test_matches_first_file_round(self):
        p = len(self.names)
        pairs = list(combinations(range(p), 2))
        # The file's seed identifies the training run. Calibration starts at round 0.
        record = dict(seed=17, func_num=1, feat_names=self.names,
                      attributions=self.attrs.tolist(), interactions=self.raw.tolist(),
                      true_indices=[0, 1], true_pairs=pairs[:1], false_pairs=pairs[1:],
                      original_knockoff_pairs=[(i, p+j) for i in range(p) for j in range(p) if i != j],
                      knockoff_knockoff_pairs=list(combinations(range(p, 2*p), 2)))
        for model in ("tree", "mlp"):
            with self.subTest(model=model), TemporaryDirectory(prefix=model + "_") as tmp:
                folder = Path(tmp)
                (folder / "run.json").write_text(json.dumps(record))
                fdr_control(folder)
                rows = pd.read_csv(folder / "fdr_control/interactions.csv", float_precision="round_trip")
                original = rows[rows.type == "Original"].set_index("name")

                result = discover_interactions(self.attrs, self.raw, self.names, model_type=model)
                self.assertEqual(list(result), ["feature_1", "feature_2", "raw_score",
                                                "score", "q_value", "selected"])
                self.assertTrue(result.score.is_monotonic_decreasing)
                self.assertTrue(pd.api.types.is_bool_dtype(result.selected))
                # Compare by identity so ties at zero can appear in any order.
                labels = result.feature_1 + " - " + result.feature_2
                self.assertCountEqual(labels, original.index)
                expected = original.loc[labels]
                np.testing.assert_allclose(result.raw_score, expected.interaction)
                np.testing.assert_allclose(result.score, expected.calibrated_interaction, atol=1e-10)
                np.testing.assert_allclose(result.q_value, expected.calibrated_q_values)
                np.testing.assert_array_equal(result.selected,
                                              expected.calibrated_interaction >= expected.calibrated_threshold)

    def test_explicit_seed_is_independent_of_global_state(self):
        def run(global_seed):
            np.random.seed(global_seed)
            random.seed(global_seed)
            return discover_interactions(self.attrs, self.raw, self.names, seed=7)

        pd.testing.assert_frame_equal(run(12), run(83))

    def test_zero_pair_scores_are_a_valid_empty_result(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = discover_interactions(self.attrs, np.zeros_like(self.raw), self.names)
        self.assertEqual(len(result), 45)
        self.assertFalse(result.selected.any())
        self.assertTrue(result.score.eq(0).all())
        self.assertTrue(result.q_value.eq(1).all())

    def test_mismatched_inputs(self):
        for attrs, raw, names in [
            (self.attrs[:-1], self.raw, self.names),
            (self.attrs, self.raw[:, :-1], self.names),
            (self.attrs, self.raw, self.names[:-1]),
            (self.attrs, self.raw, self.names[:-1] + self.names[:1]),
        ]:
            with self.subTest(attrs=attrs.shape, raw=raw.shape, names=names):
                with self.assertRaises(ValueError):
                    discover_interactions(attrs, raw, names)


if __name__ == "__main__":
    unittest.main()
