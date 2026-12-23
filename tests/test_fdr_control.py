"""Regression tests for pair calibration and reporting at a fixed FDR target."""

from itertools import combinations
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fdr_control
from models.model_utils import get_q_values, get_selected_interactions


class SelectionTests(unittest.TestCase):
    def test_single_qualifying_original_is_reported(self):
        top = ((0, 1), 9.0)
        pairs = [top, ((0, 4), 8.0), ((3, 4), 7.0), ((1, 2), 6.0)]
        selected, cutoff = get_selected_interactions(pairs, p=3, q=0.2)
        self.assertEqual(selected, [top])
        self.assertEqual(cutoff, 9.0)
        # The later double knockoff cannot undo the earlier crossing.
        self.assertEqual(get_q_values(pairs, p=3),
                         {(0, 1): 0.0, (0, 4): 1.0, (3, 4): 1.0, (1, 2): 1.0})

    def test_tied_original_and_knockoff_are_counted_together(self):
        pairs = [((0, 1), 9.0), ((0, 4), 9.0)]
        for order in (pairs, pairs[::-1]):
            with self.subTest(order=order):
                selected, cutoff = get_selected_interactions(order, p=3, q=0.2)
                self.assertEqual(selected, [])
                self.assertGreater(cutoff, 9.0)
                self.assertEqual(get_q_values(order, p=3), {(0, 1): 1.0, (0, 4): 1.0})


class CalibrationTests(unittest.TestCase):
    @patch.object(fdr_control, "LinearGAM")
    def test_weighted_fit_and_one_sided_scores(self, gam):
        # One original, two mixed and one double-knockoff pair. No truth labels.
        attrs = np.array([[8, 2, 0, 0], [8, 0, 0, 3],
                          [0, 2, 4, 0], [0, 0, 4, 3]], dtype=float)
        projection = np.array([[1, -2], [3, 4], [0, -1], [2, 5]], dtype=float)
        weights = np.array([0.5, 1.0, 1.5, 2.0])
        expected_obs = np.log1p(np.array([1, 2, 4, 5]) / 3.0)
        expected_pred = expected_obs - [0.125, 0.25, -0.5, 0.375]
        model = gam.return_value
        model.fit.return_value = model
        model.predict.return_value = expected_pred.copy()

        obs, pred, scores = fdr_control.calibrate_interactions(
            attr_onehot=attrs, projected_pair_onehot=projection,
            raw=np.array([1., 2., 4., 5.]), weights=weights.copy(),
            is_knockoff=np.array([False, True, True, True]))

        gam.assert_called_once_with(n_splines=6)
        joint = np.log1p(np.array([2, 3, 2, 3]) / 4.25)
        design = np.column_stack([attrs, projection, joint])
        np.testing.assert_allclose(model.fit.call_args.args[0], design)
        np.testing.assert_allclose(model.fit.call_args.args[1], expected_obs)
        np.testing.assert_allclose(model.fit.call_args.kwargs["weights"], weights)
        np.testing.assert_allclose(model.predict.call_args.args[0], design)
        np.testing.assert_allclose(obs, expected_obs)
        np.testing.assert_allclose(pred, expected_pred)
        # Clip negative residuals and double each knockoff pair exactly once.
        np.testing.assert_allclose(scores, [0.125, 0.5, 0.0, 0.75])

    @patch.object(fdr_control, "LinearGAM")
    def test_zero_attributions_and_scores(self, gam):
        model = gam.return_value
        model.fit.return_value = model
        model.predict.return_value = np.zeros(4)
        with np.errstate(divide="raise", invalid="raise"):
            outputs = fdr_control.calibrate_interactions(
                np.zeros((4, 4)), np.ones((4, 1)), np.zeros(4),
                np.ones(4), np.array([False, True, True, True]))
        for values in outputs:
            np.testing.assert_array_equal(values, np.zeros(4))


class PipelineTests(unittest.TestCase):
    def test_rerun_replaces_csvs_and_orders_seeds_numerically(self):
        p = 10
        originals = list(combinations(range(p), 2))
        data = dict(func_num=1, true_indices=[0, 1], true_pairs=originals[:1],
                    false_pairs=originals[1:], attributions=np.linspace(0.1, 1, 2*p).tolist(),
                    original_knockoff_pairs=[(i, p+j) for i in range(p) for j in range(p) if i != j],
                    knockoff_knockoff_pairs=list(combinations(range(p, 2*p), 2)))
        with TemporaryDirectory(prefix="mlp_") as tmp:
            folder = Path(tmp)
            # Run once with seed 10. Adding seed 2 moves seed 10 to round 1.
            for seed in (10, 2):
                scores = np.full((2*p, 2*p), 0.01)
                scores[0, 1] = seed
                data.update(seed=seed, interactions=scores.tolist())
                (folder / f"func1_seed{seed}.json").write_text(json.dumps(data))
                fdr_control.fdr_control(folder, target_fdr=0.20 if seed == 10 else 0.05)

            out = folder / "fdr_control"
            attrs = pd.read_csv(out / "attributions.csv")
            pairs = pd.read_csv(out / "interactions.csv")
            metrics = pd.read_csv(out / "fdr_power.csv")

        self.assertEqual(attrs.groupby("seed").size().tolist(), [2*p, 2*p])
        self.assertEqual(metrics.seed.tolist(), [0, 1])
        self.assertEqual(metrics.target_fdr.tolist(), [0.05, 0.05])
        self.assertEqual(pairs.groupby("seed").interaction.max().tolist(), [2, 10])
        means = pairs.groupby("seed").interaction.transform("mean")
        np.testing.assert_allclose(pairs.obs, np.log1p(pairs.interaction / means))
        multiplier = np.where(pairs.type == "Knockoff", 2, 1)
        expected = np.maximum(0, pairs.obs - pairs.pred) * multiplier
        np.testing.assert_allclose(pairs.calibrated_interaction, expected, atol=1e-12)
        np.testing.assert_array_equal(metrics.calibrated_power, [1, 1])


if __name__ == "__main__":
    unittest.main()
