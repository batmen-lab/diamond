"""Checks for reproducible conditional controls used in the tabular tutorial."""

from pathlib import Path
import sys
import unittest

from joblib import parallel_backend
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from knockoffs.gen_Knockoffsdiag import conditional_sequential_gen_ko


class ConditionalKnockoffsTests(unittest.TestCase):
    def test_seed_controls_shuffling_across_workers(self):
        x = np.random.default_rng(45).normal(size=(120, 5))

        def generate(seed, workers=1):
            return conditional_sequential_gen_ko(x, np.zeros(5, dtype=bool),
                                                seed=seed, n_jobs=workers)

        first = generate(11)
        self.assertEqual(first.shape, x.shape)
        with parallel_backend("threading"):
            np.testing.assert_array_equal(first, generate(11, workers=2))
        self.assertFalse(np.array_equal(first, generate(12)))
