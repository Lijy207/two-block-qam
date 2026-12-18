"""Check input validity, zero errors and ring-prior handling for the paper protocols."""
import sys
import unittest
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
for directory in ("01_multitask_and_objective_reuse", "02_coherent_prediction_and_ratings", "03_label_access_and_precision"):
    sys.path.insert(0, str(ROOT / directory))

from label_access import solve
from rank_component import choose
from ratings import fit, predict, select_joint
from run import train
from shared_targets import reference


class PublishedInputRegressions(unittest.TestCase):
    def test_unsigned_samples_and_ratings(self):
        for dtype in (np.int8, np.int64, np.uint8, np.uint64):
            with self.subTest(dtype=dtype):
                self.assertEqual(train(0, np.zeros(4, dtype=dtype)), (4, 2))
                scores = np.array([[[1, 1, 1], [1, 4, 5]]], dtype=dtype)
                mask = np.array([[[1, 1, 0], [1, 1, 1]]], dtype=bool)
                np.testing.assert_array_equal(reference(scores, mask, 0, 1), [[0, 1, 0, 1, 1, 0]])

    def test_zero_error_and_existing_ties(self):
        joint = [((5,), 1., 1.), ((3,), 0., 0.), ((2,), 0., 0.)]
        ranks = [dict(l=2, k=10, weight=w, RMSE=e, MAE=e)
                 for w, e in [(0, 1.), (3, 0.), (2, 0.)]]
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for order in (slice(None), slice(None, None, -1)):
                self.assertEqual(select_joint(joint[order]), (2,))
                self.assertEqual(choose(ranks[order], range(4))["weight"], 2)
                self.assertEqual(choose(ranks[order], (0,))["weight"], 0)

    def test_invalid_training_and_prediction_inputs(self):
        valid = np.array([[i, i, 3] for i in range(40)])
        for column, value in ((0, -.5), (1, 1.7), (2, 3.1), (2, 5.9), (2, np.nan)):
            wrong = valid.astype(float)
            wrong[0, column] = value
            with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                fit(wrong, valid, 40, 40, 42)
            with self.assertRaises(ValueError):
                fit(valid, wrong, 40, 40, 42)
        model = dict(user_degree=np.ones(40), item_degree=np.ones(40))
        for keys in ([[-.5, -.5]], [[0, 1.3]], [[0, np.inf]], np.array([[2**63, 0]], dtype=np.uint64)):
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                predict(model, keys)

    def test_unknown_ring_prior(self):
        self.assertEqual(Fraction(solve(6, "iid")["average_optimal"]), Fraction(109, 32))
        with self.assertRaises(ValueError):
            solve(6, "iiid")


if __name__ == "__main__":
    unittest.main()
