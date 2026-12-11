import unittest

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from scripts.verify_cad_ranking import balanced_accuracy, ranking


class PairedScoreTests(unittest.TestCase):
    def test_weighted_draws_match_independent_metrics_with_ties(self):
        gold = np.array([False, True, False, True])
        scores = np.array([1.0, 1.0, -0.5, 3.0])
        predictions = scores >= 1
        weights = np.array([[1, 1, 1, 1], [0, 3, 2, 1], [2, 1, 1, 4]])
        np.testing.assert_allclose(
            ranking(scores, gold, weights),
            [roc_auc_score(gold, scores, sample_weight=w) for w in weights],
        )
        np.testing.assert_allclose(
            balanced_accuracy(predictions, gold, weights),
            [
                balanced_accuracy_score(gold, predictions, sample_weight=w)
                for w in weights
            ],
        )
