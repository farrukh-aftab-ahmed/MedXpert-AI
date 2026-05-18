import numpy as np
import pytest
import torch
from unittest.mock import MagicMock


class TestVotingEnsemble:
    def test_majority_vote_simple(self):
        predictions = np.array([0, 0, 1])
        from collections import Counter
        vote = Counter(predictions).most_common(1)[0][0]
        assert vote == 0

    def test_weighted_average(self):
        probs = np.array([
            [0.8, 0.2],
            [0.6, 0.4],
            [0.3, 0.7],
        ])
        weights = np.array([0.5, 0.3, 0.2])
        weighted = np.average(probs, axis=0, weights=weights)
        assert weighted.argmax() == 0

    def test_soft_vote_ties_resolved(self):
        probs = np.array([
            [0.5, 0.5],
            [0.5, 0.5],
        ])
        avg = probs.mean(axis=0)
        assert avg.argmax() == 0  # argmax returns first index on tie

    def test_ensemble_three_models_consensus(self):
        preds = [np.array([0, 1, 2, 0]), np.array([0, 1, 2, 1]), np.array([0, 1, 2, 0])]
        stacked = np.stack(preds)
        from scipy.stats import mode
        majority, _ = mode(stacked, axis=0, keepdims=False)
        np.testing.assert_array_equal(majority, [0, 1, 2, 0])
