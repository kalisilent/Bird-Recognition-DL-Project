import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from birdclef.evaluation.roc import per_class_auc, summarize


def test_ties_and_missing_classes():
    y = np.array([[0,1,0],[1,0,0],[0,1,0],[1,0,0]])
    s = np.array([[.2,.3,.4],[.2,.1,.5],[.8,.9,.1],[.9,.3,.2]])
    actual = per_class_auc(y, s)
    assert actual[:2] == pytest.approx([roc_auc_score(y[:,i],s[:,i]) for i in range(2)])
    assert np.isnan(actual[2])


def test_identical_predictions_have_zero_paired_difference():
    rng = np.random.default_rng(42)
    y = rng.integers(0,2,(30,3)); s = rng.random(y.shape)
    _, draws = summarize(y, {"a":s,"b":s.copy()}, np.ones(3,bool), 20)
    np.testing.assert_array_equal(draws['a']-draws['b'], np.zeros(20))


def test_nonfinite_predictions_rejected():
    with pytest.raises(ValueError):
        per_class_auc(np.array([[0],[1]]),np.array([[np.nan],[.2]]))
