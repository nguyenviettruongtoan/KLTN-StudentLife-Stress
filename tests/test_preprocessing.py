import numpy as np
import pandas as pd
from studentlife_stress.features.preprocessing import transform
from studentlife_stress.features.selection import select


def test_preprocessor_train_only():
    X = pd.DataFrame({"numeric": [1., 2., np.nan, 4., 5., 6., 999., 888., 777.],
                      "category": ["a", "b", "a", "b", "a", "b", "unseen", "unseen", "unseen"],
                      "absent_in_train": [np.nan] * 6 + [1., 2., 3.]})
    a, b = np.arange(6), np.arange(6, 9)
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    first = transform(X, y, a, b)
    pre = first[-1]["pre"]
    assert pre.named_transformers_["num"].named_steps["impute"].statistics_[0] == 4.
    assert "absent_in_train" not in first[-1]["columns"]
    X.loc[b, "numeric"] = -1e12
    X.loc[b, "category"] = "another_unseen"
    second = transform(X, y, a, b)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[3], second[3])


def test_kbest_ignores_inner_validation_labels():
    X = pd.DataFrame(np.random.default_rng(2).normal(size=(12, 5)))
    X.columns = [f"f{i}" for i in range(5)]
    a, b = np.arange(9), np.arange(9, 12)
    y = np.array([0, 1, 2] * 4)
    first = select(transform(X, y, a, b), 2)
    y[b] = [2, 2, 2]
    second = select(transform(X, y, a, b), 2)
    np.testing.assert_array_equal(first[2], second[2])
