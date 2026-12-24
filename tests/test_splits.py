from copy import deepcopy
import numpy as np
import pytest
from studentlife_stress.data.validation import group_disjoint, validate_folds


def test_group_split_has_no_overlap():
    group_disjoint(np.array(["a", "a", "b", "c"]), [0, 1], [2, 3])
    with pytest.raises(ValueError, match="UID overlap"):
        group_disjoint(np.array(["a", "a", "b"]), [0], [1, 2])


def test_outer_inner_indices_valid(reference):
    protocol, _, rows = reference
    y = np.array([rows[i][1] for i in range(102)])
    groups = np.array([rows[i][0] for i in range(102)])
    validate_folds(protocol["folds"], y, groups)
    changed = deepcopy(protocol["folds"])
    changed[0]["inner"][0]["train"][0] = changed[0]["validation"][0]
    with pytest.raises(ValueError, match="Inner partition"):
        validate_folds(changed, y, groups)
