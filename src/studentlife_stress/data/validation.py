import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def group_disjoint(groups, train, validation):
    require(not set(np.asarray(groups)[train]) & set(np.asarray(groups)[validation]), "UID overlap between train and validation/test")


def validate_folds(protocol, y, groups):
    n = len(y)
    seen = []
    fold_ids = set()
    for fold in protocol:
        require(fold["fold"] not in fold_ids, "Duplicate outer fold id")
        fold_ids.add(fold["fold"])
        a, b = fold["train"], fold["validation"]
        require(all(isinstance(i, int) and 0 <= i < n for i in a + b), "Invalid outer index")
        require(sorted(a + b) == list(range(n)), "Outer partition has duplicate/missing indices")
        group_disjoint(groups, a, b)
        seen.extend(b)
        inner_seen = []
        for inner in fold["inner"]:
            c, d = inner["train"], inner["validation"]
            require(sorted(c + d) == sorted(a), "Inner partition escapes outer-train or overlaps")
            group_disjoint(groups, c, d)
            require(set(y[c]) == set(y[d]) == {0, 1, 2}, "Inner split lacks a class")
            inner_seen.extend(d)
        require(sorted(inner_seen) == sorted(a), "Inner validation coverage differs")
    require(sorted(seen) == list(range(n)), "Outer validation must cover every row exactly once")
