from pathlib import Path
import uuid
import numpy as np
import pandas as pd
import pytest
from studentlife_stress.experiments.common import PROJECT
from studentlife_stress.features.feature_sets import COMPACT
from studentlife_stress.utils.io import read_json, write_json, write_csv
from studentlife_stress.utils.hashing import hash_file
from studentlife_stress.data.load import TRAIN_FILES


def pytest_configure(config):
    # Keep disposable fixtures in a new workspace directory. Windows sandbox
    # and normal-user processes may have different ownership of system TEMP.
    if config.option.basetemp is None:
        cache = (PROJECT / ".cache").resolve()
        target = cache / ("pytest-" + uuid.uuid4().hex)
        assert target.resolve().is_relative_to(cache) and not target.exists()
        config.option.basetemp = str(target)


@pytest.fixture
def reference():
    protocol = read_json(PROJECT / "configs/protocols/frozen_protocol.json")
    choices = read_json(PROJECT / "configs/protocols/v2_fold_choices.json")
    rows = {r["row"]: (r["uid"], r["true"]) for c in choices.values() for r in c["predictions"]}
    return protocol, choices, rows


@pytest.fixture
def training_fixture(tmp_path, reference):
    """Synthetic values for software tests only, never thesis results."""
    protocol, _, rows = reference
    root = tmp_path / "synthetic_train"
    root.mkdir()
    rng = np.random.default_rng(2026)
    columns = COMPACT + [f"synthetic_{i}" for i in range(1473 - len(COMPACT))]
    X = pd.DataFrame(rng.normal(size=(102, 1473)), columns=columns)
    X.iloc[::5, 0] = np.nan
    meta = pd.DataFrame({"uid": [rows[i][0] for i in range(102)],
                         "label": [["low", "medium", "high"][rows[i][1]] for i in range(102)],
                         "anchor": "2013-04-08", "history_start": "2013-04-01"})
    stress = pd.DataFrame([dict(uid=uid, day=str(day) + " 00:00:00-04:00", severity=int(i % 5)) for uid in meta.uid.unique() for i, day in enumerate(pd.date_range("2013-04-01", periods=7).date)])
    write_csv(X, root / "X_train_raw.csv.gz", index=False)
    write_csv(meta, root / "metadata_train.csv", index=False)
    write_csv(stress, root / "stress_train_people.csv.gz", index=False)
    write_json(root / "feature_dtypes.json", {c: str(X[c].dtype) for c in X})
    write_json(root / "inner_group_folds.json", [{"train": f["train"], "validation": f["validation"]} for f in protocol["folds"]])
    write_json(root / "rebuilt_identity.json", dict(input_hashes={n: hash_file(root / n) for n in TRAIN_FILES},
               frozen_protocol_sha256=hash_file(PROJECT / "configs/protocols/frozen_protocol.json"), row_identity_verified=True,
               stress_train_sha256=hash_file(root / "stress_train_people.csv.gz"), fixture_only=True))
    # If development tries to read these, parsing must fail.
    for name in ["X_test_raw.csv.gz", "metadata_test.csv", "stress_clean.csv.gz"]:
        (root / name).write_bytes(b"DO NOT READ HOLDOUT")
    return root
