"""Allowlisted training loader. Never discovers or reads holdout files."""
from pathlib import Path
import numpy as np
import pandas as pd
from studentlife_stress.utils.io import read_json
from studentlife_stress.utils.hashing import hash_file
from .validation import require, validate_folds

TRAIN_FILES = ("X_train_raw.csv.gz", "metadata_train.csv", "inner_group_folds.json", "feature_dtypes.json")


def load_training(root, protocol_path, identity="historical", need_stress=False):
    root = Path(root)
    protocol = read_json(protocol_path)
    hashes = {name: hash_file(root / name) for name in TRAIN_FILES}
    if identity == "historical":
        require(hashes == protocol["input_hashes"], "Input hash differs from historical Week4. No folds or hashes will be regenerated.")
    elif identity == "rebuilt":
        binding = read_json(root / "rebuilt_identity.json")
        require(binding["input_hashes"] == hashes, "Rebuilt input hash changed")
        require(binding["frozen_protocol_sha256"] == hash_file(protocol_path), "Frozen protocol changed")
        require(binding["row_identity_verified"], "Rebuilt row identity has not been verified")
        hashes["rebuilt_identity.json"] = hash_file(root / "rebuilt_identity.json")
    else:
        raise ValueError("input_identity must be historical or rebuilt")
    dtype = read_json(root / "feature_dtypes.json")
    X = pd.read_csv(root / "X_train_raw.csv.gz", dtype={c: str for c, t in dtype.items() if t == "object"}).replace([np.inf, -np.inf], np.nan)
    meta = pd.read_csv(root / "metadata_train.csv")
    require(X.shape == (102, 1473) and len(meta) == 102 and meta.uid.nunique() == 30, "Training schema/sample identity differs")
    y = meta.label.map({"low": 0, "medium": 1, "high": 2}).to_numpy()
    require(set(y) == {0, 1, 2}, "Invalid labels")
    g = meta.uid.to_numpy()
    old = read_json(root / "inner_group_folds.json")
    require(old == [{"train": f["train"], "validation": f["validation"]} for f in protocol["folds"]], "Week4 folds differ from frozen outer folds")
    validate_folds(protocol["folds"], y, g)
    stress = None
    if need_stress:
        path = root / "stress_train_people.csv.gz"
        hashes[path.name] = hash_file(path)
        if identity == "rebuilt":
            require(hashes[path.name] == binding["stress_train_sha256"], "Training EMA hash changed")
        stress = pd.read_csv(path)
        require(set(stress.uid) <= set(g), "Training EMA contains a held-out UID")
    hashes["protocol"] = hash_file(protocol_path)
    return X, meta, y, g, protocol, stress, hashes
