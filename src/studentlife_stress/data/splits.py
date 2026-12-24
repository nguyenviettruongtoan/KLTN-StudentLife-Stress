"""Bind rebuilt data to the existing protocol; never regenerate folds for scores."""
from pathlib import Path
import pandas as pd
from studentlife_stress.utils.io import read_json, write_json
from studentlife_stress.utils.hashing import hash_file
from .validation import require, validate_folds
from .load import TRAIN_FILES


def bind_rebuilt(root, protocol_path, choices_path):
    root = Path(root)
    protocol = read_json(protocol_path)
    choices = read_json(choices_path)
    reference = {}
    for choice in choices.values():
        for prediction in choice["predictions"]:
            key = prediction["row"]
            value = (prediction["uid"], prediction["true"])
            require(key not in reference or reference[key] == value, "Conflicting reference row identity")
            reference[key] = value
    meta = pd.read_csv(root / "metadata_train.csv")
    y = meta.label.map({"low": 0, "medium": 1, "high": 2}).to_numpy()
    require(len(meta) == len(reference) == 102, "Rebuilt sample count differs")
    require(all((r.uid, int(y[i])) == reference[i] for i, r in meta.iterrows()), "Rebuilt UID/label/row order differs from V2")
    frozen_outer = [{"train": f["train"], "validation": f["validation"]} for f in protocol["folds"]]
    require(read_json(root / "inner_group_folds.json") == frozen_outer, "Rebuilt outer indices differ; refusing to change frozen folds")
    require(len(read_json(root / "feature_dtypes.json")) == 1473, "Rebuilt feature count differs")
    holdout = pd.read_csv(root / "metadata_test.csv")  # Week4 construction/audit only.
    require(not set(meta.uid) & set(holdout.uid), "Train/test UID overlap")
    require(len(holdout) == 33 and holdout.uid.nunique() == 8, "Holdout population differs")
    validate_folds(protocol["folds"], y, meta.uid.to_numpy())
    hashes = {name: hash_file(root / name) for name in TRAIN_FILES}
    binding = dict(identity="rebuilt_not_historical", input_hashes=hashes,
                   historical_input_hashes=protocol["input_hashes"],
                   exact_historical_hash_matches={n: h == protocol["input_hashes"][n] for n, h in hashes.items()},
                   frozen_protocol_sha256=hash_file(protocol_path), choices_sha256=hash_file(choices_path),
                   stress_train_sha256=hash_file(root / "stress_train_people.csv.gz"),
                   row_identity_verified=True, holdout_uid_overlap=0,
                   limitation="Original X artifact is absent; row/fold identity alone does not prove all feature values are identical.")
    write_json(root / "rebuilt_identity.json", binding)
    return binding
