from pathlib import Path
import builtins
import numpy as np
import pytest
from studentlife_stress.experiments.common import PROJECT
from studentlife_stress.data.load import load_training
from studentlife_stress.experiments.week06 import prepare_nested
from studentlife_stress.features.grouped import prepare_compact
from studentlife_stress.experiments.fitness import Fitness


def test_development_never_opens_holdout(training_fixture, monkeypatch):
    original = Path.open
    original_builtin = builtins.open
    forbidden = {"X_test_raw.csv.gz", "metadata_test.csv", "stress_clean.csv.gz"}
    def checked(path, *args, **kwargs):
        if path.name in forbidden:
            pytest.fail("Attempted holdout read")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", checked)
    def checked_builtin(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path).name in forbidden:
            pytest.fail("Attempted holdout read via builtins.open")
        return original_builtin(path, *args, **kwargs)
    monkeypatch.setattr(builtins, "open", checked_builtin)
    load_training(training_fixture, PROJECT / "configs/protocols/frozen_protocol.json", "rebuilt", need_stress=True)


def test_input_hash_change_stops(training_fixture):
    path = training_fixture / "metadata_train.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="input hash changed"):
        load_training(training_fixture, PROJECT / "configs/protocols/frozen_protocol.json", "rebuilt")


def test_toa_fitness_ignores_outer_labels(training_fixture):
    X, _, y, _, protocol, _, _ = load_training(training_fixture, PROJECT / "configs/protocols/frozen_protocol.json", "rebuilt")
    fold = protocol["folds"][0]
    inner, _ = prepare_nested(X, y, fold, prepare_compact)
    first = Fitness(inner, "tree")(np.ones(58))
    changed = y.copy()
    changed[fold["validation"]] = 2
    inner_changed, _ = prepare_nested(X, changed, fold, prepare_compact)
    second = Fitness(inner_changed, "tree")(np.ones(58))
    assert first == second


def test_changed_frozen_protocol_stops(training_fixture, tmp_path):
    source = PROJECT / "configs/protocols/frozen_protocol.json"
    changed = tmp_path / "changed_protocol.json"
    changed.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Frozen protocol changed"):
        load_training(training_fixture, changed, "rebuilt")
