from pathlib import Path
import subprocess
import sys
import pytest
import yaml
from studentlife_stress.experiments.common import PROJECT, load_config
from studentlife_stress.utils.io import read_json


@pytest.mark.parametrize("week,config_name,script", [
    ("week05", "week05_baselines_v2.yaml", "week05_baselines.py"),
    ("week06", "week06_toa.yaml", "week06_toa.py")])
def test_quick_experiment_runs(training_fixture, tmp_path, week, config_name, script):
    config = load_config(PROJECT / "configs" / config_name)
    config.update(input_dir=str(training_fixture), mode="quick")
    if week == "week06":
        config["branches"] = ["compact"]
    path = tmp_path / "test_config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    out = tmp_path / "software_test_outputs"
    command = [sys.executable, str(PROJECT / "experiments" / script), "--config", str(path), "--output", str(out)]
    first = subprocess.run(command, cwd=PROJECT, capture_output=True, text=True, timeout=120)
    assert first.returncode == 0, first.stdout + first.stderr
    assert read_json(out / "run_manifest.json")["status"] == "complete"
    second = subprocess.run(command, cwd=PROJECT, capture_output=True, text=True, timeout=120)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "RESUME" in second.stdout
