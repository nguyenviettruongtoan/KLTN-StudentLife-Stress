import pytest
from studentlife_stress.experiments.common import Run
from studentlife_stress.utils.io import read_json


def test_resume_completed_and_partial_tasks(tmp_path):
    out = tmp_path / "run"
    with Run(out, {"mode": "quick"}, {"data": "abc"}) as run:
        (run.task_dir("finished") / "artifact.csv").write_text("a,b\n1,2\n")
        run.finish("finished", {"score": .5})
        (run.task_dir("partial") / "partial.tmp").write_text("unfinished")
    with Run(out, {"mode": "quick"}, {"data": "abc"}) as run:
        assert run.completed("finished") == {"score": .5}
        assert run.completed("partial") is None
    for cfg, inputs in [({"mode": "full"}, {"data": "abc"}), ({"mode": "quick"}, {"data": "changed"})]:
        with pytest.raises(ValueError, match="Resume refused"):
            Run(out, cfg, inputs)


def test_checkpoint_artifact_corruption_stops(tmp_path):
    with Run(tmp_path / "run", {}, {}) as run:
        artifact = run.task_dir("task") / "prediction.csv"
        artifact.write_text("original")
        run.finish("task", {})
        artifact.write_text("changed")
        with pytest.raises(ValueError, match="artifact missing or changed"):
            run.completed("task")


def test_manifest_records_failure(tmp_path):
    out = tmp_path / "run"
    with pytest.raises(RuntimeError):
        with Run(out, {}, {}):
            raise RuntimeError("interrupted work")
    manifest = read_json(out / "run_manifest.json")
    assert manifest["status"] == "failed"
    assert manifest["runtime_seconds"] >= 0
    assert manifest["end_time"]


def test_code_change_stops_resume(tmp_path, monkeypatch):
    from studentlife_stress.experiments import common
    out = tmp_path / "run"
    with Run(out, {}, {}):
        pass
    monkeypatch.setattr(common, "hash_tree", lambda *args: {"changed.py": "different"})
    with pytest.raises(ValueError, match="Resume refused"):
        Run(out, {}, {})
