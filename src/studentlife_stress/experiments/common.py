"""Config, manifest and resumable task IO; no experiment tracking service."""
from datetime import datetime, timezone
import importlib.metadata
import platform
from pathlib import Path
import shutil
import subprocess
import time
import uuid
import yaml
from studentlife_stress.utils.io import read_json, write_json
from studentlife_stress.utils.hashing import hash_file, hash_tree, fingerprint

PROJECT = Path(__file__).resolve().parents[3]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def environment():
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "matplotlib", "joblib", "threadpoolctl", "PyYAML"]:
        result[package] = importlib.metadata.version(package)
    return result


def merge(base, override):
    result = dict(base)
    for key, value in override.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result


def load_config(path):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "extends" in config:
        config = merge(load_config(path.parent / config.pop("extends")), config)
    return config


def project_path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT / path).resolve()


def code_version():
    executable = shutil.which("git")
    if executable is None:
        bundled = PROJECT / ".tools/git/cmd/git.exe"
        executable = str(bundled) if bundled.exists() else None
    if executable is None:
        return None
    result = subprocess.run([executable, "rev-parse", "HEAD"], cwd=PROJECT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


class Run:
    """A directory is bound to exactly one config/data/code/environment identity."""
    def __init__(self, out, config, inputs):
        self.out = Path(out)
        self.path = self.out / "run_manifest.json"
        self.identity = dict(config=config, input_hashes=inputs,
                             source_hashes=hash_tree(PROJECT / "src", "*.py"),
                             environment=environment(), git_commit=code_version())
        self.fingerprint = fingerprint(self.identity)
        self.previous = read_json(self.path) if self.path.exists() else None
        if self.previous and self.previous["fingerprint"] != self.fingerprint:
            raise ValueError("Resume refused: config/data/code/environment changed. Use a new output directory.")
        if self.out.exists() and any(self.out.iterdir()) and self.previous is None:
            raise ValueError("Output directory is not empty and has no manifest. Use a new directory.")
        self.started = None

    def __enter__(self):
        self.out.mkdir(parents=True, exist_ok=True)
        self.started = time.perf_counter()
        self.manifest = dict(self.identity, fingerprint=self.fingerprint,
                             start_time=self.previous["start_time"] if self.previous else utc_now(),
                             attempts=self.previous.get("attempts", []) if self.previous else [],
                             status="running", test_used_for_tuning=False)
        self.attempt = {"start_time": utc_now(), "status": "running"}
        self.manifest["attempts"].append(self.attempt)
        write_json(self.path, self.manifest)
        write_json(self.out / "resolved_config.json", self.identity["config"])
        return self

    def __exit__(self, exc_type, exc, traceback):
        status = "complete" if exc is None else ("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed")
        self.attempt.update(end_time=utc_now(), runtime_seconds=time.perf_counter() - self.started, status=status)
        self.manifest.update(end_time=utc_now(), runtime_seconds=sum(a.get("runtime_seconds", 0) for a in self.manifest["attempts"]), status=status)
        if exc is not None:
            self.attempt["error"] = f"{type(exc).__name__}: {exc}"
        write_json(self.path, self.manifest)
        return False

    def task_dir(self, tag):
        if not tag or Path(tag).name != tag or tag in {".", ".."}:
            raise ValueError("Invalid task tag")
        folder = self.out / "checkpoints" / tag
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def completed(self, tag):
        folder = self.task_dir(tag)
        path = folder / "done.json"
        if not path.exists():
            return None
        saved = read_json(path)
        if saved.get("fingerprint") != self.fingerprint:
            raise ValueError(f"Checkpoint identity differs: {tag}")
        if saved.get("status") != "complete" or saved.get("payload_hash") != fingerprint(saved["result"]):
            raise ValueError(f"Checkpoint result changed: {tag}")
        for name, expected in saved["artifacts"].items():
            artifact = (folder / name).resolve()
            if not artifact.is_relative_to(folder.resolve()) or not artifact.is_file() or hash_file(artifact) != expected:
                raise ValueError(f"Checkpoint artifact missing or changed: {tag}/{name}")
        return saved["result"]

    def finish(self, tag, result):
        folder = self.task_dir(tag)
        files = {p.relative_to(folder).as_posix(): hash_file(p) for p in sorted(folder.rglob("*")) if p.is_file() and p.name != "done.json" and p.suffix != ".tmp"}
        write_json(folder / "done.json", dict(fingerprint=self.fingerprint, status="complete", end_time=utc_now(), artifacts=files, payload_hash=fingerprint(result), result=result))


def new_run_path(base, mode):
    return project_path(base) / mode / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6])
