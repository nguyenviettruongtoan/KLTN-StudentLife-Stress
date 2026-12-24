"""Small, atomic UTF-8 IO helpers; stable gzip headers for new artifacts."""
import gzip
import io
import json
from pathlib import Path
import numpy as np


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


def path_order(paths):
    """Match Linux notebook ordering even for WindowsPath (case insensitive)."""
    return sorted(paths, key=lambda path: path.as_posix())


def write_csv(frame, path, **kwargs):
    """Preserve pandas values; fix line endings and gzip time, not old hashes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs.setdefault("lineterminator", "\n")
    payload = frame.to_csv(None, **kwargs).encode("utf-8")
    if path.suffix == ".gz":
        stream = io.BytesIO()
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as archive:
            archive.write(payload)
        payload = stream.getvalue()
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)
