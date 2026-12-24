import hashlib
import json
from pathlib import Path
from .io import clean


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(clean(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def hash_tree(root, pattern="*"):
    root = Path(root)
    return {p.relative_to(root).as_posix(): hash_file(p) for p in sorted(root.rglob(pattern)) if p.is_file()}
