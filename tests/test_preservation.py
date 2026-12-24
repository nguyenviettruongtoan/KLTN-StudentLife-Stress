import ast
import inspect
from studentlife_stress.experiments.common import PROJECT
from studentlife_stress.utils.io import read_json
from studentlife_stress.utils.hashing import hash_file
from studentlife_stress.optimization import toa


def test_original_sources_unchanged():
    records = read_json(PROJECT / "docs/audit/source_preservation.json")
    assert len(records) == 8
    for record in records:
        assert hash_file(PROJECT / record["archived"]) == record["sha256"]


def test_toa_core_has_no_classifier_dependency():
    tree = ast.parse(inspect.getsource(toa))
    modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.append(node.module)
    assert modules == ["numpy"]
