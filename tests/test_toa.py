import ast
import json
import numpy as np
import pytest
from studentlife_stress.experiments.common import PROJECT
from studentlife_stress.optimization.toa import optimize, decode
from studentlife_stress.experiments.fitness import Fitness


def test_toa_reproducible_same_seed():
    objective = lambda x: float(np.sum(x*x))
    first = optimize(objective, 5, seed=11, budget=77)
    second = optimize(objective, 5, seed=11, budget=77)
    np.testing.assert_array_equal(first[0], second[0])
    assert first[1:] == second[1:]


def test_toa_stays_in_bounds():
    calls = []
    def objective(x):
        assert ((x >= -5) & (x <= 5)).all()
        calls.append(x.copy())
        return float(np.sum(x*x))
    optimize(objective, 5, lower=-5, upper=5, budget=77)
    assert len(calls) == 77


def test_toa_best_fitness_nonincreasing():
    _, _, trace = optimize(lambda x: float(np.sum(x*x)), 4, budget=123)
    assert np.all(np.diff([r["best_loss"] for r in trace]) <= 0)
    assert any(r["phase"] == "centroid" for r in trace)


def test_decode_mask():
    np.testing.assert_array_equal(decode([0, .499, .5, 1]), [False, False, True, True])


def test_empty_mask_handling():
    fitness = Fitness([dict(scope="inner")], "tree")
    assert fitness(np.zeros(58)) == 2.
    assert fitness.fits == 0
    assert fitness(np.zeros(58)) == 2.
    assert fitness.hits == 1


def test_fitness_rejects_outer_validation():
    with pytest.raises(ValueError, match="inner-fold"):
        Fitness([dict(scope="outer")], "tree")


def test_core_matches_archived_notebook():
    path = PROJECT / "notebooks/archive/week06/studentlife-tuan6-toa.ipynb"
    nb = json.loads(path.read_text(encoding="utf-8"))
    files = ast.literal_eval(ast.parse("".join(nb["cells"][2]["source"])).body[0].value)
    namespace = {}
    exec(compile(files["toa.py"], "archived_toa.py", "exec"), namespace)
    for method in ["toa", "random"]:
        objective = lambda x: float(np.sum((x - .7)**2))
        expected = namespace["optimize"](objective, 6, seed=22, budget=95, method=method)
        actual = optimize(objective, 6, seed=22, budget=95, method=method)
        np.testing.assert_array_equal(actual[0], expected[0])
        assert actual[1:] == expected[1:]
