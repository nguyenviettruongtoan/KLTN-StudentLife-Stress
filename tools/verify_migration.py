"""Read-only scientific checks on train data; writes a separate audit report.

Refits the 20 frozen V2 choices (80 small fits), never searches parameters and
never reads holdout data. Missing historical artifacts remain explicitly unknown.
"""
from pathlib import Path
import ast
import hashlib
import importlib.metadata
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from threadpoolctl import threadpool_limits
from studentlife_stress.experiments.common import PROJECT, environment, utc_now
from studentlife_stress.data.load import load_training
from studentlife_stress.features.grouped import prepare_full, rank_encoded
from studentlife_stress.models.baselines import estimator, fit_model
from studentlife_stress.metrics.classification import f1
from studentlife_stress.utils.io import read_json, write_json
from studentlife_stress.utils.hashing import hash_file, hash_tree


def main():
    cfg = PROJECT / "configs/protocols"
    data_root = PROJECT / "data/processed/week04/rebuilt_v2"
    sources = read_json(PROJECT / "docs/audit/source_preservation.json")
    preserved = [{**r, "verified": hash_file(PROJECT / r["archived"]) == r["sha256"]} for r in sources]
    assert all(r["verified"] for r in preserved)
    X, meta, y, groups, protocol, _, hashes = load_training(data_root, cfg / "frozen_protocol.json", "rebuilt")
    choices = read_json(cfg / "v2_fold_choices.json")
    rows = []
    for fold in protocol["folds"]:
        prepared = {}
        for kind in ["tree", "rf", "svm_rbf", "xgb"]:
            choice = choices[f"{kind}_{fold['fold']}"]
            params, scaler = choice["metrics"]["params"], choice["scaler"]
            if scaler not in prepared:
                prepared[scaler] = ([prepare_full(X, y, z["train"], z["validation"], scaler) for z in fold["inner"]], prepare_full(X, y, fold["train"], fold["validation"], scaler))
            inner, outer = prepared[scaler]
            values = []
            for d in inner:
                a, b, _, _ = rank_encoded(d, params["k"])
                model = fit_model(estimator(kind, params), a, d["ya"], params)
                values.append(f1(d["yb"], model.predict(b)))
            a, b, _, _ = rank_encoded(outer, params["k"])
            model = fit_model(estimator(kind, params), a, outer["ya"], params)
            predictions = model.predict(b)
            expected = {r["row"]: r["predicted"] for r in choice["predictions"]}
            measured = f1(outer["yb"], predictions)
            match = bool(np.isclose(np.mean(values), choice["metrics"]["inner_f1"], atol=1e-10)
                         and np.isclose(measured, choice["metrics"]["macro_f1"], atol=1e-10)
                         and all(int(predictions[j]) == expected[i] for j, i in enumerate(fold["validation"])))
            rows.append(dict(model=kind, fold=fold["fold"], inner_f1=float(np.mean(values)), outer_f1=measured,
                             expected_inner_f1=choice["metrics"]["inner_f1"], expected_outer_f1=choice["metrics"]["macro_f1"], matches_saved_predictions_and_f1=match))
            print(kind, fold["fold"], "PASS" if match else "DIFF", flush=True)
    dtype_text = (data_root / "feature_dtypes.json").read_text(encoding="utf-8")
    dtypes = json.loads(dtype_text)
    report = dict(time=utc_now(), environment=environment(), source_preservation=preserved, input_hashes=hashes,
                  source_hashes=hash_tree(PROJECT / "src", "*.py"), verification=rows, all_v2_choices_match=all(r["matches_saved_predictions_and_f1"] for r in rows),
                  dtype_counts={v: list(dtypes.values()).count(v) for v in sorted(set(dtypes.values()))},
                  dtype_hash_if_int32_normalized=hashlib.sha256(dtype_text.replace('int32','int64').encode()).hexdigest(),
                  original_dtype_hash=protocol["input_hashes"]["feature_dtypes.json"], test_read=False,
                  limitation="Original compressed X and full historical output ZIPs are missing. This verifies stored V2 predictions, not equality of every feature value.")
    write_json(PROJECT / "docs/audit/reproduction_check_final.json", report)
    print("All V2 choices match:", report["all_v2_choices_match"])
    if not report["all_v2_choices_match"]:
        raise SystemExit(1)


def source_parity():
    """Distinguish refactor differences from old-artifact/environment differences."""
    nb = read_json(PROJECT / 'notebooks/archive/week05/studentlife-c-i-thi-n-tu-n-5.ipynb')
    files = ast.literal_eval(ast.parse(''.join(nb['cells'][2]['source'])).body[0].value)
    original = {}
    exec(compile(files['common.py'], 'archived_week5_common.py', 'exec'), original)
    X, _, y, _, protocol, _, _ = load_training(PROJECT / 'data/processed/week04/rebuilt_v2', PROJECT / 'configs/protocols/frozen_protocol.json', 'rebuilt')
    choices = read_json(PROJECT / 'configs/protocols/v2_fold_choices.json')
    results = []
    for fold_id in [0, 3]:
        fold = protocol['folds'][fold_id]
        choice = choices[f'xgb_{fold_id}']
        params, scaler = choice['metrics']['params'], choice['scaler']
        for stage, splits in [('inner', fold['inner']), ('outer', [fold])]:
            for index, split in enumerate(splits):
                a, b = np.array(split['train']), np.array(split['validation'])
                data = prepare_full(X, y, a, b, scaler)
                za, zb, names, _ = rank_encoded(data, params['k'])
                old_a, old_b, old_names, _ = original['select'](original['transform'](X, y, a, b, scaler), params['k'])
                old_model = original['fit_model'](original['estimator']('xgb', params), old_a, y[a], params)
                new_model = fit_model(estimator('xgb', params), za, y[a], params)
                matrix_match = bool(np.array_equal(za, old_a) and np.array_equal(zb, old_b) and list(names) == list(old_names))
                prediction_match = bool(np.array_equal(old_model.predict(old_b), new_model.predict(zb)))
                results.append(dict(fold=fold_id, stage=stage, split=index, matrices_and_features_match=matrix_match, predictions_match=prediction_match))
                print('Source parity', fold_id, stage, index, matrix_match, prediction_match, flush=True)
    report = dict(time=utc_now(), checks=results, all_match=all(r['matrices_and_features_match'] and r['predictions_match'] for r in results), test_read=False,
                  interpretation='Original archived Week5 code and migrated code run on identical rebuilt inputs/environment. This does not prove identity to the missing Kaggle X artifact.')
    write_json(PROJECT / 'docs/audit/source_parity_check.json', report)
    if not report['all_match']:
        raise SystemExit(1)


if __name__ == "__main__":
    if '--source-parity' in sys.argv:
        with threadpool_limits(limits=1):
            source_parity()
    elif "--diagnose-order" in sys.argv:
        root = PROJECT / "data/processed/week04/rebuilt_v1"
        text = (root / "feature_dtypes.json").read_text(encoding="utf-8")
        dtypes = json.loads(text)
        print("Survey native:", [p.name for p in sorted((PROJECT / "dataset/survey").glob('*.csv'))])
        print("Survey lexical:", [p.name for p in sorted((PROJECT / "dataset/survey").glob('*.csv'), key=lambda p: p.as_posix())])
        print("dtype counts", {v: list(dtypes.values()).count(v) for v in set(dtypes.values())})
        print("int32 to int64:", hashlib.sha256(text.replace('int32','int64').encode()).hexdigest())
        baseline = {c: v for c, v in dtypes.items() if c.startswith('baseline_')}
        nonbaseline = {c: v for c, v in dtypes.items() if not c.startswith('baseline_')}
        print("baseline groups", list(dict.fromkeys(c.split('__')[0] for c in baseline)))
        print("last columns", list(dtypes)[-12:])
    else:
        with threadpool_limits(limits=1):
            main()
