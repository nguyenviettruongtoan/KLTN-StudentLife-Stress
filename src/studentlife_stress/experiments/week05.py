"""Week5 V2 nested baselines. Candidate order and policies follow study.py."""
import time
import numpy as np
import pandas as pd
import joblib
from studentlife_stress.features.feature_sets import subset_columns
from studentlife_stress.features.preprocessing import transform, feature_map
from studentlife_stress.features.selection import select
from studentlife_stress.models.baselines import estimator, fit_model
from studentlife_stress.metrics.classification import CLASSES, f1, measures, scores_of
from studentlife_stress.utils.io import read_json, write_json, write_csv
from studentlife_stress.utils.hashing import fingerprint
from .baseline_plan import jobs


def run_baselines(run, X, meta, y, groups, protocol, stress, config):
    plan = [j for j in jobs() if j["model"] in config["models"]]
    if config["mode"] == "quick":
        plan = [j for j in plan if j["tag"] in config["jobs"]]
        plan = [dict(j, candidates=j["candidates"][:config["candidate_limit"]]) for j in plan]
    folds = [f for f in protocol if "folds" not in config or f["fold"] in config["folds"]]
    if not plan or not folds:
        raise ValueError("Empty experiment plan")
    write_json(run.out / "experiment_plan.json", plan)
    write_json(run.out / "folds_used.json", folds)
    write_csv(pd.DataFrame([dict(subset=s, raw_feature=c) for s in sorted({j["subset"] for j in plan}) for c in subset_columns(X, s)]), run.out / "candidate_feature_dictionary.csv", index=False)
    for fold in folds:
        j = fold["fold"]
        a, b = np.array(fold["train"]), np.array(fold["validation"])
        cache = {}

        def data(job, aa, bb):
            key = (job["subset"], job["scaler"], tuple(aa), tuple(bb))
            if key not in cache:
                cache[key] = transform(X[subset_columns(X, job["subset"])], y, aa, bb, job["scaler"])
            return cache[key]

        for job in plan:
            tag = f"{job['tag']}__fold{j}"
            if run.completed(tag) is not None:
                print("RESUME", tag, flush=True)
                continue
            folder = run.task_dir(tag)
            print("START", tag, "candidates", len(job["candidates"]), flush=True)
            trials = []
            for t, params in enumerate(job["candidates"]):
                path = folder / f"trial_{t:03d}.json"
                if path.exists():
                    saved = read_json(path)
                    if saved["fingerprint"] != run.fingerprint or saved["payload_hash"] != fingerprint(saved["trial"]):
                        raise ValueError(f"Trial checkpoint changed: {path}")
                    row = saved["trial"]
                else:
                    start = time.perf_counter()
                    values, train_values, counts, weights = [], [], [], []
                    for inner in fold["inner"]:
                        aa, bb = np.array(inner["train"]), np.array(inner["validation"])
                        za, zb, names, _ = select(data(job, aa, bb), params["k"])
                        model = fit_model(estimator(job["model"], params), za, y[aa], params)
                        values.append(f1(y[bb], model.predict(zb)))
                        train_values.append(f1(y[aa], model.predict(za)))
                        counts.append(len(names))
                        weights.append((len(aa) / (3 * np.bincount(y[aa], minlength=3))).tolist() if params["class_weight"] == "balanced" else [1, 1, 1])
                    row = dict(tag=job["tag"], fold=j, trial=t, params=params,
                               inner_f1=np.mean(values), inner_f1_std=np.std(values, ddof=1),
                               inner_train_f1=np.mean(train_values), fold_scores=values,
                               encoded_counts=counts, class_weights_by_inner_fold=weights,
                               seconds=time.perf_counter() - start)
                    write_json(path, dict(fingerprint=run.fingerprint, payload_hash=fingerprint(row), trial=row))
                trials.append(row)
            # Stable order is preserved on ties. Only inner metrics choose configs.
            selections = [("main", max(trials, key=lambda r: r["inner_f1"]))]
            if job["purpose"] in {"expanded_kbest", "scaler_comparison"}:
                for weight in [None, "balanced"]:
                    candidates = [r for r in trials if r["params"]["class_weight"] == weight]
                    if candidates:
                        selections.append(("weight_" + str(weight), max(candidates, key=lambda r: r["inner_f1"])))
                for k in [3, 5, 10, 20, 50, 100]:
                    candidates = [r for r in trials if r["params"]["k"] == k]
                    if candidates:
                        selections.append(("k_" + str(k), max(candidates, key=lambda r: r["inner_f1"])))
            results = []
            for variant, chosen in selections:
                params = chosen["params"]
                za, zb, names, bundle = select(data(job, a, b), params["k"])
                model = fit_model(estimator(job["model"], params), za, y[a], params)
                pred, scores = model.predict(zb), scores_of(model, zb)
                row = dict(tag=job["tag"], variant=variant, model=job["model"], subset=job["subset"], scaler=job["scaler"], fold=j, params=params,
                           **measures(y[b], pred, scores), train_f1=f1(y[a], model.predict(za)), inner_f1=chosen["inner_f1"], n_features=len(names), high_to_low=int(((y[b] == 2) & (pred == 0)).sum()))
                predictions = [dict(row=int(i), uid=str(groups[i]), true=int(y[i]), predicted=int(pred[q]), **{f"score_{c}": scores[q, k] for k, c in enumerate(CLASSES)}) for q, i in enumerate(b)]
                mapping = feature_map(bundle, names)
                if any(v["raw_feature"] == "UNRESOLVED" for v in mapping):
                    raise ValueError("Feature mapping failed")
                results.append(dict(metrics=row, predictions=predictions, features=mapping))
                if variant == "main":
                    joblib.dump(dict(bundle, model=model, feature_names=names, params=params, classes=CLASSES), folder / "outer_model.joblib")
            run.finish(tag, results)
            print("DONE", tag, flush=True)
    # These controls use only train-participant EMA before each sample's anchor.
    sd = stress.copy()
    sd["day"] = pd.to_datetime(sd.day, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    sd = sd.groupby(["uid", "day"]).severity.median()
    controls = []
    for fold in folds:
        a, b = np.array(fold["train"]), np.array(fold["validation"])
        major = int(np.bincount(y[a], minlength=3).argmax())
        for kind in ["dummy", "persistence"]:
            pp = []
            for i in b:
                row = meta.iloc[i]
                dd = sd.loc[row.uid]
                dd = dd[(dd.index >= pd.Timestamp(row.history_start)) & (dd.index < pd.Timestamp(row.anchor))]
                eligible = len(dd) >= 4 and (dd.index.max() - dd.index.min()).days >= 4
                ratio = (dd >= 3).mean() if len(dd) else 0
                pp.append((2 if ratio >= .5 else 0 if ratio <= .2 else 1) if kind == "persistence" and eligible else major)
            pp = np.array(pp)
            scores = np.eye(3)[pp]
            controls.append(dict(metrics=dict(tag=kind, variant="main", model=kind, fold=fold["fold"], **measures(y[b], pp, scores), n_features=0 if kind == "dummy" else 1), predictions=[dict(row=int(i), uid=str(groups[i]), true=int(y[i]), predicted=int(pp[q]), **{f"score_{c}": scores[q, k] for k, c in enumerate(CLASSES)}) for q, i in enumerate(b)], features=[]))
    write_json(run.out / "controls.json", controls)
    from .baseline_artifacts import build
    build(run.out)
