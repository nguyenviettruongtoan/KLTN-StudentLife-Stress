"""Original TOA comparisons on Compact58 and the frozen Week5 V2 bridge."""
import time
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from studentlife_stress.features.feature_sets import COMPACT
from studentlife_stress.features.grouped import prepare_compact, prepare_full, columns, rankmask, rank_encoded
from studentlife_stress.models import compact, baselines
from studentlife_stress.metrics.classification import CLASSES, f1, scores_of, toa_metrics
from studentlife_stress.optimization.toa import optimize, decode
from studentlife_stress.optimization.controls import matched_random
from studentlife_stress.utils.io import write_json, write_csv
from .fitness import Fitness, FullFitness


def prepare_nested(X, y, fold, prepare):
    """Tag provenance so the fitness rejects accidentally supplied outer data."""
    inner = [dict(prepare(X, y, z["train"], z["validation"]), scope="inner", train_rows=z["train"], validation_rows=z["validation"]) for z in fold["inner"]]
    outer = dict(prepare(X, y, fold["train"], fold["validation"]), scope="outer", train_rows=fold["train"], validation_rows=fold["validation"])
    return inner, outer


def run_toa(run, X, meta, y, protocol, choices, config):
    folds = [f for f in protocol if "folds" not in config or f["fold"] in config["folds"]]
    if not folds:
        raise ValueError("Empty folds")
    all_rows = []
    for branch in config["branches"]:
        if branch not in {"compact", "v2_bridge"}:
            raise ValueError(f"Unknown branch: {branch}")
        branch_rows = []
        for fold in folds:
            prepared = {}
            for kind in config["models"]:
                name = "svm" if branch == "compact" and kind == "svm_rbf" else kind
                choice = choices[f"{kind}_{fold['fold']}"]
                scaler = "standard" if branch == "compact" else choice["scaler"]
                params = compact.PARAMS[name] if branch == "compact" else choice["metrics"]["params"]
                raw_names = COMPACT if branch == "compact" else X.columns.tolist()
                dimension = len(raw_names)
                if scaler not in prepared:
                    prepare = prepare_compact if branch == "compact" else lambda x, yy, a, b: prepare_full(x, yy, a, b, scaler)
                    prepared[scaler] = prepare_nested(X, y, fold, prepare)
                inner, outer = prepared[scaler]

                def fit_model(a, yy):
                    return compact.fit(compact.model(name), name, a, yy) if branch == "compact" else baselines.fit_model(baselines.estimator(name, params), a, yy, params)

                fixed = ["all58", "stress_only", "rank_kbest"] if branch == "compact" else ["v2_kbest", "all_raw"]
                tasks = [(m, 0) for m in fixed] + [(m, s) for s in config["search_seeds"] for m in ["toa", "random", "random_matched_k"]]
                toa_results = {}
                for method, seed in tasks:
                    tag = f"{branch}_{name}_{method}_seed{seed}_fold{fold['fold']}"
                    saved = run.completed(tag)
                    if saved is not None:
                        branch_rows.append(saved)
                        if method == "toa":
                            toa_results[seed] = saved
                        print("RESUME", tag, flush=True)
                        continue
                    print("START", tag, flush=True)
                    folder = run.task_dir(tag)
                    start = time.monotonic()
                    fitness = Fitness(inner, name) if branch == "compact" else FullFitness(inner, name, params)
                    trace, mask, encoded_ids = [], None, None
                    if method == "v2_kbest":
                        values = []
                        for data in inner:
                            a, b, _, _ = rank_encoded(data, params["k"])
                            model = fit_model(a, data["ya"])
                            values.append(f1(data["yb"], model.predict(b)))
                        za, zb, encoded, encoded_ids = rank_encoded(outer, params["k"])
                        selected_raw = sorted({outer["mapping"][i]["raw_feature"] for i in encoded_ids})
                        record = dict(f1=np.mean(values), fold_f1=values, loss=None)
                        fitness.fits = len(inner)
                    elif method in {"all58", "all_raw"}:
                        mask = np.ones(dimension, bool)
                        record = fitness.record(mask)
                    elif method == "stress_only":
                        mask = np.array([c.startswith("ema_stress__") for c in raw_names])
                        record = fitness.record(mask)
                    elif method == "rank_kbest":
                        grid = [dict(k=k, **fitness.score([rankmask(d, k) for d in inner], f"rank{k}")) for k in [5, 10, 15, 20, 30, 40, 58]]
                        record = min(grid, key=lambda r: (r["loss"], r["k"]))
                        mask = rankmask(outer, record["k"])
                        write_csv(pd.DataFrame(grid), folder / "rank_grid.csv", index=False)
                    else:
                        budget = config["budget"] if method == "toa" else toa_results[seed]["search_requests"]
                        if method == "random_matched_k":
                            position, loss, trace = matched_random(fitness, dimension, toa_results[seed]["selected_raw"], seed, budget)
                        else:
                            position, loss, trace = optimize(fitness, dimension, seed, config["population"], config["iterations"], budget, method)
                        mask = decode(position)
                        record = fitness.record(mask)
                        if not np.isclose(record["loss"], loss, atol=1e-10):
                            raise ValueError("Search fitness and chosen mask disagree")
                        write_csv(pd.DataFrame(trace), folder / "search_trace.csv", index=False)
                    if mask is not None:
                        if not mask.any():
                            raise ValueError("No nonempty mask found; outer evaluation refused")
                        za, zb, encoded = columns(outer, mask)
                        selected_raw = [c for c, selected in zip(raw_names, mask) if selected]
                    model = fit_model(za, outer["ya"])
                    predictions, scores = model.predict(zb), scores_of(model, zb)
                    measures = toa_metrics(outer["yb"], predictions, scores)
                    if method == "v2_kbest" and config.get("verify_v2", True):
                        expected = choice["metrics"]
                        old = {v["row"]: v for v in choice["predictions"]}
                        if not (np.isclose(measures["macro_f1"], expected["macro_f1"], atol=1e-10)
                                and np.isclose(record["f1"], expected["inner_f1"], atol=1e-10)
                                and all(int(predictions[j]) == old[i]["predicted"] for j, i in enumerate(fold["validation"]))):
                            raise ValueError("V2 reproduction differs. Stop; do not change masks, folds, parameters or reference scores.")
                    row = dict(tag=tag, branch=branch, fold=fold["fold"], model=name, method=method, seed=seed,
                               selected_raw=len(selected_raw), effective_encoded=len(encoded), fallback_zero_column=not bool(encoded),
                               inner_f1=record["f1"], inner_loss=record["loss"], inner_fold_f1=record["fold_f1"],
                               search_requests=len(trace), fitness_requests_including_final_lookup=fitness.requests,
                               inner_model_fits=fitness.fits, outer_model_fits=1, cache_hits=fitness.hits,
                               seconds=time.monotonic() - start, **measures)
                    write_json(folder / "selected_features.json", dict(raw=selected_raw, encoded=encoded, params=params, scaler=scaler,
                               mask=None if mask is None else mask.astype(int).tolist(), selection_unit="encoded_columns" if mask is None else "raw_groups"))
                    pred = meta.iloc[fold["validation"]][["uid", "anchor", "label"]].copy()
                    pred["row"] = fold["validation"]
                    pred["y_true"], pred["y_pred"] = outer["yb"], predictions
                    for k in range(3):
                        pred[f"score_{k}"] = scores[:, k]
                    write_csv(pred, folder / "outer_predictions.csv", index=False)
                    write_csv(pd.DataFrame(confusion_matrix(outer["yb"], predictions, labels=[0, 1, 2]), index=CLASSES, columns=CLASSES), folder / "confusion_matrix.csv")
                    run.finish(tag, row)
                    if method == "toa":
                        toa_results[seed] = row
                    branch_rows.append(row)
                    print("DONE", tag, flush=True)
        branch_out = run.out / branch
        write_csv(pd.DataFrame(branch_rows), branch_out / "results.csv", index=False)
        from .plots import render
        render(branch_out, run.out / "checkpoints")
        all_rows.extend(branch_rows)
    write_csv(pd.DataFrame(all_rows), run.out / "results.csv", index=False)
    write_json(run.out / "completion.json", dict(complete=True, task_count=len(all_rows), test_read=False,
               result_role="debug_only" if config["mode"] == "quick" else "development_outer_cv"))
