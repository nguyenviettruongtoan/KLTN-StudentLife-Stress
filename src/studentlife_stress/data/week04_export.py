"""Migrated from Week4 notebook; original byte-for-byte source is in archive.
Only UTF-8 and deterministic artifact serialization are normalized here.
"""
from studentlife_stress.utils.io import write_csv
from studentlife_stress.features.aggregation import *
from studentlife_stress.features.preprocessing import make_preprocessor

def split_export(samples, baseline, out):
    samples = samples.reset_index(drop=True)
    meta_cols = ['uid', 'anchor', 'history_start', 'label_end', 'label', 'label_observed_days', 'label_span_days', 'label_elevated_ratio']
    meta = samples[meta_cols].copy()
    X = samples.drop(columns=meta_cols)
    if not baseline.empty:
        X = pd.concat([X, baseline.reindex(samples.uid).reset_index(drop=True)], axis=1)
    for c in X:
        if c.startswith('baseline_'):
            X[c] = X[c].map(lambda v: str(v).strip() if pd.notna(v) else np.nan)
    X = X.replace([np.inf, -np.inf], np.nan)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train, test = next(splitter.split(X, groups=meta.uid))
    assert set(meta.uid.iloc[train]).isdisjoint(meta.uid.iloc[test])
    suspect = [c for c in X if c.startswith('bluetooth__signal_median__')]
    write_csv(pd.DataFrame({'feature': suspect, 'reason': 'unverified Bluetooth signal values / units; retained in daily audit only'}), out / 'feature_quarantine.csv', index=False)
    X = X.drop(columns=suspect)
    keep = X.iloc[train].notna().any()
    write_csv(pd.DataFrame({'feature': X.columns, 'kept': keep.values, 'reason': np.where(keep, 'retained', 'all_missing_in_training')}), out / 'feature_retention.csv', index=False)
    X = X.loc[:, keep]
    (out / 'feature_dtypes.json').write_text(json.dumps({c: str(X[c].dtype) for c in X}, indent=2), encoding='utf-8', newline='\n')
    pre = make_preprocessor(X.iloc[train])
    xt = pre.fit_transform(X.iloc[train])
    xe = pre.transform(X.iloc[test])
    names = pre.get_feature_names_out()
    assert np.isfinite(xt).all() and np.isfinite(xe).all()
    for tag, idx, arr in [('train', train, xt), ('test', test, xe)]:
        write_csv(X.iloc[idx].reset_index(drop=True), out / f'X_{tag}_raw.csv.gz', index=False)
        write_csv(pd.DataFrame(arr, columns=names), out / f'X_{tag}_processed.csv.gz', index=False)
        write_csv(meta.iloc[idx].reset_index(drop=True), out / f'metadata_{tag}.csv', index=False)
    joblib.dump(pre, out / 'preprocessor.joblib')
    folds = []
    for a, b in GroupKFold(n_splits=min(5, meta.uid.iloc[train].nunique())).split(X.iloc[train], groups=meta.uid.iloc[train]):
        folds.append({'train': a.tolist(), 'validation': b.tolist()})
    (out / 'inner_group_folds.json').write_text(json.dumps(folds), encoding='utf-8')
    (out / 'feature_sets.json').write_text(json.dumps({'all': X.columns.tolist(), 'without_prior_stress': [c for c in X if not c.startswith(('ema_stress__', 'baseline_perceivedstressscale__'))], 'without_baseline': [c for c in X if not c.startswith('baseline_')], 'without_audio': [c for c in X if not c.startswith('audio__')], 'without_logger_metadata': [c for c in X if not c.startswith(('sms__', 'call_log__', 'calendar__'))]}, indent=2), encoding='utf-8')
    counts = meta.assign(split=np.where(meta.index.isin(train), 'train', 'test')).groupby(['split', 'label']).size().unstack(fill_value=0)
    write_csv(counts, out / 'split_class_counts.csv')
    for tag, idx in [('train', train), ('test', test)]:
        if meta.iloc[idx].label.nunique() < 3:
            WARN.append(f'{tag} has fewer than 3 classes; do not reroll seed to improve test distribution; AUC may be undefined')
    return (X, train, test, xt, names, counts)
