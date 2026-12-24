"""Migrated from Week4 notebook; original byte-for-byte source is in archive.
Only UTF-8 and deterministic artifact serialization are normalized here.
"""
from studentlife_stress.utils.io import write_csv
from studentlife_stress.features.aggregation import *
from studentlife_stress.features.windows import make_samples
from studentlife_stress.data.week04_export import split_export
from .figures_week04 import plots

def main(input_path, output_path):
    AUDIT.clear()
    DAILY.clear()
    DICT.clear()
    QUAR.clear()
    WARN.clear()
    COLUMN_AUDIT.clear()
    root = Path(input_path)
    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'figures').mkdir(exist_ok=True)
    if not (root / 'EMA/response').exists():
        raise FileNotFoundError(f'Not StudentLife root: {root}')
    sensing = root / 'sensing'
    if not sensing.exists():
        sensing = root / 'sending'
    if not sensing.exists():
        raise FileNotFoundError('Neither sensing nor sending exists')
    manifest = [{'path': str(p.relative_to(root)), 'bytes': p.stat().st_size} for p in path_order(root.rglob('*')) if p.is_file()]
    write_csv(pd.DataFrame(manifest), out / 'input_manifest.csv', index=False)
    print('EMA cleaning...', flush=True)
    stress = ema_process(root)
    print('Sensor aggregation...', flush=True)
    sensor_folders = {p.name: p for p in sensing.iterdir() if p.is_dir()}
    for alternate in [root / 'sensing', root / 'sending']:
        if alternate.exists():
            for p in alternate.iterdir():
                if p.is_dir() and p.name not in sensor_folders:
                    sensor_folders[p.name] = p
    for folder in path_order(sensor_folders.values()):
        if not folder.is_dir():
            continue
        group = folder.name.lower()
        print(' ', group, flush=True)
        for p in path_order(folder.glob('*.csv')):
            d = read_csv(p)
            uid = uid_of(p)
            if group in ['activity', 'audio']:
                state_features(d, p, group, uid)
            elif group in ['conversation', 'dark', 'phonelock', 'phonecharge']:
                interval_features(d, p, group, uid)
            else:
                point_features(d, p, group, uid)
    if 'audio' not in sensor_folders:
        WARN.append('Audio absent in this execution; run on full Kaggle input for audio results')
    print('Other sources and baseline...', flush=True)
    baseline = other_data(root)
    daily = pd.concat(DAILY, ignore_index=True).groupby(['uid', 'day']).first().reset_index().sort_values(['uid', 'day'])
    write_csv(daily, out / 'daily_features.csv.gz', index=False)
    write_csv(stress, out / 'stress_clean.csv.gz', index=False)
    sens = []
    for h, md, sp in [(3, 2, 1), (7, 3, 3), (7, 4, 4), (7, 5, 4), (14, 7, 7), (14, 10, 9)]:
        s = make_samples(daily, stress, h, md, sp)
        v = s.label.value_counts().to_dict() if len(s) else {}
        sens.append({'protocol': f'{h}d_min{md}_span{sp}', 'horizon': h, 'min_days': md, 'min_span': sp, 'samples': len(s), 'participants': s.uid.nunique() if len(s) else 0, **{k: v.get(k, 0) for k in ['low', 'medium', 'high']}})
    sensitivity = pd.DataFrame(sens)
    write_csv(sensitivity, out / 'window_sensitivity.csv', index=False)
    samples = make_samples(daily, stress)
    retry = []
    for threshold in [0, 5, 30, 60]:
        st = stress.sort_values(['uid', 't']).copy()
        same = st.uid.eq(st.uid.shift()) & st.level_num.eq(st.level_num.shift())
        near = st.t.diff().dt.total_seconds().between(0, threshold)
        keep = ~(same & near) if threshold else np.ones(len(st), dtype=bool)
        ss = make_samples(daily, st.loc[keep])
        matched = samples[['uid', 'anchor', 'label']].merge(ss[['uid', 'anchor', 'label']], on=['uid', 'anchor'], suffixes=('_main', '_alt')) if len(ss) else pd.DataFrame()
        retry.append({'threshold_seconds': threshold, 'responses_removed': int((~keep).sum()), 'samples': len(ss), 'matched_label_changes': int((matched.label_main != matched.label_alt).sum()) if len(matched) else 0, 'note': 'sensitivity only; main retains near repeats'})
    write_csv(pd.DataFrame(retry), out / 'retry_sensitivity.csv', index=False)
    write_csv(samples, out / 'samples_unimputed.csv.gz', index=False)
    if len(samples) < 10 or samples.uid.nunique() < 5:
        raise ValueError('Too few eligible samples: review coverage; do not silently relax labels')
    print('Train-only transformations...', flush=True)
    X, train, test, xt, names, counts = split_export(samples, baseline, out)
    write_csv(stress[stress.uid.isin(samples.uid.iloc[train])], out / 'stress_train_people.csv.gz', index=False)
    write_csv(pd.DataFrame(AUDIT), out / 'file_audit.csv', index=False)
    write_csv(pd.DataFrame(COLUMN_AUDIT), out / 'raw_column_missingness.csv', index=False)
    write_csv(pd.DataFrame(DICT).drop_duplicates(), out / 'feature_dictionary.csv', index=False)
    if QUAR:
        write_csv(pd.concat([q for name, q in QUAR], ignore_index=True), out / 'interval_occupancy_OFFLINE_AUDIT_ONLY.csv.gz', index=False)
    plots(out, stress, daily, samples, sensitivity, X, train, test, xt, names, counts)
    summary = {'pipeline_version': PIPELINE_VERSION, 'null_policy': NULL_POLICY, 'raw_stress_rows': sum((a['raw_rows'] for a in AUDIT if a['source'] == 'ema_stress')), 'clean_stress_responses': len(stress), 'stress_participants': stress.uid.nunique(), 'daily_rows': len(daily), 'daily_features': len(daily.columns) - 2, 'samples': len(samples), 'sample_participants': samples.uid.nunique(), 'train_samples': len(train), 'test_samples': len(test), 'train_participants': samples.uid.iloc[train].nunique(), 'test_participants': samples.uid.iloc[test].nunique(), 'raw_features_kept': X.shape[1], 'encoded_features': len(names), 'timezone': TZ, 'history_days': HISTORY, 'horizon_days': HORIZON, 'min_future_observed_days': MIN_LABEL_DAYS, 'min_future_span_days': MIN_LABEL_SPAN, 'audio_present': 'audio' in sensor_folders, 'warnings': WARN, 'python': platform.python_version(), 'pandas': pd.__version__}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary
