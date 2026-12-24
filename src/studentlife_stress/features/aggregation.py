"""Migrated from Week4 notebook; original byte-for-byte source is in archive.
Only UTF-8 and deterministic artifact serialization are normalized here.
"""
from studentlife_stress.utils.io import write_csv
from studentlife_stress.utils.io import path_order
"""StudentLife week 4: deterministic cleaning, causal features, grouped holdout.
Run: python preprocess_studentlife.py --input DATASET --output OUTPUT
No fitting models or feature selection here. See notebook and README for assumptions.
"""
from pathlib import Path
import argparse, csv, json, re, math, hashlib, warnings, platform
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import joblib
TZ = 'America/New_York'
SEED = 42
PIPELINE_VERSION = 'week4_v2_ema_audit_fix'
NULL_POLICY = 'explicit_answer_keys_only_no_null_recovery'
HISTORY = 7
HORIZON = 7
MIN_LABEL_DAYS = 4
MIN_LABEL_SPAN = 4
MIN_HISTORY_DAYS = 4
STATE_CODES = {'activity': [-1, 0, 1, 2, 3], 'audio': [-1, 0, 1, 2, 3]}
STATE_CAP_SECONDS = 10
GPS_ACCURACY_M = 100
GPS_SPEED_MPS = 55
AUDIT = []
DAILY = []
DICT = []
QUAR = []
WARN = []
COLUMN_AUDIT = []

def slug(s):
    return re.sub('[^a-z0-9]+', '_', str(s).lower()).strip('_')

def uid_of(p):
    m = re.search('u\\d+', p.stem)
    return m.group() if m else None

def read_csv(p):
    with open(p, encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f)
        head = next(reader)
        head = [slug(x) for x in head]
        sample = []
        for _, row in zip(range(100), reader):
            if row:
                sample.append(row)
    width = max([len(head)] + [len(x) for x in sample])
    names = head + [f'extra_{i}' for i in range(width - len(head))]
    chunks = list(pd.read_csv(p, header=None, skiprows=1, names=names, encoding='utf-8-sig', chunksize=250000, low_memory=False, index_col=False))
    d = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=names)
    for c in list(d):
        if c.startswith('extra_'):
            if d[c].notna().any():
                WARN.append(f'{p.name}: nonempty extra field retained for audit; not a predictor')
    for c in d:
        COLUMN_AUDIT.append({'file': str(p), 'column': c, 'rows': len(d), 'missing': int(d[c].isna().sum())})
    return d

def times(s):
    n = pd.to_numeric(s, errors='coerce')
    n = n.where(n.between(100000000.0, 100000000000.0))
    return pd.to_datetime(n, unit='s', utc=True, errors='coerce').dt.tz_convert(TZ)

def put(uid, frame, prefix):
    if frame.empty:
        return
    frame = frame.copy()
    frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
    frame = frame.groupby(level=0).mean(numeric_only=True)
    frame.columns = [prefix + '__' + str(c) for c in frame.columns]
    for c in frame:
        DICT.append({'feature': c, 'source': prefix, 'level': 'daily', 'availability': 'record timestamp; completed intervals use end timestamp'})
    frame['uid'] = uid
    frame['day'] = frame.index
    DAILY.append(frame.reset_index(drop=True))

def audit_base(d, p, group, tcol=None):
    n = len(d)
    exact = int(d.duplicated().sum())
    d = d.drop_duplicates().copy()
    a = {'source': group, 'file': str(p), 'uid': uid_of(p), 'raw_rows': n, 'exact_duplicates': exact, 'after_exact': len(d)}
    if tcol and tcol in d:
        t = times(d[tcol])
        delta = t.dropna().sort_values().drop_duplicates().diff().dt.total_seconds()
        a.update(invalid_time=int(t.isna().sum()), same_timestamp=int(t.dropna().duplicated().sum()), gap_median_s=float(delta.median()), gap_le_5s=int(delta.between(0, 5, inclusive='right').sum()), first=str(t.min()), last=str(t.max()))
    AUDIT.append(a)
    return (d, a)

def clip_intervals(starts, ends):
    pairs = sorted(((a, b) for a, b in zip(starts, ends) if pd.notna(a) and pd.notna(b) and (b > a)))
    merged = []
    for a, b in pairs:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged

def interval_features(d, p, group, uid):
    st = next((c for c in ['start', 'start_timestamp'] if c in d), None)
    en = next((c for c in ['end', 'end_timestamp'] if c in d), None)
    if not st or not en:
        raise ValueError(f'Unknown interval schema {p}')
    d, a = audit_base(d, p, group, st)
    start = times(d[st])
    end = times(d[en])
    valid = start.notna() & end.notna() & (end > start)
    a['invalid_intervals'] = int((~valid).sum())
    a['longer_24h_flag'] = int(((end - start).dt.total_seconds() > 86400).sum())
    start, end = (start[valid], end[valid])
    merged = clip_intervals(start, end)
    a['intervals_after_union'] = len(merged)
    a['overlap_excess_seconds'] = float((end - start).dt.total_seconds().sum() - sum(((b - a).total_seconds() for a, b in merged)))
    if not merged:
        return
    by_end_day = defaultdict(list)
    for aa, bb in zip(start, end):
        by_end_day[bb.normalize()].append((aa, bb))
    causal = []
    for pairs in by_end_day.values():
        causal.extend(clip_intervals([x[0] for x in pairs], [x[1] for x in pairs]))
    f = pd.DataFrame({'end': [b for a, b in causal], 'duration_s': [(b - a).total_seconds() for a, b in causal]})
    f['day'] = f.end.dt.normalize()
    g = f.groupby('day').duration_s
    o = g.agg(completed_count='size', completed_duration_sum_s='sum', completed_duration_mean_s='mean', completed_duration_max_s='max')
    o['long_completed_count'] = f.assign(v=f.duration_s > 86400).groupby('day').v.sum()
    put(uid, o, group)
    occupancy = defaultdict(float)
    for a, b in merged:
        while a < b:
            boundary = a.normalize() + pd.DateOffset(days=1)
            stop = min(b, boundary)
            occupancy[a.normalize()] += (stop - a).total_seconds()
            a = stop
    q = pd.DataFrame({'day': list(occupancy), 'union_occupancy_s': list(occupancy.values())})
    q['uid'] = uid
    q['source'] = group
    QUAR.append(('interval_occupancy', q))

def state_features(d, p, group, uid):
    d, a = audit_base(d, p, group, 'timestamp')
    col = next((c for c in d if 'inference' in c), None)
    if col is None:
        raise ValueError(f'No inference column {p}')
    d['t'] = times(d.timestamp)
    d['state'] = pd.to_numeric(d[col], errors='coerce')
    bad = ~d.state.isin(STATE_CODES[group])
    a['invalid_state'] = int(bad.sum())
    d = d[d.t.notna() & ~bad][['t', 'state']].drop_duplicates()
    conflicts = d.groupby('t').state.nunique()
    conf = conflicts[conflicts > 1].index
    a['conflicting_timestamps'] = len(conf)
    d = d[~d.t.isin(conf)].sort_values('t')
    if d.empty:
        return
    d['day'] = d.t.dt.normalize()
    delta = d.t.diff().dt.total_seconds()
    same = d.day.eq(d.day.shift())
    d['w'] = delta.clip(upper=STATE_CAP_SECONDS).where(same, 0).fillna(0)
    d['prev'] = d.state.shift()
    d['day'] = d.t.dt.normalize()
    o = d.groupby('day').agg(observations=('state', 'size'), observed_seconds=('w', 'sum'))
    for code in STATE_CODES[group]:
        sec = d.w.where(d.prev == code, 0).groupby(d.day).sum()
        o[f'state_{code}_observed_fraction'] = sec / o.observed_seconds.replace(0, np.nan)
    o['gap_over_60s_count'] = (delta > 60).groupby(d.day).sum()
    put(uid, o, group)

def point_features(d, p, group, uid):
    tc = next((c for c in ['timestamp', 'time'] if c in d), None)
    if not tc:
        raise ValueError(f'Unknown point schema {p}')
    d, a = audit_base(d, p, group, tc)
    d['t'] = times(d[tc])
    d = d[d.t.notna()].copy()
    if d.empty:
        return
    d['day'] = d.t.dt.normalize()
    d['night'] = (d.t.dt.hour < 6) | (d.t.dt.hour >= 22)
    if group in ['wifi', 'bluetooth']:
        ident = 'bssid' if group == 'wifi' else 'mac'
        d = d.drop_duplicates(['t', ident])
        g = d.groupby('day')
        o = g.agg(scan_count=('t', 'nunique'), unique_devices=(ident, 'nunique'))
        scans = d.groupby(['day', 't'])[ident].nunique()
        o['devices_per_scan_mean'] = scans.groupby(level=0).mean()
        if 'level' in d:
            o['signal_median'] = pd.to_numeric(d.level, errors='coerce').groupby(d.day).median()
    elif group == 'gps':
        for c in ['latitude', 'longitude', 'accuracy']:
            d[c] = pd.to_numeric(d[c], errors='coerce')
        valid = d.latitude.between(-90, 90) & d.longitude.between(-180, 180) & d.accuracy.between(0, GPS_ACCURACY_M)
        a['gps_rejected_accuracy_coordinate'] = int((~valid).sum())
        d = d[valid].sort_values(['t', 'accuracy']).drop_duplicates('t')
        if d.empty:
            return
        lat = np.radians(d.latitude)
        lon = np.radians(d.longitude)
        dist = 2 * 6371000 * np.arcsin(np.sqrt((np.sin(lat.diff() / 2) ** 2 + np.cos(lat) * np.cos(lat.shift()) * np.sin(lon.diff() / 2) ** 2).clip(0, 1)))
        delta = d.t.diff().dt.total_seconds()
        ok = delta.between(1, 1800) & d.day.eq(d.day.shift()) & (dist / delta <= GPS_SPEED_MPS)
        d['segment_m'] = dist.where(ok)
        a['gps_rejected_segments'] = int((~ok & delta.notna()).sum())
        d['cell'] = d.latitude.round(3).astype(str) + '_' + d.longitude.round(3).astype(str)
        g = d.groupby('day')
        o = g.agg(fixes=('t', 'size'), unique_approx_cells=('cell', 'nunique'), accuracy_median=('accuracy', 'median'))
        o['observed_path_m'] = g.segment_m.sum(min_count=1)
        o['latitude_sd'] = g.latitude.std()
        o['longitude_sd'] = g.longitude.std()
    elif group == 'wifi_location':
        d = d.drop_duplicates(['t', 'location'])
        g = d.groupby('day')
        o = g.agg(observations=('t', 'nunique'), unique_locations=('location', 'nunique'))
    elif group == 'app_usage':
        col = 'running_tasks_topactivity_mpackage'
        if col not in d:
            WARN.append(f'{p}: missing top package')
            return
        d = d.drop_duplicates(['t', col])
        g = d.groupby('day')
        o = g.agg(snapshots=('t', 'nunique'), unique_packages=(col, 'nunique'))
        o['packages_per_snapshot_mean'] = d.groupby(['day', 't'])[col].nunique().groupby(level=0).mean()
        cnt = d.groupby(['day', col]).size()
        prob = cnt / cnt.groupby(level=0).transform('sum')
        o['package_entropy'] = (-prob * np.log(prob)).groupby(level=0).sum()
    elif group in ['call_log', 'sms']:
        g = d.groupby('day')
        o = g.agg(logger_observations=('t', 'nunique'))
        payload = [c for c in d if c.startswith(('messages_', 'calls_', 'calllog_'))]
        if payload:
            o['payload_rows'] = d[payload].notna().any(axis=1).groupby(d.day).sum()
        a['interpretation'] = 'logger snapshots; no inferred event count'
    elif group == 'calendar':
        g = d.groupby('day')
        o = g.agg(logged_calendar_records=('t', 'size'))
    else:
        return
    o['night_observation_fraction'] = d.drop_duplicates('t').groupby('day').night.mean()
    put(uid, o, group)

def ema_process(root):
    defs = json.loads((root / 'EMA/EMA_definition.json').read_text(encoding='utf-8'))
    defs = {x['name']: x.get('questions', []) for x in defs}
    stress = []
    defs['Administration response'] = defs["Administration's response"]
    defs['PAM'] = [{'question_id': 'picture_idx', 'options': '', 'question_text': 'PAM picture category; nominal 1..16, no assumed ordinal score'}]
    for folder in path_order((root / 'EMA/response').iterdir()):
        if not folder.is_dir():
            continue
        name = folder.name
        prefix = 'ema_' + slug(name)
        known_codebook = name in defs
        if not known_codebook:
            WARN.append(f'EMA {name}: no verified codebook; answers excluded from features, raw rows audited. QR_Code is not Campbell jokes.')
        for p in path_order(folder.glob('*.json')):
            records = json.loads(p.read_text(encoding='utf-8'))
            uid = uid_of(p)
            d = pd.DataFrame(records)
            if d.empty:
                continue
            for c in d:
                COLUMN_AUDIT.append({'file': str(p), 'column': c, 'rows': len(d), 'missing': int(d[c].isna().sum())})
            if 'resp_time' not in d:
                WARN.append(f'{p}: no resp_time')
                continue
            keys = pd.Series([json.dumps(x, sort_keys=True) for x in records])
            dup = keys.duplicated()
            d = d.loc[~dup].copy()
            d['t'] = times(d.resp_time)
            a = {'source': prefix, 'uid': uid, 'file': str(p), 'raw_rows': len(records), 'exact_duplicates': int(dup.sum()), 'invalid_time': int(d.t.isna().sum())}
            AUDIT.append(a)
            d = d[d.t.notna()].sort_values('t')
            d['day'] = d.t.dt.normalize()
            answer_cols = [q['question_id'] for q in defs.get(name, []) if q['question_id'] not in ['location', 'null'] and q['question_id'] in d]
            a['raw_null_only_answer_rows'] = sum(('null' in r and (not set(r) - {'null', 'resp_time', 'location'}) for r in records))
            a['codebook_resolved'] = known_codebook
            a['unmapped_codebook_rows'] = 0 if known_codebook else len(d)
            a['empty_answer_rows'] = (int(d[answer_cols].isna().all(axis=1).sum()) if answer_cols else len(d)) if known_codebook else np.nan
            a['null_only_answer_rows'] = int(d.drop(columns=['t', 'day', 'resp_time', 'location'], errors='ignore').drop(columns='null', errors='ignore').isna().all(axis=1).sum()) if 'null' in d else 0
            if answer_cols:
                eq = d[answer_cols].fillna('__NA__').eq(d[answer_cols].fillna('__NA__').shift()).all(axis=1)
                a['same_answer_within_60s_suspected'] = int((eq & d.t.diff().dt.total_seconds().between(0, 60)).sum())
            if name == 'Stress':
                d['level_num'] = pd.to_numeric(d.get('level', pd.Series(index=d.index, dtype=float)), errors='coerce')
                valid = d.level_num.isin([1, 2, 3, 4, 5])
                a['missing_or_invalid_level'] = int((~valid).sum())
                v = d[valid].copy()
                conf = v.groupby('t').level_num.nunique()
                bad = conf[conf > 1].index
                a['conflicting_label_timestamps'] = len(bad)
                v = v[~v.t.isin(bad)]
                a['label_key_duplicates'] = int(v.duplicated(['t', 'level_num']).sum())
                v = v.drop_duplicates(['t', 'level_num'])
                v['severity'] = v.level_num.map({5: 0, 4: 1, 1: 2, 2: 3, 3: 4})
                v['uid'] = uid
                stress.append(v[['uid', 't', 'day', 'level_num', 'severity']])
                o = v.groupby('day').severity.agg(severity_median='median', severity_max='max', responses='size')
                put(uid, o, prefix)
                continue
            cols = {}
            for q in defs.get(name, []):
                c = q['question_id']
                if c in ['null', 'location'] or c not in d:
                    continue
                options = q.get('options', '')
                codes = re.findall('\\[(\\d+)\\]', options)
                vals = pd.to_numeric(d[c], errors='coerce')
                if codes:
                    allowed = list(dict.fromkeys(map(int, codes)))
                elif name == 'Behavior':
                    allowed = list(range(1, 6))
                elif name == 'PAM' or c == 'picture_idx':
                    allowed = list(range(1, 17))
                elif '(Yes)' in options:
                    allowed = [1, 2]
                else:
                    continue
                invalid = vals.notna() & ~vals.isin(allowed)
                a[c + '_invalid'] = int(invalid.sum())
                vals = vals.where(vals.isin(allowed))
                for k in allowed:
                    cols[f'{slug(c)}_code_{k}_fraction'] = vals.eq(k).astype(float).where(vals.notna()).groupby(d.day).mean()
                if name == 'Sleep' and c == 'hour':
                    hrs = vals.map({k: 2.5 + 0.5 * k for k in range(2, 20)})
                    cols['hours_known_mean'] = hrs.groupby(d.day).mean()
                    cols['hours_lt3_fraction'] = vals.eq(1).astype(float).where(vals.notna()).groupby(d.day).mean()
                DICT.append({'feature': prefix + '__' + slug(c), 'source': name, 'question': q.get('question_text', ''), 'options': options, 'level': 'raw question', 'availability': 'response time (not backdated to yesterday)'})
            if cols:
                put(uid, pd.DataFrame(cols), prefix)
    return pd.concat(stress, ignore_index=True)

def other_data(root):
    for folder in ['app_usage', 'sms', 'call_log', 'calendar']:
        for p in path_order((root / folder).glob('*.csv')):
            point_features(read_csv(p), p, folder, uid_of(p))
    for p in path_order((root / 'dinning').glob('*.txt')):
        d = pd.read_csv(p, header=None, names=['t', 'venue', 'meal'])
        n = len(d)
        d = d.drop_duplicates()
        t = pd.to_datetime(d.t, errors='coerce').dt.tz_localize(TZ, ambiguous='NaT', nonexistent='NaT')
        d['day'] = t.dt.normalize()
        d = d[d.day.notna()]
        o = d.groupby('day').agg(logged_meals=('meal', 'size'), unique_venues=('venue', 'nunique'))
        AUDIT.append({'source': 'dinning', 'file': str(p), 'uid': uid_of(p), 'raw_rows': n, 'exact_duplicates': n - len(d)})
        put(uid_of(p), o, 'dinning')
    p = root / 'education/deadlines.csv'
    if p.exists():
        d = pd.read_csv(p)
        d.columns = d.columns.str.strip()
        for c in d:
            COLUMN_AUDIT.append({'file': str(p), 'column': c, 'rows': len(d), 'missing': int(d[c].isna().sum())})
        AUDIT.append({'source': 'education_deadlines', 'file': str(p), 'raw_rows': len(d), 'exact_duplicates': int(d.duplicated().sum())})
        for _, r in d.iterrows():
            vals = r.drop('uid')
            o = pd.DataFrame({'deadlines_count': pd.to_numeric(vals, errors='coerce').values}, index=pd.to_datetime(vals.index))
            put(r.uid, o, 'education')
    baseline = []
    for p in path_order((root / 'survey').glob('*.csv')):
        d = pd.read_csv(p)
        d.columns = d.columns.str.strip()
        d = d[d.type.astype(str).str.lower().eq('pre')].copy()
        if d.uid.duplicated().any():
            raise ValueError(f'Duplicate baseline survey uid {p}')
        rename = {c: 'baseline_' + slug(p.stem) + f'__q{i:02d}' for i, c in enumerate(d.columns) if c not in ['uid', 'type']}
        for c, new in rename.items():
            DICT.append({'feature': new, 'source': p.name, 'question': c, 'level': 'baseline', 'availability': 'pre-study only; post excluded'})
        d = d.drop(columns='type').rename(columns=rename).set_index('uid')
        baseline.append(d)
    classfile = root / 'education/class.csv'
    infofile = root / 'education/class_info.json'
    if classfile.exists() and infofile.exists():
        info = json.loads(infofile.read_text(encoding='utf-8'))
        rows = []
        for r in csv.reader(classfile.open()):
            if not r:
                continue
            courses = [x.strip() for x in r[1:] if x.strip()]
            mins = 0
            periods = 0
            for course in courses:
                for period in info.get(course, {}).get('periods', []):
                    aa = pd.to_datetime(period['start'], format='%H:%M')
                    bb = pd.to_datetime(period['end'], format='%H:%M')
                    mins += max(0, (bb - aa).total_seconds() / 60)
                    periods += 1
            rows.append({'uid': r[0].strip(), 'courses_count': len(courses) if courses else np.nan, 'scheduled_weekly_minutes': mins if periods else np.nan, 'scheduled_weekly_periods': periods if periods else np.nan})
        baseline.append(pd.DataFrame(rows).set_index('uid'))
    return pd.concat(baseline, axis=1) if baseline else pd.DataFrame()
