"""Validate observation tables and split treatment histories into crop phases.

Prepared files contain raw values and schema metadata, never globally fitted
encoders/scalers. Every training split fits its own preprocessing afterwards.
"""

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import GROUP_COLUMNS, SCHEMA, SCHEMA_VERSION, TARGET, UNKNOWN, normalize_crop

DEFAULT_DATASET = Path(__file__).parents[2] / 'datasets/test_dataset.csv'
# Public names retained for callers; the schema is the single source of truth.
NUMERIC_STATIC_FEATURES = list(SCHEMA.numeric_static)
NUMERIC_DYNAMIC_FEATURES = list(SCHEMA.numeric_dynamic)
NUMERIC_DYNAMIC_FEATURES_RNN = list(SCHEMA.rnn_dynamic)
NUMERIC_DYNAMIC_FEATURES_RF = list(SCHEMA.rf_dynamic)
CATEGORICAL_STATIC_FEATURES = list(SCHEMA.categorical_static)
CATEGORICAL_DYNAMIC_FEATURES = list(SCHEMA.categorical_dynamic)
LABELS = [TARGET]


def prepare_dataframe(df, *, require_targets=True):
    """Return raw sequences and an auditable report without modifying input rows."""
    df = df.copy()
    df.columns = df.columns.str.strip()
    if df.columns.duplicated().any():
        raise ValueError('Duplicate column names after stripping whitespace')
    df['_source_row'] = np.arange(len(df)) + 2
    required = [
        *GROUP_COLUMNS,
        'No. of obs',
        'sowdur',
        *SCHEMA.numeric_static,
        *SCHEMA.numeric_dynamic,
        'crop_class',
    ]
    if require_targets:
        required.append(TARGET)
    absent = sorted(set(required) - set(df.columns))
    if absent:
        raise ValueError(f'Missing required columns: {absent}. Expected schema: {SCHEMA.to_dict()}')
    for name in (*SCHEMA.categorical_static, *SCHEMA.categorical_dynamic):
        if name not in df:
            df[name] = UNKNOWN
    if TARGET not in df:
        df[TARGET] = np.nan
    numeric = [
        *GROUP_COLUMNS,
        'No. of obs',
        'sowdur',
        *SCHEMA.numeric_static,
        *SCHEMA.numeric_dynamic,
        TARGET,
    ]
    for name in numeric:
        df[name] = pd.to_numeric(df[name], errors='coerce')
    bad = df[required].isna().any(axis=1)
    bad |= ~np.isfinite(df[[name for name in required if name in numeric]]).all(axis=1)
    reasons = pd.Series('', index=df.index)
    reasons.loc[bad] = 'missing_or_nonfinite_required_value'
    for name in ('No. of obs', *GROUP_COLUMNS, 'sowdur'):
        invalid = df[name].notna() & (df[name] != np.floor(df[name]))
        reasons.loc[invalid] = f'noninteger_{name}'
        bad |= invalid
    invalid = (
        (df['Prec'] < 0)
        | (df['Split N amount'] < 0)
        | (df['Total N amount'] < 0)
        | (df['ferdur'] < -1)
    )
    reasons.loc[invalid] = 'invalid_precipitation_or_fertilizer_value'
    bad |= invalid
    invalid_crop = df['crop_class'].map(normalize_crop).isin([UNKNOWN, 'none']) & ~bad
    reasons.loc[invalid_crop] = 'unknown_current_crop_cannot_route_phase'
    bad |= invalid_crop
    rejected = df.loc[bad].copy()
    rejected['reason'] = reasons.loc[bad]
    df = df.loc[~bad].copy()
    if df.empty:
        raise ValueError('No usable observations: required measurements are missing')
    for name in ('No. of obs', *GROUP_COLUMNS):
        df[name] = df[name].astype(int)
    if df['No. of obs'].duplicated().any():
        raise ValueError('Duplicate No. of obs identifiers; assign unique observation IDs first')
    df['crop_class'] = df['crop_class'].map(normalize_crop)
    df['rotation crop'] = df['rotation crop'].map(lambda x: normalize_crop(x, previous=True))
    for name in SCHEMA.categorical_dynamic:
        df[name] = df[name].fillna(UNKNOWN).astype(str).str.strip().replace('', UNKNOWN)
    sequences, issues = [], []
    # Input order is chronological within a treatment. Do not sort sowdur before
    # detecting a reset: that would mix successive crop seasons together.
    for group_id, group in df.groupby(list(GROUP_COLUMNS), sort=False):
        boundaries = group['crop_class'].ne(group['crop_class'].shift())
        boundaries |= (group['sowdur'].diff() < 0) & group['crop_class'].ne('vegetables')
        phase_ids = boundaries.cumsum()
        for phase_id, phase in group.groupby(phase_ids, sort=False):
            phase = phase.sort_values('sowdur', kind='stable')
            seq_id = [int(x) for x in group_id] + [int(phase_id)]
            for name in SCHEMA.numeric_static:
                if phase[name].nunique() != 1:
                    raise ValueError(
                        f'Sequence {seq_id}: static feature {name} changes within phase'
                    )
            rotations = sorted(set(phase['rotation crop']) - {UNKNOWN})
            rotation = rotations[0] if len(rotations) == 1 else UNKNOWN
            if len(rotations) > 1:
                issues.append(
                    {
                        'seq_id': seq_id,
                        'issue': 'conflicting_rotation_crop',
                        'values': rotations,
                        'action': 'use_unknown',
                        'observation_ids': phase['No. of obs'].tolist(),
                    }
                )
            crop = phase['crop_class'].iloc[0]
            duplicates = int(phase['sowdur'].duplicated().sum())
            if duplicates:
                issues.append(
                    {
                        'seq_id': seq_id,
                        'issue': 'duplicate_observation_days',
                        'count': duplicates,
                        'action': 'retain_all_targets',
                    }
                )
                # Multiple measurements may share a daily prediction, but their
                # drivers must agree. Never arbitrarily retain the last row.
                for day, points in phase.groupby('sowdur'):
                    names = [*SCHEMA.numeric_dynamic, *SCHEMA.categorical_dynamic]
                    if (points[names].nunique(dropna=False) > 1).any():
                        raise ValueError(
                            f'Sequence {seq_id}, day {day}: conflicting same-day drivers'
                        )
            sequences.append(
                {
                    'seq_id': seq_id,
                    'group_id': [int(x) for x in group_id],
                    'phase': 'fallow' if crop == 'fallow' else 'growing',
                    'crop_class': crop,
                    'rotation crop': rotation,
                    'seq_length': len(phase),
                    'No. of obs': phase['No. of obs'].tolist(),
                    'sowdurs': phase['sowdur'].astype(int).tolist(),
                    'numeric_static': phase[list(SCHEMA.numeric_static)].iloc[0].tolist(),
                    'numeric_dynamic': phase[list(SCHEMA.numeric_dynamic)].to_numpy().tolist(),
                    'categorical_static': [crop, rotation],
                    'categorical_dynamic': phase[list(SCHEMA.categorical_dynamic)]
                    .to_numpy()
                    .tolist(),
                    'targets': phase[TARGET].tolist(),
                }
            )
    report = {
        'schema_version': SCHEMA_VERSION,
        'input_rows': len(df) + len(rejected),
        'accepted_rows': len(df),
        'rejected_rows': len(rejected),
        'publications': int(df.Publication.nunique()),
        'treatment_groups': int(df.groupby(list(GROUP_COLUMNS)).ngroups),
        'sequences': len(sequences),
        'observations_by_phase': {
            'fallow': int(df.crop_class.eq('fallow').sum()),
            'growing': int(df.crop_class.ne('fallow').sum()),
        },
        'sequences_by_phase': {
            p: sum(s['phase'] == p for s in sequences) for p in ('growing', 'fallow')
        },
        'unknown_rotation_rows': int(df['rotation crop'].eq(UNKNOWN).sum()),
        'issues': issues,
    }
    return sequences, report, rejected


def load_data(path=DEFAULT_DATASET, *, require_targets=True, report_dir=None):
    path = Path(path)
    if path.suffix.lower() == '.csv':
        sequences, report, rejected = prepare_dataframe(
            pd.read_csv(path, low_memory=False, keep_default_na=True),
            require_targets=require_targets,
        )
    elif path.suffix.lower() == '.pkl':
        with path.open('rb') as stream:
            payload = pickle.load(stream)
        if not isinstance(payload, dict) or payload.get('schema_version') != SCHEMA_VERSION:
            raise ValueError(
                'Legacy prepared dataset. Reprocess the source CSV with n2o-pred data.'
            )
        if payload['feature_schema'] != SCHEMA.to_dict():
            raise ValueError('Prepared dataset feature schema does not match this version')
        sequences, report = payload['sequences'], payload['report']
        rejected = pd.DataFrame()
        if require_targets and any(not np.isfinite(s['targets']).all() for s in sequences):
            raise ValueError('Training requires a measured target for every observation')
    else:
        raise ValueError('Expected a CSV or versioned .pkl dataset')
    report = {
        **report,
        'source': str(path.resolve()),
        'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    if report_dir is not None:
        destination = Path(report_dir)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / 'data_report.json').write_text(
            json.dumps(report, indent=2, ensure_ascii=False)
        )
        if not rejected.empty:
            rejected.to_csv(destination / 'rejected_rows.csv', index=False)
    return sequences, report


def preprocess_data(raw_data_path=None, output_path=None, encoders_path=None):
    if encoders_path is not None:
        raise ValueError(
            'Encoders are now fitted and saved per training split, not during preprocessing'
        )
    raw_data_path = Path(raw_data_path or DEFAULT_DATASET)
    output_path = Path(
        output_path or raw_data_path.with_name(raw_data_path.stem + '_processed.pkl')
    )
    sequences, report = load_data(
        raw_data_path, report_dir=output_path.parent / (output_path.stem + '_report')
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('wb') as stream:
        pickle.dump(
            {
                'schema_version': SCHEMA_VERSION,
                'feature_schema': SCHEMA.to_dict(),
                'sequences': sequences,
                'report': report,
            },
            stream,
        )
    return sequences
