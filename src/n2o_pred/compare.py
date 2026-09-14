"""Compare experiments only when their sources, splits and observations agree."""

from pathlib import Path

import pandas as pd
import numpy as np

from .evaluation import metrics_for_table
from .utils import load_json, save_json


def compare_experiments(model_dirs, output_dir=None):
    paths = [Path(p) for p in model_dirs]
    if len(paths) < 2:
        raise ValueError('At least two experiments are required')
    summaries = [load_json(p / 'summary.json') for p in paths]
    if len({s['source']['source_sha256'] for s in summaries}) != 1:
        raise ValueError('Different input datasets; compare experiments trained on the same source')
    if len({s['phase'] for s in summaries}) != 1:
        raise ValueError('Different phases. Use --phase all for RF/LSTM baseline comparisons')
    seeds = sorted(set.intersection(*(set(s['seeds']) for s in summaries)))
    if not seeds:
        raise ValueError('No shared split seeds')
    output = Path(output_dir or 'outputs/comparison')
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in seeds:
        runs = [next(r for r in s['split_results'] if r['seed'] == seed) for s in summaries]
        if len({r['split_fingerprint'] for r in runs}) != 1:
            raise ValueError(f'Seed {seed}: different train/validation/test group assignments')
        for partition in ('train', 'val', 'test'):
            tables = [
                pd.read_csv(p / f'split_{seed}/tables/{partition}_predictions.csv')
                .set_index('No. of obs')
                .sort_index()
                for p in paths
            ]
            reference = tables[0]
            for table in tables[1:]:
                if not reference.index.equals(table.index) or not np.allclose(
                    reference.actual, table.actual, equal_nan=True
                ):
                    raise ValueError(f'Seed {seed}: {partition} observations/targets differ')
            for path, table in zip(paths, tables, strict=False):
                records.append(
                    {
                        'experiment': str(path),
                        'seed': seed,
                        'partition': partition,
                        **metrics_for_table(table),
                    }
                )
    frame = pd.DataFrame(records)
    frame.to_csv(output / 'comparison.csv', index=False)
    aggregate = frame.groupby(['experiment', 'partition'])[['R2', 'RMSE', 'MAE', 'Bias']].agg(
        ['mean', 'std']
    )
    aggregate.to_csv(output / 'comparison_summary.csv')
    result = {
        'seeds': seeds,
        'experiments': list(map(str, paths)),
        'comparison': str(output / 'comparison.csv'),
    }
    save_json(result, output / 'comparison_summary.json')
    return result
