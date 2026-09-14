"""Grouped splits, model dispatch and portable experiment artifacts."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .dataset import BaseN2ODataset, SequenceDataset
from .evaluation import metrics_for_table, prediction_table, save_diagnostics
from .features import FeatureProcessor
from .preprocessing import DEFAULT_DATASET, load_data
from .rf import N2OPredictorRF
from .rnn import N2OPredictorRNN
from .schema import SCHEMA, SCHEMA_VERSION
from .trainer import RFTrainConfig, RNNTrainConfig, predict_rnn, train_rnn_predictor
from .utils import create_logger, save_json, set_seed

logger = create_logger(__name__)


def split_dataset(base, seed, train_fraction=0.8, group_by='publication'):
    if not 0 < train_fraction < 1:
        raise ValueError('train-split must be between 0 and 1')
    if group_by not in ('publication', 'treatment'):
        raise ValueError('group-by must be publication or treatment')

    def key(seq):
        return str(seq['seq_id'][0]) if group_by == 'publication' else json.dumps(seq['seq_id'][:2])

    groups = sorted({key(s) for s in base.sequences})
    if len(groups) < 3:
        raise ValueError('Need at least three independent groups for train/validation/test')
    # Use the same group assignments for RF and LSTM, and keep every crop phase
    # of a treatment together. For small examples each holdout needs >=1 group.
    holdout = max(1, int(np.ceil(len(groups) * (1 - train_fraction) / 2)))
    if 2 * holdout >= len(groups):
        raise ValueError('Too few groups for the requested train/validation/test fractions')
    train_val, test = train_test_split(groups, test_size=holdout, random_state=seed)
    train, val = train_test_split(train_val, test_size=holdout, random_state=seed)
    partitions, records = {}, []
    for name, subset in (('train', train), ('val', val), ('test', test)):
        partitions[name] = BaseN2ODataset([s for s in base.sequences if key(s) in subset])
        for seq in partitions[name].sequences:
            records.append(
                {
                    'seq_id': seq['seq_id'],
                    'group': key(seq),
                    'partition': name,
                    'phase': seq['phase'],
                    'observation_ids': seq['No. of obs'],
                }
            )
    return partitions, {
        'group_by': group_by,
        'train_fraction': train_fraction,
        'seed': seed,
        'assignments': records,
    }


def _write_tables(tables, destination):
    tables_dir = destination / 'tables'
    tables_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(tables_dir / f'{name}_predictions.csv', index=False)


def train_component(
    model_type,
    partitions,
    destination,
    rnn_config,
    rf_config,
    seed,
    *,
    phase,
    plots=True,
    source_report=None,
):
    destination.mkdir(parents=True, exist_ok=False)
    selected = {name: base.select_phase(phase) for name, base in partitions.items()}
    if not len(selected['train']):
        raise ValueError(f'No {phase} training sequences for {model_type}; inspect the group split')
    set_seed(seed)
    metadata = {
        'schema_version': SCHEMA_VERSION,
        'model_type': model_type,
        'phase': phase,
        'feature_schema': SCHEMA.to_dict(),
        'seed': seed,
        'source_sha256': (source_report or {}).get('source_sha256'),
    }
    history = None
    if model_type == 'rf':
        config = replace(rf_config, random_state=seed)
        model = N2OPredictorRF(**config.to_dict()).fit(selected['train'].flatten_to_dataframe())
        tables = {
            name: prediction_table(base, model.predict(base.flatten_to_dataframe()), model_type)
            for name, base in selected.items()
        }
        model.save(destination / 'model.pkl')
        metadata['config'] = config.to_dict()
        importance = model.get_feature_importances()
        (destination / 'tables').mkdir(exist_ok=True)
        pd.DataFrame(
            {
                'feature': list(importance),
                'importance': list(importance.values()),
                'method': 'RF impurity importance',
            }
        ).to_csv(destination / 'tables/feature_importance.csv', index=False)
    else:
        processor = FeatureProcessor().fit(selected['train'].sequences)
        datasets = {
            name: SequenceDataset(base, processor, model_type=model_type)
            for name, base in selected.items()
        }
        kwargs = processor.model_dimensions(model_type) | rnn_config.model_kwargs()
        model = N2OPredictorRNN(**kwargs)
        trained = train_rnn_predictor(
            model, datasets['train'], datasets['val'], rnn_config, destination
        )
        history = trained['history']
        tables = {
            name: prediction_table(
                selected[name],
                predict_rnn(
                    model, dataset, device=rnn_config.device, batch_size=rnn_config.batch_size
                ),
                model_type,
            )
            for name, dataset in datasets.items()
        }
        with (destination / 'processor.pkl').open('wb') as stream:
            pickle.dump(processor, stream)
        metadata.update(processor.metadata())
        metadata.update(
            {
                'model_kwargs': kwargs,
                'config': rnn_config.to_dict(),
                'best_epoch': trained['best_epoch'],
                'best_val_loss': trained['best_val_loss'],
            }
        )
        save_json(history, destination / 'history.json')
    metrics = {name: metrics_for_table(table) for name, table in tables.items()}
    metrics['n_parameters'] = model.count_parameters()
    save_json(metadata, destination / 'metadata.json')
    save_json(metadata['config'], destination / 'config.json')
    save_json(metrics, destination / 'metrics.json')
    _write_tables(tables, destination)
    if plots:
        save_diagnostics(tables, destination / 'figs', history=history)
    return metrics, tables


def _run_split(job):
    import torch

    torch.set_num_threads(job.get('torch_threads', 1))
    base = BaseN2ODataset(job['sequences'])
    partitions, split = split_dataset(base, job['seed'], job['train_fraction'], job['group_by'])
    destination = Path(job['destination'])
    if destination.exists():
        raise FileExistsError(
            f'Output already exists: {destination}; select a new output directory'
        )
    if job['model_type'] == 'hybrid':
        destination.mkdir(parents=True)
        pieces, component_metrics = {}, {}
        for phase, model_type in (('fallow', 'rf'), ('growing', 'rnn-daily')):
            metric, table = train_component(
                model_type,
                partitions,
                destination / phase,
                job['rnn_config'],
                job['rf_config'],
                job['seed'],
                phase=phase,
                plots=job['plots'],
                source_report=job['report'],
            )
            pieces[phase], component_metrics[phase] = table, metric
        tables = {
            name: pd.concat([pieces[p][name] for p in pieces], ignore_index=True).sort_values(
                'No. of obs'
            )
            for name in partitions
        }
        metrics = {name: metrics_for_table(table) for name, table in tables.items()}
        metrics['by_phase'] = component_metrics
        save_json(
            {
                'schema_version': SCHEMA_VERSION,
                'model_type': 'hybrid',
                'phase': 'all',
                'feature_schema': SCHEMA.to_dict(),
                'components': {'fallow': 'fallow', 'growing': 'growing'},
                'seed': job['seed'],
            },
            destination / 'metadata.json',
        )
        save_json(metrics, destination / 'metrics.json')
        _write_tables(tables, destination)
        if job['plots']:
            save_diagnostics(tables, destination / 'figs')
    else:
        metrics, _ = train_component(
            job['model_type'],
            partitions,
            destination,
            job['rnn_config'],
            job['rf_config'],
            job['seed'],
            phase=job['phase'],
            plots=job['plots'],
            source_report=job['report'],
        )
    save_json(split, destination / 'split.json')
    fingerprint = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
    return {'seed': job['seed'], 'metrics': metrics, 'split_fingerprint': fingerprint}


class ExperimentRunner:
    def __init__(
        self,
        model_type='hybrid',
        output_dir=None,
        device='auto',
        rnn_config=None,
        rf_config=None,
        dataset=DEFAULT_DATASET,
        phase='auto',
        group_by='publication',
        plots=True,
        torch_threads=1,
    ):
        if model_type not in ('hybrid', 'rf', 'rnn-obs', 'rnn-daily'):
            raise ValueError(f'Unsupported model: {model_type}')
        if model_type == 'hybrid' and phase not in ('auto', 'all'):
            raise ValueError('hybrid always includes both phases')
        self.model_type = model_type
        self.output_dir = Path(
            output_dir or f'outputs/exp_{model_type}_{datetime.now():%Y%m%d_%H%M%S_%f}'
        )
        self.rnn_config = rnn_config or RNNTrainConfig(device=device)
        self.rf_config = rf_config or RFTrainConfig()
        self.dataset, self.group_by, self.plots = dataset, group_by, plots
        self.torch_threads = torch_threads
        self.phase = ('fallow' if model_type == 'rf' else 'growing') if phase == 'auto' else phase
        if model_type == 'hybrid':
            self.phase = 'all'

    def run(self, total_splits=1, split_seed=42, split_seeds=None, train_split=0.8, max_workers=1):
        if total_splits < 1 or max_workers < 1:
            raise ValueError('split and worker counts must be positive')
        seeds = (
            list(split_seeds)
            if split_seeds is not None
            else np.random.default_rng(split_seed)
            .choice(1000000, size=total_splits, replace=False)
            .tolist()
        )
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError('Provide at least one seed; seeds must be unique')
        # Check before creating/writing anything, so reruns cannot corrupt an experiment.
        if self.output_dir.exists() and any(self.output_dir.iterdir()):
            raise FileExistsError(f'Output directory is not empty: {self.output_dir}')
        sequences, report = load_data(self.dataset, report_dir=self.output_dir / 'data')
        logger.info(
            f'Usable observations: {report["accepted_rows"]}; rejected rows: {report["rejected_rows"]}; phases: {report["observations_by_phase"]}'
        )
        jobs = [
            dict(
                sequences=sequences,
                report=report,
                seed=int(seed),
                destination=str(self.output_dir / f'split_{seed}'),
                model_type=self.model_type,
                train_fraction=train_split,
                group_by=self.group_by,
                phase=self.phase,
                plots=self.plots,
                rnn_config=self.rnn_config,
                rf_config=self.rf_config,
                torch_threads=self.torch_threads,
            )
            for seed in seeds
        ]
        if max_workers == 1:
            results = [_run_split(job) for job in jobs]
        else:
            # Spawn avoids forking initialized CUDA/PyTorch runtimes.
            import multiprocessing

            with ProcessPoolExecutor(
                max_workers=max_workers, mp_context=multiprocessing.get_context('spawn')
            ) as pool:
                results = list(pool.map(_run_split, jobs))
        aggregate = {}
        for partition in ('train', 'val', 'test'):
            aggregate[partition] = {}
            for metric in ('R2', 'RMSE', 'MAE', 'Bias'):
                values = [
                    r['metrics'][partition][metric]
                    for r in results
                    if r['metrics'][partition][metric] is not None
                ]
                aggregate[partition][metric + '_mean'] = float(np.mean(values)) if values else None
                aggregate[partition][metric + '_std'] = (
                    float(np.std(values, ddof=1)) if len(values) > 1 else (0.0 if values else None)
                )
        # Never choose a split by test performance. Report every split.
        summary = {
            'schema_version': SCHEMA_VERSION,
            'model_type': self.model_type,
            'phase': self.phase,
            'seeds': seeds,
            'n_splits': len(seeds),
            'source': report,
            'feature_schema': SCHEMA.to_dict(),
            'group_by': self.group_by,
            'metrics_summary': aggregate,
            'split_results': results,
        }
        save_json(summary, self.output_dir / 'summary.json')
        return summary
