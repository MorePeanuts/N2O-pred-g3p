"""Metrics and plots evaluated against original, measured fluxes."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from .schema import TARGET

LOCATION_COLUMNS = [
    'No. of obs',
    'Publication',
    'control_group',
    'phase_id',
    'phase',
    'sowdur',
    'crop_class',
    'rotation crop',
]


def compute_metrics(y_true, y_pred):
    actual, predicted = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError('Prediction and target shapes differ')
    valid = np.isfinite(actual)
    if not np.isfinite(predicted[valid]).all():
        raise ValueError('Nonfinite predictions at measured observations')
    actual, predicted = actual[valid], predicted[valid]
    if not len(actual):
        return {'n': 0, 'R2': None, 'RMSE': None, 'MAE': None, 'Bias': None}
    error = predicted - actual
    return {
        'n': len(actual),
        'R2': float(r2_score(actual, predicted))
        if len(actual) > 1 and np.var(actual) > 0
        else None,
        'RMSE': float(np.sqrt(np.mean(error**2))),
        'MAE': float(np.mean(np.abs(error))),
        'Bias': float(np.mean(error)),
    }


def prediction_table(base_data, predictions, model_type):
    frame = base_data.flatten_to_dataframe()
    if len(frame) != len(predictions):
        raise ValueError('Prediction count differs from observation count')
    table = frame[LOCATION_COLUMNS].copy()
    table['actual'] = frame[TARGET].to_numpy(dtype=float)
    table['predicted'] = np.asarray(predictions, dtype=float)
    table['error'] = table.predicted - table.actual
    table['abs_error'] = table.error.abs()
    table['model_type'] = model_type
    return table


def metrics_for_table(table):
    return compute_metrics(table.actual.to_numpy(), table.predicted.to_numpy())


def save_diagnostics(tables, output_dir, *, history=None):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    limits = []
    for name in ('train', 'val', 'test'):
        table = tables.get(name)
        if table is None:
            continue
        points = table[np.isfinite(table.actual)]
        if points.empty:
            continue
        ax.scatter(points.actual, points.predicted, s=10, alpha=0.4, label=name)
        limits.extend(
            [
                points.actual.min(),
                points.actual.max(),
                points.predicted.min(),
                points.predicted.max(),
            ]
        )
    if limits:
        ax.plot([min(limits), max(limits)], [min(limits), max(limits)], 'k--')
        ax.legend()
    ax.set(
        xlabel='Observed N2O flux', ylabel='Predicted N2O flux', title='Measured observations only'
    )
    fig.tight_layout()
    fig.savefig(output_dir / 'predictions_vs_actual.png', dpi=150)
    plt.close(fig)
    if history:
        fig, ax = plt.subplots(figsize=(6, 4))
        for name in ('train_loss', 'val_loss'):
            ax.plot([h['epoch'] for h in history], [h[name] for h in history], label=name)
        ax.set(xlabel='Epoch', ylabel='MSE in transformed flux space')
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / 'train_loss_curve.png', dpi=150)
        plt.close(fig)
    test = tables.get('test')
    if test is not None and len(test):
        records = []
        for key, seq in test.groupby(['Publication', 'control_group', 'phase_id']):
            records.append(
                dict(zip(['Publication', 'control_group', 'phase_id'], key, strict=False))
                | metrics_for_table(seq)
            )
        pd.DataFrame(records).to_csv(output_dir.parent / 'tables/sequence_metrics.csv', index=False)
        # Choose longest sequences, not the ones with the highest test R2.
        sizes = test.groupby(['Publication', 'control_group', 'phase_id']).size().nlargest(5)
        for key in sizes.index:
            seq = (
                test.set_index(['Publication', 'control_group', 'phase_id'])
                .loc[[key]]
                .sort_values('sowdur')
            )
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.plot(seq.sowdur, seq.actual, '.-', label='Observed')
            ax.plot(seq.sowdur, seq.predicted, '.-', label='Predicted')
            ax.set(
                xlabel='Recorded sowdur (days)',
                ylabel='N2O flux',
                title='Sequence ' + '_'.join(map(str, key)),
            )
            ax.legend()
            fig.tight_layout()
            fig.savefig(output_dir / ('sequence_' + '_'.join(map(str, key)) + '.png'), dpi=150)
            plt.close(fig)
