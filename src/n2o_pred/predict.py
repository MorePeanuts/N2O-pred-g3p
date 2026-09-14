"""Load self-contained models and predict new data without recreating train splits."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .dataset import BaseN2ODataset, SequenceDataset
from .evaluation import metrics_for_table, prediction_table
from .preprocessing import load_data
from .rf import N2OPredictorRF
from .rnn import N2OPredictorRNN
from .schema import SCHEMA, SCHEMA_VERSION
from .trainer import predict_rnn
from .utils import load_json, save_json


class N2OPredictor:
    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        metadata_path = self.model_dir / 'metadata.json'
        if not metadata_path.exists():
            raise ValueError(
                'This checkpoint has no versioned feature metadata. Retrain on the new CSV; '
                'legacy CEC/TN checkpoints cannot consume C/N and rotation crop.'
            )
        self.metadata = load_json(metadata_path)
        if (
            self.metadata.get('schema_version') != SCHEMA_VERSION
            or self.metadata['feature_schema'] != SCHEMA.to_dict()
        ):
            raise ValueError('Model feature schema does not match this code version')
        self.model_type = self.metadata['model_type']
        self.phase = self.metadata['phase']
        if self.model_type == 'hybrid':
            self.components = {
                phase: N2OPredictor(self.model_dir / path)
                for phase, path in self.metadata['components'].items()
            }
        elif self.model_type == 'rf':
            self.model = N2OPredictorRF.load(self.model_dir / 'model.pkl')
        else:
            with (self.model_dir / 'processor.pkl').open('rb') as stream:
                self.processor = pickle.load(stream)
            if self.processor.metadata() != {
                k: self.metadata[k] for k in ('feature_schema', 'vocabularies')
            }:
                raise ValueError('Checkpoint processor does not match its metadata')
            self.model = N2OPredictorRNN(**self.metadata['model_kwargs'])
            checkpoint = torch.load(
                self.model_dir / 'best_model.pt', map_location='cpu', weights_only=True
            )
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()

    def predict(self, data, device='auto', batch_size=64):
        if self.model_type == 'hybrid':
            tables = [
                predictor.predict(data, device, batch_size)['table']
                for predictor in self.components.values()
            ]
            table = (
                pd.concat(tables, ignore_index=True)
                .sort_values('No. of obs')
                .reset_index(drop=True)
            )
        else:
            selected = data.select_phase(self.phase)
            if self.model_type == 'rf':
                predictions = self.model.predict(selected.flatten_to_dataframe())
            else:
                dataset = SequenceDataset(selected, self.processor, model_type=self.model_type)
                predictions = predict_rnn(self.model, dataset, device=device, batch_size=batch_size)
            table = prediction_table(selected, predictions, self.model_type)
        return {
            'table': table,
            'predictions': table.predicted.to_numpy(),
            'targets': table.actual.to_numpy(),
            'metrics': metrics_for_table(table),
        }


def predict_with_model(
    model_dir, data_path, output_path=None, device='auto', batch_size=64, **kwargs
):
    output_path = Path(output_path or 'predictions.csv')
    if output_path.suffix.lower() != '.csv':
        output_path = output_path / 'predictions.csv'
    predictor = N2OPredictor(model_dir)
    base, report = load_data(
        data_path,
        require_targets=False,
        report_dir=output_path.parent / (output_path.stem + '_report'),
    )
    result = predictor.predict(BaseN2ODataset(base), device, batch_size)
    result['table'].to_csv(output_path, index=False)
    save_json(
        {
            'metrics': result['metrics'],
            'predicted_rows': len(result['table']),
            'excluded_other_phase_rows': report['accepted_rows'] - len(result['table']),
        },
        output_path.with_suffix('.metrics.json'),
    )
    return result


def predict_tif_data(model_dir, tif_dir, output_dir, device='auto', batch_size=64, **kwargs):
    from .raster import predict_rasters

    return predict_rasters(model_dir, tif_dir, output_dir, device=device, batch_size=batch_size)
