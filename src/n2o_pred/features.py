"""Train-only feature transformations and categorical vocabularies."""

import numpy as np
from sklearn.preprocessing import StandardScaler

from .schema import SCHEMA, UNKNOWN


def symlog(value):
    value = np.asarray(value, dtype=float)
    return np.sign(value) * np.log1p(np.abs(value))


def inverse_symlog(value):
    value = np.asarray(value, dtype=float)
    return np.sign(value) * np.expm1(np.abs(value))


class FeatureProcessor:
    def __init__(self, schema=SCHEMA):
        self.schema = schema

    def fit(self, sequences):
        if not sequences:
            raise ValueError('Cannot fit preprocessing on an empty training set')
        self.vocabularies = {}
        for key, names in (
            ('categorical_static', self.schema.categorical_static),
            ('categorical_dynamic', self.schema.categorical_dynamic),
        ):
            values = (
                [s[key] for s in sequences]
                if key.endswith('static')
                else [row for s in sequences for row in s[key]]
            )
            values = np.asarray(values, dtype=str)
            for j, name in enumerate(names):
                labels = [UNKNOWN] + sorted(set(values[:, j]) - {UNKNOWN})
                self.vocabularies[name] = {label: i for i, label in enumerate(labels)}
        self.scalers = {}
        for key, names in (
            ('numeric_static', self.schema.numeric_static),
            ('numeric_dynamic', self.schema.numeric_dynamic),
        ):
            values = (
                [s[key] for s in sequences]
                if key.endswith('static')
                else [row for s in sequences for row in s[key]]
            )
            values = np.asarray(values, dtype=float)
            for j, name in enumerate(names):
                x = self._prepare_numeric(name, values[:, j])
                self.scalers[name] = StandardScaler().fit(x.reshape(-1, 1))
        targets = np.concatenate([s['targets'] for s in sequences])
        if not np.isfinite(targets).all():
            raise ValueError('Training targets must be finite')
        self.target_scaler = StandardScaler().fit(symlog(targets).reshape(-1, 1))
        return self

    def _prepare_numeric(self, name, values):
        x = np.asarray(values, dtype=float)
        if name == 'ferdur':
            x = np.maximum(x, 0)
        if name in self.schema.log_features:
            x = np.log1p(x)
        if not np.isfinite(x).all():
            raise ValueError(f'Nonfinite transformed feature: {name}')
        return x

    def numeric(self, values, names):
        values = np.asarray(values, dtype=float)
        return np.column_stack(
            [
                self.scalers[name]
                .transform(self._prepare_numeric(name, values[:, j]).reshape(-1, 1))
                .ravel()
                for j, name in enumerate(names)
            ]
        ).astype(np.float32)

    def categorical(self, values, names):
        values = np.asarray(values, dtype=str)
        return np.column_stack(
            [
                [self.vocabularies[name].get(value, 0) for value in values[:, j]]
                for j, name in enumerate(names)
            ]
        ).astype(np.int64)

    def targets(self, values):
        values = np.asarray(values, dtype=float)
        valid = np.isfinite(values)
        result = np.zeros(len(values), dtype=np.float32)
        if valid.any():
            result[valid] = self.target_scaler.transform(
                symlog(values[valid]).reshape(-1, 1)
            ).ravel()
        return result

    def inverse_targets(self, values):
        values = np.asarray(values)
        restored = inverse_symlog(
            self.target_scaler.inverse_transform(values.reshape(-1, 1)).ravel()
        )
        if not np.isfinite(restored).all():
            raise FloatingPointError('Nonfinite flux prediction after inverse transformation')
        return restored.reshape(values.shape)

    def model_dimensions(self, model_type):
        return {
            'num_numeric_static': len(self.schema.numeric_static),
            'num_numeric_dynamic': len(self.schema.rnn_dynamic) + (model_type == 'rnn-obs'),
            'categorical_static_cardinalities': [
                len(self.vocabularies[n]) for n in self.schema.categorical_static
            ],
            'categorical_dynamic_cardinalities': [
                len(self.vocabularies[n]) for n in self.schema.categorical_dynamic
            ],
        }

    def metadata(self):
        return {'feature_schema': self.schema.to_dict(), 'vocabularies': self.vocabularies}
