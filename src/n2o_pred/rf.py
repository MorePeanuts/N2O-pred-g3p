"""Random forest baseline and fallow-phase estimator."""

import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder

from .schema import SCHEMA, TARGET, UNKNOWN


class N2OPredictorRF:
    def __init__(self, **kwargs):
        self.model = RandomForestRegressor(**kwargs)
        self.numeric_names = [*SCHEMA.numeric_static, *SCHEMA.rf_dynamic]
        self.categorical_names = [*SCHEMA.categorical_static, *SCHEMA.categorical_dynamic]
        self.feature_names = self.numeric_names + self.categorical_names

    def fit(self, df):
        categories = [sorted(set(df[n].astype(str)) | {UNKNOWN}) for n in self.categorical_names]
        self.encoder = OneHotEncoder(
            categories=categories, handle_unknown='ignore', sparse_output=False
        )
        self.encoder.fit(df[self.categorical_names].astype(str))
        self.model.fit(self._matrix(df), df[TARGET].to_numpy())
        return self

    def _matrix(self, df):
        return np.column_stack(
            [
                df[self.numeric_names].to_numpy(dtype=float),
                self.encoder.transform(df[self.categorical_names].astype(str)),
            ]
        )

    def predict(self, df):
        return self.model.predict(self._matrix(df)) if len(df) else np.empty(0)

    def get_feature_importances(self):
        raw = self.model.feature_importances_
        result = dict(zip(self.numeric_names, raw[: len(self.numeric_names)], strict=False))
        offset = len(self.numeric_names)
        for name, categories in zip(self.categorical_names, self.encoder.categories_, strict=False):
            result[name] = float(raw[offset : offset + len(categories)].sum())
            offset += len(categories)
        return result

    def count_parameters(self):
        return sum(t.tree_.node_count for t in self.model.estimators_)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('wb') as stream:
            pickle.dump(self, stream)

    @staticmethod
    def load(path):
        with Path(path).open('rb') as stream:
            return pickle.load(stream)
