"""Shared sequence representation, daily drivers and tensor collation."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .features import FeatureProcessor
from .preprocessing import DEFAULT_DATASET, load_data
from .schema import SCHEMA, TARGET


class BaseN2ODataset(Dataset):
    def __init__(self, sequences=None, path=DEFAULT_DATASET):
        self.sequences = load_data(path)[0] if sequences is None else list(sequences)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        if isinstance(index, list | np.ndarray):
            return type(self)([self.sequences[int(i)] for i in index])
        return self.sequences[index]

    def select_phase(self, phase):
        return type(self)([s for s in self.sequences if phase == 'all' or s['phase'] == phase])

    def flatten_to_dataframe(self):
        columns = [
            'No. of obs',
            'Publication',
            'control_group',
            'phase_id',
            'phase',
            'sowdur',
            *SCHEMA.numeric_static,
            *SCHEMA.numeric_dynamic,
            *SCHEMA.categorical_static,
            *SCHEMA.categorical_dynamic,
            TARGET,
        ]
        rows = []
        for seq in self.sequences:
            static = dict(zip(SCHEMA.numeric_static, seq['numeric_static'], strict=False))
            static.update(zip(SCHEMA.categorical_static, seq['categorical_static'], strict=False))
            for i, day in enumerate(seq['sowdurs']):
                rows.append(
                    {
                        **static,
                        'No. of obs': seq['No. of obs'][i],
                        'Publication': seq['seq_id'][0],
                        'control_group': seq['seq_id'][1],
                        'phase_id': seq['seq_id'][2],
                        'phase': seq['phase'],
                        'sowdur': day,
                        **dict(
                            zip(SCHEMA.numeric_dynamic, seq['numeric_dynamic'][i], strict=False)
                        ),
                        **dict(
                            zip(
                                SCHEMA.categorical_dynamic,
                                seq['categorical_dynamic'][i],
                                strict=False,
                            )
                        ),
                        TARGET: seq['targets'][i],
                    }
                )
        return pd.DataFrame(rows, columns=columns)

    def flatten_to_dataframe_for_rf(self):
        return self.flatten_to_dataframe()


def daily_drivers(seq):
    """Expand inputs only; labels stay on the original observations, including repeats.

    Temperatures/WFPS interpolate; missing precipitation is assumed zero.
    Fertilizer dates are inferred as observation day minus recorded ferdur, never
    as the date of every observation with a positive previous application amount.
    """
    observed_days = np.asarray(seq['sowdurs'], dtype=int)
    days = np.arange(observed_days.min(), observed_days.max() + 1)
    numeric = np.asarray(seq['numeric_dynamic'], dtype=float)
    categorical = np.asarray(seq['categorical_dynamic'], dtype=object)
    previous = np.searchsorted(observed_days, days, side='right') - 1
    result = numeric[previous].copy()
    cats = categorical[previous].copy()
    names = {name: i for i, name in enumerate(SCHEMA.numeric_dynamic)}
    for name in ('Temp', 'ST', 'WFPS'):
        j = names[name]
        result[:, j] = np.interp(days, observed_days, numeric[:, j])
    result[:, names['Prec']] = 0
    # Reconstruct dated events from the existing management observations. As with
    # interpolation, this is retrospective reconstruction, not a weather forecast.
    events = {}
    for i, day in enumerate(observed_days):
        amount, duration = numeric[i, names['Split N amount']], numeric[i, names['ferdur']]
        if amount > 0 and duration >= 0:
            events[day - duration] = (amount, categorical[i])
    if events:
        event_days = np.array(sorted(events))
        for i, day in enumerate(days):
            j = np.searchsorted(event_days, day, side='right') - 1
            if j >= 0:
                event_day = event_days[j]
                amount, event_cats = events[event_day]
                result[i, names['Split N amount']] = amount
                result[i, names['ferdur']] = day - event_day
                cats[i] = event_cats
    else:
        durations = numeric[previous, names['ferdur']]
        result[:, names['ferdur']] = np.where(
            durations >= 0, durations + days - observed_days[previous], -1
        )
    # Measurements always take precedence over reconstructed driver values.
    positions = observed_days - days[0]
    result[positions] = numeric
    cats[positions] = categorical
    return days, result, cats, positions


class SequenceDataset(Dataset):
    def __init__(self, base_data, processor=None, *, model_type='rnn-daily', fit=False):
        self.base_data = base_data
        self.model_type = model_type
        self.processor = FeatureProcessor().fit(base_data.sequences) if fit else processor
        if self.processor is None:
            raise ValueError('A training-fitted FeatureProcessor is required')
        self.processed_sequences = [self._prepare(s) for s in base_data.sequences]

    def _prepare(self, seq):
        if self.model_type == 'rnn-daily':
            days, numeric, categorical, indices = daily_drivers(seq)
        else:
            days = np.asarray(seq['sowdurs'])
            numeric = np.asarray(seq['numeric_dynamic'])
            categorical = np.asarray(seq['categorical_dynamic'])
            indices = np.arange(len(days))
        selected = [SCHEMA.numeric_dynamic.index(n) for n in SCHEMA.rnn_dynamic]
        dynamic = self.processor.numeric(numeric[:, selected], SCHEMA.rnn_dynamic)
        if self.model_type == 'rnn-obs':
            dynamic = np.column_stack([dynamic, np.r_[0, np.diff(days)]]).astype(np.float32)
        return {
            'static_numeric': self.processor.numeric(
                [seq['numeric_static']], SCHEMA.numeric_static
            )[0],
            'static_categorical': self.processor.categorical(
                [seq['categorical_static']], SCHEMA.categorical_static
            )[0],
            'dynamic_numeric': dynamic,
            'dynamic_categorical': self.processor.categorical(
                categorical, SCHEMA.categorical_dynamic
            ),
            'targets': self.processor.targets(seq['targets']),
            'targets_original': np.asarray(seq['targets'], dtype=np.float64),
            'observation_indices': np.asarray(indices, dtype=np.int64),
            'seq_length': len(days),
            'days': days,
        }

    def __len__(self):
        return len(self.processed_sequences)

    def __getitem__(self, index):
        return self.processed_sequences[index]

    def inverse_transform_targets(self, values):
        return self.processor.inverse_targets(values)


class N2ODatasetForDailyStepRNN(SequenceDataset):
    def __init__(self, base_data, processor=None, *, fit=False):
        super().__init__(base_data, processor, model_type='rnn-daily', fit=fit)


class N2ODatasetForObsStepRNN(SequenceDataset):
    def __init__(self, base_data, processor=None, *, fit=False):
        super().__init__(base_data, processor, model_type='rnn-obs', fit=fit)


def collate_fn(items):
    """Pad driver days and observation labels separately; never train on filler days."""
    lengths = torch.tensor([x['seq_length'] for x in items])
    n_obs = [len(x['targets']) for x in items]
    batch = {
        'seq_lengths': lengths,
        'static_numeric': torch.as_tensor(np.stack([x['static_numeric'] for x in items])),
        'static_categorical': torch.as_tensor(np.stack([x['static_categorical'] for x in items])),
    }
    for name, dtype in (('dynamic_numeric', torch.float32), ('dynamic_categorical', torch.long)):
        out = torch.zeros((len(items), int(lengths.max()), items[0][name].shape[1]), dtype=dtype)
        for i, item in enumerate(items):
            out[i, : item['seq_length']] = torch.as_tensor(item[name])
        batch[name] = out
    for name, dtype in (
        ('targets', torch.float32),
        ('targets_original', torch.float64),
        ('observation_indices', torch.long),
    ):
        out = torch.zeros((len(items), max(n_obs)), dtype=dtype)
        for i, item in enumerate(items):
            out[i, : n_obs[i]] = torch.as_tensor(item[name])
        batch[name] = out
    batch['observation_mask'] = torch.arange(max(n_obs))[None, :] < torch.tensor(n_obs)[:, None]
    batch['label_mask'] = batch['observation_mask'] & torch.isfinite(batch['targets_original'])
    return batch
