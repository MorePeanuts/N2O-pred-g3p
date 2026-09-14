"""Behavioral regression tests for rotation features and the end-to-end workflow."""

import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from n2o_pred.dataset import BaseN2ODataset, SequenceDataset, collate_fn, daily_drivers
from n2o_pred.evaluation import compute_metrics
from n2o_pred.experiment import ExperimentRunner, split_dataset
from n2o_pred.features import FeatureProcessor
from n2o_pred.predict import N2OPredictor, predict_with_model
from n2o_pred.preprocessing import load_data, prepare_dataframe, preprocess_data
from n2o_pred.rnn import N2OPredictorRNN
from n2o_pred.schema import SCHEMA, normalize_crop
from n2o_pred.trainer import RFTrainConfig, RNNTrainConfig, observed_predictions


def observations():
    rows = []
    for pub in range(1, 9):
        for control in (1, 2):
            for crop, previous, start in [
                ('wheat', 'Maize', 0),
                ('fallow', 'Wheat', 6),
                ('maize', 'Winter wheat', 10),
            ]:
                for offset in (0, 2, 4):
                    rows.append(
                        {
                            'No. of obs': len(rows) + 1,
                            'Publication': pub,
                            'control_group': control,
                            'sowdur': start + offset,
                            'crop_class': crop,
                            'rotation crop': previous,
                            'Clay': 20 + pub,
                            'BD': 1.3,
                            'pH': 7.0,
                            'SOC': 15.0,
                            'C/N': 10.0,
                            'Temp': 15 + offset,
                            'Prec': float(offset),
                            'ST': 16 + offset,
                            'WFPS': 50 + offset,
                            'Split N amount': 50.0,
                            'ferdur': 5 + start + offset,
                            'Total N amount': 100.0,
                            'fertilization_class': 'U',
                            'appl_class': 'surface',
                            'Daily fluxes': float(pub + offset - 2),
                        }
                    )
    return pd.DataFrame(rows)


class DataTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.frame = observations()
        self.sequences, _, _ = prepare_dataframe(self.frame)

    def test_rotation_aliases_and_unknown(self):
        for value, expected in [
            ('Winter wheat', 'wheat'),
            ('Summer maize', 'maize'),
            ('Lettuce', 'vegetables'),
            ('Vegetable', 'vegetables'),
            (None, 'unknown'),
            ('none', 'none'),
            ('Maize/Soybean rotation; exact previous crop not reported', 'unknown'),
        ]:
            self.assertEqual(normalize_crop(value, previous=True), expected)

    def test_phase_boundaries_preserve_rows_and_do_not_split_vegetables(self):
        base = BaseN2ODataset(self.sequences)
        self.assertEqual(len(self.sequences), 8 * 2 * 3)
        self.assertEqual(len(base.flatten_to_dataframe()), len(self.frame))
        self.assertEqual(self.sequences[0]['categorical_static'], ['wheat', 'maize'])
        veg = self.frame.iloc[:6].copy()
        veg.crop_class = ['lettuce'] * 3 + ['cabbage'] * 3
        veg['rotation crop'] = 'vegetables'
        self.assertEqual(len(prepare_dataframe(veg)[0]), 1)

    def test_repeated_crop_after_fallow_stays_separate(self):
        frame = self.frame.iloc[:9].copy()
        frame.loc[frame.crop_class == 'maize', 'crop_class'] = 'wheat'
        seqs = prepare_dataframe(frame)[0]
        self.assertEqual([s['crop_class'] for s in seqs], ['wheat', 'fallow', 'wheat'])

    def test_time_reset_identifies_new_season(self):
        frame = self.frame.iloc[:6].copy()
        frame.crop_class = 'wheat'
        frame['rotation crop'] = 'maize'
        frame.sowdur = [0, 2, 4, 0, 2, 4]
        self.assertEqual(len(prepare_dataframe(frame)[0]), 2)

    def test_incomplete_rows_reported_and_input_untouched(self):
        frame = pd.concat(
            [self.frame, pd.DataFrame([{'rotation crop': 'wheat'}])], ignore_index=True
        )
        original = frame.copy(deep=True)
        seq, report, rejected = prepare_dataframe(frame)
        self.assertEqual(report['rejected_rows'], 1)
        self.assertEqual(report['accepted_rows'], len(self.frame))
        self.assertEqual(rejected.iloc[0]['reason'], 'missing_or_nonfinite_required_value')
        pd.testing.assert_frame_equal(frame, original)

    def test_conflicting_rotation_is_unknown_not_majority_guess(self):
        frame = self.frame.iloc[:3].copy()
        frame['rotation crop'] = ['rice', 'maize', 'maize']
        seqs, report, _ = prepare_dataframe(frame)
        self.assertEqual(seqs[0]['categorical_static'][1], 'unknown')
        self.assertEqual(report['issues'][0]['issue'], 'conflicting_rotation_crop')

    def test_split_groups_never_cross_partitions(self):
        for group_by in ('publication', 'treatment'):
            parts, _ = split_dataset(BaseN2ODataset(self.sequences), 42, group_by=group_by)
            sets = [{tuple(s['group_id']) for s in p.sequences} for p in parts.values()]
            for i in range(3):
                for j in range(i):
                    self.assertFalse(sets[i] & sets[j])

    def test_only_training_data_fits_processor(self):
        train = self.sequences[:1]
        processor = FeatureProcessor().fit(train)
        before = processor.scalers['Temp'].mean_.copy()
        other = copy.deepcopy(train[0])
        other['categorical_static'][1] = 'unseen_previous_crop'
        other['numeric_dynamic'][0][0] = 10000
        dataset = SequenceDataset(BaseN2ODataset([other]), processor)
        self.assertEqual(dataset[0]['static_categorical'][1], 0)
        np.testing.assert_array_equal(before, processor.scalers['Temp'].mean_)
        # Three measured temperatures, not interpolated daily temperatures.
        self.assertEqual(processor.scalers['Temp'].n_samples_seen_, 3)

    def test_fertilizer_clock_uses_event_date_not_observation_date(self):
        seq = self.sequences[0]
        days, numeric, _, indices = daily_drivers(seq)
        np.testing.assert_array_equal(days, [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(
            numeric[:, SCHEMA.numeric_dynamic.index('ferdur')], [5, 6, 7, 8, 9]
        )
        np.testing.assert_allclose(numeric[indices], seq['numeric_dynamic'])

    def test_duplicate_daily_observations_keep_both_labels(self):
        frame = self.frame.iloc[:3].copy()
        extra = frame.iloc[[1]].copy()
        extra['No. of obs'] = 999
        extra['Daily fluxes'] = 123
        frame = pd.concat([frame.iloc[:2], extra, frame.iloc[2:]], ignore_index=True)
        seq, report, _ = prepare_dataframe(frame)
        ds = SequenceDataset(BaseN2ODataset(seq), fit=True)
        batch = collate_fn([ds[0]])
        prediction = torch.arange(5, dtype=torch.float32).reshape(1, 5).requires_grad_()
        pred, target = observed_predictions(prediction, batch, torch.device('cpu'))
        self.assertEqual(len(target), 4)
        self.assertEqual(pred.tolist(), [0.0, 2.0, 2.0, 4.0])
        pred.sum().backward()
        self.assertEqual(prediction.grad.tolist(), [[1.0, 0.0, 2.0, 0.0, 1.0]])

    def test_rotation_embedding_receives_gradients(self):
        torch.manual_seed(17)
        base = BaseN2ODataset(self.sequences).select_phase('growing')
        processor = FeatureProcessor().fit(base.sequences)
        ds = SequenceDataset(base, processor)
        model = N2OPredictorRNN(
            **processor.model_dimensions('rnn-daily'),
            hidden_size=8,
            embedding_dim=4,
            num_layers=1,
            rnn_type='LSTM',
            dropout=0,
        )
        batch = collate_fn([ds[0], ds[1]])
        out = model(
            *(
                batch[k]
                for k in (
                    'static_numeric',
                    'static_categorical',
                    'dynamic_numeric',
                    'dynamic_categorical',
                    'seq_lengths',
                )
            )
        )
        out.sum().backward()
        self.assertGreater(model.static_embeddings[1].weight.grad.abs().sum().item(), 0)

    def test_metrics_handle_zero_targets_and_missing_targets(self):
        self.assertEqual(compute_metrics([0, 0], [1, 1])['MAE'], 1.0)
        self.assertEqual(compute_metrics([np.nan], [1])['n'], 0)
        self.assertIsNone(compute_metrics([1], [1])['R2'])

    def test_unknown_current_crop_is_not_routed_to_growing(self):
        frame = self.frame.copy()
        frame.loc[0, 'crop_class'] = 'unknown'
        _, report, rejected = prepare_dataframe(frame)
        self.assertEqual(report['rejected_rows'], 1)
        self.assertEqual(rejected.reason.iloc[0], 'unknown_current_crop_cannot_route_phase')

    def test_unknown_embedding_is_neutral_even_without_missing_training_values(self):
        model = N2OPredictorRNN(5, 6, [3, 3], [2, 2], hidden_size=8, num_layers=1)
        for embedding in (*model.static_embeddings, *model.dynamic_embeddings):
            self.assertEqual(embedding.weight[0].abs().sum().item(), 0)

    def test_prepared_roundtrip_and_legacy_error(self):
        import pickle

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.frame.to_csv(path / 'raw.csv', index=False)
            preprocess_data(path / 'raw.csv', path / 'data.pkl')
            seq, _ = load_data(path / 'data.pkl')
            self.assertEqual(seq, self.sequences)
            with (path / 'old.pkl').open('wb') as f:
                pickle.dump(self.sequences, f)
            with self.assertRaisesRegex(ValueError, 'Legacy'):
                load_data(path / 'old.pkl')


class WorkflowTests(unittest.TestCase):
    def test_train_reload_hybrid_and_predict_new_unlabelled_data(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = observations()
            source = root / 'observations.csv'
            frame.to_csv(source, index=False)
            destination = root / 'experiment'
            runner = ExperimentRunner(
                'hybrid',
                destination,
                dataset=source,
                plots=False,
                rnn_config=RNNTrainConfig(
                    max_epochs=2,
                    hidden_size=8,
                    num_layers=1,
                    embedding_dim=4,
                    batch_size=8,
                    device='cpu',
                ),
                rf_config=RFTrainConfig(n_estimators=5, min_samples_leaf=1, min_samples_split=2),
            )
            summary = runner.run(split_seeds=[42])
            saved_test = pd.read_csv(destination / 'split_42/tables/test_predictions.csv')
            test_ids = set(saved_test['No. of obs'])
            test = frame[frame['No. of obs'].isin(test_ids)]
            test.to_csv(root / 'new.csv', index=False)
            # Move the complete split: no parent summary or global encoders needed.
            moved = root / 'standalone'
            shutil.copytree(destination / 'split_42', moved)
            result = predict_with_model(
                moved, root / 'new.csv', root / 'predictions.csv', device='cpu'
            )
            table = result['table'].sort_values('No. of obs')
            np.testing.assert_allclose(
                table.predicted, saved_test.sort_values('No. of obs').predicted, rtol=1e-6
            )
            self.assertEqual(set(table.loc[table.phase == 'fallow', 'model_type']), {'rf'})
            self.assertEqual(set(table.loc[table.phase == 'growing', 'model_type']), {'rnn-daily'})
            test = test.drop(columns=['Daily fluxes']).copy()
            test['rotation crop'] = 'unseen'
            test.to_csv(root / 'unlabelled.csv', index=False)
            result = predict_with_model(
                moved, root / 'unlabelled.csv', root / 'unlabelled_predictions.csv', device='cpu'
            )
            self.assertEqual(len(result['table']), len(test))
            self.assertEqual(result['metrics']['n'], 0)
            with self.assertRaises(FileExistsError):
                runner.run(split_seeds=[42])
            self.assertNotIn('best_seed', summary)
            from n2o_pred.compare import compare_experiments

            duplicate_experiment = root / 'comparison_copy'
            shutil.copytree(destination, duplicate_experiment)
            compared = compare_experiments([destination, duplicate_experiment], root / 'comparison')
            self.assertEqual(compared['seeds'], [42])
            summary_path = duplicate_experiment / 'summary.json'
            changed = json.loads(summary_path.read_text())
            changed['split_results'][0]['split_fingerprint'] = 'different'
            summary_path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'assignments'):
                compare_experiments([destination, duplicate_experiment], root / 'bad_comparison')
            self._check_raster(moved, root)

    def _check_raster(self, model, root):
        import rasterio
        from rasterio.transform import from_origin
        from n2o_pred.raster import predict_rasters

        raster_dir = root / 'rasters'
        raster_dir.mkdir()
        profile = dict(
            driver='GTiff',
            width=1,
            height=1,
            count=3,
            dtype='float32',
            transform=from_origin(0, 1, 1, 1),
            crs='EPSG:4326',
            nodata=-9999.0,
        )
        with rasterio.open(raster_dir / 'days.tif', 'w', **profile) as dst:
            dst.write(np.arange(3, dtype='float32').reshape(3, 1, 1))
        row = observations().iloc[0].to_dict()
        features = {
            name: row[name]
            for name in (
                *SCHEMA.numeric_static,
                *SCHEMA.numeric_dynamic,
                *SCHEMA.categorical_static,
                *SCHEMA.categorical_dynamic,
            )
        }
        features['sowdur'] = {'path': 'days.tif'}
        (raster_dir / 'features.json').write_text(json.dumps({'features': features}))
        result = predict_rasters(model, raster_dir, root / 'raster_output', device='cpu')
        self.assertEqual(result['predicted_rows'], 3)
        with rasterio.open(root / 'raster_output/flux.tif') as src:
            self.assertEqual(src.count, 3)
            self.assertTrue(np.isfinite(src.read()).all())

    def test_cli_failure_exits_nonzero(self):
        result = subprocess.run(
            [sys.executable, '-m', 'n2o_pred.cli', 'data', '--dataset', '/nonexistent.csv'],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('nonexistent', result.stderr)


if __name__ == '__main__':
    unittest.main()
