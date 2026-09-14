"""Windowed raster inference with an explicit, versioned feature manifest.

A feature is either a scalar, or {"path": "relative.tif"}. Categorical
rasters additionally declare {"categories": {"0": "fallow", "1": "wheat"}}.
One band denotes a time-invariant field; N bands denote N daily inputs.
"""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import BaseN2ODataset
from .predict import N2OPredictor
from .preprocessing import prepare_dataframe
from .schema import SCHEMA
from .utils import load_json, save_json


def predict_rasters(model_dir, manifest_path, output_dir, *, device='auto', batch_size=64):
    import rasterio
    from rasterio.windows import Window

    manifest_path = Path(manifest_path)
    if manifest_path.is_dir():
        manifest_path = manifest_path / 'features.json'
    if not manifest_path.exists():
        raise ValueError(
            'Raster inference requires features.json mapping C/N, rotation crop and daily drivers; see README'
        )
    manifest = load_json(manifest_path)
    fields = manifest['features']
    required = [
        *SCHEMA.numeric_static,
        *SCHEMA.numeric_dynamic,
        *SCHEMA.categorical_static,
        *SCHEMA.categorical_dynamic,
        'sowdur',
    ]
    missing = sorted(set(required) - set(fields))
    if missing:
        raise ValueError(f'Raster manifest missing features: {missing}')
    if not any(isinstance(value, dict) and 'path' in value for value in fields.values()):
        raise ValueError('At least one raster is required to define the grid')
    predictor = N2OPredictor(model_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'flux.tif'
    if output_path.exists():
        raise FileExistsError(output_path)
    with ExitStack() as stack:
        sources = {
            name: stack.enter_context(rasterio.open(manifest_path.parent / value['path']))
            for name, value in fields.items()
            if isinstance(value, dict)
        }
        reference = next(iter(sources.values()))
        days = int(manifest.get('n_days', max(s.count for s in sources.values())))
        for name, source in sources.items():
            if (source.width, source.height, source.crs, source.transform) != (
                reference.width,
                reference.height,
                reference.crs,
                reference.transform,
            ):
                raise ValueError(f'Raster grid differs: {name}')
            if source.count not in (1, days):
                raise ValueError(f'{name}: expected 1 or {days} bands')
        profile = reference.profile.copy()
        profile.update(count=days, dtype='float32', nodata=np.nan)
        destination = stack.enter_context(rasterio.open(output_path, 'w', **profile))
        total_pixels, rejected_rows, accepted_rows, predicted_rows = 0, 0, 0, 0
        categories = set(SCHEMA.categorical_static + SCHEMA.categorical_dynamic)
        for row in range(0, reference.height, 16):
            for col in range(0, reference.width, 16):
                window = Window(
                    col, row, min(16, reference.width - col), min(16, reference.height - row)
                )
                height, width = int(window.height), int(window.width)
                arrays, missing_mask = {}, np.zeros((days, height, width), dtype=bool)
                for name in required:
                    spec = fields[name]
                    if isinstance(spec, dict):
                        source = sources[name]
                        values = (
                            source.read(window=window, masked=True).astype(float).filled(np.nan)
                        )
                        values = np.broadcast_to(values, (days, height, width))
                        missing_mask |= ~np.isfinite(values)
                        if name in categories:
                            mapping = spec.get('categories')
                            if not mapping:
                                raise ValueError(
                                    f'Categorical raster {name} requires a code-to-label map'
                                )
                            mapped = np.full(values.shape, 'unknown', dtype=object)
                            for code, label in mapping.items():
                                mapped[values == float(code)] = label
                            arrays[name] = mapped
                        else:
                            arrays[name] = values
                    else:
                        arrays[name] = np.full((days, height, width), spec)
                prediction = np.full((days, height, width), np.nan, dtype=np.float32)
                # Only complete driver histories are accepted. Dropping a missing
                # input day and interpolating across it would hide raster data gaps.
                frames = []
                for y in range(height):
                    for x in range(width):
                        if missing_mask[:, y, x].any():
                            rejected_rows += days
                            continue
                        pixel_id = (row + y) * reference.width + col + x
                        frame = pd.DataFrame(
                            {name: values[:, y, x] for name, values in arrays.items()}
                        )
                        frame['No. of obs'] = pixel_id * days + np.arange(days)
                        frame['Publication'], frame['control_group'] = 0, pixel_id
                        frames.append(frame)
                if frames:
                    frame = pd.concat(frames, ignore_index=True)
                    sequences, report, rejected = prepare_dataframe(frame, require_targets=False)
                    if len(rejected):
                        raise ValueError(f'Invalid raster inputs: {rejected.reason.iloc[0]}')
                    result = predictor.predict(BaseN2ODataset(sequences), device, batch_size)[
                        'table'
                    ]
                    ids = result['No. of obs'].to_numpy(dtype=int)
                    pixels, indices = ids // days, ids % days
                    ys, xs = pixels // reference.width - row, pixels % reference.width - col
                    prediction[indices, ys, xs] = result.predicted.to_numpy()
                    total_pixels += len(frames)
                    accepted_rows += len(frame)
                    predicted_rows += len(result)
                destination.write(prediction, window=window)
    result = {
        'completed_files': [str(output_path)],
        'total_pixels_processed': total_pixels,
        'output_dir': str(output_dir),
        'missing_driver_rows': rejected_rows,
        'accepted_driver_rows': accepted_rows,
        'predicted_rows': predicted_rows,
        'excluded_other_phase_rows': accepted_rows - predicted_rows,
    }
    save_json(result, output_dir / 'prediction_report.json')
    return result
