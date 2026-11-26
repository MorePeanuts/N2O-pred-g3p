"""跨年作物的环境、管理时序及输出 DOY 对齐。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from n2o_pred.dataset import TifDataLoader


class IdentityScaler:
    def transform(self, values):
        return values


def write_tif(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", count=len(data), height=1, width=2,
        dtype="float32", transform=from_origin(10, 50, 1, 1), crs="EPSG:4326",
    ) as dst:
        dst.write(data.astype(np.float32))


class WinterTifTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.year = root / "2020"
        self.prior = root / "2019"
        self.days = np.broadcast_to(np.arange(366)[:, None, None], (366, 1, 2))
        field = np.ones((1, 1, 2))
        for name in ("CLAY", "CEC", "BD", "PH", "SOC", "TN"):
            write_tif(self.year / f"{name}.tif", field)
        for n, name in enumerate(TifDataLoader.ENV_FILES.values()):
            write_tif(self.year / name, 1000 + 100 * n + self.days)
            write_tif(self.prior / name, 100 * n + self.days)
        sowdur = np.full(self.days.shape, -1.0)
        for col, start in enumerate((300, 310)):
            sowdur[start:365, 0, col] = np.arange(365 - start)
            sowdur[:100, 0, col] = 365 - start + np.arange(100)
        sowdur[365] = 0  # Filled band in the common sowing year, not a second sowing.
        for source in ("wheat", "wheat2"):
            write_tif(self.year / source / "sowdur.tif", sowdur)
            write_tif(self.year / source / "ferdur.tif", self.days)
            write_tif(self.year / source / "N_amount.tif", field)

        self.scalers = {f"{name}_scaler": IdentityScaler() for name in (
            "clay", "cec", "bd", "ph", "soc", "tn", "temp", "prec", "st", "wfps",
            "split_n", "ferdur",
        )}

    def dataset(self, loader, source):
        return loader.create_rnn_dataset("wheat", "U", "deep", source, self.scalers)

    def test_winter_inputs_and_calendar_output(self):
        loader = TifDataLoader(self.year)
        ds = self.dataset(loader, "wheat2")
        for col, start in enumerate((300, 310)):
            seq = ds.pixel_sequences[col]["dynamic_numeric"]
            january = 365 - start
            for feature in range(4):
                np.testing.assert_array_equal(seq[:january, feature], 100 * feature + np.arange(start, 365))
                self.assertEqual(seq[january, feature], 1000 + 100 * feature)
            np.testing.assert_array_equal(seq[:january, 5], np.arange(start, 365))
            self.assertEqual(seq[january, 5], 0)
            self.assertEqual(seq[0, 6], 0)
            self.assertEqual(seq[january, 6], 1)

        # A cumulative signal makes the dependence of January on autumn observable.
        signals = [np.cumsum(seq["dynamic_numeric"][:, 0]) for seq in ds.pixel_sequences]
        flux = ds.calendar_predictions(np.stack(signals))
        path = loader.save_predictions(flux, ds.get_pixel_indices(), "wheat", "U", "deep",
                                       "wheat2", self.year / "output")
        with rasterio.open(path) as src:
            for col, start in enumerate((300, 310)):
                values = src.read()[:, 0, col]
                self.assertEqual(values[start], start)
                self.assertEqual(values[364], sum(range(start, 365)))
                self.assertEqual(values[0], sum(range(start, 365)) + 1000)
                self.assertTrue(np.isnan(values[100:start]).all())
                self.assertTrue(np.isnan(values[365]))

    def test_missing_previous_environment_only_affects_winter(self):
        self.prior.rename(self.prior.with_name("unavailable"))
        loader = TifDataLoader(self.year)
        ordinary = self.dataset(loader, "wheat")
        np.testing.assert_array_equal(ordinary.pixel_sequences[0]["dynamic_numeric"][:, 0],
                                      1000 + np.arange(366))
        with self.assertRaisesRegex(FileNotFoundError, "2019/T.tif"):
            self.dataset(loader, "wheat2")

    def test_previous_leap_year_uses_doy_366(self):
        self.year = self.year.rename(self.year.with_name("2021"))
        self.prior.rename(self.year.with_name("2020"))
        path = self.year / "wheat2" / "sowdur.tif"
        with rasterio.open(path, "r+") as src:
            src.write(src.read(365) + 1, 366)
        ds = self.dataset(TifDataLoader(self.year), "wheat2")
        for col, start in enumerate((300, 310)):
            temp = ds.pixel_sequences[col]["dynamic_numeric"][:, 0]
            np.testing.assert_array_equal(temp[:366-start], np.arange(start, 366))
            self.assertEqual(temp[366-start], 1000)
            self.assertTrue(ds.get_valid_masks()[col, 365-start])

    def test_unavailable_previous_doy(self):
        for name in TifDataLoader.ENV_FILES.values():
            write_tif(self.prior / name, self.days[:364])
        with self.assertRaisesRegex(ValueError, "DOY"):
            self.dataset(TifDataLoader(self.year), "wheat2")
