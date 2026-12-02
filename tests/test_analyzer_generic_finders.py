"""Map generic finder results back to measured gap and energy rows."""
import unittest

import numpy as np
import pandas as pd

from cherry_peak import (
    HarmonicAnalyzer,
    Kernel,
    MaxFinderStrategy,
    MaxResult,
    make_kernel,
    make_strategy,
)
from cherry_peak.strategies import ConvolutionStrategy


class ShiftTwoEV(Kernel):
    def array(self, x):
        return np.asarray(x - x[len(x) // 2] == 2.0, dtype=float)


class TestGenericAnalyzerFinders(unittest.TestCase):
    @staticmethod
    def scan(y, energy=None):
        rows = np.arange(len(y))
        return pd.DataFrame({
            "signal": y, "ring": 1.0, "gap": rows / 10,
            "energy": 900.0 + rows if energy is None else energy,
        }, index=100 + rows)

    @staticmethod
    def analyze(finder, data):
        analyzer = HarmonicAnalyzer()
        analyzer.set_max_strategy(finder)
        return analyzer.analyze(data, "signal", "gap", "energy", "ring", "test")[1:]

    def test_asymmetric_filter_has_same_physical_direction_on_reversed_dataframe(self):
        y = np.zeros(15)
        y[5] = 10
        data = self.scan(y)
        kernel = make_kernel("custom", coefficients=[0, 0, 1])
        for method, expected_row in (("convolution", 6), ("xcorr", 4)):
            finder = make_strategy(method, kernel=kernel, scale_factor=1)
            for scan in (data, data.iloc[::-1]):
                with self.subTest(method=method, first=scan.energy.iloc[0]):
                    gap, energy = self.analyze(finder, scan)
                    self.assertEqual(gap, data.gap.iloc[expected_row])
                    self.assertEqual(energy, data.energy.iloc[expected_row])

    def test_physical_kernel_matches_standalone_finder(self):
        data = self.scan([0, 0, 0, 8, 0, 0, 0], energy=896.0 + 2 * np.arange(7))
        finder = ConvolutionStrategy(ShiftTwoEV())
        for scan in (data, data.iloc[::-1]):
            peak = finder.find_max(scan.energy.to_numpy(), scan.signal.to_numpy())
            gap, energy = self.analyze(finder, scan)
            self.assertEqual(energy, 904)
            self.assertEqual(energy, peak.peak_x)
            self.assertEqual(gap, 0.4)

    def test_row_sampling_preserves_direction_for_nonuniform_or_fixed_energy(self):
        finder = make_strategy(kernel=make_kernel("custom", coefficients=[0, 0, 1]), scale_factor=1)
        for energy in ([900, 904, 906, 909, 912], [900] * 5):
            data = self.scan([0, 1, 0, 0, 0], energy)
            for scan in (data, data.iloc[::-1]):
                with self.subTest(energy=energy, first=scan.gap.iloc[0]):
                    self.assertEqual(self.analyze(finder, scan), (0.2, energy[2]))

    def test_sparse_argmax_keeps_positions_and_ignores_zero_ring_rows(self):
        # Missing samples are surrounded by negative intensities. Replacing a
        # missing intensity by zero or joining its neighbors would move the peak.
        data = self.scan([-7, -3, -8, -10, -3, -4])
        data.loc[[100, 102], "ring"] = 0
        for scan in (data, data.iloc[::-1]):
            self.assertEqual(self.analyze(make_strategy("argmax"), scan), (0.1, 901.0))
        with self.assertRaises(ValueError):
            make_strategy("argmax").find_max(np.arange(3), np.array([0, np.nan, 1]))

    def test_missing_neighbor_suppresses_fit_but_distant_missing_row_does_not(self):
        finder = make_strategy("argmax")
        data = self.scan([0, 9, 16, 15, 0])
        data.loc[100, "ring"] = 0
        self.assertAlmostEqual(self.analyze(finder, data)[1], 902.375)
        data.loc[103, "ring"] = 0
        self.assertEqual(self.analyze(finder, data), (0.2, 902.0))

    def test_third_party_strategy_keeps_acquisition_row_input(self):
        class RowStrategy(MaxFinderStrategy):
            def find_max(self, x, y):
                np.testing.assert_array_equal(x, np.arange(len(y)))
                return MaxResult(1, x[1], y[1], None, "rows")

        data = self.scan([1, 2, 3, 4]).iloc[::-1]
        self.assertEqual(self.analyze(RowStrategy(), data), (0.2, 902.0))
