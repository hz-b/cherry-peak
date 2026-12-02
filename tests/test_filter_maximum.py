"""Regression cases for mapping and comparing maxima of a filtered scan."""

import unittest

import numpy as np
import pandas as pd

from cherry_peak import HarmonicAnalyzer, make_kernel, make_strategy


class TestFilterMaximum(unittest.TestCase):
    def test_on_grid_impulse_returns_its_gap_row(self):
        rows = np.arange(21)
        data = pd.DataFrame({
            "intensity": (rows == 17).astype(float), "ring": 1.0,
            "gap": rows / 10, "energy": 900 + rows,
        })
        finder = make_strategy(kernel=make_kernel("gaussian", sigma=1, length=5))
        analyzer = HarmonicAnalyzer()
        analyzer.set_max_strategy(finder)
        for scan in (data, data.iloc[::-1]):
            with self.subTest(first=scan["energy"].iloc[0]):
                _, gap, energy = analyzer.analyze(scan, "intensity", "gap", "energy", "ring", "test")
                self.assertEqual(gap, 1.7)
                self.assertEqual(energy, 917)

    def test_fractional_fit_just_below_a_row_keeps_its_floor(self):
        rows = np.arange(11)
        peak = 4.999
        values = 40 - (rows - peak) ** 2
        result = make_strategy(kernel=make_kernel("custom", coefficients=[1]),
                               scale_factor=1).find_max(rows, values)
        self.assertEqual(result.peak_index, 4)
        self.assertAlmostEqual(result.peak_x, peak)

    def test_direct_mirrored_peaks_choose_lower_physical_coordinate(self):
        values = np.array([0, 0, 0, 1, 1, 2, 2, 0, 0, 0, 0, 2, 2, 1, 1, 0, 0, 0])
        rows = np.arange(len(values))
        finder = make_strategy(kernel=make_kernel("custom", coefficients=[1, 2, 3, 2, 1]),
                               scale_factor=1)
        for order in (1, -1):
            with self.subTest(order=order):
                peak = finder.find_max(rows[::order], values[::order])
                self.assertEqual(peak.peak_x, 5)
                self.assertAlmostEqual(peak.peak_y, 13 / 9)

    def test_fft_distinguishes_near_ties_from_exact_ties(self):
        rows = np.arange(31)
        values = np.zeros(31)
        values[6] = 1
        finder = make_strategy(kernel=make_kernel("custom", coefficients=[1, 2, 1]))
        for height, expected in ((1.0, 6), (1 + 1.33e-15, 23)):
            values[23] = height
            for order in (1, -1):
                with self.subTest(height=height, order=order):
                    result = finder.find_max(rows[::order], values[::order])
                    self.assertEqual(result.peak_x, expected)

    def test_interpolation_preserves_two_translated_equal_pulses(self):
        rows = np.arange(40)
        values = np.zeros(40)
        values[[9, 23]] = 1
        kernel = make_kernel("custom", coefficients=[1, 2, 1])
        result = make_strategy(kernel=kernel, scale_factor=5).find_max(rows, values)
        self.assertEqual(result.peak_x, 9)

    def test_distant_negative_spike_does_not_change_the_positive_peaks(self):
        rows = np.arange(31)
        values = np.zeros(31)
        values[12], values[23] = 1, 2
        finder = make_strategy(kernel=make_kernel("custom", coefficients=[1, 2, 1]))
        reference = finder.find_max(rows, values)
        for outlier in (-1e18, -1e21):
            with self.subTest(outlier=outlier):
                values[3] = outlier
                result = finder.find_max(rows, values)
                self.assertEqual(result.peak_x, 23)
                self.assertAlmostEqual(result.peak_y, reference.peak_y)

    def test_truncated_gaussian_plateau_away_from_scan_center(self):
        rows = np.arange(301)
        values = np.zeros(301)
        values[30:221] = 1
        # Every nonzero tap fits inside the flat top from rows 55 to 195.
        finder = make_strategy(kernel=make_kernel("gaussian", length=51, sigma=2))
        result = finder.find_max(rows, values)
        self.assertEqual(result.peak_x, 125)
        self.assertAlmostEqual(result.peak_y, 1)
