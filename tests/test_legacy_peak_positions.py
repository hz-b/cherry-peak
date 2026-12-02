"""Numerical behavior of the legacy DataFrame peak finders."""

import os
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from cherry_peak import HarmonicAnalyzer, MaxFinderMethod


def _scan(intensity):
    rows = np.arange(len(intensity))
    return pd.DataFrame({"intensity": intensity, "ring": 1.0,
                         "gap": 10 + rows, "energy": 100 + 4 * rows})


@patch.dict(os.environ, {"HASMI_PLOT": "0"})
class TestLegacyPeakPositions(unittest.TestCase):
    def test_convolution_gap_rounding_and_fractional_energy(self):
        data = _scan([0, 0, 8, 2, 0])
        analyzer = HarmonicAnalyzer()
        # Both filters peak at resampled row 10, or original row 2.5.
        cases = (
            (analyzer.find_maximum_gaussian_convolved, {"fullwidth": 0.5}, 13),
            (analyzer.find_maximum_custom_convolved, {"convolution_kernel": np.ones(5)}, 12),
        )
        for finder, options, expected_gap in cases:
            with self.subTest(finder=finder.__name__):
                frame, gap, energy = finder(data, "intensity", "gap", "energy", "ring",
                                            "test", scale_factor=4, **options)
                self.assertIs(frame, data)
                self.assertEqual(gap, expected_gap)
                # Energy uses row 2.5 - (0.5 - 1/4) = 2.25 for both methods.
                self.assertEqual(energy, 109.0)

    def test_masked_custom_tap_cannot_move_the_peak(self):
        data = _scan([0, 0, 0, 8, 0, 0, 0])
        for finder in (HarmonicAnalyzer.find_maximum_custom_convolved, HarmonicAnalyzer.analyze):
            for hidden in (0.35, 1e6, np.nan):
                with self.subTest(finder=finder.__name__, hidden=hidden):
                    kernel = np.ma.array([0.2, hidden, 0.1], mask=[False, True, False])
                    for coefficients in (kernel.filled(0), kernel):
                        analyzer = HarmonicAnalyzer(max_finder_method=MaxFinderMethod.CUSTOM)
                        _, gap, energy = finder(analyzer, data, "intensity", "gap", "energy",
                                                "ring", "test", scale_factor=1,
                                                convolution_kernel=coefficients)
                        # The left tap wins at row 2. The legacy energy offset gives row 2.5.
                        self.assertEqual((gap, energy), (12, 110.0))
                    np.testing.assert_array_equal(kernel.data, [0.2, hidden, 0.1])
                    np.testing.assert_array_equal(kernel.mask, [False, True, False])

    def test_fully_masked_custom_kernel_has_no_peak(self):
        data = _scan([0, 1, 0])
        kernel = np.ma.array([1.0, 2.0, 1.0], mask=True)
        analyzer = HarmonicAnalyzer(max_finder_method=MaxFinderMethod.CUSTOM)
        args = (data, "intensity", "gap", "energy", "ring", "test")
        result = analyzer.find_maximum_custom_convolved(*args, convolution_kernel=kernel)
        self.assertIsNone(result[0])
        self.assertEqual(result[1:], (None, None))
        with self.assertRaises(ValueError):
            analyzer.analyze(*args, convolution_kernel=kernel)

    def test_centroid_uses_all_weights_within_window(self):
        data = _scan([1, 10, 1, 5, 0, 0])
        analyzer = HarmonicAnalyzer()
        # The auto window spans rows 1..3, including row 2 below threshold.
        # A width of two selects rows 0..2 around the strongest sample.
        for fullwidth, centroid, expected_gap in ((None, 27 / 16, 12), (2, 1, 11)):
            with self.subTest(fullwidth=fullwidth):
                frame, gap, energy = analyzer.find_maximum_center_of_gravity(
                    data, "intensity", "gap", "energy", "ring", "test", fullwidth=fullwidth,
                )
                self.assertIs(frame, data)
                self.assertEqual(gap, expected_gap)
                self.assertEqual(energy, 100 + 4 * centroid)
