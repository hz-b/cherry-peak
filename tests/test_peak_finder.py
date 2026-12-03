"""Generic finder and kernel factory behavior on measured and resampled grids."""
import unittest

import numpy as np

from cherry_peak import make_kernel, make_strategy


class TestPeakFinder(unittest.TestCase):
    def test_builtin_method_names_and_aliases(self):
        names = {
            "argmax": "ArgmaxStrategy",
            "cog": "CenterOfGravityStrategy",
            "center_of_gravity": "CenterOfGravityStrategy",
            "convolution": "ConvolutionStrategy",
            "xcorr": "CrossCorrelationStrategy",
            "cross_correlation": "CrossCorrelationStrategy",
        }
        for name, expected in names.items():
            with self.subTest(name=name):
                self.assertEqual(type(make_strategy(name)).__name__, expected)

    def test_default_width_tracks_each_scan_length(self):
        finder = make_strategy()
        for size in (9, 41):
            with self.subTest(size=size):
                x = np.arange(size, dtype=float)
                y = np.exp(-0.5 * ((x - size // 2) / 2.7) ** 2)
                sigma = max(1.0, 0.06 * size)
                explicit = make_strategy("convolution", scale_factor=1000,
                                         kernel=make_kernel("gaussian", sigma=sigma))
                actual = finder.find_max(x, y)
                expected = explicit.find_max(x, y)
                self.assertAlmostEqual(actual.peak_x, expected.peak_x)
                self.assertAlmostEqual(actual.peak_y, expected.peak_y)
                self.assertEqual(actual.method, "convolution:gaussian")

    def test_convolution_localizes_subsample_peak_in_physical_units(self):
        x = 900 + 2 * np.arange(51, dtype=float)
        center = 950.26
        y = np.exp(-0.5 * ((x - center) / 5.5) ** 2)
        for scale in (1, 1000):
            with self.subTest(scale=scale):
                finder = make_strategy("convolution", kernel=make_kernel("gaussian", sigma=1.5),
                                       scale_factor=scale)
                peak = finder.find_max(x, y)
                self.assertAlmostEqual(peak.peak_x, center, delta=0.03)
                self.assertLess(peak.peak_y, max(y))

    def test_custom_convolution_reports_normalized_response_height(self):
        x = np.arange(5, dtype=float)
        y = np.array([0, 0, 8, 0, 0])
        for amplitude in (0.5, 12):
            with self.subTest(amplitude=amplitude):
                kernel = make_kernel("custom", coefficients=amplitude * np.array([1, 2, 1]))
                peak = make_strategy(kernel=kernel, scale_factor=1).find_max(x, y)
                self.assertAlmostEqual(peak.peak_x, 2)
                self.assertAlmostEqual(peak.peak_y, 4)

    def test_even_kernel_is_centered_between_coefficients(self):
        x = np.arange(21, dtype=float)
        y = np.zeros_like(x)
        y[10] = 1
        kernel = make_kernel("custom", coefficients=[1, 1])
        for scale in (1, 8):
            with self.subTest(scale=scale):
                peak = make_strategy(kernel=kernel, scale_factor=scale).find_max(x, y)
                self.assertAlmostEqual(peak.peak_x, 10)

    def test_asymmetric_kernel_searches_only_the_measured_range(self):
        x = np.arange(7, dtype=float)
        y = np.array([0, 0, 6, 0, 0, 1, 9], dtype=float)
        # Both pairings shift the response right one sample. The larger
        # pulse moves outside the scan, leaving the first pulse at x = 3.
        for method, coeffs in (("convolution", [0, 0, 1]), ("xcorr", [1, 0, 0])):
            finder = make_strategy(method, kernel=make_kernel("custom", coefficients=coeffs),
                                   scale_factor=1)
            for order in (1, -1):
                with self.subTest(method=method, order=order):
                    result = finder.find_max(x[::order], y[::order])
                    self.assertAlmostEqual(result.peak_x, 3)
                    self.assertAlmostEqual(result.peak_y, 6)

    def test_plateau_midpoint_and_separate_peaks_in_both_directions(self):
        x = np.arange(6, dtype=float)
        methods = (make_strategy("argmax"),
                   make_strategy(kernel=make_kernel("custom", coefficients=[1]), scale_factor=1))
        for finder in methods:
            for values, expected in (([0, 2, 5, 5, 1, 0], 2.5), ([0, 5, 2, 5, 0, 0], 1)):
                y = np.array(values, dtype=float)
                for order in (1, -1):
                    with self.subTest(method=finder.name, values=values, order=order):
                        peak = finder.find_max(x[::order], y[::order])
                        self.assertAlmostEqual(peak.peak_x, expected)
                        self.assertAlmostEqual(peak.peak_y, 5)

    def test_argmax_returns_fitted_vertex_and_height(self):
        x = np.arange(11, dtype=float)
        center = 4.013
        y = 15 - (x - center) ** 2
        result = make_strategy("argmax").find_max(x, y)
        self.assertAlmostEqual(result.peak_x, center)
        self.assertAlmostEqual(result.peak_y, 15)

    def test_cog_interpolates_height_at_fractional_position(self):
        x = np.arange(6, dtype=float)
        y = np.array([0, 0, 3, 1, 0, 0])
        result = make_strategy("cog").find_max(x, y)
        self.assertAlmostEqual(result.peak_x, 2.25)
        self.assertAlmostEqual(result.peak_y, 2.5)

    def test_custom_kernel_extent_and_gain_follow_scale(self):
        kernel = make_kernel("custom", coefficients=[0, 3, 0])
        for size, scale in ((17, 1), (17, 4), (8, 7)):
            with self.subTest(size=size, scale=scale):
                coefficients = kernel.sampled(size, scale)
                self.assertEqual(len(coefficients), 2 * scale + 1)
                self.assertAlmostEqual(sum(coefficients), 1)
                self.assertEqual(int(np.argmax(coefficients)), scale)
                self.assertEqual(coefficients[0], 0)
                self.assertEqual(coefficients[-1], 0)

    def test_signed_custom_kernel_preserves_zero_dc_response(self):
        kernel = make_kernel("custom", coefficients=[1, -2, 1])
        for scale in (1, 10, 100):
            with self.subTest(scale=scale):
                coefficients = kernel.sampled(19, scale)
                self.assertAlmostEqual(np.sum(np.abs(coefficients)), 1)
                self.assertAlmostEqual(np.sum(coefficients), 0)

    def test_constant_scan_gaussian_maximum_is_centered(self):
        x = np.arange(50, dtype=float)
        for method in ("convolution", "xcorr"):
            with self.subTest(method=method):
                result = make_strategy(method).find_max(x, np.ones_like(x))
                self.assertEqual(result.peak_x, 24.5)
                self.assertAlmostEqual(result.peak_y, 1)

    def test_resampled_flat_response_survives_convolution_roundoff(self):
        x = np.arange(21, dtype=float)
        y = np.ones_like(x)
        y[:2] = y[-2:] = 0
        kernel = make_kernel("custom", coefficients=[1, 1, 1])
        finder = make_strategy(kernel=kernel, scale_factor=1000)
        result = finder.find_max(x, y)
        self.assertAlmostEqual(result.peak_x, 10)
        self.assertAlmostEqual(result.peak_y, 1)

    def test_distinct_measured_maxima_are_not_merged_by_tolerance(self):
        x = np.arange(7, dtype=float)
        y = np.array([0, 1, 0, 0, 1 + 1e-12, 0, 0])
        result = make_strategy("argmax").find_max(x, y)
        self.assertAlmostEqual(result.peak_x, 4)
        self.assertEqual(result.peak_y, y[4])
