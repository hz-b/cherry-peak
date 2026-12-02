"""Regression checks for gain and support on short or subdivided grids."""
import unittest

import numpy as np

from cherry_peak.kernels import BoxcarKernel, CustomKernel


class TestKernelGain(unittest.TestCase):
    def test_signed_resampling_preserves_constant_response(self):
        for last in (1.0, 1.0 + 1e-14, 1.0 - 1e-14, 1.5, 0.5):
            with self.subTest(last=last):
                original = np.array([1, -2, last])
                expected_gain = original.sum() / np.abs(original).sum()
                sampled = CustomKernel(original).sampled(21, 1000)
                interior = np.dot(np.ones_like(sampled), sampled)
                np.testing.assert_allclose(interior, expected_gain, rtol=0, atol=5e-16)
                self.assertAlmostEqual(np.abs(sampled).sum(), 1.0)

    def test_legacy_array_default_keeps_original_gain(self):
        coefficients = np.array([1.0, 2.0, 1.0])
        kernel = CustomKernel(coefficients)
        x = np.arange(3)
        np.testing.assert_array_equal(kernel.array(x), coefficients)
        expected = coefficients / 4
        np.testing.assert_array_equal(kernel.sampled(len(x), 1), expected)
        np.testing.assert_array_equal(CustomKernel(coefficients, normalize=True).array(x), expected)

    def test_masked_tap_has_zero_weight_on_both_grids(self):
        coefficients = np.ma.array([2.0, np.nan, 1.0], mask=[False, True, False])
        kernel = CustomKernel(coefficients)
        expected = CustomKernel(coefficients.filled(0))
        x = np.arange(3)
        np.testing.assert_array_equal(kernel.array(x), expected.array(x))
        np.testing.assert_array_equal(kernel.sampled(3, 10), expected.sampled(3, 10))

    def test_boxcar_retains_unit_gain_on_short_grids(self):
        for length in (None, 7):
            with self.subTest(length=length):
                kernel = BoxcarKernel(width=1, length=length)
                np.testing.assert_array_equal(kernel.array(np.arange(1)), [1.0])
                np.testing.assert_array_equal(kernel.array(np.arange(2)), [0.5, 0.5])
                np.testing.assert_array_equal(kernel.array(np.arange(3)), [0.0, 1.0, 0.0])
