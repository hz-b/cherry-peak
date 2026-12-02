"""Compatibility with physical-coordinate Kernel.array(x) implementations."""
import unittest

import numpy as np

from cherry_peak import Kernel, make_kernel, make_strategy
from cherry_peak.kernels import GaussianKernel


class ShiftedImpulse(Kernel):
    def __init__(self, offset):
        self.offset = offset

    def array(self, x):
        return np.equal(x, 902 + self.offset).astype(float)


class ShiftedGaussianSubclass(GaussianKernel):
    def array(self, x):
        return np.equal(x, 904).astype(float)


class TestKernelPhysicalGrid(unittest.TestCase):
    def test_builtin_boxcar_uses_original_interval_width_at_scale_1000(self):
        x = np.arange(7.0)
        y = np.array([0, 0, 0, 1, 0, 0, 0])
        scale = 1000
        kernel = make_kernel("boxcar", width=2, length=5)
        coefficients = kernel.sampled(len(x), scale)
        offsets = (np.arange(len(coefficients)) - len(coefficients) // 2) / scale
        expected_height = np.dot(coefficients, np.interp(3 - offsets, x, y))
        peak = make_strategy(kernel=kernel, scale_factor=scale).find_max(x, y)
        self.assertAlmostEqual(peak.peak_x, 3.0)
        self.assertAlmostEqual(peak.peak_y, expected_height)

    def test_legacy_kernel_receives_physical_working_grid(self):
        x = np.arange(896.0, 910.0, 2.0)
        y = np.array([0, 0, 0, 8, 0, 0, 0])
        for scale, offset in ((1, 2.0), (4, 0.5)):
            for method, sign in (("convolution", 1), ("xcorr", -1)):
                finder = make_strategy(method, kernel=ShiftedImpulse(offset), scale_factor=scale)
                for order in (1, -1):
                    with self.subTest(scale=scale, method=method, order=order):
                        result = finder.find_max(x[::order], y[::order])
                        self.assertAlmostEqual(result.peak_x, 902 + sign * offset)
                        self.assertAlmostEqual(result.peak_y, 8.0)

    def test_legacy_override_of_builtin_array_is_respected(self):
        x = np.arange(896.0, 910.0, 2.0)
        peak = make_strategy(kernel=ShiftedGaussianSubclass(), scale_factor=1).find_max(
            x, np.array([0, 0, 0, 8, 0, 0, 0])
        )
        self.assertEqual(peak.peak_x, 904.0)
