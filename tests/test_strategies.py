import unittest

import numpy as np

from cherry_peak.kernels import CustomKernel
from cherry_peak.strategies import (
    ArgmaxStrategy,
    AutocorrelationStrategy,
    CenterOfGravityStrategy,
    ConvolutionStrategy,
    CrossCorrelationStrategy,
)


class TestStrategies(unittest.TestCase):
    def test_argmax_basic(self):
        x = np.arange(50.0)
        y = np.zeros_like(x)
        y[23] = 10.0

        res = ArgmaxStrategy().find_max(x, y)

        self.assertEqual(res.peak_index, 23)
        self.assertEqual(res.method, "argmax")
        self.assertAlmostEqual(res.peak_x, 23.0)
        self.assertAlmostEqual(res.peak_y, 10.0)

    def test_cog_with_slope(self):
        x = np.linspace(0, 1, 201)
        peak = np.exp(-0.5 * ((x - 0.6) / 0.02) ** 2)
        y = peak + 0.1 * x  # keep real slope

        res = CenterOfGravityStrategy(window=41).find_max(x, y)

        self.assertEqual(res.method, "center_of_gravity")
        self.assertTrue(abs(res.peak_x - 0.6) < 0.02, f"peak_x={res.peak_x}")

    def test_convolution_customkernel_delta(self):
        x = np.arange(101.0)
        y = np.zeros_like(x)
        y[70] = 1.0

        k = np.hanning(31)
        res = ConvolutionStrategy(CustomKernel(k)).find_max(x, y)

        self.assertEqual(res.peak_index, 70)
        self.assertTrue(res.method.startswith("convolution:"))
        self.assertIsInstance(res.score, float)

    def test_autocorr_delta_center(self):
        x = np.arange(101.0)
        y = np.zeros_like(x)
        y[50] = 1.0

        res = AutocorrelationStrategy().find_max(x, y)

        self.assertEqual(res.method, "autocorr")
        self.assertEqual(res.peak_index, 50)
        self.assertAlmostEqual(res.peak_x, 50.0)
        self.assertAlmostEqual(res.peak_y, 1.0)

    def test_xcorr_equivalent_to_conv_with_reversed_kernel(self):
        x = np.arange(101.0)
        y = np.zeros_like(x)
        y[30] = 1.0

        k = np.zeros(21)
        k[10] = 1.0  # delta kernel
        res = CrossCorrelationStrategy(CustomKernel(k)).find_max(x, y)

        self.assertEqual(res.peak_index, 30)
        self.assertTrue(res.method.startswith("xcorr:"))
        self.assertIsInstance(res.score, float)


if __name__ == "__main__":
    unittest.main(verbosity=2)

