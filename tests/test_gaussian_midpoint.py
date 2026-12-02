"""Check Gaussian midpoint energy through both analyzer entry points."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from cherry_peak import HarmonicAnalyzer, MaxFinderMethod


class TestGaussianMidpoint(unittest.TestCase):
    @settings(max_examples=40)
    @given(start_ev=st.integers(2000, 9900), counts_per_ev=st.integers(6, 10),
           counts_per_step=st.integers(1, 16), left=st.integers(8, 21))
    def test_gaussian_midpoint_energy(self, start_ev, counts_per_ev, counts_per_step, left):
        # print(f"{start_ev}, {counts_per_ev}, {counts_per_step}, {left}")
        rows = np.arange(31)
        step_ev = counts_per_step / counts_per_ev
        data = pd.DataFrame({
            "energy": start_ev + rows * step_ev,
            "gap": (15000 + rows * counts_per_step) / 1000,
            "intensity": ((rows == left) | (rows == left + 1)).astype(float),
            "ring": 1.0,
        })
        expected_ev = start_ev + (left + 0.5) * step_ev
        scale_factor = 100
        tolerance_ev = step_ev / (2 * scale_factor)
        analyzer = HarmonicAnalyzer(max_finder_method=MaxFinderMethod.GAUSSIAN)
        with patch.dict("os.environ", {"HASMI_PLOT": "0"}):
            for direction in (1, -1):
                scan = data.iloc[::direction]
                args = (scan, "intensity", "gap", "energy", "ring", "midpoint")
                _, _, legacy_ev = analyzer.find_maximum_gaussian_convolved(
                    *args, scale_factor=scale_factor, fullwidth=1.0)
                _, _, strategy_ev = analyzer.analyze(
                    *args, scale_factor=scale_factor, fullwidth=1.0)

                self.assertAlmostEqual(legacy_ev, expected_ev, delta=tolerance_ev)
                self.assertAlmostEqual(strategy_ev, expected_ev, delta=tolerance_ev)
                self.assertAlmostEqual(strategy_ev, legacy_ev, delta=tolerance_ev)

if __name__ == '__main__':
    unittest.main(verbosity=2)
