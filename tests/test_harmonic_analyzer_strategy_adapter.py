import unittest

import numpy as np
import pandas as pd

from cherry_peak import HarmonicAnalyzer, MaxFinderMethod


class TestHarmonicAnalyzerStrategyAdapter(unittest.TestCase):
    def setUp(self):
        # Synthetic dataframe with a clear peak at index 30
        n = 101
        i = np.arange(n)
        self.df = pd.DataFrame({
            "intensity": np.where(i == 30, 10.0, 0.0),
            "gap": 0.1 * i,
            "idenergy": 1000.0 + 0.1 * i,
            "ring": np.ones(n, dtype=float),
        })

    def _run(self, method):
        ha = HarmonicAnalyzer(debug=False, max_finder_method=method)
        data, max_gap, max_idenergy = ha.analyze(
            self.df,
            intensity_col="intensity",
            gap_col="gap",
            idenergy_col="idenergy",
            ring_current_col="ring",
            label="test",
            scale_factor=50,
            fullwidth=1.0,
        )
        self.assertIsNotNone(data)
        self.assertAlmostEqual(max_gap, 0.1 * 30, places=6)
        # energy may be interpolated with tiny offset; just assert it's close
        self.assertTrue(1000.0 + 0.1 * 29.0 <= max_idenergy <= 1000.0 + 0.1 * 31.0)

    def test_default_argmax_path(self):
        self._run(MaxFinderMethod.DEFAULT)

    def test_cog_path(self):
        self._run(MaxFinderMethod.COG)

    def test_sample_methods_keep_integer_results_with_zero_ring_current(self):
        # Ring-current normalization leaves a NaN at row zero. The original
        # analyzer still selects row 30 for both methods.
        df = self.df.copy()
        df.loc[0, "ring"] = 0.0
        df.loc[31, "intensity"] = 8.0
        for method in (MaxFinderMethod.DEFAULT, MaxFinderMethod.COG):
            with self.subTest(method=method):
                _, gap, energy = HarmonicAnalyzer(max_finder_method=method).analyze(
                    df, "intensity", "gap", "idenergy", "ring", "test"
                )
                self.assertAlmostEqual(gap, 3.0)
                self.assertAlmostEqual(energy, 1003.0)

    def test_gaussian_path(self):
        self._run(MaxFinderMethod.GAUSSIAN)


if __name__ == "__main__":
    unittest.main(verbosity=2)

