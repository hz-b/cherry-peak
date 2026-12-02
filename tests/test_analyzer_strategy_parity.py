import unittest

import numpy as np
import pandas as pd

from cherry_peak import HarmonicAnalyzer, MaxFinderMethod


def _mk_df(n=301, peak_idx=180, ring_val=1.0, slope=0.0, noise=0.0, seed=123):
    """
    Build a small synthetic dataset with a clear peak.
    Columns: intensity, gap, idenergy, ring
    - intensity: Gaussian peak + optional slope + optional noise
    - gap: linear mapping of index -> gap (mm)
    - idenergy: linear mapping of index -> energy (eV)
    - ring: constant, unless modified
    """
    rng = np.random.default_rng(seed)
    i = np.arange(n, dtype=float)

    # X axis for metadata
    gap = 0.05 * i           # 0.05 mm per sample
    idenergy = 900.0 + 0.2 * i  # 0.2 eV per sample

    # Peak shape (Gaussian) with optional slope and noise
    sigma = 6.5
    peak = np.exp(-0.5 * ((i - peak_idx) / sigma) ** 2) * 10.0
    y = peak + slope * (i - (n // 2))
    if noise > 0:
        y = y + noise * rng.standard_normal(n)

    ring = np.full(n, ring_val, dtype=float)

    df = pd.DataFrame(
        {
            "intensity": y.astype(float),
            "gap": gap.astype(float),
            "idenergy": idenergy.astype(float),
            "ring": ring.astype(float),
        }
    )
    return df


class TestAnalyzerStrategyParity(unittest.TestCase):
    def setUp(self):
        # Two representative datasets:
        # A) clean, sharp peak (exact argmax parity)
        self.df_clean = _mk_df(n=301, peak_idx=180, slope=0.0, noise=0.0)
        # B) gentle slope + light noise (COG + smoothing parity)
        self.df_slope = _mk_df(n=401, peak_idx=245, slope=0.01, noise=0.05, seed=77)

    # --- Helpers -------------------------------------------------------------

    def _assert_close(self, a, b, atol=1e-6, msg=""):
        self.assertTrue(abs(a - b) <= atol, msg or f"{a} !~= {b} (atol={atol})")

    def _energy_step(self, df):
        # max step from metadata (used to set a meaningful tolerance)
        e = df["idenergy"].to_numpy()
        if len(e) < 2:
            return 0.0
        return float(np.max(np.abs(np.diff(e))))

    # --- DEFAULT (argmax) ----------------------------------------------------

    def test_parity_default_clean(self):
        df = self.df_clean.copy()
        ha_legacy = HarmonicAnalyzer(debug=False, max_finder_method=MaxFinderMethod.DEFAULT)
        _data_L, gap_L, E_L = ha_legacy.find_maximum_default(
            df, "intensity", "gap", "idenergy", "ring", "clean"
        )

        ha_adapter = HarmonicAnalyzer(debug=False, max_finder_method=MaxFinderMethod.DEFAULT)
        _data_A, gap_A, E_A = ha_adapter.analyze(
            df, "intensity", "gap", "idenergy", "ring", "clean",
            scale_factor=50, fullwidth=1.0
        )

        self._assert_close(gap_L, gap_A, atol=1e-9, msg="DEFAULT: gap mismatch")
        self._assert_close(E_L, E_A, atol=1e-9, msg="DEFAULT: energy mismatch")

    # --- GAUSSIAN (legacy: upsample + gaussian_filter1d) ---------------------

    def test_parity_gaussian_clean(self):
        df = self.df_clean.copy()
        sf = 100
        fw = 1.0
        print("test_parity_gaussian_clean: max_finder_method=MaxFinderMethod.GAUSSIAN -> find_maximum_gaussian_convolved()")
        # Legacy path
        ha_legacy = HarmonicAnalyzer(debug=False, max_finder_method=MaxFinderMethod.GAUSSIAN)
        _data_L, gap_L, E_L = ha_legacy.find_maximum_gaussian_convolved(
            df, "intensity", "gap", "idenergy", "ring", "clean",
            scale_factor=sf, fullwidth=fw, convolution_kernel=None
        )

        print("test_parity_gaussian_clean: max_finder_method=MaxFinderMethod.GAUSSIAN -> analyze()")
        # Adapter path
        ha_adapter = HarmonicAnalyzer(debug=False, max_finder_method=MaxFinderMethod.GAUSSIAN)
        _data_A, gap_A, E_A = ha_adapter.analyze(
            df, "intensity", "gap", "idenergy", "ring", "clean",
            scale_factor=sf, fullwidth=fw
        )

        e_step = self._energy_step(df)
        self._assert_close(gap_L, gap_A, atol=1e-9, msg="GAUSSIAN: gap mismatch")
        # Legacy does fractional index + energy-index offset; allow sub-step wiggle
        self._assert_close(E_L, E_A, atol=max(1e-9, 0.25 * e_step), msg="GAUSSIAN: energy mismatch")

    # --- CUSTOM (legacy: upsample + np.convolve with user kernel) -----------

    def test_parity_custom_kernel(self):
        df = self.df_clean.copy()
        sf = 80
        k = np.hanning(41)  # any odd-length kernel; legacy normalizes internally

        # Legacy path
        ha_legacy = HarmonicAnalyzer(debug=False, max_finder_method=MaxFinderMethod.CUSTOM)
        _data_L, gap_L, E_L = ha_legacy.find_maximum_custom_convolved(
            df, "intensity", "gap", "idenergy", "ring", "clean",
            scale_factor=sf, fullwidth=None, convolution_kernel=k
        )

        # Adapter path
        ha_adapter = HarmonicAnalyzer(debug=False, max_finder_method=MaxFinderMethod.CUSTOM)
        _data_A, gap_A, E_A = ha_adapter.analyze(
            df, "intensity", "gap", "idenergy", "ring", "clean",
            scale_factor=sf, fullwidth=1.0, convolution_kernel=k
        )

        e_step = self._energy_step(df)
        self._assert_close(gap_L, gap_A, atol=1e-9, msg="CUSTOM: gap mismatch")
        self._assert_close(E_L, E_A, atol=max(1e-9, 0.25 * e_step), msg="CUSTOM: energy mismatch")


if __name__ == "__main__":
    unittest.main(verbosity=2)

