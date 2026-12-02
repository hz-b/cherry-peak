"""Sub-sample energy localization on short synthetic HASMI scans."""

import os
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from cherry_peak import HarmonicAnalyzer, MaxFinderMethod


class TestHasmiGaussianEnergy(unittest.TestCase):
    @patch.dict(os.environ, {"HASMI_PLOT": "0"})
    def test_reused_analyzer_applies_current_gaussian_width(self):
        rows = np.arange(31)
        scan = pd.DataFrame({"energy": 2000.0 + rows, "gap": 15.0 + 0.008 * rows,
                             "intensity": 0.0, "ring": 1.0})
        scan.loc[7, "intensity"] = 10.0
        scan.loc[19:23, "intensity"] = 6.0
        analyzer = HarmonicAnalyzer(max_finder_method=MaxFinderMethod.GAUSSIAN)
        for width, expected_ev in ((0.2, 2007.0), (2.0, 2021.0)):
            with self.subTest(fullwidth=width):
                _, _, found_ev = analyzer.analyze(
                    scan, "intensity", "gap", "energy", "ring", "synthetic", fullwidth=width,
                )
                self.assertAlmostEqual(found_ev, expected_ev, delta=0.02)

    @patch.dict(os.environ, {"HASMI_PLOT": "0"})
    def test_fractional_energy_in_both_scan_directions(self):
        # Model a local linear calibration and four 1 µm encoder counts per row.
        offset_um = 4 * np.arange(-15, 16)
        gap_mm = (15000 + offset_um) / 1000
        for center_ev, counts_per_ev in ((2010.0, 6), (9990.0, 10)):
            step_ev = 4 / counts_per_ev
            energy = center_ev + offset_um / counts_per_ev
            for peak_offset_rows in (-2.37, 3.37):
                peak_ev = center_ev + peak_offset_rows * step_ev
                sigma_ev = 2 * step_ev
                intensity = np.exp(-0.5 * ((energy - peak_ev) / sigma_ev) ** 2)
                data = pd.DataFrame({"energy": energy, "gap": gap_mm,
                                     "intensity": intensity, "ring": 1.0})
                for order in (1, -1):
                    with self.subTest(center_ev=center_ev, peak=peak_ev, order=order):
                        analyzer = HarmonicAnalyzer(max_finder_method=MaxFinderMethod.GAUSSIAN)
                        _, _, found_ev = analyzer.analyze(
                            data.iloc[::order], "intensity", "gap", "energy", "ring", "synthetic",
                        )
                        # Two default working-grid steps. Rounding the peak to
                        # an encoder count would miss by 0.12 scan steps here.
                        self.assertAlmostEqual(found_ev, peak_ev, delta=0.02 * step_ev)
