"""cherry-peak must work with numpy, pandas and scipy only: no EPICS, no kiwi-scan."""

import contextlib
import io
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

from cherry_peak import utils

MODULES = [
    "cherry_peak",
    "cherry_peak.datamodels",
    "cherry_peak.ha_core",
    "cherry_peak.kernels",
    "cherry_peak.strategies",
    "cherry_peak.utils",
]
BLOCKED = ["kiwi_scan", "seq_quince", "epics", "matplotlib", "yaml"]


class TestDependencies(unittest.TestCase):
    def test_imports_without_beamline_packages(self):
        # A None entry in sys.modules makes "import <name>" raise ImportError.
        code = (
            "import sys\n"
            f"sys.modules.update(dict.fromkeys({BLOCKED!r}))\n"
            f"import {', '.join(MODULES)}\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class TestDebugPlotIsOptional(unittest.TestCase):
    def setUp(self):
        self.series = (np.arange(5.0), "series", 1, 0.0)

    def test_without_plot_no_plotter_is_needed(self):
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            utils.debug_arrays_info(self.series, plot=False)
        self.assertIn("Debugging series Information", stdout.getvalue())

    def test_plot_is_skipped_when_kiwi_scan_is_missing(self):
        blocked = {"kiwi_scan": None, "kiwi_scan.plotter": None}
        quiet = contextlib.redirect_stdout(io.StringIO())
        expect_warning = self.assertLogs("cherry_peak.utils", level="WARNING")
        with patch.dict(sys.modules, blocked), quiet, expect_warning as logs:
            utils.debug_arrays_info(self.series, plot=True)
        self.assertIn("cherry-peak[plot]", logs.output[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
