"""The public stdin/stdout contract of cherry-peak-max."""
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from cherry_peak.cli import main


class TestPeakCLI(unittest.TestCase):
    def run_cli(self, data, *args):
        out = io.StringIO()
        err = io.StringIO()
        with patch("sys.stdin", io.StringIO(data)), redirect_stdout(out), redirect_stderr(err):
            try:
                status = main(list(args))
            except SystemExit as exc:
                status = exc.code
        return status, out.getvalue(), err.getvalue()

    def test_default_prints_two_numeric_fields_for_one_column_input(self):
        status, output, err = self.run_cli("# signal\n0\n0\n8\n0\n0\n")
        self.assertEqual(status, 0, err)
        self.assertEqual(len(output.splitlines()), 1)
        x, y = map(float, output.split())
        self.assertAlmostEqual(x, 2)
        self.assertGreater(y, 0)
        self.assertLess(y, 8)

    def test_custom_correlation_reads_coefficients_and_descending_xy(self):
        with tempfile.TemporaryDirectory() as tmp:
            coeffs = Path(tmp) / "reference.txt"
            coeffs.write_text("1\n2\n1\n", encoding="utf-8")
            status, output, err = self.run_cli(
                "904 0\n902 0\n900 8\n898 0\n896 0\n", "--method", "xcorr", "--kernel-file", str(coeffs), "--scale-factor", "1")
        self.assertEqual(status, 0, err)
        self.assertEqual(len(output.splitlines()), 1)
        x, y = map(float, output.split())
        self.assertAlmostEqual(x, 900)
        self.assertAlmostEqual(y, 4)

    def test_builtin_kernel_options_reach_the_finder(self):
        cases = (("boxcar", "--width", "3"),
                 ("mexican_hat", "--sigma", "1"),
                 ("pearson_vi", "--alpha", "3", "--beta", "2", "--scale", "1"),
                 ("pearson_vii", "--fwhm", "3", "--m", "2"))
        for kernel, *settings in cases:
            with self.subTest(kernel=kernel):
                status, output, err = self.run_cli(
                    "0\n0\n0\n8\n0\n0\n0\n", "--kernel", kernel,
                    "--scale-factor", "3", *settings)
                self.assertEqual(status, 0, err)
                x, y = map(float, output.split())
                self.assertTrue(0 <= x <= 6)
                self.assertGreater(y, 0)

    def test_rejects_invalid_data_without_stdout_result(self):
        for data in ("", "0 1 2\n", "0 2\n1 3\n3 5\n", "0 3\n0 5\n", "1\nnan\n", "0 1\n2\n"):
            with self.subTest(data=data):
                status, output, err = self.run_cli(data)
                self.assertNotEqual(status, 0)
                self.assertEqual(output, "")
                self.assertTrue(err.strip())

    def test_ctrl_c_while_reading_stdin(self):
        with patch("cherry_peak.cli._read_scan", side_effect=KeyboardInterrupt):
            status, output, err = self.run_cli("")
        self.assertEqual(status, 130)
        self.assertEqual(output, "")
        self.assertEqual(err.strip(), "cherry-peak-max: interrupted")

    def test_output_error(self):
        class ClosedPipe(io.StringIO):
            def flush(self):
                raise BrokenPipeError("broken pipe")

        stdin = patch("sys.stdin", io.StringIO("1\n"))
        with stdin, redirect_stdout(ClosedPipe()), redirect_stderr(io.StringIO()) as err:
            status = main(["--method", "argmax"])
        self.assertEqual(status, 1)
        self.assertEqual(err.getvalue().strip(), "cherry-peak-max: broken pipe")

    def test_rejects_invalid_option_combinations(self):
        for args in (("--method", "center_of_gravity"), ("--method", "cross_correlation"),
                     ("--method", "autocorr"), ("--method", "argmax", "--kernel", "gaussian"),
                     ("--sigma", "0"), ("--scale-factor", "0")):
            with self.subTest(args=args):
                status, output, err = self.run_cli("1\n2\n1\n", *args)
                self.assertNotEqual(status, 0)
                self.assertEqual(output, "")
                self.assertTrue(err.strip())

    def test_irregular_grid_is_rejected_after_a_large_coordinate_offset(self):
        for origin in (0, 10**15):
            for offsets in (
                (0, 0.125, 1.5, 2.25),
                (2.25, 1.5, 0.125, 0),
                (0, 0.125, 0.25, 0.375, 0.75, 1.125, 1.5),
            ):
                with self.subTest(origin=origin, offsets=offsets):
                    data = "".join(f"{origin + dx:.3f} 1\n" for dx in offsets)
                    status, output, err = self.run_cli(data, "--method", "argmax")
                    self.assertNotEqual(status, 0)
                    self.assertEqual(output, "")
                    self.assertIn("uniformly spaced", err)

    def test_uniform_decimal_grid_survives_coordinate_rounding(self):
        # At this origin a nominal 0.3 step rounds to intervals of 0.25 or 0.375.
        x = [10**15 + i * 0.3 for i in range(7)]
        rows = [f"{coordinate:.3f} {int(i == 3)}\n" for i, coordinate in enumerate(x)]
        for order in (1, -1):
            status, output, err = self.run_cli("".join(rows[::order]), "--method", "argmax")
            self.assertEqual(status, 0, err)
            self.assertEqual(tuple(map(float, output.split())), (x[3], 1.0))

    def test_cog_interpolates_opposite_large_finite_readings(self):
        status, output, err = self.run_cli("1e308\n-1.2e308\n1.6e308\n", "--method", "cog")
        self.assertEqual(status, 0, err)
        position, height = map(float, output.split())
        self.assertAlmostEqual(position, 43 / 38)
        self.assertAlmostEqual(height / 1e308, -79 / 95)
