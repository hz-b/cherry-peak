"""Public registration, discovery, failure recovery and peak coordinates."""
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np
import pandas as pd

from cherry_peak import (
    HarmonicAnalyzer,
    available_strategies,
    make_kernel,
    make_strategy,
    register_strategy,
)
from cherry_peak.cli import main
from cherry_peak.extensions import StrategyExtensionError, StrategyExtensionLoader
from cherry_peak.strategies import ArgmaxStrategy

ENV = "CHERRY_PEAK_STRATEGY_PATH"
BUILTINS = ["argmax", "cog", "convolution", "xcorr"]
EXAMPLE = Path(__file__).resolve().parents[1] / "examples/strategies/absolute_peak.py"
HEADER = ("from cherry_peak import register_strategy\n"
          "from cherry_peak.strategies import ArgmaxStrategy\n")


def extension(name, body=""):
    return HEADER + f"@register_strategy\nclass Finder(ArgmaxStrategy):\n    name = {name!r}\n" + body


class TestExtensions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, {ENV: str(self.root)})
        env.start()
        self.addCleanup(env.stop)
        loader = patch("cherry_peak.strategies._extension_loader", StrategyExtensionLoader())
        loader.start()
        self.addCleanup(loader.stop)
        import_hooks = patch.object(sys, "meta_path", sys.meta_path.copy())
        import_hooks.start()
        self.addCleanup(import_hooks.stop)
        before = set(sys.modules)
        self.addCleanup(self.drop_modules, before)

    @staticmethod
    def drop_modules(before):
        for name in set(sys.modules) - before:
            if name.startswith("_cherry_peak_strategies_"):
                del sys.modules[name]

    def write(self, name, source):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
        return path

    def cli(self, *args, data="0\n1\n0\n"):
        out, err = io.StringIO(), io.StringIO()
        with patch("sys.stdin", io.StringIO(data)), redirect_stdout(out), redirect_stderr(err):
            try:
                status = main(list(args))
            except SystemExit as exc:
                status = exc.code
        return status, out.getvalue(), err.getvalue()

    def test_empty_path_and_direct_registration(self):
        class Local(ArgmaxStrategy):
            name = "local"

        self.assertIs(register_strategy(Local), Local)
        for value in (None, "", os.pathsep):
            if value is None:
                os.environ.pop(ENV)
            else:
                os.environ[ENV] = value
            self.assertEqual(available_strategies(), BUILTINS)

    def test_ordinary_import_and_builtin_lookup_skip_bad_extension(self):
        self.write("bad.py", "raise RuntimeError('broken module')\n")
        result = subprocess.run(
            [sys.executable, "-c", "from cherry_peak import make_strategy; make_strategy('center_of_gravity')"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))
        status, out, err = self.cli("--method", "site")
        self.assertEqual((status, out), (2, ""))
        self.assertIn("bad.py", err)
        self.assertIn("broken module", err)

    def test_packages_helpers_and_duplicate_paths(self):
        for directory in ("first", "second"):
            self.write(f"{directory}/_values.py", f"NAME = '{directory}'\n")
            self.write(f"{directory}/pkg/__init__.py", "from .finder import Finder\n")
            self.write(f"{directory}/pkg/finder.py", "from .._values import NAME\n" + HEADER +
                       "@register_strategy\nclass Finder(ArgmaxStrategy):\n    name = NAME\n")
        self.write("first/a.py", "from .z import Finder\n")
        self.write("first/z.py", extension("sibling"))
        self.write("second/.hidden.py", "raise AssertionError()\n")
        self.write("second/unused/no_init.py", "raise AssertionError()\n")
        # Two spellings reach the same folder on systems that restrict symlinks.
        os.environ[ENV] = os.pathsep.join(str(self.root / n) for n in ("first", "first/../first", "second"))
        names = sorted(BUILTINS + ["first", "second", "sibling"])
        self.assertEqual(available_strategies(), names)
        self.assertIsNot(make_strategy("second"), make_strategy("second"))
        os.environ[ENV] = ""
        self.assertEqual(available_strategies(), names)

    def test_discovery_errors_identify_source(self):
        cases = [
            (extension("argmax"), "reserved"),
            (extension("cross_correlation"), "reserved"),
            (extension("autocorr"), "reserved"),
            (extension("not-valid"), "valid strategy name"),
            (extension("with_args", "    def __init__(self, value): pass\n"), "without arguments"),
            (HEADER + "@register_strategy\nclass Child(ArgmaxStrategy): pass\n", "own valid"),
            (HEADER + "@register_strategy\nclass Wrong: pass\n", "concrete"),
            ("from cherry_peak import MaxFinderStrategy\n" + HEADER +
             "@register_strategy\nclass Abstract(MaxFinderStrategy): name='x'\n", "concrete"),
            ("from cherry_peak import available_strategies\navailable_strategies()\n", "Recursive"),
        ]
        for source, message in cases:
            with self.subTest(message=message):
                self.write("bad.py", source)
                with self.assertRaisesRegex(ValueError, "bad.py") as ctx:
                    available_strategies()
                self.assertIn(message, str(ctx.exception))

    def test_duplicate_names_and_ambiguous_modules(self):
        self.write("a.py", extension("same"))
        b = self.write("b.py", extension("same"))
        with self.assertRaisesRegex(ValueError, "Duplicate") as ctx:
            available_strategies()
        for name in ("a.py", "b.py"):
            self.assertIn(name, str(ctx.exception))
        b.unlink()
        self.write("a/__init__.py", "raise AssertionError('must detect ambiguity first')\n")
        with self.assertRaisesRegex(ValueError, "Both .*a.py.* and .*a"):
            available_strategies()

    def test_nested_import_rejects_module_and_package_and_retries(self):
        self.write("site/__init__.py", "from .finder import Finder\n")
        module = self.write("site/finder.py", extension("nested"))
        package = self.write("site/finder/__init__.py", "raise AssertionError('ambiguous import ran')\n")
        with self.assertRaisesRegex(ValueError, "Both") as caught:
            available_strategies()
        for path in (module, package):
            self.assertIn(str(path), str(caught.exception))
        package.unlink()
        self.assertEqual(make_strategy("nested").name, "nested")

    def test_lazy_relative_import_checks_both_sources_after_another_batch_fails(self):
        body = ("    def find_max(self, x, y):\n"
                "        from .helper import transform\n"
                "        return super().find_max(x, transform(y))\n")
        self.write("site/__init__.py", extension("lazy", body))
        module = self.write("site/helper.py", "def transform(y): return -y\n")
        package = self.write("site/helper/__init__.py", "raise AssertionError('ambiguous import ran')\n")
        finder = make_strategy("lazy")
        self.write("other/bad.py", "raise ValueError('bad batch')\n")
        os.environ[ENV] = str(self.root / "other")
        with self.assertRaisesRegex(ValueError, "bad batch"):
            available_strategies()
        x, y = np.arange(3), np.array([0, -5, 0])
        with self.assertRaisesRegex(ValueError, "Both") as caught:
            finder.find_max(x, y)
        for path in (module, package):
            self.assertIn(str(path), str(caught.exception))
        package.unlink()
        self.assertEqual(finder.find_max(x, y).peak_x, 1)

    def test_unreadable_package_can_be_retried(self):
        initializer = self.write("pkg/__init__.py", extension("site"))
        original_stat = Path.stat

        def guarded_stat(path, *args, **kwargs):
            if path == initializer:
                raise PermissionError(13, "Permission denied", str(path))
            return original_stat(path, *args, **kwargs)

        with patch.object(Path, "stat", guarded_stat), self.assertRaisesRegex(ValueError, "Permission denied") as caught:
            available_strategies()
        self.assertIn(str(initializer), str(caught.exception))
        self.assertEqual(make_strategy("site").name, "site")

    def test_failed_batch_and_same_size_repair(self):
        self.write("old/a.py", extension("old"))
        os.environ[ENV] = str(self.root / "old")
        make_strategy("old")
        self.write("good/b.py", extension("new"))
        self.write("bad/b.py", "from ._helper import NAME\n" + extension("other"))
        source = "NAME = 1 / 0\n"
        helper = self.write("bad/_helper.py", source)
        timestamp = helper.stat().st_mtime_ns
        os.environ[ENV] = os.pathsep.join(str(self.root / n) for n in ("good", "bad"))
        with self.assertRaisesRegex(ValueError, "division by zero"):
            make_strategy("old")
        os.environ[ENV] = ""
        self.assertEqual(available_strategies(), sorted(BUILTINS + ["old"]))
        helper.write_text(source.replace("/ 0", "/ 1"), encoding="utf-8")
        os.utime(helper, ns=(timestamp, timestamp))
        os.environ[ENV] = os.pathsep.join(str(self.root / n) for n in ("good", "bad"))
        self.assertEqual(available_strategies(), sorted(BUILTINS + ["old", "new", "other"]))

    def test_interrupted_discovery_is_retryable(self):
        self.write("a.py", extension("good"))
        path = self.write("b.py", "raise KeyboardInterrupt\n")
        self.assertEqual(self.cli("--method", "good")[0], 130)
        with self.assertRaises(KeyboardInterrupt):
            available_strategies()
        path.unlink()
        self.assertIn("good", available_strategies())

    def test_concurrent_discovery_runs_module_once(self):
        self.write("a.py", "from pathlib import Path\n"
                   "with Path(__file__).with_suffix('.count').open('a') as f: f.write('x')\n" +
                   extension("good"))
        with ThreadPoolExecutor(max_workers=8) as pool:
            lists = list(pool.map(lambda _: available_strategies(), range(16)))
        self.assertTrue(all(names == sorted(BUILTINS + ["good"]) for names in lists))
        self.assertEqual((self.root / "a.count").read_text(), "x")

    def test_broken_constructor_leaves_registry_available(self):
        self.write("bad.py", extension("bad", "    def __init__(self): raise RuntimeError('broken')\n"))
        self.write("ok.py", extension("ok"))
        self.assertIn("bad", available_strategies())
        with self.assertRaisesRegex(ValueError, "bad.*broken"):
            make_strategy("bad")
        self.assertEqual(make_strategy("ok").name, "ok")

    def test_worker_lookups_time_out_during_discovery(self):
        started = Event()
        worker_finished = Event()

        def wait_for_worker(_root):
            started.set()
            # A broken lookup must still let the test finish.
            worker_finished.wait(timeout=3)
            return ["site"]

        self.write("site.py", extension("site"))
        timeout = patch("cherry_peak.strategies._DISCOVERY_WAIT_SECONDS", 0.05)
        pause = patch("cherry_peak.extensions._entries", side_effect=wait_for_worker)
        with timeout, pause, ThreadPoolExecutor(max_workers=1) as pool:
            loading = pool.submit(available_strategies)
            try:
                self.assertTrue(started.wait(timeout=3))
                for lookup, args in ((available_strategies, ()), (make_strategy, ("site",))):
                    with self.assertRaisesRegex(StrategyExtensionError, "Timed out .*waiting for strategy discovery"):
                        lookup(*args)
            finally:
                worker_finished.set()
            self.assertIn("site", loading.result(timeout=3))
        self.assertEqual(make_strategy("site").name, "site")

    def test_worker_import_registers_finder_after_retry(self):
        self.write("entry.py", "from concurrent.futures import ThreadPoolExecutor\n"
                   "from importlib import import_module\n"
                   "with ThreadPoolExecutor(max_workers=1) as pool:\n"
                   "    pool.submit(import_module, '._finder', __package__).result()\n")
        self.write("_finder.py", extension("worker_peak"))
        broken = self.write("z.py", "raise RuntimeError('broken module')\n")
        with self.assertRaisesRegex(ValueError, "broken module"):
            available_strategies()
        broken.unlink()
        self.assertEqual(available_strategies(), sorted(BUILTINS + ["worker_peak"]))
        self.assertEqual(make_strategy("worker_peak").name, "worker_peak")

    def test_external_scale_factor_reaches_finder_in_python_and_cli(self):
        self.write("filtered.py", "from cherry_peak import make_strategy\n" + extension("filtered",
                   "    def __init__(self, *, scale_factor=2):\n"
                   "        self.filter = make_strategy('convolution', scale_factor=scale_factor)\n"
                   "    def find_max(self, x, y): return self.filter.find_max(x, y)\n"))
        x, y = np.arange(3), np.array([0, 1, 0])
        for scale, options, args in ((2, {}, []), (5, {"scale_factor": 5}, ["--scale-factor", "5"]),
                                     (1000, {"scale_factor": 1000}, ["--scale-factor", "1000"])):
            with self.subTest(scale=scale):
                expected = make_strategy("convolution", scale_factor=scale).find_max(x, y)
                result = make_strategy("filtered", **options).find_max(x, y)
                self.assertEqual(result.extra["scale_factor"], scale)
                self.assertEqual(result.peak_y, expected.peak_y)
                self.assertEqual(self.cli("--method", "filtered", *args),
                                 (0, f"{expected.peak_x} {expected.peak_y}\n", ""))
        for invalid in (0, -1, True, 2.5, None):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "positive integer"):
                make_strategy("filtered", scale_factor=invalid)
        status, out, err = self.cli("--method", "filtered", "--scale-factor", "0")
        self.assertEqual((status, out), (2, ""))
        self.assertIn("positive integer", err)

    @unittest.skipUnless(sys.version_info >= (3, 14), "requires Python 3.14 deferred annotations")
    def test_constructor_annotation_can_use_a_type_checking_only_name(self):
        self.write("typed.py", "from typing import TYPE_CHECKING\n"
                   "if TYPE_CHECKING:\n    from pathlib import Path\n" + extension("typed",
                   "    def __init__(self, *, calibration: Path | None = None, scale_factor=2):\n"
                   "        self.scale_factor = scale_factor\n"))
        self.assertEqual(make_strategy("typed").scale_factor, 2)
        self.assertEqual(make_strategy("typed", scale_factor=5).scale_factor, 5)

    def test_scale_factor_constructor_error_is_reported_with_its_cause(self):
        self.write("broken.py", extension("broken",
                   "    def __init__(self, **options):\n"
                   "        if 'scale_factor' in options: raise TypeError('bad calibration')\n"))
        with self.assertRaisesRegex(ValueError, "Cannot construct strategy 'broken'.*bad calibration"):
            make_strategy("broken", scale_factor=5)

    def test_options_and_unknown_name_errors(self):
        shutil.copy(EXAMPLE, self.root)
        self.assertEqual(make_strategy("absolute_peak", kernel=None, window=None).name, "absolute_peak")
        with self.assertRaisesRegex(ValueError, "absolute_peak.*does not accept scale_factor"):
            make_strategy("absolute_peak", scale_factor=1000)
        for options in ({"kernel": make_kernel("gaussian")}, {"window": 2}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "absolute_peak"):
                make_strategy("absolute_peak", **options)
        for option in (("--scale-factor", "1000"), ("--window", "3"), ("--kernel", "boxcar"),
                       ("--sigma", "1"), ("--kernel-file", str(self.root / "missing"))):
            status, out, err = self.cli("--method", "absolute_peak", *option)
            self.assertEqual((status, out), (2, ""))
            self.assertIn("External method 'absolute_peak'", err)
        with self.assertRaisesRegex(ValueError, "unknown_site.*Available: absolute_peak, argmax"):
            make_strategy("unknown_site")
        os.environ[ENV] = str(self.root / "missing")
        status, out, err = self.cli("--method", "absolute_peak")
        self.assertEqual((status, out), (2, ""))
        self.assertIn(os.environ[ENV], err)

    def test_example_with_cli_and_analyzer_in_both_directions(self):
        shutil.copy(EXAMPLE, self.root)
        finder = make_strategy("absolute_peak")
        scan = pd.DataFrame({"energy": [900, 902, 904, 906, 908], "signal": [0, -8, -8, 0, 3],
                             "ring": 1.0, "gap": [6.0, 6.1, 6.2, 6.3, 6.4]})
        analyzer = HarmonicAnalyzer()
        analyzer.set_max_strategy(finder)
        for direction, row, gap in ((1, 1.5, 6.1), (-1, 2.5, 6.2)):
            data = scan.iloc[::direction]
            peak = finder.find_max(data.energy.to_numpy(), data.signal.to_numpy())
            self.assertEqual((peak.peak_x, peak.peak_y, peak.method), (903.0, 8.0, "absolute_peak"))
            self.assertEqual((peak.peak_index, peak.extra["fractional_index"]), (int(row), row))
            self.assertEqual(analyzer.analyze(data, "signal", "gap", "energy", "ring", "demo")[1:], (gap, 903))
            lines = data[["energy", "signal"]].to_csv(index=False, header=False, sep=" ")
            result = subprocess.run([sys.executable, "-m", "cherry_peak.cli", "--method", "absolute_peak"],
                                    input=lines, capture_output=True, text=True, check=False)
            self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "903.0 8.0\n", ""))

        data = scan.iloc[:4].iloc[::-1].copy()
        data["signal"] = [-8, 0, 0, -8]
        self.assertEqual(finder.find_max(data.energy.to_numpy(), data.signal.to_numpy()).peak_x, 900)
        self.assertEqual(analyzer.analyze(data, "signal", "gap", "energy", "ring", "tie")[2], 906)
        with self.assertRaisesRegex(ValueError, "uniformly spaced"):
            finder.find_max(np.array([900, 902, 905]), np.array([0, 8, 0]))
