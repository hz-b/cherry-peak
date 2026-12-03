from __future__ import annotations

import argparse
import os
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Optional, TextIO

import numpy as np

from .kernels import make_kernel
from .strategies import (
    BUILTIN_METHODS,
    DEFAULT_SCALE_FACTOR,
    METHOD_ALIASES,
    _make_external_strategy,
    make_strategy,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cherry-peak-max",
        description="Read whitespace-separated y or x y rows from stdin and print peak_x peak_y.",
    )
    builtins = ", ".join(sorted(BUILTIN_METHODS))
    parser.add_argument("--method", default="convolution", metavar="NAME",
                        help=f"peak finder ({builtins}, or an external name; default: convolution)")
    parser.add_argument("--scale-factor", type=int, default=argparse.SUPPRESS,
                        help=f"subdivisions per measured interval (built-in default: {DEFAULT_SCALE_FACTOR}). "
                             "External finders can supply their own default.")
    parser.add_argument("--window", type=int, help="center-of-gravity window in original samples")
    group = parser.add_argument_group("kernel options (widths in original samples)")
    group.add_argument("--kernel", choices=("gaussian", "boxcar", "mexican_hat",
                                           "pearson_vi", "pearson_vii", "custom"),
                       help="convolution or cross-correlation kernel (default: gaussian)")
    group.add_argument("--kernel-file", type=Path, metavar="PATH",
                       help="read one custom coefficient per line (implies --kernel custom)")
    group.add_argument("--sigma", type=float, help="Gaussian or Mexican hat sigma "
                       "(Gaussian default: 6%% of row count, minimum 1)")
    group.add_argument("--length", type=int, help="built-in kernel length in original samples")
    group.add_argument("--width", type=int, help="boxcar width")
    group.add_argument("--fwhm", type=float, help="Pearson VII full width at half maximum")
    group.add_argument("--m", type=float, help="Pearson VII shape parameter")
    group.add_argument("--alpha", type=float, help="Pearson VI alpha")
    group.add_argument("--beta", type=float, help="Pearson VI beta")
    group.add_argument("--orientation", choices=("left", "right"), help="Pearson VI tail direction")
    group.add_argument("--scale", type=float, help="Pearson VI scale in original samples")
    return parser


def _rows(stream: TextIO) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="loadtxt: input contained no data")
        data = np.loadtxt(stream, ndmin=2)
    if not data.size:
        raise ValueError("empty input")
    return data


def _read_scan(stream: TextIO) -> tuple[np.ndarray, np.ndarray]:
    data = _rows(stream)
    if data.shape[1] == 1:
        return np.arange(len(data), dtype=float), data[:, 0]
    if data.shape[1] == 2:
        return data[:, 0], data[:, 1]
    raise ValueError("expected one signal column or two columns (x y)")


def _finder(method, kernel, kernel_file, window, scale_factor=None, **shape):
    if method in METHOD_ALIASES:
        raise ValueError(f"Use --method {METHOD_ALIASES[method]} for {method!r}")
    options = {} if scale_factor is None else {"scale_factor": scale_factor}
    parameters = {name: value for name, value in shape.items() if value is not None}
    if method not in BUILTIN_METHODS:
        unsupported = kernel is not None or kernel_file is not None or window is not None or bool(parameters)
        return _make_external_strategy(method, unsupported, **options)
    if kernel_file is not None:
        with kernel_file.open(encoding="utf-8") as stream:
            coefficients = _rows(stream)
        if coefficients.shape[1] != 1:
            raise ValueError("kernel file requires one coefficient per line")
        parameters["coefficients"] = coefficients[:, 0]
        kernel = kernel or "custom"

    selected = None
    if kernel or parameters:
        selected = make_kernel(kernel or "gaussian", **parameters)
    return make_strategy(method, kernel=selected, window=window, **options)


def _run(argv: Optional[Sequence[str]]) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        finder = _finder(**vars(args))
        x, y = _read_scan(sys.stdin)
        peak = finder.find_max(x, y)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    try:
        print(peak.peak_x, peak.peak_y, flush=True)
    except OSError as exc:
        # A failed stdout flush can be retried during interpreter shutdown.
        if sys.stdout is sys.__stdout__ and sys.stdout is not None:
            with open(os.devnull, "w", encoding="utf-8") as sink:
                os.dup2(sink.fileno(), sys.stdout.fileno())
        print(f"cherry-peak-max: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Read a scan from stdin and print its peak position and height."""
    try:
        return _run(argv)
    except KeyboardInterrupt:
        print("cherry-peak-max: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
