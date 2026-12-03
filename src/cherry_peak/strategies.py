""" Peak finders for uniformly spaced one-dimensional scan data. """
from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from enum import Enum
from math import fsum
from threading import RLock, current_thread

import numpy as np
from scipy.signal import choose_conv_method, convolve

from . import utils
from .datamodels import MaxResult
from .extensions import (
    StrategyExtensionError,
    StrategyExtensionLoader,
    _constructor_signature,
)
from .kernels import Kernel, _positive_int, _sample_kernel_for_scan, make_kernel

DEFAULT_SCALE_FACTOR = 1000


def _plots_enabled(debug_flag: bool) -> bool:
    """ Preserve the HarmonicAnalyzer environment override. """
    env = os.getenv("HASMI_PLOT", "").strip()
    return env.lower() not in ("0", "false", "no") if env else bool(debug_flag)


class MaxFinderMethod(Enum):
    """ Available peak finding methods """
    DEFAULT = 'default'
    GAUSSIAN = 'gaussian'
    CUSTOM = 'custom'
    COG = 'cog'


class MaxFinderStrategy(ABC):
    """A configured finder. Input arrays are never modified."""
    name: str = "base"

    @abstractmethod
    def find_max(self, x: np.ndarray, y: np.ndarray) -> MaxResult:
        ...


def _uniformly_spaced(x: np.ndarray) -> bool:
    """
    Check whether scan positions are equally spaced, 
    allow differences caused by numerical floating  point precision
    """
    if x.size < 2:
        return x.size == 1 and bool(np.isfinite(x[0]))
    if x[-1] < x[0]:
        x = x[::-1]
    with np.errstate(invalid="ignore", over="ignore"):
        steps = np.diff(x)
        step = (x[-1] - x[0]) / (len(x) - 1)
    if not np.isfinite(step) or not np.all(steps > 0):
        return False
    if np.allclose(steps, step, rtol=1e-6, atol=0.0):
        return True
    # A measured interval is the difference of two rounded coordinates.
    # Together their half-ULP rounding errors can account for one ULP.
    magnitude = max(abs(x[0]), abs(x[-1]))
    resolution = magnitude - np.nextafter(magnitude, 0.0)
    if not np.allclose(steps, step, rtol=1e-6, atol=resolution):
        return False
    # Individually plausible rounding errors must also fit the same line.
    # Compare offsets to avoid rounding the expected positions onto x again.
    expected = step * np.arange(x.size)
    return bool(np.allclose(x - x[0], expected, rtol=1e-6, atol=resolution))


def _ascending_scan(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Smallest first"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.shape != x.shape or x.size == 0:
        raise ValueError("x and y must be nonempty one-dimensional arrays of equal length")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("x and y must contain only finite values")
    if len(x) == 1:
        return x, y, False

    descending = x[-1] < x[0]
    if descending:
        x, y = x[::-1], y[::-1]
    if not _uniformly_spaced(x):
        raise ValueError("x must be uniformly spaced and strictly ascending or descending")
    return x, y, descending


def _maximum(grid: np.ndarray, values: np.ndarray, roundoff: float = 0.0,
             fit_error: float = 0.0) -> tuple[float, float]:
    """ Locate the maximum on an ascending grid, with local parabolic refinement. """
    if not np.all(np.isfinite(values)):
        raise ValueError("computed peak response contains nonfinite values")
    return _locate_maximum(grid, values, np.max(values), roundoff, fit_error)


def _locate_maximum(grid, values, highest, roundoff=0.0, fit_error=0.0):
    """
    Return the peak position and height.

    If several points tie for the highest value, use the midpoint of the
    first group of consecutive tied points. For a single highest point,
    use its two neighbors to fit a parabola and estimate the peak between
    grid points. If either neighbor is missing or the fit is unusable,
    keep the original position and height.
    """
    maxima = np.flatnonzero(values >= highest - roundoff)
    first = int(maxima[0])
    if len(maxima) > 1:
        gaps = np.flatnonzero(np.diff(maxima) > 1)
        last = int(maxima[gaps[0]]) if gaps.size else int(maxima[-1])
        return float((grid[first] + grid[last]) / 2), float(highest)
    if first == 0 or first == len(values) - 1:
        return float(grid[first]), float(highest)
    if not np.isfinite(values[first - 1]) or not np.isfinite(values[first + 1]):
        return float(grid[first]), float(highest)

    # At a unique interior maximum both drops are positive. Subtracting the
    # center first keeps curvature independent of a constant signal offset.
    left_step, right_step = np.diff(grid[first - 1:first + 2])
    # A symmetric peak is exactly on the grid. A spurious sub-grid shift can
    # otherwise floor to the preceding detector row when mapping back to gap.
    if left_step == right_step and abs(values[first - 1] - values[first + 1]) <= fit_error:
        return float(grid[first]), float(highest)
    left_slope = (highest - values[first - 1]) / left_step
    right_slope = (values[first + 1] - highest) / right_step
    curvature = (right_slope - left_slope) / (left_step + right_step)
    slope = left_slope + curvature * left_step
    offset = -0.5 * slope / curvature if curvature else 0.0
    fitted_height = highest + 0.5 * slope * offset
    if not (-left_step <= offset <= right_step and np.isfinite(fitted_height)):
        return float(grid[first]), float(highest)
    return float(grid[first] + offset), float(fitted_height)


def _result(x, descending, position, height, method, score=None, **extra):
    """
    Build a peak result from its position on the low-to-high scan grid.

    The position can lie between two rows. Use it to calculate the peak's
    physical x value and the corresponding row in the original scan order.
    Store both with the peak height, method, and any extra details.
    """
    rows = np.arange(len(x))
    peak_x = float(np.interp(position, rows, x))
    row = len(x) - 1 - position if descending else position
    return MaxResult(int(np.floor(row)), peak_x, height, score, method,
                     dict(fractional_index=float(row), **extra))


class ArgmaxStrategy(MaxFinderStrategy):
    """ Locate maximum of y """
    name = "argmax"

    def find_max(self, x: np.ndarray, y: np.ndarray) -> MaxResult:
        x, y, descending = _ascending_scan(x, y)
        position, height = _maximum(np.arange(len(x), dtype=float), y)
        return _result(x, descending, position, height, self.name)


def _normalized_argmax(x: np.ndarray, y: np.ndarray) -> MaxResult:
    """ Argmax on analyzer data with missing rows from ring-current normalization. """
    if np.isinf(y).any():
        raise ValueError("normalized intensity contains infinite values")
    descending = x[0] > x[-1]
    if descending:
        x, y = x[::-1], y[::-1]
    position, height = _locate_maximum(np.arange(len(y)), y, np.nanmax(y))
    return _result(x, descending, position, height, ArgmaxStrategy.name)


class CenterOfGravityStrategy(MaxFinderStrategy):
    """ 
    Estimate the peak's center by giving stronger signals more weight. 
    """
    name = "center_of_gravity"

    def __init__(self, window: int | None = None):
        self.window = None if window is None else _positive_int(window, "window")

    def find_max(self, x: np.ndarray, y: np.ndarray) -> MaxResult:
        x, y, descending = _ascending_scan(x, y)
        rows = np.arange(len(y), dtype=float)
        amplitude = np.max(np.abs(y))
        scaled = y / amplitude if amplitude else y
        weights = np.maximum(scaled - np.percentile(scaled, 5), 0)
        if self.window is not None:
            center = int(np.argmax(y))
            start = max(0, center - self.window // 2)
            stop = min(len(y), center + (self.window + 1) // 2)
            weights[:start] = 0
            weights[stop:] = 0
        total = weights.sum()
        if total:
            position = float(np.dot(rows, weights) / total)
            position = float(np.clip(position, 0, len(y) - 1))
            height = float(np.interp(position, rows, y))
            if not np.isfinite(height):
                # The difference of two finite readings can overflow float64.
                height = float(np.interp(position, rows, scaled) * amplitude)
        else:
            position, height = _maximum(rows, y)
        return _result(x, descending, position, height, self.name)


def _in_range_response(signal, kernel, method):
    """ Slice the full zero-extended convolution at physical kernel alignment. """
    response = convolve(signal, kernel, mode="full", method=method)
    start = (len(kernel) - 1) // 2
    count = len(signal)
    if len(kernel) % 2:
        return np.arange(count, dtype=float), response[start:start + count]

    # A centered even-length kernel produces half-grid output coordinates.
    # Keep its actual samples and interpolate only the measured endpoints.
    segment = response[start:start + count + 1].copy()
    segment[0] = (response[start] + response[start + 1]) / 2
    if count == 1:
        return np.zeros(1), segment[:1]
    segment[-1] = (segment[-2] + segment[-1]) / 2
    grid = np.arange(count + 1, dtype=float) - 0.5
    grid[0], grid[-1] = 0, count - 1
    return grid, segment


def _centered_unimodal(values):
    """ Whether the samples are nonnegative, symmetric and rise to the center."""
    left = values[:(len(values) + 1) // 2]
    return (values[0] >= 0 and np.array_equal(values, values[::-1])
            and np.all(left[:-1] <= left[1:]))


def _response_at(signal, kernel, position):
    """ Accurately sum the overlap at one measured-domain response coordinate. """
    index = position + (len(kernel) - 1) / 2
    reverse = kernel[::-1]

    def at(index):
        start = max(0, index - len(kernel) + 1)
        stop = min(len(signal), index + 1)
        offset = len(kernel) - 1 - index + start
        return fsum(signal[start:stop] * reverse[offset:offset + stop - start])

    lower = int(index)
    if index == lower:
        return at(lower)
    # The two endpoints of an even kernel use half-grid interpolation.
    return (at(lower) + at(lower + 1)) / 2


def _positive_filter_plateau(signal, kernel):
    """ Locate an exact plateau when all positive taps fit inside a flat top. """
    top = signal.max()
    if top <= 0 or np.any(kernel < 0):
        return None
    taps = np.flatnonzero(kernel)
    first_tap, last_tap = taps[0], taps[-1]
    if len(taps) != last_tap - first_tap + 1:
        return None
    # A positive weighted mean reaches the signal maximum exactly where
    # every contributing sample has that value. Tiny Gaussian tails still
    # count even when their contribution is below floating-point precision.
    ends = np.flatnonzero(np.diff(signal == top, prepend=False, append=False))
    origin = (len(kernel) - 1) / 2
    for start, stop in ends.reshape(-1, 2):
        left = max(start + last_tap - origin, 0)
        right = min(stop - 1 + first_tap - origin, len(signal) - 1)
        if left <= right:
            return float((left + right) / 2), float(top * fsum(kernel))
    return None


def _local_responses(grid, response, signal, kernel, candidates):
    """ Recompute candidate windows without allowing a distant spike to enter their sums. """
    precise = response.astype(np.longdouble)
    width = len(kernel)
    padded = np.pad(signal.astype(np.longdouble), width - 1)
    weights = kernel.astype(np.longdouble)
    starts = grid[candidates] + (width - 1) / 2
    windows = starts.astype(np.intp)
    aligned = starts == windows
    for index in candidates[~aligned]:
        precise[index] = _response_at(signal, kernel, grid[index])

    # Assign a constant window in O(1). Evaluate the remaining consecutive
    # windows together so a flat background needs no per-sample dot products.
    changes = np.cumsum(np.diff(padded, prepend=padded[0]) != 0)
    indices, windows = candidates[aligned], windows[aligned]
    flat = changes[windows] == changes[windows + width - 1]
    precise[indices[flat]] = padded[windows[flat]] * weights.sum()
    windows, indices = windows[~flat], indices[~flat]
    for run in np.split(np.arange(len(indices)), np.flatnonzero(np.diff(windows) != 1) + 1):
        if run.size:
            section = padded[windows[run[0]]:windows[run[-1]] + width]
            precise[indices[run]] = np.convolve(section, weights, mode="valid")
    return precise


def _machine_epsilon(dtype):
    """ Return the gap above one in the precision used for the response. """
    one = np.dtype(dtype).type(1)
    return np.spacing(one)


def _filtered_maximum(grid, response, signal, kernel):
    # The signal is unit amplitude and the kernel has unit absolute sum.
    # Roundoff identifies candidates but cannot decide which of two peaks wins.
    error = 8 * _machine_epsilon(float)
    highest = response.max()
    candidates = np.flatnonzero(response >= highest - error)
    if candidates.size > 1:
        plateau = _positive_filter_plateau(signal, kernel)
        if plateau is not None:
            return plateau
        # A peak buried in the FFT's absolute rounding error needs local
        # sums. A distant negative outlier can dominate even an extended FFT.
        if abs(highest) <= 16 * error:
            precise = _local_responses(grid, response, signal, kernel, candidates)
            height = abs(precise.max())
            return _maximum(grid, precise, 8 * _machine_epsilon(precise.dtype) * height,
                            fit_error=error * height)
        # Flat tops can contain most of the scan. Bound the direct work for
        # a large ambiguous region with an extended-precision FFT.
        if candidates.size * min(len(signal), len(kernel)) > 2_000_000:
            _, precise = _in_range_response(signal.astype(np.longdouble),
                                            kernel.astype(np.longdouble), "fft")
            return _maximum(grid, precise, 8 * _machine_epsilon(precise.dtype),
                            fit_error=error)
        for index in candidates:
            response[index] = _response_at(signal, kernel, grid[index])
    return _maximum(grid, response, fit_error=error)


class ConvolutionStrategy(MaxFinderStrategy):
    """
    Find the peak where the filtered signal is highest.
    The kernel supplies the filter weights, and the strategy 
    uses them to filter the scan and find its peak.
    """
    name = "convolution"
    _reverse_kernel = False

    def __init__(self, kernel: Kernel, *, scale_factor: int = 1, debug: bool = False):
        self.kernel = kernel
        self.scale_factor = _positive_int(scale_factor, "scale_factor")
        self.debug = debug

    def find_max(self, x: np.ndarray, y: np.ndarray) -> MaxResult:
        x, y, descending = _ascending_scan(x, y)
        # Scale before interpolation and FFT to keep finite, large intensities usable.
        amplitude = float(np.max(np.abs(y))) or 1.0
        signal = utils.resample_interpolate(y / amplitude, self.scale_factor)
        kernel = _sample_kernel_for_scan(self.kernel, x, self.scale_factor)
        if self._reverse_kernel:
            kernel = kernel[::-1]
        method = choose_conv_method(signal, kernel, mode="full")
        grid, response = _in_range_response(signal, kernel, method)
        if _centered_unimodal(y) and _centered_unimodal(kernel):
            # These shapes have a centered unimodal convolution. FFT roundoff
            # can hide the symmetry of an exceptionally broad maximum.
            location = grid[-1] / 2
            height = float(np.interp(location, grid, response))
        else:
            location, height = _filtered_maximum(grid, response, signal, kernel)
        height *= amplitude
        if not np.isfinite(height):
            raise ValueError("estimated peak height exceeds floating-point range")
        if self.debug:
            utils.debug_arrays_info((signal, "signal", self.scale_factor, 0.0),
                                    (response, self.name, self.scale_factor, 0.0),
                                    plot=True)
        return _result(x, descending, location / self.scale_factor, height,
                       f"{self.name}:{self.kernel.name}", score=height,
                       scale_factor=self.scale_factor)


class CrossCorrelationStrategy(ConvolutionStrategy):
    """ Real-valued cross-correlation with the same physical coordinate origin. """
    name = "xcorr"
    _reverse_kernel = True


class AutocorrelationStrategy(MaxFinderStrategy):
    """
    Compare the signal with shifted copies of itself and return the scan
    point at the strongest match. Available through the Python API.
    """
    name = "autocorr"

    def find_max(self, x: np.ndarray, y: np.ndarray) -> MaxResult:
        response = utils.convolve_same(y, y[::-1])
        i = int(np.nanargmax(response))
        return MaxResult(i, float(x[i]), float(y[i]), score=float(response[i]), method=self.name)


BUILTIN_METHODS = frozenset(("argmax", "cog", "convolution", "xcorr"))
METHOD_ALIASES = {"center_of_gravity": "cog", "cross_correlation": "xcorr"}
_RESERVED_NAMES = {name: f"reserved built-in {name!r}" for name in BUILTIN_METHODS}
_RESERVED_NAMES.update({alias: f"reserved alias for {name!r}" for alias, name in METHOD_ALIASES.items()})
_RESERVED_NAMES["autocorr"] = "reserved historical AutocorrelationStrategy"
_extension_loader = StrategyExtensionLoader()
_registry_lock = RLock()
_DISCOVERY_WAIT_SECONDS = 10.0
logger = logging.getLogger(__name__)


def _load_external_strategies() -> dict[str, type[MaxFinderStrategy]]:
    """Wait for other imports to finish, then load newly configured folders."""
    # An importing extension may itself be waiting for this worker to finish.
    if not _registry_lock.acquire(timeout=_DISCOVERY_WAIT_SECONDS):
        logger.debug("Thread %s timed out after %g seconds waiting for strategy discovery",
                     current_thread().name, _DISCOVERY_WAIT_SECONDS)
        raise StrategyExtensionError(
            f"Timed out after {_DISCOVERY_WAIT_SECONDS:g} seconds waiting for strategy discovery"
        )
    try:
        return _extension_loader.load(_RESERVED_NAMES)
    finally:
        _registry_lock.release()


def available_strategies() -> list[str]:
    """Discover extensions and list canonical method names in sorted order."""
    return sorted(BUILTIN_METHODS.union(_load_external_strategies()))


class _DefaultScale(Enum):
    OMITTED = "omitted"


def _make_external_strategy(name: str, unsupported_options: bool, *,
                            scale_factor: int | _DefaultScale = _DefaultScale.OMITTED) -> MaxFinderStrategy:
    extensions = _load_external_strategies()
    cls = extensions.get(name)
    if cls is None:
        available = ", ".join(sorted(BUILTIN_METHODS.union(extensions)))
        raise StrategyExtensionError(f"Unknown max-finder method {name!r}. Available: {available}")
    if unsupported_options:
        raise StrategyExtensionError(f"External method {name!r} does not accept kernel or window options")
    options = {}
    if scale_factor is not _DefaultScale.OMITTED:
        options["scale_factor"] = _positive_int(scale_factor, "scale_factor")
        try:
            _constructor_signature(cls).bind(**options)
        except TypeError as exc:
            raise StrategyExtensionError(f"External method {name!r} does not accept scale_factor") from exc
    try:
        return cls(**options)
    except (Exception, SystemExit) as exc:
        raise StrategyExtensionError(f"Cannot construct strategy {name!r}: {exc}") from exc


def make_strategy(name: str = "convolution", *, kernel: Kernel | None = None,
                  scale_factor: int | _DefaultScale = _DefaultScale.OMITTED,
                  window: int | None = None) -> MaxFinderStrategy:
    """Build a fresh finder. External names select a class with its own defaults."""
    name = METHOD_ALIASES.get(name, name)
    if name not in BUILTIN_METHODS:
        return _make_external_strategy(name, kernel is not None or window is not None, scale_factor=scale_factor)
    scale = DEFAULT_SCALE_FACTOR if scale_factor is _DefaultScale.OMITTED else scale_factor
    scale = _positive_int(scale, "scale_factor")
    if name != "cog" and window is not None:
        raise ValueError("window is supported only for cog")
    if name in ("convolution", "xcorr"):
        if kernel is None:
            kernel = make_kernel("gaussian")
        if not isinstance(kernel, Kernel):
            raise TypeError("kernel must be a Kernel instance")
        cls = ConvolutionStrategy if name == "convolution" else CrossCorrelationStrategy
        return cls(kernel, scale_factor=scale)
    if kernel is not None:
        raise ValueError(f"method {name!r} does not accept a kernel")
    if name == "argmax":
        return ArgmaxStrategy()
    return CenterOfGravityStrategy(window)
