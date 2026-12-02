from __future__ import annotations

import math
from abc import ABC, abstractmethod
from numbers import Integral

import numpy as np

from .utils import resample_interpolate


def _positive(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _normalized(values: np.ndarray) -> np.ndarray:
    """Unit absolute sum keeps signed filters well defined at zero DC gain."""
    magnitude = np.max(np.abs(values))
    if not np.isfinite(magnitude) or magnitude == 0.0:
        raise ValueError("kernel coefficients must be finite and cannot all be zero")
    scaled = values / magnitude
    return scaled / np.abs(scaled).sum()


def _resize(values: np.ndarray, count: int) -> np.ndarray:
    if len(values) == count:
        return values.copy()
    return np.interp(np.linspace(0, len(values) - 1, count), np.arange(len(values)), values)


class Kernel(ABC):
    """ 
    Kernels for convolution and cross-correlation of uniform scans.  
    Kernel widths are in original sample intervals. Sampled coefficient arrays 
    have their origin halfway between the two ends, including for even lengths.
    """

    name = "base_kernel"

    @abstractmethod
    def array(self, x: np.ndarray) -> np.ndarray:
        """Return coefficients for the supplied grid."""

    def sampled(self, n: int, scale_factor: int) -> np.ndarray:
        """Return normalized coefficients on the working grid of a scan of n rows."""
        n = _positive_int(n, "row count")
        scale_factor = _positive_int(scale_factor, "scale_factor")
        values = np.asarray(self.array(np.arange(n, dtype=float)), dtype=float)
        if values.ndim != 1 or not values.size:
            raise ValueError("kernel must provide a nonempty 1-D coefficient array")
        return _normalized(_resize(values, (len(values) - 1) * scale_factor + 1))


def _sample_kernel_for_scan(kernel: Kernel, x: np.ndarray, scale_factor: int) -> np.ndarray:
    """
    Return the kernel weights for this scan at the requested resolution.

    Built-in kernels use sampled(len(x), scale_factor). For example, on a
    31-point scan with scale_factor=100, the kernel gets the numbers 31 and
    100: each interval between measured points is split into 100 parts.

    A custom kernel can define array(x) to calculate weights from physical
    scan coordinates. For example, with x=[900, 902, 904] eV and
    scale_factor=2, array() receives [900, 901, 902, 903, 904]. Its returned
    weights are normalized before use.This lets
    Behavior:
    - A subclass can override array() even if its parent provides sampled(). 
    - If a class defines both methods, use sampled().
    """
    # Look at the kernel's own class first, then its parent classes.
    for cls in type(kernel).__mro__:
        if "sampled" in vars(cls):
            return kernel.sampled(len(x), scale_factor)
        if "array" in vars(cls):
            break

    # array(x) receives physical coordinates at working-grid resolution.
    values = np.asarray(kernel.array(resample_interpolate(x, scale_factor)), dtype=float)
    if values.ndim != 1 or not values.size:
        raise ValueError("kernel must provide a nonempty 1-D coefficient array")
    return _normalized(values)


class CustomKernel(Kernel):
    """
    Coefficients at original interval spacing, centered on their midpoint.

    sampled() normalizes on the working grid. The normalize flag controls the
    array(x) interface, which stretches the coefficients to len(x).
    """

    name = "custom"

    def __init__(self, arr: np.ndarray, normalize: bool = False, center: bool = False):
        self.arr = np.array(np.ma.filled(arr, 0), dtype=float, copy=True)
        if self.arr.ndim != 1 or not self.arr.size:
            raise ValueError("custom kernel requires a nonempty 1-D array")
        if not np.isfinite(self.arr).all() or not np.any(self.arr):
            raise ValueError("kernel coefficients must be finite and cannot all be zero")
        if center:
            # The legacy option shifts the maximum to the center with zero padding.
            offset = self.arr.size // 2 - int(np.argmax(self.arr))
            grid = np.arange(self.arr.size)
            self.arr = np.interp(grid - offset, grid, self.arr, left=0.0, right=0.0)
        self.normalize = normalize
        self.center = center

    def sampled(self, n: int, scale_factor: int) -> np.ndarray:
        _positive_int(n, "row count")
        scale_factor = _positive_int(scale_factor, "scale_factor")
        # Scale before interpolation to avoid overflow for large finite coefficients.
        original = _normalized(self.arr)
        if scale_factor == 1:
            return original
        values = _resize(original, (len(original) - 1) * scale_factor + 1)
        if original.min() < 0 < original.max():
            # Interpolation changes the relative areas of signed lobes. Restore
            # their positive and negative totals to preserve both DC and L1 gain.
            values[::scale_factor] = original
            positive = values > 0
            values[positive] *= original[original > 0].sum() / values[positive].sum()
            values[~positive] *= original[original < 0].sum() / values[~positive].sum()
            return values
        return _normalized(values)

    def array(self, x: np.ndarray) -> np.ndarray:
        values = _resize(self.arr, len(x))
        return _normalized(values) if self.normalize else values

class _AnalyticKernel(Kernel):
    """
    Base class for kernels that calculate their weights from a formula.

    A subclass implements _weights() to describe its shape
    This base class builds the sampling grid around zero and normalizes 
    the weights so their absolute values sum to one.

    Distances from the center are measured in original scan intervals.
    For example, an offset of 1 means one measured point away from the
    center. Increasing scale_factor adds more points between measurements
    while keeping the kernel width the same.
    """
    def __init__(self, length: int | None):
        self.length = None if length is None else _positive_int(length, "length")

    @abstractmethod
    def _weights(self, offsets: np.ndarray, rows: int) -> np.ndarray:
        """Evaluate at offsets measured in original sample intervals."""

    def sampled(self, n: int, scale_factor: int) -> np.ndarray:
        n = _positive_int(n, "row count")
        scale_factor = _positive_int(scale_factor, "scale_factor")
        # For automatic support include the origin exactly even on an even-row scan.
        length = self.length or (n if n % 2 else n + 1)
        count = (length - 1) * scale_factor + 1
        offsets = (np.arange(count, dtype=float) - (count - 1) / 2) / scale_factor
        return _normalized(self._weights(offsets, n))

    def _array_weights(self, count: int) -> np.ndarray:
        return _resize(self.sampled(count, 1), count)

    def array(self, x: np.ndarray) -> np.ndarray:
        count = _positive_int(len(x), "row count")
        return _normalized(self._array_weights(count))


class GaussianKernel(_AnalyticKernel):
    """ 
    Gaussian with sigma in original intervals (default 6% of rows, minimum 1). 
    """
    name = "gaussian"

    def __init__(self, sigma: float | None = None, length: int | None = None):
        super().__init__(length)
        self.sigma = None if sigma is None else _positive(sigma, "sigma")

    def _weights(self, offsets: np.ndarray, rows: int) -> np.ndarray:
        sigma = self.sigma or max(1.0, 0.06 * rows)
        return np.exp(-0.5 * np.square(offsets / sigma))


class BoxcarKernel(_AnalyticKernel):
    """ Rectangular window """
    name = "boxcar"

    def __init__(self, width: int, length: int | None = None):
        super().__init__(length)
        self.width = _positive_int(width, "width")

    def _array_weights(self, count: int) -> np.ndarray:
        # Integrate the rectangle in the requested cells. Sampling only the two
        # endpoints of a narrow box would lose the entire window on short grids.
        half_length = (self.length or count) / 2
        edges = np.linspace(-half_length, half_length, count + 1)
        return np.diff(np.clip(edges, -self.width / 2, self.width / 2))

    def _weights(self, offsets: np.ndarray, rows: int) -> np.ndarray:
        # Integrate each grid cell's overlap with the centered rectangular window.
        step = offsets[1] - offsets[0] if len(offsets) > 1 else 1.0
        return np.clip((0.5 * self.width - np.abs(offsets)) / step + 0.5, 0.0, 1.0)


class MexicanHatKernel(_AnalyticKernel):
    """ 
    Give positive weight to the center and negative weight on either side 
    to emphasize narrow peaks. 
    """
    name = "mexican_hat"

    def __init__(self, sigma: float, length: int | None = None):
        super().__init__(length)
        self.sigma = _positive(sigma, "sigma")

    def _weights(self, offsets: np.ndarray, rows: int) -> np.ndarray:
        distance2 = np.square(offsets / self.sigma)
        return (1.0 - distance2) * np.exp(-0.5 * distance2)


class PearsonVIIKernel(_AnalyticKernel):
    """ 
    Model a rounded peak with adjustable tails, 
    like those seen in some undulator harmonics. 
    """
    name = "pearson_vii"

    def __init__(self, fwhm: float, m: float, length: int | None = None):
        super().__init__(length)
        self.fwhm = _positive(fwhm, "fwhm")
        self.m = _positive(m, "m")
        if self.m <= 0.5:
            raise ValueError("Pearson VII requires m > 0.5")

    def _weights(self, offsets: np.ndarray, rows: int) -> np.ndarray:
        ratio = np.square(2.0 * offsets / self.fwhm) * np.expm1(np.log(2.0) / self.m)
        return np.exp(-self.m * np.log1p(ratio))


class PearsonVIKernel(_AnalyticKernel):
    """Beta-prime shape with its mode at the origin and its tail left or right."""

    name = "pearson_vi"

    def __init__(self, alpha: float, beta: float, length: int | None = None,
                 orientation: str = "right", scale: float | None = None):
        super().__init__(length)
        self.alpha = _positive(alpha, "alpha")
        self.beta = _positive(beta, "beta")
        if self.alpha <= 1.0:
            raise ValueError("Pearson VI requires alpha > 1")
        if orientation not in ("left", "right"):
            raise ValueError("orientation must be 'left' or 'right'")
        self.orientation = orientation
        self.scale = None if scale is None else _positive(scale, "scale")

    def _weights(self, offsets: np.ndarray, rows: int) -> np.ndarray:
        scale = self.scale or max(1.0, (self.length or rows) / 10.0)
        mode = (self.alpha - 1.0) / (self.beta + 1.0)
        z = mode + (offsets if self.orientation == "right" else -offsets) / scale
        positive = z > 0.0
        log_weights = ((self.alpha - 1.0) * np.log(z[positive])
                       - (self.alpha + self.beta) * np.log1p(z[positive]))
        coefficients = np.zeros_like(z)
        coefficients[positive] = np.exp(log_weights - log_weights.max())
        return coefficients


_KERNELS = {cls.name: cls for cls in (GaussianKernel, BoxcarKernel, MexicanHatKernel,
                                      PearsonVIKernel, PearsonVIIKernel, CustomKernel)}


def make_kernel(name: str = "gaussian", **parameters) -> Kernel:
    """Build a scan kernel. Custom kernels take a single coefficients argument."""
    if name not in _KERNELS:
        raise ValueError(f"unknown kernel {name!r}; choose from {', '.join(_KERNELS)}")
    if name == "custom":
        if set(parameters) != {"coefficients"}:
            raise ValueError("custom kernel requires only coefficients")
        return CustomKernel(parameters["coefficients"])
    try:
        return _KERNELS[name](**parameters)
    except TypeError as exc:
        raise ValueError(f"invalid {name} kernel parameters: {exc}") from exc


