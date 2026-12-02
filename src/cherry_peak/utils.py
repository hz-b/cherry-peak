from __future__ import annotations

import logging
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

def _load_plotter():
    """
    Return (Plotter instance, PlotData class) from kiwi-scan, or (None, None).

    cherry-peak itself needs only numpy, pandas and scipy. The debug plots use the
    kiwi-scan plotter, so it is imported here on demand (pip install cherry-peak[plot]).
    """
    try:
        from kiwi_scan.plotter import PlotData, Plotter  # pyright: ignore[reportMissingImports]
    except ImportError:
        logger.warning("Debug plots need kiwi-scan (pip install cherry-peak[plot]); plot skipped.")
        return None, None
    return Plotter(), PlotData

mathround = lambda x, n=0: float(Decimal(str(x)).quantize(Decimal(f'1e{-n}'), rounding=ROUND_HALF_UP))

def debug_arrays_info(*arrays, num_samples=5, plot=False, export_path="tests/data"):
    """
    Process multiple arrays in a loop, each provided as a tuple:
    (array, array_name, x-scale, x-offset)

    Example usage:
    debug_arrays_info(
        (norm_intensity, "Original Intensity", 1.0, 0),
        (rescaled_x, "Rescaled X", 1.0, 0.0),
        (rescaled_intensity, "Rescaled Intensity", 1.0, 0.0),
        plot=True
    )
    """
    # instantiate once before loop; both stay None when not plotting or kiwi-scan is not installed
    plotter = None
    plot_data_cls = None
    if plot:
        plotter, plot_data_cls = _load_plotter()
    for array, array_name, scale, offset in arrays:
        print(f"--- Debugging {array_name} Information ---")
        print(f"Shape: {array.shape}")
        print(f"Min: {np.min(array):.3e}, Max: {np.max(array):.3e}")
        sample_values = ', '.join(f"{val:.3e}" for val in array[:num_samples])
        print(f"First {num_samples} values: [{sample_values}]")
        print("----------------------------------")

        if plotter is not None and plot_data_cls is not None:
            x, y = get_array_with_index(array, scale)
            plot_data = plot_data_cls(x - offset, y, label=array_name)
            plotter.add_plot(plot_data)
    if plotter is None:
        return
    if export_path:
        plotter.export_each_series(Path(export_path), basename="debug_series")
    plotter.plot(subplot=False)

def get_array_with_index(array, scale):
    return np.arange(len(array))/scale, array

def convolve_same(y: np.ndarray, k: np.ndarray) -> np.ndarray:
    """
    Deterministic 'same' convolution for 1D arrays.
    Both inputs are coerced to float and NaNs are treated as zeros.
    """
    y = np.nan_to_num(np.asarray(y, dtype=float))
    k = np.nan_to_num(np.asarray(k, dtype=float))
    return np.convolve(y, k, mode="same")

def resample_repeat(y: np.ndarray, scale_factor: int) -> np.ndarray:
    """
    Upsample by integer 'repeat' (order-0 hold). scale_factor>=1.
    """
    if scale_factor < 1:
        raise ValueError("scale_factor must be >= 1")
    y = np.asarray(y, dtype=float)
    return np.repeat(y, scale_factor)

def resample_interpolate(y: np.ndarray, scale_factor: int) -> np.ndarray:
    """
    Upsample by integer linear interpolation. scale_factor>=1.

    Parameters
    ----------
    y : np.ndarray
        Input 1D array.
    scale_factor : int
        Integer resampling factor. Each original interval is split into
        `scale_factor` sub-intervals.

    Returns
    -------
    np.ndarray
        Upsampled array of length (len(y)-1)*scale_factor + 1.
        The last point is exactly preserved.
    """
    if scale_factor < 1:
        raise ValueError("scale_factor must be >= 1")

    y = np.asarray(y, dtype=float)
    n = len(y)
    if n == 0:
        return np.array([], dtype=float)
    if n == 1 or scale_factor == 1:
        return y.copy()

    # Reuse the same fractional offsets in every interval. Subtracting the
    # row index from a global linspace can make equal peaks at different
    # rows acquire different heights before convolution even begins.
    samples = np.empty((n - 1) * scale_factor + 1)
    samples[::scale_factor] = y
    intervals = samples[:-1].reshape(n - 1, scale_factor)
    count = (scale_factor - 1) // 2
    offsets = np.arange(1, count + 1) / scale_factor
    changes = np.diff(y)[:, None] * offsets
    intervals[:, 1:count + 1] = y[:-1, None] + changes
    intervals[:, scale_factor - count:] = y[1:, None] - changes[:, ::-1]
    if scale_factor % 2 == 0:
        intervals[:, scale_factor // 2] = 0.5 * y[:-1] + 0.5 * y[1:]
    return samples

def peak_window(y: np.ndarray, window: int, center: int | None = None) -> np.ndarray:
    """
    Return a copy masked outside [center - w//2, center + w//2].
    If center is None, use global argmax.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    center = int(np.nanargmax(y)) if center is None else int(center)
    half = max(1, int(window) // 2)
    lo = max(0, center - half)
    hi = min(n, center + half + 1)
    out = np.zeros_like(y)
    out[lo:hi] = y[lo:hi]
    return out

def normalize_intensity_series(dataframe, intensity_col: str, ring_current_col: str):
    """
    Pure version of intensity normalization used by HarmonicAnalyzer.normalize_intensity().
    Keeps semantics: divide intensity by ring current, zero-safe (NaNs where rc == 0).
    """
    import numpy as np
    import pandas as pd

    if intensity_col not in dataframe.columns:
        # Return NaN series with same index
        return pd.Series(np.nan, index=dataframe.index, dtype=float)
    if ring_current_col not in dataframe.columns:
        # Old behavior: return intensity unchanged if ring current missing
        return dataframe[intensity_col].astype(float)

    rc = dataframe[ring_current_col].replace(0, np.nan).astype(float)
    return dataframe[intensity_col].astype(float) / rc

