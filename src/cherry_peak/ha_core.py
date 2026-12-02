import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from cherry_peak import utils
from cherry_peak.datamodels import MaxResult
from cherry_peak.strategies import (
    ArgmaxStrategy,
    CenterOfGravityStrategy,
    ConvolutionStrategy,
    CrossCorrelationStrategy,
    MaxFinderMethod,
    MaxFinderStrategy,
    _normalized_argmax,
    _plots_enabled,
    _uniformly_spaced,
)
from cherry_peak.utils import debug_arrays_info, mathround

logger = logging.getLogger(__name__)

# --- INTERNAL adapter strategies to for legacy behavior (upsample path) ---
# TODO: adapt HASMI to new interface and remove old 2023 lecacy API code here
class _MeasuredSampleStrategy(MaxFinderStrategy):
    """Keep the analyzer's integer-sample DEFAULT and COG results for existing scans."""

    def __init__(self, method: MaxFinderMethod, window: Optional[int] = None):
        self.method = method
        self.window = window

    def find_max(self, x: np.ndarray, y: np.ndarray) -> MaxResult:
        index = int(np.nanargmax(y))
        if self.method == MaxFinderMethod.COG:
            if self.window and self.window > 0:
                weights = utils.peak_window(y, self.window)
            else:
                weights = np.clip(y - np.nanpercentile(y, 5.0), 0, None)
            total = weights.sum()
            if np.isfinite(total) and total != 0:
                centroid = np.sum(np.arange(len(y)) * weights) / total
                index = int(np.clip(np.round(centroid), 0, len(y) - 1))
        return MaxResult(index, float(x[index]), float(y[index]), None, self.method.value)


class _GaussianFilterStrategy(MaxFinderStrategy):
    """
    Legacy-compatible: upsample by scale_factor, then Gaussian filter (sigma=scale_factor*fullwidth),
    pick argmax, map back to original index.
    """
    name = "gaussian_upsampled"
    def __init__(self, scale_factor: int, fullwidth: float, debug: bool = False):
        self.scale_factor = int(scale_factor)
        self.fullwidth = float(fullwidth)
        self.debug = bool(debug)

    def find_max(self, x: np.ndarray, y: np.ndarray) -> MaxResult:
        y_up = utils.resample_repeat(y, max(1, self.scale_factor))
        sigma = max(1.0, self.scale_factor * self.fullwidth)
        y_smoothed = gaussian_filter1d(y_up, sigma=sigma, mode="nearest")
        j = int(np.nanargmax(y_smoothed))  # index in upsampled
        j0 = j / self.scale_factor         # fractional index in original sampling
        i = int(np.clip(round(j0), 0, len(y) - 1))

        off = 0.5 - 1.0 / self.scale_factor
        if _plots_enabled(self.debug):
            # same style as legacy debug: show rescaled, smoothed
            utils.debug_arrays_info(
                (y, "normalized_intensity", 1, 0.0),
                (y_up, "rescaled_intensity", self.scale_factor, off),
                (y_smoothed, "gaussian_smoothed", self.scale_factor, off),
                num_samples=3, plot=True
            )

        return MaxResult(
            peak_index=i, peak_x=float(x[i]), peak_y=float(y[i]),
            score=float(y_smoothed[j]), method=self.name,
            extra={"fractional_index": float(j0), "energy_index_offset": float(off)}
        )

class _CustomConvUpsampleStrategy(MaxFinderStrategy):
    """
    Legacy-compatible: upsample by scale_factor, convolve with provided kernel (same),
    pick argmax, map back to original index.
    """
    name = "custom_conv_upsampled"
    def __init__(self, kernel_array: np.ndarray, scale_factor: int, debug: bool = False):
        self.kernel = np.asarray(np.ma.filled(kernel_array, 0), dtype=float).ravel()
        if not self.kernel.any():
            raise ValueError("CUSTOM method requires a nonzero kernel coefficient.")
        self.scale_factor = int(scale_factor)
        self.debug = bool(debug)

    def find_max(self, x: np.ndarray, y: np.ndarray) -> MaxResult:
        y_up = utils.resample_repeat(y, max(1, self.scale_factor))
        k = self.kernel
        if len(k) > len(y_up):
            # resample kernel down to length(y_up)
            k = np.interp(np.linspace(0, len(k)-1, len(y_up)), np.arange(len(k)), k)
        s = np.convolve(y_up, k, mode="same")
        j = int(np.nanargmax(s))
        j0 = j / self.scale_factor
        i = int(np.clip(round(j0), 0, len(y) - 1))

        off = 0.5 - 1.0 / self.scale_factor
        if _plots_enabled(self.debug):
            # normalize to same visual scale like before
            eps = 1e-12
            y_norm = y / (np.max(y) - np.min(y) + eps)
            s_norm = s / (np.max(s) - np.min(s) + eps)
            k_norm = k / (np.max(k) - np.min(k) + eps)
            utils.debug_arrays_info(
                (y_norm, "Normalized Intensity", 1, 0.0),
                (s_norm, "Custom Convolved Intensity", self.scale_factor, off),
                (k_norm, "Convolution Kernel", self.scale_factor, off),
                plot=True
            )

        return MaxResult(
            peak_index=i, peak_x=float(x[i]), peak_y=float(y[i]),
            score=float(s[j]), method=self.name,
            extra={"fractional_index": float(j0), "energy_index_offset": float(off)}
        )

def _normalized_custom_kernel(kernel: np.ndarray) -> Optional[np.ndarray]:
    """
    Prepare a custom kernel: Normalize by the signed sum to 1.
    Used by the legacy direct finder and reused by HarmonicAnalyzer
    """
    # np.convolve reads the backing values of a masked array.
    coefficients = np.ma.filled(kernel, 0)
    total = np.sum(coefficients)
    if not np.isfinite(total) or total == 0:
        return None
    return np.divide(coefficients, total)


def _analyzer_peak(strategy, intensity, energy, gap):
    """
    Use the strategy to find the strongest peak in intensity data.
    Returns energy and gap.
    """
    # Strategies and legacy adapters receive acquisition-order rows.
    if type(strategy) not in (ArgmaxStrategy, CenterOfGravityStrategy,
                              ConvolutionStrategy, CrossCorrelationStrategy):
        return strategy.find_max(np.arange(len(intensity), dtype=float), intensity)

    x = energy.to_numpy(dtype=float)
    if not _uniformly_spaced(x):
        # Retain interval widths on scans that use a nonlinear energy mapping.
        # On fixed-energy scans the moving gap defines physical direction.
        axis = gap if energy.iloc[-1] == energy.iloc[0] else energy
        x = np.arange(len(intensity), dtype=float)
        if axis.iloc[-1] < axis.iloc[0]:
            x = x[::-1]
    if isinstance(strategy, ArgmaxStrategy) and np.isnan(intensity).any():
        return _normalized_argmax(x, intensity)
    return strategy.find_max(x, intensity)


def _centroid_window(intensity, weights, fullwidth):
    """
    Find the center of a peak using nearby data points.
    Returns the weighted-average position within that region.
    """
    if fullwidth is not None and fullwidth > 0:
        peak = int(np.nanargmax(intensity))
        half = max(1, round(fullwidth / 2))
        return slice(max(0, peak - half), min(len(weights), peak + half + 1))

    # Include the entire interval between the first and last qualifying rows.
    rows = np.flatnonzero(weights >= 0.20 * np.nanmax(weights))
    if rows.size:
        return slice(rows[0], rows[-1] + 1)
    return slice(0, len(weights))


def _centroid_index(intensity, fullwidth, label):
    """ 
    Return the fractional scan row of the windowed intensity distribution.
    """
    baseline = np.nanpercentile(intensity, 5.0)
    weights = np.clip(intensity - baseline, 0, None)
    if not np.isfinite(weights).any() or np.sum(weights) == 0:
        logger.error("%s: zero or invalid weight after baseline subtraction.", label)
        return None

    window = _centroid_window(intensity, weights, fullwidth)
    window_weights = weights[window]
    total = np.sum(window_weights)
    if total <= 0 or not np.isfinite(total):
        logger.error("%s: invalid weight sum in window.", label)
        return None

    rows = np.arange(window.start, window.stop, dtype=float)
    return float(np.sum(rows * window_weights) / total)


class HarmonicAnalyzer:
    """
    HarmonicAnalyzer: normalization, peak finding, and mapping to gap/energy.

    Public APIs:
    - set_max_strategy(strategy)  
    - set_max_finder(enum, **kwargs)  # legacy, maps to strategies internally TODO: remove
    - analyze(df, intensity_col, gap_col, idenergy_col, ring_col, label, ...)

    Debugging:
    - Pass debug=True or set HASMI_PLOT=1 to visualize intermediate series.
        TODO: remove dependencies to kiwi-scan for debug plots
    """
    def __init__(self, debug=False, max_finder_method=MaxFinderMethod.DEFAULT):
        """ Create an analyzer with peak-finding method. """
        self.debug = debug
        self._strategy: Optional[MaxFinderStrategy] = None
        self._selected_method: Optional[MaxFinderMethod] = None
        self._selected_kwargs: dict = {}
        self.set_max_finder(max_finder_method)

    
    def set_max_strategy(self, strategy: MaxFinderStrategy):
        """ 
        New API: set a concrete strategy.
        Install a concrete strategy instance 
        """
        self._strategy = strategy
        self._selected_method = None
        self._selected_kwargs = {}

    def set_max_finder(self, max_finder_method: MaxFinderMethod, **kwargs):
        """
        Maps MaxFinderMethod to a Strategy.
        For GAUSSIAN/CUSTOM strategy construction in analyze()
        because they depend on runtime params (scale_factor/fullwidth/kernel).
        """
        self._selected_method = max_finder_method
        self._selected_kwargs = dict(kwargs)
        if max_finder_method in (MaxFinderMethod.DEFAULT, MaxFinderMethod.COG):
            self._strategy = _MeasuredSampleStrategy(max_finder_method, kwargs.get("window"))
        elif max_finder_method in (MaxFinderMethod.GAUSSIAN, MaxFinderMethod.CUSTOM):
            # Defer building strategy until analyze() where we have scale_factor/fullwidth/kernel
            self._strategy = None
        else:
            raise ValueError(f"Unknown MaxFinderMethod: {max_finder_method}")

    def _strategy_for_scan(self, scale_factor: int, fullwidth: float, convolution_kernel):
        """Return the installed strategy or build a filter using this scan's settings."""
        if self._strategy is not None:
            return self._strategy
        if self._selected_method == MaxFinderMethod.GAUSSIAN:
            return _GaussianFilterStrategy(scale_factor=scale_factor, fullwidth=fullwidth, debug=self.debug)
        if self._selected_method == MaxFinderMethod.CUSTOM:
            if convolution_kernel is None:
                raise ValueError("CUSTOM method requires 'convolution_kernel'.")
            return _CustomConvUpsampleStrategy(kernel_array=convolution_kernel, scale_factor=scale_factor, debug=self.debug)
        raise ValueError(f"No runtime strategy for {self._selected_method}")

    @staticmethod
    def linear_interpolate(data: pd.DataFrame, float_index: float, col_name: str):
        """
        Linearly interpolates the value at float_index for the specified column.

        Parameters:
        data (pd.DataFrame): DataFrame containing the data.
        float_index (float): The float index position to interpolate at.
        col_name (str): Name of the column to interpolate.

        Returns:
        float: Interpolated value.
        """
        lower_idx = int(np.floor(float_index))
        upper_idx = int(np.ceil(float_index))
        max_index = len(data[col_name]) - 1

        # Clamp indices to valid range
        lower_idx = max(0, min(lower_idx, max_index))
        upper_idx = max(0, min(upper_idx, max_index))

        # If exact integer index
        if lower_idx == upper_idx:
            return data[col_name].iloc[lower_idx]

        # Get bounding values
        lower_value = data[col_name].iloc[lower_idx]
        upper_value = data[col_name].iloc[upper_idx]

        # Linear interpolation formula
        interpolated_value = lower_value + (upper_value - lower_value) * (float_index - lower_idx)

        return interpolated_value

    def normalize_intensity(self, data, intensity_col, ring_current_col):
        """
        Wrapper that delegates to pure helper utils.normalize_intensity_series().
        Kept for backward compatibility with state machine/tests.
        """
        return utils.normalize_intensity_series(data, intensity_col, ring_current_col)

    def find_maximum_default(self, data, intensity_col, gap_col, idenergy_col, ring_current_col, label,
                                        scale_factor=None, fullwidth=None, convolution_kernel=None):
        """
        Find the peak with the default method, using the supplied data columns.
        Optional scale, width.
        kernel settings are unused
        """
        norm_intensity = self.normalize_intensity(data, intensity_col, ring_current_col)

        if norm_intensity.dropna().empty:
            logger.error(f"Normalized intensity column in {label} scan is empty or contains only NaN values.")
            return None, None, None

        max_intensity_idx = norm_intensity.idxmax()
        if bool(pd.isna(max_intensity_idx)):
            logger.error(f"Could not determine max intensity index for {label} scan because it is NaN.")
            return None, None, None

        max_gap = data[gap_col].loc[max_intensity_idx]
        if idenergy_col not in data.columns:
            logger.error(f"Column '{idenergy_col}' not found in the data. Available columns: {data.columns.tolist()}")
            return None, None, None

        max_idenergy = data[idenergy_col].loc[max_intensity_idx]
        logger.debug(f"{label}: max at {max_gap} mm gap -> {max_idenergy} eV")
        return data, max_gap, max_idenergy
        
        
    def find_maximum_gaussian_convolved(self, data, intensity_col, gap_col, idenergy_col, ring_current_col, label,
                                        scale_factor=100, fullwidth=1, convolution_kernel=None):
        """ 
        Find the peak after smoothing the intensity data with a Gaussian kernel.
    
        ``scale_factor`` sets the finer grid used for the calculation, and
        ``fullwidth`` controls the peak-centroid window. 
        ``convolution_kernel`` is unused 
        """
        norm_intensity = self.normalize_intensity(data, intensity_col, ring_current_col)

        if norm_intensity.dropna().empty:
            logger.error(f"Normalized intensity column in {label} scan is empty or contains only NaN values.")
            return None, None, None
        if scale_factor < 1:
            logger.error("Scale factor must be >=1.")
            return None, None, None

        # Corrected resampling (order=0, symmetric):
        rescaled_intensity = np.repeat(norm_intensity.to_numpy(), scale_factor)
        if self.debug:
            debug_arrays_info((rescaled_intensity, "rescaled_intensity", 1, 0.0), num_samples=3, plot=False)

        sigma = scale_factor * fullwidth
        logger.debug("sigma = %s, fullwidth = %s, scale_factor = %s", sigma, fullwidth, scale_factor)
        convolved_intensity = gaussian_filter1d(rescaled_intensity, sigma=sigma)
        peak_index = np.argmax(convolved_intensity) / scale_factor
        if peak_index >= len(data):
            logger.error("Computed maximum index out of bounds for %s scan.", label)
            return None, None, None
        if gap_col not in data.columns:
            logger.error("Column '%s' does not exist in the DataFrame. Available columns: %s", gap_col, data.columns.tolist())
            return None, None, None
        if idenergy_col not in data.columns:
            logger.error("Column '%s' not found in the data. Available columns: %s", idenergy_col, data.columns.tolist())
            return None, None, None

        # Correct the energy index for the repeated-sample grid.
        energy_index_offset = 0.5 - 1 / scale_factor
        max_gap, max_idenergy = self._gaussian_peak_coordinates(
            data, gap_col, idenergy_col, peak_index, energy_index_offset
        )
        logger.debug("%s Gaussian-convolved: max at ~ %s mm gap -> %s eV", label, max_gap, max_idenergy)

        if _plots_enabled(self.debug):
            debug_arrays_info((norm_intensity, "Normalized Intensity", 1, 0.0),
                    (convolved_intensity, "Convolved Intensity", scale_factor, energy_index_offset), plot=True)

        return data, max_gap, max_idenergy

    def _gaussian_peak_coordinates(self, data, gap_col, idenergy_col, peak_index, energy_index_offset):
        """ Read gap at the half-up rounded row and interpolate energy at the corrected index. """
        gap_row = int(max(0, min(mathround(peak_index), len(data) - 1)))
        logger.debug("Gaussian peak index = %s, rounded gap row = %s", peak_index, gap_row)
        max_gap = data[gap_col].iloc[gap_row]
        max_idenergy = self.linear_interpolate(data, peak_index - energy_index_offset, idenergy_col)
        return max_gap, max_idenergy

    def find_maximum_custom_convolved(
        self,
        data: pd.DataFrame,
        intensity_col: str,
        gap_col: str,
        idenergy_col: str,
        ring_current_col: str,
        label: str,
        scale_factor: int = 100,
        fullwidth: Optional[float] = None,
        convolution_kernel: Optional[np.ndarray] = None
    ) -> tuple[Optional[pd.DataFrame], Optional[float], Optional[float]]:
        """
        Finds the position of the maximum in the intensity data after custom convolution.

        Parameters:
            data (pd.DataFrame): Input data containing intensity, gap, ID energy, and ring current columns.
            intensity_col (str): Column name for the measured intensity.
            gap_col (str): Column name for the undulator gap.
            idenergy_col (str): Column name for the ID energy.
            ring_current_col (str): Column name for the ring current (used for normalization).
            label (str): Label for logging/debugging purposes.
            scale_factor (int, optional): Factor by which to upsample the intensity array. Must be >= 1.
            fullwidth (float, optional): Unused parameter, may be deprecated or reserved.
            convolution_kernel (np.ndarray, optional): Coefficients with a finite, nonzero sum.
                Masked coefficients contribute zero at their original positions.

        Returns:
            Tuple of:
                - max_gap (Optional[float]): The gap value at which the convolved intensity reaches a maximum.
                - max_idenergy (Optional[float]): The interpolated ID energy at the maximum.
                - max_idx_original (Optional[float]): The fractional original index of the maximum in the original data.

            Returns (None, None, None) if an error occurs.
        """

        norm_intensity = self.normalize_intensity(data, intensity_col, ring_current_col)

        if norm_intensity.dropna().empty:
            logger.error(f"Normalized intensity column in {label} scan is empty or contains only NaN values.")
            return None, None, None

        if scale_factor < 1:
            logger.error("Scale factor must be >= 1.")
            return None, None, None
        
        if convolution_kernel is None:
            logger.error("convolution_kernel not defined")
            return None, None, None
        convolution_kernel = _normalized_custom_kernel(convolution_kernel)
        if convolution_kernel is None:
            logger.error("%s: custom kernel must have a finite, nonzero sum.", label)
            return None, None, None

        # Resample intensity array
        rescaled_intensity = np.repeat(norm_intensity.to_numpy(), scale_factor)

        if self.debug:
            debug_arrays_info((rescaled_intensity, "rescaled_intensity", 1, 0.0), num_samples=3, plot=False)

        # Convolution
        convolved_intensity = np.convolve(rescaled_intensity, convolution_kernel, mode='same')

        max_idx_original = np.argmax(convolved_intensity) / scale_factor
        max_idx_original_mathround = round(max_idx_original)

        if max_idx_original >= len(data):
            logger.error(f"Computed maximum index out of bounds for {label} scan.")
            return None, None, None

        max_idx_original_mathround = max(0, min(max_idx_original_mathround, len(data[gap_col]) - 1))
        max_gap = data[gap_col].iloc[max_idx_original_mathround]

        if idenergy_col not in data.columns:
            logger.error(f"Column '{idenergy_col}' not found in the data. Available columns: {data.columns.tolist()}")
            return None, None, None

        offset_convert_indexing = 0.5 - 1 / scale_factor
        max_idenergy = self.linear_interpolate(data, max_idx_original - offset_convert_indexing, idenergy_col)

        logger.debug(f"{label} Custom-convolved: max at ~ {max_gap} mm gap -> {max_idenergy} eV")

        if self.debug:
            debug_arrays_info((norm_intensity / (max(norm_intensity) - min(norm_intensity)), "Normalized Intensity", 1, 0.0),
                              (convolved_intensity / (max(convolved_intensity) - min(convolved_intensity)), "Custom Convolved Intensity", scale_factor, offset_convert_indexing),
                              (convolution_kernel / (max(convolution_kernel) - min(convolution_kernel)), "Convolution Kernel", scale_factor, 0.0),
                              plot=True)

        return data, max_gap, max_idenergy

    def find_maximum_center_of_gravity(
        self,
        data: pd.DataFrame,
        intensity_col: str,
        gap_col: str,
        idenergy_col: str,
        ring_current_col: str,
        label: str,
        scale_factor: int = 1,         # unused, kept for signature compatibility
        fullwidth: Optional[float] = None,       # optional window (in samples); None = auto
        convolution_kernel=None        # unused
    ):
        """
        Estimate peak position via center of gravity (centroid) in index space and
        interpolate energy at the sub-sample index.

        Strategy
        --------
        1) Normalize intensity by ring current.
        2) Build non-negative weights: w = max(I - baseline, 0), with baseline as p5(I).
        3) Optionally restrict to a window around the global argmax to avoid tail bias.
        4) Compute centroid index: i_hat = sum(i*w)/sum(w).
        5) Interpolate energy at i_hat and pick nearest gap.

        Returns:
            (data, max_gap, max_idenergy) or (None, None, None) on error.
        """
        # 1) Normalize
        norm_intensity = self.normalize_intensity(data, intensity_col, ring_current_col)
        if norm_intensity.dropna().empty:
            logger.error(f"Normalized intensity column in {label} scan is empty or NaN.")
            return None, None, None

        i_hat = _centroid_index(norm_intensity.to_numpy(), fullwidth, label)
        if i_hat is None:
            return None, None, None

        # 5) Report gap and energy at centroid index
        #    Gap: nearest sample (keeps behavior consistent with other finders)
        #    Energy: sub-sample interpolation using existing helper
        if gap_col not in data.columns:
            logger.error(f"Column '{gap_col}' missing.")
            return None, None, None
        if idenergy_col not in data.columns:
            logger.error(f"Column '{idenergy_col}' missing.")
            return None, None, None

        # Clamp for safety
        i_hat_clamped = max(0.0, min(i_hat, len(data[gap_col]) - 1.0))
        nearest = round(i_hat_clamped)
        
        max_gap = data[gap_col].iloc[nearest]

        max_idenergy = self.linear_interpolate(data, i_hat_clamped, idenergy_col)
        logger.debug(f"{label} COG: centroid_idx={i_hat:.3f}, gap~{max_gap}, energy~{max_idenergy}")
        return data, max_gap, max_idenergy


    def analyze(
        self,
        data: pd.DataFrame,
        intensity_col: str,
        gap_col: str,
        idenergy_col: str,
        ring_current_col: str,
        label: str,
        scale_factor: int = 100,
        fullwidth: float = 1.0,
        convolution_kernel: Optional[np.ndarray] = None
    ):
        """
        Find the peak.

        Uses the named columns for intensity, gap, energy, and ring current.
        ``scale_factor`` and ``fullwidth`` control the analysis resolution.
        peak-centering window and ``convolution_kernel`` are used when the selected method supports them.
        Returns:
            (data, max_gap, max_idenergy)
        """
        # Validate columns
        for col in (intensity_col, gap_col, idenergy_col, ring_current_col):
            if col not in data.columns:
                logger.error(f"Column '{col}' not found in the data. Available columns: {data.columns.tolist()}")
                return None, None, None

        # Normalize intensity (legacy wrapper to pure helper)
        norm_intensity = self.normalize_intensity(data, intensity_col, ring_current_col)
        if norm_intensity.dropna().empty:
            logger.error(f"Normalized intensity column in {label} scan is empty or contains only NaN values.")
            return None, None, None

        res: MaxResult = _analyzer_peak(
            self._strategy_for_scan(scale_factor, fullwidth, convolution_kernel),
            norm_intensity.to_numpy(dtype=float), data[idenergy_col], data[gap_col],
        )

        # Convert index to gap/energy — keep legacy energy interpolation & offset
        i = int(res.peak_index)
        if i < 0 or i >= len(data):
            logger.error(f"Peak index {i} out of bounds for data length {len(data)}.")
            return None, None, None

        max_gap = data[gap_col].iloc[i]

        # Legacy offset only for the upsampled strategies (gaussian/custom)
        energy_offset = float(res.extra.get("energy_index_offset", 0.0))
        fractional_index = float(res.extra.get("fractional_index", i))
        max_idenergy = self.linear_interpolate(data, fractional_index - energy_offset, idenergy_col)

        logger.debug(f"{label}: max at gap={max_gap} -> energy={max_idenergy} (idx={i})")
        return data, max_gap, max_idenergy
