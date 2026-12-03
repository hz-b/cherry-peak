# Python API

Use `make_strategy()` to configure a peak finder once and call `find_max(x, y)` for each scan. Use `HarmonicAnalyzer` when the input is a DataFrame with intensity, ring current, gap, and energy columns.

## Find a peak in a scan

This synthetic scan samples energy every 2 eV. The fitted peak position is reported in eV. For the default convolution method, the reported height is the height of the filtered response.

```python
import numpy as np
from cherry_peak import make_strategy

energy = np.arange(100.0, 302.0, 2.0)
intensity = 4 * np.exp(-0.5 * ((energy - 200.013) / 10.0) ** 2)

finder = make_strategy()
peak = finder.find_max(energy, intensity)
print(f"{peak.peak_x:.3f} eV, response {peak.peak_y:.3f}")
# 200.013 eV, response 2.542
```

Supply two nonempty, finite, one-dimensional arrays of equal length. The x coordinates must follow a uniform grid and can ascend or descend. For a signal without coordinates, pass `np.arange(len(signal))` as x. Invalid scan data raises `ValueError`. The finder leaves both input arrays unchanged.

### Choose a strategy

`available_strategies()` lists the built-ins and all external finders loaded in this
Python process. Add a directory to `CHERRY_PEAK_STRATEGY_PATH` to discover more
finders. Restart Python to forget a loaded directory or pick up new or edited files in it.
If another thread is loading extensions, a lookup can wait up to 10 seconds for
the registry lock before raising `ValueError`. Built-in lookups skip discovery.

Select an external finder with `make_strategy(name)` to use its own defaults. Pass
`make_strategy(name, scale_factor=500)` to override the resolution if its constructor
accepts the keyword. The scale factor must be a positive integer. An external finder
that does not accept it raises `ValueError`. Omit the kernel and window or pass `None`.
The [extension guide](max-finder-strategies.md) describes `@register_strategy` and the search path.

`make_strategy(name="convolution", *, kernel=None, scale_factor=1000, window=None)` returns a `MaxFinderStrategy` with these defaults for built-in methods.

| Name | Peak position | Meaning of `peak_y` |
|---|---|---|
| `convolution` | Maximum of the convolution response | Estimated convolution height |
| `xcorr` or `cross_correlation` | Maximum of the cross-correlation with the supplied kernel | Estimated correlation height |
| `argmax` | Local parabolic refinement of an isolated interior maximum, with the measured position as fallback | Fitted or measured signal height |
| `cog` or `center_of_gravity` | Centroid of positive weights above the fifth-percentile baseline, optionally within a `window` of original samples around the maximum | Input signal interpolated at the centroid. If all weights vanish, the finder falls back to the maximum |

Convolution and cross-correlation use a Gaussian by default. Their positive integer `scale_factor` is the number of subdivisions per measured interval. At scale 1 the filter uses the original grid. Argmax and center of gravity estimate positions directly. Only the two filter methods accept a kernel, and only center of gravity accepts `window`.

### Construct a strategy directly

Import concrete classes from `cherry_peak.strategies`. In a signature, `*` marks the following parameters as keyword-only.

| Constructor | Parameters and defaults |
|---|---|
| `ArgmaxStrategy()` | Takes no arguments. |
| `CenterOfGravityStrategy(window=None)` | `window` is an optional positive integer in original samples. The default uses the full scan. |
| `ConvolutionStrategy(kernel, *, scale_factor=1, debug=False)` | Supply a `Kernel` instance. `scale_factor` is a positive integer giving subdivisions per measured interval. `debug=True` prints diagnostics and requests a plot. |
| `CrossCorrelationStrategy(kernel, *, scale_factor=1, debug=False)` | Takes the same arguments as convolution and reverses the kernel when computing the response. |
| `AutocorrelationStrategy()` | Takes no arguments. This historical strategy is available by direct construction. |

**The scale default depends on the entry point.** Direct filter constructors use `scale_factor=1`. For built-in filters, the `make_strategy()` factory and CLI use `1000`. To get the CLI defaults by direct construction, use `ConvolutionStrategy(GaussianKernel(), scale_factor=1000)` with `GaussianKernel` from `cherry_peak.kernels`.

### Read the result

Finders return a `MaxResult`. To construct one in your own strategy, import it from `cherry_peak` and pass `peak_index` (int), `peak_x` (float), `peak_y` (float), `score` (float or `None`), and `method` (str), in that order or by keyword. The sixth parameter, `extra`, is optional and defaults to a fresh dictionary for each result. Pass `score=None` for a strategy without a score.

| `MaxResult` field | Meaning for a factory-created finder |
|---|---|
| `peak_x`, `peak_y` | Estimated position and method-specific height, including estimates between samples |
| `peak_index` | Floor of the fractional row index in the original input order |
| `extra["fractional_index"]` | Peak location in original row units, also for descending input |
| `method` | Method identifier, such as `convolution:gaussian` or `center_of_gravity` |
| `score` | Response height for the two filter methods, otherwise `None` |
| `extra["scale_factor"]` | Working-grid subdivision factor for the two filter methods |

Filters assume zero signal beyond the measured domain and search within the measured x range, endpoints included. On a flat maximum, the peak is the midpoint of the plateau. For separate equal maxima, the lowest physical x wins in either scan direction. These rules apply to the curve being searched. Center of gravity uses its centroid when it has nonzero weights.

## Configure a kernel

`make_kernel(name="gaussian", **parameters)` returns a `Kernel`. Widths use original sample intervals. The five built-in shapes accept an optional positive integer `length` giving the number of original support samples.

Import these classes from `cherry_peak.kernels`. Each signature below lists all constructor arguments and their defaults.

| Factory name | Class constructor | Parameter meanings |
|---|---|---|
| `gaussian` | `GaussianKernel(sigma=None, length=None)` | `sigma` is the positive standard deviation. The default is `max(1, 0.06 * N)` for a scan of N rows. |
| `boxcar` | `BoxcarKernel(width, length=None)` | `width` is the positive integer width of the rectangular window. |
| `mexican_hat` | `MexicanHatKernel(sigma, length=None)` | `sigma` is the positive standard deviation of the underlying Gaussian. |
| `pearson_vii` | `PearsonVIIKernel(fwhm, m, length=None)` | `fwhm` is the positive full width at half maximum. The shape exponent `m` must exceed 0.5. |
| `pearson_vi` | `PearsonVIKernel(alpha, beta, length=None, orientation="right", scale=None)` | Shape parameters require `alpha > 1` and `beta > 0`. Tail orientation is `"left"` or `"right"` in physical x. `scale` is a positive width in original intervals. With `scale=None`, it is one tenth of the explicit length (or scan row count), with a minimum of 1. |
| `custom` | `CustomKernel(arr, normalize=False, center=False)` | `arr` is a finite, nonempty, 1-D coefficient array with at least one nonzero entry. The constructor copies it. `center=True` shifts the first maximum to index `len(arr) // 2` and zero-fills vacated positions. |

For the five built-in shapes, `length=None` uses the scan row count rounded up to an odd number. A positive integer `length` sets the support explicitly. The custom factory takes `coefficients=...`. The direct constructor calls this argument `arr`. Its `normalize` flag controls the older `array(x)` method. By default, that method returns the resampled coefficients at their original amplitude. The built-in kernels implement `sampled(n, scale_factor)`, which normalizes the working-grid coefficients to unit absolute sum. For an existing `Kernel` subclass that implements only `array(x)`, the filter passes the ascending physical x coordinates subdivided at the selected scale. For instance, a 2 eV step at scale 4 gives the subclass a 0.5 eV step.

For example, the measured intensity reaches 8 at 900 eV. A three-coefficient smoothing kernel gives a peak response of 4 at the same energy. The same finder works on the reversed scan.

```python
import numpy as np
from cherry_peak import make_kernel, make_strategy

energy = np.array([896, 898, 900, 902, 904])
intensity = np.array([0, 0, 8, 0, 0])
kernel = make_kernel("custom", coefficients=[1, 2, 1])
finder = make_strategy("convolution", kernel=kernel, scale_factor=1)

for x, y in [(energy, intensity), (energy[::-1], intensity[::-1])]:
    peak = finder.find_max(x, y)
    print(peak.peak_x, peak.peak_y)  # 900.0 4.0
```

A custom kernel's midpoint defines zero offset. Each adjacent pair of coefficients spans one original sample interval. To inspect the coefficients used for a particular scan, call `kernel.sampled(n, scale_factor)`. For M custom coefficients and scale S this returns `(M - 1) * S + 1` coefficients normalized to unit absolute sum. For mixed-sign coefficients, resampling preserves the positive and negative totals of the normalized original kernel separately. A unit constant signal therefore gives the same interior response at every scale, including zero for a zero-sum kernel.

## Map a harmonic peak to gap and energy

### HarmonicAnalyzer constructor

`HarmonicAnalyzer(debug=False, max_finder_method=MaxFinderMethod.DEFAULT)`

| Parameter | Type and default | Effect |
|---|---|---|
| `debug` | bool, `False` | Enables diagnostic output and requests plots for the analyzer’s legacy Gaussian and custom filter paths. The `HASMI_PLOT` environment setting can override this flag. |
| `max_finder_method` | `MaxFinderMethod`, default `MaxFinderMethod.DEFAULT` | Selects the initial analyzer method. Use `DEFAULT` for a discrete maximum, `COG` for center of gravity, `GAUSSIAN` for Gaussian filtering, or `CUSTOM` for a supplied kernel. Import the enum from `cherry_peak`. |

`HarmonicAnalyzer.analyze()` divides the intensity column by ring current before finding the peak. It returns the original DataFrame, the gap at the selected row, and the energy interpolated at the peak index. Missing required columns or an empty or entirely NaN normalized series yield `(None, None, None)`.

```python
import pandas as pd
from cherry_peak import HarmonicAnalyzer

data = pd.DataFrame({
    "intensity": [2.0, 9.0, 8.0],
    "ring":      [1.0, 1.0, 2.0],
    "gap":       [6.0, 6.1, 6.2],
    "energy":    [900.0, 902.0, 904.0],
})
analyzer = HarmonicAnalyzer()
_, gap, energy = analyzer.analyze(
    data, intensity_col="intensity", gap_col="gap", idenergy_col="energy",
    ring_current_col="ring", label="reference",
)
print(gap, energy)  # 6.1 902.0
```

`GAUSSIAN` and `CUSTOM` use the analyzer's legacy upsampling conventions. For example, construct `HarmonicAnalyzer(max_finder_method=MaxFinderMethod.GAUSSIAN)` after importing `MaxFinderMethod` from `cherry_peak`, and pass `scale_factor=100, fullwidth=1.0` to `analyze()`. Each call uses its own filter settings. For `MaxFinderMethod.CUSTOM`, pass the coefficient array as `convolution_kernel` on every call. To use the generic filtering conventions with a DataFrame, call `analyzer.set_max_strategy(make_strategy(...))` before `analyze()` and set the kernel and scale factor on that strategy.

With a generic finder installed, a uniformly spaced energy scan uses physical energy as x. On a nonuniform energy scan, the finder uses row intervals oriented in the direction of increasing energy. On a fixed-energy scan, the moving gap gives the direction. An asymmetric filter therefore keeps its physical orientation when the DataFrame is reversed. The legacy enum methods and existing user-defined strategies receive row indices.

A zero ring current leaves a missing normalized intensity at that row. Generic argmax in the analyzer searches the valid rows at their original positions and refines a peak only when both adjacent measurements are available.

[Command-line guide](cli.md) · [Project README](../README.md)
