# Add a max finder strategy to cherry-peak

In order to write a max finder, implement a class, that tells cherry-peak how to find a max:
- Derive the new class from MaxFinderStrategy, for example `class MyPeakFinder(MaxFinderStrategy):`.
- Set the class attribute name to a short identifier, for example name = "my_peak_finder".
- Implement find_max(self, x, y) to locate the peak and return a `MaxResult`.

## Install and select a named finder

Put @register_strategy above your class and give it a unique name.
A finder can constructor can accept `scale_factor` but must work without arguments.
Then, this class can directly be imported.

From the source checkout, try the [absolute-peak example](../examples/strategies/absolute_peak.py).

```sh
export CHERRY_PEAK_STRATEGY_PATH="$PWD/examples/strategies"
printf '900 0\n902 -8\n904 -8\n906 0\n' | cherry-peak-max --method absolute_peak
# 903.0 8.0
```

In Python, `available_strategies()` lists the sorted canonical names and
`make_strategy("absolute_peak")` selects this finder. Import both from `cherry_peak`.
The factory calls your class without arguments unless the caller supplies a scale
factor. To support this option, accept `scale_factor` as a keyword and give it a
default. For example, a finder that delegates to convolution could use this constructor.

```python
def __init__(self, *, scale_factor=200):
    self._finder = make_strategy("convolution", scale_factor=scale_factor)
```

This finder uses 200 subdivisions per measured interval by default. A caller can
override it with `make_strategy(name, scale_factor=500)` or `--scale-factor 500`.
The absolute-peak example has a no-argument constructor, so supplying a scale factor
for it raises a configuration error. Kernel and window options are reserved for built-ins.

List only trusted directories in `CHERRY_PEAK_STRATEGY_PATH`, separated by the platform path
separator (`:` on Linux). Loading a module executes Python code. 
Keep stdout quiet for CLI use.
Directories are searched in configured order.
Built-in finders work even if an extension folder is missing or broken. 
In CHERRY_PEAK_STRATEGY_PATH, blank entries are ignored, ~ is interpreted as home folder. 

Each directory can contain several public `.py` files and packages with `__init__.py`.
Immediate entries load in sorted order. Names beginning with a dot or underscore are
skipped during discovery. Packages can import their finders and helpers with relative
imports, such as `from .finder import MyFinder`. Each root has its own import namespace.
Reserve the four built-in names, their Python aliases and `autocorr`. Duplicate names,
ambiguous module names, unreadable directories and failed imports produce an error.

## Inputs and result

The generic finders accept two nonempty, finite, one-dimensional arrays of equal length. The scan coordinates `x` may increase or decrease on a uniform grid. For a signal without measured coordinates, use `np.arange(len(y))`. Keep both input arrays unchanged. 
Each finder checks its inputs directly or delegates to a validating built-in. Raise `ValueError` with the reason if the scan is unsupported.

| Result field | What to return |
|---|---|
| `peak_x` | Estimated position in the units of the supplied `x`, within its measured range. |
| `peak_y` | Estimated height at that position. Document whether this is a measured value, fitted height, or filter response. |
| `peak_index` | Integer row in the **original input order**. The generic finders take the floor of the fractional row. |
| `method` | A short identifier for the calculation. A simple finder can use `self.name`. |
| `score` | A method-specific score, or `None`. Supply this argument even when there is no score. |
| `extra` | Optional dictionary. For a sub-sample result, set `fractional_index` to the position in **original row intervals**. |

For a finder that searches a maximum, the generic convention is to return the midpoint of a flat maximum. If separate maxima have equal heights, choose the one at the lowest supplied x. If you reverse or upsample the scan internally, convert the result back to the caller’s coordinates and row order before returning it.

## Example: Find the signal value most distant from zero (absolute peak).

This finder searches the absolute signal and reports its fitted magnitude as `peak_y`. It reuses the built-in argmax strategy for validation, interpolation, and ties.

```python
from dataclasses import replace

import numpy as np
from cherry_peak import MaxFinderStrategy, MaxResult, make_strategy, register_strategy


@register_strategy
class AbsolutePeakStrategy(MaxFinderStrategy):
    """Locate the maximum of the absolute signal."""

    name = "absolute_peak"

    def __init__(self):
        self._argmax = make_strategy("argmax")

    def find_max(self, x: np.ndarray, y: np.ndarray) -> MaxResult:
        magnitude = np.abs(np.asarray(y, dtype=float))
        result = self._argmax.find_max(x, magnitude)
        return replace(result, method=self.name)
```

The two largest magnitudes in this scan are adjacent. Their midpoint lies at 903 eV, halfway between measured rows 1 and 2. Reversing the arrays puts the same peak halfway between rows 2 and 3.

```python
energy = np.array([900, 902, 904, 906, 908])
signal = np.array([0, -8, -8, 0, 3])
finder = AbsolutePeakStrategy()

peak = finder.find_max(energy, signal)
assert (peak.peak_x, peak.peak_y) == (903.0, 8.0)
assert (peak.peak_index, peak.extra["fractional_index"]) == (1, 1.5)

reverse = finder.find_max(energy[::-1], signal[::-1])
assert reverse.peak_x == 903.0
assert (reverse.peak_index, reverse.extra["fractional_index"]) == (2, 2.5)
```

## Use the same finder with HarmonicAnalyzer

```python
import pandas as pd
from cherry_peak import HarmonicAnalyzer

scan = pd.DataFrame({"energy": energy, "signal": signal, "ring": 1.0,
                     "gap": [6.0, 6.1, 6.2, 6.3, 6.4]})
analyzer = HarmonicAnalyzer()
analyzer.set_max_strategy(finder)
_, gap, peak_energy = analyzer.analyze(scan, "signal", "gap", "energy", "ring", "demo")
assert (gap, peak_energy) == (6.1, 903.0)
```

The analyzer calls this strategy and passes row numbers as `x` and intensity divided by ring current as `y`. 
For separate peaks of equal magnitude, this finder selects the earlier acquisition row.
On a descending scan from 906 to 900 eV with equal peaks at both ends, it therefore selects 906 eV.
Calling the same finder directly with energy as `x` selects 900 eV.

A zero ring current can leave a NaN in a partially valid scan. The example finder rejects that scan through argmax validation. 
If your finder skips missing readings, preserve the original row numbers.

The analyzer reads the gap from `peak_index` and interpolates energy from `extra["fractional_index"]`, falling back to `peak_index` when the key is absent. 
