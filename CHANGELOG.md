# Changelog

All notable changes to `cherry-peak` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added

- `cherry-peak-max` reads one signal or an equally spaced x/y scan from stdin and
  prints the estimated peak position and height. It defaults to Gaussian convolution
  at 1000 subdivisions per interval, with sigma equal to 6% of the input row
  count or one sample interval, whichever is larger.
- `make_strategy()` and `make_kernel()` expose the same choices to Python callers.

- Initial standalone package, extracted from the `monopy` `src/harmonic_analyzer/analyzer` sub-package.
  - Python imports use `cherry_peak` (`harmonic_analyzer.analyzer.strategies` is now `cherry_peak.strategies`).
  - Runtime dependencies are `numpy`, `pandas`, and `scipy` only.

### Changed

- Generic convolution and cross-correlation use kernel widths in original sample
  intervals and return the refined filter response height as `peak_y`. Generic
  argmax and center of gravity can now report fractional positions. See the
  CLI guide in the README for the input, edge, and tie conventions.
- Generic filters normalize their working-grid coefficients to unit absolute sum.
  When updating Python callers, remove the old `normalize_kernel` argument on
  filter strategies and the `normalize` argument on `PearsonVIKernel`.
  Convert any widths formerly given in upsampled units to original sample intervals.

- Debug plots import the kiwi-scan plotter on demand (optional extra `cherry-peak[plot]`).
  Without kiwi-scan they are skipped with a warning.
- `debug_arrays_info(..., plot=False)` returns after printing. It used to fail while exporting
  the (missing) plot series.

### Fixed

- Custom convolution kernels treat masked coefficients as zero at their original positions in both the harmonic analyzer and the generic finders.
- The legacy direct custom finder returns `(None, None, None)` when the remaining coefficient sum is zero or nonfinite. The `CUSTOM` analyzer adapter raises `ValueError` when every coefficient is zero or masked.
- Generic filters select the correct gap row for on-grid peaks and resolve competing response maxima consistently across direct and FFT convolution.
- Generic finders installed on a harmonic analyzer respect scan direction. Its generic argmax can use the remaining measurements when a zero ring current leaves individual rows missing.
- Resampling a signed custom kernel preserves its gain on a constant signal. The legacy `CustomKernel.array(x)` method defaults to unnormalized coefficients, and a width-one boxcar retains unit gain on a two-row grid.
- Existing `Kernel.array(x)` implementations receive the scan coordinates when called by a filter strategy.
- Uniform-grid validation handles large coordinate offsets, and center of gravity interpolates finite heights for large signals of opposite signs.
