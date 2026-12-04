# cherry-peak

`cherry-peak`: Peak finding for scan data. It provides max-finder strategies, convolution kernels, and the harmonic peak evaluation that maps a peak to undulator gap and energy.

## Documentation

- [Command-line](docs/cli.md) - Pipe a scan into `cherry-peak-max`, choose a method and kernel, and read the peak position and height.
- [Python API](docs/api.md) - Find peaks in arrays, reuse configured finders, and map a harmonic peak to gap and energy with `HarmonicAnalyzer`.
- [Strategies](docs/max-finder-strategies.md) - Max finder strategies.
- Contributers read CONTRIBUTION.md.

## Overview of Features

-   **HarmonicAnalyzer** - normalizes an intensity column by the ring current, finds the peak, and returns the
    gap and the (interpolated) energy at the peak.
-   **Max-finder methods** - `DEFAULT` (argmax), `COG` (center of gravity), `GAUSSIAN` (upsample + Gaussian filter),
    and `CUSTOM` (upsample + convolution with a user kernel), selected with `MaxFinderMethod`.
-   **Strategies** - `ArgmaxStrategy`, `CenterOfGravityStrategy`, `ConvolutionStrategy`, `AutocorrelationStrategy`,
    and `CrossCorrelationStrategy` implement `MaxFinderStrategy.find_max(x, y)` and return a `MaxResult`.
-   **Kernels** - `GaussianKernel`, `BoxcarKernel`, `MexicanHatKernel`, `PearsonVIIKernel`, `PearsonVIKernel`,
    and `CustomKernel` for user arrays.
-   **Extensions** - Add your own peak finder as a Python extension and select it by name with make_strategy("my_finder") or --method my_finder.

## Installation

```bash
pip install cherry-peak
```

For development, clone the repository and install it in editable mode:

```bash
pip install -e .
```

Library debug plots (`debug=True`, or `HASMI_PLOT=1` for harmonic analysis) use the plotter of [kiwi-scan](https://github.com/hz-b/kiwi-scan).
Install it with the optional extra; without it the plots are skipped with a warning:

```bash
pip install "cherry-peak[plot]"
```
## Environment Variables

```
CHERRY_PEAK_STRATEGY_PATH - Trusted directory to look for finder extensions
```

## Development

```bash
make help      # list targets
make lint      # pylint, ruff, pyright
make test      # pytest
make build     # sdist + wheel
make clean     # Remove local virtualenv and python generated files
make cscope    # Build cscope and ctags indexes
make tag       # create git tag
```

## License

MIT – see [LICENSE](https://github.com/hz-b/cherry-peak/blob/master/LICENSE).
