# cherry-peak-max

Read one scan from standard input and print its estimated peak position and height. Run `cherry-peak-max --help` for the list of options.

## Find a peak in an energy scan

```sh
printf '898 0\n900 2\n902 8\n904 2\n906 0\n' > scan.txt
cat scan.txt | cherry-peak-max
```

`cherry-peak-max` returns `peak_x peak_y`. For these five measurements the default Gaussian convolution reports a peak at **902 eV** with a **filtered height of approximately 4.09949**. The raw detector reading at 902 eV is 8.

Two layouts are accepted as input. Use whitespace between fields, one measurement per line. Blank lines and `#` comments are accepted.

| Fields | Interpretation |
|---|---|
| `y` | Signal only. The zero-based row index supplies x. |
| `x y` | Physical coordinate and signal. Coordinates must be uniformly spaced and strictly ascending or descending. |

## Choose a method

Use `--method NAME` to select a finder from `CHERRY_PEAK_STRATEGY_PATH`.
An external finder uses its own default resolution. Pass `--scale-factor 500` to
override it if the finder accepts that option. An unsupported scale factor, kernel
option, or window produces a configuration error. Bash completion suggests built-ins. Enter
site-specific names directly. See the [extension guide](max-finder-strategies.md).

| `--method` | Position and height |
|---|---|
| `convolution` (default) | Maximum of the signal convolved with the chosen kernel. Height is the response at that position. |
| `xcorr` | Maximum of the cross-correlation with the chosen kernel and its response height. Useful for matching a measured reference profile. |
| `argmax` | Use the peak and its two neighbors to estimate its position and height. If the peak is at either end, use the measured values. |
| `cog` | Fractional center of gravity after baseline subtraction, with the signal height interpolated there. `--window N` limits the calculation to a window of N original samples around the strongest measurement. |

With signal-only input, a fitted position can lie between row indices:

```sh
printf '9\n16\n15\n' | cherry-peak-max --method argmax
# 1.375 16.5625
```

## Set the filter width and resolution

The default Gaussian standard deviation is `max(1, 0.06 × number_of_data_rows)` in **original sample intervals**. For 50 rows at 2 eV per step, the default sigma is 3 intervals, or 6 eV. Set `--sigma` to choose another width.

Filtering linearly subdivides each measured interval according to `--scale-factor S`. The built-in filters default to 1000, so a 2 eV scan step gives a 0.002 eV working-grid step. Use `--scale-factor 1` to filter on the measured grid. Changing this factor preserves the kernel width in original sample units. Argmax and center of gravity estimate fractional positions directly on the original samples.

| `--kernel` | Options |
|---|---|
| `gaussian` (default) | Optional `--sigma` greater than zero. |
| `mexican_hat` | Required `--sigma` greater than zero. The negative side lobes reduce the response to broad features. |
| `boxcar` | Required `--width`, a positive integer in original samples. |
| `pearson_vii` | Required `--fwhm` greater than zero and shape parameter `--m` greater than 0.5. |
| `pearson_vi` | Required shape parameters `--alpha` greater than 1 and `--beta` greater than zero. Optional `--scale` sets the kernel scale in original intervals. `--orientation left` or `right` sets the tail direction in physical x (default `right`). |
| `custom` | Required `--kernel-file PATH`. Supplying the file selects this kernel automatically. |

For a built-in kernel, `--length N` sets its total support in original samples. For example, read the same scan from a file and select a Mexican Hat kernel with sigma 1 and length 7:

```sh
cherry-peak-max --kernel mexican_hat --sigma 1 --length 7 < scan.txt
```

## Use a custom kernel

Write one coefficient per line in order of increasing physical offset. Adjacent coefficients are one original sample interval apart. The midpoint of the file defines offset zero, falling halfway between the central coefficients for an even-length kernel. Resampling preserves this spacing in physical units and normalizes the coefficients to a unit sum of absolute values. For a mixed-sign kernel, positive and negative weights partly cancel and cherry-peak preserves that balance so the filtered value stays the same when the scale changes. 

```sh
printf '1\n2\n1\n' > kernel.txt
printf '0\n0\n8\n0\n0\n' | cherry-peak-max --method xcorr --kernel-file kernel.txt --scale-factor 1
# 2.0 4.0
```

Here the normalized center coefficient is 0.5, so an isolated input of 8 gives a peak response of 4.

## Edges and ties

The filters treat the signal outside the measured interval as zero and search within the interval, including its endpoints. An exact plateau gives its midpoint. If separate peaks tie, the one at the lowest physical x wins in either scan direction. The rule applies to the signal for argmax and the response for the filter methods. A broad peak with a unique maximum retains its estimated position.


[Python API](api.md) · [Project README](../README.md)
