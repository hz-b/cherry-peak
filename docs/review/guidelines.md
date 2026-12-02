# Code review guidelines for cherry-peak

Review the change against the calculated results.
Read `AGENTS.md`, `CONTRIBUTING.md`, changed code, and relevant tests.
Apply the checks below where the change can affect them.

## Numerical correctness

- Verify results against the analyzer method and settings the caller selected.
- Check that a known peak maps to the correct physical coordinates in both scan directions.
- Use an asymmetric kernel to check alignment and a constant signal to check gain.
- Within the measured range, preserve unique maxima, return plateau midpoints, and break ties by choosing the lowest physical x.

## Evidence for reproducing HASMI

- Record the reference scan, then compare peak positions within a justified tolerance and heights only when their definitions agree.
- For the paper's Mexican Hat example at scale 200, sigma 2000 on the working grid corresponds to 10 original intervals. A working length of 12001 corresponds to 61 original samples because `(61 − 1) × 200 + 1 = 12001`. Also check ring-current normalization, including zero current, and whether the reference run used repeat/hold or linear interpolation.
- Use synthetic tests for peak selection in Figure 3 and off-grid localization in Figure 4, and verify measured results against the reference scan and output.

The reference is A. Balzer et al., ICALEPCS 2025, THAG004, especially Eqs. (3)–(4) and Figs. 3–4. [Paper (PDF)](https://proceedings.jacow.org/icalepcs2025/pdf/THAG004.pdf)

## Interfaces and findings

- Keep method selection, validation, and numerical work in the library. The CLI reads input and formats output. Equivalent CLI and Python calls must agree. Successful CLI output is one `peak_x peak_y` line. Errors go to stderr with a nonzero status. Keep calculations usable offline, preserve caller-owned arrays, and make plots or file writes opt-in.
- For changes to resampling or filtering, check runtime and peak memory at the default scale of 1000 on a representative scan. Run the relevant regression tests, `make test`, and `make lint`. Document intentional changes to numerical results, defaults, or public interfaces.
- Report actionable issues introduced or worsened by the change. Cite the new file and line, describe the triggering input and observed consequence, and give the expected behavior. Request a test when it would catch a specific regression.
