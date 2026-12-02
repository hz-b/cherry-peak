# Contributing to cherry_peak

Cherry-peak finds peaks in scan data: max-finder strategies, convolution kernels, and the
harmonic peak evaluation. These guidelines are written for contributors and AI agents.

## Making changes

- Read the relevant implementation and tests before editing.
- Keep changes focused. Preserve unrelated work and avoid incidental refactoring.
- Preserve public APIs, defaults, and numeric results unless the task explicitly
  changes them. Document intentional behavior changes.
- Keep Python 3.9..3.14 compatibility.
- Comment on context, e.g. reasons or measurement assumptions that the code cannot explain.

## Dependencies

- Runtime dependencies are `numpy`, `pandas`, and `scipy`. Do not import EPICS, kiwi-scan,
  seq-quince, or matplotlib at module level. `tests/test_dependencies.py` checks this.
- Beamline logic (PVs, scans, state machines, YAML configuration) belongs in
  [mango-go](https://github.com/hz-b/mango-go), not here.
- Optional features import their package on demand and degrade without it,
  like the debug plots in `src/cherry_peak/utils.py`.

## Strategies and kernels

- Strategies are located in `src/cherry_peak/strategies.py`. Follow `MaxFinderStrategy`:
  `find_max(x, y)` returns a `MaxResult` and does not modify its inputs.
- Kernels are located in `src/cherry_peak/kernels.py`. The generic finder uses
  `Kernel.sampled(n, scale_factor)` at the selected working-grid spacing. Preserve
  support in original sample units and center the origin between the two ends.
  For existing subclasses implementing only `array(x)`, pass the physical working grid.
- `HarmonicAnalyzer` in `src/cherry_peak/ha_core.py` maps `MaxFinderMethod` values to strategies.
  The `GAUSSIAN` and `CUSTOM` methods keep the legacy upsampling behavior, which the parity tests compare.
- Logging: lazy formatting, and no output in per-sample loops.

## Validation

Run:

```bash
make lint && make test
```

### Unit tests

Unittests are located in tests. Use unittest.TestCase with synthetic data.
Tests must not open plot windows or write files outside a temporary directory.

## Notes

- Code must run on Python 3.8: no `match`, no `list[int]` at runtime, no parenthesized context managers, no `str.removeprefix`.
  Check both syntax and standard-library availability.
- Verify the change. Add focused tests.


## Code design guidelines

Pylint limits are set in `pyproject.toml`. They are guardrails, not targets.

**Do not raise limits to silence a warning.** If a function trips a limit,
first ask whether it does more than one job, and split it if so.

**Function size and shape**
- Prefer several small functions with clear names over one long function.
- Early returns for guard clauses are fine. Keep them near the top of the function.
- Keep local variables close to where they're used, and remove intermediates that
  only pass a value along.

**Arguments**
- Don't bundle arguments just to get under `max-args`. Group them only when
  they're a real domain concept that travels together (e.g. a `ConnectionConfig`).
- If a function legitimately needs many parameters, add a targeted
  `# pylint: disable=too-many-arguments` on that function, with a short reason
  if it isn't obvious.

**Suppressions**
- Use `# pylint: disable=<check>` on the specific line or function, never
  project-wide, unless the whole project agrees on it in a discussion.
- Every suppression should be narrow and, where the reason isn't obvious, explained in a comment.

**When an AI assistant writes code for this project**
- Ask it to keep functions focused and to split any function that exceeds the limits
  instead of adding a suppression.
- Review generated code for unnecessary intermediate variables and wrapper
  objects created only to reduce argument counts.
