# Contributing to cherry_peak

Cherry-peak finds peaks in scan data using peak-finding strategies and convolution kernels. 
For the harmonic analysis method and examples, 
see the HASMI paper by A. Balzer et al. (ICALEPCS 2025, Eqs. 3–4 and Figs. 3–4).

These guidelines are for contributors and AI agents.

## Making changes

- Read the relevant implementation and tests before editing.
- Keep changes focused. Preserve unrelated work and avoid incidental refactoring.
- Preserve public APIs, defaults, and numeric results unless the task explicitly
  changes them. Document intentional behavior changes.
- Keep Python 3.9..3.14 compatibility.
- Comment on context, e.g. reasons or measurement assumptions that the code cannot explain.

## Dependencies

- Runtime dependencies are `numpy`, `pandas`, and `scipy`. Do not import EPICS, kiwi-scan,
  seq-quince, or matplotlib at module level.
- Optional features import their package on demand. 
  If the package is missing, cherry-peak can still do its main job.

## Strategies and kernels

- MaxFinderStrategy.find_max(x, y) must return a MaxResult and leave both input arrays unchanged.
- Kernel.sampled(n, scale_factor) samples the kernel at the requested spacing. 
  Keep its width in original sample intervals as the scale changes, and place its origin halfway between its ends.
- If an existing kernel implements only array(x), pass it the physical x coordinates of the working grid.

## Extensions

Read the existing documents on how to write a finder and how to test it, see
- [Acceptance test and contract](docs/cherry-peak-extension-atdd.md) 
- [Max finder strategies](docs/max-finder-strategies.md)

## Validation

Run:

```bash
make lint && make test
```

### Unit tests

Unittests are located in tests. Use unittest.TestCase with synthetic data.
Tests must not open plot windows or write files outside a temporary directory.


## Code design guidelines

Pylint warns when a function has many variables, arguments, or branches. 
The limits are set in `pyproject.toml`. They are guardrails, not targets.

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

