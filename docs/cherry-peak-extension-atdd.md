# Peak finders in cherry-peak

A beamline scientist can install a Python peak finder in a trusted directory, select it by name in Python or on the command line, and use it in the harmonic analyzer.

Extensions execute Python on import and should keep stdout quiet.

## Contract for extensions

1. Derive a concrete class from `MaxFinderStrategy`. Put the bare `@register_strategy` decorator above it. Define its own class attribute, for example `name = "absolute_peak"`. The name is case-sensitive and must be a unique Python identifier other than a keyword. 
2. Make the constructor callable with no arguments. A finder that offers adjustable resolution can accept an optional keyword `scale_factor=200`. The library passes an override only when the caller provides one.
3. Implement `find_max(self, x, y)` and return `MaxResult(peak_index, peak_x, peak_y, score, method, extra)`. The finder validates the data itself or delegates to a validating finder. Preserve the caller's arrays and raise `ValueError` with a reason for unsupported input.
4. Report `peak_x` in the supplied x units and within the measured range. Document what `peak_y` measures. Supply `extra["fractional_index"]` for sub-sample analyzer results. `score` may be `None`, `method` describes the calculation, and `extra` defaults to an empty dictionary.

## List of acceptance scenarios for discovery and selection

| Starting condition | Action | Expected result |
|---|---|---|
| An unset or empty `CHERRY_PEAK_STRATEGY_PATH` | List `available_strategies()` | Get exactly `["argmax", "cog", "convolution", "xcorr"]`. Python also accepts `center_of_gravity` and `cross_correlation`. The CLI accepts their canonical names `cog` and `xcorr`. |
| A configured directory is missing or contains a broken module | List the available strategies or select an external finder, cherry-peak checks the configured extension folders. | If a folder is missing, cherry-peak raises a ValueError naming that folder. If a folder exists but a module fails to load, it raises a ValueError naming the file and explaining why it failed. In either case, the request stops. |
| Configure several directories in the search path, including an empty entry, a path using `~`, and two paths resolving to the same directory | Request the first listing | Ignore empty entries, expand `~`, visit each folder in configured order and their files/folders in alphabetical order. Load each public Python file or package once. Return all canonical strategy names sorted. |
| Two directories each contain a package with a relative import of its own helper | Load both directories | Each package uses its own helper. Public `.py` files and packages with `__init__.py` can export finders. Dot- and underscore-prefixed entries are skipped unless imported explicitly. |
| A peak finder class is invalid if it leaves a required method such as find_max() unimplemented, inherits name without setting its own, uses an invalid name such as my-finder, or requires an argument to create an instance. | cherry-peak discovers and tries to load the file containing the class | Tt rejects the extension and tells you which file caused the problem and why |
| A valid finder has an optional constructor argument, and its type hint mentions a type imported only for type checking, | cherry-peak loads that file | It rejects the extension and tells you which file caused the problem and why |
| Two exports (a class with `@register_strategy` and name `= "absolute_peak"`) use the same name, or an export uses a built-in name, either Python alias, or `autocorr` | Discover the exports | Reject the conflict and identify the name and conflicting sources or reserved name. Directory order never silently chooses a winner. |
| Both `helper.py` and `helper/__init__.py` define the same import | Discover that top-level entry or import that helper inside an extension package | Report the name conflict, including for a relative import delayed until the finder is used. |
| A valid finder fails in the constructor and raises an error when called | List, then construct by name | Listing does not run constructors. Each successful selection returns a fresh instance. A failing constructor reports the name and cause and leaves other finders available. An unknown name reports the available choices. |
| An external finder delegates to convolution, with its own default `scale_factor=2` | Select the finder in Python or on the command line with `scale_factor`| The scale used determines the expected result for the same scan. |
| An external finder accepts scale overrides | Pass 0, −1, `True`, 2.5 or `None` in Python | Reject each value with `ValueError`. For a finder with a no-argument-only constructor, even the explicit valid value 1000 is unsupported. |
| An external finder is selected | Supply a kernel, kernel shape, kernel file, or window on the CLI, or a non-`None` kernel or window in Python | In Python, leave out kernel and window arguments, or set them to None. If either value is given, cherry-peak reports an error. On the command line, if an option is wrong or the scan data is invalid, cherry-peak explains the problem on stderr, prints no peak on stdout, and exits with status 2.|
| An earlier directory has loaded successfully and a new batch contains good and broken entries | Request discovery, remove the bad batch from the path, then repair it and retry | If loading fails, cherry-peak reports the error, keeps previously loaded finders, and adds none of the new ones. |
| A directory has already loaded successfully | Remove it from the path, edit a finder, or add a new file to that directory | Its registered names stay available in this process. Restart with the directory configured to discover its edits or additional files. A newly configured directory can be discovered in the running process. |
| An extension is loading. | Another thread asks for the list of finders. | If loading finishes within 10 seconds, both calls get the list and the extension loads only once. |
| An extension is loading and waits for a background task to finish. | The background task imports a helper that defines another finder. | When loading finishes, the new finder appears in the list. |
| Cherry-peak is loading new finders. | The user presses Ctrl-C. | Cherry-peak registers none of the new finders and keeps the ones loaded earlier. |



## TODO
- Refactor: Move extra["fractional_index"] into the regular API
- Cleanup: the namespace, multiple names as cog for center_of_gravity are not used anymore