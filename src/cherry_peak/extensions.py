from __future__ import annotations

import hashlib
import importlib
import inspect
import keyword
import logging
import os
import stat
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec, SourceFileLoader
from importlib.util import spec_from_file_location
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from .strategies import MaxFinderStrategy

_StrategyClass = TypeVar("_StrategyClass", bound="type[MaxFinderStrategy]")
_pending_exports: dict[str, list[tuple[str, type[MaxFinderStrategy]]]] = {}
_exports_lock = threading.Lock()
logger = logging.getLogger(__name__)


class StrategyExtensionError(ValueError):
    """An extension could not be loaded or configured."""


def _constructor_signature(cls) -> inspect.Signature:
    # We only need the arguments. Python 3.14 can read type hints as plain text.
    options = {}
    if sys.version_info >= (3, 14):
        from annotationlib import Format

        options["annotation_format"] = Format.STRING
    return inspect.signature(cls, **options)


def register_strategy(cls: _StrategyClass) -> _StrategyClass:
    """ Export a concrete finder under its own name during discovery. """
    from .strategies import MaxFinderStrategy

    if not inspect.isclass(cls) or not issubclass(cls, MaxFinderStrategy) or inspect.isabstract(cls):
        raise StrategyExtensionError("@register_strategy requires a concrete MaxFinderStrategy subclass")
    name = vars(cls).get("name")
    if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
        raise StrategyExtensionError(f"{cls.__qualname__} must define its own valid strategy name")
    try:
        _constructor_signature(cls).bind()
    except (TypeError, ValueError) as exc:
        raise StrategyExtensionError(f"{name!r} must support construction without arguments: {exc}") from exc
    with _exports_lock:
        exports = _pending_exports.get(cls.__module__.partition(".")[0])
        if exports is not None:
            exports.append((name, cls))
    if exports is not None and logger.isEnabledFor(logging.DEBUG):
        logger.debug("Found strategy %r in %s on thread %s", name, _class_source(cls),
                     threading.current_thread().name)
    return cls


@contextmanager
def _collect_exports(roots):
    # A worker importing a helper adds its finder to the same batch.
    exports = []
    try:
        with _exports_lock:
            _pending_exports.update(dict.fromkeys(roots, exports))
        yield exports
    finally:
        with _exports_lock:
            for namespace in roots:
                _pending_exports.pop(namespace, None)


def _namespace(root: Path) -> str:
    """ each extension folder gets its own internal name """
    return "_cherry_peak_strategies_" + hashlib.sha256(os.fsencode(root)).hexdigest()


def _path_mode(path: Path) -> int:
    # Skip missing files. If access is denied, stop so discovery can retry later.
    try:
        return path.stat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return 0
    except OSError as exc:
        logger.debug("Cannot inspect extension path %s: %s", path, exc)
        raise


def _source_is_file(path: Path) -> bool:
    return stat.S_ISREG(_path_mode(path))


def _entries(root: Path) -> list[str]:
    """ List the public Python modules and packages in this folder, sorted by name."""
    names = []
    for entry in sorted(root.iterdir()):
        if entry.name.startswith((".", "_")):
            continue
        mode = _path_mode(entry)
        if stat.S_ISDIR(mode) and _source_is_file(entry / "__init__.py"):
            name = entry.name
        elif entry.suffix == ".py" and stat.S_ISREG(mode):
            name = entry.stem
        else:
            continue
        if not name.isidentifier() or keyword.iskeyword(name):
            raise StrategyExtensionError(f"Invalid extension module name: {entry}")
        if name in names:
            raise StrategyExtensionError(f"Both {root / (name + '.py')} and {root / name} define {name!r}")
        names.append(name)
    return names


class _ExtensionSource(SourceFileLoader):
    """ Read extension code from its source file so a retry picks up fresh edits. """
    def get_code(self, fullname):
        logger.debug("Loading extension source %s", self.path)
        # A same-size edit after a failed import may have the same timestamp as its .pyc.
        return self.source_to_code(self.get_data(self.path), self.path)


class _ExtensionFinder(MetaPathFinder):
    """
    Load extensions and their helper modules directly from their .py files.
    """

    def __init__(self):
        self.roots: dict[str, Path] = {}

    def find_spec(self, fullname, path=None, target=None):
        namespace, _, suffix = fullname.partition(".")
        root = self.roots.get(namespace)
        if root is None:
            return None
        if not suffix:
            spec = ModuleSpec(fullname, loader=None, is_package=True)
            spec.submodule_search_locations = [str(root)]
            return spec
        entry = root.joinpath(*suffix.split("."))
        module = entry.with_suffix(".py")
        package = entry / "__init__.py"
        has_module = _source_is_file(module)
        if _source_is_file(package):
            if has_module:
                logger.debug("Conflicting extension sources %s and %s", module, package)
                raise StrategyExtensionError(f"Both {module} and {package} define {suffix!r}")
            source = package
        elif has_module:
            source = module
        else:
            return None
        return spec_from_file_location(fullname, source, loader=_ExtensionSource(fullname, str(source)))


def _import_entry(namespace: str, root: Path, name: str) -> None:
    """ Load one extension, report file path if loading fails. """
    try:
        importlib.import_module(f"{namespace}.{name}")
    except (Exception, SystemExit) as exc:
        source = root / name / "__init__.py"
        if not source.is_file():
            source = root / (name + ".py")
        raise StrategyExtensionError(f"Cannot import strategy extension {source}: {exc}") from exc


def _class_source(cls) -> str:
    """ Get class name and the path. """
    return f"{inspect.getfile(cls)} ({cls.__qualname__})"


@dataclass
class _Registry:
    """ One successfully published batch together with all earlier batches. """
    loaded_paths: set[Path] = field(default_factory=set)
    classes: dict[str, type[MaxFinderStrategy]] = field(default_factory=dict)

    def updated(self, roots, exports, reserved):
        classes = self.classes.copy()
        for name, cls in exports:
            other = reserved.get(name)
            if name in classes:
                other = _class_source(classes[name])
            if other is not None:
                raise StrategyExtensionError( f"Duplicate strategy {name!r} in {_class_source(cls)}; conflicts with {other}")
            classes[name] = cls
        return _Registry(self.loaded_paths.union(roots.values()), classes)


class StrategyExtensionLoader:
    """Stage complete batches. The factory serializes calls to load()."""

    def __init__(self):
        self._registry = _Registry()
        self._finder = _ExtensionFinder()

    def _new_roots(self) -> dict[str, Path]:
        roots = {}
        search_path = os.environ.get("CHERRY_PEAK_STRATEGY_PATH", "")
        logger.debug("CHERRY_PEAK_STRATEGY_PATH=%r", search_path)
        for value in search_path.split(os.pathsep):
            if not value:
                continue
            root = Path(value).expanduser().resolve()
            # A folder that loaded successfully keeps its finders until Python exits.
            if root in self._registry.loaded_paths:
                logger.debug("Skipping previously loaded extension directory %s", root)
                continue
            if not stat.S_ISDIR(_path_mode(root)):
                raise StrategyExtensionError(f"Strategy path is not a directory: {root}")
            roots[_namespace(root)] = root
        return roots

    def load(self, reserved: dict[str, str]) -> dict[str, type[MaxFinderStrategy]]:
        """Return the registry after validating all newly configured directories."""
        with _exports_lock:
            if _pending_exports:
                raise StrategyExtensionError("Recursive strategy discovery during extension import")
        try:
            roots = self._new_roots()
            if roots:
                self._load_batch(roots, reserved)
        except (OSError, RuntimeError) as exc:
            raise StrategyExtensionError(f"Cannot load strategy path: {exc}") from exc
        return self._registry.classes

    def _load_batch(self, roots, reserved):
        """Load the new folders and register their strategies only if they all load successfully."""
        previous = {k: v for k, v in sys.modules.copy().items() if k.partition(".")[0] in roots}
        try:
            # Keep one finder so helpers imported later get the same name checks.
            self._finder.roots.update(roots)
            if self._finder not in sys.meta_path:
                sys.meta_path.insert(0, self._finder)
            with _collect_exports(roots) as pending:
                for namespace, root in roots.items():
                    logger.debug("Scanning extension directory %s", root)
                    for name in _entries(root):
                        _import_entry(namespace, root, name)
            self._registry = self._registry.updated(roots, pending, reserved)
        except BaseException:
            for namespace in roots:
                self._finder.roots.pop(namespace, None)
            if not self._finder.roots and self._finder in sys.meta_path:
                sys.meta_path.remove(self._finder)
            for name in sys.modules.copy():
                if name.partition(".")[0] in roots:
                    del sys.modules[name]
            sys.modules.update(previous)
            logger.debug("Rolled back extension discovery after a failed load", exc_info=True)
            raise
        else:
            logger.debug("Registered %d external strategies from %d new directories", len(pending), len(roots))
