"""Build the frxx CLI completion cache by introspecting processors and decoders."""
from __future__ import annotations

import inspect
from pathlib import Path

from _frxx_cli import (
    SUPPORTED_SHELLS,
    _ACTION_FLAGS,
    _FORMATS,
    complete_words,
    completion_script,
    run_hidden_complete,
)


def _processor_flags(kind: str, func_name: str, target: str) -> tuple[list[str], str | None]:
    from . import _registry
    from .proc._cli import _algorithm_parser

    try:
        module, function, alternatives = _registry.load_processor(target)
        parser, _ = _algorithm_parser(kind, func_name, function, alternatives)
        flags: list[str] = []
        for action in parser._actions:
            for opt in action.option_strings:
                if opt not in flags:
                    flags.append(opt)
        src = inspect.getsourcefile(function) or getattr(module, "__file__", None)
        return flags, str(Path(src).resolve()) if src else None
    except Exception:
        return list(_ACTION_FLAGS["process"]), None


def build_completion_cache(*, version: str, config_path: Path, config_mtime_ns: int | None) -> dict:
    """Introspect all available decoders and processors and return a cacheable dict."""
    from . import _registry

    try:
        decoders = list(dict.fromkeys([*_registry.BUILTIN_READERS, *_registry.decoder_names()]))
    except Exception:
        decoders = list(_registry.BUILTIN_READERS)

    processors: dict[str, dict[str, list[str]]] = {}
    module_mtimes: dict[str, int] = {}
    for kind in _FORMATS:
        entries: dict[str, list[str]] = {}
        try:
            names = _registry.processor_names(kind)
        except Exception:
            names = {}
        for func_name, target in names.items():
            flags, src = _processor_flags(kind, func_name, target)
            entries[func_name] = flags
            if src and src not in module_mtimes:
                try:
                    module_mtimes[src] = Path(src).stat().st_mtime_ns
                except OSError:
                    pass
        processors[kind] = entries

    return {
        "frxx_version": version,
        "config_path": str(config_path),
        "config_mtime_ns": config_mtime_ns,
        "module_mtimes": module_mtimes,
        "decoders": decoders,
        "processors": processors,
    }


__all__ = [
    "SUPPORTED_SHELLS",
    "build_completion_cache",
    "complete_words",
    "completion_script",
    "run_hidden_complete",
]
