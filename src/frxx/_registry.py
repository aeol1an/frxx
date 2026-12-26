"""CLI processor and raw decoder registries."""

from importlib import import_module
from inspect import Parameter, signature
import json

from .config import OUTPUT_FORMATS, USER_CONFIG, dotted_name


_PROCESSOR_MODULES = {
    "iq": (),
    "moments": ("standard", "fuzzyDCA"),
    "spectra": ("standard", "fuzzyDCA"),
}
_BUILTIN_DECODERS = {"rk": "frxx.io.decoders.rk"}


def _builtin_processors(kind):
    if kind not in OUTPUT_FORMATS:
        raise ValueError(f"Unknown output format {kind!r}. Choose {', '.join(OUTPUT_FORMATS)}.")
    processors = {}
    for short in _PROCESSOR_MODULES[kind]:
        module = import_module(f"frxx.proc.{kind}.{short}")
        processors.update({
            f"{short}.{name}": f"{module.__name__}.{name}" for name in module.CLI_FUNCTIONS
        })
    return processors


def processor_names(kind):
    registered = _builtin_processors(kind)
    for target in USER_CONFIG.read()["processors"].get(kind, []):
        if target in registered or target in registered.values():
            raise ValueError(f"Processor {target!r} conflicts with an existing {kind} processor.")
        registered[target] = target
    return registered


def load_processor(target):
    module_name, _, name = target.rpartition(".")
    if not module_name or not dotted_name(target):
        raise ValueError("Expected a dotted processor name such as my_module.calculate.")
    module = import_module(module_name)
    function = getattr(module, name)
    if not callable(function):
        raise TypeError(f"{target!r} is not callable.")
    alternatives = getattr(module, "CLI_INPUT_ALTERNATIVES", {}).get(name)
    return module, function, alternatives


def register_processor(kind, target, validate):
    existing = processor_names(kind)
    if target in existing or target in existing.values():
        raise ValueError(f"Processor {target!r} is already registered for {kind}.")
    module, function, alternatives = load_processor(target)
    validate(kind, target, function, alternatives)
    config = USER_CONFIG.read()
    config["processors"].setdefault(kind, []).append(target)
    USER_CONFIG.write(config)
    return module


def decoder_names():
    return {**_BUILTIN_DECODERS, **_custom_decoders()}


def _custom_decoders():
    custom = USER_CONFIG.read()["decoders"]
    collisions = _BUILTIN_DECODERS.keys() & custom
    if collisions:
        raise ValueError(f"Decoder {min(collisions)!r} conflicts with a built-in decoder.")
    return custom


def _decoder_module(target):
    if not dotted_name(target):
        raise ValueError("Expected a dotted decoder module name.")
    module = import_module(target)
    if not all(callable(getattr(module, name, None)) for name in ("readIQ", "readIQBlock")):
        raise TypeError(f"Decoder {target!r} must expose readIQ and readIQBlock.")
    return module


def register_decoder(name, target):
    if not name.isidentifier():
        raise ValueError("Decoder name must be a Python identifier.")
    if name in decoder_names():
        raise ValueError(f"Decoder {name!r} is already registered.")
    module = _decoder_module(target)
    config = USER_CONFIG.read()
    config["decoders"][name] = target
    USER_CONFIG.write(config)
    return module


def decoder_reader(target):
    """Adapt a whole-file reader and block reader to the conversion pipeline."""
    def read(path, copy_iq, **kwargs):
        module = _decoder_module(target)
        iq = module.readIQ(path, **{"copy": copy_iq, **kwargs})
        try:
            source, = json.loads(iq.ds.attrs["source_files"])["files"]
            block_options = signature(module.readIQBlock).parameters
            block_kwargs = {
                **{
                    name: kwargs[name]
                    for name, param in block_options.items()
                    if name in kwargs and param.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
                },
                "path": source["file"],
                "ranges": source["idx"],
            }
        except Exception:
            iq.ds.close()
            raise
        return iq, f"{target}.readIQBlock", block_kwargs

    return read


BUILTIN_READERS = {name: decoder_reader(target) for name, target in _BUILTIN_DECODERS.items()}
