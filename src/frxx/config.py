"""User configuration for import paths and CLI extensions."""

import importlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import warnings

from platformdirs import user_config_dir

from . import masks
from .utils.pathUtils import jsonToPath, pathToJson


OUTPUT_FORMATS = ("iq", "moments", "spectra")
CONFIG_SCHEMA = {"python_paths": list, "processors": dict, "decoders": dict, "masks": list}


def dotted_name(value):
    return isinstance(value, str) and all(part.isidentifier() for part in value.split("."))


class ConfigManager:
    def __init__(self, path=None):
        self.path = Path(path or os.environ.get("FRXX_CONFIG") or
                         Path(user_config_dir("frxx")) / "frxx.json").expanduser().resolve()

    def read(self):
        config = {key: kind() for key, kind in CONFIG_SCHEMA.items()}
        config["masks"] = [None] * masks.USER_MASK_COUNT
        try:
            with self.path.open(encoding="utf-8") as stream:
                values = json.load(stream)
        except FileNotFoundError:
            return config
        if not isinstance(values, dict):
            raise ValueError("Expected a JSON object")
        values.pop("imports", None)  # Legacy configs may still contain eager imports.
        for key, value in values.items():
            if key not in CONFIG_SCHEMA or not isinstance(value, CONFIG_SCHEMA[key]):
                raise ValueError(f"Invalid frxx config entry {key!r}")
            config[key] = value
        self._validate(config)
        return config

    def _validate(self, config):
        masks.user_flags(config["masks"])
        for value in config["python_paths"]:
            try:
                self._decode_path(value)
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(f"Invalid path JSON in python_paths: {value!r}") from error
        for kind, targets in config["processors"].items():
            if (kind not in OUTPUT_FORMATS or not isinstance(targets, list)
                    or not all(dotted_name(target) and "." in target for target in targets)
                    or len(targets) != len(set(targets))):
                raise ValueError(f"Invalid processor list for {kind!r}")
        for name, module in config["decoders"].items():
            if not name.isidentifier() or not dotted_name(module):
                raise ValueError(f"Invalid decoder registration {name!r}")

    def _decode_path(self, encoded):
        return (self.path.parent / jsonToPath(encoded)).resolve()

    @staticmethod
    def _append_path(path):
        name = str(path)
        if name not in sys.path:
            sys.path.append(name)
            importlib.invalidate_caches()

    def initialize(self):
        """Make configured paths available for on-demand imports."""
        try:
            config = self.read()
        except (OSError, ValueError) as error:
            warnings.warn(f"Could not read {self.path}: {error}", stacklevel=2)
            return
        for encoded in config["python_paths"]:
            self._append_path(self._decode_path(encoded))
        masks.configure(config["masks"])

    def write(self, config):
        self._validate(config)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False) as stream:
                temp = Path(stream.name)
                json.dump(config, stream, indent=2)
                stream.write("\n")
            temp.replace(self.path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    def add_path(self, path):
        path = Path(path).expanduser().resolve()
        if not path.is_dir():
            raise NotADirectoryError(path)
        config = self.read()
        if all(path != self._decode_path(encoded) for encoded in config["python_paths"]):
            config["python_paths"].append(pathToJson(path, isDir=True))
            self.write(config)
        self._append_path(path)
        return path

    def add_mask(self, index, name):
        if not 0 <= index < masks.USER_MASK_COUNT:
            raise ValueError(f"Mask slot must be between 0 and {masks.USER_MASK_COUNT - 1}.")
        config = self.read()
        names = config["masks"]
        if names[index] not in (None, name):
            raise ValueError(f"Mask slot {index} is already assigned to {names[index]}.")
        names[index] = name
        self.write(config)
        if self is USER_CONFIG:
            masks.configure(names)
        return masks.user_flags(names)[name]


USER_CONFIG = ConfigManager()
