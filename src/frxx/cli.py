import argparse
from glob import glob
import json
from pathlib import Path
import sys
import warnings

from .utils import pathUtils


_RECIPE = "frxx_delayed_compute"
_FRXX_PATTERN = "*frxx*.nc"
_SHARED_OPTIONS = {
	"dest": {"flags": ("--dest",), "type": Path, "metavar": "DIR",
			 "help": "Output directory. Defaults to ./frxxIQ for conversion and QC, or the source directory for variable edits."},
	"source_dir": {"flags": ("--source",), "type": Path, "metavar": "DIR",
				   "help": "Input directory for --resolvevars or --omitvars (default: current directory)."},
}
_VAR_OPTIONS = {name: _SHARED_OPTIONS[name] for name in ("source_dir", "dest")}

# Keys inside each action are argparse destinations. The rebase keys also
# match the dependency types used in the file headers.
_COMMAND_OPTIONS = {
	"fromraw": {
		"dest": _SHARED_OPTIONS["dest"],
		"copyiq": {"flags": ("--copyiq",), "action": "store_true",
				   "help": "Store IQ samples in the converted files."},
	},
	"rebase": {
		"source": {"flags": ("--sourcefilepath", "-sourcefilepath"), "type": Path, "metavar": "DIR",
				   "help": "New directory for original raw source files."},
		"IQ": {"flags": ("--iqpath",), "type": Path, "metavar": "DIR",
			   "help": "New directory for frxx IQ dependencies."},
		"moments": {"flags": ("--momentpath",), "type": Path, "metavar": "DIR",
					"help": "New directory for moment dependencies."},
		"spectra": {"flags": ("--spectrapath",), "type": Path, "metavar": "DIR",
					"help": "New directory for spectra dependencies."},
	},
	"qciq": {"dest": _SHARED_OPTIONS["dest"]},
	"resolvevars": _VAR_OPTIONS,
	"omitvars": _VAR_OPTIONS,
}


def _read_rk(path: Path, copy_iq: bool, **kwargs):
	from .io.decoders.rk import readIQ

	iq = readIQ(path, **{"copy": copy_iq, **kwargs})
	source, = json.loads(iq.ds.attrs["source_files"])["files"]
	block_kwargs = {**(kwargs.get("reader_kwargs") or {}), "path": source["file"], "ranges": source["idx"]}
	return iq, "frxx.io.decoders.rk.readIQ.readIQBlock", block_kwargs


# Each decoder returns the IQ object, its delayed reader, and reader kwargs.
_RAW_DECODERS = {"rk": _read_rk}


def _convert_raw(reader, path: Path, dest: Path, copy_iq: bool, *,
				 verbose: bool = False, reader_kwargs: dict | None = None):
	from .io import DelayedCompute

	if verbose:
		print(f"Opening {path}", flush=True)
	iq, function, kwargs = reader(path, copy_iq, **(reader_kwargs or {}))
	try:
		output = dest / iq.constructFilename()
		if output.exists():
			raise FileExistsError(f"Output already exists: {output}")
		recipe = DelayedCompute(filePath=output)
		recipe.addComputation(function, iq.dataVars, kwargs, scope="file")
		iq.setDelayedCompute(recipe)
		if verbose:
			print(f"Saving {output.resolve()}", flush=True)
		iq.save(output, omit=() if copy_iq else iq.dataVars)
	finally:
		iq.ds.close()


def _from_raw(reader, patterns: list[str], dest: Path, copy_iq: bool, *,
			  verbose: bool = False, reader_kwargs: dict | None = None) -> int:
	inputs = {}
	failed = False
	for pattern in patterns:
		path = Path(pattern).expanduser()
		matches = [path] if path.is_file() else sorted(Path(name) for name in glob(str(path), recursive=True))
		files = [match.resolve() for match in matches if match.is_file()]
		if not files:
			print(f"No input files matched {pattern!r}.", file=sys.stderr)
			failed = True
		inputs.update(dict.fromkeys(files))

	if inputs:
		dest.mkdir(parents=True, exist_ok=True)
	for path in inputs:
		try:
			_convert_raw(reader, path, dest, copy_iq, verbose=verbose, reader_kwargs=reader_kwargs)
		except (OSError, TypeError, ValueError, RuntimeError) as error:
			print(f"{path}: {error}", file=sys.stderr)
			failed = True
	return int(failed)


def _parse_reader_args(parser: argparse.ArgumentParser, remaining: list[str]) -> tuple[list[str], dict]:
	"""Separate decoder keywords from files that follow an option."""
	files, kwargs = [], {}
	index = 0
	while index < len(remaining):
		arg = remaining[index]
		index += 1
		if arg == "--":
			continue
		if not arg.startswith("-"):
			files.append(arg)
			continue
		name, separator, value = arg[2:].partition("=")
		if not arg.startswith("--") or not name.isidentifier():
			parser.error(f"Expected a decoder option like --name VALUE, got {arg!r}.")
		if not separator:
			if index == len(remaining) or remaining[index].startswith("--"):
				kwargs[name] = True
				continue
			value = remaining[index]
			index += 1
		try:
			kwargs[name] = json.loads(value)
		except json.JSONDecodeError:
			kwargs[name] = value
	return files, kwargs


def _rebase_file(filename: Path, directories: dict[str, Path]) -> set[Path]:
	from netCDF4 import Dataset

	missing = set()
	raw_directory = directories.get("source")

	def replace_path(value, directory):
		old_path = pathUtils.jsonToPath(value) if isinstance(value, dict) else Path(value)
		target = directory / old_path.name
		if not target.is_file():
			missing.add(target)
		if isinstance(value, dict):
			return pathUtils.rebasePathJson(target, None, filename)
		return pathUtils.rebaseFilePath(target, None, filename).as_posix()

	def path_json(value):
		return isinstance(value, dict) and value.keys() == {"prefix", "dir", "name"}

	def replace_dependencies(value):
		if isinstance(value, list):
			return [replace_dependencies(item) for item in value]
		if not isinstance(value, dict):
			return value
		if {"frxx_data_type", "path", "field"} <= value.keys():
			directory = directories.get(value["frxx_data_type"])
			return {**value, "path": replace_path(value["path"], directory)} if directory is not None else value
		if raw_directory is not None and path_json(value):
			return replace_path(value, raw_directory)
		return {key: replace_dependencies(item) for key, item in value.items()}

	with Dataset(filename, "r+") as dataset:
		updates = {}
		if raw_directory is not None and "source_files" in dataset.ncattrs():
			sources = json.loads(dataset.getncattr("source_files"))
			for source in sources["files"]:
				if source["file"] != "hardware":
					source["file"] = replace_path(source["file"], raw_directory)
			updates["source_files"] = json.dumps(sources, indent=2)

		header = dataset.getncattr(_RECIPE) if _RECIPE in dataset.ncattrs() else None
		if not header and _RECIPE in dataset.variables:
			header = dataset.variables[_RECIPE][...].item()
		if header:
			original = json.loads(header)
			recipe = replace_dependencies(original)
			if raw_directory is not None:
				for computation in recipe.get("computations", []):
					kwargs = computation["kwargs"]
					path = kwargs.get("path")
					if computation.get("scope") == "file" and isinstance(path, str):
						kwargs["path"] = replace_path(path, raw_directory)
			if recipe != original:
				updates[_RECIPE] = json.dumps(recipe, indent=2)
		if updates:
			dataset.setncatts(updates)
	return missing


def _frxx_files(directory: Path) -> list[Path]:
	"""Find frxx NetCDF files, skipping macOS AppleDouble sidecars."""
	return sorted(path for path in directory.glob(_FRXX_PATTERN)
				  if not path.name.startswith("._") and path.is_file())


def _rebase(directory: Path, directories: dict[str, Path]) -> int:
	failed = False
	for filename in _frxx_files(directory):
		try:
			for target in sorted(_rebase_file(filename, directories)):
				print(f"{filename}: missing {target}", file=sys.stderr)
		except (OSError, ValueError, RuntimeError) as error:
			print(f"{filename}: {error}", file=sys.stderr)
			failed = True
	return int(failed)


def _edit_file_variables(source: Path, dest: Path, fields: set[str], *, materialize: bool,
						 overwrite: bool, verbose: bool) -> bool:
	import dask
	import xarray as xr

	from .core.frxxData import _recipe_manifest
	from .io import frxxDataFromFile

	with xr.open_dataset(source, decode_times=False, decode_timedelta=False) as disk:
		if "frxx_data_type" not in disk.attrs:
			return False
		manifest = _recipe_manifest(disk)
		stored = set(disk.data_vars)
		pending = set(manifest.get("variables", {})).difference(stored)
		recipes = {name for job in manifest["computations"] for name in job["return_variables"]}

	if materialize:
		selected = fields & pending
		omit = pending - selected
	else:
		requested = fields & stored
		unbacked = requested - recipes
		if unbacked:
			warnings.warn(f"{source}: keeping fields with no saved recipe: {', '.join(sorted(unbacked))}",
						  stacklevel=2)
		selected = requested & recipes
		omit = pending | selected
	if not selected:
		if verbose:
			action = "resolving" if materialize else "omitting"
			print(f"Skipping {source}. None of the requested variables need {action}.", flush=True)
		return False
	if overwrite and source.is_symlink():
		raise ValueError("Refusing to overwrite a symbolic link in place.")
	if not overwrite and (dest.exists() or dest.is_symlink()):
		raise FileExistsError(f"Output already exists: {dest}")
	if verbose:
		verb = "Resolving" if materialize else "Omitting"
		output = f" → {dest}" if dest != source else ""
		print(f"{verb} {', '.join(sorted(selected))} in {source}{output}", flush=True)

	data = frxxDataFromFile(source)
	try:
		dest.parent.mkdir(parents=True, exist_ok=True)
		# Deferred readers can open NetCDF dependencies while the output is written.
		# Run those reads and the write on one thread to avoid lock contention.
		with dask.config.set(scheduler="synchronous"):
			data.save(dest, omit=sorted(omit), overwrite=overwrite)
	finally:
		data.ds.close()
	return True


def _edit_variables(source: Path, dest: Path, fields: list[str], *, materialize: bool, verbose: bool) -> int:
	files = _frxx_files(source)
	if not files:
		print(f"No {_FRXX_PATTERN} files found in {source}.", file=sys.stderr)
		return 1
	overwrite = source == dest
	if overwrite:
		try:
			answer = input(f"Overwrite matching frxx files in {source}? [y/N] ")
		except EOFError:
			print("No confirmation received. No files changed.", file=sys.stderr)
			return 1
		if answer.strip().lower() != "y":
			print("Cancelled. No files changed.")
			return 0

	failed = False
	changed = 0
	names = set(fields)
	for path in files:
		try:
			changed += _edit_file_variables(path, dest / path.name, names, materialize=materialize,
											overwrite=overwrite, verbose=verbose)
		except (OSError, ValueError, RuntimeError, TypeError, KeyError, IndexError, ImportError) as error:
			print(f"{path}: {error}", file=sys.stderr)
			failed = True
	print(f"Updated {changed} frxx file(s).")
	return int(failed)


def _add_options(parser, options):
	for dest, spec in options.items():
		flags = spec["flags"]
		kwargs = {key: value for key, value in spec.items() if key != "flags"}
		parser.add_argument(*flags, dest=dest, default=argparse.SUPPRESS, **kwargs)


def main(argv: list[str] | None = None) -> int:
	parser = argparse.ArgumentParser(
		description="Convert and QC raw IQ, edit stored frxx fields, or rebase frxx file links.",
		epilog="With --fromraw, extra --name VALUE options go to the selected decoder.",
		allow_abbrev=False,
	)
	parser.add_argument("-v", "--verbose", action="store_true", help="Show progress messages.")
	_add_options(parser, _SHARED_OPTIONS)
	commands = parser.add_mutually_exclusive_group()
	decoders = ", ".join(_RAW_DECODERS)
	commands.add_argument("--fromraw", nargs="+", metavar="ARG",
						  help=f"Convert raw inputs. Specify a decoder ({decoders}), then one or more files or globs.")
	commands.add_argument("-r", "--rebase", nargs="?", const=Path("."), type=Path, metavar="DIR",
						  help="Update links in *frxx*.nc files in DIR (default: current directory).")
	commands.add_argument("--qciq", nargs="?", const=Path("."), type=Path, metavar="DIR",
						  help="Plot pointing angles from frxxIQ.*.nc files in DIR (default: current directory).")
	commands.add_argument("--resolvevars", nargs="+", metavar="VAR",
						  help="Store the named deferred fields in matching frxx files.")
	commands.add_argument("--omitvars", nargs="+", metavar="VAR",
						  help="Drop the named stored fields that have saved recipes.")
	for action, options in _COMMAND_OPTIONS.items():
		options = {key: spec for key, spec in options.items() if key not in _SHARED_OPTIONS}
		if options:
			_add_options(parser.add_argument_group(f"--{action} options"), options)

	parsed, remaining = parser.parse_known_args(argv)
	args = vars(parsed)
	action = next((name for name in _COMMAND_OPTIONS if args[name] is not None), None)
	if remaining and action != "fromraw":
		parser.error(f"unrecognized arguments: {' '.join(remaining)}")
	active_options = _COMMAND_OPTIONS.get(action, {})
	for owner, options in _COMMAND_OPTIONS.items():
		if owner == action:
			continue
		invalid = [(dest, spec["flags"][0]) for dest, spec in options.items()
				   if dest in args and dest not in active_options]
		if invalid:
			dest, flag = invalid[0]
			owners = " or ".join(f"--{name}" for name, specs in _COMMAND_OPTIONS.items() if dest in specs)
			parser.error(f"{flag} can only be used with {owners}.")
	options = {dest: args[dest] for dest in active_options if dest in args}

	if action in ("resolvevars", "omitvars"):
		source = options.get("source_dir", Path(".")).expanduser().resolve()
		dest = options.get("dest", source).expanduser().resolve()
		if not source.is_dir():
			parser.error(f"Not a directory: {source}")
		return _edit_variables(source, dest, args[action], materialize=action == "resolvevars",
							   verbose=args["verbose"])

	if action == "fromraw":
		decoder, *patterns = args[action]
		if decoder not in _RAW_DECODERS:
			parser.error(f"Unknown decoder {decoder!r}. Supported decoders: {decoders}.")
		files, reader_kwargs = _parse_reader_args(parser, remaining)
		patterns.extend(files)
		if not patterns:
			parser.error(f"--fromraw {decoder} requires at least one input file or glob.")
		dest = options.get("dest", Path("frxxIQ")).expanduser()
		try:
			return _from_raw(_RAW_DECODERS[decoder], patterns, dest, options.get("copyiq", False),
							 verbose=args["verbose"], reader_kwargs=reader_kwargs)
		except OSError as error:
			print(error, file=sys.stderr)
			return 1

	if action == "rebase":
		if not options:
			parser.error("--rebase requires at least one path override.")
		directory = args[action].expanduser()
		if not directory.is_dir():
			parser.error(f"Not a directory: {directory}")
		return _rebase(directory, {kind: path.expanduser().resolve() for kind, path in options.items()})

	if action == "qciq":
		try:
			from frxxv.qciq import run
		except ImportError as error:
			if error.name in {"frxxv", "frxxv.qciq"}:
				parser.error("--qciq requires a frxx-view installation with IQ QC support.")
			parser.error(f"--qciq could not load frxx-view: {error}")
		try:
			return run(args[action].expanduser(), dest=options.get("dest", Path("frxxIQ")).expanduser())
		except (OSError, ValueError) as error:
			print(error, file=sys.stderr)
			return 1

	parser.print_help()
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
