import argparse
import json
from pathlib import Path
import sys
import warnings

from . import _registry
from .config import USER_CONFIG
from .utils import pathUtils

_RAW_DECODERS = _registry.BUILTIN_READERS


_RECIPE = "frxx_delayed_compute"
_FRXX_PATTERN = "*frxx*.nc"
_SHARED_OPTIONS = {
	"dest": {"flags": ("--dest",), "type": Path, "metavar": "DIR",
			 "help": "Output directory. See the selected action's options for its default."},
	"source_dir": {"flags": ("--src",), "type": Path, "metavar": "DIR",
				   "help": "Input directory for --qciq, --resolvevars, or --omitvars. See action options for defaults."},
}
_VAR_OPTIONS = {name: _SHARED_OPTIONS[name] for name in ("source_dir", "dest")}

_DATA_PATH_OPTIONS = {
	"IQ": {"flags": ("--iqsrc",), "type": Path, "metavar": "DIR",
		   "help": "Path to frxx IQ input or a new IQ dependency directory."},
	"moments": {"flags": ("--momentsrc",), "type": Path, "metavar": "DIR",
			"help": "Path to frxx moments input or a new moment dependency directory."},
	"spectra": {"flags": ("--spectrasrc",), "type": Path, "metavar": "DIR",
			"help": "Path to frxx spectra input or a new spectra dependency directory."},
}

# Keys inside each action are argparse destinations. The rebase keys also
# match the dependency types used in the file headers.
_DEFAULT_QCIQ_DIR = object()
_COMMAND_OPTIONS = {
	"fromraw": {
		"dest": _SHARED_OPTIONS["dest"],
		"copyiq": {"flags": ("--copyiq",), "action": "store_true",
				   "help": "Store IQ samples in the converted files."},
	},
	"rebase": {
		"source": {"flags": ("--sourcefilepath", "-sourcefilepath"), "type": Path, "metavar": "DIR",
				   "help": "New directory for original raw source files."},
		**_DATA_PATH_OPTIONS,
	},
	"qciq": {
		"source_dir": _SHARED_OPTIONS["source_dir"],
		"dest": _SHARED_OPTIONS["dest"],
		"saveqc": {"flags": ("--saveqc",), "nargs": "?", "const": Path("."), "type": Path, "metavar": "DIR",
				   "help": "Save the QC plan JSON as case_qc.json in DIR (default: current directory)."},
		"fromfile": {"flags": ("--fromfile",), "nargs": "?", "const": Path("case_qc.json"), "type": Path,
					 "metavar": "FILE",
					 "help": "Apply an existing QC JSON file without opening frxx-view (default: ./case_qc.json)."},
		"editqc": {"flags": ("--editqc",), "nargs": "?", "const": Path("case_qc.json"), "type": Path,
				   "metavar": "FILE",
				   "help": "Edit an existing QC JSON file in frxx-view and overwrite it (default: ./case_qc.json). Add --apply to also overwrite IQ outputs."},
		"apply": {"flags": ("--apply",), "action": "store_true",
				  "help": "With --editqc, also write/overwrite IQ sweep files in --dest after updating the JSON."},
	},
	"resolvevars": _VAR_OPTIONS,
	"omitvars": _VAR_OPTIONS,
	"process": {
		"out": {"flags": ("-o", "--out"), "nargs": "+", "metavar": "FORMAT_OR_FUNCTION",
				"help": "Use -o FORMAT to list processors, or -o FORMAT FUNCTION to select one."},
		"dest": _SHARED_OPTIONS["dest"],
		**_DATA_PATH_OPTIONS,
	},
}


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
		matches = [path] if path.is_file() else pathUtils.globPath(path, recursive=True, normalize=False)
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
		except (OSError, TypeError, ValueError, RuntimeError, ImportError, KeyError, IndexError) as error:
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
	return [path for path in pathUtils.globPath(_FRXX_PATTERN, root_dir=directory, normalize=False)
			if path.is_file()]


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


def _configure_extensions(parser, args):
	try:
		if args["addpath"] is not None:
			print(f"Added import path {USER_CONFIG.add_path(args['addpath'])}")
		elif args["addmask"] is not None:
			index, name = args["addmask"]
			flag = USER_CONFIG.add_mask(int(index), name)
			print(f"Registered mask {name} at bit {flag.bit_length() - 1}")
		elif args["registerproc"] is not None:
			from .proc._cli import validate_processor

			kind, function = args["registerproc"]
			module = _registry.register_processor(kind, function, validate_processor)
			print(f"Registered {kind} processor {function} from {getattr(module, '__file__', module.__name__)}")
		else:
			name, target = args["registerdecoder"]
			module = _registry.register_decoder(name, target)
			print(f"Registered decoder {name} from {getattr(module, '__file__', module.__name__)}")
	except (ImportError, OSError, AttributeError, NameError, TypeError, ValueError, argparse.ArgumentError) as error:
		parser.error(str(error))
	return 0


def _import_qciq_viewer(parser):
	try:
		from frxxv.qciq import run
	except ImportError as error:
		if error.name in {"frxxv", "frxxv.qciq"}:
			parser.error("--qciq requires a frxx-view installation with IQ QC support.")
		parser.error(f"--qciq could not load frxx-view: {error}")
	return run


def _write_text_atomic(target: Path, content: str) -> None:
	from tempfile import NamedTemporaryFile

	target = target.expanduser()
	target.parent.mkdir(parents=True, exist_ok=True)
	with NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, prefix=".case_qc-",
							suffix=".json", delete=False) as handle:
		temporary = Path(handle.name)
		handle.write(content)
	try:
		temporary.replace(target)
	except BaseException:
		temporary.unlink(missing_ok=True)
		raise


def _run_qciq(parser, raw_dir, options) -> int:
	from .io.qciq import parse_qc_plan, write_qc_sweeps

	modes = [name for name in ("saveqc", "fromfile", "editqc") if name in options]
	if len(modes) > 1:
		parser.error("--saveqc, --fromfile, and --editqc cannot be combined.")
	if options.get("apply", False) and "editqc" not in options:
		parser.error("--apply can only be used with --editqc.")

	dest = options.get("dest", Path("iq")).expanduser()
	if raw_dir is not _DEFAULT_QCIQ_DIR and "source_dir" in options:
		parser.error("Specify the input directory with either --qciq DIR or --src DIR, not both.")
	if "source_dir" in options:
		explicit_dir = options["source_dir"].expanduser()
	elif raw_dir is not _DEFAULT_QCIQ_DIR:
		explicit_dir = raw_dir.expanduser()
	else:
		explicit_dir = None

	if "fromfile" in options:
		try:
			plan_path = options["fromfile"].expanduser()
			qc_json = plan_path.read_text(encoding="utf-8")
			count = write_qc_sweeps(qc_json, dest, source_dir=explicit_dir, overwrite=False)
			print(f"Wrote {count} IQ sweep file(s) to {dest.resolve()}.")
			return 0
		except (OSError, ValueError, RuntimeError, TypeError, IndexError, AttributeError, KeyError) as error:
			print(error, file=sys.stderr)
			return 1

	if "editqc" in options:
		try:
			plan_path = options["editqc"].expanduser()
			initial_qc = plan_path.read_text(encoding="utf-8")
			plan = parse_qc_plan(initial_qc, source_dir=explicit_dir)
		except (OSError, ValueError) as error:
			print(error, file=sys.stderr)
			return 1
		run = _import_qciq_viewer(parser)
		try:
			qc_json = run(plan.source_dir, initial_qc=initial_qc)
			if qc_json is None:
				print("No edits were saved.")
				return 0
			_write_text_atomic(plan_path, qc_json)
			print(f"Updated QC plan: {plan_path.resolve()}.")
			if options.get("apply", False):
				count = write_qc_sweeps(qc_json, dest, overwrite=True)
				print(f"Wrote {count} IQ sweep file(s) to {dest.resolve()}.")
			return 0
		except (OSError, ValueError, RuntimeError, TypeError, IndexError, AttributeError, KeyError) as error:
			print(error, file=sys.stderr)
			return 1

	run = _import_qciq_viewer(parser)
	directory = Path(".") if explicit_dir is None else explicit_dir
	try:
		qc_json = run(directory)
		if qc_json is None:
			print("No edits were saved.")
			return 0
		if "saveqc" in options:
			save_dir = options["saveqc"].expanduser()
			save_dir.mkdir(parents=True, exist_ok=True)
			_write_text_atomic(save_dir / "case_qc.json", qc_json)
		count = write_qc_sweeps(qc_json, dest, overwrite=False)
		print(f"Wrote {count} IQ sweep file(s) to {dest.resolve()}.")
		return 0
	except (OSError, ValueError, RuntimeError, TypeError, IndexError, AttributeError, KeyError) as error:
		print(error, file=sys.stderr)
		return 1


_OPTION_GROUP_DEFAULTS = {
	"fromraw": "Defaults: --dest iq",
	"qciq": "Defaults: --src . (or JSON source_dir with --fromfile/--editqc), --dest iq",
	"resolvevars": "Defaults: --src ., --dest same as --src",
	"process": "Defaults: --dest iq, moments, or spectra by output format",
}


def _add_options(parser, options):
	for dest, spec in options.items():
		flags = spec["flags"]
		kwargs = {key: value for key, value in spec.items() if key != "flags"}
		parser.add_argument(*flags, dest=dest, default=argparse.SUPPRESS, **kwargs)


def main(argv: list[str] | None = None) -> int:
	raw_argv = sys.argv[1:] if argv is None else list(argv)
	if raw_argv and raw_argv[0] == "--_complete":
		from ._completion import run_hidden_complete
		return run_hidden_complete(raw_argv[1:])

	parser = argparse.ArgumentParser(
		description="Convert and QC raw IQ, process radar data, edit stored fields, or rebase file links.",
		epilog=("With --fromraw, extra --name VALUE options are passed as kwargs to readIQ. "
				"Example: frxx --fromraw rk recording.rkr --maxPulse 12. "
				"For algorithm options, use --process --out FORMAT FUNCTION --help."),
		add_help=False,
		allow_abbrev=False,
	)
	parser.add_argument("-h", "--help", action="store_true", help="Show this help message and exit.")
	parser.add_argument("-v", "--verbose", action="store_true", help="Show progress messages.")
	_add_options(parser, _SHARED_OPTIONS)
	commands = parser.add_mutually_exclusive_group()
	commands.add_argument("-p", "--process", nargs="*", metavar="FORMAT_OR_FUNCTION",
						  help="Use -p FORMAT to list processors, or -p FORMAT FUNCTION to select one.")
	commands.add_argument("--addpath", type=Path, metavar="DIR",
						  help="Append a directory to the configured Python import paths.")
	commands.add_argument("--addmask", nargs=2, metavar=("SLOT", "NAME"),
						  help="Name a user mask slot (0–15, corresponding to bits 48–63).")
	commands.add_argument("--registerproc", nargs=2, metavar=("FORMAT", "FUNCTION"),
						  help="Register a processor using a dotted Python function name.")
	commands.add_argument("--registerdecoder", nargs=2, metavar=("NAME", "MODULE"),
						  help="Register a decoder module that provides readIQ and readIQBlock.")
	commands.add_argument("--fromraw", nargs="+", metavar="ARG",
						  help="Convert raw inputs. Specify a decoder (such as rk), then files or globs.")
	commands.add_argument("-r", "--rebase", nargs="?", const=Path("."), type=Path, metavar="DIR",
						  help="Update links in *frxx*.nc files in DIR (default: current directory).")
	commands.add_argument("--qciq", nargs="?", const=_DEFAULT_QCIQ_DIR, type=Path, metavar="DIR",
						  help="QC pointing angles from frxxIQ.*.nc files in DIR (default: current directory).")
	commands.add_argument("--resolvevars", nargs="+", metavar="VAR",
						  help="Store the named deferred fields in matching frxx files.")
	commands.add_argument("--omitvars", nargs="+", metavar="VAR",
						  help="Drop the named stored fields that have saved recipes.")
	commands.add_argument("--completion", nargs="?", const="", metavar="SHELL",
						  help="Print shell tab-completion script for bash, zsh, fish, powershell, or clink.")
	for action, options in _COMMAND_OPTIONS.items():
		options = {key: spec for key, spec in options.items()
				   if key not in _SHARED_OPTIONS and (action != "process" or key not in _DATA_PATH_OPTIONS)}
		description = _OPTION_GROUP_DEFAULTS.get(action)
		if options or description:
			if action == "rebase":
				label = "--rebase and --process input paths"
			elif action == "resolvevars":
				label = "--resolvevars and --omitvars options"
			else:
				label = f"--{action} options"
			_add_options(parser.add_argument_group(label, description=description), options)

	parsed, remaining = parser.parse_known_args(argv)
	args = vars(parsed)
	action = next((name for name in _COMMAND_OPTIONS if args[name] is not None), None)
	if args["help"] and action != "process":
		parser.print_help()
		parser.exit()
	if remaining and action not in ("fromraw", "process"):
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

	if args["completion"] is not None:
		from ._completion import completion_script
		try:
			print(completion_script(args["completion"] or None), end="")
		except ValueError as error:
			parser.error(str(error))
		return 0

	if any(args[name] is not None for name in ("addpath", "addmask", "registerproc", "registerdecoder")):
		return _configure_extensions(parser, args)

	if action == "process":
		from .proc._cli import list_processors, run

		selection = options.pop("out", None)
		process_args = args[action]
		if process_args:
			if selection is not None:
				parser.error("Use --process FORMAT FUNCTION or --process --out FORMAT FUNCTION.")
			if len(process_args) == 1:
				if options or remaining:
					parser.error("--process FORMAT lists processors and takes no other arguments.")
				return list_processors(parser, process_args[0])
			if len(process_args) != 2:
				parser.error("--process accepts FORMAT and FUNCTION.")
			selection = process_args
		elif selection is not None:
			if len(selection) == 1:
				if options or remaining:
					parser.error("--process --out FORMAT lists processors and takes no other arguments.")
				return list_processors(parser, selection[0])
			if len(selection) != 2:
				parser.error("--out accepts FORMAT or FORMAT FUNCTION.")
		algorithm_args = [
			f"{active_options[key]['flags'][-1]}={value}" for key, value in options.items()
		]
		if args["verbose"]:
			algorithm_args.append("--verbose")
		if args["help"]:
			algorithm_args.append("--help")
		return run(parser, selection, algorithm_args + remaining)

	if action in ("resolvevars", "omitvars"):
		source = options.get("source_dir", Path(".")).expanduser().resolve()
		dest = options.get("dest", source).expanduser().resolve()
		if not source.is_dir():
			parser.error(f"Not a directory: {source}")
		return _edit_variables(source, dest, args[action], materialize=action == "resolvevars",
							   verbose=args["verbose"])

	if action == "fromraw":
		decoder, *patterns = args[action]
		try:
			targets = _registry.decoder_names()
		except (OSError, ValueError) as error:
			parser.error(str(error))
		if decoder in _RAW_DECODERS:
			reader = _RAW_DECODERS[decoder]
		elif decoder in targets:
			reader = _registry.decoder_reader(targets[decoder])
		else:
			decoders = ", ".join(dict.fromkeys([*_RAW_DECODERS, *targets]))
			parser.error(f"Unknown decoder {decoder!r}. Supported decoders: {decoders}.")
		files, reader_kwargs = _parse_reader_args(parser, remaining)
		patterns.extend(files)
		if not patterns:
			parser.error(f"--fromraw {decoder} requires at least one input file or glob.")
		dest = options.get("dest", Path("iq")).expanduser()
		try:
			return _from_raw(reader, patterns, dest, options.get("copyiq", False),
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
		return _run_qciq(parser, args[action], options)

	parser.print_help()
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
