"""Command-line adapters for the public frxx processing algorithms."""

import argparse
from contextlib import ExitStack
from inspect import Parameter, signature
from pathlib import Path
import sys
from typing import get_args, get_origin, get_type_hints

import dask

from .._registry import load_processor, processor_names
from ..core import IQ, moments, spectra
from ..io import frxxDataFromFile
from ..utils.pathUtils import globPath


_FORMATS = {
    "iq": (IQ, "--iqpath", "frxxIQ"),
    "moments": (moments, "--momentpath", "cfrad.frxxM"),
    "spectra": (spectra, "--spectrapath", "frxxS", "frxxSP"),
}
_OUTPUT_DIRECTORIES = {"iq": "frxxIQ", "moments": "frxxM", "spectra": "frxxS"}


class _AlgorithmArgumentParser(argparse.ArgumentParser):
    def _parse_optional(self, token):
        # Let float() handle negative infinity just like other numeric values.
        if token.casefold() in ("-inf", "-infinity"):
            return None
        return super()._parse_optional(token)


def _bool_arg(value):
    choices = {"true": True, "false": False, "1": True, "0": False}
    try:
        return choices[value.casefold()]
    except KeyError:
        raise argparse.ArgumentTypeError("expected true or false") from None


def _argument_type(parameter, annotation):
    optional_types = get_args(annotation)
    if type(None) in optional_types:
        annotation, = (kind for kind in optional_types if kind is not type(None))
    if annotation is Parameter.empty:
        annotation = type(parameter.default)
    return annotation


def _add_parameters(parser, function, alternatives):
    hints = get_type_hints(function)
    by_type = {spec[0]: kind for kind, spec in _FORMATS.items()}
    files = parser.add_argument_group("input files")
    keywords = parser.add_argument_group("algorithm arguments")
    inputs = {}
    for name, parameter in signature(function).parameters.items():
        annotation = _argument_type(parameter, hints.get(name, Parameter.empty))
        if name == "delayed" and annotation is bool:
            continue
        required = parameter.default is Parameter.empty
        if annotation in by_type:
            kind = by_type[annotation]
            flag = _FORMATS[kind][1]
            label = "IQ" if kind == "iq" else kind
            help_text = f"frxx {label} file, directory, or quoted glob."
            if alternatives and name == alternatives[0]:
                help_text += " Uses pulse grouping from moments instead of the beam arguments."
            files.add_argument(flag, dest=name, type=Path, metavar="PATH", required=required, help=help_text)
            inputs[name] = kind
            continue

        options = {"type": annotation}
        if annotation is bool and parameter.default is False:
            options = {"action": "store_true"}
        elif annotation is bool:
            options = {"type": _bool_arg, "nargs": "?", "const": True, "metavar": "BOOL"}
        elif get_origin(annotation) is tuple:
            types = get_args(annotation)
            options = {"type": types[0], "nargs": len(types), "metavar": types[0].__name__.upper()}
        help_text = "Required." if required else f"Default: {parameter.default!s}."
        if alternatives and name in alternatives[1]:
            help_text += f" Used without {_FORMATS[inputs[alternatives[0]]][1]}."
        keywords.add_argument(f"--{name}", default=argparse.SUPPRESS, required=required, help=help_text, **options)
    return inputs


def _input_files(path, kind):
    path = path.expanduser()
    if path.is_file():
        return [path.resolve()]
    if path.is_dir():
        matches = [
            match
            for prefix in _FORMATS[kind][2:]
            for match in globPath(f"{prefix}.*.nc", root_dir=path, normalize=False)
        ]
    else:
        matches = globPath(path, recursive=True, normalize=False)
    files = sorted({match.resolve() for match in matches if match.is_file()})
    if not files:
        raise ValueError(f"No frxx {kind} files found at {path}.")
    return files


def _sweep_name(path, kind):
    for prefix in _FORMATS[kind][2:]:
        if path.name.startswith(prefix + "."):
            return path.name.removeprefix(prefix + ".")
    return path.name


def _jobs(paths, inputs):
    primary, *companions = paths
    paths_by_input = {name: _input_files(path, inputs[name]) for name, path in paths.items()}
    indexes = {}
    for name in companions:
        index = {}
        for path in paths_by_input[name]:
            key = _sweep_name(path, inputs[name])
            if key in index:
                raise ValueError(f"Ambiguous {_FORMATS[inputs[name]][1]} match for {key}: {index[key]} and {path}")
            index[key] = path
        indexes[name] = index

    explicit_pair = all(path.expanduser().is_file() for path in paths.values())
    for path in paths_by_input[primary]:
        key = _sweep_name(path, inputs[primary])
        job = {primary: path}
        for name in companions:
            match = paths_by_input[name][0] if explicit_pair else indexes[name].get(key)
            if match is None:
                raise ValueError(f"No {_FORMATS[inputs[name]][1]} match for {path.name}.")
            job[name] = match
        yield job


def _output_path(kind, paths, inputs, dest):
    name = next((name for name in paths if inputs[name] == kind), next(iter(paths)))
    source = frxxDataFromFile(paths[name])
    try:
        suffix = _sweep_name(Path(source.constructFilename()), inputs[name])
    finally:
        source.ds.close()
    return dest / f"{_FORMATS[kind][2]}.{suffix}"


def _process_file(function, kind, paths, inputs, kwargs, output, verbose, overwrite, recipe_builder=None):
    from ..core.frxxData import _recipe_manifest

    with ExitStack() as stack, dask.config.set(scheduler="synchronous"):
        data = {}
        for name, path in paths.items():
            if verbose:
                print(f"Opening {path}", flush=True)
            item = frxxDataFromFile(path)
            stack.callback(item.ds.close)
            if not isinstance(item, _FORMATS[inputs[name]][0]):
                raise ValueError(f"{path} does not contain frxx {inputs[name]}.")
            data[name] = item

        omit = set()
        if recipe_builder is None:
            if verbose:
                print(f"Computing {function.__module__}.{function.__name__} for {output.name}", flush=True)
            result = function(**data, **kwargs)
        else:
            if verbose:
                print(f"Preparing recipe for {output.name}", flush=True)
            result = function(**data, **kwargs)
            fields = recipe_builder(result, **data, **kwargs)
            omit.update(fields)
            for name, item in data.items():
                if item is result or (result is None and inputs[name] == kind):
                    omit.update(item.ds.encoding.get("_frxx_omitted_fields", ()))
                    break
        output_type = _FORMATS[kind][0]
        if result is None:
            result = next((item for item in data.values() if isinstance(item, output_type)), None)
        if not isinstance(result, output_type):
            raise TypeError(f"{function.__name__} did not produce a frxx {kind} object.")
        if all(result is not item for item in data.values()):
            stack.callback(result.ds.close)
        if result.constructFilename() != output.name:
            raise ValueError(f"Processor produced {result.constructFilename()!r}, expected {output.name!r}.")
        if output.is_symlink() or (output.exists() and not output.is_file()):
            raise ValueError(f"Refusing to replace a non-regular output: {output}")
        if recipe_builder is not None:
            recipes = _recipe_manifest(result.ds)["computations"]
            backed = {name for job in recipes for name in job["return_variables"]}
            if not fields or not omit <= backed or not omit <= set(result.ds.variables):
                raise ValueError("Recipe-only output requires a saved recipe for every omitted field.")
        if verbose:
            print(f"Saving {output.resolve()}", flush=True)
        result.save(output, omit=sorted(omit), overwrite=overwrite)


def _algorithm_parser(kind, name, function, alternatives, prog="frxx"):
    dest = Path(_OUTPUT_DIRECTORIES[kind])
    output_type = _FORMATS[kind][0]
    return_type = get_type_hints(function).get("return")
    if return_type not in (type(None), output_type):
        raise TypeError(f"{name} must declare a {output_type.__name__} or None return type.")
    parser = _AlgorithmArgumentParser(
        prog=f"{prog} --process --out {kind} {name}",
        description=function.__doc__,
        allow_abbrev=False,
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Show opening, computing, and saving progress.")
    parser.add_argument("--dest", type=Path, default=dest, metavar="DIR", help=f"Output directory (default: {dest}).")
    delayed = signature(function).parameters.get("delayed")
    if delayed is not None and _argument_type(delayed, get_type_hints(function).get("delayed", Parameter.empty)) is bool:
        parser.add_argument("--lazy", "--delayed", action="store_true",
                            help="Save recipes and omit computed fields. Requires processor recipe support.")
    inputs = _add_parameters(parser, function, alternatives)
    parameters = signature(function).parameters
    if not any(parameters[key].default is Parameter.empty for key in inputs):
        raise TypeError(f"{name} must declare at least one required frxx data input.")
    if return_type is type(None) and not any(
        inputs[key] == kind and parameters[key].default is Parameter.empty for key in inputs
    ):
        raise TypeError(f"{name} must take a required {output_type.__name__} input to edit in place.")
    return parser, inputs


def validate_processor(kind, name, function, alternatives):
    _algorithm_parser(kind, name, function, alternatives)


def list_processors(parser, kind):
    try:
        functions = processor_names(kind)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not functions:
        print(f"No processing algorithms are registered for {kind}.")
        return 0
    print(f"Available {kind} processors:")
    for name in sorted(functions):
        print(f"  {name}")
    print(f"Use {parser.prog} -p -o {kind} FUNCTION --help for function options.")
    return 0


def run(parent, selection, argv):
    """Parse algorithm-specific options, then process each matched set of files."""
    if selection is None:
        if "--help" in argv:
            parent.print_help()
            parent.exit()
        parent.error("--process requires --out FORMAT FUNCTION. Use --process FORMAT to list functions.")
    kind, name = selection
    try:
        functions = processor_names(kind)
        if not functions:
            raise ValueError(f"No processing algorithms are registered for {kind}.")
        if name not in functions:
            raise ValueError(f"Unknown {kind} function {name!r}. Available functions: {', '.join(functions)}.")
        module, function, alternatives = load_processor(functions[name])
        parser, inputs = _algorithm_parser(kind, name, function, alternatives, parent.prog)
    except (ImportError, OSError, AttributeError, NameError, TypeError, ValueError, argparse.ArgumentError) as error:
        parent.error(str(error))
    options = vars(parser.parse_args(argv))
    recipe_builder = None
    if "lazy" in options:
        options["delayed"] = options.pop("lazy")
        if options["delayed"]:
            recipe_builder = getattr(module, "CLI_RECIPE_BUILDERS", {}).get(functions[name].rsplit(".", 1)[-1])
            if recipe_builder is None:
                parser.error(f"{name} does not provide a saved recipe for --lazy.")
    if alternatives:
        dataset, beam = alternatives
        if options[dataset] is not None:
            for name in beam:
                if name in options:
                    parser.error(f"--{name} cannot be used with {_FORMATS[inputs[dataset]][1]}.")
    dest = options.pop("dest").expanduser().resolve()
    verbose = options.pop("verbose")
    paths = {name: options.pop(name) for name in inputs}
    paths = {name: path for name, path in paths.items() if path is not None}
    kwargs = {name: tuple(value) if isinstance(value, list) else value for name, value in options.items()}
    try:
        jobs = {}
        for job in _jobs(paths, inputs):
            output = _output_path(kind, job, inputs, dest)
            if output in jobs:
                raise ValueError(f"Multiple inputs would write {output}.")
            if output.is_symlink() or (output.exists() and not output.is_file()):
                raise ValueError(f"Refusing to replace a non-regular output: {output}")
            jobs[output] = job
        existing = {output for output in jobs if output.is_file()}
        if existing:
            try:
                answer = input(f"Overwrite {len(existing)} existing output file(s) in {dest}? [y/N] ")
            except EOFError:
                answer = ""
            if answer.strip().casefold() != "y":
                print("Cancelled. No files changed.")
                return 0
        dest.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError, RuntimeError, AttributeError) as error:
        print(error, file=sys.stderr)
        return 1

    failed = False
    for output, job in jobs.items():
        try:
            _process_file(function, kind, job, inputs, kwargs, output, verbose, output in existing, recipe_builder)
        except (OSError, ValueError, TypeError, RuntimeError, KeyError, IndexError, AttributeError) as error:
            source = ", ".join(str(path) for path in job.values())
            print(f"{source}: {error}", file=sys.stderr)
            failed = True
    return int(failed)
