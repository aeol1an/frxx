"""Parse IQ QC plan JSON and write header-only IQ sweep files."""

from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..core import IQ
from ..utils.pathUtils import jsonToPath, pathToJson
from .caseManager import DelayedCompute, frxxDataFromFile


QC_PLAN_VERSION = "1.0"


@dataclass(frozen=True)
class QCFile:
    path: Path
    pulses: int


@dataclass(frozen=True)
class QCFragment:
    file_index: int
    first: int
    last: int


@dataclass(frozen=True)
class QCSweep:
    volume: int
    number: int
    fragments: tuple[QCFragment, ...]


@dataclass(frozen=True)
class QCPlan:
    version: str
    source_dir: Path
    files: tuple[QCFile, ...]
    sweeps: tuple[QCSweep, ...]


def parse_qc_plan(qc_json: str, *, source_dir: Path | None = None) -> QCPlan:
    """Parse and validate a JSON IQ QC plan produced by frxx-view."""
    try:
        raw = json.loads(qc_json)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid QC plan JSON: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError("QC plan must be a JSON object.")
    version = raw.get("version")
    if version != QC_PLAN_VERSION:
        raise ValueError(f"Unsupported QC plan version: {version!r} (expected {QC_PLAN_VERSION!r}).")

    if source_dir is not None:
        base_dir = source_dir.expanduser().resolve()
    else:
        raw_dir = raw.get("source_dir")
        if isinstance(raw_dir, dict):
            base_dir = jsonToPath(raw_dir).expanduser().resolve()
        elif isinstance(raw_dir, str) and raw_dir:
            base_dir = Path(raw_dir).expanduser().resolve()
        else:
            raise ValueError("QC plan must contain a valid 'source_dir'.")

    raw_files = raw.get("files")
    raw_sweeps = raw.get("sweeps")
    if not isinstance(raw_files, list) or not raw_files:
        raise ValueError("QC plan must contain a non-empty 'files' list.")
    if not isinstance(raw_sweeps, list) or not raw_sweeps:
        raise ValueError("QC plan must contain a non-empty 'sweeps' list.")

    files: list[QCFile] = []
    for idx, entry in enumerate(raw_files):
        if not isinstance(entry, dict) or "path" not in entry or "pulses" not in entry:
            raise ValueError(f"QC plan files[{idx}] must contain 'path' and 'pulses'.")
        raw_path = entry["path"]
        if isinstance(raw_path, dict):
            entry_path = jsonToPath(raw_path)
        elif isinstance(raw_path, str) and raw_path:
            entry_path = Path(raw_path)
        else:
            raise ValueError(f"QC plan files[{idx}] has invalid 'path'.")
        resolved = entry_path if entry_path.is_absolute() else (base_dir / entry_path)
        pulses = int(entry["pulses"])
        if pulses <= 0:
            raise ValueError(f"QC plan files[{idx}] must have a positive pulse count.")
        files.append(QCFile(path=resolved.resolve(), pulses=pulses))

    sweeps: list[QCSweep] = []
    for idx, entry in enumerate(raw_sweeps):
        if not isinstance(entry, dict):
            raise ValueError(f"QC plan sweeps[{idx}] must be an object.")
        if "volume" not in entry or "sweep" not in entry or "fragments" not in entry:
            raise ValueError(f"QC plan sweeps[{idx}] must contain 'volume', 'sweep', and 'fragments'.")
        raw_fragments = entry["fragments"]
        if not isinstance(raw_fragments, list) or not raw_fragments:
            raise ValueError(f"QC plan sweeps[{idx}] must contain a non-empty 'fragments' list.")
        fragments: list[QCFragment] = []
        for frag_idx, frag in enumerate(raw_fragments):
            if not isinstance(frag, dict) or "file" not in frag or "pulses" not in frag:
                raise ValueError(f"QC plan sweeps[{idx}].fragments[{frag_idx}] must contain 'file' and 'pulses'.")
            file_index = int(frag["file"])
            if not 0 <= file_index < len(files):
                raise ValueError(f"QC plan sweeps[{idx}].fragments[{frag_idx}] file index {file_index} out of range.")
            pulses = frag["pulses"]
            if not isinstance(pulses, list) or len(pulses) != 2:
                raise ValueError(f"QC plan sweeps[{idx}].fragments[{frag_idx}] 'pulses' must be [first, last].")
            first, last = int(pulses[0]), int(pulses[1])
            if not 0 <= first <= last < files[file_index].pulses:
                raise ValueError(
                    f"QC plan sweeps[{idx}].fragments[{frag_idx}] pulse range [{first}, {last}] "
                    f"is outside file {file_index}."
                )
            fragments.append(QCFragment(file_index=file_index, first=first, last=last))
        sweeps.append(QCSweep(
            volume=int(entry["volume"]),
            number=int(entry["sweep"]),
            fragments=tuple(fragments),
        ))

    return QCPlan(version=version, source_dir=base_dir, files=tuple(files), sweeps=tuple(sweeps))


def write_qc_sweeps(
    qc_json: str,
    dest: Path,
    *,
    source_dir: Path | None = None,
    overwrite: bool = False,
) -> int:
    """Save one header-only IQ file per sweep from a QC plan JSON string."""
    plan = parse_qc_plan(qc_json, source_dir=source_dir)
    dest = dest.expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with ExitStack() as staging:
        staged: dict[Path, Path] = {}
        for sweep in plan.sweeps:
            with ExitStack() as inputs:
                iq, fragments = _assemble(plan.files, sweep, inputs)
                target = dest / iq.constructFilename()
                if target in staged:
                    raise FileExistsError(f"Duplicate output target: {target}")
                if not overwrite and target.exists():
                    raise FileExistsError(f"Output already exists: {target}")
                _set_recipe(iq, target, fragments)
                with NamedTemporaryFile(dir=dest, prefix=".qciq-", suffix=".nc", delete=False) as file:
                    temporary = Path(file.name)
                staging.callback(temporary.unlink, missing_ok=True)
                iq.save(temporary, omit=iq.dataVars)
                staged[target] = temporary

        if overwrite:
            for target, temporary in staged.items():
                temporary.replace(target)
        else:
            # Reserve names exclusively and roll back this batch if publication fails.
            with ExitStack() as rollback:
                for target, temporary in staged.items():
                    with target.open("xb"):
                        pass
                    rollback.callback(target.unlink, missing_ok=True)
                    temporary.replace(target)
                rollback.pop_all()
    return len(staged)


def _assemble(files: tuple[QCFile, ...], sweep: QCSweep, inputs: ExitStack):
    iq = None
    fragments = []
    for fragment in sweep.fragments:
        source_file = files[fragment.file_index]
        part = frxxDataFromFile(source_file.path)
        inputs.callback(part.ds.close)
        if not isinstance(part, IQ) or not part.dataVars:
            raise ValueError(f"{source_file.path} has no IQ fields to export.")
        if part.ds.sizes["time"] != source_file.pulses:
            raise ValueError(f"Pulse count changed in {source_file.path}. Reopen IQ QC before exporting.")
        if fragment.last + 1 < part.ds.sizes["time"]:
            part, _ = part.breakAt(fragment.last + 1)
        if fragment.first:
            _, part = part.breakAt(fragment.first)

        # The new recipe covers the assembled sweep, not the unsplit input.
        part.ds = part.ds.drop_vars("frxx_delayed_compute", errors="ignore").isel(sweep=slice(0, 1))
        part.ds.attrs.pop("frxx_delayed_compute", None)
        part.setSweep()
        part.setVolume(sweep.volume)
        if iq is None:
            iq = part
        else:
            if any(not iq.ds[dim].equals(part.ds[dim]) for dim in ("range", "pol", "iqdim")):
                raise ValueError(f"Cannot concatenate {source_file.path} with different IQ coordinates.")
            iq = iq.concat(part)
        fragments.append((source_file.path, fragment.first, fragment.last))

    if iq is None:
        raise ValueError(f"Sweep {sweep.number} in volume {sweep.volume} has no fragments to export.")
    time = iq.ds["time"].values + datetime.fromisoformat(iq.ds.attrs["start_datetime"]).timestamp()
    iq.setTime(time, time[0], time[-1])
    iq.setSweep(sweep.number)
    iq.ds["sweep_mode"].load()
    return iq, fragments


def _set_recipe(iq: IQ, target: Path, fragments):
    recipe = DelayedCompute(filePath=target)
    paths = [(pathToJson(path), first, last) for path, first, last in fragments]
    for field in iq.dataVars:
        recipe.addComputation(
            "frxx.core.fdIQ.readIQFragments", [field],
            {"fragments": [
                {"input": recipe.dependency(path, "IQ", field), "pulses": [first, last]}
                for path, first, last in paths
            ], "dtype": iq.ds[field].dtype.str},
            scope="file",
        )
    iq.setDelayedCompute(recipe)
