#!/usr/bin/env python3
"""Minimize, equilibrate and run AIMNet2 dynamics with matmalib.

Generate an editable template with --write-example aimnet_md.inp. Model and
geometry paths are relative to the input file. Simulation files go into
--output-dir, defaulting to the current directory. Use --dry-run to validate
the settings and paths without loading the model or writing simulation files.

Notebook helpers are importable without loading scientific dependencies.
The diagnostic and signal contexts temporarily wrap matmalib internals.
Use these contexts around one dynamics call at a time per process.

Analysis sections cover trajectory plots, periodic geometry, playback, cache
and trace selection, pressure, metadynamics, free energy and ring puckering.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import operator
import os
import re
import shlex
import shutil
import signal
import sys
import tempfile
import traceback
import warnings
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager
from copy import copy, deepcopy
from dataclasses import asdict, replace
from datetime import datetime, timezone
from functools import wraps
from io import StringIO
from numbers import Integral, Real
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZipFile


EXAMPLE_INPUT = """# AIMNet molecular dynamics using CP2K-style sections.
# Pass --output-dir to choose where simulation files are written.
# Input and model paths are relative to this file; quote paths containing spaces.

&RUN
  ACTION RUN
  INPUT_FILE solvated_cell/cell.xyz
  INPUT_FORMAT extxyz
  DEVICE auto
  COMPILE_MODEL FALSE
  DRY_RUN FALSE
&END RUN

&MODELS
  MODE fine_tuned                       # combined | fine_tuned | default_ensemble
  FINE_TUNED training/best.pt
  DEFAULT_MODEL aimnet2_2025_b973c_d3_0.pt
  DEFAULT_MODEL aimnet2_2025_b973c_d3_1.pt
  DEFAULT_MODEL aimnet2_2025_b973c_d3_2.pt
  DEFAULT_MODEL aimnet2_2025_b973c_d3_3.pt
&END MODELS

&SYSTEM
  CELL AUTO                             # Read extxyz cell or set 3 lengths / 9 entries in angstrom
  PBC TRUE TRUE TRUE
  CHARGE 0.0                           # Check total system charge and multiplicity
  MULTIPLICITY 1
  MIN_DISTANCE 0.5                     # Angstrom
  SHAKE_HYDROGENS FALSE
&END SYSTEM

&MINIMIZATION
  ENABLED TRUE
  OPTIMIZER FIRE
  FMAX 0.09                            # eV/Angstrom
  STEPS 10000
  MAXSTEP 0.1                          # Angstrom
  REQUIRE_CONVERGENCE TRUE
&END MINIMIZATION

&EQUILIBRATION
  STEPS 2000
  TIMESTEP_FS 0.5
  TEMPERATURE_K 300.0
  ENSEMBLE NVT                         # NVE | NVT | NPT
  THERMOSTAT langevin                  # langevin | nose-hoover | berendsen
  BAROSTAT mtk                         # mtk | berendsen; used for NPT
  PRESSURE_BAR 1.0
  THERMOSTAT_TIME_FS 0.5
  BAROSTAT_TIME_FS 1000.0
  COMPRESSIBILITY_PER_BAR NONE         # Set the liquid's value for Berendsen NPT
  THERMOSTAT_CHAIN 3
  BAROSTAT_CHAIN 3
  SEED 20261113
  INITIALIZE_VELOCITIES TRUE
  HYDROGEN_MASS 1.008                   # amu
&END EQUILIBRATION

&PRODUCTION
  MODE md                              # md | metadynamics
  STEPS 10000
  TIMESTEP_FS 0.5
  TEMPERATURE_K 300.0
  ENSEMBLE NVT
  THERMOSTAT langevin
  BAROSTAT mtk
  PRESSURE_BAR 1.0
  THERMOSTAT_TIME_FS 100.0
  BAROSTAT_TIME_FS 1000.0
  COMPRESSIBILITY_PER_BAR NONE
  THERMOSTAT_CHAIN 3
  BAROSTAT_CHAIN 3
  SEED 20261114
  INITIALIZE_VELOCITIES FALSE           # Preserve equilibrated velocities
  HYDROGEN_MASS NONE                    # Preserve masses assigned in equilibration
&END PRODUCTION

&METADYNAMICS
  INDEPENDENT_BIASES TRUE
  HEIGHT_KJ_MOL 2.0
  PACE 2000                            # Integration steps between hills
  BIASFACTOR 10.0

  # Change both CVs for your own system before enabling metadynamics.
  # Atom numbers are one-based. Optional GRID_MIN/MAX/BINS go inside each CV.
  # Optional WALL_* settings use PLUMED nm/radians regardless of a CV's UNIT;
  # WALL_ARG selects its CV, and WALL_TYPE enables UPPER_WALLS or LOWER_WALLS.
  &CV
    LABEL distance
    TYPE DISTANCE
    ATOMS 3 11
    SIGMA 0.2
    UNIT angstrom
  &END CV
  &CV
    LABEL torsion
    TYPE TORSION
    ATOMS 1 5 17 23
    SIGMA 0.15                         # Radians
  &END CV

  # Pauses require INDEPENDENT_BIASES TRUE. Bias remains active while hills pause.
  &PAUSE
    LABEL distance
    CV distance
    COMPARISON >=
    THRESHOLD 6.0
    UNIT angstrom
  &END PAUSE
  &PAUSE
    LABEL torsion
    CV torsion
    LOWER 60.0
    UPPER 90.0
    UNIT deg
  &END PAUSE
&END METADYNAMICS

&OUTPUT
  TRAJECTORY_INTERVAL 1                # Integration steps between saved frames
  LOG_INTERVAL 1
  COLVAR_STRIDE 1
  CHECKPOINT_INTERVAL 1000
&END OUTPUT

# To restart, use a separate input containing ONLY this section:
# &RUN
#   ACTION RESUME
#   SOURCE_RUN /path/to/previous/run
#   STEPS 100000                        # ADDITIONAL integration steps
#   DEVICE auto                         # Optional; otherwise inherit source
#   MODEL_DIR /path/to/transferred/models # Optional when models were moved
# &END RUN
"""


# Input parsing


def _schema(**fields):
    return {key.upper(): (key, kind) for key, kind in fields.items()}


_DYNAMICS = dict(
    steps="int", timestep_fs="float", temperature_K="float", ensemble="upper",
    thermostat="lower", barostat="lower", pressure_bar="float", thermostat_time_fs="float",
    barostat_time_fs="float", compressibility_per_bar="float?", thermostat_chain="int",
    barostat_chain="int", seed="int?", initialize_velocities="bool", hydrogen_mass="float?",
    remove_com_motion="bool", heavy_mass_multiplier="float", max_velocity_angstrom_fs="float?",
    max_force_eV_A="float?",
)
_SCHEMAS = {
    "RUN": _schema(action="lower", input_file="str", input_format="lower", device="lower",
                   compile_model="bool", source_run="str", steps="int", model_dir="str", dry_run="bool"),
    "MODELS": _schema(mode="lower", fine_tuned="str", default_model="str"),
    "SYSTEM": _schema(cell="cell", pbc="pbc", charge="float", multiplicity="int",
                      min_distance="float", shake_hydrogens="bool", shake_cutoff="float",
                      shake_tolerance="float", fix_com="bool", fixed_atoms="ints"),
    "MINIMIZATION": _schema(enabled="bool", optimizer="upper", fmax="float", steps="int",
                            maxstep="float", require_convergence="bool"),
    "EQUILIBRATION": _schema(**_DYNAMICS),
    "PRODUCTION": _schema(**_DYNAMICS, mode="lower"),
    "METADYNAMICS": _schema(height_kj_mol="float", pace="int", biasfactor="float", independent_biases="bool",
                            calc_rct="bool?", metad_label="str", colvar_arg="str",
                            wall_type="upper?", wall_label="str", wall_arg="str", wall_at="float",
                            wall_kappa="float", wall_exp="int", wall_eps="float", wall_offset="float"),
    "CV": _schema(label="str", type="upper", atoms="ints", sigma="float", unit="lower",
                  grid_min="float?", grid_max="float?", grid_bins="int?"),
    "PAUSE": _schema(label="str", cv="str", comparison="str", threshold="float", unit="lower",
                     lower="float", upper="float"),
    "OUTPUT": _schema(trajectory_interval="int", log_interval="int", colvar_stride="int", checkpoint_interval="int"),
}
_REQUIRED_DYNAMICS = set(_DYNAMICS) - {
    "remove_com_motion", "heavy_mass_multiplier", "max_velocity_angstrom_fs", "max_force_eV_A"}
_REQUIRED = {
    "SYSTEM": {"cell", "pbc", "charge", "multiplicity", "min_distance", "shake_hydrogens"},
    "MINIMIZATION": {"enabled", "optimizer", "fmax", "steps", "maxstep", "require_convergence"},
    "EQUILIBRATION": _REQUIRED_DYNAMICS,
    "PRODUCTION": _REQUIRED_DYNAMICS | {"mode"},
    "METADYNAMICS": {"height_kj_mol", "pace", "biasfactor", "independent_biases"},
    "OUTPUT": {"trajectory_interval", "log_interval", "colvar_stride", "checkpoint_interval"},
    "CV": {"label", "type", "atoms", "sigma"},
}


class _Section:
    def __init__(self, name, line):
        self.name, self.line = name, line
        self.values, self.children = {}, []


def _error(path, line, message):
    raise ValueError(f"{path}:{line}: {message}")


def _boolean(value):
    normalized = value.lower().strip(".")
    if normalized in {"true", "t", "yes", "on"}:
        return True
    if normalized in {"false", "f", "no", "off"}:
        return False
    raise ValueError("expected TRUE or FALSE")


def _number(value):
    result = float(value.replace("D", "e").replace("d", "e"))
    if not math.isfinite(result):
        raise ValueError("numbers must be finite")
    return result


def _value(tokens, kind):
    if kind == "cell" and len(tokens) == 1 and tokens[0].upper() == "AUTO":
        return None
    if kind in {"ints", "cell", "pbc"}:
        if kind == "cell" and len(tokens) not in (3, 9):
            raise ValueError("CELL requires 3 lengths or 9 matrix entries")
        if kind == "pbc" and len(tokens) != 3:
            raise ValueError("PBC requires 3 boolean values")
        values = [(_boolean(token) if kind == "pbc" else _number(token) if kind == "cell" else int(token))
                  for token in tokens]
        return [values[i:i + 3] for i in range(0, 9, 3)] if kind == "cell" and len(values) == 9 else values
    if len(tokens) != 1:
        raise ValueError("expected exactly one value (quote paths containing spaces)")
    token = tokens[0]
    if kind.endswith("?"):
        if token.upper() in {"NONE", "NULL"}:
            return None
        kind = kind[:-1]
    converters = {"str": str, "lower": str.lower, "upper": str.upper,
                  "int": int, "float": _number, "bool": _boolean}
    return converters[kind](token)


def _sections(path):
    root = _Section("ROOT", 1)
    stack = [root]
    for line_number, source in enumerate(path.read_text().splitlines(), 1):
        lexer = shlex.shlex(source, posix=True)
        lexer.whitespace_split, lexer.commenters = True, "#!"
        try:
            tokens = list(lexer)
        except ValueError as exc:
            _error(path, line_number, str(exc))
        if not tokens:
            continue
        head, current = tokens[0].upper(), stack[-1]
        if head == "&END":
            if len(stack) == 1 or len(tokens) > 2 or (len(tokens) == 2 and tokens[1].upper() != current.name):
                _error(path, line_number, f"mismatched &END for {current.name}")
            stack.pop()
        elif head.startswith("&"):
            name = head[1:]
            allowed = set(_SCHEMAS) - {"CV", "PAUSE"} if current is root else {"CV", "PAUSE"} if current.name == "METADYNAMICS" else set()
            if len(tokens) != 1 or name not in allowed:
                _error(path, line_number, f"unknown or misplaced section {head}")
            if current is root and any(child.name == name for child in current.children):
                _error(path, line_number, f"duplicate section {head}")
            child = _Section(name, line_number)
            current.children.append(child)
            stack.append(child)
        else:
            schema = _SCHEMAS.get(current.name, {})
            if head not in schema:
                _error(path, line_number, f"unknown keyword {head} in &{current.name}")
            field, kind = schema[head]
            repeated = current.name == "MODELS" and field == "default_model"
            if field in current.values and not repeated:
                _error(path, line_number, f"duplicate keyword {head}")
            if len(tokens) < 2:
                _error(path, line_number, f"missing value for {head}")
            try:
                value = _value(tokens[1:], kind)
            except ValueError as exc:
                _error(path, line_number, f"invalid {head}: {exc}")
            if repeated:
                current.values.setdefault(field, []).append(value)
            else:
                current.values[field] = value
    if len(stack) != 1:
        _error(path, stack[-1].line, f"unclosed section &{stack[-1].name}")
    return {child.name: child for child in root.children}


def _require(path, section, fields):
    missing = set(fields) - section.values.keys()
    if missing:
        _error(path, section.line, f"&{section.name} missing required keywords: {', '.join(sorted(key.upper() for key in missing))}")


def _metadynamics(path, section):
    _require(path, section, _REQUIRED["METADYNAMICS"])
    result = dict(section.values, cvs=[], pause_by_cv={})
    labels = set()
    for child in section.children:
        values = dict(child.values)
        if child.name == "CV":
            _require(path, child, _REQUIRED["CV"])
            label = values["label"]
            if label in labels:
                _error(path, child.line, f"duplicate CV label {label}")
            labels.add(label)
            result["cvs"].append(values)
        else:
            _require(path, child, {"label", "cv"})
            label = values.pop("label")
            if label in result["pause_by_cv"]:
                _error(path, child.line, f"duplicate PAUSE label {label}")
            if "lower" in values or "upper" in values:
                _require(path, child, {"lower", "upper"})
                if "comparison" in values or "threshold" in values or values["lower"] > values["upper"]:
                    _error(path, child.line, "PAUSE interval needs LOWER <= UPPER and no COMPARISON/THRESHOLD")
                base = {key: value for key, value in values.items() if key in {"cv", "unit"}}
                values = dict(operator="all", conditions=[
                    dict(base, comparison=">=", threshold=values["lower"]),
                    dict(base, comparison="<=", threshold=values["upper"])])
            else:
                _require(path, child, {"comparison", "threshold"})
                if values["comparison"] not in {">=", "<="}:
                    _error(path, child.line, "PAUSE COMPARISON must be >= or <=")
            result["pause_by_cv"][label] = values
    if not result["cvs"]:
        _error(path, section.line, "&METADYNAMICS requires at least one &CV")
    if set(result["pause_by_cv"]) - labels:
        _error(path, section.line, "PAUSE LABEL must name a defined CV")
    if result["pause_by_cv"] and not result["independent_biases"]:
        _error(path, section.line, "&PAUSE requires INDEPENDENT_BIASES TRUE in this input format")
    return result


def read_input(path):
    """Return ``(physical_settings, run_options)`` from an AIMNet .inp file.

    Physical input/model paths remain relative strings for the runner's normal
    resolver. SOURCE_RUN and MODEL_DIR are resolved relative to this input file.
    Resume files contain only &RUN; omitted device/compile options inherit the
    source run's settings instead of changing its physics.
    """
    path = Path(path).expanduser().resolve()
    sections = _sections(path)
    if "RUN" not in sections:
        _error(path, 1, "missing required &RUN section")
    run = sections["RUN"]
    values = dict(run.values)
    action = values.pop("action", "run")
    if action not in {"run", "resume"}:
        _error(path, run.line, "ACTION must be RUN or RESUME")
    options = dict(action=action, dry_run=values.pop("dry_run", False))
    for key in ("source_run", "steps", "model_dir"):
        if key in values:
            options[key] = values.pop(key)
    for key in ("source_run", "model_dir"):
        if key in options:
            target = Path(options[key]).expanduser()
            options[key] = str((target if target.is_absolute() else path.parent / target).resolve())
    if "device" in values and values["device"] not in {"cpu", "cuda", "auto"}:
        _error(path, run.line, "DEVICE must be CPU, CUDA, or AUTO")
    if action == "resume":
        _require(path, run, {"source_run", "steps"})
        if options["steps"] < 1:
            _error(path, run.line, "resume STEPS must be a positive number of additional steps")
        if set(sections) != {"RUN"} or set(values) - {"device", "compile_model"}:
            _error(path, run.line, "RESUME accepts only &RUN with SOURCE_RUN, STEPS, DEVICE, COMPILE_MODEL, MODEL_DIR, DRY_RUN")
        return values, options
    if "steps" in options or "source_run" in options:
        _error(path, run.line, "SOURCE_RUN and RUN/STEPS are only for ACTION RESUME; set fresh steps in &PRODUCTION")
    _require(path, run, {"input_file", "input_format", "device", "compile_model"})
    required = {"MODELS", "SYSTEM", "MINIMIZATION", "EQUILIBRATION", "PRODUCTION", "OUTPUT"}
    missing = required - sections.keys()
    if missing:
        _error(path, 1, f"missing required sections: {', '.join(sorted(missing))}")
    settings = dict(schema_version=1, **values)
    models = sections["MODELS"]
    _require(path, models, {"mode"})
    mode = models.values["mode"]
    if mode not in {"combined", "fine_tuned", "default_ensemble"}:
        _error(path, models.line, "MODE must be COMBINED, FINE_TUNED, or DEFAULT_ENSEMBLE")
    if mode in {"combined", "fine_tuned"}:
        _require(path, models, {"fine_tuned"})
    if mode in {"combined", "default_ensemble"}:
        _require(path, models, {"default_model"})
    defaults = models.values.get("default_model", [])
    if len(defaults) != len(set(defaults)):
        _error(path, models.line, "duplicate DEFAULT_MODEL path")
    settings.update(model_mode=mode, fine_tuned_model=models.values.get("fine_tuned"), default_models=defaults)
    for name in required - {"MODELS"}:
        section = sections[name]
        _require(path, section, _REQUIRED[name])
        settings[name.lower()] = dict(section.values)
    if settings["production"]["mode"] not in {"md", "metadynamics"}:
        _error(path, sections["PRODUCTION"].line, "production MODE must be MD or METADYNAMICS")
    if "METADYNAMICS" in sections:
        settings["metadynamics"] = _metadynamics(path, sections["METADYNAMICS"])
    elif settings["production"]["mode"] == "metadynamics":
        _error(path, 1, "MODE METADYNAMICS requires &METADYNAMICS")
    else:
        settings["metadynamics"] = {}
    return settings, options


# Runtime and trajectory helpers


def configure_model_compilation(compile_model):
    """Apply an explicit AIMNet compilation choice before building a calculator."""
    if not isinstance(compile_model, bool):
        raise ValueError("COMPILE_MODEL must be True or False.")
    disabled = not compile_model
    for name in ("TORCH_COMPILE_DISABLE", "TORCH_DISABLE_NATIVE_JIT"):
        os.environ[name] = "1" if disabled else "0"
    # A notebook can change this setting after PyTorch has read the environment.
    dynamo = sys.modules.get("torch._dynamo.config")
    if dynamo is not None:
        dynamo.disable = disabled
    native = sys.modules.get("torch._native.common_utils")
    if native is not None and hasattr(native, "check_native_jit_disabled"):
        native.check_native_jit_disabled.cache_clear()


def check_plumed():
    """Verify the PLUMED bindings can initialize the native kernel."""
    from importlib.util import find_spec

    if find_spec("plumed") is None:
        raise RuntimeError("Install the PLUMED Python bindings and the native PLUMED kernel for metadynamics.")
    for prefix in (Path(sys.prefix), Path(sys.base_prefix)):
        candidate = prefix / "lib" / "libplumedKernel.so"
        if candidate.is_file():
            os.environ.setdefault("PLUMED_KERNEL", str(candidate))
            break
    import plumed
    try:
        probe = plumed.Plumed()
        probe.finalize()
    except Exception as exc:
        raise RuntimeError("PLUMED kernel could not load. Check PLUMED_KERNEL and the native FFTW libraries.") from exc


def resolve_device(requested):
    if requested not in {"auto", "cuda", "cpu"}:
        raise ValueError("DEVICE must be auto, cuda, or cpu.")
    if requested == "cpu":
        return "cpu"
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if requested == "cuda":
        raise RuntimeError("CUDA is unavailable. Use DEVICE cpu or check your GPU environment.")
    return "cpu"


def require_completed_run(run_dir):
    summary_path = Path(run_dir) / "production_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    if summary.get("status") != "complete":
        raise RuntimeError(
            f"{run_dir} has no completed production summary. To resume from its checkpoint, "
            "set EXISTING_RUN to this directory and CONTINUE_STEPS to a positive number, "
            "then rerun from the settings cell."
        )
    return summary


def timestamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Cannot encode {type(value).__name__}")


def write_json(path, value):
    """Atomic metadata replacement, so a killed job leaves readable status."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                                         prefix=f".{path.name}.") as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, default=json_default)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def record_npt_pressure(path, ensemble, interval, steps):
    """Record total NPT pressure at the simulation output cadence."""

    @contextmanager
    def recording():
        if ensemble.upper() != "NPT":
            yield None
            return
        import numpy as np
        from ase import units
        from matmalib import _mlmd_dynamics as dynamics

        if isinstance(interval, bool) or not isinstance(interval, Integral) or interval <= 0:
            raise ValueError("Pressure logging interval must be a positive integer.")
        if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 0:
            raise ValueError("Pressure logging steps must be a nonnegative integer.")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        original_sample = dynamics._sample
        first_step = None
        last_written = None
        with destination.open("x") as stream:
            stream.write("# Step Time_fs Pressure_bar\n")
            stream.flush()

            @wraps(original_sample)
            def sample(atoms, energy, maximum, base, step_wall, **sample_options):
                nonlocal first_step, last_written
                values = original_sample(atoms, energy, maximum, base, step_wall, **sample_options)
                step = int(atoms.info["step"])
                if first_step is None:
                    first_step = step
                if step != last_written and (step == first_step or step % interval == 0
                                             or step == first_step + steps):
                    # This is the same pressure convention used by ASE's NPT
                    # integrators, including kinetic stress and the PLUMED virial.
                    stress = atoms.get_stress(voigt=True, include_ideal_gas=True)
                    pressure_bar = -float(np.mean(stress[:3])) / units.bar
                    time_fs = float(atoms.info["time_fs"])
                    if not np.isfinite([time_fs, pressure_bar]).all():
                        raise ValueError(f"Nonfinite pressure or time at MD step {step}.")
                    stream.write(f"{step} {time_fs:.10g} {pressure_bar:.12g}\n")
                    stream.flush()
                    last_written = step
                return values

            dynamics._sample = sample
            try:
                yield destination
            finally:
                dynamics._sample = original_sample

    return recording()


def record_extended_energy(path, interval, steps):
    """Record the ASE extended-system energy for one production dynamics call."""

    @contextmanager
    def recording():
        import numpy as np
        from ase.md.nose_hoover_chain import IsotropicMTKNPT, NoseHooverChainNVT
        from ase.md.verlet import VelocityVerlet
        from matmalib import _mlmd_dynamics as dynamics

        if isinstance(interval, bool) or not isinstance(interval, Integral) or interval <= 0:
            raise ValueError("Energy logging interval must be a positive integer.")
        if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 0:
            raise ValueError("Energy logging steps must be a nonnegative integer.")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        original_integrator, original_sample = dynamics.integrator, dynamics._sample
        active_integrator = None
        first_step = None
        last_written = None
        with destination.open("x") as stream:
            stream.write("# Step Time_fs Epot_eV Ekin_eV Ethermostat_eV Ebarostat_eV "
                         "PV_eV Emechanical_eV Etotal_eV\n")
            stream.flush()

            @wraps(original_integrator)
            def make_integrator(*args, **kwargs):
                nonlocal active_integrator
                active_integrator = original_integrator(*args, **kwargs)
                return active_integrator

            @wraps(original_sample)
            def sample(atoms, energy, maximum, base, step_wall, **sample_options):
                nonlocal first_step, last_written
                values = original_sample(atoms, energy, maximum, base, step_wall, **sample_options)
                step = int(atoms.info["step"])
                if first_step is None:
                    first_step = step
                if step != last_written and (step == first_step or step % interval == 0
                                             or step == first_step + steps):
                    if active_integrator is None:
                        raise RuntimeError("Energy recording requires the live production integrator.")
                    dyn = active_integrator
                    kinetic = float(atoms.get_kinetic_energy())
                    potential = float(energy)
                    supported = isinstance(dyn, (IsotropicMTKNPT, NoseHooverChainNVT, VelocityVerlet))
                    if isinstance(dyn, (IsotropicMTKNPT, NoseHooverChainNVT)):
                        # Match ASE's conserved-energy definition, which uses
                        # force-consistent potential energy for these integrators.
                        potential = float(atoms.get_potential_energy(force_consistent=True))
                        thermostat = float(dyn._thermostat.get_thermostat_energy())
                        if isinstance(dyn, IsotropicMTKNPT):
                            pv = float(dyn._pressure_au * dyn._get_volume())
                            # Include P_ext V in the barostat contribution. PV is
                            # also reported separately, but is NOT added twice.
                            barostat = float(dyn._barostat.get_barostat_energy()
                                             + dyn._p_eps ** 2 / (2 * dyn._barostat.W) + pv)
                        else:
                            barostat, pv = 0.0, 0.0
                        total = float(dyn.get_conserved_energy())
                    elif isinstance(dyn, VelocityVerlet):
                        thermostat, barostat, pv = 0.0, 0.0, 0.0
                        total = potential + kinetic
                    else:
                        # Langevin/Berendsen expose no conserved bath energy.
                        thermostat = barostat = pv = total = float("nan")
                    mechanical = potential + kinetic
                    time_fs = float(atoms.info["time_fs"])
                    if not np.isfinite([time_fs, potential, kinetic, mechanical]).all():
                        raise ValueError(f"Nonfinite mechanical energy or time at MD step {step}.")
                    if supported:
                        if not np.isfinite([thermostat, barostat, pv, total]).all():
                            raise ValueError(f"Nonfinite extended-system energy at MD step {step}.")
                        if not np.isclose(total, mechanical + thermostat + barostat,
                                          rtol=1e-12, atol=1e-8):
                            raise ValueError("Extended-energy components do not match ASE's total.")
                    row = (time_fs, potential, kinetic, thermostat, barostat, pv, mechanical, total)
                    stream.write(f"{step} " + " ".join(f"{value:.16g}" for value in row) + "\n")
                    stream.flush()
                    last_written = step
                return values

            dynamics.integrator, dynamics._sample = make_integrator, sample
            try:
                yield destination
            finally:
                dynamics.integrator, dynamics._sample = original_integrator, original_sample

    return recording()


def prepare_production_state(system):
    """Remove bulk velocity once from a copy of the equilibrated state."""
    import numpy as np
    from ase import units
    from matmalib._mlmd_io import read_system

    atoms = read_system(system)
    atoms.info = deepcopy(atoms.info)
    if atoms.constraints:
        raise ValueError("COM removal requires an unconstrained production state.")
    if not atoms.has("momenta"):
        raise ValueError("Production requires equilibrated momenta.")
    masses = atoms.get_masses()
    momenta = atoms.get_momenta()
    if not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError("Production masses must be finite and positive.")
    if not np.isfinite(momenta).all():
        raise ValueError("Production momenta must be finite.")

    total_mass = float(masses.sum())
    velocity = momenta.sum(axis=0) / total_mass
    kinetic_before = float(atoms.get_kinetic_energy())
    # Subtract the same velocity from every atom. Do not rescale temperature:
    # all relative velocities and internal kinetic energy must be preserved.
    atoms.set_momenta(momenta - masses[:, None] * velocity)
    residual_velocity = atoms.get_momenta().sum(axis=0) / total_mass
    report = dict(
        stage="fresh production after equilibration",
        method="subtract mass-weighted COM velocity; no temperature rescaling",
        velocity_before_angstrom_fs=(velocity * units.fs).tolist(),
        velocity_after_angstrom_fs=(residual_velocity * units.fs).tolist(),
        kinetic_energy_before_eV=kinetic_before,
        kinetic_energy_after_eV=float(atoms.get_kinetic_energy()),
        removed_kinetic_energy_eV=float(0.5 * total_mass * np.dot(velocity, velocity)),
    )
    return atoms, report


def iter_trajectory_frames(path):
    """Read extended XYZ one frame at a time with its recorded cell and metadata."""
    from ase import io as ase_io

    with Path(path).open() as stream:
        for index, header in enumerate(stream):
            try:
                atom_count = int(header)
            except ValueError as exc:
                raise ValueError(f"Invalid atom count in frame {index} of {path}.") from exc
            if atom_count <= 0:
                raise ValueError(f"Invalid atom count in frame {index} of {path}.")
            block = [header]
            for _ in range(atom_count + 1):  # comment and atom rows
                line = stream.readline()
                if not line:
                    raise ValueError(f"Incomplete trajectory frame {index} in {path}; use a completed run.")
                block.append(line)
            yield ase_io.read(StringIO("".join(block)), index=0, format="extxyz")


def read_first_trajectory_frame(path):
    """Read only the first frame; malformed or incomplete later frames are ignored."""
    with closing(iter_trajectory_frames(path)) as frames:
        frame = next(frames, None)
    if frame is None:
        raise ValueError(f"The trajectory is empty: {path}")
    return frame


def restart_md_here(api, checkpoint, config, *, output_dir=None):
    """Restore a matmalib checkpoint into one directory, defaulting to cwd.

    This mirrors matmalib's restart preparation and delegates integration to
    its unchanged dynamics implementation. Only step count and output paths
    may change; the usual restart overrides preserve masses and velocities.
    """

    from matmalib._mlmd_checkpoint import load_checkpoint, checkpoint_path, _bias_history
    from matmalib._mlmd_dynamics import dynamics, md_paths, distinct_paths, validate_md, _bias_outputs
    from matmalib._mlmd_io import positive

    positive("steps", config.steps, integer=True, zero=True)
    source = Path(checkpoint).expanduser().resolve()
    snapshot = load_checkpoint(source)
    metadata = snapshot["metadata"]
    if not metadata["portable_bias"]:
        raise ValueError("Automatic bias restart requires generated MetadynamicsConfig input.")
    fields = dict(metadata["config"])
    if fields["metadynamics"] is not None:
        fields["metadynamics"] = api.MetadynamicsConfig(**fields["metadynamics"])
    saved = api.MDConfig(**fields)
    if config.trajectory is None:
        raise ValueError("A restart trajectory path is required.")
    expected = replace(saved, steps=config.steps, trajectory=config.trajectory,
                       log_file=config.log_file, checkpoint_file=config.checkpoint_file,
                       overwrite=False, hydrogen_mass=None, heavy_mass_multiplier=1.0,
                       initialize_velocities=False)
    if (saved.metadynamics is None) != (config.metadynamics is None):
        raise ValueError("Restart must preserve the checkpoint's metadynamics configuration.")
    if saved.metadynamics is not None:
        expected = replace(expected, metadynamics=replace(
            saved.metadynamics, hills_file=config.metadynamics.hills_file,
            colvar_file=config.metadynamics.colvar_file, save_input=config.metadynamics.save_input,
            log_file=config.metadynamics.log_file))

    def normalized(value):
        # Checkpoint JSON lists and equivalent dataclass tuples compare equally.
        return json.loads(json.dumps(asdict(value), default=str))

    actual_fields, expected_fields = normalized(config), normalized(expected)
    changed = [key for key in expected_fields if actual_fields[key] != expected_fields[key]]
    if changed:
        raise ValueError(f"Restart may change only steps and output paths; incompatible fields: {changed}")
    config = expected
    validate_md(config, snapshot["atoms"])
    trajectory = Path(config.trajectory).expanduser().resolve()
    if trajectory.suffix.lower() not in (".xyz", ".extxyz"):
        raise ValueError("Restart trajectory must have an .xyz or .extxyz suffix.")

    paths = [trajectory, config.log_file, checkpoint_path(config), *_bias_outputs(config.metadynamics)]
    destinations = [Path(path).expanduser() for path in paths if path is not None]
    destination = Path.cwd().resolve() if output_dir is None else Path(output_dir).resolve()
    for path in destinations:
        if path.resolve().parent != destination:
            raise ValueError(f"Every restart output must be directly in the current directory for this run: {path}")
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Restart output already exists: {path}")
        if config.metadynamics is not None and any(char.isspace() for char in str(path.resolve())):
            raise ValueError("PLUMED output paths must not contain whitespace.")
    distinct_paths(source, *paths)
    config = replace(config, trajectory=trajectory)

    histories = {}
    if config.metadynamics is not None:
        old_meta, new_meta = saved.metadynamics, config.metadynamics
        histories = {role: path.expanduser().resolve() for role, path in _bias_history(new_meta).items()}
        original_histories = metadata.get("plumed_history_paths")
        if original_histories is None:
            original_histories = {role: path.expanduser().resolve()
                                  for role, path in _bias_history(old_meta).items()}
        replacements = {f"FILE={original_histories[role]}": f"FILE={path}"
                        for role, path in histories.items()}
        lines = list(metadata["plumed_input"])
        if old_meta.independent_biases:
            file_tokens = {token for line in lines for token in line.split() if token.startswith("FILE=")}
            if file_tokens != set(replacements):
                raise ValueError("Checkpoint PLUMED input and independent history paths disagree.")
        snapshot["plumed_input"] = [" ".join(replacements.get(token, token) for token in line.split())
                                    for line in lines]
        with ZipFile(source) as archive:
            missing = [f"plumed/{role}" for role in histories if f"plumed/{role}" not in archive.namelist()]
            if missing:
                raise ValueError(f"Checkpoint missing PLUMED history: {', '.join(missing)}")
            md_paths(source, config)
            copied = []
            try:
                for role, history in histories.items():
                    with archive.open(f"plumed/{role}") as inp, history.open("xb") as out:
                        copied.append(history)
                        shutil.copyfileobj(inp, out, length=1024 * 1024)
            except BaseException:
                for history in copied:
                    history.unlink(missing_ok=True)
                raise
    else:
        md_paths(source, config)
    dynamics(api, snapshot["atoms"], config, trajectory=trajectory, restart=snapshot)
    api.data.restarted_from = source
    return trajectory


# Cooperative checkpointing for batch jobs


class StopRequested(Exception):
    """A requested stop completed after a restartable checkpoint was saved."""

    def __init__(self, checkpoint, step):
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.step = int(step)
        super().__init__(f"Stopped after checkpoint step {self.step}: {self.checkpoint}")


class StopController:
    """Record SIGUSR1/SIGTERM/SIGINT and stop safely during dynamics.

    ``requested`` and ``signum`` remain available after leaving the context.
    The caller decides how to handle requests between simulation stages.
    """

    def __init__(self):
        self.requested = False
        self.signum = None
        self._handlers = None
        self._checkpoint_active = False

    def _handle_signal(self, signum, frame):
        self.signum = signum
        self.requested = True

    def __enter__(self):
        if self._handlers is not None:
            raise RuntimeError("StopController is already installed.")
        previous = {}
        try:
            for name in ("SIGUSR1", "SIGTERM", "SIGINT"):
                signum = getattr(signal, name, None)
                if signum is None:
                    continue
                previous[signum] = signal.signal(signum, self._handle_signal)
        except BaseException:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
            raise
        self._handlers = previous
        return self

    def __exit__(self, exc_type, exc, traceback):
        previous, self._handlers = self._handlers, None
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        return False

    @contextmanager
    def checkpoint_on_stop(self, final_step=None):
        """Finish a requested stop at the next completed MD checkpoint.

        ``final_step`` is an optional absolute step number. A request reaching
        that step is allowed to finish normally. The saved checkpoint retains
        the original cadence, even when the stop forces an early snapshot.
        """
        if final_step is not None and (
                isinstance(final_step, bool) or not isinstance(final_step, int) or final_step < 0):
            raise ValueError("final_step must be a nonnegative integer or None.")
        if self._checkpoint_active:
            raise RuntimeError("checkpoint_on_stop contexts cannot overlap.")
        from matmalib import _mlmd_dynamics as dynamics

        original_integrator = dynamics.integrator
        original_sample = dynamics._sample
        original_save = dynamics.save_checkpoint
        configs = {}
        active_config = None

        @wraps(original_integrator)
        def make_integrator(atoms, config, rng):
            nonlocal active_config
            if config.checkpoint_file is None:
                raise ValueError("Signal-aware dynamics requires checkpoint_file to be enabled.")
            dyn = original_integrator(atoms, config, rng)
            configs.setdefault(id(config), (config, config.checkpoint_interval))
            active_config = config
            return dyn

        @wraps(original_sample)
        def sample(*args, **kwargs):
            values = original_sample(*args, **kwargs)
            if self.requested and active_config is not None:
                # _sample runs after integration and before save_now is computed.
                # The library will flush PLUMED before calling save_checkpoint.
                active_config.checkpoint_interval = 1
            return values

        @wraps(original_save)
        def save_checkpoint(path, atoms, config, dyn, rng, **kwargs):
            saved_config = configs.get(id(config))
            if saved_config is not None:
                config.checkpoint_interval = saved_config[1]
            original_save(path, atoms, config, dyn, rng, **kwargs)
            if self.requested and (final_step is None or dyn.nsteps < final_step):
                # The checkpoint includes the current integrator/RNG state and
                # bias history. Never turn a failed write into a successful stop.
                raise StopRequested(path, dyn.nsteps)

        self._checkpoint_active = True
        dynamics.integrator = make_integrator
        dynamics._sample = sample
        dynamics.save_checkpoint = save_checkpoint
        try:
            yield self
        finally:
            dynamics.integrator = original_integrator
            dynamics._sample = original_sample
            dynamics.save_checkpoint = original_save
            for config, interval in configs.values():
                config.checkpoint_interval = interval
            self._checkpoint_active = False


# Command line and simulation workflow


def resolve_path(value, base):
    path = Path(value).expanduser()
    return (base / path if not path.is_absolute() else path).resolve()


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__,
        usage="%(prog)s --write-example FILE\n       %(prog)s INPUT.inp [--dry-run] [--output-dir DIR]"
              "\n       %(prog)s {run,resume} ...",
        epilog="The input file selects a fresh run or a production restart. "
               "Use the run/resume subcommands for additional overrides.")
    parser.add_argument("--write-example", type=Path, metavar="FILE", help="write a new AIMNet input file and exit")
    commands = parser.add_subparsers(dest="command")
    fresh = commands.add_parser("run", help="minimize, equilibrate, then run production")
    fresh.add_argument("--config", type=Path, default=Path("aimnet_md.inp"))
    fresh.add_argument("--model-mode", choices=("combined", "fine_tuned", "default_ensemble"))
    fresh.add_argument("--mode", choices=("md", "metadynamics"))
    fresh.add_argument("--steps", type=positive_int, help="production integration steps")
    fresh.add_argument("--no-minimize", action="store_true")
    for name in ("trajectory-interval", "log-interval", "colvar-stride", "checkpoint-interval"):
        fresh.add_argument(f"--{name}", type=positive_int)
    resumed = commands.add_parser("resume", help="continue from a production checkpoint into a new directory")
    resumed.add_argument("--run-dir", required=True, type=Path, help="source run with run_manifest.json")
    resumed.add_argument("--steps", type=positive_int, required=True, help="ADDITIONAL production steps")
    input_parser = argparse.ArgumentParser(description=__doc__)
    input_parser.add_argument("input", type=Path, help="CP2K-style AIMNet input file")
    for child in (fresh, resumed, input_parser):
        child.add_argument("--dry-run", action="store_true", help="validate inputs without loading models or creating a run")
        child.add_argument("--output-dir", type=Path, default=Path("."), help="write simulation files here (default: cwd)")
    for child in (fresh, resumed):
        child.add_argument("--model-dir", type=Path, help="find model basenames here after transfer")
        child.add_argument("--device", choices=("cuda", "cpu", "auto"))
        child.add_argument("--compile-model", action=argparse.BooleanOptionalAction, default=None)
    if argv and argv[0] not in {"run", "resume"} and not argv[0].startswith("-"):
        invocation = input_parser.parse_args(argv)
        try:
            settings, options = read_input(invocation.input)
        except (OSError, ValueError) as exc:
            input_parser.error(str(exc))
        if options["action"] == "run":
            args = parser.parse_args(["run", "--config", str(invocation.input)])
            args.input_settings = settings
        else:
            args = parser.parse_args(["resume", "--run-dir", options["source_run"],
                                      "--steps", str(options["steps"])])
            args.device = settings.get("device")
            args.compile_model = settings.get("compile_model")
        args.model_dir = Path(options["model_dir"]) if "model_dir" in options else None
        args.dry_run = invocation.dry_run or options["dry_run"]
        args.output_dir = invocation.output_dir
        args.input_path = invocation.input.expanduser().resolve()
        return args
    args = parser.parse_args(argv)
    if args.write_example is not None and args.command:
        parser.error("Use --write-example separately from run or resume.")
    if not args.command and args.write_example is None:
        parser.error("Specify an input file, --write-example FILE, run or resume.")
    if args.command == "run" and args.config.suffix.lower() != ".json":
        try:
            args.input_settings, options = read_input(args.config)
            if options["action"] != "run":
                raise ValueError("ACTION RESUME requires direct invocation: run_trajectories.py INPUT.inp")
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if args.model_dir is None and "model_dir" in options:
            args.model_dir = Path(options["model_dir"])
        args.dry_run = args.dry_run or options["dry_run"]
        args.input_path = args.config.expanduser().resolve()
    return args


def load_settings(args):
    config_path = args.config.expanduser().resolve()
    settings = deepcopy(args.input_settings) if hasattr(args, "input_settings") else json.loads(config_path.read_text())
    allowed = {"schema_version", "input_file", "input_format", "device", "compile_model",
               "model_mode", "fine_tuned_model", "default_models", "system", "minimization",
               "equilibration", "production", "metadynamics", "output"}
    if not isinstance(settings, dict) or set(settings) != allowed:
        raise ValueError(f"Configuration must contain exactly these keys: {sorted(allowed)}")
    if settings["schema_version"] != 1:
        raise ValueError("Unsupported configuration schema_version")
    settings["input_file"] = str(resolve_path(settings["input_file"], config_path.parent))
    for key in ("device", "compile_model", "model_mode"):
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
    if args.mode:
        settings["production"]["mode"] = args.mode
    if args.steps:
        settings["production"]["steps"] = args.steps
    if args.no_minimize:
        settings["minimization"]["enabled"] = False
    for key in ("trajectory_interval", "log_interval", "colvar_stride", "checkpoint_interval"):
        value = getattr(args, key)
        if value is not None:
            settings["output"][key] = value
    if settings["device"] not in ("cuda", "cpu", "auto"):
        raise ValueError("device must be cuda, cpu, or auto")
    if not isinstance(settings["compile_model"], bool):
        raise ValueError("compile_model must be a boolean")
    if not isinstance(settings["minimization"]["enabled"], bool):
        raise ValueError("minimization.enabled must be a boolean")
    for key, value in settings["output"].items():
        if key not in ("trajectory_interval", "log_interval", "colvar_stride", "checkpoint_interval"):
            raise ValueError(f"Unknown output option: {key}")
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"output.{key} must be a positive integer")
    if settings["production"].get("initialize_velocities") is not False:
        raise ValueError("Production must preserve equilibrated velocities: initialize_velocities=false")
    if settings["production"].get("hydrogen_mass") is not None:
        raise ValueError("Set production hydrogen_mass=null; assign masses during equilibration")
    if settings["production"].get("heavy_mass_multiplier", 1.0) != 1.0:
        raise ValueError("Set production heavy_mass_multiplier=1; assign masses during equilibration")
    selected = {
        "combined": [settings["fine_tuned_model"], *settings["default_models"]],
        "fine_tuned": [settings["fine_tuned_model"]],
        "default_ensemble": settings["default_models"],
    }.get(settings["model_mode"])
    if not selected or not all(selected) or (settings["model_mode"] == "combined" and len(selected) < 2):
        raise ValueError("Choose combined, fine_tuned, or default_ensemble and supply model files")
    models = [resolve_path(Path(p).name, args.model_dir.expanduser().resolve()) if args.model_dir
              else resolve_path(p, config_path.parent) for p in selected]
    if len(models) != len(set(models)):
        raise ValueError("Each selected model must have a distinct path.")
    for path in [Path(settings["input_file"]), *models]:
        if not path.is_file():
            raise FileNotFoundError(path)
    return settings, models, config_path


def configure_environment(compile_model):
    configure_model_compilation(compile_model)
    os.environ.setdefault("MPLBACKEND", "Agg")
    if hasattr(os, "getuid"):
        os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / f"aimnet-mpl-{os.getuid()}"))


def library():
    from matmalib import mlmd, _mlmd_io
    if not hasattr(mlmd.MetadynamicsConfig, "independent_biases") or not hasattr(_mlmd_io, "whole_molecule_positions"):
        raise RuntimeError("Install matmalib 0.4.3 with independent bias and whole-molecule output support.")
    return mlmd


def check_runtime(device, metadynamics):
    device = resolve_device(device)
    if metadynamics:
        check_plumed()
    return device


def versions():
    result = {}
    for package in ("matmalib", "ase", "torch", "aimnet", "numpy", "plumed"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def execution_metadata():
    return dict(python=sys.executable, versions=versions(),
                slurm={key: value for key, value in os.environ.items() if key.startswith("SLURM_")},
                runtime_flags={key: os.environ.get(key) for key in
                               ("TORCH_COMPILE_DISABLE", "TORCH_DISABLE_NATIVE_JIT", "CUDA_VISIBLE_DEVICES")})


def make_configs(settings, destination, api_class, atom_count):
    system = deepcopy(settings["system"])
    minimum = deepcopy(settings["minimization"])
    minimum.pop("enabled")
    min_config = api_class.MinimizationConfig(**system, **minimum, log_file=destination / "minimize.log")
    dynamic_system = {**system, "cell": None, "pbc": None}
    output = settings["output"]
    common = {key: output[key] for key in ("trajectory_interval", "log_interval", "checkpoint_interval")}
    eq = api_class.EquilibrationConfig(
        **dynamic_system, **settings["equilibration"], **common,
        trajectory=destination / "equilibration.xyz", log_file=destination / "equilibration.log",
        checkpoint_file=destination / "equilibration.checkpoint.npz")
    controls = None
    meta = None
    if settings["production"]["mode"] == "metadynamics":
        fields = deepcopy(settings["metadynamics"])
        cvs = fields.pop("cvs")
        pauses = fields.pop("pause_by_cv", {})
        independent = fields.pop("independent_biases", False)
        pause_when = fields.pop("pause_when", None)
        controls = api_class.validate_metadynamics(cvs, pause_when, atom_count=atom_count,
                                                  independent_biases=independent, pause_by_cv=pauses)
        meta = api_class.MetadynamicsConfig(
            **fields, cvs=controls["cvs"], independent_biases=independent,
            pause_by_cv=controls["pause_by_cv"], pause_when=controls["stop_rule"],
            temperature_K=settings["production"]["temperature_K"],
            hills_file=destination / "HILLS", colvar_file=destination / "COLVAR",
            colvar_stride=output["colvar_stride"], save_input=destination / "plumed.dat",
            log_file=destination / "plumed.log")
    production = api_class.MDConfig(
        **dynamic_system, **settings["production"], **common,
        trajectory=destination / "trajectory.xyz", log_file=destination / "md.log",
        checkpoint_file=destination / "trajectory.checkpoint.npz", metadynamics=meta)
    return min_config, eq, production, controls


def artifacts_for(config, controls):
    artifacts = dict(trajectory="trajectory.xyz", log="md.log", extended_energy="extended_energy.log",
                     checkpoint="trajectory.checkpoint.npz", ring_reference="ring_reference.xyz")
    if config.ensemble.upper() == "NPT":
        artifacts["pressure"] = "pressure.log"
    if config.metadynamics is not None:
        artifacts.update(colvar="COLVAR", plumed_input="plumed.dat")
        if controls and controls.get("independent_biases"):
            artifacts["hills_by_cv"] = {cv["label"]: "HILLS." + cv["label"] for cv in controls["cvs"]}
        else:
            artifacts["hills"] = "HILLS"
    return artifacts


def set_status(destination, status, phase, **extra):
    write_json(destination / "run_status.json", dict(status=status, phase=phase,
               updated_utc=datetime.now(timezone.utc).isoformat(), **extra))


def check_output_collisions(destination, controls=None):
    """Protect previous simulation results, including dangling symlinks."""
    if destination.exists() and not destination.is_dir():
        raise NotADirectoryError(destination)
    names = {"input.xyz", "run_manifest.json", "run_status.json", "settings.json", "relaxed.xyz",
             "minimize.log", "minimization_summary.json", "equilibration.xyz", "equilibration.log",
             "equilibration.checkpoint.npz", "equilibrated.xyz", "equilibration_summary.json",
             "production_com_motion.json", "ring_reference.xyz", "trajectory.xyz", "md.log",
             "extended_energy.log", "pressure.log", "trajectory.checkpoint.npz", "production_summary.json",
             "COLVAR", "HILLS", "plumed.dat", "plumed.log", "trajectory.plumed", "restart_input.npz"}
    if controls and controls.get("independent_biases"):
        names.update(f"HILLS.{cv['label']}" for cv in controls["cvs"])
    collisions = sorted(name for name in names if (destination / name).exists() or (destination / name).is_symlink())
    if collisions:
        raise FileExistsError(f"Simulation output already exists in {destination}: " + ", ".join(collisions)
                              + ". Choose a new --output-dir.")


def run_phase(api, destination, phase, callback):
    set_status(destination, "running", phase)
    print(f"Starting {phase}; output: {destination}", flush=True)
    try:
        result = callback()
    except BaseException as exc:
        summary = deepcopy(getattr(api.data, "summary", {}))
        if isinstance(exc, StopRequested):
            summary.update(status="interrupted", checkpoint_file=str(exc.checkpoint), checkpoint_step=exc.step)
            set_status(destination, "interrupted", phase, checkpoint=str(exc.checkpoint), step=exc.step)
        else:
            set_status(destination, "failed", phase, error=f"{type(exc).__name__}: {exc}")
        write_json(destination / f"{phase}_summary.json", summary)
        raise
    write_json(destination / f"{phase}_summary.json", api.data.summary)
    print(f"Finished {phase}: {api.data.summary.get('status', 'complete')}", flush=True)
    return result


def observe_production(stop, destination, config, *, start_step=0):
    stack = ExitStack()
    try:
        stack.enter_context(stop.checkpoint_on_stop(final_step=start_step + config.steps))
        stack.enter_context(record_npt_pressure(destination / "pressure.log", config.ensemble,
                                               config.log_interval, config.steps))
        stack.enter_context(record_extended_energy(destination / "extended_energy.log", config.log_interval, config.steps))
    except BaseException:
        stack.close()
        raise
    return stack


def new_run(args, *, calculator=None):
    """calculator is an internal injection point for inexpensive CPU workflow tests."""
    settings, models, config_path = load_settings(args)
    configure_environment(settings["compile_model"])
    api_class = library()
    from ase import io
    from matmalib._mlmd_dynamics import validate_md
    from matmalib._mlmd_io import prepare, positive
    destination = args.output_dir.expanduser().resolve()
    source = io.read(settings["input_file"], index=0, format=settings["input_format"])
    source.calc = None
    minimum, equilibration, production, controls = make_configs(settings, destination, api_class, len(source))
    atoms = prepare(source, api_class.SystemConfig(**settings["system"]))
    validate_md(equilibration, atoms)
    validate_md(production, atoms)
    if settings["minimization"]["enabled"]:
        import ase.optimize
        from ase.optimize.optimize import Optimizer
        for name in ("fmax", "maxstep"):
            positive(f"minimization.{name}", getattr(minimum, name))
        positive("minimization.steps", minimum.steps, integer=True, zero=True)
        optimizers = {name.upper() for name, cls in vars(ase.optimize).items()
                      if isinstance(cls, type) and issubclass(cls, Optimizer) and cls is not Optimizer}
        if not isinstance(minimum.optimizer, str) or minimum.optimizer.upper() not in optimizers:
            raise ValueError("minimization.optimizer must name an optimizer exported by ase.optimize")
    if production.steps <= 0:
        raise ValueError("production.steps must be positive")
    if atoms.constraints:
        raise ValueError("This notebook workflow removes COM before production and requires unconstrained atoms")
    # Validate generated PLUMED input, including all bias parameters and paths, before loading models.
    if production.metadynamics:
        from matmalib._mlmd_plumed import input_lines
        if any(char.isspace() for char in str(destination)):
            raise ValueError("PLUMED output paths must not contain whitespace")
        # matmalib's input generator creates parent directories. Validate in
        # scratch so --dry-run never creates or reserves a real run directory.
        with tempfile.TemporaryDirectory(prefix="aimnet-validate-") as temporary:
            check_meta = replace(production.metadynamics,
                                 hills_file=Path(temporary) / "HILLS", colvar_file=Path(temporary) / "COLVAR")
            input_lines(check_meta, atoms, replace(production, metadynamics=check_meta))
    check_output_collisions(destination, controls)
    model_records = [dict(path=str(path), sha256=sha256(path)) for path in models]
    plan = dict(operation="run", run_dir=destination, atoms=len(atoms), model_mode=settings["model_mode"],
                cell_angstrom=atoms.cell.array.tolist(), pbc=atoms.pbc.tolist(),
                models=model_records, device=settings["device"], compile_model=settings["compile_model"],
                minimize_enabled=settings["minimization"]["enabled"],
                minimization=asdict(minimum), equilibration=asdict(equilibration), production=asdict(production))
    if args.dry_run:
        print(json.dumps(plan, indent=2, default=json_default))
        return destination
    device = check_runtime(settings["device"], production.metadynamics is not None) if calculator is None else "cpu"
    api = (api_class(calculator=calculator) if calculator is not None else
           api_class(model_path=[str(path) for path in models], device=device, compile_model=settings["compile_model"]))
    input_hash = sha256(settings["input_file"])
    config_text = config_path.read_text()
    config_hash = sha256(config_path)
    destination.mkdir(exist_ok=True, parents=True)
    io.write(destination / "input.xyz", atoms, format="extxyz", write_results=False)
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), **execution_metadata(),
                    device=device, compile_model=settings["compile_model"], model_mode=settings["model_mode"],
                    models=model_records, input=dict(path=settings["input_file"], sha256=input_hash,
                                                    format=settings["input_format"]),
                    minimize_enabled=settings["minimization"]["enabled"], minimization=asdict(minimum),
                    equilibration=asdict(equilibration), production=asdict(production),
                    metadynamics_controls=controls, artifacts=artifacts_for(production, controls),
                    analysis_settings=dict(mode=production.mode, temperature_K=production.temperature_K,
                        timestep_fs=production.timestep_fs, save_every=production.trajectory_interval,
                        ring_detection="Glycan from first production frame", view_atoms_1based=None,
                        metad_atoms_1based=next((cv["atoms"] for cv in (controls or {}).get("cvs", [])
                                                if cv["type"] == "DISTANCE"), [3, 11])),
                    runner=dict(script=Path(__file__).name, sha256=sha256(__file__),
                                config_source=str(config_path), config_sha256=config_hash,
                                config_text=config_text))
    write_json(destination / "run_manifest.json", manifest)
    write_json(destination / "settings.json", settings)
    print(f"Run directory: {destination}\nPotential: {settings['model_mode']} ({len(models)} members); device={device}", flush=True)
    with StopController() as stop:
        relaxed = (run_phase(api, destination, "minimization", lambda: api.minimize(
            atoms, minimum, output=destination / "relaxed.xyz", output_format="state"))
            if settings["minimization"]["enabled"] else atoms)
        with stop.checkpoint_on_stop(final_step=equilibration.steps):
            equilibrated = run_phase(api, destination, "equilibration", lambda: api.equilibrate(
                relaxed, equilibration, output=destination / "equilibrated.xyz", output_format="state"))
        production_atoms, com_report = prepare_production_state(equilibrated)
        write_json(destination / "production_com_motion.json", com_report)
        io.write(destination / "ring_reference.xyz", production_atoms, format="extxyz", write_results=False)
        with observe_production(stop, destination, production):
            run_phase(api, destination, "production", lambda: api.run_md(production_atoms, production))
    set_status(destination, "complete", "production", checkpoint=str(production.checkpoint_file))
    print(f"Complete. Restart checkpoint: {production.checkpoint_file}", flush=True)
    return destination


def relocated_models(manifest, source_dir, model_dir=None):
    """Locate the original model weights after a run or project has been moved."""
    records = []
    entries = manifest.get("models")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Run manifest has no models")
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError("Invalid recorded model entry.")
        expected = entry.get("sha256")
        if not isinstance(expected, str) or re.fullmatch(r"[0-9a-fA-F]{64}", expected) is None:
            raise ValueError("Each original model must have a recorded SHA-256 hash.")
        basename = Path(entry["path"]).name
        if model_dir is not None:
            path = Path(model_dir).expanduser().resolve() / basename
        else:
            path = resolve_path(entry["path"], Path(source_dir))
            if not path.is_file():
                local = Path(__file__).resolve().parent / "local" / "models" / basename
                if local.is_file():
                    path = local
        if not path.is_file():
            raise FileNotFoundError(f"Model not found: {path}; use --model-dir after transferring a run")
        digest = sha256(path)
        if digest != expected.lower():
            raise ValueError(f"Model hash differs from the original run. Model changed since production: {path}")
        records.append(dict(path=str(path), sha256=digest))
    return records


def resume_run(args, *, calculator=None):
    source_dir = args.run_dir.expanduser().resolve()
    old = json.loads((source_dir / "run_manifest.json").read_text())
    compile_model = old.get("compile_model", False) if args.compile_model is None else args.compile_model
    configure_environment(compile_model)
    api_class = library()
    from ase import io
    import numpy as np
    from matmalib._mlmd_checkpoint import load_checkpoint
    from matmalib._mlmd_dynamics import validate_md
    artifacts = old.get("artifacts", {})
    checkpoint = resolve_path(artifacts.get("checkpoint", "trajectory.checkpoint.npz"), source_dir)
    if not checkpoint.is_file() and artifacts.get("restart_input"):
        checkpoint = resolve_path(artifacts["restart_input"], source_dir)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"No production checkpoint at {checkpoint}. Production resume requires a completed production step; "
                                "an equilibration-only checkpoint cannot be used as production. See README.md.")
    snapshot = load_checkpoint(checkpoint)
    metadata = snapshot["metadata"]
    if not metadata["portable_bias"]:
        raise ValueError("Only generated matmalib metadynamics histories support automatic restart")
    models = relocated_models(old, source_dir, args.model_dir)
    destination = args.output_dir.expanduser().resolve()
    fields = deepcopy(metadata["config"])
    fields.update(steps=args.steps, trajectory=destination / "trajectory.xyz", log_file=destination / "md.log",
                  checkpoint_file=destination / "trajectory.checkpoint.npz", initialize_velocities=False,
                  hydrogen_mass=None, heavy_mass_multiplier=1.0, overwrite=False)
    meta = fields["metadynamics"]
    controls = api_class.read_metadynamics_spec(metadata.get("plumed_input") or []) if meta is not None else None
    check_output_collisions(destination, controls)
    if meta is not None:
        meta.update(hills_file=destination / "HILLS", colvar_file=destination / "COLVAR",
                    save_input=destination / "plumed.dat", log_file=None)
        fields["metadynamics"] = api_class.MetadynamicsConfig(**meta)
    production = api_class.MDConfig(**fields)
    validate_md(production, snapshot["atoms"])
    if meta is not None and any(char.isspace() for char in str(destination)):
        raise ValueError("PLUMED output paths must not contain whitespace")
    reference_path = resolve_path(artifacts.get("ring_reference", artifacts.get("trajectory", "trajectory.xyz")), source_dir)
    reference = read_first_trajectory_frame(reference_path)
    if not np.array_equal(reference.numbers, snapshot["atoms"].numbers):
        raise ValueError("Ring reference and checkpoint have different atom identities")
    requested_device = args.device or old.get("device", "cuda")
    plan = dict(operation="resume", source_checkpoint=checkpoint, run_dir=destination, models=models,
                device=requested_device, compile_model=compile_model, start_step=metadata["step"],
                additional_steps=args.steps, production=asdict(production))
    if args.dry_run:
        print(json.dumps(plan, indent=2, default=json_default))
        return destination
    device = check_runtime(requested_device, meta is not None) if calculator is None else "cpu"
    destination.mkdir(exist_ok=True, parents=True)
    # Freeze the input snapshot: the source may be a job still updating its checkpoint.
    restart_input = destination / "restart_input.npz"
    shutil.copyfile(checkpoint, restart_input)
    copied = load_checkpoint(restart_input)
    if copied["metadata"]["step"] != metadata["step"] or sha256(checkpoint) != sha256(restart_input):
        raise RuntimeError("Source checkpoint changed during preparation; resume from a stopped job")
    io.write(destination / "ring_reference.xyz", reference, format="extxyz", write_results=False)
    io.write(destination / "input.xyz", snapshot["atoms"], format="extxyz", write_results=False)
    new_artifacts = artifacts_for(production, controls)
    new_artifacts["restart_input"] = restart_input.name
    manifest = deepcopy(old)
    manifest.update(created_utc=datetime.now(timezone.utc).isoformat(), **execution_metadata(),
                    device=device, compile_model=compile_model, models=models, production=asdict(production),
                    artifacts=new_artifacts, minimize_enabled=False, metadynamics_controls=controls,
                    input=dict(path=str(destination / "input.xyz"), sha256=sha256(destination / "input.xyz"), format="extxyz"),
                    continuation=dict(source_run=str(source_dir), source_checkpoint=str(checkpoint),
                        start_step=metadata["step"], start_time_fs=metadata["time_fs"], additional_steps=args.steps,
                        restart_checkpoint=str(restart_input), equilibration_performed=False,
                        bias_history="cumulative through checkpoint, then new segment"))
    manifest["analysis_settings"].update(mode=production.mode, temperature_K=production.temperature_K,
        timestep_fs=production.timestep_fs, save_every=production.trajectory_interval)
    manifest["runner"] = dict(script=Path(__file__).name, sha256=sha256(__file__))
    if getattr(args, "input_path", None) is not None:
        manifest["runner"].update(config_source=str(args.input_path),
                                  config_sha256=sha256(args.input_path), config_text=args.input_path.read_text())
    write_json(destination / "run_manifest.json", manifest)
    api = (api_class(calculator=calculator) if calculator is not None else
           api_class(model_path=[entry["path"] for entry in models], device=device, compile_model=compile_model))
    print(f"Run directory: {destination}\nContinuing step {metadata['step']} for {args.steps} additional steps", flush=True)
    with StopController() as stop, observe_production(stop, destination, production, start_step=metadata["step"]):
        run_phase(api, destination, "production",
                  lambda: restart_md_here(api, restart_input, production, output_dir=destination))
    set_status(destination, "complete", "production", checkpoint=str(production.checkpoint_file))
    print(f"Complete. Restart checkpoint: {production.checkpoint_file}", flush=True)
    return destination


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.write_example is not None:
            path = args.write_example.expanduser()
            with path.open("x") as stream:
                stream.write(EXAMPLE_INPUT)
            print(f"Wrote {path}. Review system and simulation settings before running.")
            return 0
        (new_run if args.command == "run" else resume_run)(args)
    except StopRequested as exc:
        advice = ("Equilibration was interrupted. Start a fresh run; automatic resume handles production checkpoints only."
                  if exc.checkpoint.name == "equilibration.checkpoint.npz" else
                  "Resume this run directory in a new Slurm job.")
        print(f"Stopped after checkpoint step {exc.step}: {exc.checkpoint}\n{advice} Exit status 75.", file=sys.stderr, flush=True)
        return 75
    except (OSError, ValueError, ImportError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    except Exception:
        traceback.print_exc()
        return 1
    return 0


# Trajectory plots and reductions


_TORSION_LABELS_BY_ATOMS = {
    (1, 5, 17, 23): "metadynamics collective variable",
    (5, 17, 23, 24): "protecting group torsion angle",
}
TORSION_TRACE_LABELS = tuple(_TORSION_LABELS_BY_ATOMS.values())


def torsion_trace_label(quartet):
    """Name the original donor torsions and identify other traces by atom number."""
    # Reversing all four indices describes the same dihedral.
    key = min(quartet, quartet[::-1])
    return _TORSION_LABELS_BY_ATOMS.get(key, "Atoms " + "–".join(map(str, quartet)))


def _vector(values, name):
    import numpy as np

    result = np.asarray(values, dtype=float)
    if result.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    return result


def window_from_time_fraction(time, fraction, *, span=None):
    """Return a sample window for a fraction of the specified or saved time span.

    For N uniformly spaced times, round(fraction * (N - 1)) + 1 samples
    span the requested fraction of time[-1] - time[0], within half a step.
    Fraction 0 returns one sample (no smoothing); fraction 1 uses all samples.
    Irregular saved times use their mean interval to select the sample count,
    so the duration fraction is approximate for each window. Center plotted
    averages with rolling_mean(time, window) to retain the actual timestamps.
    Keep missing-value time slots in this grid so gaps do not shorten the
    trajectory duration or change the smoothing scale.
    """
    import numpy as np

    if isinstance(fraction, (bool, np.bool_)) or not isinstance(fraction, Real):
        raise ValueError("fraction must be a finite number between 0 and 1.")
    fraction = float(fraction)
    if not np.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("fraction must be a finite number between 0 and 1.")
    time = _vector(time, "time")
    if span is not None and (not np.isfinite(span) or span < 0):
        raise ValueError("span must be finite and nonnegative.")
    if not len(time) or not np.isfinite(time).all():
        raise ValueError("time must contain at least one finite sample and no nonfinite values.")
    if len(time) == 1:
        return 1
    with np.errstate(over="ignore", invalid="ignore"):
        intervals = np.diff(time)
        step = (time[-1] - time[0]) / (len(time) - 1)
    if (not np.isfinite(intervals).all() or not np.isfinite(step)
            or np.any(intervals <= 0)):
        raise ValueError("time must be finite and strictly increasing.")
    # fraction * duration / mean_interval == fraction * (N - 1).
    # This form also avoids avoidable roundoff from changing time units.
    steps = fraction * (len(time) - 1) if span is None else min(len(time) - 1, fraction * span / step)
    return min(len(time), max(1, round(steps) + 1))


def rolling_mean(values, window):
    """O(N) full-window mean, with NaN for any window containing nonfinite data.

    Results have length N - window + 1. Pair them with rolling_mean(time,
    window) to place each value at the center of its contributing frames.
    """
    import numpy as np

    values = _vector(values, "values")
    try:
        width = operator.index(window)
    except TypeError as exc:
        raise ValueError("window must be an integer.") from exc
    if isinstance(window, (bool, np.bool_)) or not 1 <= width <= len(values):
        raise ValueError("window must lie between 1 and the number of values.")
    finite = np.isfinite(values)
    cumulative = np.empty(len(values) + 1, dtype=float)
    cumulative[0] = 0.0
    np.cumsum(np.where(finite, values, 0.0), out=cumulative[1:])
    result = (cumulative[width:] - cumulative[:-width]) / width
    if not finite.all():
        missing = np.empty(len(values) + 1, dtype=np.int64)
        missing[0] = 0
        np.cumsum(~finite, out=missing[1:])
        result[missing[width:] != missing[:-width]] = np.nan
    return result


def _period(period):
    import numpy as np

    if period is not None and (not np.isfinite(period) or period <= 0):
        raise ValueError("period must be finite and positive.")
    return period


def circular_rolling_mean(values, window, period=360.0):
    """Full-window circular mean in [0, period), preserving undefined windows."""
    import numpy as np

    _period(period)
    if period is None:
        raise ValueError("A circular mean requires a period.")
    values = _vector(values, "values")
    radians = np.where(np.isfinite(values), values, np.nan) * (2 * np.pi / period)
    mean_sin = rolling_mean(np.sin(radians), window)
    mean_cos = rolling_mean(np.cos(radians), window)
    result = np.mod(np.arctan2(mean_sin, mean_cos) * (period / (2 * np.pi)), period)
    result[np.hypot(mean_sin, mean_cos) < 1e-12] = np.nan
    return result


def reduced_trace(time, values, *, max_points=20_000, period=None, period_start=0.0):
    """Return time-ordered bin minima/maxima, endpoints, and required NaN gaps.

    The returned arrays contain at most max_points vertices, including gaps.
    Set max_points=None for every frame. Periodic bins retain extrema from
    each half-circle, preserving excursions on both sides of the wrap seam
    at period_start. Values should already be wrapped to the displayed range.
    Tiny budgets (8--10) retain only the two extrema away from that seam.
    Jumps exceeding half a period are gaps. A gap anywhere between retained
    frames prevents those frames from being joined, even inside a bin.
    """
    import numpy as np

    time = _vector(time, "time")
    values = _vector(values, "values")
    if len(time) != len(values):
        raise ValueError("time and values must have the same length.")
    _period(period)
    if max_points is not None:
        try:
            limit = operator.index(max_points)
        except TypeError as exc:
            raise ValueError("max_points must be an integer or None.") from exc
        if isinstance(max_points, (bool, np.bool_)) or limit < 8:
            raise ValueError("max_points must be at least 8, or None.")
    else:
        limit = None
    n = len(values)
    if not n:
        return time.copy(), values.copy()
    finite = np.isfinite(time) & np.isfinite(values)
    discontinuity = ~finite[:-1] | ~finite[1:]
    wraps = np.zeros(max(0, n - 1), dtype=bool)
    if period is not None:
        with np.errstate(invalid="ignore", over="ignore"):
            wraps = finite[:-1] & finite[1:] & (np.abs(np.diff(values)) > period / 2)
        discontinuity |= wraps

    if limit is None or n + np.count_nonzero(wraps) <= limit:
        indices = np.arange(n)
    else:
        # Periodic traces need four extrema per bin: a global min/max would
        # favor values close to the wrap seam and hide excursions away from it.
        # Reserve a NaN between every retained point, plus global endpoints.
        extrema_per_bin = 4 if period is not None and limit >= 11 else 2
        n_bins = max(1, (limit - 3) // (2 * extrema_per_bin))
        width = (n + n_bins - 1) // n_bins
        rows = (n + width - 1) // width
        padded = np.empty(rows * width)
        blocks = padded.reshape(rows, width)
        starts = np.arange(rows) * width
        if period is None:
            selection_values = values
            groups = [(finite, True, True)]
        else:
            selection_values = np.remainder(values - period_start, period,
                                            where=finite, out=np.zeros(n))
            lower = finite & (selection_values < period / 2)
            upper = finite & ~lower
            tiny_split = extrema_per_bin == 2 and lower.any() and upper.any()
            groups = [(lower, not tiny_split, True), (upper, True, not tiny_split)]

        extrema = []
        for mask, keep_min, keep_max in groups:
            for find_min in (True, False):
                if not (keep_min if find_min else keep_max):
                    continue
                padded.fill(np.inf if find_min else -np.inf)
                np.copyto(padded[:n], selection_values, where=mask)
                candidates = starts + (blocks.argmin(axis=1) if find_min else blocks.argmax(axis=1))
                candidates = candidates[candidates < n]
                extrema.append(candidates[mask[candidates]])
        extrema = np.concatenate(extrema)
        indices = np.unique(np.concatenate(([0], extrema, [n - 1])))

    x = np.where(finite[indices], time[indices], np.nan)
    y = np.where(finite[indices], values[indices], np.nan)
    if len(indices) > 1 and discontinuity.any():
        segments = np.empty(n, dtype=np.int64)
        segments[0] = 0
        np.cumsum(discontinuity, out=segments[1:])
        gaps = np.flatnonzero(
            (segments[indices[1:]] != segments[indices[:-1]])
            & finite[indices[1:]] & finite[indices[:-1]]
        ) + 1
        x = np.insert(x, gaps, np.nan)
        y = np.insert(y, gaps, np.nan)
    return x, y


def plot_trace(ax, time, values, *, max_points=20_000, period=None, period_start=0.0, **style):
    """Plot a bounded trace, marking isolated points so frequent gaps stay visible.

    An explicit marker argument overrides the automatic isolated-point markers.
    """
    import numpy as np

    x, y = reduced_trace(time, values, max_points=max_points, period=period,
                         period_start=period_start)
    if "marker" not in style:
        finite = np.isfinite(x) & np.isfinite(y)
        isolated = finite.copy()
        isolated[1:] &= ~finite[:-1]
        isolated[:-1] &= ~finite[1:]
        positions = np.flatnonzero(isolated)
        if len(positions):
            style["marker"] = "."
            style.setdefault("markersize", 2.5)
            style["markevery"] = positions.tolist()
    return ax.plot(x, y, **style)[0]


def moving_trajectory_average(time_ps, values, window=None, circular=False,
                             average_fraction=0.01, *, left_aligned=False, xlimits=None):
    """Place full-window means at the window center or its first recorded time."""
    import numpy as np

    time_ps, values = np.asarray(time_ps, dtype=float), np.asarray(values, dtype=float)
    if (time_ps.ndim != 1 or values.ndim != 1 or time_ps.shape != values.shape
            or not len(time_ps)):
        raise ValueError("Times and values must be nonempty matching one-dimensional arrays.")
    if not np.isfinite(time_ps).all() or np.any(np.diff(time_ps) <= 0):
        raise ValueError("Sample times must be finite and strictly increasing.")
    if np.isinf(values).any():
        raise ValueError("Values may be finite or undefined (NaN), but not infinite.")
    if window is None:
        span = None if xlimits is None else abs(xlimits[1] - xlimits[0])
        window = window_from_time_fraction(time_ps, average_fraction, span=span)
    if isinstance(window, bool) or not isinstance(window, Integral) or window <= 0:
        raise ValueError("The averaging window must be a positive integer number of frames.")
    window = min(window, len(time_ps))
    if left_aligned:
        average_time = time_ps[:len(time_ps) - window + 1]
    else:
        # Subtract the time origin to retain precision on continuation trajectories.
        average_time = time_ps[0] + rolling_mean(time_ps - time_ps[0], window)
    if circular:
        average = circular_rolling_mean(values, window)
        average[np.isclose(average, 360.0, atol=1e-10, rtol=0)] = 0.0
    else:
        average = rolling_mean(values, window)
    return average_time, average


def plot_cp_angles(data, ring, average_window=None, raw_alpha=0.24,
                   average_fraction=0.01, max_points=20_000):
    """Match traj.ipynb's overlaid theta/phi traces and centered circular smoothing."""
    import numpy as np
    import matplotlib.pyplot as plt

    columns = list(data.columns)
    time_ps = np.asarray(data.data[:, columns.index("time")], dtype=float).copy()
    if data.time_unit == "fs":
        time_ps /= 1000
    elif data.time_unit != "ps":
        raise ValueError("Cremer-Pople times must be recorded in fs or ps.")
    angle_unit = getattr(data, "angle_unit", "degrees")
    if angle_unit not in {"degrees", "radians"}:
        raise ValueError("Cremer-Pople angles must be in degrees or radians.")
    traces = []
    for name, label, color in (("theta", "θ", "#004992"), ("phi", "φ", "#a70b00")):
        column = f"monomer_{ring}.{name}"
        if column not in columns:
            if name == "theta":
                continue  # Five-membered rings have Q and phi only.
            raise ValueError(f"Missing Cremer-Pople column: {column}")
        values = np.asarray(data.data[:, columns.index(column)], dtype=float).copy()
        if angle_unit == "radians":
            values = np.rad2deg(values)
        if name == "phi":
            values %= 360.0
        average_time, average = moving_trajectory_average(
            time_ps, values, average_window, circular=name == "phi",
            average_fraction=average_fraction)
        traces.append((name, label, color, values, average_time, average))

    fig, ax = plt.subplots(figsize=(11, 3.6), constrained_layout=True)
    for name, label, color, values, average_time, average in traces:
        period = 360.0 if name == "phi" else None
        plot_trace(ax, time_ps, values, max_points=max_points, period=period,
                   color=color, linewidth=0.6, alpha=raw_alpha, zorder=1)
        plot_trace(ax, average_time, average, max_points=max_points, period=period,
                   color=color, linewidth=2, label=label, zorder=2)
    ax.set(xlabel="Time (ps)", ylabel="Cremer–Pople angle (°)",
           ylim=(0, 360), yticks=np.arange(0, 361, 60))
    if len(time_ps) > 1:
        ax.set_xlim(time_ps[0], time_ps[-1])
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right", ncols=2)
    return fig


def _torsion_mean_near_zero(finite_angles):
    """True when the circular mean is closer to 0° than to 180°."""
    import numpy as np

    return finite_angles.size > 0 and np.cos(np.deg2rad(finite_angles)).mean() > 1e-12


def plot_reference_cv(time_ps, values, *, ylabel, color, average_window=None,
                      raw_alpha=0.24, circular=False, average_fraction=0.01,
                      max_points=None, axes=None, label=None, histogram_bins="rice",
                      xlimits=None, left_aligned=False, period_start=None):
    """Plot a raw CV, its moving average, and a histogram over all sampled values."""
    import numpy as np
    import matplotlib.pyplot as plt

    time_ps, values = np.asarray(time_ps, dtype=float), np.asarray(values, dtype=float)
    average_time, average = moving_trajectory_average(
        time_ps, values, average_window, circular=circular,
        average_fraction=average_fraction, left_aligned=left_aligned, xlimits=xlimits)
    if period_start is None:
        period_start = -180.0 if circular and _torsion_mean_near_zero(values[np.isfinite(values)]) else 0.0
    if circular:
        values = (values - period_start) % 360.0 + period_start
        average = (average - period_start) % 360.0 + period_start
    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 3), sharey=True,
                                 gridspec_kw={"width_ratios": [3.5, 1]}, layout="constrained")
    else:
        fig = axes[0].figure
    period = 360.0 if circular else None
    plot_trace(axes[0], time_ps, values, max_points=max_points, period=period, period_start=period_start,
               color=color, linewidth=0.8, alpha=raw_alpha, zorder=1)
    plot_trace(axes[0], average_time, average, max_points=max_points, period=period, period_start=period_start,
               color=color, linewidth=2, alpha=0.8, zorder=2, label=label)
    axes[0].set(xlabel="Time (ps)", ylabel=ylabel)
    if xlimits is not None:
        axes[0].set_xlim(xlimits)
    elif len(time_ps) > 1:
        axes[0].set_xlim(time_ps[0], time_ps[-1])
    finite = values[np.isfinite(values)]
    if len(finite) or np.ndim(histogram_bins) == 1:
        counts, edges = np.histogram(finite, bins=histogram_bins)
        axes[1].stairs(counts, edges, orientation="horizontal", fill=True,
                       color=color, alpha=0.45 if label else 0.8)
    else:
        axes[1].text(0.5, 0.5, "No defined values", ha="center", va="center",
                     transform=axes[1].transAxes, rotation=90)
    axes[1].set_xlabel("structures")
    if circular:
        axes[0].set(ylim=(period_start, period_start + 360),
                    yticks=period_start + np.arange(0, 361, 60))
    return fig


def plot_torsion_trajectories(time_ps, traces, *, xlimits=None, average_fraction=0.01,
                              raw_alpha=0.24, max_points=None):
    """Overlay one or two atom-selected torsion traces in input order."""
    import numpy as np

    colors = ("#a70b00", "#004992")
    if not 1 <= len(traces) <= len(TORSION_TRACE_LABELS):
        raise ValueError("Provide one or two torsion traces.")
    angles = [_vector(values, "torsion") for values in traces.values()]
    finite = [values[np.isfinite(values)] for values in angles]
    period_start = -180.0 if any(_torsion_mean_near_zero(values) for values in finite) else 0.0
    pooled = (np.concatenate(finite) - period_start) % 360.0 + period_start
    bins = np.histogram_bin_edges(pooled, bins="rice")

    axes = None
    for quartet, values, color in zip(traces, angles, colors):
        fig = plot_reference_cv(
            time_ps, values, ylabel="Torsion (°)", color=color, circular=True,
            label=torsion_trace_label(quartet),
            axes=axes, xlimits=xlimits, period_start=period_start, histogram_bins=bins,
            left_aligned=True, average_fraction=average_fraction, raw_alpha=raw_alpha,
            max_points=max_points)
        axes = fig.axes
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=len(angles), frameon=False)
    if not pooled.size:
        axes[1].text(0.5, 0.5, "No defined values", ha="center", va="center",
                     transform=axes[1].transAxes, rotation=90)
    return fig


def add_trajectory_averages(plot, time_ps, *, average_window=None,
                            average_fraction=0.01, raw_alpha=0.24, max_points=None,
                            period_start=None):
    """Overlay linear or circular means on a matmalib trajectory plot."""
    from matplotlib.ticker import MaxNLocator

    time_ps = _vector(time_ps, "time_ps")
    trajectory, histogram = plot.ax
    if plot.config.xrange is None:
        trajectory.set_xlim(time_ps[0], time_ps[-1])
    xlimits = trajectory.get_xlim()
    raw_lines = list(trajectory.lines)
    circular = period_start is not None
    period = 360.0 if circular else None
    for line in raw_lines:
        values, label = line.get_ydata(), line.get_label()
        mean_time, mean = moving_trajectory_average(
            time_ps, values, average_window, average_fraction=average_fraction,
            left_aligned=True, xlimits=xlimits, circular=circular)
        if circular:
            mean = (mean - period_start) % period + period_start
        if circular or max_points is not None:
            line.set_data(*reduced_trace(time_ps, values, max_points=max_points,
                                         period=period, period_start=period_start))
        line.set(alpha=raw_alpha, label="_nolegend_")
        plot_trace(trajectory, mean_time, mean, max_points=max_points, period=period,
                   period_start=period_start, color=line.get_color(),
                   label=label, linewidth=2, alpha=0.8, zorder=3)

    trajectory.set_xlabel("Time (ps)")
    trajectory.legend(loc="upper left", bbox_to_anchor=(0, 1.18), ncols=len(raw_lines), frameon=False)
    histogram.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    plot.fig.tight_layout()
    return plot.fig


add_distance_averages = add_trajectory_averages


def read_md_log(path):
    """Read named columns from a matmalib MD, pressure, or extended-energy log."""
    import numpy as np

    with Path(path).open() as stream:
        header = next(line.split()[1:] for line in stream if line.split()[:2] == ["#", "Step"])
    rows = np.loadtxt(path, comments="#", ndmin=2)
    if rows.shape[1] != len(header):
        raise ValueError(f"Unexpected log format: {path}")
    return {key: rows[:, i] for i, key in enumerate(header)}


def plot_production_diagnostics(log, *, ensemble, temperature_K, pressure=None,
                                target_pressure_bar=None, extended_energy=None,
                                pressure_label="Instantaneous pressure"):
    """Draw production traces, adding a full-width pressure panel only for NPT."""
    import numpy as np
    import matplotlib.pyplot as plt

    time_ps = log["Time_fs"] / 1000
    is_npt = ensemble.upper() == "NPT"
    fig = plt.figure(figsize=(11, 13 if is_npt else 10), layout="constrained")
    grid = fig.add_gridspec(4 if is_npt else 3, 2)
    axes = np.empty((3, 2), dtype=object)
    for row in range(3):
        for column in range(2):
            axes[row, column] = fig.add_subplot(
                grid[row, column], sharex=axes[0, 0] if row or column else None)
    energy_ax = axes[0, 0]
    energy = extended_energy if extended_energy is not None else log
    energy_time_ps = energy["Time_fs"] / 1000
    potential, kinetic = energy["Epot_eV"], energy["Ekin_eV"]
    reference = potential[0]
    # Only shift potential and total by the same zero. All displayed
    # components then still sum to the displayed total at every frame.
    energy_ax.plot(energy_time_ps, potential - reference, label="Potential")
    energy_ax.plot(energy_time_ps, kinetic, label="Kinetic", alpha=0.8)
    has_extended = (extended_energy is not None
                    and np.isfinite(energy["Etotal_eV"]).any())
    if has_extended or ensemble.upper() == "NVE":
        if ensemble.upper() != "NVE":
            energy_ax.plot(energy_time_ps, energy["Ethermostat_eV"], label="Thermostat", alpha=0.8)
        if is_npt:
            energy_ax.plot(energy_time_ps, energy["Ebarostat_eV"], label="Barostat (incl. pV)", alpha=0.8)
        total = energy["Etotal_eV"] if has_extended else potential + kinetic
        energy_ax.plot(energy_time_ps, total - reference,
                       label="Total (extended)" if ensemble.upper() != "NVE" else "Total",
                       color="black", lw=1.5)
        energy_ax.set_title("Total = potential + kinetic" +
                            ("\n+ thermostat + barostat" if is_npt else
                             " + thermostat" if ensemble.upper() != "NVE" else ""),
                            fontsize=10, wrap=True)
    else:
        energy_ax.plot(energy_time_ps, potential + kinetic - reference,
                       label="Mechanical (potential + kinetic)", color="black", lw=1.5)
        energy_ax.set_title("Extended total unavailable\nBath energies " +
                            ("not recorded" if extended_energy is None else "not defined"),
                            fontsize=10, wrap=True)
    energy_ax.set_ylabel("Energy (eV)\nPotential zeroed at first frame")
    energy_ax.legend(fontsize=8, ncol=2)
    axes[0, 1].plot(time_ps, log["T_K"])
    axes[0, 1].axhline(temperature_K, color="black", ls="--", lw=1)
    axes[0, 1].set_ylabel("Temperature (K)")
    axes[1, 0].plot(time_ps, log["Fmax_eV_A"])
    axes[1, 0].set_ylabel("Maximum force norm (eV/Å)")
    if np.isfinite(log["Fstd_eV_A"]).any():
        axes[1, 1].plot(time_ps, log["Fstd_eV_A"])
    else:
        axes[1, 1].text(0.5, 0.5, "Single model: no ensemble spread", transform=axes[1, 1].transAxes, ha="center")
    axes[1, 1].set_ylabel("Maximum force-component std (eV/Å)")
    axes[2, 0].plot(time_ps, log["Volume_A3"])
    axes[2, 0].set_ylabel("Cell volume (Å³)")
    if "Estd_eV" in log and np.isfinite(log["Estd_eV"]).any():
        axes[2, 1].plot(time_ps, log["Estd_eV"])
    else:
        axes[2, 1].text(0.5, 0.5, "No ensemble energy spread", transform=axes[2, 1].transAxes, ha="center")
    axes[2, 1].set_ylabel("Ensemble energy std (eV)")
    fig.suptitle(f"Production diagnostics — {ensemble}")
    all_axes = list(axes.flat)
    if is_npt:
        pressure_ax = fig.add_subplot(grid[3, :], sharex=axes[0, 0])
        all_axes.append(pressure_ax)
        pressure_ax.set_ylabel("Pressure (bar)")
        if pressure is None or not np.isfinite(pressure["Pressure_bar"]).any():
            pressure_ax.text(0.5, 0.5, "Pressure was not recorded for this run.",
                             transform=pressure_ax.transAxes, ha="center", va="center")
        else:
            pressure_ax.plot(pressure["Time_fs"] / 1000, pressure["Pressure_bar"],
                             label=pressure_label, alpha=0.8)
            if target_pressure_bar is not None:
                pressure_ax.axhline(target_pressure_bar, color="black", ls="--", lw=1,
                                   label=f"Target ({target_pressure_bar:g} bar)")
            pressure_ax.legend()
    for ax in all_axes:
        ax.set_xlabel("Production time (ps)")
        ax.grid(alpha=0.2)
    return fig


# Periodic geometry and solute selection


def first_frame_connectivity(frame):
    """Infer periodic covalent bonds, attaching each hydrogen to its nearest heavy atom."""
    from ase.neighborlist import natural_cutoffs, neighbor_list
    import networkx as nx
    import numpy as np

    graph = nx.Graph()
    graph.add_nodes_from(range(len(frame)))
    first, second, distances = neighbor_list(
        "ijd", frame, natural_cutoffs(frame, mult=1.15), self_interaction=False)
    hydrogen_neighbors = {}
    for i, j, distance in zip(first, second, distances):
        i, j = int(i), int(j)
        if i == j or frame.numbers[i] == frame.numbers[j] == 1:
            continue
        if distance <= 0:
            raise ValueError("Overlapping atoms prevent ring detection.")
        if frame.numbers[i] == 1 or frame.numbers[j] == 1:
            hydrogen, heavy = (i, j) if frame.numbers[i] == 1 else (j, i)
            candidate = (float(distance), heavy)
            if candidate < hydrogen_neighbors.get(hydrogen, (np.inf, -1)):
                hydrogen_neighbors[hydrogen] = candidate
        else:
            graph.add_edge(i, j)
    graph.add_edges_from((hydrogen, heavy) for hydrogen, (_, heavy) in hydrogen_neighbors.items())
    return graph


def detect_first_frame_glycan(frame, project=None):
    """Return the reference Glycan and the detector used to orient its rings."""
    from matmalib import Glycan
    from matmalib._mlmd_io import as_state

    graph = first_frame_connectivity(frame)
    state = as_state(frame)
    try:
        return Glycan.from_state(state, graph=graph), "installed Glycan"
    except ValueError as exc:
        if "Ambiguous anomeric carbon" not in str(exc):
            raise
        # Older releases do not recognize halides as anomeric substituents.
        # Group them with sulfur for the connectivity test only, then build
        # the Glycan with the original element identities and coordinates.
        from matmalib._carbohydrates import sugar_rings

        elements = ["S" if a.type in {"F", "Cl", "Br", "I"} else a.type for a in state.atoms]
        rings = sugar_rings(graph, elements)
        return Glycan.from_state(state, rings=rings, graph=graph), "Glycan with halide detection"


def playback_selection(glycan_reference, atom_count, atoms_1based=None):
    """Return zero-based frame indices and bond neighbors local to the playback selection."""
    import numpy as np

    if atoms_1based is None:
        members = {i for monomer in glycan_reference.monomers for i in monomer.atom_indices}
        indices = np.asarray(sorted(members), dtype=int)
    else:
        requested = np.asarray(atoms_1based)
        if requested.ndim != 1 or requested.dtype.kind not in "iu":
            raise ValueError("VIEW_ATOMS_1BASED must contain one-based integer atom indices.")
        indices = requested.astype(int) - 1
    if (not len(indices) or len(set(indices)) != len(indices)
            or indices.min() < 0 or indices.max() >= atom_count):
        raise ValueError("VIEW_ATOMS_1BASED must contain distinct valid atoms, or be None.")
    lookup = {int(original): local for local, original in enumerate(indices)}
    neighbors = {i: [] for i in range(len(indices))}
    for i, j in glycan_reference.graph.edges:
        if i in lookup and j in lookup:
            neighbors[lookup[i]].append(lookup[j])
            neighbors[lookup[j]].append(lookup[i])
    return indices, neighbors


def playback_bonds(view_neighbors):
    """Yield parent-child bonds in reconstruction order for each selected component."""
    seen = set()
    for root in range(len(view_neighbors)):
        if root in seen:
            continue
        seen.add(root)
        queue = [root]
        for i in queue:
            for j in view_neighbors[i]:
                if j not in seen:
                    yield i, j
                    seen.add(j)
                    queue.append(j)


def whole_view(frame, view_atom_indices, view_neighbors):
    """Rebuild selected bonds across cell faces and center the coordinates for playback."""
    from ase.geometry import find_mic

    raw = frame.positions[view_atom_indices]
    xyz = raw.copy()
    for i, j in playback_bonds(view_neighbors):
        delta, _ = find_mic(raw[j] - raw[i], frame.cell, frame.pbc)
        xyz[j] = xyz[i] + delta
    return xyz - xyz.mean(axis=0)


def whole_ring(frame, indices):
    """Return an unwrapped ring, checking minimum-image bond lengths and ring closure."""
    from ase.geometry import find_mic
    import numpy as np

    raw = frame.positions[list(indices)]
    whole = np.empty_like(raw)
    whole[0] = raw[0]
    for k in range(1, len(indices)):
        delta, distance = find_mic(raw[k] - raw[k - 1], frame.cell, frame.pbc)
        if not 0.8 < distance < 2.0:
            raise ValueError(f"Broken/invalid ring edge at step {frame.info.get('step')}: {distance:.3f} Å")
        whole[k] = whole[k - 1] + delta
    closing, distance = find_mic(raw[0] - raw[-1], frame.cell, frame.pbc)
    if not 0.8 < distance < 2.0 or not np.allclose(whole[-1] + closing, whole[0], atol=1e-5):
        raise ValueError(f"Ring does not close at step {frame.info.get('step')}; inspect topology/PBC.")
    return whole


def select_distance_pairs(primary, secondary, atom_count):
    """Validate the ordered, one-based pairs displayed in the distance plot."""
    pairs = [tuple(primary)]
    if secondary is not None:
        pairs.append(tuple(secondary))
    for pair in pairs:
        if (len(pair) != 2 or pair[0] == pair[1]
                or any(isinstance(i, bool) or not isinstance(i, Integral)
                       or not 1 <= i <= atom_count for i in pair)):
            raise ValueError(f"Distance trace {pair} needs two distinct valid one-based atom indices.")
    if len({frozenset(pair) for pair in pairs}) != len(pairs):
        raise ValueError("Choose different atom pairs for the two distance traces.")
    return pairs


def _validate_torsion_atoms(atom_indices_1based, atom_count):
    if (len(atom_indices_1based) != 4 or len(set(atom_indices_1based)) != 4
            or any(isinstance(i, bool) or not isinstance(i, Integral) or not 1 <= i <= atom_count
                   for i in atom_indices_1based)):
        raise ValueError("The dihedral needs four distinct valid one-based atom indices.")


def select_torsion_quartets(primary, protecting_group, atom_count):
    """Return the enabled, ordered one-based torsions for analysis."""
    if primary is None:
        return []
    quartets = [tuple(primary)]
    if protecting_group is not None:
        quartets.append(tuple(protecting_group))
    for quartet in quartets:
        _validate_torsion_atoms(quartet, atom_count)
    if len(quartets) == 2 and quartets[0] in (quartets[1], quartets[1][::-1]):
        raise ValueError("Choose different quartets for the two torsion traces.")
    return quartets


def frame_torsion_degrees(frame, atom_indices_1based):
    """Compute the [0, 360) torsion of four one-based atoms using minimum-image bonds."""
    from ase.geometry import find_mic
    from matmalib._geometry import dihedral as signed_dihedral
    import numpy as np

    _validate_torsion_atoms(atom_indices_1based, len(frame))
    xyz = frame.positions[np.asarray(atom_indices_1based, dtype=int) - 1]
    bonds, _ = find_mic(np.diff(xyz, axis=0), frame.cell, frame.pbc)
    whole = np.vstack((np.zeros(3), np.cumsum(bonds, axis=0)))
    angle = float(signed_dihedral(whole)) % 360.0
    return 0.0 if np.isclose(angle, 360.0, atol=1e-10, rtol=0) else angle


def save_distance_trajectory(path, times_fs, traces):
    """Save times in ps and pair distances in Å, preserving the primary distance column."""
    import numpy as np

    columns = ["time_ps", "distance_angstrom"]
    columns.extend(f"distance_{a}_{b}_angstrom" for a, b in list(traces)[1:])
    np.savetxt(path, np.column_stack((np.asarray(times_fs) / 1000, *traces.values())),
               delimiter=",", header=",".join(columns), comments="")


def save_torsion_trajectories(path, times_fs, traces):
    """Save all angles in degrees, retaining the original primary dihedral column."""
    import numpy as np

    columns = ["time_ps", "dihedral_deg"]
    for quartet in list(traces)[1:]:
        columns.append("dihedral_" + "_".join(map(str, quartet)) + "_deg")
    np.savetxt(path, np.column_stack((np.asarray(times_fs) / 1000, *traces.values())),
               delimiter=",", header=",".join(columns), comments="")


def summarize_torsions(traces):
    """Record each plotted quartet while retaining the primary summary fields."""
    import numpy as np


    series = []
    for quartet, angles in traces.items():
        angles = np.asarray(angles, dtype=float)
        radians = np.deg2rad(angles[np.isfinite(angles)])
        mean = None
        if radians.size:
            sine, cosine = np.mean(np.sin(radians)), np.mean(np.cos(radians))
            if np.hypot(sine, cosine) >= 1e-12:
                mean = float(np.degrees(np.arctan2(sine, cosine)) % 360)
                if np.isclose(mean, 360.0, atol=1e-10, rtol=0):
                    mean = 0.0
        series.append(dict(label=torsion_trace_label(quartet), atoms_one_based=list(quartet),
                           circular_mean_deg=mean))
    first = series[0]
    return dict(atoms_one_based=first["atoms_one_based"], convention="0–360 degrees",
                circular_mean_deg=first["circular_mean_deg"], frames=len(next(iter(traces.values()))),
                traces=series)


# Browser playback and export


def playback_export_controls(movie_html):
    """Attach format and resolution controls to an existing py3Dmol playback."""
    match = re.search(r'id="3dmolviewer_(\d+)"', movie_html)
    if match is None:
        raise ValueError("The playback HTML must contain a py3Dmol viewer.")
    return _PLAYBACK_CONTROLS.replace("VIEWER_ID", match.group(1)).replace("CONTROL_ID", uuid4().hex)


playback_gif_controls = playback_export_controls


def write_solute_playback(directory, symbols, times_fs, coordinates):
    """Write centered XYZ frames and times; return the HTML playback when py3Dmol is installed."""
    import numpy as np

    directory = Path(directory)
    times_ps = np.asarray(times_fs, dtype=float) / 1000
    with StringIO() as stream:
        for time, xyz in zip(times_ps, coordinates, strict=True):
            stream.write(f"{len(symbols)}\nproduction_time_ps={time:.8f}\n")
            for symbol, (x, y, z) in zip(symbols, xyz, strict=True):
                stream.write(f"{symbol} {x:.8f} {y:.8f} {z:.8f}\n")
        movie_text = stream.getvalue()
    (directory / "solute_preview.xyz").write_text(movie_text)
    np.savetxt(directory / "solute_preview_times_ps.csv", times_ps, delimiter=",",
               header="time_ps", comments="")
    try:
        import py3Dmol
    except ImportError:
        return None

    viewer = py3Dmol.view(width=800, height=450)
    viewer.addModelsAsFrames(movie_text, "xyz")
    viewer.setStyle({"stick": {"radius": 0.12}, "sphere": {"scale": 0.25}})
    viewer.setBackgroundColor("white")
    viewer.zoomTo()
    viewer.animate({"loop": "forward", "interval": 100})
    html = viewer.write_html()
    html += playback_export_controls(html)
    (directory / "solute_trajectory.html").write_text(html)
    return html


_PLAYBACK_CONTROLS = r"""<div id="playback_export_CONTROL_ID">
  <label>Format <select aria-label="Playback format">
    <option value="gif">GIF</option>
    <option value="mp4">MP4</option>
    <option value="webm">WebM</option>
  </select></label>
  <label>Width <input aria-label="Export width in pixels" type="number" min="2" step="1"
    value="800" list="widths_CONTROL_ID" style="width:6em"></label>
  <datalist id="widths_CONTROL_ID">
    <option value="800"></option><option value="1280"></option>
    <option value="1920"></option><option value="3840"></option>
  </datalist>
  × <output aria-label="Export height in pixels"></output> px
  <button type="button" disabled>Save from this view</button>
  <span role="status" aria-live="polite"></span>
  <a hidden download>Download again</a>
  <small data-renderer></small>
</div>
<script>
(() => {
  const controls = document.getElementById("playback_export_CONTROL_ID");
  const format = controls.querySelector("select");
  const width = controls.querySelector("input");
  const height = controls.querySelector("output");
  const button = controls.querySelector("button");
  const status = controls.querySelector("[role=status]");
  const download = controls.querySelector("a");

  async function playbackVideoConfig(format, width, height) {
    if (typeof VideoEncoder === "undefined" || typeof VideoFrame === "undefined" ||
        !Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1) {
      return null;
    }
    const pixels = width * height;
    // VP9 profile 0, eight-bit color. Select a level that fits the capture size.
    const vp9Level = pixels <= 983040 ? "31" : pixels <= 2228224 ? "41" : pixels <= 8912896 ? "51" : "62";
    const vp9 = `vp09.00.${vp9Level}.08`;
    const codecs = [];
    if (format === "mp4") {
      if (width % 2 === 0 && height % 2 === 0) {
        const blocks = Math.ceil(width / 16) * Math.ceil(height / 16);
        const avcLevel = blocks <= 3600 ? "1f" : blocks <= 8192 ? "28" : blocks <= 36864 ? "33" : "3e";
        codecs.push(`avc1.4200${avcLevel}`);
      }
      // Chromium builds without an H.264 encoder can still write VP9 in MP4.
      codecs.push(vp9);
    } else if (format === "webm") {
      codecs.push(vp9, "vp8");
    }
    for (const hardwareAcceleration of ["prefer-hardware", "no-preference"]) {
      for (const codec of codecs) {
        const config = {
          codec, width, height, framerate: 10, hardwareAcceleration,
          bitrate: Math.max(400000, Math.min(12000000, 4 * pixels)),
          latencyMode: "quality"
        };
        if (codec.startsWith("avc1")) config.avc = { format: "avc" };
        try {
          if ((await VideoEncoder.isConfigSupported(config)).supported) return config;
        } catch {
          // Some encoders throw on an unsupported profile instead of returning false.
        }
      }
    }
    return null;
  }

  async function createPlaybackVideo(format, config) {
    const { BufferTarget, Mp4OutputFormat, WebMOutputFormat, Output, VideoSample, VideoSampleSource } =
      await import("https://cdn.jsdelivr.net/npm/mediabunny@1.41.0/dist/bundles/mediabunny.mjs");
    const target = new BufferTarget();
    const output = new Output({
      format: format === "mp4" ? new Mp4OutputFormat({ fastStart: false }) : new WebMOutputFormat(),
      target
    });
    const codec = config.codec.startsWith("avc1") ? "avc" : config.codec.startsWith("vp09") ? "vp9" : "vp8";
    const source = new VideoSampleSource({
      codec, fullCodecString: config.codec, bitrate: config.bitrate, latencyMode: config.latencyMode,
      hardwareAcceleration: config.hardwareAcceleration
    });
    output.addVideoTrack(source, { frameRate: config.framerate });
    await output.start();
    return {
      async addFrame(canvas, index) {
        // Explicit simulation-playback time keeps slow renders from dropping or stretching frames.
        const sample = new VideoSample(canvas, { timestamp: index / config.framerate, duration: 1 / config.framerate });
        try {
          await source.add(sample);
        } finally {
          sample.close();
        }
      },
      async finish() {
        await output.finalize();
        return new Blob([target.buffer], { type: format === "mp4" ? "video/mp4" : "video/webm" });
      },
      async close() {
        if (output.state === "started") await output.cancel();
      }
    };
  }

  async function createGifExport() {
    const { GIFEncoder, quantize, applyPalette } = await import(
      "https://cdn.jsdelivr.net/npm/gifenc@1.0.3/dist/gifenc.esm.js"
    );
    const gif = GIFEncoder({ auto: false });
    const parts = [];
    gif.writeHeader();
    return {
      addFrame(canvas, frame) {
        const pixels = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
        const palette = quantize(pixels, 256);
        gif.writeFrame(applyPalette(pixels, palette), canvas.width, canvas.height, {
          first: frame === 0, palette, delay: 100, repeat: 0
        });
        if ((frame + 1) % 64 === 0) {
          parts.push(new Blob([gif.bytesView()]));
          gif.reset();
        }
      },
      finish() {
        gif.finish();
        parts.push(new Blob([gif.bytesView()]));
        return new Blob(parts, { type: "image/gif" });
      }
    };
  }

  const openInBrowser = "Open solute_trajectory.html in your browser to export.";
  if (typeof $3Dmolpromise === "undefined") {
    status.textContent = openInBrowser;
    return;
  }

  $3Dmolpromise.then(() => {
    if (typeof viewer_VIEWER_ID === "undefined" || !viewer_VIEWER_ID) {
      status.textContent = openInBrowser;
      return;
    }
    const viewer = viewer_VIEWER_ID;
    const viewWidth = viewer.getWidth();
    const viewHeight = viewer.getHeight();
    const preset = new URLSearchParams(location.hash.slice(1));
    if (["gif", "mp4", "webm"].includes(preset.get("format"))) format.value = preset.get("format");
    width.value = preset.get("width") || viewWidth;
    let exporting = false;
    let cancelled = false;

    // 3Dmol normally shares an offscreen drawing buffer between visible viewers.
    // A one-cell grid uses the actual WebGL canvas supplied below instead.
    let captureViewer;
    const gpuHelp = "Open solute_trajectory.html in a browser with GPU acceleration enabled.";
    function prepareCapture(requireGPU) {
      if (!captureViewer) {
        const canvas = document.createElement("canvas");
        const attrs = {
          powerPreference: "high-performance", alpha: false, antialias: true,
          premultipliedAlpha: false, preserveDrawingBuffer: true,
          failIfMajorPerformanceCaveat: requireGPU
        };
        const context = canvas.getContext("webgl2", attrs);
        if (!context) throw new Error("This window cannot open a GPU WebGL 2 context. " + gpuHelp);
        const host = document.createElement("div");
        host.setAttribute("aria-hidden", "true");
        host.style.cssText = "position:fixed;left:-10000px;top:0;width:2px;height:2px;visibility:hidden;pointer-events:none";
        controls.append(host);
        captureViewer = $3Dmol.createViewer(host, {
          canvas, rows: 1, cols: 1, row: 0, col: 0, nomouse: true,
          backgroundColor: "white", backgroundAlpha: 1, upscale: false
        });
      }
      const context = captureViewer.getRenderer().getContext();
      if (context.isContextLost()) throw new Error("The export WebGL context was lost. Reopen the saved viewer to reconnect to the GPU.");
      const info = context.getExtension("WEBGL_debug_renderer_info");
      const device = context.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : context.RENDERER);
      controls.querySelector("[data-renderer]").textContent = "WebGL renderer: " + device;
      if (requireGPU && /swiftshader|llvmpipe|softpipe|software rasterizer|software renderer|microsoft basic render/i.test(device)) {
        throw new Error("This window is using software rendering. " + gpuHelp);
      }
      return captureViewer;
    }

    function updateDimensions() {
      const pixels = width.valueAsNumber;
      const unit = format.value === "gif" ? 1 : 2;
      const rows = Math.max(unit, Math.round(pixels * viewHeight / viewWidth / unit) * unit);
      const valid = width.validity.valid && Number.isSafeInteger(pixels) && Number.isSafeInteger(rows);
      height.value = valid ? String(rows) : "—";
      button.disabled = !valid;
      button.textContent = "Save " + format.selectedOptions[0].text + " from this view";
      status.textContent = valid ? "" : "Enter a whole pixel width that fits this browser.";
    }
    format.onchange = width.oninput = updateDimensions;
    updateDimensions();

    button.onclick = async () => {
      if (exporting) {
        cancelled = true;
        status.textContent = "Cancelling export…";
        return;
      }
      const kind = format.value;
      const label = format.selectedOptions[0].text;
      const columns = width.valueAsNumber;
      const rows = Number(height.value);
      const camera = viewer.getView().slice();
      let capture;
      let encoder;
      exporting = true;
      cancelled = false;
      format.disabled = width.disabled = true;
      button.textContent = "Cancel export";
      status.textContent = "Preparing " + label + "…";
      viewer.pauseAnimate();

      try {
        capture = prepareCapture(kind !== "gif");
        const source = capture.getCanvas();
        const context = capture.getRenderer().getContext();
        const viewport = context.getParameter(context.MAX_VIEWPORT_DIMS);
        const maxSide = Math.min(context.getParameter(context.MAX_RENDERBUFFER_SIZE), context.getParameter(context.MAX_TEXTURE_SIZE));
        if (columns > Math.min(viewport[0], maxSide) || rows > Math.min(viewport[1], maxSide)) {
          throw new Error("The requested size exceeds this renderer’s limit of " +
            Math.min(viewport[0], maxSide) + " × " + Math.min(viewport[1], maxSide) + " px.");
        }
        const slab = viewer.getSlab();
        capture.setSlab(slab.near, slab.far);
        capture.setInternalState(viewer.getInternalState());
        capture.setView(camera);
        let gifCanvas, gifContext;
        if (kind === "gif") {
          gifCanvas = document.createElement("canvas");
          gifCanvas.width = columns;
          gifCanvas.height = rows;
          gifContext = gifCanvas.getContext("2d", { willReadFrequently: true });
          encoder = await createGifExport();
        } else {
          const config = await playbackVideoConfig(kind, columns, rows);
          if (!config) throw new Error("This browser cannot encode " + label + " at this size. Try a smaller width or open the saved viewer in another browser.");
          encoder = await createPlaybackVideo(kind, config);
        }
        const count = capture.getNumFrames();
        let lastUpdate = -Infinity;
        for (let frame = 0; frame < count && !cancelled; frame++) {
          if (source.width !== columns || source.height !== rows) {
            // Canvas truncates fractional pixels on HiDPI screens.
            const ratio = window.devicePixelRatio || 1;
            capture.setWidth((columns + 0.01) / ratio);
            capture.setHeight((rows + 0.01) / ratio);
          }
          await capture.setFrame(frame);
          capture.render();
          if (context.isContextLost()) throw new Error("The GPU lost the WebGL context during export. Reopen the saved viewer and retry.");
          if (source.width !== columns || source.height !== rows ||
              context.drawingBufferWidth !== columns || context.drawingBufferHeight !== rows) {
            throw new Error("Requested " + columns + " × " + rows + " px, but WebGL allocated " +
              context.drawingBufferWidth + " × " + context.drawingBufferHeight + " px.");
          }
          if (gifContext) gifContext.drawImage(source, 0, 0);
          await encoder.addFrame(gifCanvas || source, frame);
          if (performance.now() - lastUpdate > 100) {
            status.textContent = "Exporting " + label + " frame " + (frame + 1) + " of " + count + "…";
            lastUpdate = performance.now();
            await new Promise(resolve => setTimeout(resolve, 0));
          }
        }
        if (cancelled) {
          status.textContent = "Export cancelled.";
        } else {
          button.disabled = true;
          status.textContent = "Finishing " + label + "…";
          const blob = await encoder.finish();
          const url = URL.createObjectURL(blob);
          if (download.href) URL.revokeObjectURL(download.href);
          download.href = url;
          download.download = "solute_playback_current_view." + kind;
          download.hidden = false;
          download.textContent = "Download " + label + " again";
          download.click();
          status.textContent = "Download requested. Check Downloads for " + download.download + ".";
        }
      } catch (error) {
        status.textContent = label + " export failed. " + error.message;
      } finally {
        try {
          await encoder?.close?.();
        } finally {
          try {
            if (capture) {
              capture.removeAllModels();
              capture.setWidth(2);
              capture.setHeight(2);
            }
          } finally {
            viewer.resumeAnimate();
            exporting = false;
            width.disabled = format.disabled = button.disabled = false;
            button.textContent = "Save " + label + " from this view";
          }
        }
      }
    };
  }).catch(error => { status.textContent = openInBrowser + " " + error.message; });
})();
</script>
"""


# Trajectory cache, block readers and saved trace selection


_CACHE_VERSION = 1
_ASE_SCHEMA = "species:S:1:pos:R:3:masses:R:1:momenta:R:3"
_FRAME_CHUNK = 512
_ATOM_CHUNK = 16


def _trajectory_signature(path):
    stat = path.stat()
    return json.dumps([str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns])


def _cache_is_current(cache, signature):
    import h5py

    if not cache.is_file():
        return False
    try:
        with h5py.File(cache, "r") as handle:
            return handle.attrs.get("version") == _CACHE_VERSION and handle.attrs.get("signature") == signature
    except OSError:
        # A missing or unreadable sidecar cannot provide coordinates. The source
        # remains authoritative and ensure_trajectory_cache can build a new copy.
        return False


def _ase_layout(stream, count, atom_indices=None):
    """Decode the fixed-width rows written by ASE for the production schema."""
    import numpy as np

    # ASE formats one 2-byte symbol and seven 16-byte floats, separated by spaces.
    width = 122
    # For simple traces the requested atoms typically precede all the solvent.
    nrows = count if atom_indices is None else int(atom_indices[-1]) + 1
    body = stream.read(nrows * width)
    if len(body) != nrows * width or body.count(b"\n") != nrows:
        return None
    rows = np.frombuffer(body, dtype="u1").reshape(nrows, width)
    if not (np.all(rows[:, -1] == 10) and np.all(rows[:, 2] == ord(" "))):
        return None
    separators = rows[:, [19, 36, 53]]
    if not np.all(separators == ord(" ")):
        # A saved production file has a quote in a separator byte. Accept it
        # only between intact ASE fields, never by stripping a numeric token.
        quoted = separators == ord('"')
        if not np.all((separators == ord(" ")) | quoted):
            return None
        affected = np.flatnonzero(quoted.any(axis=1))
        if not np.all(rows[affected][:, [70, 87, 104]] == ord(" ")):
            return None
        values = np.ndarray((nrows, 7), dtype="S16", buffer=body, offset=3, strides=(width, 17))
        try:
            values[affected].astype(np.float64)
        except ValueError:
            return None
        row, column = np.argwhere(quoted)[0]
        offset = stream.tell() - len(body) + int(row) * width + (19, 36, 53)[column]
        warnings.warn(f"Read fixed-width coordinates across a quoted separator at byte {offset} "
                      f"(atom {row + 1}).", RuntimeWarning, stacklevel=2)
    symbols = np.ndarray(nrows, dtype="S2", buffer=body, strides=(width,))
    fields = np.ndarray((nrows, 3), dtype="S16", buffer=body, offset=3, strides=(width, 17))
    if atom_indices is not None:
        if nrows < count:
            stream.seek((count - nrows) * width - 1, os.SEEK_CUR)
            if stream.read(1) != b"\n":
                return None
            # A variable-width tail can also end at a newline in the next
            # frame. Verify the predicted boundary before accepting this layout.
            next_frame = stream.tell()
            next_count = stream.readline()
            stream.seek(next_frame)
            if next_count and next_count.strip() != str(count).encode():
                return None
        symbols, fields = symbols[atom_indices], fields[atom_indices]
    try:
        return fields.astype(np.float64), symbols.tobytes()
    except ValueError:
        return None


def _frames(stream, atom_indices=None):
    from ase import io as ase_io
    from ase.data import atomic_numbers
    from ase.io.extxyz import key_val_str_to_dict
    import io
    import numpy as np

    numbers = None
    known_symbols = None
    atom_count = None
    last_time = -np.inf
    for line in stream:
        if not line.strip():
            continue
        count = int(line)
        if count <= 0 or (atom_count is not None and count != atom_count):
            raise ValueError("Invalid or changing trajectory atom count.")
        if atom_count is None and atom_indices is not None and atom_indices[-1] >= count:
            raise ValueError("Selected atom is outside the trajectory.")
        atom_count = count
        comment = stream.readline()
        fields = key_val_str_to_dict(comment.decode())
        if "time_fs" not in fields:
            raise ValueError("Expected recorded time_fs in the trajectory.")
        time_fs = float(fields["time_fs"])
        if not np.isfinite(time_fs) or time_fs <= last_time:
            raise ValueError("Recorded trajectory times must be finite and strictly increasing.")
        last_time = time_fs
        body_start = stream.tell()
        fast = _ase_layout(stream, count, atom_indices) if fields.get("Properties") == _ASE_SCHEMA else None
        if fast is not None:
            xyz, symbols = fast
            if symbols != known_symbols:
                row_numbers = np.array([atomic_numbers[s.decode().strip().capitalize()]
                                        for s in np.frombuffer(symbols, dtype="S2")], dtype=int)
                if numbers is not None and not np.array_equal(numbers, row_numbers):
                    raise ValueError("Atom identities changed in the trajectory.")
                numbers, known_symbols = row_numbers, symbols
            cell = np.asarray(fields.get("Lattice", np.zeros((3, 3)))).T
            pbc = np.broadcast_to(fields.get("pbc", "Lattice" in fields), (3,))
        else:
            # Other property orders, widths and valid extended XYZ formats use
            # ASE's parser, which resolves positions and species from Properties.
            stream.seek(body_start)
            rows = [stream.readline() for _ in range(count)]
            if not rows[-1].strip():
                raise ValueError("Incomplete trajectory atom block.")
            frame = ase_io.read(io.StringIO((line + comment + b"".join(rows)).decode()),
                                format="extxyz", index=0)
            if atom_indices is not None:
                frame = frame[atom_indices]
            if numbers is not None and not np.array_equal(numbers, frame.numbers):
                raise ValueError("Atom identities changed in the trajectory.")
            numbers = frame.numbers
            xyz, cell, pbc = frame.positions, frame.cell.array, frame.pbc
        if not np.isfinite(xyz).all() or not np.isfinite(cell).all():
            raise ValueError("Nonfinite coordinates or cell in the trajectory.")
        yield xyz, cell, pbc, time_fs, numbers


def iter_xyz_blocks(path, atom_indices, *, start_ps, stride):
    """Stream selected atoms for distance and torsion plots without writing a position cache."""
    from itertools import islice
    import numpy as np

    source = Path(path)
    signature = _trajectory_signature(source)
    start_fs = float(start_ps) * 1000
    stride = _positive_integer(stride, "stride")
    if (not np.isfinite(start_fs) or not len(atom_indices) or atom_indices[0] < 0
            or np.any(np.diff(atom_indices) <= 0)):
        raise ValueError("Expected a finite start time and a nonempty selection of valid atoms.")
    with source.open("rb") as stream:
        frames = _frames(stream, atom_indices)
        selected = (frame for i, frame in enumerate(frames) if i % stride == 0 and frame[3] >= start_fs)
        while batch := tuple(islice(selected, 2048)):
            xyz, cells, pbc, times, _ = zip(*batch)
            yield dict(positions=np.asarray(xyz), cell=np.asarray(cells),
                       pbc=np.asarray(pbc), times_fs=np.asarray(times))
    if _trajectory_signature(source) != signature:
        raise ValueError("The trajectory changed while reading the selected atoms.")


def _build_cache(source, temporary, signature, progress):
    from time import monotonic
    import h5py

    with source.open("rb", buffering=4 * 1024 * 1024) as stream, h5py.File(temporary, "w") as out:
        written = 0
        batch = []
        last_progress = monotonic()
        for xyz, cell, pbc, time_fs, numbers in _frames(stream):
            if not written and not batch:
                out["numbers"] = numbers
                n = len(numbers)
                specs = (("positions", (n, 3), "f8", (_FRAME_CHUNK, min(n, _ATOM_CHUNK), 3)),
                         ("cell", (3, 3), "f8", (_FRAME_CHUNK, 3, 3)),
                         ("pbc", (3,), "?", (_FRAME_CHUNK, 3)),
                         ("times_fs", (), "f8", (_FRAME_CHUNK,)))
                datasets = [out.create_dataset(name, shape=(0, *tail), maxshape=(None, *tail),
                                               dtype=dtype, chunks=chunks, shuffle=True, compression="lzf")
                            for name, tail, dtype, chunks in specs]
            batch.append((xyz, cell, pbc, time_fs))
            if len(batch) == _FRAME_CHUNK:
                written = _append_cache_batch(datasets, written, batch)
                batch.clear()
                if progress and monotonic() - last_progress >= 30:
                    print(f"Cached {written:,} frames ({stream.tell() / source.stat().st_size:.1%}).",
                          flush=True)
                    last_progress = monotonic()
        if batch:
            written = _append_cache_batch(datasets, written, batch)
        if not written:
            raise ValueError(f"The trajectory is empty: {source}")
        if _trajectory_signature(source) != signature:
            raise ValueError("The trajectory changed while building its position cache.")
        out.attrs.update(source=str(source), version=_CACHE_VERSION, signature=signature)
    if progress:
        print(f"Cached {written:,} frames.", flush=True)


def _append_cache_batch(datasets, start, batch):
    import numpy as np

    stop = start + len(batch)
    for dataset, column in zip(datasets, zip(*batch, strict=True), strict=True):
        dataset.resize(stop, axis=0)
        dataset[start:stop] = np.asarray(column)
    return stop


def existing_trajectory_cache(trajectory_path):
    """Return the current position cache, using only the source's file metadata."""
    source = Path(trajectory_path).expanduser().resolve()
    cache = source.with_name(source.name + ".positions.h5")
    if source.is_file() and _cache_is_current(cache, _trajectory_signature(source)):
        return cache
    return None


def ensure_trajectory_cache(trajectory_path, *, progress=True):
    """Create or reuse a selection-independent position cache beside the trajectory."""
    from tempfile import NamedTemporaryFile

    source = Path(trajectory_path).expanduser().resolve(strict=True)
    cache = existing_trajectory_cache(source)
    if cache is not None:
        return cache
    cache = source.with_name(source.name + ".positions.h5")
    # Keep the lock file so simultaneous processes always lock the same inode.
    with cache.with_suffix(".lock").open("a") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        signature = _trajectory_signature(source)
        if _cache_is_current(cache, signature):
            return cache
        if progress:
            print(f"Building position cache for {source.name} ({source.stat().st_size / 1e9:.2f} GB).",
                  flush=True)
        with NamedTemporaryFile(dir=cache.parent, prefix=cache.name + ".", delete=False) as file:
            temp = Path(file.name)
        try:
            _build_cache(source, temp, signature, progress)
            os.replace(temp, cache)
        finally:
            temp.unlink(missing_ok=True)
    return cache


def trajectory_cache_info(path):
    import h5py

    with h5py.File(path, "r") as cache:
        return dict(frames=len(cache["times_fs"]), atoms=len(cache["numbers"]),
                    source=cache.attrs["source"], numbers=cache["numbers"][:])


def _positive_integer(value, name):
    import numpy as np

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def iter_cached_blocks(path, atom_indices, *, start_ps=0.0, stride=1, block_size=2048):
    """Read selected coordinates, cells, PBC and times in blocks, preserving atom order.

    Atom and frame indices are zero-based. Stride is relative to the first saved
    frame even when the analysis time cutoff excludes that frame.
    """
    import h5py
    import numpy as np

    stride = _positive_integer(stride, "stride")
    block_size = _positive_integer(block_size, "block_size")
    start_fs = float(start_ps) * 1000
    if not np.isfinite(start_fs):
        raise ValueError("start_ps must be finite.")
    with h5py.File(path, "r") as cache:
        if cache.attrs["signature"] != _trajectory_signature(Path(cache.attrs["source"])):
            raise ValueError("The trajectory changed. Run ensure_trajectory_cache again.")
        times = cache["times_fs"]
        coords = cache["positions"]
        atoms = np.asarray(atom_indices)
        if (atoms.ndim != 1 or (atoms.size and atoms.dtype.kind not in "iu")
                or np.any(atoms < 0) or np.any(atoms >= coords.shape[1])):
            raise ValueError("atom_indices must be valid zero-based integer indices.")
        atoms = atoms.astype(np.intp)
        unique, inverse = np.unique(atoms, return_inverse=True)
        # Coalesce selected atoms in neighboring HDF5 chunks into plain slice
        # reads. Sparse selections never require loading all solvent positions.
        groups = np.split(unique, np.flatnonzero(np.diff(unique // coords.chunks[1]) > 1) + 1)
        n = len(times)
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            if times[mid] < start_fs:
                lo = mid + 1
            else:
                hi = mid
        first = ((lo + stride - 1) // stride) * stride
        for start in range(first, n, block_size * stride):
            frames = slice(start, min(n, start + block_size * stride), stride)
            indices = np.arange(frames.start, frames.stop, stride, dtype=np.int64)
            selected = np.empty((len(indices), len(unique), 3))
            offset = 0
            for group in groups:
                if group.size:
                    data = coords[frames, group[0]:group[-1] + 1]
                    selected[:, offset:offset + len(group)] = data[:, group - group[0]]
                    offset += len(group)
            yield dict(positions=selected[:, inverse], cell=cache["cell"][frames],
                       pbc=cache["pbc"][frames], times_fs=times[frames], frame_indices=indices)


def _minimum_images(vectors, cells, pbc):
    """Apply each frame's periodic cell to its row of bond vectors."""
    from ase.geometry import find_mic
    import numpy as np

    cells = np.asarray(cells, dtype=float)
    pbc = np.asarray(pbc, dtype=bool)
    if not pbc.any() or not vectors.size:
        return vectors

    # Cartesian-axis boxes (including changing NPT boxes) have independent axes.
    off_diagonal = cells[:, [0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1]]
    axis_aligned = (off_diagonal == 0).all(axis=1)
    use_ase = ~axis_aligned
    wrapped = vectors.copy()
    if axis_aligned.any():
        lengths = np.diagonal(cells[axis_aligned], axis1=1, axis2=2)[:, None, :]
        periodic = pbc[axis_aligned, None, :] & (lengths != 0)
        cartesian = vectors[axis_aligned]
        fractional = np.zeros_like(cartesian)
        np.divide(cartesian, lengths, out=fractional, where=periodic)
        nearest = np.rint(fractional)
        wrapped[axis_aligned] = cartesian - nearest * lengths
        # At a half-box boundary multiple images are equally close. Let ASE
        # choose the same direction it would use in the original frame helper.
        ties = np.isclose(np.abs(fractional - nearest), 0.5, rtol=0, atol=1e-14)
        use_ase[axis_aligned] = ties.any(axis=(1, 2))

    other = np.flatnonzero(use_ase)
    if len(other):
        first = other[0]
        if (cells[other] == cells[first]).all() and (pbc[other] == pbc[first]).all():
            batch = vectors[other]
            minimum, _ = find_mic(batch.reshape(-1, 3), cells[first], pbc[first])
            wrapped[other] = minimum.reshape(batch.shape)
        else:
            for index in other:
                wrapped[index], _ = find_mic(vectors[index], cells[index], pbc[index])
    return wrapped


def geometry_traces(positions, cells, pbc, atom_ids_1based, distance_pairs, torsion_quartets):
    """Calculate distance (Å) and torsion ([0, 360) degrees) traces for this block.

    positions[:, i] contains the atom numbered atom_ids_1based[i] in the run.
    Each dictionary uses the original one-based selection tuple as its key.
    """
    from matmalib._geometry import dihedral as signed_dihedral
    import numpy as np

    positions = np.asarray(positions, dtype=float)
    index = {atom: i for i, atom in enumerate(atom_ids_1based)}
    distances = {}
    for pair in distance_pairs:
        i, j = (index[atom] for atom in pair)
        delta = positions[:, j] - positions[:, i]
        bond = _minimum_images(delta[:, None, :], cells, pbc)[:, 0]
        distances[tuple(pair)] = np.linalg.norm(bond, axis=1)

    torsions = {}
    for quartet in torsion_quartets:
        xyz = positions[:, [index[atom] for atom in quartet]]
        bonds = _minimum_images(np.diff(xyz, axis=1), cells, pbc)
        xyz[:, 0] = 0.0
        np.cumsum(bonds, axis=1, out=xyz[:, 1:])
        angles = signed_dihedral(xyz) % 360.0
        angles[np.isclose(angles, 360.0, atol=1e-10, rtol=0)] = 0.0
        torsions[tuple(quartet)] = angles
    return distances, torsions


def centered_playback(positions, cells, pbc, atom_ids_1based, view_atoms_1based, view_neighbors):
    """Unwrap selected bonds and center every movie frame, preserving atom order."""
    import numpy as np

    index = {atom: i for i, atom in enumerate(atom_ids_1based)}
    ordered = [index[atom] for atom in view_atoms_1based]
    xyz = np.asarray(positions, dtype=float)[:, ordered]
    bonds = list(playback_bonds(view_neighbors))
    if bonds:
        parents, children = zip(*bonds)
        deltas = _minimum_images(xyz[:, children] - xyz[:, parents], cells, pbc)
        for edge, (parent, child) in enumerate(bonds):
            xyz[:, child] = xyz[:, parent] + deltas[:, edge]
    return xyz - xyz.mean(axis=1, keepdims=True)


def read_geometry_traces(cache_path=None, *, trajectory_path=None, distance_pairs=(), torsion_quartets=(),
                         start_ps=0.0, stride=1):
    """Read pairs and quartets together from an existing cache or directly from XYZ."""
    import numpy as np

    distance_blocks = {tuple(pair): [] for pair in distance_pairs}
    torsion_blocks = {tuple(quartet): [] for quartet in torsion_quartets}
    atom_ids = sorted({atom for group in (*distance_blocks, *torsion_blocks) for atom in group})
    indices = np.asarray(atom_ids, dtype=int) - 1
    times = []
    if cache_path is None:
        blocks = iter_xyz_blocks(trajectory_path, indices, start_ps=start_ps, stride=stride)
    else:
        blocks = iter_cached_blocks(cache_path, indices, start_ps=start_ps, stride=stride)
    for block in blocks:
        distances, angles = geometry_traces(block["positions"], block["cell"], block["pbc"],
                                            atom_ids, distance_blocks, torsion_blocks)
        times.append(block["times_fs"])
        for pair, values in distances.items():
            distance_blocks[pair].append(values)
        for quartet, values in angles.items():
            torsion_blocks[quartet].append(values)
    if not times:
        raise ValueError("No saved frames match the geometry start time and stride.")
    return (np.concatenate(times),
            {pair: np.concatenate(v) for pair, v in distance_blocks.items()},
            {quartet: np.concatenate(v) for quartet, v in torsion_blocks.items()})


def read_playback(cache_path, view_indices, view_neighbors, *, start_ps, stride):
    """Return times in fs and centered coordinates for the selected zero-based atoms."""
    import numpy as np

    times, coordinates = [], []
    atom_ids = np.asarray(view_indices) + 1
    for block in iter_cached_blocks(cache_path, view_indices, start_ps=start_ps, stride=stride):
        coordinates.append(centered_playback(block["positions"], block["cell"], block["pbc"],
                                             atom_ids, atom_ids, view_neighbors))
        times.append(block["times_fs"])
    if not times:
        raise ValueError("No saved frames match the playback start time and stride.")
    return np.concatenate(times), np.concatenate(coordinates)


def cached_ring_puckering(cache_path, rings, glycan_reference, trajectory_path, *, start_ps, stride):
    """Calculate Cremer–Pople coordinates from the ordered ring atoms in the cache."""
    from matmalib import cremer_pople_trajectory
    import numpy as np

    rings = tuple(tuple(ring) for ring in rings)
    atom_indices = [atom for ring in rings for atom in ring]
    column = {atom: i for i, atom in enumerate(atom_indices)}
    local_rings = [tuple(column[atom] for atom in ring) for ring in rings]
    times = []

    def whole_frames():
        for block in iter_cached_blocks(cache_path, atom_indices, start_ps=start_ps, stride=stride):
            xyz = block["positions"].copy()
            for ring in local_rings:
                raw = xyz[:, ring]
                # The last displacement closes the ring back onto its starting atom.
                deltas = _minimum_images(np.roll(raw, -1, axis=1) - raw, block["cell"], block["pbc"])
                lengths = np.linalg.norm(deltas, axis=-1)
                broken = ~((lengths > 0.8) & (lengths < 2.0))
                if broken.any():
                    frame, edge = np.argwhere(broken)[0]
                    index = block["frame_indices"][frame]
                    raise ValueError(f"Broken/invalid ring edge at frame {index}: {lengths[frame, edge]:.3f} Å")
                for edge in range(1, len(ring)):
                    xyz[:, ring[edge]] = xyz[:, ring[edge - 1]] + deltas[:, edge - 1]
                closed = np.isclose(xyz[:, ring[-1]] + deltas[:, -1], raw[:, 0], atol=1e-5).all(axis=1)
                if not closed.all():
                    index = block["frame_indices"][np.flatnonzero(~closed)[0]]
                    raise ValueError(f"Ring does not close at frame {index}; inspect topology/PBC.")
            times.extend(block["times_fs"])
            yield from xyz

    result = cremer_pople_trajectory(whole_frames(), local_rings, times=times, time_unit="fs",
                                     degrees=True, classify=True, path=str(trajectory_path))
    if len(result.data) < 2:
        raise ValueError("Fewer than two selected frames; reduce ANALYSIS_START_PS or ANALYSIS_STRIDE.")
    result.rings = rings
    result.glycan = glycan_reference
    return result


def _positive_int(value):
    import numpy as np

    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value > 0


def read_available_traces(trajectory_path, run_dir, *, groups, kind, start_ps, stride):
    """Return selected traces from a current coordinate cache or matching run CSVs."""
    if kind == "torsion":
        kind = "dihedral"
    if kind not in {"distance", "dihedral"}:
        raise ValueError("kind must be 'distance' or 'dihedral'.")
    cache_path = existing_trajectory_cache(trajectory_path)
    if cache_path is None:
        return load_saved_traces(trajectory_path, run_dir, groups=groups, kind=kind,
                                 start_ps=start_ps, stride=stride)
    times, distances, torsions = read_geometry_traces(
        cache_path, distance_pairs=groups if kind == "distance" else (),
        torsion_quartets=groups if kind == "dihedral" else (), start_ps=start_ps, stride=stride)
    return times, distances if kind == "distance" else torsions


def record_selection(analysis_dir, **selection):
    """Update the atom selection associated with the files in this analysis folder."""

    path = Path(analysis_dir) / "settings.json"
    settings = json.loads(path.read_text())
    settings.update(selection)
    write_json(path, settings)


def _export_columns(settings, kind):
    if kind == "distance":
        rows = settings["distance_pairs_1based"]
        width, unit = 2, "angstrom"
    else:
        primary = settings.get("dihedral_atoms_1based")
        rows = settings.get("dihedral_quartets_1based", [primary])
        if primary is not None and rows and rows[0] != primary:
            raise ValueError("Conflicting primary dihedral")
        width, unit = 4, "deg"
    groups = [tuple(row) for row in rows]
    if (not groups or len(set(groups)) != len(groups)
            or any(len(g) != width or len(set(g)) != width or not all(map(_positive_int, g))
                   for g in groups)):
        raise ValueError("Invalid recorded atom selection")
    headers = ["time_ps", f"{kind}_{unit}"]
    headers += [f"{kind}_" + "_".join(map(str, group)) + f"_{unit}" for group in groups[1:]]
    return groups, headers


def _sample_times(source, run_dir, start_ps, stride):
    """Reconstruct matmalib's saved frame schedule, including off-grid endpoints."""
    import numpy as np

    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    recorded = manifest.get("artifacts", {}).get("trajectory", "trajectory.xyz")
    if (run_dir / recorded).resolve() != source:
        return None
    summary = json.loads((run_dir / "production_summary.json").read_text())
    if summary.get("status") != "complete":
        return None
    production = manifest["production"]
    every, dt = production["trajectory_interval"], production["timestep_fs"]
    first, last = summary["start_step"], summary["last_step"]
    if (not _positive_int(every) or not np.isfinite(dt) or dt <= 0
            or type(first) is not int or type(last) is not int or not 0 <= first <= last
            or not np.isclose(summary["time_fs"], last * dt, rtol=1e-13, atol=1e-9)):
        return None
    # dynamics saves the first and last states plus every globally divisible
    # step between them. Analysis stride indexes those frames, including frame 0.
    regular_first = (first // every + 1) * every
    nframes = 1 + len(range(regular_first, last, every)) + int(last != first)
    indices = np.arange(0, nframes, stride, dtype=np.int64)
    steps = regular_first + (indices - 1) * every
    steps[0] = first
    if indices[-1] == nframes - 1:
        steps[-1] = last
    times = steps * dt
    return times[np.searchsorted(times, start_ps * 1000):]


def _snapshot(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def load_saved_traces(trajectory_path, run_dir, *, groups, kind, start_ps, stride):
    """Return (times_fs, traces) for the requested one-based groups, or None.

    The CSV header, recorded atom choices, start and stride must match. The
    completed production schedule verifies every selected frame time and catches
    partially written exports. No trajectory coordinates are read.
    """
    import numpy as np

    if kind not in ("distance", "dihedral"):
        raise ValueError("kind must be 'distance' or 'dihedral'")
    if not _positive_int(stride) or not np.isfinite(start_ps):
        raise ValueError("Use a positive integer stride and finite start_ps")
    requested = [tuple(group) for group in groups]
    if not requested:
        return None
    source = Path(trajectory_path).resolve()
    run_dir = Path(run_dir).resolve()
    expected = None
    source_stat = _snapshot(source)
    for folder in sorted(run_dir.glob("analysis_*"), reverse=True):
        csv = folder / f"{kind}_trajectory.csv"
        settings_path = folder / "settings.json"
        try:
            csv_stat, settings_stat = _snapshot(csv), _snapshot(settings_path)
            if min(csv_stat[-1], settings_stat[-1]) < source_stat[-1]:
                continue
            settings = json.loads(settings_path.read_text())
            saved_stride = settings.get(f"{kind}_stride", settings.get("stride"))
            saved_start = settings.get(f"{kind}_start_ps", settings.get("start_ps"))
            if not _positive_int(saved_stride) or saved_stride != stride or saved_start != start_ps:
                continue
            saved, headers = _export_columns(settings, kind)
            if not set(requested).issubset(saved):
                continue
            with csv.open("rb") as stream:
                if stream.readline().decode().strip().split(",") != headers or not stream.peek(1):
                    continue
                if expected is None:
                    expected = _sample_times(source, run_dir, start_ps, stride)
                    if expected is None or not len(expected):
                        return None
                data = np.loadtxt(stream, delimiter=",", ndmin=2)
            if data.shape != (len(expected), len(headers)) or not np.isfinite(data).all():
                continue
            times_fs = data[:, 0] * 1000
            if (not np.allclose(times_fs, expected, rtol=1e-13, atol=1e-9)
                    or np.any(np.diff(times_fs) <= 0) or np.any(data[:, 1:] < 0)
                    or (kind == "dihedral" and np.any(data[:, 1:] >= 360))):
                continue
            if (csv_stat != _snapshot(csv) or settings_stat != _snapshot(settings_path)
                    or source_stat != _snapshot(source)):
                continue
            return times_fs, {g: data[:, saved.index(g) + 1] for g in requested}
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            # An incomplete analysis folder or an older, unverified export can
            # be bypassed in favor of an earlier verified CSV or raw coordinates.
            continue
    return None


# Offline pressure reconstruction


def iter_pressure_frames(path, *, interval_ps=0.5, time_start_ps=None):
    """Yield saved frames at/after regularly spaced times, plus the final frame.

    Sparse sampling uses binary searches in byte offsets and parses only selected
    atom blocks. It never builds a whole-file ASE index. ``interval_ps=None``
    streams every frame. Recorded time_fs and step values are authoritative.
    The trajectory must be a completed, fixed-atom-count ASE extended XYZ file;
    its size, identity, and modification time must remain unchanged while read.
    """
    import io

    import numpy as np
    from ase import io as ase_io
    from ase.io.extxyz import key_val_str_to_dict

    if interval_ps is not None and (
            isinstance(interval_ps, bool) or not isinstance(interval_ps, Real)
            or not math.isfinite(interval_ps) or interval_ps <= 0):
        raise ValueError("Pressure sample interval must be finite and positive, or None for every frame.")
    if time_start_ps is not None and (
            isinstance(time_start_ps, bool) or not isinstance(time_start_ps, Real)
            or not math.isfinite(time_start_ps)):
        raise ValueError("Pressure analysis start time must be finite, or None.")
    path = Path(path)
    # Selected frames are ~150 kB here. Bulk buffering avoids many small disk
    # reads per frame on the data drive while keeping memory bounded.
    with path.open("rb", buffering=1024 * 1024) as stream:
        initial_stat = os.fstat(stream.fileno())
        snapshot = (initial_stat.st_dev, initial_stat.st_ino, initial_stat.st_size,
                    initial_stat.st_mtime_ns)
        file_size = snapshot[2]
        if not file_size:
            raise ValueError(f"The trajectory is empty: {path}")

        def check_snapshot():
            try:
                stat = path.stat()
            except FileNotFoundError as exc:
                raise ValueError("Trajectory disappeared during pressure analysis.") from exc
            current = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            if current != snapshot:
                raise ValueError("Trajectory changed during pressure analysis; use a completed run.")

        header_cache = {}
        atom_count = None

        def read_header(offset):
            nonlocal atom_count
            check_snapshot()
            if offset in header_cache:
                return header_cache[offset]
            stream.seek(offset)
            count_line = stream.readline()
            try:
                count = int(count_line)
            except ValueError as exc:
                raise ValueError(f"Invalid XYZ atom count at byte {offset} in {path}.") from exc
            if not count_line.endswith(b"\n") or count <= 0:
                raise ValueError(f"Incomplete or invalid XYZ header at byte {offset}.")
            if atom_count is None:
                atom_count = count
            elif count != atom_count:
                raise ValueError("Trajectory atom count changed during pressure analysis.")
            comment = stream.readline()
            if not comment.endswith(b"\n"):
                raise ValueError(f"Incomplete XYZ comment at byte {offset}.")
            try:
                fields = key_val_str_to_dict(comment.decode("utf-8"))
                time_fs = float(fields["time_fs"])
                step_value = fields["step"]
                step = int(step_value)
            except (UnicodeError, TypeError, ValueError, KeyError) as exc:
                raise ValueError("Saved trajectory frames require numeric time_fs and step metadata.") from exc
            if (not math.isfinite(time_fs) or isinstance(step_value, (bool, np.bool_))
                    or step != step_value or step < 0 or "Properties" not in fields):
                raise ValueError("Invalid extended-XYZ time, step, or Properties metadata.")
            header = dict(offset=offset, body_offset=stream.tell(), time=time_fs, step=step,
                          prefix=count_line + comment)
            header_cache[offset] = header
            return header

        def scan_header(offset):
            """Find the first atom-count line starting at or after an arbitrary byte."""
            check_snapshot()
            stream.seek(offset)
            if offset:
                stream.seek(offset - 1)
                if stream.read(1) != b"\n":
                    stream.readline()  # discard a partial atom/comment line
            while stream.tell() < file_size:
                start = stream.tell()
                line = stream.readline()
                stripped = line.strip()
                if stripped and stripped.isdigit():
                    return read_header(start)
            return None

        reference_numbers = None

        def decode_frame(header):
            nonlocal reference_numbers
            check_snapshot()
            stream.seek(header["body_offset"])
            rows = [header["prefix"]]
            for _ in range(atom_count):
                line = stream.readline()
                if not line or not line.endswith(b"\n"):
                    raise ValueError(f"Incomplete final XYZ atom block at step {header['step']}.")
                rows.append(line)
            end = stream.tell()
            try:
                atoms = ase_io.read(io.StringIO(b"".join(rows).decode("utf-8")),
                                    index=0, format="extxyz")
            except (UnicodeError, ValueError, IndexError) as exc:
                raise ValueError(f"Malformed XYZ frame at step {header['step']}.") from exc
            if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
                raise ValueError(f"Nonfinite coordinates or cell at step {header['step']}.")
            if reference_numbers is None:
                reference_numbers = atoms.numbers.copy()
            elif not np.array_equal(atoms.numbers, reference_numbers):
                raise ValueError("Atom identities changed in the pressure trajectory.")
            check_snapshot()
            return atoms, end

        try:
            first = read_header(0)
            first_atoms, first_end = decode_frame(first)
            start_time = max(first["time"], time_start_ps * 1000) if time_start_ps is not None else first["time"]
            if interval_ps is None:
                header, atoms, end = first, first_atoms, first_end
                previous = None
                yielded = False
                while True:
                    if previous is not None and (
                            header["time"] <= previous["time"] or header["step"] <= previous["step"]):
                        raise ValueError("Trajectory times and steps must be strictly increasing.")
                    if header["time"] >= start_time:
                        yield atoms
                        yielded = True
                    previous = header
                    check_snapshot()
                    stream.seek(end)
                    while stream.tell() < file_size:
                        position = stream.tell()
                        line = stream.readline()
                        if line.strip():
                            break
                    else:
                        break
                    header = read_header(position)
                    atoms, end = decode_frame(header)
                if not yielded:
                    raise ValueError("No trajectory frames at or after the pressure analysis start time.")
                return

            # Find the final complete header by searching only a growing tail.
            # Its atom block and trailing bytes are then validated explicitly.
            marker = b"\n" + str(atom_count).encode("ascii") + b"\n"
            tail_size = min(file_size, 262144)
            while True:
                tail_start = file_size - tail_size
                stream.seek(tail_start)
                tail = stream.read(tail_size)
                location = tail.rfind(marker)
                if location >= 0:
                    last = read_header(tail_start + location + 1)
                    break
                if tail_start == 0:
                    last = first
                    break
                tail_size = min(file_size, tail_size * 2)
            last_atoms, last_end = decode_frame(last)
            stream.seek(last_end)
            while block := stream.read(4096):
                if block.strip():
                    raise ValueError("Malformed or incomplete data after the final XYZ frame.")
            if last["offset"] != first["offset"] and (
                    last["time"] <= first["time"] or last["step"] <= first["step"]):
                raise ValueError("Trajectory times and steps must be strictly increasing.")
            if start_time > last["time"]:
                raise ValueError("No trajectory frames at or after the pressure analysis start time.")

            def at_or_after(target, lower):
                if lower["time"] >= target:
                    return lower
                if target >= last["time"]:
                    return last
                # Interpolate recorded times before falling back to binary
                # search. This avoids many distant random reads on large HDD
                # trajectories whose frame sizes are nearly constant.
                upper = last
                frame_bytes = first_end - first["offset"]
                for _ in range(12):
                    fraction = (target - lower["time"]) / (upper["time"] - lower["time"])
                    estimate = lower["offset"] + fraction * (upper["offset"] - lower["offset"])
                    probe = max(lower["offset"] + 1,
                                min(upper["offset"] - 1, int(estimate - frame_bytes / 2)))
                    candidate = scan_header(probe)
                    if candidate is None:
                        raise ValueError("Could not bracket a saved trajectory frame.")
                    if candidate["time"] <= lower["time"] or candidate["step"] <= lower["step"]:
                        raise ValueError("Trajectory times and steps must be strictly increasing.")
                    if candidate["time"] == target:
                        return candidate
                    if candidate["time"] < target:
                        lower = candidate
                        adjacent = scan_header(lower["offset"] + 1)
                        if adjacent is None:
                            raise ValueError("Could not bracket a saved trajectory frame.")
                        if adjacent["time"] <= lower["time"] or adjacent["step"] <= lower["step"]:
                            raise ValueError("Trajectory times and steps must be strictly increasing.")
                        if adjacent["time"] >= target:
                            return adjacent
                        lower = adjacent
                    else:
                        if candidate["offset"] == upper["offset"]:
                            break  # An unusually large frame: use bounded bisection.
                        upper = candidate
                # Metadata time is monotonic. A header following a byte probe
                # brackets the target without reading or decoding whole frames.
                low, high = lower["offset"] + 1, upper["offset"]
                best = upper
                fraction = (target - lower["time"]) / (upper["time"] - lower["time"])
                probe = max(low, min(high - 1, int(lower["offset"] + fraction * (high - lower["offset"]))))
                while low < high:
                    candidate = scan_header(probe)
                    if candidate is None:
                        raise ValueError("Could not bracket a saved trajectory frame.")
                    if candidate["time"] <= lower["time"] or candidate["step"] <= lower["step"]:
                        raise ValueError("Trajectory times and steps must be strictly increasing.")
                    if candidate["time"] == target:
                        return candidate
                    if candidate["time"] >= target:
                        if candidate["offset"] < best["offset"]:
                            best = candidate
                        high = probe
                    else:
                        low = candidate["offset"] + 1
                    probe = (low + high) // 2
                return best

            previous = first
            last_yielded = None
            interval_fs = float(interval_ps) * 1000
            count = max(1, int(math.ceil((last["time"] - start_time) / interval_fs)))
            for index in range(count):
                target = start_time + index * interval_fs
                header = at_or_after(target, previous)
                if last_yielded == header["step"]:
                    continue
                if header["offset"] == first["offset"]:
                    atoms = first_atoms
                elif header["offset"] == last["offset"]:
                    atoms = last_atoms
                else:
                    atoms, _ = decode_frame(header)
                yield atoms
                previous, last_yielded = header, header["step"]
            if last_yielded != last["step"]:
                check_snapshot()
                yield last_atoms
        finally:
            check_snapshot()


def validate_original_models(manifest):
    """Resolve only the original local model files, checking their recorded hashes."""
    return [entry["path"] for entry in relocated_models(manifest, Path.cwd())]


def build_original_pressure_calculator(manifest, device, *, compile_model=False):
    """Build the same equal-weight AIMNet ensemble without starting dynamics."""
    from matmalib._mlmd_calculators import build_calculator

    paths = validate_original_models(manifest)
    production = manifest["production"]
    # This notebook created the original MLMD calculator with default model_kwargs.
    # Honor an explicitly recorded set if present in a future manifest.
    model_kwargs = manifest.get("model_kwargs", {})
    if not isinstance(model_kwargs, dict):
        raise ValueError("Recorded model_kwargs must be a dictionary.")
    configure_model_compilation(compile_model)
    return build_calculator(paths, charge=production["charge"],
                            mult=production["multiplicity"], device=device,
                            compile_model=compile_model, model_kwargs=dict(model_kwargs))


def offline_pressure_components(frame, calculator, *, bias_stress=None):
    """Compute model and kinetic pressure; total requires explicit bias stress.

    Stresses are ASE configurational stresses in eV/Angstrom^3. Pass the
    historical PLUMED contribution only, or explicit zeros for an unbiased run.
    With no bias_stress, Pressure_bar remains NaN rather than omitting the bias.
    The input frame and its velocities are never modified.
    """
    import numpy as np
    from ase import units
    from ase.stress import full_3x3_to_voigt_6_stress

    if not frame.has("momenta"):
        raise ValueError("Recorded momenta are required for the kinetic pressure.")
    if len(frame.constraints):
        raise ValueError("Offline pressure reconstruction does not support constrained trajectories.")
    atoms = frame.copy()
    volume = float(atoms.get_volume())
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("Pressure requires a finite positive cell volume.")
    if (not np.isfinite(atoms.get_momenta()).all() or not np.isfinite(atoms.get_masses()).all()
            or not np.all(atoms.get_masses() > 0)):
        raise ValueError("Recorded momenta and masses must be finite and physical.")
    atoms.calc = calculator
    model_stress = np.asarray(atoms.get_stress(voigt=True, include_ideal_gas=False), dtype=float)
    if model_stress.shape != (6,) or not np.isfinite(model_stress).all():
        raise ValueError("Model did not return a finite ASE stress tensor.")
    model_bar = -float(np.mean(model_stress[:3])) / units.bar
    kinetic_bar = 2 * float(atoms.get_kinetic_energy()) / (3 * volume) / units.bar
    bias_bar = float("nan")
    if bias_stress is not None:
        bias = np.asarray(bias_stress, dtype=float)
        if bias.shape == (3, 3):
            bias = full_3x3_to_voigt_6_stress(bias)
        if bias.shape != (6,) or not np.isfinite(bias).all():
            raise ValueError("Bias stress must be a finite 6-vector or 3x3 tensor.")
        bias_bar = -float(np.mean(bias[:3])) / units.bar
    return dict(Step=int(atoms.info["step"]), Time_fs=float(atoms.info["time_fs"]),
                Volume_A3=volume, Pressure_model_bar=model_bar,
                Pressure_kinetic_bar=kinetic_bar, Pressure_bias_bar=bias_bar,
                Pressure_unbiased_bar=model_bar + kinetic_bar,
                Pressure_bar=model_bar + kinetic_bar + bias_bar,
                Model_energy_eV=float(atoms.get_potential_energy()),
                model_stress_eV_A3=model_stress)


def checkpoint_pressure_reference(path):
    """Read the saved full configurational stress as an independent validation anchor."""
    import numpy as np
    from ase import units
    from matmalib._mlmd_checkpoint import load_checkpoint

    snapshot = load_checkpoint(path)
    atoms, arrays = snapshot["atoms"], snapshot["arrays"]
    if "bias_stress" not in arrays:
        raise ValueError("Checkpoint has no cached full configurational stress.")
    stress = np.asarray(arrays["bias_stress"], dtype=float)
    if stress.shape != (6,) or not np.isfinite(stress).all():
        raise ValueError("Checkpoint stress must be a finite ASE six-vector.")
    volume = float(atoms.get_volume())
    kinetic_bar = 2 * float(atoms.get_kinetic_energy()) / (3 * volume) / units.bar
    configurational_bar = -float(np.mean(stress[:3])) / units.bar
    return dict(Step=int(snapshot["metadata"]["step"]),
                Time_fs=float(snapshot["metadata"]["time_fs"]),
                Volume_A3=volume, Pressure_configurational_bar=configurational_bar,
                Pressure_kinetic_bar=kinetic_bar,
                Pressure_bar=configurational_bar + kinetic_bar,
                Full_energy_eV=float(arrays["bias_energy"]),
                configurational_stress_eV_A3=stress)

def historical_bias_evaluator(hills_path, plumed_input_path, timestep_fs, temperature_K):
    """Evaluate a generated DISTANCE bias from its historical HILLS, without depositing hills.

    Returns a context manager yielding evaluate(atoms, include_current_hill=False).
    The returned bias energy is in eV; bias stress is in ASE eV/angstrom^3.
    Ordinary logged MD frames precede deposition at that step, so the default
    cutoff is strict. Only an explicitly rebuilt restart bias may need the
    include_current_hill override for its initial frame.
    """

    @contextmanager
    def recording():
        from types import SimpleNamespace
        import numpy as np
        from ase.calculators.singlepoint import SinglePointCalculator
        from matmalib._mlmd_plumed import BiasedCalculator, flatten_input

        if (not np.isfinite(timestep_fs) or timestep_fs <= 0
                or not np.isfinite(temperature_K) or temperature_K <= 0):
            raise ValueError("Bias reconstruction needs positive finite timestep and temperature.")
        original_lines = flatten_input(Path(plumed_input_path).read_text().splitlines())
        actions = [line for line in original_lines if not line.startswith("PRINT ")]
        if len(actions) != 2:
            raise ValueError("Offline bias reconstruction supports generated DISTANCE + METAD input only.")
        distance = re.fullmatch(r"([A-Za-z_]\w*): DISTANCE ATOMS=(\d+),(\d+)( NOPBC)?", actions[0])
        metad = re.match(r"([A-Za-z_]\w*): METAD (.+)$", actions[1])
        if distance is None or metad is None:
            raise ValueError("Offline bias reconstruction supports generated DISTANCE + METAD input only.")
        label = distance.group(1)
        fields = metad.group(2).split()
        options = dict(field.split("=", 1) for field in fields if "=" in field)
        allowed = {"ARG", "PACE", "HEIGHT", "SIGMA", "BIASFACTOR", "TEMP", "FILE",
                   "GRID_MIN", "GRID_MAX", "GRID_BIN", "GRID_SPACING", "RCT_USTRIDE"}
        if (set(options) - allowed or any(field not in {"CALC_RCT"} and "=" not in field for field in fields)
                or options.get("ARG") != label
                or not {"FILE", "PACE", "HEIGHT", "SIGMA", "BIASFACTOR", "TEMP"} <= options.keys()):
            raise ValueError("Unsupported METAD options: historical reconstruction requires the generated single-CV bias.")
        if len(options) != sum("=" in field for field in fields):
            raise ValueError("Duplicate METAD options are not supported.")
        expected_fields = ["time", label, f"sigma_{label}", "height", "biasf"]
        headers, records, hill_steps = [], [], []
        have_fields = False
        with Path(hills_path).open() as source:
            for number, raw in enumerate(source, 1):
                line = raw.strip()
                if not line:
                    continue
                if line.startswith("#"):
                    if line.startswith("#! FIELDS "):
                        if line.split()[2:] != expected_fields:
                            raise ValueError(f"Unsupported HILLS columns at line {number}.")
                        have_fields = True
                    if line not in headers:
                        headers.append(line)
                    continue
                if not have_fields:
                    raise ValueError("HILLS records must follow their FIELDS header.")
                try:
                    values = np.asarray(line.split(), dtype=float)
                except ValueError as exc:
                    raise ValueError(f"Invalid HILLS row at line {number}.") from exc
                if (len(values) != len(expected_fields) or not np.isfinite(values).all()
                        or values[0] < 0 or values[2] <= 0 or values[3] < 0 or values[4] <= 1):
                    raise ValueError(f"Invalid HILLS row at line {number}.")
                step_float = values[0] * 1000 / timestep_fs
                step = int(round(step_float))
                if abs(step_float - step) > 1e-5 or (hill_steps and step <= hill_steps[-1]):
                    raise ValueError("HILLS times must map to strictly increasing integer MD steps.")
                if not np.isclose(values[4], float(options["BIASFACTOR"]), rtol=1e-10, atol=1e-12):
                    raise ValueError("HILLS bias factor does not match the recorded METAD input.")
                records.append(line)
                hill_steps.append(step)
        if not have_fields:
            raise ValueError("HILLS FIELDS header is missing.")
        hill_steps = np.asarray(hill_steps, dtype=np.int64)
        atom_indices = [int(distance.group(2)), int(distance.group(3))]
        with TemporaryDirectory(prefix="mlmd-pressure-bias-") as directory:
            # All paths provided to the live PLUMED kernel are private copies.
            temporary_hills = Path(directory) / "HILLS"
            meta_config = SimpleNamespace(log_file=None)
            md_config = SimpleNamespace(ensemble="NPT", timestep_fs=float(timestep_fs),
                                        temperature_K=float(temperature_K), overwrite=False)

            def evaluate(atoms, *, include_current_hill=False):
                if not isinstance(include_current_hill, bool):
                    raise ValueError("include_current_hill must be boolean.")
                step = atoms.info.get("step")
                if isinstance(step, bool) or not isinstance(step, Integral) or step < 0:
                    raise ValueError("Historical bias evaluation requires a recorded nonnegative integer MD step.")
                step = int(step)
                if max(atom_indices) > len(atoms) or len(set(atom_indices)) != 2 or min(atom_indices) < 1:
                    raise ValueError("The recorded distance atoms do not match this frame.")
                nopbc = distance.group(4) is not None
                if (not nopbc and not atoms.pbc.all()) or (nopbc and atoms.pbc.any()):
                    raise ValueError("Frame PBC does not match the recorded DISTANCE action.")
                count = int(np.searchsorted(hill_steps, step,
                                             side="right" if include_current_hill else "left"))
                temporary_hills.write_text("\n".join([*headers, *records[:count]]) + "\n")
                # CALC_RCT changes only reweighting normalization, not energy,
                # force or virial; omit it to avoid unnecessary grid integrals.
                tokens = [f"FILE={temporary_hills}" if field.startswith("FILE=") else field
                          for field in fields if field != "CALC_RCT" and not field.startswith("RCT_USTRIDE=")]
                lines = [actions[0], f"{metad.group(1)}: METAD " + " ".join(tokens)]
                frame = atoms.copy()
                zero = SinglePointCalculator(frame, energy=0.0, free_energy=0.0,
                                             forces=np.zeros((len(frame), 3)), stress=np.zeros(6))
                calculator = BiasedCalculator(zero, frame, meta_config, md_config, lines, restart=True)
                try:
                    calculator.md_step = step
                    calculator.calculate(frame, ["energy", "forces", "stress"])
                    energy = float(calculator.results["energy"])
                    stress = np.asarray(calculator.results["stress"], dtype=float).copy()
                    if stress.shape != (6,) or not np.isfinite(stress).all() or not np.isfinite(energy):
                        raise ValueError(f"Nonfinite historical bias result at step {step}.")
                    return dict(bias_energy_eV=energy, bias_stress_eV_A3=stress, hills_count=count)
                finally:
                    calculator.close()

            yield evaluate

    return recording()


def recalculate_pressure(run_dir, *, interval_ps=0.5, device="cuda", compile_model=False, progress_every=50):
    """Re-evaluate sampled saved frames, including the historical metadynamics virial.

    No dynamics is run. A cache is tied to the trajectory snapshot, model hashes,
    bias files, compilation setting and requested cadence. None selects every saved frame.
    """
    from contextlib import nullcontext
    import time
    import numpy as np

    if not isinstance(compile_model, bool):
        raise ValueError("compile_model must be a boolean")
    root = Path(run_dir).expanduser().resolve(strict=True)
    manifest = json.loads((root / "run_manifest.json").read_text())
    summary = json.loads((root / "production_summary.json").read_text())
    if summary.get("status") != "complete":
        raise ValueError("Recalculate pressure only from a completed trajectory snapshot.")
    if manifest["production"]["ensemble"].upper() != "NPT":
        raise ValueError("This notebook's pressure reconstruction is for NPT production.")
    if interval_ps is not None and (isinstance(interval_ps, bool) or not np.isfinite(interval_ps)
                                    or interval_ps <= 0):
        raise ValueError("Pressure sampling interval must be positive ps, or None for every frame.")
    artifacts = manifest.get("artifacts", {})
    trajectory = root / artifacts.get("trajectory", "trajectory.xyz")

    def file_signature(path, *, digest=False):
        path = Path(path).resolve(strict=True)
        stat = path.stat()
        result = dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        if digest:
            result["sha256"] = sha256(path)
        return result

    validate_original_models(manifest)
    mode = manifest["production"]["mode"]
    provenance = dict(version=1, trajectory=file_signature(trajectory),
                      manifest=file_signature(root / "run_manifest.json", digest=True),
                      models=manifest["models"], interval_ps=interval_ps,
                      pressure_definition="-trace(model_stress + historical_bias_stress)/3 + 2K/(3V)",
                      hill_timing="strictly before each recorded MD step; grid-rebuilt initial frame includes its checkpoint-step hill",
                      units="bar", device=device)
    # Older pressure caches always used eager evaluation.
    if compile_model:
        provenance["compile_model"] = True
    if mode == "metadynamics":
        hills = root / artifacts.get("hills", "HILLS")
        plumed_input = root / artifacts.get("plumed_input", "plumed.dat")
        provenance["hills"] = file_signature(hills, digest=True)
        provenance["plumed_input"] = file_signature(plumed_input, digest=True)
    elif mode != "md":
        raise ValueError(f"Unsupported production mode: {mode}")
    signature = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:16]
    output_dir = root / "pressure_reanalysis"
    output_dir.mkdir(exist_ok=True)
    cadence = "all_frames" if interval_ps is None else f"{interval_ps * 1000:g}fs"
    output_path = output_dir / f"pressure_{cadence}_{signature}.log"
    report_path = output_path.with_suffix(".json")
    if output_path.is_file() and report_path.is_file():
        report = json.loads(report_path.read_text())
        if report.get("status") == "complete" and report.get("provenance") == provenance:
            print(f"Using cached pressure: {output_path}", flush=True)
            return output_path
    if output_path.exists() or report_path.exists():
        raise FileExistsError(f"Incomplete or conflicting pressure cache: {output_path}")

    # Load only original local weights; the API does not initialize velocities or integrate.
    calculator = build_original_pressure_calculator(manifest, device, compile_model=compile_model)
    if mode == "metadynamics":
        for prefix in (Path(sys.prefix), Path(sys.base_prefix)):
            kernel = prefix / "lib" / "libplumedKernel.so"
            if kernel.is_file():
                os.environ.setdefault("PLUMED_KERNEL", str(kernel))
                break
        bias_context = historical_bias_evaluator(
            hills, plumed_input, manifest["production"]["timestep_fs"],
            manifest["production"]["temperature_K"])
    else:
        bias_context = nullcontext(None)
    columns = ("Step", "Time_fs", "Pressure_bar", "Pressure_kinetic_bar", "Pressure_model_bar",
               "Pressure_bias_bar", "Volume_A3", "Bias_eV", "Model_energy_eV")
    started = time.monotonic()
    rows = []
    descriptor, temporary_name = tempfile.mkstemp(prefix=output_path.stem + ".", suffix=".partial",
                                                  dir=output_dir, text=True)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w") as stream, bias_context as evaluate_bias:
            stream.write("# " + " ".join(columns) + "\n")
            stream.flush()
            frames = iter_pressure_frames(trajectory, interval_ps=interval_ps)
            try:
                for frame in frames:
                    if evaluate_bias is not None:
                        continuation = manifest.get("continuation", {})
                        # Rebuilding a checkpoint grid discards cached bias and reloads
                        # the HILLS file, including a hill deposited at that checkpoint.
                        rebuilt_initial = (continuation.get("grid_expansion") is not None
                                           and frame.info["step"] == continuation.get("start_step"))
                        bias = evaluate_bias(frame, include_current_hill=rebuilt_initial)
                    else:
                        bias = dict(bias_stress_eV_A3=np.zeros(6), bias_energy_eV=0.0, hills_count=0)
                    row = offline_pressure_components(frame, calculator, bias_stress=bias["bias_stress_eV_A3"])
                    row["Bias_eV"] = bias["bias_energy_eV"]
                    if not np.isfinite([row[column] for column in columns]).all():
                        raise ValueError(f"Nonfinite pressure reconstruction at step {row['Step']}.")
                    stream.write(f"{row['Step']} " + " ".join(f"{row[key]:.16g}" for key in columns[1:]) + "\n")
                    stream.flush()
                    rows.append([row[key] for key in columns])
                    if len(rows) == 1 or len(rows) % progress_every == 0:
                        print(f"Pressure: {len(rows)} frames; {row['Time_fs'] / 1000:.3f} ps; "
                              f"{row['Pressure_bar']:.2f} bar; {time.monotonic() - started:.1f} s", flush=True)
            finally:
                frames.close()
        if not rows:
            raise ValueError("No trajectory frames selected for pressure reconstruction.")
        if file_signature(trajectory) != provenance["trajectory"]:
            raise ValueError("Trajectory changed during pressure reconstruction.")
        if mode == "metadynamics" and (file_signature(hills, digest=True) != provenance["hills"]
                                        or file_signature(plumed_input, digest=True) != provenance["plumed_input"]):
            raise ValueError("Bias history changed during pressure reconstruction.")
        array = np.asarray(rows)
        validation = None
        checkpoint = root / artifacts.get("checkpoint", "trajectory.checkpoint.npz")
        if mode == "metadynamics" and checkpoint.is_file():
            reference = checkpoint_pressure_reference(checkpoint)
            if int(array[-1, 0]) != reference["Step"]:
                raise ValueError("Final trajectory sample does not match the completed checkpoint step.")
            error = float(array[-1, 2] - reference["Pressure_bar"])
            energy_error = float(array[-1, 7] + array[-1, 8] - reference["Full_energy_eV"])
            validation = dict(checkpoint=str(checkpoint), step=reference["Step"],
                              checkpoint_pressure_bar=reference["Pressure_bar"],
                              reconstructed_pressure_bar=float(array[-1, 2]), error_bar=error,
                              total_potential_energy_error_eV=energy_error,
                              pressure_tolerance_bar=0.25, energy_tolerance_eV=0.002)
            if abs(error) > 0.25 or abs(energy_error) > 0.002:
                raise ValueError(f"Reconstructed final pressure/bias failed checkpoint validation: {validation}")
        report = dict(status="complete", provenance=provenance, samples=len(array),
                      first_step=int(array[0, 0]), last_step=int(array[-1, 0]),
                      time_range_ps=(array[[0, -1], 1] / 1000).tolist(),
                      sampled_mean_pressure_bar=float(array[:, 2].mean()),
                      sampled_std_pressure_bar=float(array[:, 2].std()),
                      elapsed_seconds=time.monotonic() - started, checkpoint_validation=validation,
                      warning="Samples are instantaneous, correlated pressures; sampled mean is not a convergence test.")
        # Exclusive final publication; retain a partial log if validation or writing fails.
        with report_path.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
        os.link(temporary, output_path)
        temporary.unlink()
        print(f"Saved {len(array)} reconstructed pressures: {output_path}", flush=True)
        return output_path
    except BaseException:
        print(f"Pressure reconstruction stopped; partial data retained at {temporary}", flush=True)
        raise


# COLVAR and independent-bias analysis


R_KJ_MOL_K = 0.00831446261815324


def analyze_fes(config):
    """Report basin thermodynamics only when both basin ranges were supplied."""
    from os import PathLike
    from matmalib import mlmd
    from matmalib._mlmd_analysis import _protect_inputs
    from matmalib._mlmd_analysis_core import save_results, validate_states

    if (config.reactant is None) != (config.product is None):
        raise ValueError("Supply both reactant and product ranges, or leave both None.")
    if config.reactant is not None:
        validate_states(config.reactant, config.product)

    directory = Path(config.output_dir).expanduser().resolve() if config.output_dir is not None else None
    if config.plot and directory is None:
        raise ValueError("File/plot output requires output_dir.")
    names = ("free_energy.csv", "free_energy_smoothed.csv", "summary.json", "free_energy.png")
    if directory is not None:
        if not config.overwrite and any((directory / name).exists() for name in names):
            raise FileExistsError("Analysis output exists; choose a new directory or set overwrite=True.")
        colvar_paths = ([config.colvar] if isinstance(config.colvar, (str, PathLike))
                        else list(config.colvar or []))
        _protect_inputs(directory, names,
                        [config.hills, config.fes_file, config.plumed_input, *colvar_paths])

    # Remove inferred basins before writing results unless ranges were supplied.
    data = mlmd().analyze_metadynamics(replace(config, output_dir=None, plot=False))
    data.basins_requested = config.reactant is not None and config.product is not None
    if not data.basins_requested:
        basin_prefixes = ("basin_", "reactant_", "product_", "delta_g_", "eyring_proxy_",
                          "barrier_", "transition_state_", "log_population_ratio_")
        data.summary = {key: value for key, value in data.summary.items()
                        if not key.startswith(basin_prefixes)}
        data.summary["basin_assignment"] = "not_requested"
        automatic_warning_prefixes = (
            "Basin ranges are inferred geometrically;",
            "reactant minimum touches a basin grid boundary;",
            "product minimum touches a basin grid boundary;",
            "Unsampled bins between minima: barrier and Eyring rate are unresolved.",
            "No interior barrier is resolved between the two basin minima.",
            "Eyring proxy assumes the projected barrier is an activation free energy;",
        )
        data.summary["warnings"] = [warning for warning in data.summary["warnings"]
                                    if not warning.startswith(automatic_warning_prefixes)]
        data.warnings = data.summary["warnings"]

    if directory is not None:
        # PLUMED input may resolve additional source paths during analysis.
        sources = [item["file"] for item in data.summary["inputs"]]
        sources.append(data.summary.get("bias_reconstruction", {}).get("hills_file"))
        _protect_inputs(directory, names, sources)
        save_results(directory, data.summary, data.profile, data.cv, data.cv_unit,
                     plot=config.plot, smooth_window=config.smooth_window)
        data.output_dir = directory
        data.path = str(directory)
    return data


def read_colvar(path):
    """Read a PLUMED COLVAR table while enforcing a consistent FIELDS header."""
    import numpy as np

    path = Path(path)
    fields = None
    with path.open() as stream:
        for line in stream:
            if line.startswith("#! FIELDS "):
                current = line.split()[2:]
                if fields is not None and current != fields:
                    raise ValueError("COLVAR contains changing FIELDS headers")
                fields = current
    if not fields or len(set(fields)) != len(fields):
        raise ValueError("COLVAR requires a unique #! FIELDS header")
    rows = np.loadtxt(path, comments="#", ndmin=2)
    if rows.shape[1] != len(fields):
        raise ValueError("COLVAR column count disagrees with its FIELDS header")
    return {name: rows[:, index] for index, name in enumerate(fields)}


def _cv_metadata(cv_specs):
    if not isinstance(cv_specs, Sequence) or isinstance(cv_specs, (str, bytes)) or len(cv_specs) != 2:
        raise ValueError("Two ordered CV specifications are required")
    metadata = []
    for original in cv_specs:
        if not isinstance(original, Mapping):
            raise TypeError("Each CV specification must be a mapping")
        label = original.get("label")
        kind = str(original.get("type", "")).upper()
        if not isinstance(label, str) or not label or kind not in {"DISTANCE", "ANGLE", "TORSION"}:
            raise ValueError("Each CV needs a label and DISTANCE, ANGLE, or TORSION type")
        unit = "nm" if kind == "DISTANCE" else "rad"
        if original.get("unit", unit) != unit:
            raise ValueError(f"{label} must use {unit}")
        metadata.append(dict(label=label, type=kind, unit=unit,
                             grid_min=original.get("grid_min"), grid_max=original.get("grid_max")))
    if metadata[0]["label"] == metadata[1]["label"]:
        raise ValueError("CV labels must be distinct")
    return metadata


def _cv_grid(metadata, coordinates, bins, ranges):
    import numpy as np

    if isinstance(bins, Integral) and not isinstance(bins, bool):
        bins = (int(bins), int(bins))
    if not isinstance(bins, Sequence) or len(bins) != 2 or any(
            isinstance(value, bool) or not isinstance(value, Integral) or value <= 0 for value in bins):
        raise ValueError("bins must be a positive integer or two positive integers")
    ranges = (None, None) if ranges is None else ranges
    if not isinstance(ranges, Sequence) or len(ranges) != 2:
        raise ValueError("ranges must contain two bounds pairs or None values")
    edges = []
    for index, (spec, requested) in enumerate(zip(metadata, ranges)):
        if spec["type"] == "TORSION":
            if requested is not None and not np.allclose(requested, [-np.pi, np.pi], rtol=0, atol=1e-12):
                raise ValueError("TORSION free energies require the complete periodic range [-pi, pi]")
            bounds = (-np.pi, np.pi)
        elif requested is not None:
            bounds = requested
        elif spec["grid_min"] is not None and spec["grid_max"] is not None:
            bounds = (spec["grid_min"], spec["grid_max"])
        elif spec["type"] == "ANGLE":
            bounds = (0.0, np.pi)
        else:
            low, high = float(coordinates[:, index].min()), float(coordinates[:, index].max())
            if low == high:
                padding = max(abs(low) * 0.01, 0.001)
                low, high = max(0.0, low - padding), high + padding
            bounds = (low, high)
        if not isinstance(bounds, Sequence) or len(bounds) != 2:
            raise ValueError(f"{spec['label']} needs a pair of range limits")
        lower, upper = map(float, bounds)
        if not np.isfinite([lower, upper]).all() or lower >= upper:
            raise ValueError(f"Invalid FES range for {spec['label']}")
        if spec["type"] == "DISTANCE" and lower < 0:
            raise ValueError("DISTANCE ranges cannot be negative")
        if spec["type"] == "ANGLE" and (lower < 0 or upper > np.pi):
            raise ValueError("ANGLE ranges must lie within [0, pi]")
        edges.append(np.linspace(lower, upper, int(bins[index]) + 1))
    return tuple(edges)


def _relative_weights(rbias, beta):
    import numpy as np

    if not len(rbias):
        return np.empty(0), None
    maximum = float(np.max(rbias))
    # Finite extreme values can overflow their subtraction towards -inf. Those
    # weights correctly underflow to zero; the maximum always retains weight 1.
    with np.errstate(over="ignore", under="ignore", invalid="raise"):
        weights = np.exp((rbias - maximum) * beta)
    return weights, maximum


def _ess(weights):
    import numpy as np

    if not len(weights):
        return 0.0
    return float(weights.sum() ** 2 / np.dot(weights, weights))


def _free_energy(density, thermal_energy):
    import numpy as np

    result = np.full(density.shape, np.inf, dtype=float)
    positive = density > 0
    if positive.any():
        result[positive] = -thermal_energy * np.log(density[positive])
        result[positive] -= result[positive].min()
    return result


def _reweighted_surface(coordinates, rbias, edges, beta, thermal_energy):
    import numpy as np

    in_grid = np.ones(len(coordinates), dtype=bool)
    for index, edge in enumerate(edges):
        in_grid &= (coordinates[:, index] >= edge[0]) & (coordinates[:, index] <= edge[-1])
    all_weights, _ = _relative_weights(rbias, beta)
    weights, reference = _relative_weights(rbias[in_grid], beta)
    selected = coordinates[in_grid]
    counts = np.histogram2d(selected[:, 0], selected[:, 1], bins=edges)[0].astype(np.int64)
    weighted_counts = np.histogram2d(selected[:, 0], selected[:, 1], bins=edges, weights=weights)[0]
    total = float(weighted_counts.sum())
    probability = weighted_counts / total if total > 0 else np.zeros_like(weighted_counts)
    widths = tuple(np.diff(edge) for edge in edges)
    density = probability / (widths[0][:, None] * widths[1][None, :])
    marginals = []
    for index in range(2):
        marginal_probability = probability.sum(axis=1 - index)
        marginal_density = marginal_probability / widths[index]
        marginals.append(dict(probability=marginal_probability, density=marginal_density,
                              free_energy=_free_energy(marginal_density, thermal_energy)))
    diagnostics = dict(
        samples=int(len(coordinates)), samples_in_grid=int(in_grid.sum()),
        samples_outside_grid=int((~in_grid).sum()),
        outside_weight_fraction=(float(all_weights[~in_grid].sum() / all_weights.sum())
                                 if len(all_weights) else 0.0),
        weight_ESS_all=_ess(all_weights), weight_ESS_in_grid=_ess(weights),
        occupied_bins=int(np.count_nonzero(counts)), empty_bins=int(np.count_nonzero(counts == 0)),
        zero_weight_bins=int(np.count_nonzero(weighted_counts == 0)),
        relative_weight_reference_kj_mol=reference,
    )
    return dict(counts=counts, weighted_counts=weighted_counts, probability=probability,
                density=density, free_energy=_free_energy(density, thermal_energy),
                marginals=tuple(marginals), diagnostics=diagnostics)


def _hill_history(path, label):
    import numpy as np

    path = Path(path)
    columns = ["time", label, f"sigma_{label}", "height", "biasf"]
    # PLUMED can leave an empty file when every deposition was paused.
    with path.open() as stream:
        for line in stream:
            if line.startswith("#! FIELDS ") and line.split()[2:] != columns:
                raise ValueError(f"Expected a scalar {label} HILLS history in {path}")
            if line.strip() and not line.startswith("#"):
                break
        else:
            return {name: np.empty(0) for name in columns}
    table = read_colvar(path)
    if list(table) != columns or not all(np.isfinite(table[key]).all() for key in columns):
        raise ValueError(f"Invalid scalar {label} HILLS history in {path}")
    if np.any(np.diff(table["time"]) <= 0):
        raise ValueError(f"HILLS times must strictly increase in {path}")
    return table


def _cv_display_units(spec):
    import numpy as np

    return (10.0, "Å") if spec["type"] == "DISTANCE" else (180 / np.pi, "°")


def _static_fes(result, window, temperature, extra_biases):
    import numpy as np

    if extra_biases:
        raise ValueError(f"Static reweighting requires accounting for additional bias columns {extra_biases}")
    if temperature is None or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Static FES requires a finite positive temperature_K")
    bounds = np.asarray(window, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError("static_window_ps must contain an increasing pair of finite times")
    lo, hi = bounds
    time = result["time"]
    if lo < time[0] or hi > time[-1]:
        raise ValueError("Static window must be within the selected COLVAR time range")
    keep = (time >= lo) & (time <= hi)
    for label, table in result["hills"].items():
        deposited = table["time"]
        # HILLS times have full precision, while standard PRINT times round to six decimals.
        # Treat a deposit indistinguishable from a boundary as an endpoint and omit
        # any samples that could coincide with it on either side of that boundary.
        near_start = np.isclose(deposited, lo, atol=5.01e-7, rtol=0)
        near_end = np.isclose(deposited, hi, atol=5.01e-7, rtol=0)
        if np.any((deposited > lo) & (deposited < hi) & ~near_start & ~near_end):
            raise ValueError(f"{label} deposited a hill inside the requested static window")
        if near_start.any():
            keep &= time > deposited[near_start].max() + 5.01e-7
        if near_end.any():
            keep &= time < deposited[near_end].min() - 5.01e-7
    if keep.sum() < 2:
        raise ValueError("Static FES requires at least two saved samples between hill updates")
    # Under a fixed additive bias V(s1,s2) = V1(s1) + V2(s2), the target
    # density is proportional to the biased density times exp(beta * V).
    # A single constant normalizer cancels within this equilibrated window.
    thermal_energy = R_KJ_MOL_K * temperature
    surface = _reweighted_surface(result["coordinates"][keep], result["total_bias"][keep],
                       result["edges"], 1 / thermal_energy, thermal_energy)
    surface.update(cv_specs=result["specs"], edges=result["edges"], energy_unit="kJ/mol",
                   centers=tuple((e[1:] + e[:-1]) / 2 for e in result["edges"]),
                   title="Joint free energy from a fixed-bias window")
    if np.count_nonzero(surface["weighted_counts"]) < 2:
        raise ValueError("Static FES needs samples with nonzero weight in at least two joint bins")
    surface["diagnostics"].update(
        window_ps=bounds.tolist(), retained_time_ps=[float(time[keep][0]), float(time[keep][-1])],
        temperature_K=float(temperature), energy_unit="kJ/mol",
        method="Equilibrium static-bias reweighting using exp((V1+V2)/(RT))",
        assumption="The selected segment equilibrated under the fixed total bias before sampling.",
        selection="Choosing a window because its trajectory stayed in a pause region can bias the populations.",
        uncertainty="Weight ESS excludes time correlation. Equilibration and convergence require independent checks.",
    )
    return surface


def analyze_independent_biases(colvar, cv_specs, *, hills_paths, pause_by_cv=None, start_ps=0.0,
                               bins=(80, 80), output_dir=None, static_window_ps=None,
                               temperature_K=None, metad_label="metad", overwrite=False):
    """Analyze two independent scalar bias histories with paired, same-frame COLVAR samples.

    CV specifications use normalized PLUMED units (nm and rad). The default joint map
    counts observed frames. Set static_window_ps only for a segment independently judged
    equilibrated under a fixed bias. Prefer an intentionally frozen sampling phase.
    Selecting a naturally paused segment by its CV values can bias the estimate.
    Both complete HILLS histories must cover that COLVAR.
    A deposit at a window endpoint excludes its coincident COLVAR sample.
    """
    import numpy as np

    inputs = {Path(path).resolve() for path in hills_paths.values()}
    if isinstance(colvar, (str, Path)):
        inputs.add(Path(colvar).resolve())
        colvar = read_colvar(colvar)
    specs = _cv_metadata(cv_specs)
    labels = [s["label"] for s in specs]
    if set(hills_paths) != set(labels):
        raise ValueError(f"Supply one HILLS path for each CV in {labels}")
    rules = pause_by_cv or {}
    if set(rules) - set(labels):
        raise ValueError("Pause rule names must match the independent CVs")
    time = np.asarray(colvar["time"], dtype=float)
    if (not np.isfinite(start_ps) or time.ndim != 1 or not len(time)
            or not np.isfinite(time).all() or np.any(np.diff(time) <= 0)):
        raise ValueError("Expected strictly increasing finite COLVAR times and a finite start_ps")
    first = time.searchsorted(start_ps)
    if first == len(time):
        raise ValueError("No COLVAR samples after the requested start")

    def column(name):
        if name not in colvar:
            raise ValueError(f"Missing independent-bias COLVAR column {name}")
        values = np.asarray(colvar[name], dtype=float)
        if values.shape != time.shape or not np.isfinite(values[first:]).all():
            raise ValueError(f"Invalid COLVAR column {name}")
        return values[first:]

    sampled = time[first:]
    biases, pauses, hills, components = {}, {}, {}, {}
    coordinates = np.column_stack([column(label) for label in labels])
    for i, spec in enumerate(specs):
        label = spec["label"]
        coordinate = coordinates[:, i]
        if spec["type"] == "TORSION":
            coordinate[:] = (coordinate + np.pi) % (2 * np.pi) - np.pi
        elif spec["type"] == "ANGLE":
            if np.any((coordinate < -5e-7) | (coordinate > np.pi + 5e-7)):
                raise ValueError(f"Angle outside [0, pi] in {label}")
            np.clip(coordinate, 0, np.pi, out=coordinate)
        elif np.any(coordinate < 0):
            raise ValueError(f"Negative distance in {label}")
        biases[label] = column(f"{metad_label}_{label}.bias")
        hit_label = f"nb_hit_{label}"
        if rules.get(label) is not None or hit_label in colvar:
            hit = column(hit_label)
            if not np.isin(hit, [0., 1.]).all():
                raise ValueError(f"Pause indicator {hit_label} must be zero or one")
            pauses[label] = hit.astype(bool)
        history = hills[label] = _hill_history(hills_paths[label], label)
        event_time = history["time"]
        in_range = (event_time >= sampled[0] - 5.01e-7) & (event_time <= sampled[-1] + 5.01e-7)
        components[label] = dict(
            cv_type=spec["type"], cv_unit=spec["unit"],
            sampled_range=[float(coordinate.min()), float(coordinate.max())],
            bias_range_kj_mol=[float(biases[label].min()), float(biases[label].max())],
            hills_file=str(hills_paths[label]), hills_total=len(event_time),
            hills_in_window=int(in_range.sum()),
            first_hill_ps=float(event_time[0]) if len(event_time) else None,
            last_hill_ps=float(event_time[-1]) if len(event_time) else None,
            pause_rule=rules.get(label),
            paused_samples=int(pauses[label].sum()) if label in pauses else 0,
        )
        components[label]["paused_sample_fraction"] = components[label]["paused_samples"] / len(sampled)
    total = biases[labels[0]] + biases[labels[1]]
    if f"{metad_label}_total" in colvar and not np.allclose(
            column(f"{metad_label}_total"), total, atol=1.51e-6, rtol=1e-12):
        raise ValueError("Printed total bias disagrees with the sum of the independent biases")
    # Occupancy covers every selected frame, including excursions beyond a configured bias grid.
    domains = [dict(spec, grid_min=None, grid_max=None) for spec in specs]
    edges = _cv_grid(domains, coordinates, bins, None)
    counts = np.histogram2d(coordinates[:, 0], coordinates[:, 1], bins=edges)[0].astype(np.int64)
    summary = dict(method="Biased joint occupancy of paired COLVAR samples", samples=len(sampled),
                   time_range_ps=[float(sampled[0]), float(sampled[-1])], components=components,
                   occupied_bins=int(np.count_nonzero(counts)), grid_shape=list(counts.shape))
    expected = {f"{metad_label}_{label}.bias" for label in labels}
    extra = sorted(name for name in colvar if name.endswith(".bias") and name not in expected)
    result = dict(summary=summary, specs=specs, coordinates=coordinates, time=sampled, biases=biases,
                  extra_bias_columns=extra,
                  total_bias=total, pauses=pauses, hills=hills, counts=counts, edges=edges, artifacts={})
    if static_window_ps is not None:
        result["static_fes"] = _static_fes(result, static_window_ps, temperature_K, extra)
        summary["static_fes"] = result["static_fes"]["diagnostics"]
    if output_dir is not None:
        _save_independent_analysis(result, Path(output_dir), overwrite, inputs)
    return result


def _occupancy_plot(result):
    import numpy as np
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    display_edges = []
    labels = []
    for spec, edges in zip(result["specs"], result["edges"]):
        scale, unit = _cv_display_units(spec)
        labels.append(f"{spec['label']} ({unit})")
        display_edges.append(edges * scale)
    artist = ax.pcolormesh(*display_edges, np.ma.masked_equal(result["counts"].T, 0), shading="flat", cmap="viridis")
    fig.colorbar(artist, ax=ax, label="Saved frames")
    ax.set(xlabel=labels[0], ylabel=labels[1], title="Biased joint occupancy")
    return fig


def plot_independent_biases(result):
    """Return figures for the two bias histories and paired sample occupancy."""
    import matplotlib.pyplot as plt

    time = result["time"]
    fig, panels = plt.subplots(4, 2, figsize=(12, 9), sharex=True, layout="constrained")
    for i, spec in enumerate(result["specs"]):
        label = spec["label"]
        scale, unit = _cv_display_units(spec)
        column = panels[:, i]
        plot_trace(column[0], time, result["coordinates"][:, i] * scale,
                   period=360 if spec["type"] == "TORSION" else None)
        column[0].set(title=label, ylabel=f"Coordinate ({unit})")
        plot_trace(column[1], time, result["biases"][label])
        column[1].set_ylabel("Bias (kJ/mol)")
        if label in result["pauses"]:
            plot_trace(column[2], time, result["pauses"][label].astype(float), drawstyle="steps-post")
            column[2].set_yticks([0, 1], ["Active", "Paused"])
            column[2].set_ylim(-.2, 1.2)
        else:
            column[2].text(.5, .5, "Continuous deposition schedule", ha="center", va="center",
                           transform=column[2].transAxes)
            column[2].set_yticks([])
        history = result["hills"][label]
        keep = (history["time"] >= time[0] - 5.01e-7) & (history["time"] <= time[-1] + 5.01e-7)
        column[3].plot(history["time"][keep], history["height"][keep], ".", markersize=3)
        column[3].set(ylabel="HILLS height (kJ/mol)", xlabel="Time (ps)")
    return fig, _occupancy_plot(result)


def _save_independent_analysis(result, directory, overwrite, inputs):
    import numpy as np
    import matplotlib.pyplot as plt

    names = dict(summary="summary.json", occupancy_grid="biased_occupancy.npz",
                 diagnostics_plot="independent_biases.png", occupancy_plot="biased_occupancy.png")
    static_names = dict(static_fes_grid="static_fes.npz", static_fes_plot="static_fes.png")
    destinations = [directory / name for name in (*names.values(), *static_names.values())]
    if any(path.resolve() in inputs for path in destinations):
        raise ValueError("Analysis output would replace an input file")
    if not overwrite and any(path.exists() for path in destinations):
        raise FileExistsError(f"Independent-bias analysis output exists in {directory}")
    if "static_fes" in result:
        names.update(static_names)
    directory.mkdir(exist_ok=True, parents=True)
    grid = dict(x_edges=result["edges"][0], y_edges=result["edges"][1],
                labels=[spec["label"] for spec in result["specs"]],
                units=[spec["unit"] for spec in result["specs"]])
    # Finish every artifact before replacing previous results. Publish the summary
    # last so a reader can use it to identify the current set of artifacts.
    with TemporaryDirectory(dir=directory) as temporary:
        staged = {key: Path(temporary) / name for key, name in names.items()}
        np.savez_compressed(staged["occupancy_grid"], **grid, counts=result["counts"])
        diag, occ = plot_independent_biases(result)
        figures = [(diag, staged["diagnostics_plot"]), (occ, staged["occupancy_plot"])]
        try:
            if "static_fes" in result:
                surface = result["static_fes"]
                np.savez_compressed(staged["static_fes_grid"], **grid, counts=surface["counts"],
                                    probability=surface["probability"], free_energy_kj_mol=surface["free_energy"])
                fig, _ = _plot_surface(surface, degrees=True)
                figures.append((fig, staged["static_fes_plot"]))
            for fig, path in figures:
                fig.savefig(path, dpi=150)
        finally:
            for fig, _ in figures:
                plt.close(fig)
        summary = {**result["summary"], "artifacts": names}
        staged["summary"].write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        for key, path in staged.items():
            if key != "summary":
                path.replace(directory / names[key])
        if overwrite and "static_fes" not in result:
            for name in static_names.values():
                (directory / name).unlink(missing_ok=True)
        staged["summary"].replace(directory / names["summary"])
    result["artifacts"] = {key: directory / name for key, name in names.items()}


def reweighted_joint_fes(independent, reweighting, directory, *, temperature_K, energy_unit="kcal/mol"):
    """Compute and save the weighted numerical grid; return it for matmalib.Plot.fes."""
    import numpy as np
    from matmalib import mlmd

    time, weights = reweighting["time_ps"], reweighting["weights"]
    if not np.array_equal(time, independent["time"]) or not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError("The joint FES needs positive weights on the same COLVAR frames.")
    fitted_temperature = reweighting["diagnostics"].get("temperature_K", temperature_K)
    if not np.isclose(fitted_temperature, temperature_K):
        raise ValueError("Use the same temperature to fit the frame weights and convert them to free energy")
    specs, edges = independent["specs"], independent["edges"]
    # matmalib accepts a column in kJ/mol whose Boltzmann exponential gives each frame's weight.
    column = "wham_log_weight_kj_mol"
    table = {s["label"]: independent["coordinates"][:, i] for i, s in enumerate(specs)}
    table.update(time=time, **{column: R_KJ_MOL_K * temperature_K * np.log(weights)})
    result = mlmd.analyze_two_cv(
        table, specs, temperature_K=temperature_K, energy_unit=energy_unit, bias_column=column,
        bins=[len(e) - 1 for e in edges], ranges=[(e[0], e[-1]) for e in edges],
        start_ps=time[0], window_ends_ps=[time[-1]])
    result["title"] = "Joint free energy from HILLS-reweighted populations"

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        stage = Path(temp)
        np.savez_compressed(stage / "joint_fes.npz", x_edges=edges[0], y_edges=edges[1],
                            labels=[s["label"] for s in specs], units=[s["unit"] for s in specs],
                            counts=result["counts"], probability=result["probability"],
                            free_energy=result["free_energy"], energy_unit=energy_unit,
                            temperature_K=temperature_K)
        np.savez_compressed(stage / "frame_weights.npz", time_ps=time, weights=weights)
        (stage / "reweighting.json").write_text(
            json.dumps(reweighting["diagnostics"], indent=2, allow_nan=False) + "\n")
        for name in ("joint_fes.npz", "frame_weights.npz", "reweighting.json"):
            (stage / name).replace(directory / name)
    return result


# HILLS profiles and frame weights


MAX_GRID_POINTS = 2_000_000


def _plumed_path(value):
    result = Path(value).expanduser().resolve()
    if any(character.isspace() or character in ",#\"'{};" for character in str(result)):
        raise ValueError("PLUMED paths must not contain whitespace, commas, quotes, or delimiters")
    return result


def _plumed_header(path) -> tuple[list[str], dict[str, str], list[str]]:
    path = Path(path)
    fields: list[str] = []
    settings: dict[str, str] = {}
    first_row: list[str] = []
    with path.open() as stream:
        for line in stream:
            if line.startswith("#! FIELDS "):
                fields = line.split()[2:]
            elif line.startswith("#! SET "):
                words = line.split(maxsplit=3)
                if len(words) == 4:
                    settings[words[2]] = words[3].strip()
            elif line.strip() and not line.startswith("#"):
                first_row = line.split()
                break
    if not fields or len(set(fields)) != len(fields) or not first_row:
        raise ValueError(f"{path.name} requires a unique FIELDS header and at least one data row")
    if len(first_row) != len(fields):
        raise ValueError(f"{path.name}: first data row does not match its FIELDS header")
    return fields, settings, first_row


def _sum_hills(hills, outfile, minimum, maximum, bins):
    """Run PLUMED's native command-line tool in the current process."""
    import numpy as np
    import plumed

    arguments = (f"plumed sum_hills --hills {hills} --outfile {outfile} --bin {bins} "
                 f"--min {minimum} --max {maximum} --mintozero --fmt %.12g")
    engine = plumed.Plumed()
    status = np.zeros(1, dtype=np.intc)
    try:
        engine.cmd("CLTool setArgvLine", arguments)
        engine.cmd("CLTool run", status)
    finally:
        engine.finalize()
    if int(status[0]) != 0 or not outfile.is_file():
        raise RuntimeError(f"PLUMED sum_hills failed with status {int(status[0])}")


def reconstruct_independent_hills(result, *, output_dir, bins=80, energy_unit="kcal/mol",
                                  overwrite=False):
    """Plot one native sum_hills profile per independent scalar METAD history.

    Expects the result of analyze_independent_biases. All deposited hills contribute.
    DAT files retain PLUMED units. The returned figure uses Å and degrees.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matmalib import Data, Plot

    if isinstance(bins, bool) or not isinstance(bins, Integral) or bins < 2:
        raise ValueError("Use at least two integer grid bins per profile")
    if energy_unit not in {"kJ/mol", "kcal/mol"}:
        raise ValueError("energy_unit must be kJ/mol or kcal/mol")
    directory = _plumed_path(output_dir)
    specs = result["specs"]
    components = result["summary"]["components"]
    outputs = {}
    for spec in specs:
        label = spec["label"]
        name = f"hills_fes_{label}.dat"
        if Path(name).name != name:
            raise ValueError(f"CV label {label!r} cannot be used in a grid filename")
        outputs[f"grid_{label}"] = directory / name
    outputs.update(plot=directory / "hills_fes_profiles.png", metadata=directory / "hills_fes_profiles.json")
    sources = {Path(components[s["label"]]["hills_file"]).resolve() for s in specs}
    if sources.intersection(path.resolve() for path in outputs.values()):
        raise ValueError("HILLS inputs must be separate from profile outputs")
    if not overwrite and any(path.exists() for path in outputs.values()):
        raise FileExistsError(f"HILLS profile outputs already exist in {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    metadata = dict(method="PLUMED sum_hills --mintozero for each independent METAD action",
                    interpretation="Each profile reconstructs one deposited bias. Independent, conditionally "
                                   "deposited hills alone do not determine a coupled equilibrium free-energy surface.",
                    plot_function="matmalib.Plot.fes_1d", plot_energy_unit=energy_unit,
                    grid_energy_unit="kJ/mol", components={})
    profiles = {}
    fig, axes = plt.subplots(1, len(specs), figsize=(5.2 * len(specs), 3.6), squeeze=False,
                             layout="constrained")
    try:
        fig.suptitle("HILLS-derived free-energy profiles of the independent biases")
        with tempfile.TemporaryDirectory(dir=directory, prefix=".hill_profiles_") as tmp:
            stage = Path(tmp)
            for spec, edges, ax in zip(specs, result["edges"], axes[0], strict=True):
                label = spec["label"]
                source = Path(components[label]["hills_file"]).resolve()
                snapshot = stage / "HILLS"
                snapshot.write_bytes(source.read_bytes())
                history = _hill_history(snapshot, label)
                if any(not np.array_equal(values, result["hills"][label][key]) for key, values in history.items()):
                    raise ValueError(f"{source.name} changed since the independent bias analysis")
                count = len(history["time"])
                grid_file = stage / outputs[f"grid_{label}"].name
                periodic = spec["type"] == "TORSION"
                scale, display_unit = _cv_display_units(spec)
                if count:
                    _, settings, _ = _plumed_header(snapshot)
                    if (f"min_{label}" in settings) != periodic or (f"max_{label}" in settings) != periodic:
                        raise ValueError(f"{source.name} periodicity does not match {label}")
                    if np.any(history[f"sigma_{label}"] <= 0) or np.any(history["biasf"] <= 1):
                        raise ValueError(f"Expected positive widths and well-tempered hills for {label}")
                    low, high = ("-pi", "pi") if periodic else (f"{edges[0]:.17g}", f"{edges[-1]:.17g}")
                    _sum_hills(snapshot, grid_file, low, high, int(bins))
                    fields, settings, _ = _plumed_header(grid_file)
                    rows = np.loadtxt(grid_file, ndmin=2)
                    if (fields[:2] != [label, "file.free"] or len(rows) != int(settings[f"nbins_{label}"])
                            or not np.isfinite(rows).all() or np.any(np.diff(rows[:, 0]) <= 0)):
                        raise ValueError(f"Invalid reconstructed FES grid for {label}")
                    x, energy = rows[:, 0], rows[:, 1]
                    profiles[label] = dict(x=x, free_energy_kj_mol=energy)
                    if periodic:
                        x = np.append(x, x[0] + 2 * np.pi)
                        energy = np.append(energy, energy[0])
                    data = Data(path=str(source), x=x * scale, free_energy=energy,
                                cv=label.capitalize(), cv_unit=display_unit, energy_unit="kJ/mol")
                    Plot().fes_1d(data, ax=ax, smooth_window=0, show_basins=False, energy_unit=energy_unit)
                    ax.set_xlim(data.x[0], data.x[-1])
                    if periodic:
                        ax.set_xticks([-180, -90, 0, 90, 180])
                else:
                    grid_file.write_text(f"#! FIELDS {label} file.free\n")
                    profiles[label] = dict(x=np.array([]), free_energy_kj_mol=np.array([]))
                    ax.text(.5, .5, "No hills deposited", transform=ax.transAxes, ha="center")
                    ax.set(xlabel=f"{label.capitalize()} [{display_unit}]", ylabel=f"Relative free energy [{energy_unit}]")
                metadata["components"][label] = dict(source=str(source), sha256=sha256(snapshot),
                    hills=count, periodic=periodic, grid_cv_unit=spec["unit"],
                    sampled_range=components[label]["sampled_range"], grid_file=grid_file.name)
            fig.savefig(stage / outputs["plot"].name, dpi=200)
            (stage / outputs["metadata"].name).write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
            for path in outputs.values():
                staged = stage / path.name
                if overwrite:
                    staged.replace(path)
                else:
                    path.hardlink_to(staged)
    except Exception:
        plt.close(fig)
        raise
    return dict(figure=fig, profiles=profiles, artifacts=outputs, metadata=metadata)


def normalized_colvar_weights(colvar, temperature_K, start_ps=0.0):
    """Recover weights for older runs that recorded the normalized joint bias."""
    import numpy as np

    if not np.isfinite(temperature_K) or temperature_K <= 0 or not np.isfinite(start_ps):
        raise ValueError("Expected a positive temperature and finite start time")
    if any(name.endswith(".bias") and name != "metad.bias" for name in colvar):
        raise ValueError("The normalized joint bias must account for every bias")
    times = np.asarray(colvar["time"], dtype=float)
    bias = np.asarray(colvar["metad.rbias"], dtype=float)
    if (times.ndim != 1 or times.shape != bias.shape or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError("Expected matching arrays on increasing COLVAR times")
    keep = times >= start_ps
    if not keep.any() or not np.isfinite(bias[keep]).all():
        raise ValueError("Expected finite normalized biases on the selected time interval")
    weights, _ = _relative_weights(bias[keep], 1 / (R_KJ_MOL_K * temperature_K))
    return {"time_ps": times[keep], "weights": weights / weights.sum(),
            "diagnostics": {"method": "Recorded normalized metadynamics bias (metad.rbias)"}}


def _kernel_type(path, label, kind):
    import numpy as np

    metadata = {}
    with Path(path).open() as stream:
        for line in stream:
            fields = line.split()
            if fields[:2] == ["#!", "SET"] and len(fields) == 4:
                key, value = fields[2:]
                if metadata.setdefault(key, value) != value:
                    raise ValueError(f"Changing HILLS metadata for {label}: {key}")
    kernel = metadata.get("kerneltype")
    if kernel not in {"stretched-gaussian", "gaussian"} or metadata.get("multivariate") != "false":
        raise ValueError(f"{label} requires scalar Gaussian HILLS with a known kerneltype")
    bounds = [metadata.get(f"{side}_{label}") for side in ("min", "max")]
    declared_periodic = metadata.get(f"periodic_{label}")
    if declared_periodic is not None and declared_periodic != ("true" if kind == "TORSION" else "false"):
        raise ValueError(f"Unexpected periodicity in {label} HILLS")
    if kind == "TORSION":
        pi = {"pi": np.pi, "+pi": np.pi, "-pi": -np.pi}
        if None in bounds or not np.allclose([float(pi.get(v, v)) for v in bounds],
                                             [-np.pi, np.pi], rtol=0, atol=1e-6):
            raise ValueError(f"{label} HILLS must declare the periodic range [-pi, pi]")
    elif any(v is not None for v in bounds):
        raise ValueError(f"Unexpected periodic HILLS for {kind} {label}")
    return kernel


def _potential(points, centers, sigmas, heights, periodic, kernel):
    """Per-point, per-hill bias energies in kJ/mol, matching scalar PLUMED METAD."""
    import numpy as np

    delta = points[:, None] - centers
    if periodic:
        delta = (delta + np.pi) % (2 * np.pi) - np.pi
    half_squared = 0.5 * (delta / sigmas) ** 2
    profile = np.exp(-half_squared)
    if kernel == "stretched-gaussian":
        tail = np.exp(-6.25)
        profile = (profile - tail) / (1 - tail)
    return heights * np.where(half_squared < 6.25, profile, 0.)


def _bias_exposure(grid, state_starts, applied_at, coordinate, recorded, hills, spec, kernel, rt):
    """Accumulate the exposure on a CV grid and verify energies against COLVAR."""
    import numpy as np

    label = spec["label"]
    centers = hills[label]
    sigmas = hills[f"sigma_{label}"]
    gamma = hills["biasf"]
    if (np.any(sigmas <= 0) or np.any(gamma <= 1) or np.any(hills["height"] < 0)
            or (len(gamma) and not np.allclose(gamma, gamma[0]))):
        raise ValueError(f"{label} requires positive sigma and well-tempered HILLS with a constant bias factor")
    heights = hills["height"] * (gamma - 1) / gamma
    periodic = spec["type"] == "TORSION"

    # Verify the pre-deposition convention at updates and test samples throughout the run.
    edge = applied_at[(applied_at > 0) & (applied_at < len(coordinate))]
    even = np.linspace(0, len(coordinate) - 1, min(len(coordinate), 4096), dtype=int)
    check = np.unique(np.r_[even, edge - 1, edge])
    error = 0.
    for start in range(0, len(check), 128):
        rows = check[start:start + 128]
        predicted = np.zeros(len(rows))
        for h in range(0, len(heights), 256):
            section = slice(h, h + 256)
            v = _potential(coordinate[rows], centers[section], sigmas[section],
                           heights[section], periodic, kernel)
            predicted += (v * (applied_at[section] <= rows[:, None])).sum(axis=1)
        error = max(error, float(np.max(np.abs(predicted - recorded[rows]))))
    if error > 0.01:
        raise ValueError(f"{label} HILLS and recorded bias disagree by {error:g} kJ/mol")

    exposure = np.empty((len(state_starts), len(grid)))
    potential = np.zeros(len(grid))
    first = 0
    for state, end in enumerate(np.searchsorted(applied_at, state_starts, side="right")):
        # A selected interval can begin after many earlier depositions.
        for h in range(first, end, 64):
            section = slice(h, min(end, h + 64))
            potential += _potential(grid, centers[section], sigmas[section],
                                    heights[section], periodic, kernel).sum(axis=1)
        # A state-dependent constant cancels against that state's partition function.
        exposure[state] = np.exp(-(potential - potential.min()) / rt)
        first = end
    return exposure, {"kernel": kernel, "hills_in_file": len(centers),
                      "hills_applied_by_last_frame": int(first), "bias_checks": len(check),
                      "biasfactor": float(gamma[0]) if len(gamma) else None,
                      "max_bias_error_kj_mol": error}


def independent_hills_weights(independent, temperature_K, *, bins=None):
    """Return normalized weights on the selected COLVAR times and WHAM diagnostics.

    HILLS and component energies must be in PLUMED kJ/mol, distances in nm and
    angles in radians. A sample at a deposition time sees the previous bias.
    Each occupied joint CV bin shares a weight. Grid resolution defaults to at
    least six bins per minimum hill sigma. The Kish ESS ignores time correlation.
    """
    import numpy as np

    if not np.isfinite(temperature_K) or temperature_K <= 0:
        raise ValueError("Temperature must be finite and positive")
    if independent.get("extra_bias_columns") != []:
        raise ValueError("Reweighting requires knowing and accounting for all additional bias columns")
    specs = independent["specs"]
    time = np.asarray(independent["time"], dtype=float)
    coords = np.asarray(independent["coordinates"], dtype=float)
    if (len(specs) != 2 or time.ndim != 1 or not len(time) or coords.shape != (len(time), 2)
            or not np.isfinite(coords).all() or not np.isfinite(time).all() or (np.diff(time) <= 0).any()):
        raise ValueError("Expected two finite CV traces on matching, strictly increasing COLVAR times")
    histories = [independent["hills"][s["label"]] for s in specs]
    domains = [dict(s, grid_min=None, grid_max=None) for s in specs]
    if bins is None:
        bounds = _cv_grid(domains, coords, (1, 1), None)
        bins = []
        for spec, edges, h in zip(specs, bounds, histories):
            sigmas = h["sigma_" + spec["label"]]
            if len(sigmas) and (not np.isfinite(sigmas).all() or np.min(sigmas) <= 0):
                raise ValueError("HILLS widths must be positive and finite")
            bins.append(max(32, int(np.ceil(6 * (edges[-1] - edges[0]) / sigmas.min()))) if len(sigmas) else 32)
    if isinstance(bins, Integral):
        bins = (bins, bins)
    if (not isinstance(bins, (tuple, list)) or len(bins) != 2
            or not all(isinstance(n, Integral) and not isinstance(n, bool) and n > 0 for n in bins)):
        raise ValueError("bins must contain two positive integers")
    if int(bins[0]) * int(bins[1]) > MAX_GRID_POINTS:
        raise ValueError("WHAM grid is too large; select coarser bins")
    edges = _cv_grid(domains, coords, bins, None)
    rt = R_KJ_MOL_K * temperature_K
    # PLUMED prints six decimal places in COLVAR, but higher precision in HILLS.
    tolerance = min(5.01e-7, np.min(np.diff(time)) / 4) if len(time) > 1 else 5.01e-7
    updates = [np.searchsorted(time, h["time"] + tolerance, side="right") for h in histories]
    starts = np.unique(np.concatenate(([0], *updates)))
    starts = starts[starts < len(time)]
    if len(starts) * sum(map(int, bins)) > 16_000_000:
        raise ValueError("The two WHAM exposure matrices exceed 128 MB. Select a coarser grid.")
    state_counts = np.diff(np.r_[starts, len(time)])
    exposures, diagnostics = [], {}
    for i, (spec, h, applied) in enumerate(zip(specs, histories, updates)):
        label = spec["label"]
        path = independent["summary"]["components"][label]["hills_file"]
        kernel = _kernel_type(path, label, spec["type"]) if len(h["time"]) else None
        centers = (edges[i][1:] + edges[i][:-1]) / 2
        recorded = np.asarray(independent["biases"][label])
        if recorded.shape != time.shape or not np.isfinite(recorded).all():
            raise ValueError(f"Missing or invalid recorded bias for {label}")
        exposure, info = _bias_exposure(centers, starts, applied, coords[:, i], recorded,
                                        h, spec, kernel, rt)
        exposures.append(exposure)
        diagnostics[label] = {"hills_file": str(path), **info}

    counts = np.histogram2d(*coords.T, bins=edges)[0]
    if counts.sum() != len(time):
        raise ValueError("The WHAM grid must cover every selected COLVAR sample")
    observed = counts / counts.sum()
    population = observed.copy()
    occupied = counts > 0
    a, b = exposures
    fractions = state_counts / state_counts.sum()
    convergence = 1e-9
    # Direct einsum contractions avoid oversubscribing the notebook with BLAS threads.
    for iteration in range(1, 10001):
        # exp(-beta(V1 + V2)) factorizes even for strongly correlated CV populations.
        projected = np.einsum("kx,xy->ky", a, population, optimize=False)
        partitions = np.einsum("ky,ky->k", projected, b)
        if not np.all(partitions > 0):
            raise ValueError("WHAM cannot resolve the bias-state partition functions")
        denominator = np.einsum("kx,ky->xy", a, (fractions / partitions)[:, None] * b, optimize=False)
        if not np.all(np.isfinite(denominator[occupied]) & (denominator[occupied] > 0)):
            raise ValueError("WHAM cannot resolve the observed bins at this bias strength")
        updated = np.zeros_like(population)
        updated[occupied] = observed[occupied] / denominator[occupied]
        updated /= updated.sum()
        residual = np.max(np.abs(np.log(updated[occupied]) - np.log(population[occupied])))
        population = updated
        if residual < convergence:
            break
    else:
        raise ValueError("WHAM did not converge in 10000 iterations")

    indices = [np.clip(np.searchsorted(edge, coords[:, i], side="right") - 1, 0, len(edge) - 2)
               for i, edge in enumerate(edges)]
    weights = population[tuple(indices)] / counts[tuple(indices)]
    weights /= weights.sum()
    blocks = np.linspace(time[0], time[-1], 5) if len(time) > 1 else [time[0] - 1, time[0] + 1]
    return dict(time_ps=time, weights=weights, diagnostics={
        "method": "Binned joint WHAM over fixed inter-deposition bias histories",
        "assumption": "Approximate equilibrium within each bias state. Adaptive deposition and short intervals can violate this assumption.",
        "temperature_K": float(temperature_K), "components": diagnostics,
        "samples": len(time), "time_range_ps": [float(time[0]), float(time[-1])],
        "bias_states": len(starts), "grid_bins": list(map(int, bins)),
        "occupied_bins": int(occupied.sum()), "iterations": iteration,
        "convergence_tolerance": convergence, "max_log_population_change": float(residual),
        "median_frames_per_state": float(np.median(state_counts)),
        "weight_ess": float(1 / np.dot(weights, weights)), "weight_ess_note": "Ignores time correlation.",
        "weight_fraction_first_25_ps": float(weights[time < time[0] + 25].sum()),
        "time_block_edges_ps": list(map(float, blocks)),
        "time_block_weight_fractions": np.histogram(time, bins=blocks, weights=weights)[0].tolist(),
    })


# Free-energy figures from saved numerical grids


def energy_contour_levels(lower, upper, interval_kcal_mol, energy_unit):
    """Space contours from lower in kcal/mol steps, retaining the exact display limits."""
    import numpy as np

    if (isinstance(interval_kcal_mol, bool) or not isinstance(interval_kcal_mol, Real)
            or not math.isfinite(interval_kcal_mol) or interval_kcal_mol <= 0):
        raise ValueError("Contour interval must be a finite positive number in kcal/mol.")
    if energy_unit not in ("kcal/mol", "kJ/mol"):
        raise ValueError("Energy unit must be kcal/mol or kJ/mol.")
    lower, upper = float(lower), float(upper)
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        raise ValueError("Contour limits must be finite with lower < upper.")

    step = float(interval_kcal_mol) * (4.184 if energy_unit == "kJ/mol" else 1.0)
    span_in_steps = (upper - lower) / step
    # Matplotlib's BoundaryNorm stores color indices as signed 16-bit integers.
    if not math.isfinite(span_in_steps) or span_in_steps > np.iinfo(np.int16).max:
        raise ValueError("Too many contour bands. Increase the interval or narrow the color range.")
    # Avoid a duplicate upper edge when decimal arithmetic lands just above a multiple.
    bands = max(1, math.ceil(span_in_steps - 4 * math.ulp(span_in_steps)))
    levels = np.empty(bands + 1)
    levels[0], levels[-1] = lower, upper
    if bands > 1:
        levels[1:-1] = lower + step * np.arange(1, bands)
        if np.any(np.diff(levels) <= 0):
            raise ValueError("The contour interval is too small for these energy limits.")
    return levels


def contour_ticks(levels, max_ticks=9):
    """Label selected contour edges, retaining both ends of the color bar."""
    import numpy as np

    stride = max(1, math.ceil((len(levels) - 1) / (max_ticks - 1)))
    ticks = levels[:-1:stride]
    if len(ticks) > 1 and levels[-1] - ticks[-1] < 0.5 * (ticks[1] - ticks[0]):
        ticks = ticks[:-1]
    return np.append(ticks, levels[-1])


def _color_limits(color_range):
    """Validate a display range without clipping or rescaling saved energies."""
    import numpy as np

    if color_range is None:
        return None
    values = np.asarray(color_range)
    if (values.shape != (2,) or values.dtype.kind not in "iuf" or
            not np.isfinite(values).all() or values[0] >= values[1]):
        raise ValueError("color_range needs finite, strictly increasing lower and upper bounds.")
    return tuple(map(float, values))


def _plot_surface(result, *, color_range=None, degrees=False):
    """Draw saved FES data and marginals with the installed matmalib API."""
    import numpy as np
    from matmalib import mlmd

    specs = [dict(s) for s in result["cv_specs"]]
    data = dict(result, cv_specs=specs)
    if degrees:
        # Some matmalib releases only have a distance_unit selector. Change
        # display coordinates in a copy and keep energy and density untouched.
        for key in ("edges", "centers"):
            data[key] = [x if s["type"] == "DISTANCE" else np.rad2deg(x)
                         for s, x in zip(specs, result[key], strict=True)]
        for spec in specs:
            if spec["type"] != "DISTANCE":
                spec["unit"] = "°"
    render = mlmd.plot_two_cv_hills if "axes" in data else mlmd.plot_two_cv
    fig = render(data, distance_unit="angstrom")
    axis = fig.axes[0]
    if degrees:
        for spec, setter in zip(specs, (axis.set_xlabel, axis.set_ylabel)):
            if spec["type"] != "DISTANCE":
                setter(f"{spec['label']} (°)")
    if "title" in data:
        fig.suptitle(data["title"])
    if color_range is not None:
        axis.collections[0].set_clim(*color_range)
    return fig, axis


def _periodic_grid(edges, energy, specs):
    """Extend the plotted bins by one neighbor at each torsion seam."""
    import numpy as np

    centers = []
    for i, (edge, spec) in enumerate(zip(edges, specs)):
        center = (edge[1:] + edge[:-1]) / 2
        if spec["type"] == "TORSION" and len(center) > 1:
            period = edge[-1] - edge[0]
            center = np.r_[center[-1] - period, center, center[0] + period]
            dim = 1 - i
            energy = np.ma.concatenate((energy.take([-1], axis=dim), energy,
                                        energy.take([0], axis=dim)), axis=dim)
        centers.append(center)
    return centers[0], centers[1], energy


def _plot_joint_grid(data, color_range, interval):
    """Render a single WHAM surface and retain sparse isolated samples."""
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
    from colormaps import tealgrn

    energy = np.ma.masked_invalid(data["free_energy"].T)
    bounds = color_range or (0, max(np.ceil(energy.max()), 1e-12))
    levels = (np.linspace(*bounds, 17) if interval is None else
              energy_contour_levels(*bounds, interval, data["energy_unit"]))
    cmap = LinearSegmentedColormap.from_list("tealgrn", tealgrn.colors, N=len(levels) - 1)
    norm = BoundaryNorm(levels, cmap.N, clip=True)
    specs = data["cv_specs"]
    edges = [edge if s["type"] == "DISTANCE" else np.rad2deg(edge)
             for s, edge in zip(specs, data["edges"], strict=True)]
    x, y, energy = _periodic_grid(edges, energy, specs)
    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    valid = ~np.ma.getmaskarray(energy)
    cells = (valid[:-1, :-1].astype(int) + valid[:-1, 1:] + valid[1:, :-1] + valid[1:, 1:]) >= 3
    if cells.any():
        ax.contourf(x, y, energy, levels=levels, cmap=cmap, norm=norm, extend="both")
        if interval is not None and len(levels) > 2:
            ax.contour(x, y, energy, levels=levels[1:-1], colors="black", alpha=.45, linewidths=.5)
    for row, col in np.ndindex(2, 2):
        valid[row:row+cells.shape[0], col:col+cells.shape[1]] &= ~cells
    if valid.any():
        rows, cols = np.nonzero(valid)
        ax.scatter(x[cols], y[rows], c=energy[rows, cols], s=5, cmap=cmap, norm=norm)
    labels = [f"{s['label']} ({'nm' if s['type'] == 'DISTANCE' else '°'})" for s in specs]
    ax.set(xlabel=labels[0], ylabel=labels[1], title="Free energy surface",
           xlim=edges[0][[0, -1]], ylim=edges[1][[0, -1]])
    fig.colorbar(ScalarMappable(norm, cmap), ax=ax, spacing="proportional", ticks=contour_ticks(levels),
                 label=f"ΔF ({data['energy_unit']})")
    return fig, ax


_GRID_PATHS = (
    "reweighted_fes_2d/two_cv_fes.npz",
    "hills_fes_2d/fes_hills_2d.npz",
    "hills_reweighting/joint_fes.npz",
    "independent_biases/static_fes.npz",
)


def _load_independent(grid, path):
    # Independent analyses record their CV types in the diagnostics and their order in the grid.
    import numpy as np

    summary_path = path.parents[1] / "independent_biases/summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    edges = (grid["x_edges"], grid["y_edges"])
    specs = []
    for label, unit, edge in zip(grid["labels"], grid["units"], edges, strict=True):
        component = summary.get("components", {}).get(label, {})
        # Older portable grids have only nm/rad. Torsions span the full periodic [-pi, pi] range.
        kind = component.get("cv_type")
        if kind is None:
            if unit == "nm":
                kind = "DISTANCE"
            elif unit == "rad":
                kind = "TORSION" if np.allclose(edge[[0, -1]], [-np.pi, np.pi]) else "ANGLE"
            else:
                raise ValueError(f"Unsupported CV unit {unit!r} in {path}")
        specs.append(dict(label=str(label), type=kind, unit=str(unit)))
    result = dict(cv_specs=specs, edges=edges)
    if path.name == "joint_fes.npz":
        return dict(result, free_energy=grid["free_energy"], energy_unit=str(grid["energy_unit"].item()))

    # Static-window grids save joint probabilities. Their 1D marginals require only grid sums.

    diagnostics = summary["static_fes"]
    thermal = R_KJ_MOL_K * diagnostics["temperature_K"]
    probability = grid["probability"]
    marginals = [
        dict(free_energy=_free_energy(probability.sum(axis=1 - i) / np.diff(edge), thermal))
        for i, edge in enumerate(edges)
    ]
    return dict(result, free_energy=grid["free_energy_kj_mol"], energy_unit="kJ/mol",
                centers=[(edge[:-1] + edge[1:]) / 2 for edge in edges],
                marginals=marginals, diagnostics=diagnostics,
                title="Joint free energy from a fixed-bias window")


def _load_surface(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as grid:
        if path.name in {"joint_fes.npz", "static_fes.npz"}:
            return _load_independent(grid, path)
        if path.name == "two_cv_fes.npz":
            result = json.loads(path.with_name("two_cv_summary.json").read_text())
            result.update(free_energy=grid["free_energy"],
                          edges=[grid[f"edges_{i}"] for i in range(2)],
                          centers=[grid[f"centers_{i}"] for i in range(2)],
                          marginals=[dict(free_energy=grid[f"marginal_{i}_free_energy"]) for i in range(2)])
            result["windows"] = [
                dict(free_energy=grid[f"window_{i}_free_energy"], end_ps=window["end_ps"], diagnostics=window)
                for i, window in enumerate(result["windows"])
            ]
            return result

        result = json.loads(path.with_suffix(".json").read_text())
        result.update(axes=(grid["x"], grid["y"]), free_energy=grid["free_energy"],
                      energy_unit=str(grid["energy_unit"].item()))
        if "marginal_0_free_energy" in grid:
            result["integration_axes"] = [grid[f"integration_axis_{i}"] for i in range(2)]
            result["marginals"] = [dict(axis=result["integration_axes"][i],
                                        free_energy=grid[f"marginal_{i}_free_energy"]) for i in range(2)]
        return result


def _band_meshes(meshes, levels, specs):
    """Draw filled contours where adjacent mesh samples support interpolation.

    The discrete mesh underneath retains isolated occupied bins and the outer
    edges of histogram cells. HILLS supplies node coordinates, including its
    periodic seam. Histograms supply edges in the figure's displayed CV units.
    """
    import numpy as np
    from matplotlib.colors import BoundaryNorm

    cmap = meshes[0].cmap.resampled(len(levels) - 1)
    norm = BoundaryNorm(levels, cmap.N, clip=True)
    colorbar = meshes[-1].colorbar
    colorbar.spacing = "proportional"
    for mesh in meshes:
        mesh.set_cmap(cmap)
        mesh.set_norm(norm)
        energy = mesh.get_array()
        coordinates = mesh.get_coordinates()
        x, y = coordinates[0, :, 0], coordinates[:, 0, 1]
        if energy.shape != coordinates.shape[:2]:
            x, y, energy = _periodic_grid((x, y), energy, specs)
        sampled = ~np.ma.getmaskarray(energy)
        corners = (sampled[:-1, :-1].astype(int) + sampled[:-1, 1:]
                   + sampled[1:, :-1] + sampled[1:, 1:])
        if (corners >= 3).any():
            ax = mesh.axes
            xlim, ylim = ax.get_xlim(), ax.get_ylim()
            ax.contourf(x, y, energy, levels=levels, cmap=cmap, norm=norm, extend="both",
                        corner_mask=True, zorder=mesh.get_zorder() + .1)
            if len(levels) > 2:
                ax.contour(x, y, energy, levels=levels[1:-1], colors="black", alpha=.45,
                           linewidths=.5, corner_mask=True, zorder=mesh.get_zorder() + .2)
            ax.set(xlim=xlim, ylim=ylim)
    colorbar.set_ticks(contour_ticks(levels))


def replot_saved_fes(directory, *, color_range=None, contour_interval_kcal_mol=None):
    """Save and return {PNG path: figure} for the 2D FES grids in an analysis.

    A run directory selects its newest timestamped analysis with a saved grid.
    An exact analysis directory selects only that analysis. An empty result
    means no 2D FES was available. Limits use each surface's displayed energy unit.
    contour_interval_kcal_mol sets the physical spacing of the energy bands.
    """
    import matplotlib.pyplot as plt
    from matmalib import mlmd

    color_range = _color_limits(color_range)

    directory = Path(directory).expanduser()
    if not directory.is_dir():
        raise FileNotFoundError(f"Run or analysis directory does not exist: {directory}")
    paths = [directory / relative for relative in _GRID_PATHS]
    if not any(path.is_file() for path in paths) and not directory.name.startswith("analysis_"):
        for analysis in sorted(directory.glob("analysis_*"), reverse=True):
            paths = [analysis / relative for relative in _GRID_PATHS]
            if any(path.is_file() for path in paths):
                break
    figures = {}
    try:
        for path in paths:
            if not path.is_file():
                continue
            result = _load_surface(path)
            for spec in result["cv_specs"]:
                spec.setdefault("unit", "nm" if spec["type"] == "DISTANCE" else "rad")
            if path.name == "joint_fes.npz":
                figure, _ = _plot_joint_grid(result, color_range, contour_interval_kcal_mol)
            else:
                figure, axis = _plot_surface(result, color_range=color_range, degrees=path.name == "static_fes.npz")
                if contour_interval_kcal_mol is not None:
                    mesh = axis.collections[0]
                    levels = energy_contour_levels(*mesh.get_clim(), contour_interval_kcal_mol, result["energy_unit"])
                    _band_meshes([mesh], levels, result["cv_specs"])
            figures[path.with_suffix(".png")] = figure
            if path.name == "two_cv_fes.npz" and result["windows"]:
                windows = mlmd.plot_two_cv_windows(result, distance_unit="angstrom")
                figures[path.with_name("two_cv_windows.png")] = windows
                if color_range is not None:
                    # The windows share one Normalize; updating the first mesh also updates the bar.
                    windows.axes[0].collections[0].set_clim(*color_range)
                if contour_interval_kcal_mol is not None:
                    meshes = [axis.collections[0] for axis in windows.axes[:len(result["windows"])]]
                    levels = energy_contour_levels(*meshes[0].get_clim(), contour_interval_kcal_mol, result["energy_unit"])
                    _band_meshes(meshes, levels, result["cv_specs"])
        if figures:
            # Finish every render before replacing any existing PNG.
            analysis = next(iter(figures)).parents[1]
            with TemporaryDirectory(dir=analysis) as temporary:
                staged = {}
                for destination, figure in figures.items():
                    staged[destination] = Path(temporary) / destination.name
                    figure.savefig(staged[destination], dpi=180, bbox_inches="tight")
                for destination, png in staged.items():
                    png.replace(destination)
    except Exception:
        for figure in figures.values():
            plt.close(figure)
        raise
    return figures


# Cremer–Pople puckering maps


def _sphere_weights(plot, data, weights, monomer):
    """Bin frame weights in the same angular cells as matmalib's raw counts."""
    import numpy as np

    if weights is None:
        return plot.conformer_counts.astype(float)
    groups = data if isinstance(data, list) else [data]
    vectors = [weights] if len(groups) == 1 and np.ndim(weights) == 1 else weights
    if (not isinstance(vectors, (list, tuple, np.ndarray)) or
            isinstance(vectors, np.ndarray) and vectors.ndim == 0 or len(vectors) != len(groups)):
        raise ValueError("Supply one weight vector per trajectory.")
    mass = np.zeros_like(plot.conformer_counts, dtype=float)
    for group, vector in zip(groups, vectors):
        w = np.asarray(vector, dtype=float)
        if w.shape != (len(group.data),) or not np.isfinite(w).all() or (w < 0).any():
            raise ValueError("Supply a finite nonnegative weight for each frame.")
        columns = [group.columns.index(f"monomer_{monomer}.{name}") for name in ("theta", "phi")]
        angles = np.asarray(group.data)[:, columns]
        theta, phi = (np.deg2rad(angles) if group.angle_unit == "degrees" else angles).T
        # The phase of a chair conformation at either pole is undefined.
        pole = np.minimum(theta, np.pi - theta) <= 1e-12
        phase = np.where(pole, np.pi, phi) % (2 * np.pi)
        valid = np.isfinite(phase) & np.isfinite(theta)
        hist = np.histogram2d(theta[valid], phase[valid], weights=w[valid], bins=mass.shape,
                              range=[(0, np.pi), (0, 2 * np.pi)])[0]
        mass += hist[::-1, ::-1]
    if not np.isfinite(mass.sum()) or mass.sum() <= 0:
        raise ValueError("Valid frames must have positive total weight.")
    return mass


def plot_pucker_sphere(plot, data, *, weights=None, color_range=None,
                       contour_interval_kcal_mol=None, **kwargs):
    """Add frame weighting and custom levels to matmalib's native Mollweide projection."""
    import numpy as np
    from matmalib.viz import _pucker_energy_contours
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    import matplotlib.pyplot as plt

    bounds = _color_limits(color_range)
    fig, ax = plot.cremer_pople_sphere(data, **kwargs)
    try:
        mass = _sphere_weights(plot, data, weights, kwargs.get("monomer", 0))
        plot.weighted_counts = mass
        plot.probability = mass / mass.sum() if mass.any() else np.zeros_like(mass)
        energy = kwargs.get("quantity", "free_energy") == "free_energy"
        interval = contour_interval_kcal_mol if energy else None
        if bounds is None and weights is None and interval is None:
            return fig, ax
        x = (plot.longitude_edges[1:] + plot.longitude_edges[:-1]) / 2
        y = (plot.latitude_edges[1:] + plot.latitude_edges[:-1]) / 2
        if energy:
            unit = kwargs.get("energy_unit", "kcal/mol")
            thermal = .008314 * kwargs.get("temp", 300) / (4.184 if unit == "kcal/mol" else 1)
            plot.free_energy = np.ma.masked_invalid(_free_energy(mass, thermal))
            x, y, field = _pucker_energy_contours(plot.free_energy, x, y)
            bounds = bounds or (0, max(1., np.ceil(plot.free_energy.max())))
            label = f"Free energy ({unit})"
        else:
            seam = (mass[:, :1] + mass[:, -1:]) / 2
            field = np.pad(np.hstack((seam, mass, seam)), ((1, 1), (0, 0)), mode="edge")
            x, y = np.r_[-np.pi, x, np.pi], np.r_[-np.pi/2, y, np.pi/2]
            bounds = bounds or (0, max(mass.max(), 1e-12))
            label = "Number of conformers" if weights is None else "Sum of frame weights"
        levels = (np.linspace(*bounds, kwargs.get("num_levels", 8) + 1) if interval is None else
                  energy_contour_levels(*bounds, interval, unit))
        # Retain the native labels, projection and transform while replacing the
        # unweighted surface. Interpolate raw energies even outside the color bar.
        old = plot.heatmap
        transform = old.get_transform()
        norm = Normalize(*bounds)
        plot.colorbar.remove()
        old.remove()
        # Keep native pucker markers on top of the redrawn histogram.
        markers = list(ax.collections)
        for marker in markers:
            marker.remove()
        plot.heatmap = ax.contourf(x, y, field, levels=levels, cmap=old.cmap, norm=norm,
                                   alpha=old.get_alpha(), extend="both", zorder=1)
        plot.heatmap.set_transform(transform)
        if interval is not None and len(levels) > 2:
            lines = ax.contour(x, y, field, levels=levels[1:-1], colors="black", alpha=.45, linewidths=.5)
            lines.set_transform(transform)
        for marker in markers:
            ax.add_collection(marker, autolim=False)
        plot.colorbar = fig.colorbar(ScalarMappable(norm, old.cmap), boundaries=levels, ax=ax,
                                     alpha=old.get_alpha(), label=label, ticks=contour_ticks(levels),
                                     spacing="proportional", fraction=.035, pad=.035, shrink=.8)
        return fig, ax
    except Exception:
        plt.close(fig)
        raise


def match_pucker_frames(data, reweighting):
    """Match CP and COLVAR by recorded time, including analysis strides and PLUMED rounding."""
    import numpy as np
    from matmalib._mlmd_analysis_core import TIME_TO_S

    if reweighting is None:
        return data, None
    if data.time_unit not in TIME_TO_S:
        raise ValueError("Cremer–Pople time_unit must be fs, ps, ns, or s.")
    scale = TIME_TO_S[data.time_unit] / TIME_TO_S["ps"]
    times = np.asarray(data.data)[:, data.columns.index("time")].astype(float, copy=False) * scale
    source = np.asarray(reweighting["time_ps"], dtype=float)
    weights = np.asarray(reweighting["weights"], dtype=float)
    if (source.ndim != 1 or not source.size or source.shape != weights.shape or not times.size
            or not np.isfinite(source).all() or not np.isfinite(times).all()
            or np.any(np.diff(source) <= 0) or np.any(np.diff(times) <= 0)
            or not np.isfinite(weights).all() or np.any(weights < 0)):
        raise ValueError("Expected increasing recorded times and finite nonnegative frame weights.")
    right = np.searchsorted(source, times).clip(0, len(source) - 1)
    left = np.maximum(0, right - 1)
    nearest = np.where(abs(source[left] - times) < abs(source[right] - times), left, right)
    tolerance = min(5.01e-7, np.diff(source).min() / 4) if len(source) > 1 else 5.01e-7
    keep = abs(source[nearest] - times) <= tolerance
    if not keep.any() or np.any(np.diff(nearest[keep]) <= 0):
        raise ValueError("Could not match unique puckering frames to recorded bias times in ps.")
    selected = weights[nearest[keep]]
    max_weight = selected.max()
    if max_weight <= 0:
        raise ValueError("Matched puckering frames have zero total weight.")
    selected /= max_weight
    selected /= selected.sum()
    if keep.all():
        return data, selected
    subset = copy(data)
    subset.data = np.asarray(data.data)[keep]
    for field in ("pucker_labels", "pucker_families", "pucker_distances"):
        if hasattr(data, field):
            setattr(subset, field, np.asarray(getattr(data, field))[keep])
    return subset, selected


def save_pucker_sphere(data, monomer, directory, *, weights, method, biased, bins,
                       quantity, temperature_K, energy_unit, color_range=None, contour_interval_kcal_mol=None):
    """Render a native Mollweide map and export its exact angular populations."""
    import numpy as np
    from colormaps import tealgrn
    from matplotlib.colors import LinearSegmentedColormap
    from matmalib import Plot

    sphere = Plot()
    cmap = LinearSegmentedColormap.from_list("tealgrn", tealgrn.colors)
    fig, _ = plot_pucker_sphere(sphere, data, weights=weights, monomer=monomer, pucker_labels=True,
                                alpha=0.6, title="", figsize=(8, 4), cmap=cmap, num_levels=16, quantity=quantity,
                                bins=bins, temp=temperature_K, energy_unit=energy_unit,
                                color_range=color_range, contour_interval_kcal_mol=contour_interval_kcal_mol)
    if quantity == "free_energy":
        if contour_interval_kcal_mol is None:
            sphere.colorbar.set_ticks(sphere.heatmap.levels[::2])
        label = ("Reweighted ΔF" if weights is not None else
                 "Apparent population energy" if biased else "Population energy")
        sphere.colorbar.set_label(f"{label} ({energy_unit})")
    elif weights is not None and np.isclose(np.sum(weights), 1., rtol=1e-12, atol=0.):
        sphere.colorbar.set_label("Fraction of total frame weight")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    prefix = f"ring_{monomer + 1}"
    fig.savefig(directory / f"{prefix}_mollweide.png", dpi=300, bbox_inches="tight")
    grid = dict(counts=sphere.conformer_counts, weighted_counts=sphere.weighted_counts,
                probability=sphere.probability, latitude_edges=sphere.latitude_edges,
                longitude_edges=sphere.longitude_edges, quantity=quantity,
                temperature_K=temperature_K, energy_unit=energy_unit,
                metadynamics_reweighted=weights is not None, angular_area_corrected=False,
                weighting_method=method or "none", matched_frames=len(data.data))
    if sphere.free_energy is not None:
        grid["population_energy"] = sphere.free_energy.filled(np.nan)
    np.savez_compressed(directory / f"{prefix}_sphere_counts.npz", **grid)
    return fig


if __name__ == "__main__":
    raise SystemExit(main())
