#!/usr/bin/env python3
"""Convert synchronized CP2K trajectories to AIMNet2 size-grouped HDF5.

Example:
    python cp2k_to_hdf5.py run1 run2 --project H2O-64 --stride 10 --split

Positions and forces must be printed at the same frequency as the other
streams. Energies come from column 5 of .ener or the position XYZ comment.
Each HDF5 group is named by its atom count. All datasets are frame-major:
coord (Å), numbers (atomic numbers), charge (total e), energy (eV), forces
(eV/Å), and optional charges (atomic e), cell (Å), stress (as printed).
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from contextlib import ExitStack
from itertools import islice, zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HA_TO_EV = 27.211386245988
HA_BOHR_TO_EV_ANG = 51.422067476021
BATCH_SIZE = 256
SUFFIXES = {
    "pos": ("-pos-1.xyz", "-pos.xyz-pos-1.xyz"),
    "frc": ("-frc-1.xyz", "-forces.xyz-frc-1.xyz"),
    "ener": ("-1.ener", ".ener"),
    "chg": ("-1.hirshfeld", ".hirshfeld", "hirshfeld_charges.dat-1.hirshfeld"),
    "cell": ("-1.cell",),
    "stress": ("-1.stress",),
}


def find_file(directory, project, field, override):
    suffixes = (override,) if override else SUFFIXES[field]
    paths = [directory / (project + suffix) for suffix in suffixes]
    if field in ("chg", "cell", "stress"):
        paths.extend(directory / suffix for suffix in suffixes)
    for path in paths:
        if path.is_file():
            return path
    if field in ("pos", "frc") or override:
        raise FileNotFoundError("Missing " + " or ".join(map(str, paths)))
    return None


def xyz_frames(path, stride):
    """Read step numbers even for skipped frames so misalignment is visible."""
    with path.open() as stream:
        index = 0
        for header in stream:
            if not header.strip():
                continue
            n = int(header)
            if n < 1:
                raise ValueError(f"{path}: invalid atom count {n}")
            comment = stream.readline()
            match = re.search(r"\b(?:i|step)\s*=\s*(\d+)", comment, re.I)
            step = int(match[1]) if match else None
            rows = list(islice(stream, n))
            if len(rows) != n:
                raise ValueError(f"{path}: incomplete frame {index + 1}")
            if index % stride == 0:
                fields = [line.split() for line in rows]
                if any(len(row) < 4 for row in fields):
                    raise ValueError(f"{path}: malformed frame {index + 1}")
                symbols = [row[0].capitalize() for row in fields]
                values = np.asarray([row[1:4] for row in fields], dtype=np.float64)
                yield step, (symbols, values, comment)
            else:
                yield step, None
            index += 1


def table_rows(path, field):
    with path.open() as stream:
        for i, line in enumerate(stream, 1):
            row = line.split()
            if not row or row[0].startswith("#"):
                continue
            if field == "ener":
                if len(row) < 5:
                    raise ValueError(f"{path}:{i}: expected potential energy in column 5")
                yield int(row[0]), float(row[4])
            else:
                yield int(row[0]), np.asarray(row[2:11], dtype=np.float32).reshape(3, 3)


def hirshfeld_blocks(path):
    """Read atomic rows and the higher-precision total reported by CP2K."""
    with path.open() as stream:
        rows = None
        for line in stream:
            if "Net charge" in line:
                if rows is not None:
                    yield rows, None
                rows = []
            elif rows is not None:
                fields = line.split()
                if fields and fields[0].isdigit():
                    rows.append(fields)
                elif "Total Charge" in line:
                    yield rows, float(fields[-1])
                    rows = None
        if rows is not None:
            yield rows, None


def read_run(directory, project, args):
    """Align CP2K streams before subsampling, filtering or grouping by size."""
    from ase.data import atomic_numbers

    files = {
        key: find_file(directory, project, key, getattr(args, key + "_suffix")) for key in SUFFIXES
    }
    streams = {key: xyz_frames(files[key], args.stride) for key in ("pos", "frc")}
    for key in ("ener", "cell", "stress"):
        if files[key]:
            streams[key] = table_rows(files[key], key)
    charges = None
    if files["chg"] and not args.no_charges:
        charges = hirshfeld_blocks(files["chg"])
    elif args.charge is None:
        print(
            f"{directory}: no atomic charges used, assuming total charge 0 (override with --charge)"
        )

    previous_step = None
    kept = 0
    for index, items in enumerate(zip_longest(*streams.values())):
        where = f"{directory}, frame {index + 1}"
        if any(item is None for item in items):
            ended = [name for name, value in zip(streams, items) if value is None]
            raise ValueError(f"{where}: different frame counts, {ended} ended first")
        steps = {step for step, _ in items if step is not None}
        if len(steps) > 1:
            raise ValueError(f"{where}: CP2K steps disagree {sorted(steps)}")
        step = next(iter(steps), None)
        block = None
        if charges is not None:
            if (
                args.skip_restart_charges
                and previous_step is not None
                and step is not None
                and step <= previous_step
            ):
                next(charges, None)
                print(f"{where}: skipping one extra Hirshfeld block at restart")
            block = next(charges, None)
            if block is None:
                raise ValueError(f"{where}: missing Hirshfeld block")
        previous_step = step
        if index % args.stride:
            continue

        frame = {key: item[1] for key, item in zip(streams, items)}
        symbols, coords, comment = frame.pop("pos")
        force_symbols, forces, _ = frame.pop("frc")
        if force_symbols != symbols:
            raise ValueError(f"{where}: position and force elements differ")
        try:
            numbers = np.asarray([atomic_numbers[s] for s in symbols], dtype=np.int32)
        except KeyError as exc:
            raise ValueError(f"{where}: unknown element {exc}") from exc
        if not numbers.all():
            raise ValueError(f"{where}: dummy atoms are unsupported")
        if "ener" in frame:
            energy = frame.pop("ener")
        else:
            match = re.search(r"\bE\s*=\s*([^,\s]+)", comment, re.I)
            if not match:
                raise ValueError(f"{where}: need .ener or E = ... in the position XYZ comment")
            energy = float(match[1])

        total = 0.0
        if block is not None:
            rows, total = block
            if len(rows) != len(symbols) or any(
                int(row[0]) != i or len(row) < 3 or row[1].capitalize() != s
                for i, (row, s) in enumerate(zip(rows, symbols), 1)
            ):
                raise ValueError(f"{where}: Hirshfeld atom order or count differs from positions")
            atomic = np.asarray([row[-1] for row in rows], dtype=np.float32)
            frame["charges"] = atomic
            if total is None:
                total = np.rint(atomic.sum(dtype=np.float64))

        frame.update(
            numbers=numbers,
            coord=coords.astype(np.float32),
            forces=(forces * HA_BOHR_TO_EV_ANG).astype(np.float32),
            energy=np.float64(energy * HA_TO_EV),
            charge=np.float32(total if args.charge is None else args.charge),
        )
        for key, values in frame.items():
            if not np.isfinite(values).all():
                raise ValueError(f"{where}: non-finite {key}")
        if args.max_force and np.linalg.norm(frame["forces"], axis=1).max() > args.max_force:
            continue
        kept += 1
        yield frame

    if charges is not None and next(charges, None) is not None:
        raise ValueError(
            f"{files['chg']}: extra Hirshfeld blocks. Check print frequency and "
            "use --skip-restart-charges only for one extra block per restart."
        )
    if not kept:
        raise ValueError(f"{directory}: no usable frames")
    print(f"{directory}: kept {kept} frames" + (" with Hirshfeld charges" if charges else ""))


def append_batch(group, arrays):
    for name, array in arrays.items():
        if name not in group:
            tail = array.shape[1:]
            group.create_dataset(
                name,
                shape=(0, *tail),
                maxshape=(None, *tail),
                dtype=array.dtype,
                chunks=(BATCH_SIZE, *tail),
                compression="gzip",
                compression_opts=1,
            )
        dataset = group[name]
        start = len(dataset)
        dataset.resize(start + len(array), axis=0)
        dataset[start:] = array


def write_data(h5, args):
    """Append batches by actual atom count without padding or collecting all frames."""
    pending = defaultdict(list)
    keys = None
    count = 0

    def flush(n):
        batch = pending[n]
        arrays = {key: np.stack([frame[key] for frame in batch]) for key in batch[0]}
        append_batch(h5.require_group(str(n)), arrays)
        batch.clear()

    for i, directory in enumerate(args.directories):
        project = args.project[i] if len(args.project) > 1 else args.project[0]
        for frame in read_run(directory, project, args):
            if keys is None:
                keys = set(frame)
            elif keys != frame.keys():
                raise ValueError(
                    f"{directory}: inconsistent optional fields "
                    f"{sorted(keys ^ frame.keys())}. Supply the same fields for "
                    "all trajectories or use --no-charges to omit charges."
                )
            n = len(frame["numbers"])
            pending[n].append(frame)
            count += 1
            if len(pending[n]) == BATCH_SIZE:
                flush(n)
    for n, batch in pending.items():
        if batch:
            flush(n)
    return count


def split_data(source, outputs, count, seed):
    """Shuffle frame membership deterministically, then read contiguous batches."""
    if count < 3:
        raise ValueError("--split needs at least 3 retained frames")
    n_holdout = max(1, count // 10)
    partition = np.zeros(count, dtype=np.uint8)
    partition[:n_holdout] = 1
    partition[n_holdout : 2 * n_holdout] = 2
    np.random.default_rng(seed).shuffle(partition)
    offset = 0
    for name, group in source.items():
        size = len(group["energy"])
        for start in range(0, size, BATCH_SIZE):
            end = min(start + BATCH_SIZE, size)
            batch = {key: ds[start:end] for key, ds in group.items()}
            for i, target in enumerate(outputs):
                mask = partition[offset + start : offset + end] == i
                if mask.any():
                    append_batch(target.require_group(name), {k: v[mask] for k, v in batch.items()})
        offset += size


def convert(args):
    import h5py

    output = args.output
    paths = [output]
    if args.split:
        paths = [
            output.with_name(f"{output.stem}_{part}{output.suffix}")
            for part in ("train", "val", "test")
        ]
    for path in paths:
        if path.exists():
            raise FileExistsError(f"{path} already exists. Choose another --output.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / output.name
        with h5py.File(staging, "w") as source, ExitStack() as stack:
            count = write_data(source, args)
            if args.split:
                targets = [stack.enter_context(h5py.File(Path(temp) / p.name, "w")) for p in paths]
                split_data(source, targets, count, args.seed)
        for path in paths:
            (Path(temp) / path.name).rename(path)
            print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "directories",
        type=Path,
        nargs="*",
        default=[Path(".")],
        help="CP2K output directories (default: current directory)",
    )
    parser.add_argument(
        "--project",
        action="append",
        required=True,
        help="CP2K file prefix, optionally repeat once per directory",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("dataset.h5"),
        help="HDF5 filename or base name for split files (default: dataset.h5)",
    )
    parser.add_argument("--stride", type=int, default=1, help="Keep every Nth frame per run")
    parser.add_argument(
        "--split",
        action="store_true",
        help="Write _train, _val and _test files (random frames, about 80/10/10)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Split seed (default: 42)")
    parser.add_argument(
        "--max-force", type=float, help="Discard frames above this atomic force norm (eV/Å)"
    )
    parser.add_argument(
        "--charge",
        type=float,
        help="Override total charge (default: Hirshfeld total or rounded sum, else 0)",
    )
    charges = parser.add_mutually_exclusive_group()
    charges.add_argument("--no-charges", action="store_true", help="Ignore atomic charge files")
    charges.add_argument(
        "--skip-restart-charges",
        action="store_true",
        help="Skip one extra Hirshfeld block whenever CP2K step numbers restart",
    )
    for key, suffixes in SUFFIXES.items():
        parser.add_argument(f"--{key}-suffix", help=f"Override {' or '.join(suffixes)}")
    args = parser.parse_args()
    if len(args.project) not in (1, len(args.directories)):
        parser.error("Give one --project or one for each directory")
    if args.stride < 1 or args.seed < 0:
        parser.error("--stride must be positive and --seed nonnegative")
    if args.max_force is not None and not (0 < args.max_force < np.inf):
        parser.error("--max-force must be finite and positive")
    try:
        convert(args)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
