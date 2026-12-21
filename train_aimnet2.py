#!/usr/bin/env python3
"""Fine-tune AIMNet2 on size-grouped HDF5 and export calculator-ready models.

Use CP2K total energies (eV), forces (eV/Å) and optionally atomic charges (e).
The molecular training model uses simple Coulomb interactions, without an
additional D3 correction. Cell and stress arrays are not training targets.
"""

import argparse
import csv
import logging
import math
import os
import re
import sys
import time
from collections import deque
from collections.abc import Mapping
from pathlib import Path

# Use prebuilt PyTorch kernels unless the caller opts into native JIT.
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--train", type=Path, default=Path("dataset_train.h5"), help="Training HDF5")
    validation = parser.add_mutually_exclusive_group()
    validation.add_argument("--val", type=Path, default=Path("dataset_val.h5"), help="Validation HDF5")
    validation.add_argument("--val-fraction", type=float, help="Hold out this fraction of --train instead")
    parser.add_argument("--model", "--load_path", default="aimnet2-2025",
                        help="AIMNet2 registry name or local .pt file. Registry names may trigger a download")
    parser.add_argument("--sae", default="fit",
                        help="Fit atomic reference energies on training data ('fit'), retain the model's "
                             "existing shifts ('keep'), or supply a YAML mapping atomic number to eV")
    parser.add_argument("--output-dir", type=Path, default=Path("training"), help="New or empty run directory")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Molecules per batch")
    parser.add_argument("--lr", type=float, default=1e-5, help="Initial AdamW learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Data shuffle and split seed")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Training device")
    parser.add_argument("--no-demon", action="store_true", help="Disable momentum decay")
    parser.add_argument("--no-tui", action="store_true", help="Disable the optional Rich dashboard")
    parser.add_argument("--no-plot", action="store_true", help="Skip the Matplotlib history plot")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or not math.isfinite(args.lr) or args.seed < 0:
        parser.error("epochs, batch size and learning rate must be positive and seed must be nonnegative")
    if args.val_fraction is not None:
        if not 0 < args.val_fraction < 1:
            parser.error("--val-fraction must be between zero and one")
        args.val = None
    for path in (args.train, args.val):
        if path is not None and not path.is_file():
            parser.error(f"{path} does not exist. Use --val-fraction for a single HDF5 file.")
    if args.val and args.val.samefile(args.train):
        parser.error("training and validation must use separate files or --val-fraction")
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error(f"choose a new or empty --output-dir to protect existing files in {args.output_dir}")
    return args


def load_data(args):
    import h5py
    import numpy as np
    from aimnet.data import SizeGroupedDataset

    inputs = ["coord", "numbers", "charge"]
    targets = ["energy", "forces"]
    has_charges = set()
    for path in filter(None, (args.train, args.val)):
        with h5py.File(path) as h5:
            for name, group in h5.items():
                if not name.isdecimal() or not isinstance(group, h5py.Group):
                    raise ValueError(f"{path} must contain groups named by atom count")
                n = int(name)
                shapes = {"numbers": (n,), "coord": (n, 3), "charge": (), "energy": (), "forces": (n, 3)}
                has_charges.add("charges" in group)
                if "charges" in group:
                    shapes["charges"] = (n,)
                for key, shape in shapes.items():
                    if key not in group or group[key].shape[1:] != shape:
                        raise ValueError(f"Expected {path}/{name}/{key} with per-frame shape {shape}")
                if "cell" in group or "stress" in group:
                    logging.warning("Molecular training ignores cell and stress in %s/%s", path, name)
    if len(has_charges) > 1:
        raise ValueError("Atomic charges must be present in every group or omitted throughout")
    if True in has_charges:
        targets.append("charges")

    def load(path):
        dataset = SizeGroupedDataset(str(path), keys=inputs + targets)
        groups = {}
        for n, group in dataset.items():
            for key, array in group.items():
                if not np.isfinite(array).all():
                    raise ValueError(f"Nonfinite values in {path}/{n}/{key}")
            numbers = group["numbers"]
            if numbers.dtype.kind not in "iu" or (numbers < 0).any() or (numbers > 118).any():
                raise ValueError(f"Invalid atomic numbers in {path}/{n}")
            group["numbers"] = numbers.astype(np.int32, copy=False)
            # Older datasets padded smaller molecules with trailing zeros.
            # Remove that padding before fitting atomic shifts and force losses.
            sizes = np.count_nonzero(numbers, axis=1)
            if np.any(sizes == 0) or np.any((numbers[:, :-1] == 0) & (numbers[:, 1:] != 0)):
                raise ValueError(f"Expected atoms followed by optional zero padding in {path}/{n}")
            if np.any(sizes < n):
                logging.info("Removing trailing zero padding in %s/%s", path, n)
            for size in np.unique(sizes):
                rows = slice(None) if np.all(sizes == size) else sizes == size
                values = {k: v[rows, :size] if v.ndim > 1 else v[rows] for k, v in group.items()}
                if size in groups:
                    values = {k: np.concatenate((groups[size][k], v)) for k, v in values.items()}
                groups[int(size)] = values
        return SizeGroupedDataset(groups)

    train = load(args.train)
    if args.val:
        val = load(args.val)
    else:
        train, val = train.random_split(1 - args.val_fraction, args.val_fraction, seed=args.seed)
    if not len(train) or not len(val):
        raise ValueError("Training and validation each need at least one frame. Check the split or supply --val.")
    logging.info("Training frames %d, validation frames %d, targets %s", len(train), len(val), targets)
    return train, val, inputs, targets


def build_model(source):
    """Restore the training Coulomb head from a stock or fine-tuned AIMNet2 model."""
    import torch
    from aimnet.calculators.model_registry import get_model_path
    from aimnet.train import utils
    from omegaconf import OmegaConf

    path = get_model_path(source)
    logging.info("Initializing from %s", path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    weights = checkpoint.get("state_dict", checkpoint)
    config = OmegaConf.load(Path(utils.__file__).parents[1] / "models" / "aimnet2.yaml")
    # Some released ensemble members include unused read-only mass buffers.
    for name in ("outputs.dipole.mass", "outputs.quadrupole.mass"):
        weights.pop(name, None)
    if "outputs.srcoulomb.rc" in weights:
        weights["outputs.lrcoulomb.rc"] = weights.pop("outputs.srcoulomb.rc")
    coulomb = config.kwargs.outputs.lrcoulomb.kwargs
    coulomb.rc = float(weights["outputs.lrcoulomb.rc"])
    coulomb.envelope = checkpoint.get("coulomb_sr_envelope") or "exp"
    model = utils.build_model(config, forces=True)
    model.module.outputs.atomic_shift.double()
    model.module.load_state_dict(weights, strict=True)
    return model, OmegaConf.to_container(config)


def center_energies(train, val, model, sae, inputs, batch_size):
    """Subtract a training-only reference and restore it exactly once at export."""
    import numpy as np
    import torch
    import yaml
    from aimnet.data import SizeGroupedSampler
    from aimnet.models.utils import extract_species

    def species(data):
        return {int(z) for group in data.groups for z in np.unique(group["numbers"])}

    elements = sorted(species(train))
    extra = species(val).difference(elements)
    if extra:
        raise ValueError(f"Validation contains atomic numbers missing from training: {sorted(extra)}")
    unsupported = set(elements).difference(extract_species(model.module))
    if unsupported:
        raise ValueError(f"Model does not support atomic numbers {sorted(unsupported)}")

    shifts = model.module.outputs.atomic_shift.shifts.weight
    if sae == "fit":
        # The pretrained network already contributes a substantial molecular
        # energy. Fit only the difference to CP2K with atomic shifts disabled.
        logging.info("Fitting atomic reference energies in one inference pass over the training split")
        model.eval()
        predictions = []
        sampler = SizeGroupedSampler(train, batch_size, shuffle=False)
        with torch.no_grad():
            shifts[elements] = 0
            for x, _ in train.get_loader(sampler, inputs, ["energy"]):
                output = model.module({k: v.to(shifts.device) for k, v in x.items()})
                predictions.append(output["energy"].cpu().numpy())
        counts = np.concatenate([
            np.column_stack([(g["numbers"] == z).sum(axis=1) for z in elements])
            for g in train.groups
        ])
        residuals = train.concatenate("energy") - np.concatenate(predictions)
        coef, _, rank, _ = np.linalg.lstsq(counts, residuals, rcond=None)
        if rank < len(elements):
            logging.warning("Composition matrix has rank %d of %d. Fitted references are not unique "
                            "and may not transfer to other compositions.", rank, len(elements))
        reference = dict(zip(elements, map(float, coef)))
    elif sae == "keep":
        reference = {z: shifts[z, 0].item() for z in elements}
    else:
        values = {int(z): float(e) for z, e in yaml.safe_load(Path(sae).read_text()).items()}
        reference = {z: values[z] for z in elements}
    if not all(math.isfinite(e) for e in reference.values()):
        raise ValueError("Nonfinite atomic reference energies")
    for data in (train, val):
        data.apply_peratom_shift(sap_dict=reference)
    with torch.no_grad():
        shifts[elements] = 0
    return reference


def save_model(path, model, config, reference):
    """Export a v2 model with external Coulomb corrections for the MD calculator."""
    import torch
    import yaml
    from aimnet.models.utils import strip_lr_modules_from_yaml

    weights = {key: tensor.cpu() for key, tensor in model.module.state_dict().items()}
    core, mode, dispersion, d3, rc, envelope, _ = strip_lr_modules_from_yaml(config, weights)
    weights["outputs.srcoulomb.rc"] = weights.pop("outputs.lrcoulomb.rc")
    shift_key = "outputs.atomic_shift.shifts.weight"
    weights[shift_key] = weights[shift_key].clone()
    for z, value in reference.items():
        weights[shift_key][z, 0] += value
    # Restrict inference to the elements for which we have CP2K references.
    payload = dict(format_version=2, model_yaml=yaml.safe_dump(core, sort_keys=False),
                   state_dict=weights, cutoff=float(model.module.aev.rc_s.item()),
                   needs_coulomb=True, coulomb_mode=mode, coulomb_sr_rc=rc,
                   coulomb_sr_envelope=envelope, has_embedded_lr=True, needs_dispersion=dispersion,
                   d3_params=d3, implemented_species=sorted(reference))
    temp = path.with_suffix(".pt.tmp")
    torch.save(payload, temp)
    temp.replace(path)


def plot_history(history, output):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 6), layout="constrained")
    axes = figure.subplots(2, 2).flat
    epochs = [row["epoch"] for row in history]
    for ax, keys, title in zip(axes, [("train_loss", "loss"), ("E_rmse",), ("F_rmse",), ("q_rmse",)],
                              ["Loss", "Energy RMSE (kcal/mol)", "Force RMSE (kcal/mol/Å)", "Charge RMSE (e)"]):
        if keys[0] not in history[0]:
            ax.set_visible(False)
            continue
        for key in keys:
            ax.plot(epochs, [row[key] for row in history], label="Train" if key == "train_loss" else "Validation")
        ax.set(xlabel="Epoch", title=title)
        if len(keys) > 1:
            ax.legend()
    figure.savefig(output)


def run(args, console_handler):
    import torch
    import yaml
    from aimnet.data import SizeGroupedSampler
    from aimnet.train import utils
    from omegaconf import OmegaConf

    torch.manual_seed(args.seed)
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    logging.info("Training on %s with %s", device, args)
    train, val, inputs, targets = load_data(args)
    model, config = build_model(args.model)
    model.to(device)
    reference = center_energies(train, val, model, args.sae, inputs, args.batch_size)
    out = args.output_dir
    (out / "sae.yaml").write_text(yaml.safe_dump(reference))
    defaults = OmegaConf.load(Path(utils.__file__).with_name("default_train.yaml"))
    if "charges" not in targets:
        del defaults.loss.kwargs.components.charges
    loss_fn = utils.get_loss(defaults.loss)
    metrics = utils.get_metrics(defaults.metrics)
    metrics.attach_loss(loss_fn)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.75, patience=10)
    sampler = SizeGroupedSampler(train, args.batch_size, shuffle=True)
    train_loader = train.get_loader(sampler, inputs, targets)
    val_loader = val.get_loader(SizeGroupedSampler(val, args.batch_size), inputs, targets)

    def batches(loader):
        for x, y in loader:
            # Match the Coulomb energy dtype for single-molecule MSE batches.
            y["energy"] = y["energy"].double()
            yield {k: v.to(device) for k, v in x.items()}, {k: v.to(device) for k, v in y.items()}

    history = []
    best = math.inf
    dashboard = TrainingDashboard(out.name, args.epochs, enabled=not args.no_tui, console_handler=console_handler)
    with dashboard, (out / "metrics.csv").open("w", newline="") as log:
        for epoch in range(1, args.epochs + 1):
            model.train()
            lr = optimizer.param_groups[0]["lr"]
            dashboard.start_epoch(epoch, len(train_loader), lr)
            sampler.seed = args.seed + epoch
            for step, (x, y) in enumerate(batches(train_loader)):
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(x), y)["loss"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss in epoch {epoch}, batch {step + 1}")
                loss.backward()
                torch.nn.utils.clip_grad_value_(model.parameters(), 0.4)
                if not args.no_demon:
                    fraction = 1 - ((epoch - 1) * len(train_loader) + step) / (args.epochs * len(train_loader))
                    for group in optimizer.param_groups:
                        group["betas"] = (0.9 * fraction / (0.1 + 0.9 * fraction), 0.999)
                optimizer.step()
                dashboard.update_training(loss.detach())

            model.eval()
            metrics.reset()
            dashboard.start_validation(len(val_loader))
            with torch.no_grad():
                for x, y in batches(val_loader):
                    metrics.update((model(x), y))
                    dashboard.update_validation()
            scores = metrics.compute()
            # R² is undefined for constant targets or a single energy sample.
            for key, value in scores.items():
                if key.endswith("_r2") and not math.isfinite(value):
                    scores[key] = math.nan
            if not math.isfinite(scores["loss"]):
                raise FloatingPointError(f"Nonfinite validation loss in epoch {epoch}")
            dashboard.finish_validation(scores)
            scheduler.step(scores["loss"])
            row = dict(epoch=epoch, lr=lr, train_loss=dashboard.train_means["loss"], **scores)
            history.append(row)
            if epoch == 1:
                writer = csv.DictWriter(log, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            log.flush()
            logging.info("Epoch %d/%d | train %.6g | validation %.6g", epoch, args.epochs,
                         row["train_loss"], scores["loss"])
            save_model(out / "latest.pt", model, config, reference)
            if scores["loss"] < best:
                best = scores["loss"]
                save_model(out / "best.pt", model, config, reference)
                logging.info("Saved best model at epoch %d", epoch)
            if not args.no_plot:
                plot_history(history, out / "history.png")


def scalar_metrics(output):
    if not isinstance(output, Mapping):
        output = {"loss": output}
    elif isinstance(output.get("multi"), Mapping):
        output = {**output["multi"], **output}
    result = {}
    for key, value in output.items():
        try:
            if hasattr(value, "detach"):
                value = value.detach()
            if hasattr(value, "item"):
                value = value.item()
            result[str(key)] = float(value)
        except (TypeError, ValueError, RuntimeError, OverflowError):
            continue
    return result


class DashboardLogHandler(logging.Handler):
    def __init__(self, dashboard):
        super().__init__(logging.INFO)
        self.dashboard = dashboard
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"))

    def emit(self, record):
        self.dashboard.messages.append((record.levelno, self.format(record)))
        self.dashboard.refresh()


class TrainingDashboard:
    def __init__(self, run_name, max_epochs, enabled=True, stream=None, console_handler=None):
        self.run_name = run_name
        self.max_epochs = max_epochs
        self.enabled = enabled
        self.stream = stream if stream is not None else sys.stderr
        self.console_handler = console_handler
        self.console = None
        self.live = None
        self.log_handler = DashboardLogHandler(self)
        self.messages = deque(maxlen=4)
        self.epoch = 0
        self.phase = "Waiting"
        self.batch = 0
        self.total_batches = None
        self.learning_rate = None
        self.validation_epoch = None
        self.validation_metrics = {}
        self.best_loss = None
        self.best_epoch = None
        self._totals = {}
        self._counts = {}
        self._started = time.monotonic()
        self._last_refresh = 0
        self._console_removed = False

    @property
    def train_means(self):
        return {key: value / self._counts[key] for key, value in self._totals.items()}

    def start_epoch(self, epoch, total_batches, learning_rate=None):
        self.epoch = epoch
        self.total_batches = total_batches
        self.learning_rate = learning_rate
        self.batch = 0
        self.phase = "Training"
        self._totals.clear()
        self._counts.clear()
        self.refresh(force=True)

    def update_training(self, output):
        self.batch += 1
        for key, value in scalar_metrics(output).items():
            if key == "loss" or key.endswith("_loss"):
                self._totals[key] = self._totals.get(key, 0.0) + value
                self._counts[key] = self._counts.get(key, 0) + 1
        self.refresh()

    def start_validation(self, total_batches):
        self.phase = "Validation"
        self.batch = 0
        self.total_batches = total_batches
        self.refresh(force=True)

    def update_validation(self):
        self.batch += 1
        self.refresh()

    def finish_validation(self, metrics):
        self.validation_metrics = scalar_metrics(metrics)
        self.validation_epoch = self.epoch
        loss = self.validation_metrics.get("loss")
        if loss is not None and math.isfinite(loss) and (self.best_loss is None or loss < self.best_loss):
            self.best_loss = loss
            self.best_epoch = self.epoch
        self.phase = "Saving / plotting"
        self.refresh(force=True)

    def __enter__(self):
        self._started = time.monotonic()
        if not self.enabled or not self.stream.isatty() or os.environ.get("TERM") == "dumb":
            return self
        try:
            from rich.console import Console
            from rich.live import Live
        except ImportError:
            logging.warning("Live dashboard unavailable; install it with: python -m pip install rich")
            return self
        self.console = Console(file=self.stream)
        self.live = Live(self.render(), console=self.console, auto_refresh=False)
        self.live.start(refresh=True)
        logger = logging.getLogger()
        if self.console_handler in logger.handlers:
            logger.removeHandler(self.console_handler)
            self._console_removed = True
        logger.addHandler(self.log_handler)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is not None:
            self.phase = "Interrupted" if issubclass(exc_type, KeyboardInterrupt) else "Failed"
            self.messages.append((logging.ERROR, f"{exc_type.__name__}: {exc_value}"))
        elif self.phase != "Stopped":
            self.phase = "Training complete"
        try:
            self.refresh(force=True)
        finally:
            try:
                if self.live is not None:
                    self.live.stop()
            finally:
                self.live = None
                logger = logging.getLogger()
                logger.removeHandler(self.log_handler)
                if self._console_removed:
                    logger.addHandler(self.console_handler)
                    self._console_removed = False
        return False

    def refresh(self, force=False):
        now = time.monotonic()
        if self.live is not None and (force or now - self._last_refresh >= 0.25):
            self._last_refresh = now
            self.live.update(self.render(), refresh=True)

    def render(self):
        from rich import box
        from rich.columns import Columns
        from rich.console import Group
        from rich.panel import Panel
        from rich.progress_bar import ProgressBar
        from rich.table import Table
        from rich.text import Text

        def number(value):
            if value is None:
                return Text("--", style="dim")
            if not math.isfinite(value):
                return Text(str(value), style="bold red")
            fmt = ".3e" if value != 0 and (abs(value) < 0.001 or abs(value) >= 10000) else ".4f"
            return Text(format(value, fmt), style="cyan")

        elapsed = int(time.monotonic() - self._started)
        hours, seconds = divmod(elapsed, 3600)
        minutes, seconds = divmod(seconds, 60)
        status = Text(f"{self.phase}  |  Elapsed {hours:02}:{minutes:02}:{seconds:02}  |  LR ", style="bold")
        status.append(number(self.learning_rate))
        progress = Table.grid(expand=True, padding=(0, 1))
        progress.add_column(no_wrap=True)
        progress.add_column(ratio=1)
        progress.add_column(no_wrap=True)
        progress.add_row(
            Text(f"Epoch {self.epoch} / {self.max_epochs}", style="bold cyan"),
            ProgressBar(total=self.total_batches or 1, completed=self.batch,
                        complete_style="cyan", finished_style="green"),
            Text(f"Batch {self.batch} / {self.total_batches or '--'}"),
        )
        header = Panel(Group(status, progress), title=Text(f"AIMNet refinement · {self.run_name}"),
                       border_style="cyan")

        losses = Table(title="Losses", box=box.SIMPLE_HEAVY, expand=True)
        losses.add_column("Loss")
        losses.add_column("Train batch mean", justify="right")
        losses.add_column("Validation", justify="right")
        train = self.train_means
        keys = {key for key in train.keys() | self.validation_metrics.keys() if key.endswith("_loss")}
        for key in ["loss"] + sorted(keys):
            label = "Total" if key == "loss" else key.removesuffix("_loss").capitalize()
            losses.add_row(Text(label), number(train.get(key)), number(self.validation_metrics.get(key)))

        validation_label = f"epoch {self.validation_epoch}" if self.validation_epoch is not None else "pending"
        errors = Table(title=f"Validation errors · {validation_label}", box=box.SIMPLE_HEAVY, expand=True)
        errors.add_column("Property")
        for label in ("MAE", "RMSE", "R²"):
            errors.add_column(label, justify="right")
        rows = {}
        names = {"E": "Energy", "F": "Forces", "q": "Charges"}
        for key, value in self.validation_metrics.items():
            match = re.fullmatch(r"(.+)_(mae|rmse|r2)(?:_(\d+))?", key)
            if match:
                prop, metric, channel = match.groups()
                label = names.get(prop, prop)
                if channel is not None:
                    label += f" [{channel}]"
                rows.setdefault(label, {})[metric] = value
        for label in names.values():
            if not any(row == label or row.startswith(f"{label} [") for row in rows):
                rows[label] = {}
        for label, values in sorted(rows.items()):
            errors.add_row(Text(label), *(number(values.get(key)) for key in ("mae", "rmse", "r2")))

        best = Text("Best validation loss: ", style="dim")
        best.append(number(self.best_loss))
        if self.best_epoch is not None:
            best.append(f" (epoch {self.best_epoch})")
        best.append(f"  |  Validation: {validation_label}")
        log_lines = []
        for level, message in self.messages:
            style = "red" if level >= logging.ERROR else "yellow" if level >= logging.WARNING else "dim"
            log_lines.append(Text(message.replace("\n", " "), style=style, no_wrap=True, overflow="ellipsis"))
        logs = Panel(Group(*(log_lines or [Text("Waiting for training metrics…", style="dim")])),
                     title="Recent logs / errors", border_style="dim")
        return Group(header, Columns([losses, errors], equal=True, expand=True), best, logs)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    console_handler = logging.StreamHandler()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[console_handler, logging.FileHandler(args.output_dir / "training.log")])
    run(args, console_handler)


if __name__ == "__main__":
    main()
