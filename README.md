# AIMNet2 workflows

Convert CP2K trajectories into training data, fine-tune an AIMNet2 model,
pack a periodic box and run molecular dynamics. Each command has a `--help`
option. Run the examples from the repository root with your own input files.

## Environment

The command line workflows were tested on Linux with Python 3.12, AIMNet
0.2.0, ASE 3.28.0 and matmalib 0.4.3. Install the PyTorch build for your CPU
or GPU, then install the Python packages in the same environment.

```bash
python -m pip install -r requirements.txt
```

- **Conversion** needs only NumPy, h5py and ASE.
- **Packing** also needs Packmol with periodic packing support (20.15.0 or
  newer). Put it on `PATH` or supply `--packmol /path/to/packmol`.
- **Dynamics and analysis** use matmalib's MLMD implementation, including
  whole-molecule trajectory output. Use the lab's build if your package
  index does not provide it. Metadynamics also requires the PLUMED Python
  bindings and native library. Set `PLUMED_KERNEL` if needed.

## 1. Convert CP2K output

```bash
python cp2k_to_hdf5.py path/to/run --project H2O-64 --stride 10 --split
```

Supply one or more directories and the CP2K filename prefix. The converter
reads position and force XYZ files, potential energy from the fifth column
of `.ener` or the position comment, and optional Hirshfeld, cell and stress
files. Print synchronized streams. If restarting CP2K added one extra
Hirshfeld block each time the step number reset, add
`--skip-restart-charges`. For data without atomic charges, set `--charge`
if the total system charge differs from zero.

Each HDF5 group is named by atom count. Fields are frame-major and include
`numbers`, `coord` (Å), `charge` (total e), `energy` (eV), `forces` (eV/Å)
and optionally `charges` (per-atom e), `cell` (Å) and `stress` (as printed).

`--split` writes `dataset_train.h5`, `dataset_val.h5` and `dataset_test.h5`
with an approximately 80/10/10 random frame split and seed 42. Neighboring
frames can be strongly correlated. For independent validation, convert
separate trajectories with `-o dataset_train.h5` and `-o dataset_val.h5`
without `--split`. Keep the test set separate.

## 2. Fine-tune and export

```bash
python train_aimnet2.py --epochs 10 --batch-size 4 --output-dir training
```

The trainer reads the default train and validation files above. For one
unsplit file, use `--train dataset.h5 --val-fraction 0.1`. The default
starting model is `aimnet2-2025` and may download on first use. To work
offline, supply `--model path/to/model.pt`.
When loading older size-grouped files, the trainer removes trailing
zero-padded atoms and regroups the frames by their actual atom counts.

The molecular training model fits energy, forces and available atomic
charges. It uses simple Coulomb interactions and ignores cell and stress
arrays. Check that this approximation suits your periodic data before
using a model for production. Atomic energy shifts are fitted on the
training split. A single composition cannot uniquely determine all
elemental shifts. You can provide a YAML mapping of atomic number to eV
with `--sae`.

A new or empty output directory receives `best.pt` (lowest validation loss),
`latest.pt`, `sae.yaml`, `metrics.csv`, a training log and a history plot.
Both models are ready for inference. To fine-tune an export further,
use `--model training/best.pt --sae keep --output-dir training-next`.
This starts a fresh optimizer.

## 3. Pack a periodic box

```bash
python build_solvated_cell.py --solute local/inputs/solute.pdb \
  --solvent local/inputs/solvent.pdb --box 30 --density 1.33
```

Each PDB should contain one complete molecule with explicit hydrogens.
Use one or three box lengths in Å and the **total** density in g/mL.
Add `--counterion path/to/molecule.pdb` for a second fixed molecule.
Running without arguments uses the script's editable settings, which
include isopropanol as that molecule.

The builder writes `solvated_cell/cell.xyz` with cell metadata, `cell.pdb`,
Packmol inputs and logs, and `summary.json`. Existing packing outputs in
the chosen directory are replaced. Use `--dry-run --output-dir preview`
to inspect packing inputs and counts separately.

## 4. Run and resume trajectories

```bash
python run_trajectories.py --write-example aimnet_md.inp
# Review the generated file before continuing.
python run_trajectories.py aimnet_md.inp --output-dir runs/run01 --dry-run
python run_trajectories.py aimnet_md.inp --output-dir runs/run01
python run_trajectories.py resume --run-dir runs/run01 --steps 1000 --output-dir runs/run02
```

The example uses `solvated_cell/cell.xyz` and `training/best.pt`, relative
to the input file. It minimizes, equilibrates and runs unbiased MD.
Verify the cell, total charge, multiplicity, thermostat, time step and
step counts. For metadynamics, set production mode to `metadynamics`
and check the example collective variables and one-based atom numbers.
The dry run checks paths and settings without loading model weights.

Use a separate output directory for each run. Resume reads a production
checkpoint and verifies the original model hashes. Use `--model-dir` if
you moved the weights. Keep the same ASE version for restarts.

## Notebooks

Launch `jupyter lab` in the repository root and select the same Python
environment. Both notebooks import their shared helpers from
`run_trajectories.py`.

- [Run and inspect dynamics](mlmd_matmalib.ipynb) starts a new simulation
  or resumes an existing one. Its example uses metadynamics. Review the
  Settings cell, especially atom numbers and production length, first.
- [Analyze a saved trajectory](mlmd_matmalib_analysis.ipynb) reads
  `RUN_DIR` (default `runs/run01`) containing `run_manifest.json`.
  Each analysis creates a new timestamped folder. Adjust the distance,
  torsion and ring selections for your molecule. Ring analysis assumes
  a recognizable glycan.

Input structures, datasets, model weights, runs and tests stay local.
The repository contains code, notebooks and setup instructions only.
