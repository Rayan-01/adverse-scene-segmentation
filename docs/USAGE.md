# Usage

## View results on GitHub

Open a notebook in `notebooks/` to see its saved tables, plots, and logs. No setup is
needed to read them. The training notebooks retain outputs from the original runs;
`results.ipynb` shows the combined results.

## Check saved results

From the project root, run:

```sh
python scripts/reproduce_results.py
```

The script checks all 20 saved runs against their metadata, training histories,
confusion matrices, and boundary counts. It also checks the training and validation
sample IDs and compares the calculated scores with `results/runs.csv`.

Tables are written to `reproduced_results/`. To choose another folder:

```sh
python scripts/reproduce_results.py --output path/to/tables
```

This command needs only NumPy. It checks saved measurements and does not run model
inference. Open `notebooks/results.ipynb` to view the same results with pandas and
Matplotlib.

## Train on Kaggle

Import a training notebook, select GPU T4 x2, and enable Internet. Run the cells in
order. The notebook includes data checks, previews, training, validation, and exports.
Each run uses 30 epochs, a batch size of 4, and a 512 × 768 training crop.

The main settings are near the top:

| Setting | Purpose |
| --- | --- |
| `ATTACHED_DATA_DIR` | Folder containing extracted ACDC images and masks; leave as `None` to download |
| `OUTPUT_ROOT` | Where checkpoints, logs, and metrics are saved |
| `RESUME_ROOT` | Where to look for saved checkpoints |
| `INIT_MODE` | ImageNet, local backbone weights, or random initialization |
| `BACKBONE_WEIGHTS` | Local backbone weights when using `local_backbone` |
| `MAX_SESSION_HOURS` | Time budget for the session |
| `RUN_TEST_EXPORT` | Enable prediction export for test images |
| `TEST_CHECKPOINT` | Checkpoint to use for test predictions |

Keep the supplied profile and stage values when resuming existing jobs. They are part
of the saved configuration. Batch E also checks the software versions and settings
against the earlier runs.

## Resume a run

Attach the saved output folder to Kaggle and set `RESUME_ROOT` to that location. The
notebook checks the model settings, dataset signature, and software versions before
loading a checkpoint. `last.pt` resumes from the last completed epoch. `best.pt`
contains the student with the highest validation mIoU.

Download the output archive or save a Kaggle version with its output files before
ending a session. A saved notebook alone does not contain the model checkpoints.

## Environment

The training runs used Python 3.13.15, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128,
NumPy 2.1.3, and two Tesla T4 GPUs. Kaggle provides PyTorch and torchvision; the first
notebook cell installs the download helpers. The download service was not rechecked
during this cleanup.

`requirements.txt` covers local analysis. `requirements-training.txt` adds the training
dependencies for another environment; use a CUDA build that matches your hardware.

## Project checks

```sh
python scripts/validate_repository.py --nbformat
```

This checks notebook structure, Python syntax, local documentation links, file sizes,
and common credential formats. GitHub Actions runs these checks and the saved result
checks on pushes and pull requests.
