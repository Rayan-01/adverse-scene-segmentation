# Adverse Scene Segmentation

Train and evaluate a lightweight semantic segmentation model on fog, night, rain, and
snow images from [ACDC](https://acdc.vision.ee.ethz.ch/). The project uses LR-ASPP with
a MobileNetV3 Large backbone and includes data loading, image augmentation, several
training losses, checkpoint recovery, and prediction export.

Saved results from 20 training runs are included. You can check the results and rebuild
the summary tables on CPU without downloading the dataset or model weights.

All notebooks include saved outputs, so you can view the results directly on GitHub.
The training outputs come from the original runs. The results notebook includes the
current summary tables and plot.

## Setup

Use Python 3.11 or newer.

```sh
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv/Scripts/Activate.ps1
```

```sh
# macOS or Linux
source .venv/bin/activate
```

Install the packages and check the saved results:

```sh
python -m pip install -r requirements.txt
python scripts/reproduce_results.py
```

The script checks the recorded counts and writes tables to `reproduced_results/`.
For an interactive view, run `python -m jupyterlab` and open
[`notebooks/results.ipynb`](notebooks/results.ipynb).

## Training

Import one of the `train_part_*.ipynb` notebooks into Kaggle. Enable Internet, select
**GPU T4 x2**, and run the cells in order. Each GPU runs a separate job.

| Notebook | Assigned jobs |
| --- | --- |
| A | Baseline, augmentation, uniform KL, confidence KL, and boundary KL with seed 42 |
| B | The same five variants with seed 43 |
| C | Baseline, augmentation, confidence KL, and boundary KL with seed 44 |
| D | Uniform KL with seed 44; gate, weight, and Edge CE controls with seed 42 |
| E | Edge CE with seeds 43 and 44 |

Set `ATTACHED_DATA_DIR` if the dataset is already extracted. Otherwise, the notebook
downloads the required files from the official service. Dataset access and use follow
ACDC's terms. See [usage](docs/USAGE.md) for settings and checkpoint recovery.

## Results

Values are validation scores in percent, shown as mean ± sample standard deviation
over seeds 42, 43, and 44.

| Variant | mIoU | Boundary F1 | Boundary band mIoU |
| --- | ---: | ---: | ---: |
| Baseline | 52.426 ± 0.354 | 24.609 ± 0.398 | 27.004 ± 0.379 |
| Augmentation | 52.279 ± 0.531 | 24.291 ± 0.255 | 26.910 ± 0.143 |
| Uniform KL | 52.104 ± 0.332 | 23.992 ± 0.290 | 26.798 ± 0.130 |
| Confidence KL | 52.122 ± 0.626 | 24.021 ± 0.192 | 26.739 ± 0.314 |
| Boundary KL | 52.067 ± 0.721 | 24.017 ± 0.133 | 26.780 ± 0.282 |
| Edge CE | 52.195 ± 0.629 | 25.116 ± 0.515 | 27.371 ± 0.246 |

Edge CE improves boundary F1 by 0.507 percentage points compared with the baseline,
while mIoU decreases by 0.231 points. Checkpoints were selected using validation mIoU.
The last two Edge CE runs were added after reviewing the earlier results. The gate
and weight controls have one seed each and are kept separate from this table.

![Validation results](results/main_comparison.png)

See [metric definitions](docs/METRICS.md) for details about the boundary scores.

## Files

| Folder | Contents |
| --- | --- |
| `notebooks/` | Five training notebooks and a results notebook |
| `scripts/` | Result checks, table generation, and project checks |
| `results/` | Saved metrics, plots, settings, and raw counts |
| `docs/` | Usage and metric definitions |

The dataset files and model checkpoints are stored separately. Saved previews are
included in the training notebooks.

## License

A project license has not been selected. Dependencies and pretrained weights keep
their own licenses.
