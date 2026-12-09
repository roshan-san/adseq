# adseq

**Residual Recurrent Neural Network-Based Biogas Prediction System for Municipal Anaerobic Digestion** (Batch 84)

Residual recurrent networks (Res-RNN, Res-GRU, Res-LSTM) for forecasting the next-24-h mean biogas
flow from minute-level SCADA data of the Muscatine, IA water resource recovery facility, compared
with persistence, ridge, LightGBM, plain RNN/GRU/LSTM and the MLP of Schroer & Just (2024).

## Setup

Requires [uv](https://docs.astral.sh/uv/); it installs Python 3.12 if needed.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # install uv
sudo apt-get install -y libgomp1                  # Linux servers: OpenMP, needed by LightGBM
git clone https://github.com/roshan-san/adseq.git && cd adseq
uv sync --extra cpu      # CPU only
uv sync --extra cu132    # or: NVIDIA GPU
uv run prepare_data.py   # builds data/processed/SCADA-FINAL.csv
```

`prepare_data.py` downloads the SCADA data and the Schroer & Just code from Zenodo, then runs their
`SCADA-pretreatment.ipynb` notebook (in its own environment with their package versions) to build the
same processed file they used.

Runs log to a local `mlflow.db` by default. To log to Databricks instead, copy `.env.example` to
`.env` and fill it in.

## Run

A quick smoke test before the long runs:

```bash
uv run adseq tune --name smoke --models gru_res --n-trials 1 --max-epochs 2
uv run adseq evaluate --name smoke --models persistence gru_res --seeds 1 --n-trials 1 --max-epochs 2
```

The full experiment:

```bash
uv run adseq evaluate --models persistence ridge sj_mlp
uv run adseq tune --models rnn_res rnn && uv run adseq evaluate --models rnn_res rnn
uv run adseq tune --models gru_res gru && uv run adseq evaluate --models gru_res gru
uv run adseq tune --models lstm_res lstm && uv run adseq evaluate --models lstm_res lstm
uv run adseq tune --models lgbm_res lgbm && uv run adseq evaluate --models lgbm_res lgbm
uv run adseq report
```

`uv run adseq <command> --help` lists the options.

## Outputs

- MLflow: every tuning trial and evaluation seed, with per-epoch curves. View local runs with
  `uv run mlflow ui`; on Databricks open the workspace (experiment `/Shared/adseq-<name>`).
- `runs/<name>/`: the Optuna studies and the report: `summary.csv`, `significance.csv`,
  `test_predictions.png`. Tuned hyperparameters and learning curves: read them in MLflow.

Each seed is fitted on train (validation for early stopping) for the validation scores, then
refitted on train+validation for the same number of epochs or rounds for the test scores. Metrics
ending in `_ens` score the five-seed average forecast.

Test is evaluated once: fix every design choice on the validation split first, then run the full
experiment under a fresh `--name` and report every model.

Use a new `--name` (default `main`) whenever you re-run after changing the code, so old and new
results don't mix. With several machines, log to Databricks: `evaluate` reads the tuned
hyperparameters from MLflow, so a model can be tuned on one machine and evaluated on another.

## Data and references

- SCADA data: doi:10.25820/data.006715 (ODC-By 1.0)
- Schroer, H. W. & Just, C. L. (2024). ACS ES&T Engineering 4(3), 660-672.
  doi:10.1021/acsestengg.3c00435. Code: doi:10.5281/zenodo.8360096 (MIT)
