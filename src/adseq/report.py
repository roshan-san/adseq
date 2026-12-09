import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from mlflow.artifacts import download_artifacts
from scipy.stats import t as student_t

from .config import Config, experiment_name

NAMES = {
    "sj_mlp": "MLP, Schroer & Just (retrained)",
    "persistence": "Persistence",
    "ridge": "Ridge",
    "lgbm": "LightGBM",
    "lgbm_res": "Res-LightGBM",
    "rnn": "RNN",
    "gru": "GRU",
    "lstm": "LSTM",
    "rnn_res": "Res-RNN (proposed)",
    "gru_res": "Res-GRU (proposed)",
    "lstm_res": "Res-LSTM (proposed)",
}
PROPOSED = ("rnn_res", "gru_res", "lstm_res")
METRICS = ["adj_r2", "mape", "rmse", "mae", "teei", "r2"]
SPLITS = ("train", "val", "test")
ZOOM = ("2023-02-17", "2023-02-28")
UNITS = "ft$^3$/min"


def load_preds(run_id: str) -> dict:
    with tempfile.TemporaryDirectory() as d:
        path = download_artifacts(run_id=run_id, artifact_path="preds.npz", dst_path=d)
        with np.load(path) as f:
            return {k: f[k] for k in ("dates", "split", "y_true", "preds")}


def latest(cfg: Config, stage: str) -> pd.DataFrame:
    runs = mlflow.search_runs(
        experiment_names=[experiment_name(cfg.name)],
        filter_string=f"tags.stage = '{stage}' AND attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
    )
    if runs.empty:
        return runs
    runs["model"] = runs["tags.model"]
    return runs.drop_duplicates("model").set_index("model")


def ordered(df: pd.DataFrame) -> pd.DataFrame:
    order = {name: i for i, name in enumerate(NAMES)}
    return df.sort_index(key=lambda c: c.map(order))


def summary_table(runs: pd.DataFrame) -> pd.DataFrame:
    cols = {
        f"metrics.{split}_{m}_{stat}": f"{split}_{m}_{stat}"
        for split in SPLITS
        for m in METRICS
        for stat in ("mean", "std")
    }
    cols |= {"metrics.n_seeds": "n_seeds", "run_id": "run_id"}
    s = runs.filter(items=list(cols)).rename(columns=cols)
    return ordered(s.astype({"n_seeds": int}))


def best_proposed(s: pd.DataFrame) -> str | None:
    found = s.loc[s.index.isin(PROPOSED), "val_rmse_mean"]
    return str(found.idxmin()) if not found.empty else None


def save(fig: Figure, cfg: Config, name: str) -> None:
    fig.tight_layout()
    fig.savefig(cfg.run_dir / "figures" / f"{name}.pdf")
    plt.close(fig)


def plot_splits(cfg: Config, ref: dict) -> None:
    dates = pd.to_datetime(ref["dates"])
    fig, ax = plt.subplots(figsize=(3.5, 1.8))
    for split, color in zip(SPLITS, ("0.45", "tab:blue", "tab:red"), strict=True):
        rows = np.flatnonzero(ref["split"] == split)[::60]
        ax.plot(dates[rows], ref["y_true"][rows], color=color, lw=0.6, label=split.capitalize())
    ax.set_ylabel(f"Next-24-h biogas ({UNITS})")
    ax.legend(frameon=False, fontsize=6, ncol=3)
    fig.autofmt_xdate()
    save(fig, cfg, "fig3_data_split")


def plot_test_predictions(cfg: Config, preds: dict[str, dict], best: str) -> None:
    ref = preds[best]
    te = ref["split"] == "test"
    dates = pd.to_datetime(ref["dates"][te])
    y = ref["y_true"][te]
    zoom = (dates >= ZOOM[0]) & (dates < ZOOM[1])
    styles = {"persistence": ":", "sj_mlp": "--", best: "-"}
    fig, (full, near) = plt.subplots(2, 1, figsize=(3.5, 3.6))
    full.plot(dates[::10], y[::10], "k-", lw=0.8, label="Measured")
    near.plot(dates[zoom], y[zoom], "k-", lw=0.8, label="Measured")
    for name, ls in styles.items():
        if name not in preds:
            continue
        p = preds[name]["preds"].mean(0)[te]
        if name != "persistence":
            full.plot(dates[::10], p[::10], ls=ls, lw=0.7, label=NAMES[name])
        near.plot(dates[zoom], p[zoom], ls=ls, lw=0.8, label=NAMES[name])
    for ax in (full, near):
        ax.set_ylabel(UNITS)
    full.legend(frameon=False, fontsize=6)
    near.legend(frameon=False, fontsize=6)
    near.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.autofmt_xdate()
    save(fig, cfg, "fig4_test_predictions")


def plot_learning_curves(cfg: Config, runs: pd.DataFrame, best: str, persistence: float) -> None:
    plain = best.removesuffix("_res")
    client = mlflow.MlflowClient()
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for name, color in ((best, "tab:red"), (plain, "tab:blue")):
        if name not in runs.index:
            continue
        scale = float(runs.loc[name, "params.y_scale"])
        seeds = mlflow.search_runs(
            experiment_names=[experiment_name(cfg.name)],
            filter_string=f"tags.mlflow.parentRunId = '{runs.loc[name, 'run_id']}'",
        )
        for i, run_id in enumerate(seeds["run_id"]):
            hist = sorted(
                client.get_metric_history(run_id, "epoch_val_rmse_scaled"), key=lambda m: m.step
            )
            steps = [m.step for m in hist]
            rmse = [m.value * scale for m in hist]
            ax.plot(
                steps, rmse, color=color, lw=0.6, alpha=0.7, label=NAMES[name] if i == 0 else None
            )
    if np.isfinite(persistence):
        ax.axhline(persistence, color="k", ls=":", lw=0.8, label="Persistence")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(f"Validation RMSE ({UNITS})")
    ax.legend(frameon=False, fontsize=6)
    save(fig, cfg, "fig5_learning_curves")


def diebold_mariano(sq_a: np.ndarray, sq_b: np.ndarray, dates: pd.DatetimeIndex) -> dict:
    daily = pd.Series(sq_a - sq_b, index=dates).resample("D").mean().dropna()
    d = np.asarray(daily, dtype=float)
    n, u = len(d), d - d.mean()
    var = (np.mean(u**2) + 2 * 0.5 * np.sum(u[1:] * u[:-1]) / n) / n
    stat = float(d.mean() / np.sqrt(var))
    return {
        "days": n,
        "mean_daily_mse_diff": float(d.mean()),
        "dm": stat,
        "p": float(2 * student_t.sf(abs(stat), n - 1)),
    }


def significance(preds: dict[str, dict], best: str) -> pd.DataFrame:
    ref = preds[best]
    te = ref["split"] == "test"
    dates = pd.DatetimeIndex(pd.to_datetime(ref["dates"][te]))
    y = ref["y_true"][te]

    def sq_err(name: str) -> np.ndarray:
        if len(preds[name]["y_true"]) != len(ref["y_true"]):
            raise ValueError(f"{name} and {best} were evaluated on different rows")
        return ((preds[name]["preds"][:, te] - y) ** 2).mean(0)

    others = ["sj_mlp", "lgbm_res", best.removesuffix("_res"), "persistence"]
    rows = [
        {"model": best, "vs": o, **diebold_mariano(sq_err(best), sq_err(o), dates)}
        for o in others
        if o in preds
    ]
    return pd.DataFrame(rows)


def chosen_params(cfg: Config) -> pd.DataFrame:
    runs = latest(cfg, "tune")
    if runs.empty:
        return runs
    params = runs.filter(like="params.").rename(columns=lambda c: c.removeprefix("params."))
    return ordered(params)


def make_report(cfg: Config) -> None:
    runs = latest(cfg, "eval")
    if runs.empty:
        raise SystemExit(
            f"no finished evaluations in MLflow experiment {cfg.name}: run `adseq evaluate` first"
        )
    missing = [name for name in NAMES if name not in runs.index]
    if missing:
        print(f"[report] not run, left out: {', '.join(missing)}")
    out = cfg.run_dir
    (out / "figures").mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})

    s = summary_table(runs)
    s.to_csv(out / "summary.csv")
    shown = [
        "train_rmse_mean",
        "val_rmse_mean",
        "test_rmse_mean",
        "test_mape_mean",
        "test_adj_r2_mean",
        "test_teei_mean",
    ]
    print(s.filter(items=shown).round(3).to_string())

    best = best_proposed(s)
    needed = [
        "persistence",
        "sj_mlp",
        "lgbm_res",
        *([best, best.removesuffix("_res")] if best else []),
    ]
    preds = {name: load_preds(runs.loc[name, "run_id"]) for name in needed if name in runs.index}
    ref = next(iter(preds.values()), None) or load_preds(runs["run_id"].iloc[0])
    plot_splits(cfg, ref)

    if best:
        print(f"[report] best proposed model by validation RMSE: {best}")
        persistence = (
            float(s.at["persistence", "val_rmse_mean"]) if "persistence" in s.index else np.nan
        )
        plot_test_predictions(cfg, preds, best)
        plot_learning_curves(cfg, runs, best, persistence)
        sig = significance(preds, best)
        sig.to_csv(out / "significance.csv", index=False)
        print(sig.round(4).to_string(index=False))

    params = chosen_params(cfg)
    params.to_csv(out / "chosen_params.csv")
    print(
        f"\n[report] saved to {Path(out)}: summary.csv, significance.csv, chosen_params.csv, figures/"
    )
