import tempfile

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

from .config import Config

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
METRICS = ("adj_r2", "mape", "rmse", "mae", "teei", "r2")
SPLITS = ("train", "val", "test")
SHOWN = (
    "train_rmse_mean",
    "val_rmse_mean",
    "test_rmse_mean",
    "test_mape_mean",
    "test_adj_r2_mean",
    "test_teei_mean",
)
ZOOM = ("2023-02-17", "2023-02-28")
UNITS = "ft$^3$/min"


def latest(cfg: Config, stage: str) -> pd.DataFrame:
    runs = mlflow.search_runs(
        experiment_names=[cfg.experiment],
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
    table = runs.filter(items=list(cols)).rename(columns=cols)
    return ordered(table.astype({"n_seeds": int}))


def chosen_params(cfg: Config) -> pd.DataFrame:
    runs = latest(cfg, "tune")
    if runs.empty:
        return runs
    params = runs.filter(like="params.").rename(columns=lambda c: c.removeprefix("params."))
    return ordered(params)


def best_proposed(summary: pd.DataFrame) -> str | None:
    found = summary.loc[summary.index.isin(PROPOSED), "val_rmse_mean"]
    return str(found.idxmin()) if not found.empty else None


def load_preds(run_id: str) -> dict:
    with tempfile.TemporaryDirectory() as d:
        path = download_artifacts(run_id=run_id, artifact_path="preds.npz", dst_path=d)
        with np.load(path) as f:
            return {k: f[k] for k in ("dates", "split", "y_true", "preds")}


def save(fig: Figure, cfg: Config, name: str) -> None:
    fig.tight_layout()
    fig.savefig(cfg.run_dir / f"{name}.pdf")
    plt.close(fig)


def plot_test_predictions(cfg: Config, preds: dict[str, dict], best: str) -> None:
    ref = preds[best]
    test = ref["split"] == "test"
    dates = pd.to_datetime(ref["dates"][test])
    y = ref["y_true"][test]
    zoom = (dates >= ZOOM[0]) & (dates < ZOOM[1])
    styles = {"persistence": ":", "sj_mlp": "--", best: "-"}

    fig, (full, near) = plt.subplots(2, 1, figsize=(3.5, 3.6))
    full.plot(dates[::10], y[::10], "k-", lw=0.8, label="Measured")
    near.plot(dates[zoom], y[zoom], "k-", lw=0.8, label="Measured")
    for name, ls in styles.items():
        if name not in preds:
            continue
        p = preds[name]["preds"].mean(0)[test]
        if name != "persistence":
            full.plot(dates[::10], p[::10], ls=ls, lw=0.7, label=NAMES[name])
        near.plot(dates[zoom], p[zoom], ls=ls, lw=0.8, label=NAMES[name])
    for ax in (full, near):
        ax.set_ylabel(UNITS)
        ax.legend(frameon=False, fontsize=6)
    near.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.autofmt_xdate()
    save(fig, cfg, "test_predictions")


def plot_learning_curves(cfg: Config, runs: pd.DataFrame, best: str, persistence: float) -> None:
    client = mlflow.MlflowClient()
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for name, color in ((best, "tab:red"), (best.removesuffix("_res"), "tab:blue")):
        if name not in runs.index:
            continue
        scale = float(runs.loc[name, "params.y_scale"])
        seed_runs = mlflow.search_runs(
            experiment_names=[cfg.experiment],
            filter_string=f"tags.mlflow.parentRunId = '{runs.loc[name, 'run_id']}'",
        )
        for i, run_id in enumerate(seed_runs["run_id"]):
            history = client.get_metric_history(run_id, "epoch_val_rmse_scaled")
            history = sorted(history, key=lambda m: m.step)
            epochs = [m.step for m in history]
            rmse = [m.value * scale for m in history]
            label = NAMES[name] if i == 0 else None
            ax.plot(epochs, rmse, color=color, lw=0.6, alpha=0.7, label=label)
    ax.axhline(persistence, color="k", ls=":", lw=0.8, label="Persistence")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(f"Validation RMSE ({UNITS})")
    ax.legend(frameon=False, fontsize=6)
    save(fig, cfg, "learning_curves")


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
    test = ref["split"] == "test"
    dates = pd.DatetimeIndex(pd.to_datetime(ref["dates"][test]))
    y = ref["y_true"][test]

    def sq_err(name: str) -> np.ndarray:
        if len(preds[name]["y_true"]) != len(ref["y_true"]):
            raise ValueError(f"{name} and {best} were evaluated on different rows")
        return ((preds[name]["preds"][:, test] - y) ** 2).mean(0)

    rivals = ["sj_mlp", "lgbm_res", best.removesuffix("_res"), "persistence"]
    rows = [
        {"model": best, "vs": r, **diebold_mariano(sq_err(best), sq_err(r), dates)}
        for r in rivals
        if r in preds
    ]
    return pd.DataFrame(rows)


def make_report(cfg: Config) -> None:
    runs = latest(cfg, "eval")
    if runs.empty:
        raise SystemExit(f"no finished evaluations in experiment {cfg.name}: run evaluate first")
    if missing := [name for name in NAMES if name not in runs.index]:
        print(f"[report] not run, left out: {', '.join(missing)}")
    out = cfg.run_dir
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})

    summary = summary_table(runs)
    summary.to_csv(out / "summary.csv")
    print(summary.filter(items=SHOWN).round(3).to_string())
    chosen_params(cfg).to_csv(out / "chosen_params.csv")

    best = best_proposed(summary)
    if best is None:
        print(f"[report] no proposed model evaluated yet; saved summary.csv to {out}")
        return
    print(f"[report] best proposed model by validation RMSE: {best}")
    needed = ["persistence", "sj_mlp", "lgbm_res", best, best.removesuffix("_res")]
    preds = {name: load_preds(runs.loc[name, "run_id"]) for name in needed if name in runs.index}
    plot_test_predictions(cfg, preds, best)
    if "persistence" in summary.index:
        plot_learning_curves(cfg, runs, best, float(summary.at["persistence", "val_rmse_mean"]))
    sig = significance(preds, best)
    sig.to_csv(out / "significance.csv", index=False)
    print(sig.round(4).to_string(index=False))
    print(
        f"[report] saved to {out}: summary.csv, chosen_params.csv, "
        "significance.csv, test_predictions.pdf, learning_curves.pdf"
    )
