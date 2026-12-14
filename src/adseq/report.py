import tempfile

import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from scipy.stats import t as student_t

from .config import Config
from .tracking import latest

NAMES = {
    "sj_mlp": "MLP, Schroer & Just (retrained)",
    "persistence": "Persistence",
    "ridge": "Ridge",
    "rnn": "RNN",
    "lstm": "LSTM",
    "rnn_res": "Res-RNN-P (persistence base)",
    "lstm_res": "Res-LSTM-P (persistence base)",
    "rnn_ridge": "Res-RNN (proposed)",
    "lstm_ridge": "Res-LSTM (proposed)",
}
PROPOSED = ("rnn_ridge", "lstm_ridge")
METRICS = ("adj_r2", "mape", "rmse", "mae", "teei", "r2")
SPLITS = ("train", "val", "test")
SHOWN = (
    "val_rmse_mean",
    "test_rmse_mean",
    "test_rmse_ens",
    "test_mape_ens",
    "test_adj_r2_ens",
    "test_teei_ens",
)


def ordered(df: pd.DataFrame) -> pd.DataFrame:
    order = {name: i for i, name in enumerate(NAMES)}
    return df.sort_index(key=lambda c: c.map(order))


def summary_table(runs: pd.DataFrame) -> pd.DataFrame:
    cols = {
        f"metrics.{split}_{m}_{stat}": f"{split}_{m}_{stat}"
        for split in SPLITS
        for m in METRICS
        for stat in ("mean", "std", "ens")
    }
    cols |= {"metrics.n_seeds": "n_seeds", "run_id": "run_id"}
    table = runs.filter(items=list(cols)).rename(columns=cols)
    return ordered(table.astype({"n_seeds": int}))


def rivals(best: str) -> list[str]:
    """What the best proposed model is tested against: baselines, its base, its ablations."""
    cell = best.split("_")[0]
    return ["sj_mlp", "ridge", cell, f"{cell}_res", "persistence"]


def best_proposed(summary: pd.DataFrame) -> str | None:
    found = summary.loc[summary.index.isin(PROPOSED), "val_rmse_ens"]
    return str(found.idxmin()) if not found.empty else None


def load_preds(run_id: str) -> dict:
    with tempfile.TemporaryDirectory() as d:
        path = download_artifacts(run_id=run_id, artifact_path="preds.npz", dst_path=d)
        with np.load(path) as f:
            return {k: f[k] for k in ("dates", "split", "y_true", "preds")}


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
        if not np.array_equal(preds[name]["dates"], ref["dates"]):
            raise ValueError(f"{name} and {best} were evaluated on different rows")
        return (preds[name]["preds"].mean(0)[test] - y) ** 2

    rows = [
        {"model": best, "vs": r, **diebold_mariano(sq_err(best), sq_err(r), dates)}
        for r in rivals(best)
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

    summary = summary_table(runs)
    summary.to_csv(out / "summary.csv")
    print(summary.filter(items=SHOWN).round(3).to_string())

    best = best_proposed(summary)
    if best is None:
        print(f"[report] no proposed model evaluated yet; saved summary.csv to {out}")
        return
    print(f"[report] best proposed model by validation RMSE: {best}")
    needed = [best, *rivals(best)]
    preds = {name: load_preds(runs.loc[name, "run_id"]) for name in needed if name in runs.index}
    sig = significance(preds, best)
    sig.to_csv(out / "significance.csv", index=False)
    print(sig.round(4).to_string(index=False))
    print(f"[report] saved to {out}: summary.csv, significance.csv")
