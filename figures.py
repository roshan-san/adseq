"""Draw the paper's four figures into runs/<name>/.

Fig. 1 (pipeline) and Fig. 2 (model) are diagrams. Fig. 3 (validation RMSE per epoch) and
Fig. 4 (test predictions) are read from the evaluation runs in MLflow, so run evaluate first.

    uv run figures.py [--name main]
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
import tyro
from dotenv import load_dotenv
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch

from adseq.config import Config
from adseq.report import best_proposed, load_preds, summary_table
from adseq.tracking import latest

M3H = 60 * 0.3048**3  # ft^3/min -> m^3/h
ZOOM = ("2023-02-17", "2023-02-28")
VAL_YLIM = (30, 45)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
        "font.size": 7,
        "mathtext.fontset": "stix",
    }
)


def box(ax: Axes, x: float, y: float, w: float, h: float, s: str, fs: float = 6.6) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.06",
            fc="white",
            ec="black",
            lw=0.8,
        )
    )
    ax.text(x, y, s, ha="center", va="center", fontsize=fs, linespacing=1.15)


def arrow(ax: Axes, x0: float, y0: float, x1: float, y1: float) -> None:
    props = dict(arrowstyle="-|>", lw=0.8, color="black", mutation_scale=7, shrinkA=0, shrinkB=0)
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=props)


def canvas() -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=(3.45, 1.95))
    ax.set_xlim(0, 3.45)
    ax.set_ylim(0, 1.95)
    ax.axis("off")
    return fig, ax


def style(ax: Axes) -> None:
    ax.tick_params(labelsize=7, width=0.6, length=2.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.6)


def pipeline() -> Figure:
    fig, ax = canvas()
    w, h, hb = 1.05, 0.72, 0.78
    xs, yt, yb = (0.56, 1.725, 2.89), 1.52, 0.45
    box(ax, xs[0], yt, w, h, "Minute SCADA data,\nMar 2022 to\nFeb 2023")
    box(ax, xs[1], yt, w, h, "S&J pretreatment\n(unmodified):\n36 inputs, target")
    box(
        ax,
        xs[2],
        yt,
        w,
        h,
        "Chronological split\ntrain | val | test,\n24-h gaps; scalers\nfit on train",
    )
    lower = (
        "Inputs at minute $t$:\n13 hourly sensor\nmeans over $L$ h,\nhour of day; ridge\nbase (out of fold)",
        "Models: baselines;\nplain, persistence-\nand ridge-base\nRNN / LSTM, tuned\non validation",
        "Refit on train+val;\ntest scored once:\nRMSE, MAE, MAPE,\nR$^2$, TeEI; 5 seeds;\nDiebold\u2013Mariano",
    )
    for x, s in zip(xs[::-1], lower, strict=True):
        box(ax, x, yb, w, hb, s, fs=6.2)
    arrow(ax, xs[0] + w / 2, yt, xs[1] - w / 2, yt)
    arrow(ax, xs[1] + w / 2, yt, xs[2] - w / 2, yt)
    arrow(ax, xs[2], yt - h / 2, xs[2], yb + hb / 2)
    arrow(ax, xs[2] - w / 2, yb, xs[1] + w / 2, yb)
    arrow(ax, xs[1] - w / 2, yb, xs[0] + w / 2, yb)
    return fig


def model() -> Figure:
    fig, ax = canvas()
    cy, cw, ch = 0.95, 0.38, 0.26
    cells = (0.30, 0.80, 1.45)
    frame = FancyBboxPatch(
        (0.06, cy - 0.24),
        1.63,
        0.48,
        boxstyle="round,pad=0,rounding_size=0.04",
        fc="none",
        ec="black",
        lw=0.7,
        ls=":",
    )
    ax.add_patch(frame)
    ax.text(0.875, cy + 0.27, "RNN / LSTM (1 or 2 layers)", ha="center", va="bottom", fontsize=6.6)
    for x, label in zip(
        cells, ("$\\mathbf{x}_1$", "$\\mathbf{x}_2$", "$\\mathbf{x}_L$"), strict=True
    ):
        box(ax, x, cy, cw, ch, "Cell")
        arrow(ax, x, 0.42, x, cy - ch / 2)
        ax.text(x, 0.36, label, ha="center", va="top", fontsize=7.5)
    arrow(ax, cells[0] + cw / 2, cy, cells[1] - cw / 2, cy)
    ax.text(1.11, cy, "$\\cdots$", ha="center", va="center", fontsize=8)
    arrow(ax, cells[1] + cw / 2, cy, 1.04, cy)
    arrow(ax, 1.18, cy, cells[2] - cw / 2, cy)
    ax.text(
        0.875,
        0.10,
        "hourly means of 13 sensors, last $L$ h (oldest first)",
        ha="center",
        va="center",
        fontsize=6.4,
    )
    box(ax, 2.05, cy, 0.46, ch, "Dropout", fs=6.4)
    arrow(ax, cells[2] + cw / 2, cy, 2.05 - 0.23, cy)
    ax.text(1.755, cy + 0.03, "$\\mathbf{h}_t$", ha="center", va="bottom", fontsize=7)
    box(ax, 2.88, cy, 0.62, 0.34, "Linear\n(zero init.)", fs=6.4)
    arrow(ax, 2.05 + 0.23, cy, 2.88 - 0.31, cy)
    arrow(ax, 2.88, 0.42, 2.88, cy - 0.17)
    ax.text(2.88, 0.36, "$\\mathbf{c}_t$: hour of day", ha="center", va="top", fontsize=6.4)
    ax.add_patch(Circle((2.88, 1.52), 0.075, fc="white", ec="black", lw=0.8))
    ax.text(2.88, 1.52, "+", ha="center", va="center", fontsize=8)
    arrow(ax, 2.88, cy + 0.17, 2.88, 1.52 - 0.075)
    ax.text(2.93, 1.27, "$r_t$", ha="left", va="center", fontsize=7)
    arrow(ax, 2.88, 1.52 + 0.075, 2.88, 1.88)
    ax.text(2.95, 1.86, "$\\hat{y}_t$", ha="left", va="center", fontsize=7.5)
    ax.text(
        2.40,
        1.52,
        "ridge forecast $f_t$ from the 36 inputs at $t$\n(out of fold on training minutes)",
        ha="right",
        va="center",
        fontsize=6.4,
    )
    arrow(ax, 2.44, 1.52, 2.88 - 0.075, 1.52)
    return fig


def learning_curves(runs: pd.DataFrame, best: str) -> Figure:
    """Val RMSE per epoch of each seed's first fit (train only), best model vs its plain twin."""
    client = mlflow.MlflowClient()
    plain = best.split("_")[0]
    fig, ax = plt.subplots(figsize=(3.3, 1.103), layout="constrained")
    for name, label, ls, color in (
        (plain, f"{plain.upper()} (plain)", "--", "0.55"),
        (best, f"Res-{plain.upper()}", "-", "black"),
    ):
        run = runs.loc[name]
        scale = float(run["params.y_scale"]) * M3H
        seeds = client.search_runs(
            [str(run["experiment_id"])], f"tags.mlflow.parentRunId = '{run['run_id']}'"
        )
        for i, seed in enumerate(seeds):
            hist = sorted(
                client.get_metric_history(seed.info.run_id, "epoch_val_rmse_scaled"),
                key=lambda m: m.step,
            )
            ax.plot(
                [m.step for m in hist],
                [m.value * scale for m in hist],
                ls=ls,
                color=color,
                lw=0.7,
                label=label if i == 0 else None,
            )
    ridge = float(runs.loc["ridge", "metrics.val_rmse_ens"]) * M3H
    ax.axhline(ridge, color="black", lw=0.6, ls=":", label="Ridge (base)")
    ax.set_ylim(*VAL_YLIM)
    ax.set_xlim(0, None)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Val. RMSE (m$^3$/h)")
    style(ax)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=1.8)
    return fig


def test_predictions(runs: pd.DataFrame, best: str) -> Figure:
    """Test period and an 11-day zoom: measured vs best model, S&J MLP and persistence."""
    lines = (
        ("persistence", "Persistence", ":", "tab:gray"),
        ("sj_mlp", "S&J MLP (retrained)", "--", "tab:blue"),
        (best, f"Res-{best.split('_')[0].upper()} (proposed)", "-", "tab:red"),
    )
    preds = {name: load_preds(str(runs.loc[name, "run_id"])) for name, *_ in lines}
    ref = preds[best]
    test = ref["split"] == "test"
    dates = pd.to_datetime(ref["dates"][test])
    y = ref["y_true"][test] * M3H
    zoom = (dates >= ZOOM[0]) & (dates < ZOOM[1])
    fig, (full, near) = plt.subplots(2, 1, figsize=(3.3, 2.113), layout="constrained")
    full.plot(dates[::10], y[::10], "k-", lw=0.7, label="Measured")
    near.plot(dates[zoom], y[zoom], "k-", lw=0.7)
    for name, label, ls, color in lines:
        p = preds[name]["preds"].mean(0)[test] * M3H
        full.plot([], [], ls=ls, color=color, lw=0.8, label=label)
        if name != "persistence":  # hides the measured line a day later
            full.plot(dates[::10], p[::10], ls=ls, color=color, lw=0.55)
        near.plot(dates[zoom], p[zoom], ls=ls, color=color, lw=0.75)
    for ax, loc in (
        (full, mdates.DayLocator(bymonthday=[1, 15])),
        (near, mdates.DayLocator(interval=2)),
    ):
        ax.set_ylabel("m$^3$/h")
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        style(ax)
    handles, labels = full.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=2,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.2,
    )
    return fig


def main(name: str = "main") -> None:
    """Draw the paper figures from experiment /Shared/adseq-<name>."""
    load_dotenv(".env")
    cfg = Config(name=name)
    out = cfg.run_dir
    for fig, file in ((pipeline(), "fig1_pipeline.png"), (model(), "fig2_model.png")):
        fig.savefig(out / file, dpi=400, bbox_inches="tight", pad_inches=0.02)
    print(f"[figures] saved fig1_pipeline.png, fig2_model.png to {out}")

    runs = latest(cfg, "eval")
    best = best_proposed(summary_table(runs)) if not runs.empty else None
    if best is None:
        raise SystemExit(f"[figures] no evaluated proposed model in {cfg.experiment}")
    print(f"[figures] best proposed model by validation RMSE: {best}")
    learning_curves(runs, best).savefig(out / "fig3_learning_curves.png", dpi=400)
    test_predictions(runs, best).savefig(out / "fig4_test_predictions.png", dpi=400)
    print(f"[figures] saved fig3_learning_curves.png, fig4_test_predictions.png to {out}")


if __name__ == "__main__":
    tyro.cli(main)
