"""Figures and review tables built from the evaluation outputs in ``results/``.

Run with ``python -m pyroml.report_figures`` after ``pyroml.evaluate``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pyroml.config import FIG_DIR, PRODUCTS, RESULTS_DIR
from pyroml.features import load_curated
from pyroml.plots import NEUTRAL, PRODUCT_COLORS, TEXT2, apply_style, caption, plt

LABELS = {"ridge": "Ridge", "random_forest": "Random forest", "xgboost": "XGBoost", "lightgbm": "LightGBM",
          "gaussian_process": "Gaussian process", "neural_net": "Neural net (MLP×5)",
          "lightgbm_direct_normalised": "LightGBM direct + renormalise ★"}


def model_comparison() -> None:
    """RMSE (mean ± SD over 15 held-out-paper folds) for both tasks."""
    oil = pd.read_csv(RESULTS_DIR / "metrics_oil_grouped.csv").sort_values("rmse_mean", ascending=False)
    dist = pd.read_csv(RESULTS_DIR / "metrics_distribution_grouped.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.6), gridspec_kw={"width_ratios": [1, 1.35]})
    y = np.arange(len(oil))
    ax[0].barh(y, oil["rmse_mean"], xerr=oil["rmse_std"], color=PRODUCT_COLORS["oil"], height=0.6,
               error_kw={"ecolor": TEXT2, "lw": 1, "capsize": 2})
    ax[0].set_yticks(y, [LABELS[m] for m in oil["model"]])
    for i, (m, s) in enumerate(zip(oil["rmse_mean"], oil["r2_mean"])):
        ax[0].text(0.6, i, f"{m:.1f}  (R² {s:.2f})", va="center", color="white", fontsize=8, fontweight="bold")
    ax[0].set_xlabel("RMSE on held-out papers (wt%)")
    ax[0].set_title("Oil-yield task", loc="left")
    ax[0].grid(axis="y", visible=False)
    order = dist[dist["product"] == "oil"].sort_values("rmse_mean", ascending=False)["model"].tolist()
    y = np.arange(len(order))
    w = 0.26
    for k, p in enumerate(PRODUCTS):
        d = dist[dist["product"] == p].set_index("model").loc[order]
        ax[1].barh(y + (1 - k) * w, d["rmse_mean"], height=w - 0.03, color=PRODUCT_COLORS[p], label=p,
                   xerr=d["rmse_std"], error_kw={"ecolor": TEXT2, "lw": 0.8, "capsize": 1.5})
    ax[1].set_yticks(y, [LABELS[m] + ("" if m.endswith("normalised") else " (ILR)") for m in order])
    ax[1].set_xlabel("RMSE on held-out papers (wt%)")
    ax[1].set_title("Product-distribution task (predictions sum to 100 wt%)", loc="left")
    ax[1].legend(ncol=3, loc="lower right", bbox_to_anchor=(1, -0.36))
    ax[1].grid(axis="y", visible=False)
    fig.tight_layout()
    caption(fig, "GroupKFold by DOI, 5 folds × 3 shuffles; bars = mean, whiskers = SD across the 15 folds. ★ = deployed distribution model.")
    fig.savefig(FIG_DIR / "fig_model_comparison.png")
    plt.close(fig)


def parity(model: str = "lightgbm", dist_model: str = "lightgbm_direct_normalised") -> None:
    """Out-of-paper parity plots for the deployed models (first CV shuffle)."""
    o = pd.read_csv(RESULTS_DIR / "oof_oil.csv").query("model == @model and seed == 0")
    d = pd.read_csv(RESULTS_DIR / "oof_distribution.csv").query("model == @dist_model and seed == 0")
    fig, ax = plt.subplots(1, 4, figsize=(11, 3.0), sharex=True, sharey=True)
    pairs = [("oil (oil-only model)", o["y"], o["pred"], "oil")] + [(f"{p} (distribution model)", d[f"y_{p}"], d[f"pred_{p}"], p) for p in PRODUCTS]
    for a, (title, yt, yp, p) in zip(ax, pairs):
        a.scatter(yt, yp, s=7, alpha=0.45, color=PRODUCT_COLORS[p], linewidths=0)
        a.plot([0, 100], [0, 100], color=TEXT2, lw=1)
        rmse = np.sqrt(np.mean((yt - yp) ** 2))
        a.text(3, 97, f"RMSE {rmse:.1f}\nn = {len(yt)}", fontsize=8, va="top", color=TEXT2,
               bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2})
        a.set_title(title, loc="left", fontsize=9.5)
        a.set_xlabel("Reported (wt%)")
        a.set_aspect("equal")
        a.set_xlim(0, 100)
        a.set_ylim(0, 100)
    ax[0].set_ylabel("Predicted, paper held out (wt%)")
    caption(fig, "Deployed models (LightGBM oil; LightGBM direct + renormalise for the slate); every point is predicted by a model that never saw any run from the same paper.", y=-0.1)
    fig.savefig(FIG_DIR / "fig_parity.png")
    plt.close(fig)


def leakage() -> None:
    """R² under random KFold vs GroupKFold."""
    lk = pd.read_csv(RESULTS_DIR / "leakage_random_vs_grouped.csv")
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    models = ["ridge", "lightgbm"]
    for i, m in enumerate(models):
        for j, (split, col) in enumerate([("random KFold", NEUTRAL), ("GroupKFold by DOI", PRODUCT_COLORS["oil"])]):
            r = lk[(lk.model == m) & (lk.split == split)].iloc[0]
            yy = i + (0.18 if j == 0 else -0.18)
            ax.barh(yy, r["r2_mean"], height=0.32, color=col, label=split if i == 0 else None)
            ax.text(r["r2_mean"] + 0.01, yy, f"{r['r2_mean']:.2f}", va="center", fontsize=8.5, color=TEXT2)
    ax.set_yticks(range(len(models)), [LABELS[m] for m in models])
    ax.set_xlim(0, 1)
    ax.set_xlabel("R² (oil yield)")
    ax.set_title("Random splits overstate accuracy for unseen labs", loc="left")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG_DIR / "fig_leakage.png")
    plt.close(fig)


def calibration() -> None:
    """Interval coverage vs width for the calibrated ensemble and the GP."""
    c = pd.read_csv(RESULTS_DIR / "uncertainty_calibration.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    c = c.assign(label=c["product"] + " · " + c["method"])
    y = np.arange(len(c))
    colors = [PRODUCT_COLORS[p.split()[0]] if m != "constant" else NEUTRAL for p, m in zip(c["product"], c["method"])]
    ax.scatter(c["coverage"], y, color=colors, s=45, zorder=3)
    ax.axvline(0.9, color=TEXT2, lw=1, ls="--")
    for i, r in c.iterrows():
        ax.text(1.005, i, f"width {r['mean_width']:.0f} wt%", va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(y, c["label"])
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Empirical coverage on held-out papers (nominal 0.90)")
    ax.set_title("90 % prediction intervals: coverage", loc="left")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG_DIR / "fig_interval_calibration.png")
    plt.close(fig)


def lab_offset() -> None:
    """RMSE for a new paper before/after a k-run bias correction."""
    lab = pd.read_csv(RESULTS_DIR / "lab_offset_experiment.csv")
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    ax.plot(lab["k"], lab["rmse_raw"], marker="o", color=NEUTRAL, label="model as is")
    ax.plot(lab["k"], lab["rmse_corrected"], marker="o", color=PRODUCT_COLORS["oil"], label="bias-corrected with k runs")
    for _, r in lab.iterrows():
        ax.text(r["k"], r["rmse_corrected"] - 0.9, f"{r['rmse_corrected']:.1f}", ha="center", fontsize=8, color=TEXT2, va="top")
    ax.set_xticks(lab["k"])
    ax.set_xlabel("Calibration runs from the new lab (k)")
    ax.set_ylabel("RMSE on the lab's other runs (wt%)")
    ax.set_ylim(0, None)
    ax.set_title("Few-shot lab calibration (oil, LightGBM)", loc="left")
    ax.legend(loc="lower left")
    caption(fig, f"Held-out papers with ≥6 runs ({lab['n_papers'].iloc[0]} papers × 3 CV shuffles), 50 random draws each.", y=-0.1)
    fig.savefig(FIG_DIR / "fig_lab_offset.png")
    plt.close(fig)


def outlier_review(model: str = "lightgbm", z: float = 3.0) -> pd.DataFrame:
    """Rows whose out-of-paper residual exceeds ``z`` robust SDs (for manual review; nothing is removed)."""
    o = pd.read_csv(RESULTS_DIR / "oof_oil.csv").query("model == @model")
    r = o.groupby("row").agg(y=("y", "first"), pred=("pred", "mean"))
    r["resid"] = r["y"] - r["pred"]
    mad = 1.4826 * np.median(np.abs(r["resid"] - r["resid"].median()))
    r["robust_z"] = (r["resid"] - r["resid"].median()) / mad
    df = load_curated()
    meta = df[df["use_oil_model"]].reset_index(drop=True)
    out = r[np.abs(r["robust_z"]) > z].join(meta[["record_id", "doi", "run_label", "temperature_c", "catalyst_family",
                                                   "feedstock_class", "qc_flags", "extraction_notes"]])
    out = out.sort_values("robust_z", key=np.abs, ascending=False)
    out.to_csv(RESULTS_DIR / "outlier_review.csv", index=False)
    return out


def main() -> None:
    apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    model_comparison()
    parity()
    leakage()
    calibration()
    lab_offset()
    print(f"outliers for review: {len(outlier_review())}")


if __name__ == "__main__":
    main()
