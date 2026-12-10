"""Interpretation: SHAP, partial dependence and 'virtual experiments'.

Run with ``python -m pyroml.interpret`` after ``pyroml.predictor`` has been trained.
Writes figures to ``results/figures`` and tables to ``results/``.

Partial dependence here is the *marginal* (Friedman) PD computed on the
deployed distribution ensemble: one variable is set to a value for every
modelling row of a subset, the product slate is predicted and averaged. Each
prediction is renormalised, so the three PD curves always sum to 100 wt%.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from pyroml.config import FEATURES, FIG_DIR, POLYMER_COLS, PRODUCTS, RESULTS_DIR
from pyroml.features import distribution_task, load_curated, oil_task
from pyroml.models import make_model
from pyroml.plots import NEUTRAL, PRODUCT_COLORS, TEXT2, apply_style, caption, plt
from pyroml.predictor import PyrolysisPredictor, prepare_features

PRETTY = {
    "temperature_c": "Temperature (°C)", "reaction_time_min": "Reaction time (min)",
    "heating_rate_c_min": "Heating rate (°C/min)", "cat_to_plastic": "Catalyst/plastic ratio (–)",
    "si_al": "Si/Al (mol/mol)", "acidity_umol_g": "Total acidity (µmol/g)", "sbet_m2_g": "BET area (m²/g)",
    "particle_size_mm": "Particle size (mm)", "h_to_c_molar": "H/C of feed (theor.)",
}


def _slate(pred: PyrolysisPredictor, X: pd.DataFrame) -> np.ndarray:
    """Mean predicted (oil, gas, solid) over rows, using the distribution ensemble mean."""
    return pred.dist_slate(X).mean(axis=0)


def pd_curve(pred: PyrolysisPredictor, X: pd.DataFrame, var: str, grid: np.ndarray) -> pd.DataFrame:
    """Marginal partial dependence of the product slate on ``var``."""
    rows = []
    for v in grid:
        Xv = X.copy()
        Xv[var] = v
        rows.append([v, *_slate(pred, Xv)])
    return pd.DataFrame(rows, columns=[var, *PRODUCTS])


def shap_oil(fig_path=FIG_DIR / "fig_shap_oil.png") -> pd.DataFrame:
    """SHAP summary for a LightGBM oil-yield model refitted on all oil rows."""
    X, y, _ = oil_task(load_curated())
    pipe = make_model("lightgbm").fit(X, y)
    Xt = pd.DataFrame(pipe.named_steps["pre"].transform(X), columns=pipe.named_steps["pre"].get_feature_names_out())
    sv = shap.TreeExplainer(pipe.named_steps["model"]).shap_values(Xt)
    imp = pd.Series(np.abs(sv).mean(0), index=Xt.columns).sort_values(ascending=False)
    imp.rename("mean_abs_shap_wt").to_csv(RESULTS_DIR / "shap_importance_oil.csv")
    plt.figure()
    shap.summary_plot(sv, Xt, max_display=15, show=False, plot_size=(7.2, 5.2))
    fig = plt.gcf()
    fig.axes[0].set_title(f"SHAP values: LightGBM oil-yield model (all {len(y):,} runs)", loc="left")
    fig.axes[0].set_xlabel("SHAP value (wt% oil, relative to mean prediction)")
    fig.savefig(fig_path)
    plt.close(fig)
    # Temperature dependence coloured by catalytic/thermal
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    j = list(Xt.columns).index("temperature_c")
    cat = Xt["is_catalytic"].to_numpy() == 1
    for mask, lab, col in [(~cat, "thermal", NEUTRAL), (cat, "catalytic", PRODUCT_COLORS["oil"])]:
        ax.scatter(Xt["temperature_c"][mask], sv[mask, j], s=9, alpha=0.5, color=col, label=lab, linewidths=0)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("SHAP of temperature (wt% oil)")
    ax.set_title("Temperature contribution to predicted oil yield", loc="left")
    ax.legend(loc="lower left", markerscale=2)
    fig.savefig(FIG_DIR / "fig_shap_temperature.png")
    plt.close(fig)
    return imp.to_frame("mean_abs_shap_wt")


def shap_products() -> pd.DataFrame:
    """Mean |SHAP| per feature for direct per-product LightGBM models (interpretation only)."""
    X, Y, _, _ = distribution_task(load_curated())
    out = {}
    for j, p in enumerate(PRODUCTS):
        pipe = make_model("lightgbm").fit(X, Y[:, j])
        Xt = pd.DataFrame(pipe.named_steps["pre"].transform(X), columns=pipe.named_steps["pre"].get_feature_names_out())
        out[p] = np.abs(shap.TreeExplainer(pipe.named_steps["model"]).shap_values(Xt)).mean(0)
    imp = pd.DataFrame(out, index=Xt.columns)
    imp = imp.loc[imp.sum(1).sort_values(ascending=False).index]
    imp.to_csv(RESULTS_DIR / "shap_importance_products.csv")
    return imp


def figure_temperature_pd(pred: PyrolysisPredictor, dist_rows: pd.DataFrame) -> pd.DataFrame:
    """PD of oil/gas/solid on temperature, separately for thermal and catalytic runs."""
    grid = np.arange(350, 701, 10.0)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
    tabs = []
    for ax, (name, sub) in zip(axes, [("Thermal runs", dist_rows[dist_rows.is_catalytic == 0]),
                                      ("Catalytic runs", dist_rows[dist_rows.is_catalytic == 1])]):
        c = pd_curve(pred, sub, "temperature_c", grid)
        tabs.append(c.assign(subset=name))
        for p in PRODUCTS:
            ax.plot(c["temperature_c"], c[p], color=PRODUCT_COLORS[p])
            ax.text(grid[-1] + 6, c[p].iloc[-1], p, color=TEXT2, va="center", fontsize=8.5)
        lo, hi = sub["temperature_c"].quantile([0.05, 0.95])
        ax.axvspan(grid[0], lo, color="#f3f3f3", zorder=0)
        ax.axvspan(hi, grid[-1], color="#f3f3f3", zorder=0)
        ax.set_title(f"{name} (n = {len(sub)})", loc="left")
        ax.set_xlabel("Temperature (°C)")
        ax.set_xlim(grid[0], grid[-1] + 40)
    axes[0].set_ylabel("Predicted yield, wt% (PD average)")
    caption(fig, "Partial dependence of the deployed ensemble; shaded = outside the 5–95th percentile of reported temperatures.")
    fig.savefig(FIG_DIR / "fig_pd_temperature.png")
    plt.close(fig)
    return pd.concat(tabs)


def figure_plastic_type(pred: PyrolysisPredictor, dist_rows: pd.DataFrame) -> pd.DataFrame:
    """Virtual experiment: every thermal run re-predicted as if fed with a pure polymer."""
    thermal = dist_rows[dist_rows.is_catalytic == 0]
    rows = []
    for poly in ["hdpe", "ldpe", "pp", "ps", "pet", "pvc"]:
        X = thermal.copy()
        X[POLYMER_COLS] = 0.0
        X[f"{poly}_wt"], X["other_wt"] = 100.0, 0.0
        n_real = int((dist_rows[f"{poly}_wt"] >= 95).sum())
        rows.append([poly.upper(), *_slate(pred, X), n_real])
    tab = pd.DataFrame(rows, columns=["polymer", *PRODUCTS, "n_pure_runs_in_data"])
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    left = np.zeros(len(tab))
    for p in PRODUCTS:
        ax.barh(tab["polymer"], tab[p], left=left, color=PRODUCT_COLORS[p], edgecolor="white", linewidth=2, label=p, height=0.62)
        for i, (l, w) in enumerate(zip(left, tab[p])):
            if w > 9:
                ax.text(l + w / 2, i, f"{w:.0f}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        left += tab[p].to_numpy()
    for i, n in enumerate(tab["n_pure_runs_in_data"]):
        ax.text(101.5, i, f"n={n}" + (" ⚠" if n < 10 else ""), va="center", fontsize=8, color=TEXT2)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("Predicted yield, wt% (averaged over thermal-run conditions)")
    ax.set_title("Product slate by polymer type, thermal pyrolysis", loc="left")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.18))
    ax.grid(axis="y", visible=False)
    caption(fig, "n = pure-polymer runs (≥95 wt%) in the distribution set; ⚠ PET/PVC are learned mostly from blends -> low confidence.")
    fig.savefig(FIG_DIR / "fig_plastic_type.png")
    plt.close(fig)
    return tab


def figure_catalyst(pred: PyrolysisPredictor, dist_rows: pd.DataFrame) -> pd.DataFrame:
    """Virtual experiment: catalytic runs re-predicted with each catalyst family (and with none)."""
    cat = dist_rows[dist_rows.is_catalytic == 1]
    fams = [f for f in pred.family_props.index if f != "other_unspecified" and pred.family_props.loc[f, "n_runs"] >= 25]
    rows = []
    X = cat.copy()
    X["catalyst_family"] = "none"
    rows.append(["none (thermal)", *_slate(pred, X), int((dist_rows.is_catalytic == 0).sum())])
    for f in fams:
        X = cat.copy()
        X["catalyst_family"] = f
        for c in ["acidity_umol_g", "si_al", "sbet_m2_g"]:
            X[c] = pred.family_props.loc[f, c]
        rows.append([f, *_slate(pred, X), int((dist_rows.catalyst_family == f).sum())])
    tab = pd.DataFrame(rows, columns=["catalyst_family", *PRODUCTS, "n_runs_in_dist_set"]).sort_values("gas")
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    left = np.zeros(len(tab))
    for p in PRODUCTS:
        ax.barh(tab["catalyst_family"], tab[p], left=left, color=PRODUCT_COLORS[p], edgecolor="white", linewidth=2, label=p, height=0.62)
        for i, (l, w) in enumerate(zip(left, tab[p])):
            if w > 9:
                ax.text(l + w / 2, i, f"{w:.0f}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        left += tab[p].to_numpy()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Predicted yield, wt% (averaged over catalytic-run conditions)")
    ax.set_title("Product slate by catalyst family (family-median properties)", loc="left")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.16))
    ax.grid(axis="y", visible=False)
    caption(fig, "Each bar re-predicts the same catalytic runs with a different catalyst family; differences are model-implied associations, not causal effects.")
    fig.savefig(FIG_DIR / "fig_catalyst_family.png")
    plt.close(fig)
    return tab


def figure_catalyst_props(pred: PyrolysisPredictor, dist_rows: pd.DataFrame) -> pd.DataFrame:
    """PD for ZSM-5 runs on Si/Al and catalyst/plastic ratio."""
    z = dist_rows[(dist_rows.catalyst_family == "zsm5")]
    specs = [("si_al", np.geomspace(max(z.si_al.quantile(0.05), 5), z.si_al.quantile(0.95), 20)),
             ("cat_to_plastic", np.linspace(z.cat_to_plastic.quantile(0.05), z.cat_to_plastic.quantile(0.95), 20))]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True)
    tabs = []
    for ax, (var, grid) in zip(axes, specs):
        c = pd_curve(pred, z, var, grid)
        tabs.append(c.melt(id_vars=var, var_name="product", value_name="yield").rename(columns={var: "value"}).assign(variable=var))
        for p in PRODUCTS:
            ax.plot(c[var], c[p], color=PRODUCT_COLORS[p])
            ax.text(grid[-1] * (1.03 if var == "si_al" else 1.0) + (0 if var == "si_al" else 0.02 * grid[-1]), c[p].iloc[-1], p,
                    color=TEXT2, va="center", fontsize=8.5)
        if var == "si_al":
            ax.set_xscale("log")
        ax.set_xlabel(PRETTY[var])
        ax.set_title(f"ZSM-5 runs: {PRETTY[var].split(' (')[0]}", loc="left")
    axes[0].set_ylabel("Predicted yield, wt% (PD average)")
    caption(fig, f"Partial dependence over the {len(z)} ZSM-5 runs of the distribution set, within the 5–95th percentile of reported values.")
    fig.savefig(FIG_DIR / "fig_pd_zsm5.png")
    plt.close(fig)
    return pd.concat(tabs)


def main() -> None:
    """Compute all interpretation artefacts."""
    apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pred = PyrolysisPredictor.load()
    df = load_curated()
    dist_rows = df[df["use_distribution_model"]].reset_index(drop=True)
    print(shap_oil().head(12))
    print(shap_products().head(12))
    figure_temperature_pd(pred, dist_rows).to_csv(RESULTS_DIR / "pd_temperature.csv", index=False)
    print(figure_plastic_type(pred, dist_rows).round(1))
    print(figure_catalyst(pred, dist_rows).round(1))
    figure_catalyst_props(pred, dist_rows).to_csv(RESULTS_DIR / "pd_zsm5.csv", index=False)
    pd.read_csv(RESULTS_DIR / "pd_temperature.csv").pipe(
        lambda d: d.loc[d.groupby("subset")["oil"].idxmax()]).to_csv(RESULTS_DIR / "pd_temperature_oil_max.csv", index=False)


if __name__ == "__main__":
    main()
