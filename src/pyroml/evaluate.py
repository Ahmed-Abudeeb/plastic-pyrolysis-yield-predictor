"""Grouped cross-validation, uncertainty calibration and leakage analysis.

Run with ``python -m pyroml.evaluate``. Writes CSV/Markdown tables to ``results/``.

Protocol
--------
* Splits: ``GroupKFold(5, shuffle=True)`` with the source DOI as group, repeated
  with 3 seeds (0, 1, 2) -> 15 held-out folds per model. Every row of a test
  paper is unseen by the model during training.
* Metrics: RMSE, MAE and R^2 in wt% on the held-out papers, mean +/- std over folds.
* Distribution task: models predict 2 ILR coordinates (metrics on the
  back-transformed wt%), compared with an ablation that predicts the three
  yields directly and renormalises them to 100 wt%. The better approach under
  grouped CV (direct + renormalise) is the one deployed.
* Uncertainty: a group-bootstrap ensemble supplies a spread ``sigma``; a
  normalised split-conformal scale factor is estimated on the *other* folds'
  out-of-paper residuals and applied to the held-out fold, giving an honest
  coverage estimate for new papers.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from pyroml.compositional import close, ilr_inv


def close_members(m: np.ndarray) -> np.ndarray:
    """Clip direct yield predictions at 0 and renormalise each to 100 wt% (works on any leading dims)."""
    m = np.clip(m, 1e-6, None)
    return 100.0 * m / m.sum(axis=-1, keepdims=True)
from pyroml.config import MODEL_DIR, PRODUCTS, RESULTS_DIR, SEED
from pyroml.features import distribution_task, load_curated, oil_task
from pyroml.models import MODEL_NAMES, GroupBootstrapEnsemble, make_model

CV_SEEDS: tuple[int, ...] = (0, 1, 2)
N_SPLITS = 5
ALPHA = 0.10  # 90 % prediction intervals


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def regression_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """RMSE, MAE and R^2 for one target."""
    err = p - y
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - np.sum(err**2) / ss_tot) if ss_tot > 0 else np.nan,
    }


def summarise(fold_metrics: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Mean and std over folds."""
    g = fold_metrics.groupby(by)[["rmse", "mae", "r2"]]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std"))
    return out.reset_index()


def splitter(seed: int, grouped: bool = True):
    """GroupKFold (default) or plain shuffled KFold for the leakage comparison."""
    return GroupKFold(N_SPLITS, shuffle=True, random_state=seed) if grouped else KFold(N_SPLITS, shuffle=True, random_state=seed)


# --------------------------------------------------------------------------- #
# Cross-validation runners
# --------------------------------------------------------------------------- #
@dataclass
class CVResult:
    """Out-of-fold predictions and per-fold metrics."""

    oof: pd.DataFrame
    folds: pd.DataFrame


def cv_oil(models: list[str], seeds=CV_SEEDS, grouped: bool = True) -> CVResult:
    """Cross-validate single-output oil-yield models."""
    X, y, g = oil_task(load_curated())
    oof, folds = [], []
    for name in models:
        for seed in seeds:
            t0 = time.time()
            for k, (tr, te) in enumerate(splitter(seed, grouped).split(X, y, g)):
                p = make_model(name).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
                oof.append(pd.DataFrame({"model": name, "seed": seed, "fold": k, "row": te, "group": g[te], "y": y[te], "pred": p}))
                folds.append({"model": name, "seed": seed, "fold": k, "product": "oil", **regression_metrics(y[te], p)})
            print(f"  oil | {name:16s} seed={seed} {'grouped' if grouped else 'random '} {time.time() - t0:5.1f}s", flush=True)
    return CVResult(pd.concat(oof, ignore_index=True), pd.DataFrame(folds))


def _direct_normalised_lightgbm():
    """Ablation: predict the three yields directly, then rescale to 100 wt%."""
    return make_model("lightgbm", multi_output=True)


def cv_distribution(models: list[str], seeds=CV_SEEDS, grouped: bool = True, ablation: bool = True) -> CVResult:
    """Cross-validate 3-product models fitted in ILR space (plus a direct+normalise ablation)."""
    X, Y, Z, g = distribution_task(load_curated())
    runs = [(m, "ilr") for m in models] + ([("lightgbm", "direct_normalised")] if ablation else [])
    oof, folds = [], []
    for name, mode in runs:
        label = name if mode == "ilr" else f"{name}_direct_normalised"
        for seed in seeds:
            t0 = time.time()
            for k, (tr, te) in enumerate(splitter(seed, grouped).split(X, Y, g)):
                if mode == "ilr":
                    m = make_model(name, multi_output=True).fit(X.iloc[tr], Z[tr])
                    P = ilr_inv(m.predict(X.iloc[te]))
                    raw_sum = np.full(len(te), 100.0)
                else:
                    m = _direct_normalised_lightgbm().fit(X.iloc[tr], Y[tr])
                    raw = m.predict(X.iloc[te])
                    raw_sum = raw.sum(axis=1)
                    P = close(np.clip(raw, 1e-6, None))
                df = pd.DataFrame({"model": label, "seed": seed, "fold": k, "row": te, "group": g[te], "raw_sum": raw_sum})
                for j, prod in enumerate(PRODUCTS):
                    df[f"y_{prod}"], df[f"pred_{prod}"] = Y[te, j], P[:, j]
                    folds.append({"model": label, "seed": seed, "fold": k, "product": prod, **regression_metrics(Y[te, j], P[:, j])})
                oof.append(df)
            print(f"  dist | {label:28s} seed={seed} {time.time() - t0:5.1f}s", flush=True)
    return CVResult(pd.concat(oof, ignore_index=True), pd.DataFrame(folds))


# --------------------------------------------------------------------------- #
# Uncertainty quantification
# --------------------------------------------------------------------------- #
def conformal_scale(scores: np.ndarray, alpha: float = ALPHA) -> float:
    """Finite-sample conformal quantile of non-conformity scores."""
    s = np.sort(np.asarray(scores, dtype=float))
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))  # k-th smallest score (1-based)
    return float(s[min(k, len(s)) - 1])


def _uq_cv(X, T, g, to_products, n_members: int, multi: bool) -> pd.DataFrame:
    """Out-of-paper ensemble mean/std for every row (one CV shuffle)."""
    rows = []
    for k, (tr, te) in enumerate(splitter(SEED).split(X, T, g)):
        ens = GroupBootstrapEnsemble(lambda: make_model("lightgbm", multi_output=multi), n_members=n_members)
        ens.fit(X.iloc[tr], T[tr], g[tr])
        members = to_products(ens.predict_members(X.iloc[te]))  # (B, n, n_products)
        rows.append(pd.DataFrame({
            "fold": k, "row": te, "group": g[te],
            **{f"mu_{i}": members.mean(0)[:, i] for i in range(members.shape[2])},
            **{f"sd_{i}": members.std(0, ddof=1)[:, i] for i in range(members.shape[2])},
        }))
    return pd.concat(rows, ignore_index=True).sort_values("row").reset_index(drop=True)


def evaluate_intervals(uq: pd.DataFrame, Y: np.ndarray, names: list[str], alpha: float = ALPHA) -> pd.DataFrame:
    """Cross-fold calibrated coverage and width of normalised conformal intervals.

    For held-out fold k the scale factor is the conformal quantile of
    ``|y - mu| / sd`` over all *other* folds, so calibration never sees fold k.
    The ``sd``-free variant (constant width) is reported for comparison.
    """
    out = []
    for i, name in enumerate(names):
        y, mu, sd = Y[:, i], uq[f"mu_{i}"].to_numpy(), uq[f"sd_{i}"].to_numpy() + 1e-3
        res = np.abs(y - mu)
        for variant in ("normalised", "constant"):
            cover, width = np.zeros(len(y), bool), np.zeros(len(y))
            for k in uq["fold"].unique():
                te = uq["fold"].to_numpy() == k
                s = res / sd if variant == "normalised" else res
                c = conformal_scale(s[~te], alpha)
                half = c * sd[te] if variant == "normalised" else np.full(te.sum(), c)
                cover[te], width[te] = res[te] <= half, 2 * half
            out.append({"product": name, "method": variant, "nominal": 1 - alpha,
                        "coverage": cover.mean(), "mean_width": width.mean(), "median_width": np.median(width),
                        "spearman_sd_vs_abs_error": pd.Series(sd).corr(pd.Series(res), method="spearman")})
    return pd.DataFrame(out)


def gp_interval_check(alpha: float = ALPHA) -> pd.DataFrame:
    """Coverage of the Gaussian process's own predictive intervals (oil task, one shuffle)."""
    from scipy.stats import norm

    X, y, g = oil_task(load_curated())
    z = norm.ppf(1 - alpha / 2)
    cover, width = [], []
    for tr, te in splitter(SEED).split(X, y, g):
        pipe = make_model("gaussian_process").fit(X.iloc[tr], y[tr])
        mu, sd = pipe.named_steps["model"].predict(pipe.named_steps["pre"].transform(X.iloc[te]), return_std=True)
        cover.append(np.abs(y[te] - mu) <= z * sd)
        width.append(2 * z * sd)
    return pd.DataFrame([{"product": "oil", "method": "gaussian_process_native", "nominal": 1 - alpha,
                          "coverage": np.concatenate(cover).mean(), "mean_width": np.concatenate(width).mean(),
                          "median_width": np.median(np.concatenate(width)), "spearman_sd_vs_abs_error": np.nan}])


# --------------------------------------------------------------------------- #
# Lab-offset ("few-shot calibration") experiment
# --------------------------------------------------------------------------- #
def lab_offset_experiment(oof: pd.DataFrame, k_values=(1, 2, 3), min_rows: int = 6, n_draws: int = 50) -> pd.DataFrame:
    """How much does knowing *k* runs from a new lab help?

    For each held-out paper with >= ``min_rows`` rows, ``k`` rows are drawn at
    random, the mean out-of-paper residual on them is used as a constant bias
    correction, and RMSE is computed on the paper's remaining rows. Uses the
    grouped OOF predictions, so the model itself never saw the paper.
    """
    rng = np.random.default_rng(SEED)
    rows = []
    for (seed, grp), d in oof.groupby(["seed", "group"]):
        if len(d) < min_rows:
            continue
        r = (d["y"] - d["pred"]).to_numpy()
        for k in k_values:
            for _ in range(n_draws):
                idx = rng.permutation(len(r))
                cal, ev = idx[:k], idx[k:]
                rows.append({"k": k, "seed": seed, "group": grp, "rmse_raw": np.sqrt(np.mean(r[ev] ** 2)),
                             "rmse_corrected": np.sqrt(np.mean((r[ev] - r[cal].mean()) ** 2))})
    d = pd.DataFrame(rows)
    return d.groupby("k")[["rmse_raw", "rmse_corrected"]].mean().reset_index().assign(
        n_papers=d.groupby("k")["group"].nunique().to_numpy())


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def _fmt(s: pd.DataFrame) -> pd.DataFrame:
    return s.assign(**{m: s[f"{m}_mean"].map("{:.2f}".format) + " ± " + s[f"{m}_std"].map("{:.2f}".format)
                       for m in ("rmse", "mae", "r2")})[[c for c in s.columns if not c.endswith(("_mean", "_std"))] + ["rmse", "mae", "r2"]]


def main(models: list[str] | None = None, n_members: int = 20) -> None:
    """Run the full evaluation and write tables to ``results/``."""
    models = models or MODEL_NAMES
    RESULTS_DIR.mkdir(exist_ok=True)
    print("[1/5] oil yield, grouped CV")
    oil = cv_oil(models)
    oil.oof.to_csv(RESULTS_DIR / "oof_oil.csv", index=False)
    oil_sum = summarise(oil.folds, ["model"]).sort_values("rmse_mean")
    oil_sum.to_csv(RESULTS_DIR / "metrics_oil_grouped.csv", index=False)

    print("[2/5] product distribution, grouped CV")
    dist = cv_distribution(models)
    dist.oof.to_csv(RESULTS_DIR / "oof_distribution.csv", index=False)
    dist_sum = summarise(dist.folds, ["model", "product"])
    dist_sum.to_csv(RESULTS_DIR / "metrics_distribution_grouped.csv", index=False)

    print("[3/5] leakage check: random KFold vs GroupKFold")
    leak = []
    for name in ("ridge", "lightgbm"):
        r = summarise(cv_oil([name], grouped=False).folds, ["model"]).assign(split="random KFold")
        leak.append(r)
    leak.append(oil_sum[oil_sum.model.isin(["ridge", "lightgbm"])].assign(split="GroupKFold by DOI"))
    leak = pd.concat(leak, ignore_index=True)
    leak.to_csv(RESULTS_DIR / "leakage_random_vs_grouped.csv", index=False)

    run_uq(n_members)


def run_uq(n_members: int = 20) -> None:
    """Steps 4-5: uncertainty calibration of the deployed models and lab-offset experiment."""
    print("[4/5] uncertainty calibration (deployed models: LightGBM oil; LightGBM direct + renormalise)")
    df = load_curated()
    Xo, yo, go = oil_task(df)
    uq_oil = _uq_cv(Xo, yo, go, lambda m: m[..., None], n_members, multi=False)
    uq_oil.to_csv(RESULTS_DIR / "uq_oof_oil.csv", index=False)
    Xd, Yd, Zd, gd = distribution_task(df)
    uq_dist = _uq_cv(Xd, Yd, gd, close_members, n_members, multi=True)
    uq_dist.to_csv(RESULTS_DIR / "uq_oof_distribution.csv", index=False)
    cal = pd.concat([
        evaluate_intervals(uq_oil, yo[:, None], ["oil (oil-only model)"]),
        evaluate_intervals(uq_dist, Yd, [f"{p} (distribution model)" for p in PRODUCTS]),
        gp_interval_check(),
    ], ignore_index=True)
    cal.to_csv(RESULTS_DIR / "uncertainty_calibration.csv", index=False)
    print("[5/5] lab-offset calibration experiment")
    oof = pd.read_csv(RESULTS_DIR / "oof_oil.csv")
    lab_offset_experiment(oof[oof.model == "lightgbm"]).to_csv(RESULTS_DIR / "lab_offset_experiment.csv", index=False)
    (RESULTS_DIR / "run_info.json").write_text(json.dumps({"cv_seeds": CV_SEEDS, "n_splits": N_SPLITS, "alpha": ALPHA,
                                                             "n_members": n_members}, indent=2))
    write_summary()


def write_summary() -> None:
    """Assemble results/model_comparison.md from the CSV outputs."""
    oil_sum = pd.read_csv(RESULTS_DIR / "metrics_oil_grouped.csv")
    dist_sum = pd.read_csv(RESULTS_DIR / "metrics_distribution_grouped.csv")
    leak = pd.read_csv(RESULTS_DIR / "leakage_random_vs_grouped.csv")
    cal = pd.read_csv(RESULTS_DIR / "uncertainty_calibration.csv")
    lab = pd.read_csv(RESULTS_DIR / "lab_offset_experiment.csv")
    df = load_curated()
    _, yo, go = oil_task(df)
    _, Yd, _, gd = distribution_task(df)
    md = ["# Model comparison (GroupKFold by source DOI, 5 folds x 3 shuffles)\n",
          f"Oil-yield task: n = {len(yo)} runs from {len(np.unique(go))} papers.\n",
          _fmt(oil_sum).to_markdown(index=False), "\n",
          f"\nProduct-distribution task: n = {len(Yd)} runs from {len(np.unique(gd))} papers. RMSE (wt%):\n",
          _fmt(dist_sum).pivot(index="model", columns="product", values="rmse")[list(PRODUCTS)].to_markdown(), "\n",
          "\n## Leakage check (oil yield)\n", _fmt(leak).to_markdown(index=False), "\n",
          "\n## Uncertainty calibration (90 % nominal, held-out papers)\n", cal.round(3).to_markdown(index=False), "\n",
          "\n## Lab-offset calibration (oil, LightGBM)\n", lab.round(2).to_markdown(index=False), "\n"]
    (RESULTS_DIR / "model_comparison.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    import sys

    run_uq() if "--uq-only" in sys.argv else main()
