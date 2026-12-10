"""Generate the narrative notebooks (executed afterwards with nbconvert).

The notebooks contain no modelling logic of their own: they call the
``pyroml`` package and display its outputs, so the package stays the single
source of truth.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"
SETUP = """import pandas as pd
from IPython.display import Image, Markdown, display
from pyroml.config import RESULTS_DIR, FIG_DIR, DATA_DIR
pd.set_option("display.max_columns", 40); pd.set_option("display.width", 200)"""


def md(s: str):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s: str):
    return nbf.v4.new_code_cell(s.strip())


NOTEBOOKS = {
    "01_dataset_audit.ipynb": [
        md("""# 01 · Dataset audit
What is in the curated dataset, where it came from, and what is wrong with it.
Build it first with `make data`."""),
        code(SETUP),
        code("""from pyroml.features import load_curated
df = load_curated()
print(f"{len(df)} runs, {df.doi.nunique()} DOI-cited papers")
print(f"oil task: {df.use_oil_model.sum()} runs / {df[df.use_oil_model].doi.nunique()} papers")
print(f"full slate: {df.use_distribution_model.sum()} runs / {df[df.use_distribution_model].doi.nunique()} papers")"""),
        md("## Provenance travels with every row"),
        code("""df.sample(3, random_state=1)[["record_id","doi","run_label","value_basis","yield_evidence","extraction_notes",
                                 "oil_yield_wt","gas_yield_wt","solid_yield_wt"]]"""),
        code('Image(FIG_DIR / "fig_data_coverage.png")'),
        md("## QC flags (rows are flagged, not deleted)"),
        code("""df.qc_flags.fillna("").replace("", None).dropna().str.get_dummies(";").sum().sort_values(ascending=False)"""),
        md("""## Product-definition conventions
The biggest data-quality issue is not transcription error but *what different labs call oil and solid*.
These are kept as `conv_*` covariates so the model can separate convention from chemistry."""),
        code("""df.groupby(["conv_oil_incl_c5_c9","conv_solid_is_unconverted"])[["oil_yield_wt","gas_yield_wt","solid_yield_wt"]].median().round(1)"""),
        md("## Sources"),
        code('pd.read_csv(DATA_DIR / "processed" / "references.csv").head(15)'),
    ],
    "02_model_comparison.ipynb": [
        md("""# 02 · Model comparison under grouped cross-validation
All numbers come from `python -m pyroml.evaluate`: GroupKFold by DOI, 5 folds × 3 shuffles.
No run from a test paper is ever seen in training."""),
        code(SETUP),
        code('display(Markdown((RESULTS_DIR / "model_comparison.md").read_text()))'),
        code('Image(FIG_DIR / "fig_model_comparison.png")'),
        md("""## Why grouped CV?
The same model scored with a random split looks much better, because runs from one paper share a hidden
'lab fingerprint' (reactor, condenser, product definitions)."""),
        code('Image(FIG_DIR / "fig_leakage.png")'),
        code('Image(FIG_DIR / "fig_parity.png")'),
        md("## Uncertainty: are the 90 % intervals honest for a new paper?"),
        code('display(pd.read_csv(RESULTS_DIR / "uncertainty_calibration.csv").round(3)); Image(FIG_DIR / "fig_interval_calibration.png")'),
        md("""## A practical consequence: few-shot lab calibration
Most out-of-paper error is a constant per-lab offset. Two or three in-house runs remove much of it."""),
        code('display(pd.read_csv(RESULTS_DIR / "lab_offset_experiment.csv").round(2)); Image(FIG_DIR / "fig_lab_offset.png")'),
        md("## Rows for manual review (largest out-of-paper residuals; none removed)"),
        code('pd.read_csv(RESULTS_DIR / "outlier_review.csv").head(10)'),
    ],
    "03_interpretation_and_optimizer.ipynb": [
        md("""# 03 · What did the model learn, and does it agree with pyrolysis chemistry?
Figures from `python -m pyroml.interpret`; the discussion is in the README."""),
        code(SETUP),
        code('Image(FIG_DIR / "fig_shap_oil.png")'),
        code('pd.read_csv(RESULTS_DIR / "shap_importance_products.csv", index_col=0).head(12).round(2)'),
        md("""## Temperature
Expected from the literature: oil passes through a maximum around 425–500 °C; above it, secondary cracking converts
vapours to gas. With acid catalysts the maximum shifts to lower temperature and the gas yield rises."""),
        code('Image(FIG_DIR / "fig_pd_temperature.png")'),
        code('pd.read_csv(RESULTS_DIR / "pd_temperature_oil_max.csv").round(1)'),
        code('Image(FIG_DIR / "fig_shap_temperature.png")'),
        md("""## Polymer type
Expected: PS (depolymerises to styrene) > PE ≈ PP in oil; PET gives little oil (CO/CO₂ and benzoic and terephthalic solids);
PVC releases HCl and leaves char."""),
        code('Image(FIG_DIR / "fig_plastic_type.png")'),
        md("""## Catalyst
Expected: medium-pore, strongly acidic ZSM-5 cracks deepest (most gas). Large-pore Y, FCC and mesoporous or weakly acidic
materials preserve more liquid."""),
        code('Image(FIG_DIR / "fig_catalyst_family.png")'),
        code('Image(FIG_DIR / "fig_pd_zsm5.png")'),
        md("## What-if optimizer"),
        code("""from pyroml.predictor import PyrolysisPredictor
from pyroml.optimize import optimize
pred = PyrolysisPredictor.load()
optimize(pred, {"hdpe_wt": 100, "is_waste": 1, "particle_size_mm": 3}, target="oil", n_samples=2000, risk=0.5).round(1)"""),
        code("""# Asking for something the literature does not support is flagged, not silently answered
far = pd.DataFrame([{"pet_wt": 100, "temperature_c": 850, "reaction_time_min": 600, "reactor_class": "microwave",
                     "operation_mode": "continuous", "catalyst_family": "beta_zeolite", "catalytic_mode": "ex_situ",
                     "cat_to_plastic": 2.0}])
pred.predict(far)[["oil","oil_lo","oil_hi","ad_status","ad_reasons"]]"""),
    ],
}


def main() -> None:
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb["cells"] = cells
        nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, NB_DIR / name)
        print("wrote", NB_DIR / name)


if __name__ == "__main__":
    main()
