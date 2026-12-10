"""Project-wide paths, column names and constants."""

from __future__ import annotations

from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = ROOT / "data"
RAW_XLSX: Path = DATA_DIR / "raw" / "Final_Source_Aware_ML_Dataset_v050_Batch49.xlsx"
CURATED_CSV: Path = DATA_DIR / "processed" / "plastic_pyrolysis_yields_curated.csv"
REFERENCES_CSV: Path = DATA_DIR / "processed" / "references.csv"
RESULTS_DIR: Path = ROOT / "results"
FIG_DIR: Path = RESULTS_DIR / "figures"
MODEL_DIR: Path = RESULTS_DIR / "models"

#: Upstream compilation this dataset is curated from (pinned commit).
UPSTREAM_REPO = "https://github.com/soham259/catalytic-pyrolysis-oil-yield-ml"
UPSTREAM_COMMIT = "7d84debf33568b03c051a54a09b95fe26c49026c"
RAW_SHA256 = "f5eb825985078c9439904e3ca67579e03d608fb5296ac18e0cfbcff10bbf6a94"

POLYMERS: list[str] = ["hdpe", "ldpe", "lldpe", "pp", "ps", "pvc", "pet"]
POLYMER_COLS: list[str] = [f"{p}_wt" for p in POLYMERS]
PRODUCTS: list[str] = ["oil", "gas", "solid"]
YIELD_COLS: list[str] = [f"{p}_yield_wt" for p in PRODUCTS]
GROUP_COL = "doi"

#: Numeric model features (raw or derived by deterministic rules).
NUMERIC_FEATURES: list[str] = [
    *POLYMER_COLS,
    "other_wt",
    "h_to_c_molar",
    "o_wt_theor",
    "cl_wt_theor",
    "temperature_c",
    "heating_rate_c_min",
    "reaction_time_min",
    "particle_size_mm",
    "cat_to_plastic",
    "acidity_umol_g",
    "si_al",
    "sbet_m2_g",
]
BINARY_FEATURES: list[str] = ["is_catalytic", "is_waste"]
#: Measurement-convention covariates (how the source defined its products). At
#: prediction time they are set to 0 = standard convention (oil = condensed
#: liquid, solid = char/residue, wax counted with oil).
CONVENTION_FEATURES: list[str] = ["conv_oil_incl_c5_c9", "conv_solid_is_unconverted", "conv_wax_excluded_from_oil"]
CATEGORICAL_FEATURES: list[str] = ["reactor_class", "operation_mode", "catalytic_mode", "catalyst_family"]
FEATURES: list[str] = NUMERIC_FEATURES + BINARY_FEATURES + CONVENTION_FEATURES + CATEGORICAL_FEATURES

#: Variables the what-if optimizer is allowed to move (the rest describe the feedstock).
DECISION_VARS: list[str] = [
    "temperature_c",
    "heating_rate_c_min",
    "reaction_time_min",
    "cat_to_plastic",
    "catalyst_family",
    "catalytic_mode",
    "reactor_class",
]

SEED = 42
