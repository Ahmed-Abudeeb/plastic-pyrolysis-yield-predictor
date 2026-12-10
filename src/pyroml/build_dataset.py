"""Build the curated, provenance-carrying dataset from the pinned upstream compilation.

Run with ``python -m pyroml.build_dataset``.

Design rules (see ``data/DATA_CARD.md``):

* Only rows that carry a DOI and row-level extraction evidence are kept
  (the ``Added_Rows_Batch*`` audit sheets of the upstream workbook).
* No value is imputed, estimated or back-calculated *into the data file*.
  Derived columns are deterministic functions of reported fields and are
  named so that they cannot be mistaken for reported values.
* Questionable rows are flagged (``qc_flags``), not silently dropped; the
  modelling-inclusion decision is stored in explicit boolean columns.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd

from pyroml.chemistry import blend_elemental
from pyroml.config import (
    CURATED_CSV,
    POLYMER_COLS,
    RAW_SHA256,
    RAW_XLSX,
    REFERENCES_CSV,
    UPSTREAM_COMMIT,
    UPSTREAM_REPO,
)

RENAME: dict[str, str] = {
    "HDPE (wt%)": "hdpe_wt",
    "LDPE (wt%)": "ldpe_wt",
    "LLDPE (wt%)": "lldpe_wt",
    "PP (wt%)": "pp_wt",
    "PS (wt%)": "ps_wt",
    "PVC (wt%)": "pvc_wt",
    "PET (wt%)": "pet_wt",
    "Plastic Source (Virgin/Waste)": "plastic_source",
    "Heating Rate (C/min)": "heating_rate_c_min",
    "Reaction Temperature (C)": "temperature_c",
    "Reaction Time (min)": "reaction_time_min",
    "Plastic Particle Size (mm)": "particle_size_mm",
    "Operation Mode": "operation_mode",
    "Reactor Type": "reactor_type",
    "Catalyst Loading (wt%)": "catalyst_loading_wt",
    "Plastic/Catalyst Ratio (P/C)": "plastic_to_cat",
    "Total Acidity (umol/g)": "acidity_umol_g",
    "Si/Al Ratio": "si_al",
    "SBET (m2/g)": "sbet_m2_g",
    "Catalytic Mode (In-situ/Ex-situ)": "catalytic_mode",
    "Gas Yield (wt%)": "gas_yield_wt",
    "Oil Yield (wt%)": "oil_yield_wt",
    "Solid Yield (wt%)": "solid_yield_wt",
    "Research_Paper_Name": "source_citation",
    "DOI": "doi",
    "Run_Label": "run_label",
    "Oil_Value_Basis": "value_basis",
    "Oil_Yield_Evidence": "yield_evidence",
    "Composition_Evidence": "feed_evidence",
    "Flags": "extraction_notes",
    "Candidate_ID": "upstream_candidate_id",
    "Source_ID": "upstream_source_id",
    "Group_ID": "upstream_group_id",
    "Excel_Row": "upstream_excel_row",
    "batch": "upstream_batch",
}

# --------------------------------------------------------------------------- #
# Keyword rules. Order matters: the first matching family wins.
# --------------------------------------------------------------------------- #
CATALYST_RULES: list[tuple[str, str]] = [
    ("zsm5", r"ZSM-?5|H-?ZSM|\bMFI\b"),
    ("y_zeolite", r"\b[HBL]?-?US-?Y\b|\bH-?Y[\d.]*\b|,\s*Y,|\bNaY\b|\bREY\b|\bZY-?\d|Y[- ]zeolite|zeolite[- ]Y\b|\bFAU\b"),
    ("beta_zeolite", r"\bH?-?beta\b|H-?BEA\b|Hβ|zeolite β"),
    ("fcc", r"\bFCC\b|equilibrium catalyst|\bE-?cat\d*\b|cracking catalyst"),
    ("other_zeolite", r"natural zeolite|mordenite|\bH?MOR\b|clinoptilolite|\bClin\.?|\bH?SCLZ|\bH?NZ\b|\bHZ\b|\bZ-?N\b|-ZN\b|"
                      r"silicalite|SAPO|ferrierite|zeolite"),
    ("mesoporous_silica", r"MCM-?4[18]|SBA-?1[56]|\bHMS\d*\b|-HMS|KIT-?6"),
    ("silica_alumina", r"SiO2-?Al2O3|silica-?alumina|\bASA\b|\bSA\b|\bSiAl\b|SAHA|\bSiO2\b"),
    ("clay", r"clay|kaolin|\bKC\b|bentonite|montmorillonite|halloysite|\bHH\b|\bHNT\b|saponite|ATOS|pillared|attapulgite|sepiolite|illite"),
    ("metal_oxide_salt", r"\bCaO\b|\bMgO\b|\bZnO\b|\bBaO\b|dolomite|CO3|CaC2|red mud|Fe2O3|TiO2|\bAl2O3\b|alumina|"
                         r"hydrotalcite|zirconia|ZrO2|CeO2|MoO3|AlCl3|TiCl[34]|\bHPW\b|Al-Mg|\bZn\b|Zn-|seashell|shell"),
    ("carbon", r"activated carbon|\bC?AC\d?\b|biochar|carbon"),
]
THERMAL_LABEL = re.compile(r"\bthermal\b|no catalyst|non-?catalytic|without catalyst|uncatal|\bblank\b", re.I)
THERMAL_NOTE = re.compile(r"non-?catalytic", re.I)
NOT_ZSM5 = re.compile(r"NON-ZSM-?5|NOT ZSM-?5", re.I)

REACTOR_CLASS: dict[str, str] = {
    "Batch": "batch",
    "Stirred Tank": "batch",
    "Stirred reactor": "batch",
    "Fixed Bed": "fixed_bed",
    "Tube reactor": "fixed_bed",
    "Fluidized Bed": "fluidized_spouted",
    "Conical spouted bed reactor": "fluidized_spouted",
    "Microwave reactor": "microwave",
}

DOI_PATTERN = re.compile(r"^10\.\d{4,9}/\S+$")
DIGITISED = re.compile(r"graph|figure|digitis|digitiz", re.I)


def classify_catalyst(label: str, notes: str, citation: str = "") -> str:
    """Assign a catalyst family by keyword rules.

    Priority: run label, then extraction notes, then the citation string. The
    citation is only used when it names exactly one family (papers often
    compare several catalysts, in which case the run label must decide).
    """
    for text in (label, NOT_ZSM5.sub(" ", notes)):
        for fam, pat in CATALYST_RULES:
            if re.search(pat, text, flags=re.I):
                return fam
    hits = {fam for fam, pat in CATALYST_RULES if re.search(pat, NOT_ZSM5.sub(" ", citation), flags=re.I)}
    return hits.pop() if len(hits) == 1 else "other_unspecified"


def load_raw() -> pd.DataFrame:
    """Load the DOI-carrying rows of the upstream workbook joined to their audit records."""
    digest = hashlib.sha256(RAW_XLSX.read_bytes()).hexdigest()
    if digest != RAW_SHA256:
        raise ValueError(f"Raw file checksum mismatch: {digest}")
    xl = pd.ExcelFile(RAW_XLSX)
    main = xl.parse("ML_Dataset")
    audit = pd.concat(
        [xl.parse(s).assign(batch=s.replace("Added_Rows_", "")) for s in xl.sheet_names if s.startswith("Added_Rows")],
        ignore_index=True,
    )
    rows = main.iloc[audit["Excel_Row"].to_numpy() - 2].reset_index(drop=True)  # header + 1-based
    if not (rows["Group_ID"].to_numpy() == audit["Group_ID"].to_numpy()).all():
        raise ValueError("Audit rows do not align with ML_Dataset rows")
    df = pd.concat([audit, rows.drop(columns=["Group_ID"])], axis=1).rename(columns=RENAME)
    return df


def build(df: pd.DataFrame) -> pd.DataFrame:
    """Clean, harmonise, derive features and QC-flag the raw rows."""
    out = df.copy()
    for c in ["source_citation", "run_label", "value_basis", "yield_evidence", "feed_evidence", "extraction_notes"]:
        out[c] = out[c].fillna("").astype(str).str.strip()
    out["doi"] = out["doi"].astype(str).str.strip().str.lower()

    # ---------------- feedstock ----------------
    comp = out[POLYMER_COLS]
    out["polymer_sum_wt"] = comp.sum(axis=1, min_count=1)
    out["composition_known"] = out["polymer_sum_wt"].fillna(0) > 0
    # When at least one polymer fraction is reported, blank polymer cells mean "absent" (0 wt%).
    known = out["composition_known"]
    out.loc[known, POLYMER_COLS] = comp.loc[known].fillna(0.0)
    out.loc[~known, POLYMER_COLS] = np.nan
    out["other_wt"] = (100.0 - out["polymer_sum_wt"]).clip(lower=0).where(out["composition_known"])
    el = blend_elemental(out[POLYMER_COLS].rename(columns=lambda c: c.replace("_wt", "")))
    el.loc[~out["composition_known"]] = np.nan
    out = pd.concat([out, el], axis=1)

    def feed_class(r: pd.Series) -> str:
        if not r["composition_known"]:
            return "unknown"
        w = r[POLYMER_COLS].astype(float)
        top = w.idxmax()
        return top.replace("_wt", "").upper() if w[top] >= 95 else "mixed"

    out["feedstock_class"] = out.apply(feed_class, axis=1)
    out["is_waste"] = out["plastic_source"].map({"Waste": 1.0, "Virgin": 0.0})

    # ---------------- reactor ----------------
    out["reactor_class"] = out["reactor_type"].map(REACTOR_CLASS).fillna("unknown")
    out["operation_mode"] = out["operation_mode"].str.lower().str.replace("-", "_").fillna("unknown")

    # ---------------- catalyst ----------------
    has_ratio = out["plastic_to_cat"].notna() | out["catalyst_loading_wt"].notna()
    has_mode = out["catalytic_mode"].notna()
    thermal_txt = out["run_label"].str.contains(THERMAL_LABEL) | out["extraction_notes"].str.contains(THERMAL_NOTE)
    fam = [classify_catalyst(lab, n, c) for lab, n, c in zip(out["run_label"], out["extraction_notes"], out["source_citation"])]
    out["catalyst_family"] = fam
    catalytic = (has_ratio | has_mode) & ~(thermal_txt & ~has_ratio)
    out["is_catalytic"] = catalytic.astype(float)
    out.loc[~catalytic, "catalyst_family"] = "none"
    out["catalytic_mode"] = out["catalytic_mode"].str.lower().str.replace("-", "_")
    out.loc[~catalytic, "catalytic_mode"] = "none"
    out["catalytic_mode"] = out["catalytic_mode"].fillna("unknown")
    # Harmonise the catalyst amount to a single, thermal-friendly variable:
    # catalyst-to-plastic mass ratio (0 for thermal runs).
    out["cat_to_plastic"] = 1.0 / out["plastic_to_cat"]
    out.loc[out["plastic_to_cat"].isna() & out["catalyst_loading_wt"].notna(), "cat_to_plastic"] = (
        out["catalyst_loading_wt"] / 100.0
    )
    out.loc[~catalytic, "cat_to_plastic"] = 0.0
    for c in ["acidity_umol_g", "si_al", "sbet_m2_g"]:
        out.loc[~catalytic, c] = np.nan  # catalyst properties are undefined for thermal runs

    # ---------------- yields & QC ----------------
    y = out[["oil_yield_wt", "gas_yield_wt", "solid_yield_wt"]]
    out["n_yields_reported"] = y.notna().sum(axis=1)
    out["closure_wt"] = y.sum(axis=1, min_count=3)
    notes = out["extraction_notes"]
    flags: dict[str, pd.Series] = {
        "composition_unknown": ~out["composition_known"],
        "temperature_missing": out["temperature_c"].isna(),
        "yield_out_of_range": ((y < 0) | (y > 100)).any(axis=1),
        "closure_low": out["closure_wt"] < 90,
        "closure_high": out["closure_wt"] > 110,
        "gas_by_difference": notes.str.contains(r"gas (?:by|=|from|calculated by|obtained by) ?difference|gas by diff", case=False, regex=True),
        "solid_includes_catalyst": notes.str.contains(r"(?:char|solid|residue)[^.]{0,40}includ\w* (?:the )?catalyst", case=False, regex=True),
        "digitised_from_figure": out["value_basis"].str.contains(DIGITISED),
        "approximate_value": (notes + " " + out["yield_evidence"]).str.contains(r"approx|~\d", case=False, regex=True),
        "catalyst_label_conflict": thermal_txt & has_ratio,
        # Product-definition conventions documented by the extractor (see DATA_CARD).
        "oil_includes_c5_c9_resplit": notes.str.contains(r"C5-C9|C5\+", regex=True),
        "solid_is_unconverted_polymer": notes.str.contains(r"unconverted|unreacted|100 - conversion|Madrid convention", case=False, regex=True),
        "wax_excluded_from_oil": notes.str.contains(r"wax[^.]{0,40}excluded", case=False, regex=True),
        "not_final_yield": notes.str.contains(r"NOT a final yield|partial conversion|not a full mass balance|solid/coke excluded|excludes gas \(not measured\)", case=False, regex=True),
        "catalyst_family_unresolved": out["catalyst_family"].eq("other_unspecified"),
        # Physically implausible catalyst descriptors (kept as reported; for review).
        "catalyst_property_suspect": (out["acidity_umol_g"] > 3000) | (out["sbet_m2_g"] > 2000),
        "nonplastic_fraction_present": out["other_wt"].fillna(0) > 1,
    }
    key = ["doi", *POLYMER_COLS, "temperature_c", "reaction_time_min", "heating_rate_c_min", "cat_to_plastic",
           "catalyst_family", "oil_yield_wt", "gas_yield_wt", "solid_yield_wt"]
    flags["duplicate_within_source"] = out.duplicated(subset=key, keep="first")
    key_x = [k for k in key if k != "doi"]
    dup_any = out.duplicated(subset=key_x, keep=False)
    n_doi = out.groupby(key_x, dropna=False)["doi"].transform("nunique")
    flags["duplicate_across_sources"] = dup_any & (n_doi > 1)
    fl = pd.DataFrame(flags).fillna(False)
    out["conv_oil_incl_c5_c9"] = fl["oil_includes_c5_c9_resplit"].astype(float)
    out["conv_solid_is_unconverted"] = fl["solid_is_unconverted_polymer"].astype(float)
    out["conv_wax_excluded_from_oil"] = fl["wax_excluded_from_oil"].astype(float)
    out["qc_flags"] = fl.apply(lambda r: ";".join(k for k, v in r.items() if v), axis=1)

    base_ok = ~(fl["composition_unknown"] | fl["temperature_missing"] | fl["yield_out_of_range"] | fl["not_final_yield"]
                | fl["duplicate_within_source"] | fl["duplicate_across_sources"])
    out["use_oil_model"] = base_ok & out["oil_yield_wt"].notna()
    out["use_distribution_model"] = (
        base_ok & (out["n_yields_reported"] == 3) & ~fl["closure_low"] & ~fl["closure_high"]
        & ~fl["solid_includes_catalyst"]
    )

    # ---------------- provenance ----------------
    out = out.sort_values(["doi", "upstream_excel_row"]).reset_index(drop=True)
    out.insert(0, "record_id", [f"PPY-{i + 1:04d}" for i in range(len(out))])
    out["doi_url"] = "https://doi.org/" + out["doi"]
    out["curation_source"] = f"{UPSTREAM_REPO}@{UPSTREAM_COMMIT[:12]}"

    cols = [
        "record_id", "doi", "doi_url", "source_citation", "run_label",
        *POLYMER_COLS, "other_wt", "polymer_sum_wt", "feedstock_class", "plastic_source", "is_waste",
        "c_wt_theor", "h_wt_theor", "o_wt_theor", "cl_wt_theor", "h_to_c_molar",
        "temperature_c", "heating_rate_c_min", "reaction_time_min", "particle_size_mm",
        "reactor_type", "reactor_class", "operation_mode",
        "is_catalytic", "catalyst_family", "catalytic_mode", "plastic_to_cat", "cat_to_plastic", "catalyst_loading_wt",
        "acidity_umol_g", "si_al", "sbet_m2_g",
        "oil_yield_wt", "gas_yield_wt", "solid_yield_wt", "n_yields_reported", "closure_wt",
        "conv_oil_incl_c5_c9", "conv_solid_is_unconverted", "conv_wax_excluded_from_oil",
        "qc_flags", "use_oil_model", "use_distribution_model",
        "value_basis", "yield_evidence", "feed_evidence", "extraction_notes",
        "upstream_group_id", "upstream_candidate_id", "upstream_source_id", "upstream_batch", "upstream_excel_row",
        "curation_source",
    ]
    return out[cols]


def references_table(cur: pd.DataFrame) -> pd.DataFrame:
    """One row per source DOI with row counts and the compiler's citation string."""
    g = cur.groupby("doi")
    ref = pd.DataFrame({
        "doi": g.size().index,
        "doi_url": "https://doi.org/" + g.size().index.to_series().to_numpy(),
        "citation_as_compiled": g["source_citation"].agg(lambda s: s.value_counts().index[0]).to_numpy(),
        "n_rows": g.size().to_numpy(),
        "n_rows_oil_model": g["use_oil_model"].sum().to_numpy(),
        "n_rows_distribution_model": g["use_distribution_model"].sum().to_numpy(),
        "feedstocks": g["feedstock_class"].agg(lambda s: ";".join(sorted(set(s)))).to_numpy(),
        "catalyst_families": g["catalyst_family"].agg(lambda s: ";".join(sorted(set(s)))).to_numpy(),
    })
    return ref.sort_values("n_rows", ascending=False).reset_index(drop=True)


def main() -> None:
    """Build and write the curated dataset and reference table."""
    raw = load_raw()
    raw["doi"] = raw["doi"].astype(str).str.strip().str.lower()
    has_doi = raw["doi"].str.match(DOI_PATTERN)
    # Sources without a DOI (theses, a non-peer-reviewed preprint, a journal
    # without DOIs) are kept out of the curated core but listed for transparency.
    excl = raw.loc[~has_doi]
    excl.to_csv(CURATED_CSV.parent / "excluded_no_doi.csv", index=False)
    print(f"excluded {len(excl)} rows from {excl['doi'].nunique()} sources without a DOI")
    cur = build(raw.loc[has_doi].reset_index(drop=True))
    CURATED_CSV.parent.mkdir(parents=True, exist_ok=True)
    cur.to_csv(CURATED_CSV, index=False)
    refs = references_table(cur)
    refs.to_csv(REFERENCES_CSV, index=False)
    flags = cur["qc_flags"].replace("", np.nan).str.get_dummies(sep=";").sum().sort_values(ascending=False)
    print(f"rows={len(cur)} sources={cur['doi'].nunique()}")
    print(f"oil-model rows={cur['use_oil_model'].sum()} (sources={cur.loc[cur.use_oil_model, 'doi'].nunique()})")
    print(f"distribution rows={cur['use_distribution_model'].sum()} "
          f"(sources={cur.loc[cur.use_distribution_model, 'doi'].nunique()})")
    print("QC flags:\n" + flags.to_string())
    print(cur["catalyst_family"].value_counts().to_string())
    print(cur["feedstock_class"].value_counts().to_string())


if __name__ == "__main__":
    main()
