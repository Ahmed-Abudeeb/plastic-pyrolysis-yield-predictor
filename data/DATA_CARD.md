# Data card: Plastic Pyrolysis Product Yields (PPY) v0.1

*Format follows "Datasheets for Datasets" (Gebru et al., 2021). The headings map onto a Data in Brief
"Specifications table + Value of the data + Data description + Experimental design" article and onto a Zenodo deposit.*

| | |
|---|---|
| **File** | `data/processed/plastic_pyrolysis_yields_curated.csv` (one row = one reported pyrolysis run) |
| **Size** | 1,930 runs · 204 peer-reviewed sources, each identified by DOI (`data/processed/references.csv`) |
| **Targets** | oil (liquid) yield, gas yield, solid (char/residue/wax) yield, wt% of plastic fed |
| **Modelling subsets** | oil task: 1,831 runs / 192 papers (`use_oil_model`); full slate: 1,227 runs / 152 papers (`use_distribution_model`) |
| **Coverage** | thermal and catalytic pyrolysis of HDPE, LDPE, LLDPE, PP, PS, PET, PVC and blends; 158–900 °C; batch, semi-batch, fixed-bed, fluidised/spouted-bed and microwave reactors; 11 catalyst families |
| **Licence** | Curated table: CC BY 4.0. It derives from an MIT-licensed compilation (see *Provenance*), so redistribution must keep `data/raw/LICENSE_soham259_MIT.txt`. Numbers reported in papers are facts; cite the original DOIs. |
| **Version / build** | Built deterministically by `python -m pyroml.build_dataset` from a SHA-256-pinned raw workbook |

---

## 1. Motivation

ML studies of plastic pyrolysis usually train on a few hundred literature points. They often lack row-level
provenance and are validated with random splits, which leak information between runs of the same paper. This dataset
was assembled so that (i) **every row can be traced to a DOI and to the table, figure or sentence it came from**,
(ii) questionable rows are **flagged rather than silently removed**, and (iii) models can be validated **by
source paper**.

## 2. Provenance and composition

### 2.1 Where the numbers come from

* **Upstream compilation.** `soham259/catalytic-pyrolysis-oil-yield-ml` (GitHub, MIT licence, commit
  `7d84debf33568b03c051a54a09b95fe26c49026c`, file `Final_Source_Aware_ML_Dataset_v050_Batch49.xlsx`,
  SHA-256 `f5eb8259…bf6a94`). It was compiled by S. T. Raut and S. Kewat (IIT Indore) from the original papers.
* **What was kept.** Only the 2,037 rows added in the upstream *audited batches* (`Added_Rows_Batch01…49`). Each of
  these carries a DOI, a run label pointing to the table or figure, the reported evidence for the yield, the feed
  description and free-text extraction notes. Of these, **107 rows from 7 sources without a DOI** (theses, one
  non-peer-reviewed SSRN preprint, one journal without DOIs) were moved to `data/processed/excluded_no_doi.csv`.
* **What was not kept.** The first 1,201 upstream rows (*v0.0x*, 95 groups). They carry only free-text paper
  names. Several are *secondary* compilations (review tables, the Belden et al. 2023 dataset, other ML datasets),
  which would duplicate primary papers under different group labels and leak in grouped CV. Some group labels
  could not be matched to a publication.
* **Not merged (candidates for a future version).** The Belden et al. (2023, *ACS Eng. Au*,
  10.1021/acsengineeringau.2c00038) table of 325 oil yields and a microwave co-pyrolysis table (85 rows,
  `CSML897/Plastic_MAP_UI`, with ultimate and proximate analysis). Both cite their sources only by reference number.
  Mapping those numbers to DOIs needs the SI PDFs, which this build environment could not download (publisher hosts
  blocked).

**No values were invented, estimated or imputed in the data file.** Where the source does not report a quantity,
the cell is empty.

### 2.2 How the upstream extractor read the papers (`value_basis`)

| basis | runs | note |
|---|---:|---|
| Table | 928 | transcribed |
| Graph / figure digitised / bar labels | ~800 | digitised by the extractor, stated error ±0.5–1.5 wt% |
| Text | 73 | quoted in `yield_evidence` |
| Mixed (text + graph, etc.) | ~130 | |

### 2.3 Columns

Full dictionary: `data/data_dictionary.csv`. Groups:

* **Identity/provenance:** `record_id`, `doi`, `doi_url`, `source_citation`, `run_label`, `value_basis`,
  `yield_evidence`, `feed_evidence`, `extraction_notes`, `upstream_*`, `curation_source`.
* **Feedstock:** `hdpe_wt … pet_wt` (wt% of feed), `other_wt` (non-listed material in real waste),
  `feedstock_class`, `plastic_source` / `is_waste`.
* **Derived feedstock chemistry** (stoichiometric, *not measured*): `c_wt_theor`, `h_wt_theor`, `o_wt_theor`,
  `cl_wt_theor`, `h_to_c_molar`. Computed from repeat-unit formulas over the identified polymer fraction.
* **Process:** `temperature_c` (pyrolysis-zone set point; for two-stage rigs the pyrolysis stage), `heating_rate_c_min`,
  `reaction_time_min`, `particle_size_mm`, `reactor_type` → `reactor_class`, `operation_mode`.
* **Catalyst:** `is_catalytic`, `catalyst_family` (rule-derived, §3.3), `catalytic_mode` (in-/ex-situ),
  `plastic_to_cat` (as reported), `cat_to_plastic` (= 1 / `plastic_to_cat`; 0 for thermal runs),
  `catalyst_loading_wt`, `acidity_umol_g`, `si_al` (molar Si/Al), `sbet_m2_g`.
* **Targets & QC:** `oil_yield_wt`, `gas_yield_wt`, `solid_yield_wt`, `n_yields_reported`, `closure_wt`,
  `conv_*` (product-definition conventions, §4), `qc_flags`, `use_oil_model`, `use_distribution_model`.

## 3. Cleaning and harmonisation

1. **Units.** The upstream table is already in °C, min, °C/min, mm, wt%, µmol/g, m²/g. The extractor converted
   SiO₂/Al₂O₃ ratios to molar Si/Al (÷2), recomputed Si/Al from oxide wt% where needed, and took midpoints of
   particle-size ranges; these steps are recorded in `extraction_notes`. Checks: `catalyst_loading_wt` = 100 /
   `plastic_to_cat` holds to within rounding (max relative difference 2 %), so a single catalyst-amount variable,
   `cat_to_plastic`, is used.
2. **Composition.** If at least one polymer fraction is reported, blank polymer cells mean "absent" (0 wt%). Rows
   with no composition at all (59 runs, e.g. ABS/PBT-rich WEEE) are kept but excluded from modelling.
3. **Thermal vs catalytic.** A run is catalytic if a catalyst amount or contact mode is reported. Thermal runs get
   `cat_to_plastic = 0`, `catalyst_family = none`, and catalyst properties set to *undefined* (NaN), not to 0.
4. **Catalyst family.** Keyword rules (`build_dataset.CATALYST_RULES`) are applied to the run label, then the
   extraction notes, then the citation (only if it names exactly one family). This gives 11 families; 60 catalytic
   runs with uninformative codes remain `other_unspecified` (flag `catalyst_family_unresolved`).
5. **Missing values.** Left missing in the file. In models, tree learners use native missing-value handling;
   linear/GP/NN models use median imputation plus missing-indicator columns *inside* the CV pipeline (no leakage).
6. **Mass balance.** `closure_wt` = oil + gas + solid when all three are reported (1,427 runs). The full-slate task
   requires closure within 90–110 wt% and renormalises to 100. 86 runs close below 90 % (losses, unweighed coke,
   wax excluded) and are flagged. Many closures are exactly 100 because the *source* determined gas or solid by
   difference (`gas_by_difference`). For these, closure is not evidence of quality.
7. **Duplicates.** Exact duplicates within a paper (6) and identical runs reported under two DOIs (2) are flagged and
   excluded from modelling.
8. **Outlier review.** Extreme but documented values are kept: silicalite Si/Al = 1000–1500; UMIST fluidised beds
   with C/P up to 10; CCD runs at 158–200 °C with near-zero conversion. Two acidity values of 6,100 and
   10,600 µmol/g (kaolin and hydrotalcite, 10.1016/j.heliyon.2023.e23140) are implausible for these materials.
   They are flagged `catalyst_property_suspect`, not edited. Model-based outliers (|out-of-paper residual| > 3
   robust SD) are listed in `results/outlier_review.csv` for manual checking; they were **not** removed.

## 4. Known biases and limitations

* **Product definitions differ between labs** (the main source of irreducible error):
  * `conv_oil_incl_c5_c9`: UMIST/Lin-group fluidised beds count C5–C9 vapours as oil (176 runs).
  * `conv_solid_is_unconverted`: "Madrid convention" stirred batch work reports unconverted polymer as solid (202 runs).
  * `conv_wax_excluded_from_oil`: wax excluded from oil (16 runs); elsewhere wax is counted in oil.
  * "Solid" may contain coke on catalyst or catalyst itself (`solid_includes_catalyst`, 75 runs, excluded from the full-slate task).
  * 23 runs are kinetic end-points or normalised to non-solid products (`not_final_yield`) and are excluded.
* **Feedstock imbalance:** PP, LDPE, HDPE and PS dominate. Pure PET (4 runs) and pure PVC (1 run) are nearly absent;
  PET/PVC effects are learned from blends only.
* **Catalyst imbalance:** ZSM-5 is the largest family (415 runs, 88 papers). The upstream compilation began as a
  ZSM-5 study (notes carry "NON-ZSM-5" tags).
* **Scale:** laboratory (grams to hundreds of grams). Carrier-gas flow, reactor volume and feed mass are not tabulated
  consistently, so *scale* is represented only by reactor class and operation mode.
* **Not available:** gas composition (H₂, CH₄, C₂–C₄, CO/CO₂), oil composition, measured ultimate/proximate analysis
  of the plastics. Theoretical stoichiometric composition is provided instead.
* **Publication bias:** conditions are clustered near the reported optima (median 450 °C); negative or failed runs are
  under-reported.
* **Transcription:** about 48 % of values were digitised from figures (±0.5–1.5 wt%). The upstream extraction has
  not yet been independently re-verified. `data/verification/spot_check_sample.csv` contains a stratified 40-row
  sample for that purpose (to be completed before formal publication).

## 5. Intended uses

Screening-level prediction and trend analysis of product yields; benchmarking ML methods with **grouped (by-paper)
validation**; meta-analysis of catalyst and temperature effects. **Not** suitable for reactor design, safety
calculations, or claims about a specific catalyst without consulting the cited papers.

## 6. Reproducing the build

```bash
python -m pyroml.build_dataset   # raw xlsx (checksum-verified) -> curated CSV, references, excluded rows
python -m pyroml.data_report     # coverage tables, figure, verification sample
pytest tests/test_dataset.py     # integrity invariants (DOI on every row, bounds, closure, catalyst rules)
```

## 7. Suggested citation (once deposited)

> *[Your name]* (2026). Plastic Pyrolysis Product Yields (PPY): a DOI-traceable dataset of 1,930 thermal and
> catalytic pyrolysis runs. Zenodo. doi:10.5281/zenodo.XXXXXXX. Curated from S. T. Raut & S. Kewat,
> *catalytic-pyrolysis-oil-yield-ml* (MIT).

Before depositing: (1) complete the spot-check sample; (2) contact the upstream authors (courtesy and possible
co-authorship of a Data in Brief article); (3) cite all 204 source DOIs in the deposit metadata.
