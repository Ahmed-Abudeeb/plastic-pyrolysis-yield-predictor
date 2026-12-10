# Machine-learning prediction of plastic pyrolysis product yields

Predicting **oil, gas and solid yields** of thermal and catalytic plastic pyrolysis from feedstock, process conditions
and catalyst properties. The project uses a **DOI-traceable literature dataset**, validates **by source paper**,
reports **calibrated uncertainty**, and includes a **what-if optimizer** and a **Streamlit app**.

<p align="center"><img src="results/figures/app_predict.png" width="820" alt="Streamlit app: predicted product slate with 90 % intervals, temperature sweep and nearest published experiments"></p>

## TL;DR

| | |
|---|---|
| Dataset | **1,930 runs from 204 peer-reviewed papers**, every row with DOI, table/figure location and extraction notes ([data card](data/DATA_CARD.md)) |
| Best oil-yield model (new paper held out) | LightGBM, **RMSE 20.1 ± 1.8 wt%, R² 0.30** (GroupKFold by DOI, 15 folds) |
| Best product-slate model | LightGBM direct + renormalise: RMSE **oil 18.2 / gas 16.7 / solid 15.0 wt%**, sums to 100 wt% |
| Leakage | The same model scores **R² 0.72 with a random split vs 0.30 grouped by paper** |
| Uncertainty | 90 % conformal intervals reach **89.1–89.7 % coverage on unseen papers** |
| Few-shot lab calibration | 3 in-house runs cut a new lab's oil RMSE **17.5 → 13.9 wt% (−21 %)** |
| Chemistry check | Learned trends match the literature for temperature (thermal oil maximum ≈ 470 °C), ZSM-5 (oil 55 → 36 wt%, gas 21 → 47 wt%) and polymer type (PS > PP ≈ PE); PET/PVC are too sparse to learn |

---

## 1. Problem

Pyrolysis turns mixed plastic waste into an oil that can be refined or fed to a steam cracker, plus gas and char.
The split depends on the polymer mix, temperature, residence time, reactor and, above all, the catalyst. Screening
these by experiment is slow. Hundreds of papers have reported yields, so the questions here are:

1. Can a model trained on the literature predict yields for **a laboratory it has never seen**?
2. How uncertain is such a prediction, honestly?
3. Do the learned trends agree with pyrolysis chemistry?
4. Which conditions does it suggest for a target product, and does it know when it is extrapolating?

## 2. Dataset

`data/processed/plastic_pyrolysis_yields_curated.csv` · [data card](data/DATA_CARD.md) · [dictionary](data/data_dictionary.csv) · [sources](data/processed/references.csv)

<p align="center"><img src="results/figures/fig_data_coverage.png" width="760" alt="Dataset coverage: runs by feedstock and catalyst family, temperature histogram, mass-balance closure"></p>

**Where it comes from.** The rows were curated from an open, MIT-licensed compilation
([soham259/catalytic-pyrolysis-oil-yield-ml](https://github.com/soham259/catalytic-pyrolysis-oil-yield-ml), pinned
commit and SHA-256 of the raw file). Only its **audited rows** were kept: each carries a DOI, the source table or
figure, quoted evidence and extraction notes. Rows without a DOI (theses, a preprint), rows identified only by a paper
name, and secondary compilations (which would duplicate primary papers and leak in grouped CV) were excluded. **No value
was invented or imputed in the data file.**

**Cleaning.**
- Units harmonised; catalyst amount reduced to one variable, `cat_to_plastic` (0 for thermal runs).
- Catalyst family assigned with auditable keyword rules (11 families).
- Theoretical H/C, O and Cl contents computed from polymer stoichiometry, clearly labelled as *not measured*.
- Mass-balance closure checked: 90–110 wt% is required for the product-slate task.
- Duplicates and implausible values flagged; out-of-paper outliers listed for manual review. **Questionable rows are
  flagged (`qc_flags`), never silently deleted.**

**What I learned about the data** (the most useful finding of the project):
* **Labs define "oil" and "solid" differently.** UMIST fluidised-bed papers count C5–C9 vapours as oil; the
  "Madrid convention" reports unconverted polymer as solid; some exclude wax. These are encoded as `conv_*` covariates
  so the model separates measurement convention from chemistry. Predictions use the standard convention.
* **About 56 % of the out-of-paper error variance is a constant offset per paper**: a lab fingerprint from the reactor,
  condenser train and product definitions. That caps what any model can do for an unseen lab, and it motivates the
  few-shot calibration below.
* Coverage is skewed: PP/PE/PS dominate, pure PET (4 runs) and PVC (1 run) are nearly absent, and ZSM-5 is the largest
  catalyst family. Gas composition and carrier-gas flow are not reported consistently enough to model.

## 3. Modelling choices (and why)

| Choice | Reason |
|---|---|
| **GroupKFold by DOI** (5 folds × 3 shuffles) | Runs from one paper share hidden lab conditions; random splits measure *interpolation within a paper*, not prediction for a new lab |
| Six model families: ridge, RF, XGBoost, LightGBM, GP (Matérn + white noise), MLP (5-seed ensemble) | Baseline to flexible; GP and MLP get log-transformed, scaled inputs with missing-indicators, trees use native NaN handling |
| Two tasks | *Oil only* (1,831 runs, oil is reported most often) and *full slate* (1,227 runs with oil + gas + solid closing to 90–110 %) |
| Slate predictions forced to sum to 100 wt% | Tested **ILR log-ratio coordinates** (closed by construction) against **direct prediction + renormalisation**. Direct + renormalise was more accurate on every product, so it is deployed. Without renormalisation, 37 % of raw predictions miss 100 by > 5 wt% |
| Light tuning on separate CV shuffles (seeds 11–13), reporting on seeds 0–2 | Avoids selecting and reporting on the same splits; performance was insensitive to tuning (±0.3 wt%) |
| Uncertainty = **group-bootstrap ensemble + conformal calibration** | Resampling *papers* captures between-lab variability. Raw ensemble spread underestimated error about 5×; split-conformal scaling on held-out papers fixes coverage |
| Applicability domain: range, catalyst × reactor support, kNN distance | Flags inputs that the literature does not support; the nearest runs double as citable precedents |

## 4. Results

All numbers are on **held-out papers** (`results/model_comparison.md`).

<p align="center"><img src="results/figures/fig_model_comparison.png" width="860" alt="RMSE of six models on the oil and product-distribution tasks under grouped CV"></p>

**Oil-yield task** (1,831 runs, 192 papers; mean ± SD over 15 folds)

| Model | RMSE (wt%) | MAE (wt%) | R² |
|---|---|---|---|
| **LightGBM** | **20.08 ± 1.83** | **15.70 ± 1.42** | **0.30 ± 0.13** |
| Random forest | 20.31 ± 2.00 | 15.80 ± 1.57 | 0.29 ± 0.14 |
| XGBoost | 20.60 ± 1.60 | 16.03 ± 1.47 | 0.27 ± 0.10 |
| Gaussian process | 21.50 ± 1.71 | 17.12 ± 1.40 | 0.20 ± 0.13 |
| Ridge | 21.82 ± 2.47 | 17.16 ± 1.35 | 0.16 ± 0.28 |
| Neural net (MLP × 5) | 22.30 ± 1.73 | 17.29 ± 1.51 | 0.14 ± 0.17 |

**Product-slate task** (1,227 runs, 152 papers; RMSE wt%, R² in brackets)

| Model | Oil | Gas | Solid |
|---|---|---|---|
| **LightGBM direct + renormalise (deployed)** | **18.19 (0.41)** | **16.70 (0.35)** | 15.00 (0.42) |
| Random forest (ILR) | 19.23 (0.34) | 16.91 (0.34) | **14.95 (0.42)** |
| LightGBM (ILR) | 19.85 (0.30) | 17.71 (0.27) | 15.38 (0.39) |
| XGBoost (ILR) | 20.41 (0.26) | 17.60 (0.28) | 15.57 (0.38) |
| Gaussian process (ILR) | 21.54 (0.17) | 18.56 (0.20) | 16.84 (0.28) |
| Neural net (ILR) | 22.06 (0.13) | 18.81 (0.18) | 17.97 (0.17) |
| Ridge (ILR) | 22.62 (0.09) | 20.44 (0.01) | 18.21 (0.14) |

<p align="center"><img src="results/figures/fig_parity.png" width="900" alt="Parity plots of out-of-paper predictions for oil, gas and solid"></p>

**Leakage matters.** With a random 5-fold split, LightGBM scores RMSE 12.9 / R² 0.72, which is in line with
headline numbers in the literature. Grouped by paper it scores RMSE 20.1 / R² 0.30. The gap is information about each
paper's lab leaking into training, not skill.

<p align="center"><img src="results/figures/fig_leakage.png" width="520" alt="R² under random KFold versus GroupKFold"></p>

**Uncertainty.** 90 % intervals reach 89.1–89.7 % coverage on unseen papers. They are wide (mean ±34 wt% oil, ±29 wt%
gas, ±22 wt% solid), which reflects real lab-to-lab spread. The GP's own intervals also cover (91 %) but are wider still.

**Few-shot lab calibration.** Because most error is a per-lab offset, subtracting the mean residual of *k* calibration
runs helps substantially:

| calibration runs k | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| oil RMSE on the lab's other runs (wt%) | 17.5 | 16.7 | 14.6 | **13.9** |

<p align="center"><img src="results/figures/fig_lab_offset.png" width="460" alt="RMSE before and after bias correction with k calibration runs"></p>

## 5. Interpretation versus pyrolysis chemistry

<p align="center"><img src="results/figures/fig_shap_oil.png" width="640" alt="SHAP summary of the oil-yield model"></p>

| Factor | What the model learned (partial dependence / SHAP) | Known chemistry | Verdict |
|---|---|---|---|
| Temperature (thermal) | Oil rises steeply 420–450 °C, **peaks at ≈ 470 °C (68 wt%)**, then declines while gas rises | Random-scission onset ≈ 400–450 °C; above ≈ 500 °C secondary cracking of vapours to gas (e.g. Williams & Williams; Anuar Sharuddin et al. 2016 review) | ✅ |
| Temperature (catalytic) | Flatter curve, oil maximum ≈ 500 °C (56 wt%), gas higher at every temperature | Acid catalysts crack at lower temperature and shift products to gas | ✅ |
| ZSM-5 vs thermal | Oil 55 → **36 wt%**, gas 21 → **47 wt%** | Medium pores and strong Brønsted acidity give deep cracking to C3–C4 olefins and BTX | ✅ |
| Y zeolite, FCC, clays, mesoporous | Y: gas 34 wt% (between thermal and ZSM-5); FCC and clay keep ≈ 56–58 wt% oil | Large-pore or weakly acidic catalysts preserve liquid-range products | ✅ |
| Catalyst/plastic ratio (ZSM-5) | Gas rises sharply up to C/P ≈ 0.4, then saturates | More acid sites per vapour mass, then diminishing returns | ✅ |
| Si/Al (ZSM-5) | Gas falls 49 → 42 wt% as Si/Al rises 10 → 30, but solid (not oil) increases | Fewer acid sites → less cracking → more liquid expected | ⚠️ partly; high-Si/Al runs come from a few labs with wax-heavy definitions (confounded) |
| Polymer type | PS **74 wt% oil**, PP 61, LDPE 58, HDPE 56; PET fraction lowers oil (SHAP) | PS unzips to styrene; PP's tertiary carbons crack more easily than PE's | ✅ |
| Pure PET / PVC | Predicted ≈ average (54 / 49 wt% oil) | PET: low oil, CO/CO₂ and benzoic/terephthalic solids; PVC: HCl and char | ❌ 3 and 1 pure runs; flagged by the applicability domain |
| Waste vs virgin | Waste lowers oil | Additives, fillers, contamination | ✅ |
| Largest errors | Runs near decomposition onset (350–390 °C), where reported oil is 0–13 wt% | Sharp kinetic conversion threshold | Model smooths the threshold (`results/outlier_review.csv`) |

<p align="center">
<img src="results/figures/fig_pd_temperature.png" width="700" alt="Partial dependence of oil, gas and solid on temperature, thermal versus catalytic">
<img src="results/figures/fig_catalyst_family.png" width="520" alt="Predicted product slate by catalyst family">
<img src="results/figures/fig_plastic_type.png" width="520" alt="Predicted product slate by polymer type">
</p>

## 6. What-if optimizer

`pyroml.optimize.optimize(pred, feed, target="oil", fixed=..., risk=κ)` searches catalyst family, reactor class,
temperature, time, heating rate and catalyst ratio:
- Samples only **literature-supported catalyst × reactor combinations**, within the 5–95th percentile of conditions
  reported for each catalyst family.
- Scores by mean − κ·σ.
- Drops candidates the applicability domain calls extrapolation.
- Returns the nearest published run (DOI) as a precedent.

Example (`scripts/optimizer_demo.py`, `results/optimizer_examples.csv`):

| Case | Top suggestion | Predicted (90 % PI) | Status |
|---|---|---|---|
| Waste HDPE → max oil | thermal, batch, ≈ 457 °C | oil 73 wt% (30–100) | in domain |
| Waste PP/PE/PS 40/40/20 → max oil | thermal, batch, ≈ 460 °C | oil 75 wt% (51–99) | in domain |
| Waste HDPE → max gas | ZSM-5, fixed bed, ≈ 655 °C, C/P ≈ 0.4 | gas 72 wt% (39–100) | edge (sparse region) |

These agree with the literature consensus: maximise liquid thermally near 450–500 °C, and use ZSM-5 at higher
temperature for light gases and olefins. **Treat the ranking as a hypothesis to test**: suggestions whose differences
are smaller than the interval widths are not meaningfully different.

## 7. App

```bash
streamlit run app/streamlit_app.py
```

The app enters a blend, process and catalyst, and returns the oil/gas/solid slate with 90 % intervals, an
in-domain / sparse / extrapolation badge with reasons, a temperature sweep, the nearest published experiments
(DOI links) and the optimizer.

<p align="center"><img src="results/figures/app_optimizer.png" width="720" alt="Optimizer tab of the Streamlit app"></p>

## 8. How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
make data        # build curated CSV from the checksum-pinned raw file + coverage report   (~10 s)
make evaluate    # grouped CV of 6 models × 2 tasks, leakage, UQ calibration             (~15 min, GP dominates)
make train       # deployment ensembles + applicability domain                            (~20 s)
make figures interpret notebooks
make test        # 26 pytest tests: data invariants, ILR math, no-leakage CV, predictor, optimizer
make app
```

```
data/          raw/ (pinned upstream xlsx + licence) · processed/ (curated CSV, references, excluded rows)
               DATA_CARD.md · data_dictionary.csv · coverage_summary.md · verification/spot_check_sample.csv
src/pyroml/    build_dataset · chemistry · compositional (ILR) · features · models · evaluate · domain
               predictor · optimize · interpret · report_figures · data_report · plots
notebooks/     01_dataset_audit · 02_model_comparison · 03_interpretation_and_optimizer (executed)
tests/         pytest suite
results/       metrics, OOF predictions, calibration, figures/, models/pyrolysis_predictor.joblib
app/           streamlit_app.py
```

## 9. Limitations

* **Screening accuracy only.** About ±20 wt% RMSE for an unseen lab; 90 % intervals of about ±30 wt%. Do not use for design.
* **Lab effects dominate.** About 56 % of error is a per-paper offset. Use a few calibration runs if you can.
* **Associations, not causes.** Catalyst properties are confounded with labs and reactors (e.g. Si/Al).
* **Sparse regions:** pure PET and PVC, microwave reactors, beta zeolite, carbon catalysts. The applicability domain
  flags these.
* **No gas composition.** Too few papers report H₂/CH₄/C₂–C₄/CO/CO₂ consistently for this compilation, so the gas
  slate is not modelled.
* **Third-party transcription.** About 48 % of values were digitised from figures (±0.5–1.5 wt%), and the upstream
  extraction has not yet been independently re-verified (see the spot-check sheet).

## 10. Publishing the dataset

The data card follows *Datasheets for Datasets* and maps to a *Data in Brief* article and a Zenodo record. Before
depositing:
1. Complete `data/verification/spot_check_sample.csv` (40 stratified rows checked against the PDFs).
2. Contact the upstream compilers about attribution or co-authorship.
3. Optionally map the Belden et al. (2023) and microwave-pyrolysis tables to DOIs (see data card §2.1) to extend coverage.

## Citation and licence

Code: MIT. Curated data: CC BY 4.0, derived from an MIT-licensed compilation (licence kept in `data/raw/`).
Yield values belong to the 204 cited publications (`data/processed/references.csv`); please cite them.
