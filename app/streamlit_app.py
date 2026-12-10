"""Streamlit interface: predict plastic-pyrolysis yields with uncertainty and literature precedents.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from pyroml.config import FEATURES, POLYMERS
from pyroml.optimize import optimize, temperature_sweep
from pyroml.plots import PRODUCT_COLORS
from pyroml.predictor import PyrolysisPredictor, prepare_features

st.set_page_config(page_title="Plastic pyrolysis yield predictor", layout="wide")

AD_BADGE = {"in_domain": ("✅ In domain", "success"), "edge": ("⚠️ Sparse region", "warning"),
            "extrapolation": ("⛔ Extrapolation", "error")}
REACTORS = ["batch", "fixed_bed", "fluidized_spouted", "microwave"]
OP_MODES = ["batch", "semi_batch", "continuous"]


@st.cache_resource
def load_predictor() -> PyrolysisPredictor:
    return PyrolysisPredictor.load()


pred = load_predictor()
fam_props = pred.family_props
families = ["none"] + [f for f in fam_props.index if f != "other_unspecified"]

st.title("Plastic pyrolysis yield predictor")
st.caption("LightGBM ensembles trained on 1,831 literature runs from 192 DOI-cited papers. "
           "Intervals are 90 % conformal intervals calibrated on *held-out papers*. "
           "Typical error for a new lab is ±15–20 wt% — use for screening, not design.")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Feedstock (wt%)")
    raw = {p: st.number_input(p.upper(), 0.0, 100.0, 100.0 if p == "pp" else 0.0, 5.0, key=f"w_{p}") for p in POLYMERS}
    total = sum(raw.values())
    if total == 0:
        st.error("Enter at least one polymer fraction.")
        st.stop()
    feed = {f"{p}_wt": 100 * v / total for p, v in raw.items()}
    if abs(total - 100) > 0.5:
        st.info(f"Fractions sum to {total:.0f}; normalised to 100.")
    is_waste = st.radio("Plastic source", ["Waste", "Virgin"], horizontal=True) == "Waste"
    particle = st.number_input("Particle size (mm)", 0.05, 50.0, 3.0)

    st.header("Process")
    temp = st.slider("Temperature (°C)", 300, 750, 450, 5)
    hr = st.number_input("Heating rate (°C/min)", 1.0, 1000.0, 10.0)
    t_res = st.number_input("Reaction time (min)", 1.0, 600.0, 60.0)
    reactor = st.selectbox("Reactor class", REACTORS)
    op_mode = st.selectbox("Operation mode", OP_MODES, index=OP_MODES.index(pred.design_space["op_mode"].get(reactor, "batch")))

    st.header("Catalyst")
    fam = st.selectbox("Catalyst family", families, format_func=lambda f: f.replace("_", " "))
    cat_kw: dict = {"catalyst_family": fam}
    if fam != "none":
        props = fam_props.loc[fam]
        cat_kw["catalytic_mode"] = st.radio("Contact mode", ["in_situ", "ex_situ"], horizontal=True)
        cat_kw["cat_to_plastic"] = st.number_input("Catalyst/plastic mass ratio", 0.0, 5.0,
                                                   float(np.round(props["cat_to_plastic"], 3)), 0.01)
        st.caption(f"Defaults = median of {int(props['n_runs'])} literature runs with this family.")
        for c, lab in [("si_al", "Si/Al (mol/mol)"), ("acidity_umol_g", "Total acidity (µmol/g)"), ("sbet_m2_g", "BET area (m²/g)")]:
            v = props[c]
            known = st.checkbox(f"Specify {lab}", value=bool(pd.notna(v)), key=f"k_{c}")
            cat_kw[c] = st.number_input(lab, 0.0, 5000.0, float(v) if pd.notna(v) else 0.0, key=c) if known else np.nan

cond = {**feed, "is_waste": float(is_waste), "particle_size_mm": particle, "temperature_c": temp,
        "heating_rate_c_min": hr, "reaction_time_min": t_res, "reactor_class": reactor, "operation_mode": op_mode, **cat_kw}

tab_pred, tab_opt, tab_about = st.tabs(["Predict", "What-if optimizer", "About the model"])

# ------------------------------------------------------------------ predict
with tab_pred:
    r = pred.predict(pd.DataFrame([cond])).iloc[0]
    label, kind = AD_BADGE[r["ad_status"]]
    getattr(st, kind)(f"**{label}**" + (f" — {r['ad_reasons']}" if r["ad_reasons"] else ""))
    cols = st.columns(4)
    for c, p in zip(cols, ["oil", "gas", "solid"]):
        c.metric(f"{p.capitalize()} yield", f"{r[p]:.0f} wt%", help="distribution model (oil+gas+solid = 100)")
        c.caption(f"90 % interval: {r[f'{p}_lo']:.0f}–{r[f'{p}_hi']:.0f} wt%")
    cols[3].metric("Oil (oil-only model)", f"{r['oil_direct']:.0f} wt%", help="trained on more runs (oil reported without gas/solid)")
    cols[3].caption(f"90 % interval: {r['oil_direct_lo']:.0f}–{r['oil_direct_hi']:.0f} wt%")

    st.subheader("Temperature sweep (other inputs fixed)")
    sw = temperature_sweep(pred, cond, np.arange(350, 701, 10.0))
    chart = sw.set_index("temperature_c")[["oil", "gas", "solid"]]
    st.line_chart(chart, color=[PRODUCT_COLORS[p] for p in ["oil", "gas", "solid"]], x_label="Temperature (°C)", y_label="wt%")
    st.caption("Status along the sweep: " + ", ".join(f"{s}: {n}" for s, n in sw["ad_status"].value_counts().items()))

    st.subheader("Nearest published experiments")
    nb = pred.ad.neighbours(prepare_features(pd.DataFrame([cond]))[FEATURES], n=8)[0]
    nb = nb.assign(link="https://doi.org/" + nb["doi"])
    st.dataframe(nb[["link", "run_label", "feedstock_class", "temperature_c", "catalyst_family", "reactor_class",
                     "oil_yield_wt", "gas_yield_wt", "solid_yield_wt", "distance"]],
                 column_config={"link": st.column_config.LinkColumn("DOI")}, hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ optimizer
with tab_opt:
    st.write("Searches catalyst family, reactor class, temperature, time, heating rate and catalyst ratio for the "
             "feedstock in the sidebar. Only literature-supported combinations are sampled, and candidates the "
             "applicability domain marks as extrapolation are dropped.")
    c1, c2, c3 = st.columns(3)
    target = c1.selectbox("Maximise", ["oil", "gas", "solid"])
    risk = c2.slider("Risk aversion κ (score = mean − κ·σ)", 0.0, 2.0, 0.5, 0.25)
    keep = c3.multiselect("Hold fixed from sidebar", ["reactor_class", "catalyst_family", "temperature_c"])
    if st.button("Run optimizer", type="primary"):
        with st.spinner("Scoring candidates…"):
            res = optimize(pred, {k: cond[k] for k in [*feed, "is_waste", "particle_size_mm"]}, target=target,
                           fixed={k: cond[k] for k in keep}, n_samples=2500, risk=risk)
        res = res.assign(precedent="https://doi.org/" + res["nearest_precedent_doi"])
        st.dataframe(res.drop(columns=["nearest_precedent_doi"]).round(2), hide_index=True, use_container_width=True,
                     column_config={"precedent": st.column_config.LinkColumn("Nearest precedent")})
        st.caption("Each row is the best candidate for one catalyst × reactor combination. Treat the ranking as a "
                   "hypothesis to test: differences smaller than the interval widths are not meaningful.")

# ------------------------------------------------------------------ about
with tab_about:
    st.markdown("""
**Data.** 1,930 runs from 204 DOI-cited papers (thermal and catalytic pyrolysis of PE, PP, PS, PET, PVC and blends),
curated from an open compilation with row-level extraction evidence. See `data/DATA_CARD.md`.

**Models.** LightGBM, chosen by grouped cross-validation against ridge, random forest, XGBoost, a Gaussian process
and an MLP. The product slate is modelled in isometric log-ratio space, so oil + gas + solid = 100 wt% by construction.

**Uncertainty.** 30-member ensembles resampled *by paper* give the spread; conformal calibration on held-out
papers turns it into 90 % intervals.

**Domain flags.** Out of range (outside the 1st–99th percentile of the data), rare catalyst × reactor combination, or
far from all published runs in feature space.

**Caveats.** Product definitions differ between labs (e.g. wax counted as oil, C5–C9 in gas). Predictions use
the standard convention (oil = condensed liquid incl. wax; solid = char/residue). Gas composition is not modelled.
""")
