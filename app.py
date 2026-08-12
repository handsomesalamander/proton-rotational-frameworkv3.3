
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

st.set_page_config(
    page_title="Proton Rotational Sensitivity Framework",
    page_icon="⚕️",
    layout="wide",
)

@st.cache_data
def load_data():
    # Primary evidence source: the supplied Excel workbook.
    # The app uses the normalized `Framework_Data` sheet exactly as provided.
    raw = pd.read_excel(Path(__file__).resolve().parent / "proton_setup_framework_evidence_audited_v2.xlsx", sheet_name="Framework_Data")
    raw = raw.rename(columns={
        "rotation_deg": "angle_deg",
        "LETd": "letd_keV_um",
        "RBE_DSB": "rbe_dsb",
        "Dose": "dose_rel",
        "RBE": "rbe",
        "LET": "let",
    })
    raw["scenario"] = raw["scenario"].replace({
        "Whole-leg rotation": "whole_leg",
        "Tibial rotation": "tibial",
    })
    raw["profile_label"] = raw["profile"].astype(str)
    raw["profile"] = raw["profile"].replace({
        "Mentor-provided whole-leg profile": "whole_leg_profile",
        "Apparent/non-1D profile": "other_profile",
        "1D depth profile": "1D_profile",
        "Workbook profile": "workbook_profile",
    })
    return raw

df = load_data()

def pct(v, b):
    return 100.0 * (v - b) / b

def rmse(e):
    return float(np.sqrt(np.mean(np.asarray(e, float) ** 2)))

def mae(e):
    return float(np.mean(np.abs(np.asarray(e, float))))

def linear_predict(x, xs, ys):
    order = np.argsort(xs)
    return float(np.interp(x, xs[order], ys[order]))

def gpr_fit(xs, ys):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    yscale = max(float(np.std(ys)), 1e-6)
    kernel = (
        ConstantKernel(max(yscale**2, 1e-6), (1e-8, 1e2))
        * RBF(
            length_scale=max(np.ptp(xs) / 2.0, 1.0),
            length_scale_bounds=(0.5, 50.0),
        )
        + WhiteKernel(
            noise_level=max(yscale**2 * 0.01, 1e-8),
            noise_level_bounds=(1e-10, 1e1),
        )
    )
    model = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=3,
        random_state=42,
    )
    model.fit(xs.reshape(-1, 1), ys)
    return model

def gpr_loocv(xs, ys):
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    preds, lows, highs, actuals = [], [], [], []
    for i in range(len(xs)):
        mask = np.arange(len(xs)) != i
        model = gpr_fit(xs[mask], ys[mask])
        p, s = model.predict(np.array([[xs[i]]]), return_std=True)
        preds.append(float(p[0]))
        lows.append(float(p[0] - 1.96 * s[0]))
        highs.append(float(p[0] + 1.96 * s[0]))
        actuals.append(float(ys[i]))
    return np.asarray(actuals), np.asarray(preds), np.asarray(lows), np.asarray(highs)

def inverse_tolerance(theta_grid, metric_grid, tolerance_pct):
    ok = np.abs(metric_grid) <= tolerance_pct
    if not np.any(ok):
        return None
    # IMPORTANT: the current evidence domain contains only positive rotation
    # magnitudes. Therefore this result must NOT be displayed as +/- tolerance.
    return float(np.max(theta_grid[ok]))

st.markdown("""
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {
    border: 1px solid rgba(120,120,120,.18);
    border-radius: 12px;
    padding: 14px;
    background: rgba(128,128,128,.04);
}
[data-testid="stMetricValue"] {
    font-size: 1.65rem !important;
    line-height: 1.15 !important;
    white-space: normal !important;
    overflow-wrap: anywhere !important;
}
[data-testid="stMetricLabel"] {
    white-space: normal !important;
}
.small-note {
    color: rgba(100,100,100,.95);
    font-size: 0.88rem;
}
.status {
    padding: 14px 16px;
    border-radius: 11px;
    margin: 0.4rem 0 1rem 0;
}
.sim { background: rgba(40,120,220,.09); border: 1px solid rgba(40,120,220,.35); }
.est { background: rgba(80,150,210,.09); border: 1px solid rgba(80,150,210,.35); }
.warn { background: rgba(230,170,40,.10); border: 1px solid rgba(230,170,40,.40); }
.danger { background: rgba(200,60,60,.10); border: 1px solid rgba(200,60,60,.40); }
.safe { background: rgba(40,160,100,.10); border: 1px solid rgba(40,160,100,.35); }
</style>
""", unsafe_allow_html=True)

st.title("Proton Rotational Sensitivity Framework")
st.caption(
    "Medical Physics Research Prototype • FLUKA-derived evidence • "
    "Evidence-bounded statistical modeling"
)

st.info(
    "RESEARCH PROTOTYPE — Computational sensitivity assessment only. "
    "This system does not diagnose, approve treatment, declare a setup clinically "
    "safe/unsafe, or issue repositioning/replanning orders. Values marked as estimates "
    "are model outputs, not additional FLUKA simulations."
)

with st.sidebar:
    st.header("Case configuration")
    scenario = st.selectbox(
        "Rotation scenario",
        ["Whole-leg rotation", "Tibial rotation"],
    )

    if scenario == "Whole-leg rotation":
        sub = df[(df.scenario == "whole_leg")].copy()
        profile_label = str(sub.profile_label.iloc[0]) if "profile_label" in sub.columns else "Whole-leg profile"
    else:
        tibial_profiles = df[df.scenario == "tibial"]["profile"].dropna().unique().tolist()
        profile_map = {
            "workbook_profile": "Workbook profile (monoenergetic)",
            "other_profile": "Apparent/non-1D profile (clinical SOBP)",
            "1D_profile": "1D depth profile (clinical SOBP)",
        }
        available = [p for p in tibial_profiles if p in profile_map]
        labels = [profile_map[p] for p in available]
        chosen_label = st.selectbox("Tibial measurement profile", labels)
        prof = available[labels.index(chosen_label)]
        sub = df[(df.scenario == "tibial") & (df.profile == prof)].copy()
        profile_label = chosen_label

    sub = sub.sort_values("angle_deg").reset_index(drop=True)
    # LETd is the primary modeled metric. Rows without LETd are retained in the
    # underlying dataset but excluded from the LETd model itself.
    sub = sub[pd.notna(sub.letd_keV_um)].copy().reset_index(drop=True)
    xs = sub.angle_deg.to_numpy(float)
    amin, amax = float(xs.min()), float(xs.max())

    st.subheader("Evidence domain")
    st.write(f"**{amin:g}° to {amax:g}°**")

    angle = st.number_input(
        "Rotation magnitude (°)",
        min_value=amin,
        max_value=amax,
        value=amin,
        step=0.5,
    )

    model_choice = st.radio(
        "Estimation model",
        ["Piecewise-linear interpolation", "Gaussian Process Regression"],
        index=0,
    )

    tolerance = st.slider(
        "LETd research tolerance (%)",
        min_value=1.0,
        max_value=20.0,
        value=5.0,
        step=0.5,
    )

    st.divider()
    st.caption("Evidence policy")
    st.write("No extrapolation beyond the supplied FLUKA angle domain.")
    st.write("Actual FLUKA points remain the primary evidence.")

baseline_row = sub.iloc[np.argmin(np.abs(xs - amin))]
base_letd = float(baseline_row.letd_keV_um)

gpr_model = None
if len(sub) >= 3:
    gpr_model = gpr_fit(xs, sub.letd_keV_um.to_numpy(float))

if model_choice == "Gaussian Process Regression" and gpr_model is not None:
    pred, std = gpr_model.predict(np.array([[angle]]), return_std=True)
    letd = float(pred[0])
    uncertainty = float(1.96 * std[0])
    model_label = "GPR estimate"
else:
    letd = linear_predict(
        angle,
        xs,
        sub.letd_keV_um.to_numpy(float),
    )
    uncertainty = None
    model_label = "Piecewise-linear estimate"

is_observed = bool(np.any(np.isclose(xs, angle, atol=1e-8)))

if is_observed:
    observed = sub.iloc[np.argmin(np.abs(xs - angle))]
    letd = float(observed.letd_keV_um)
    model_label = "FLUKA simulation"
    uncertainty = None

dlet = pct(letd, base_letd)

st.subheader("Computational assessment")

a, b, c, d = st.columns(4)
a.metric("Scenario", scenario.replace(" rotation", ""))
b.metric("Profile", profile_label)
c.metric("Rotation", f"{angle:.1f}°")
d.metric("Evidence status", "SIMULATED" if is_observed else "ESTIMATED")

if is_observed:
    st.markdown(
        '<div class="status sim"><b>● FLUKA SIMULATED CONFIGURATION</b><br>'
        'The selected angle corresponds to an actual configuration in the supplied dataset.</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="status est"><b>● MODEL ESTIMATE</b><br>'
        'This angle is not an additional FLUKA simulation. The displayed value is '
        'estimated within the simulated domain using the selected model.</div>',
        unsafe_allow_html=True,
    )

st.markdown("### Observed / modeled response")

if scenario == "Whole-leg rotation":
    if is_observed:
        rbe = float(observed.rbe_dsb)
        dose = float(observed.dose_rel)
    else:
        if model_choice == "Gaussian Process Regression" and gpr_model is not None:
            rb_model = gpr_fit(xs, sub.rbe_dsb.to_numpy(float))
            dose_model = gpr_fit(xs, sub.dose_rel.to_numpy(float))
            rbe = float(rb_model.predict([[angle]])[0])
            dose = float(dose_model.predict([[angle]])[0])
        else:
            rbe = linear_predict(
                angle, xs, sub.rbe_dsb.to_numpy(float)
            )
            dose = linear_predict(
                angle, xs, sub.dose_rel.to_numpy(float)
            )

    rb0 = float(sub.iloc[np.argmin(np.abs(xs - amin))].rbe_dsb)
    d0 = float(sub.iloc[np.argmin(np.abs(xs - amin))].dose_rel)

    q1, q2, q3, q4 = st.columns(4)
    q1.metric(
        "LETd (keV/µm)",
        f"{letd:.3f}",
        f"{dlet:+.2f}% vs {amin:g}°",
    )
    q2.metric(
        "RBE_DSB",
        f"{rbe:.4f}",
        f"{pct(rbe, rb0):+.2f}%",
    )
    # The supplied `dose_rel` values are preserved exactly in the dataset.
    # For clinical-style readability, display them as a percentage relative to
    # the supplied 0° baseline rather than presenting the raw decimal.
    dose_vs_baseline_pct = 100.0 * dose / d0
    q3.metric(
        "Relative dose vs 0°",
        f"{dose_vs_baseline_pct:.2f}%",
        f"{pct(dose, d0):+.2f}% vs {amin:g}°",
    )
    q4.metric("Rotation magnitude", f"{angle:.1f}°")
    st.caption(
        "Relative dose vs 0° is derived only from the supplied dose_rel values: "
        "dose(angle) ÷ dose(0°) × 100. No new dose values were invented."
    )
else:
    q1, q2, q3 = st.columns(3)
    q1.metric(
        "LETd (keV/µm)",
        f"{letd:.3f}",
        f"{dlet:+.2f}% vs {amin:g}°",
    )
    q2.metric("Rotation magnitude", f"{angle:.1f}°")
    q3.metric("Observed FLUKA points", str(len(sub)))

if uncertainty is not None:
    st.caption(
        f"GPR 95% model interval for LETd: "
        f"{letd - uncertainty:.3f}–{letd + uncertainty:.3f} keV/µm. "
        "This is a statistical model interval, not a clinical confidence limit."
    )
else:
    st.caption(
        "For an observed FLUKA configuration, the displayed value is the supplied "
        "simulation result rather than a model estimate."
    )

st.markdown("### Evidence-bounded LETd sensitivity")

if abs(dlet) <= tolerance:
    level = "LOW MODELED SENSITIVITY"
    css = "safe"
    text = (
        "The modeled LETd deviation is within the selected research tolerance."
    )
elif abs(dlet) <= 2 * tolerance:
    level = "MODERATE MODELED SENSITIVITY"
    css = "warn"
    text = (
        "The modeled LETd deviation exceeds the selected research tolerance "
        "and should be examined against the underlying FLUKA evidence."
    )
else:
    level = "HIGH MODELED SENSITIVITY"
    css = "danger"
    text = (
        "The modeled LETd deviation substantially exceeds the selected "
        "research tolerance."
    )

st.markdown(
    f'<div class="status {css}"><b>{level}</b><br>{text}<br>'
    '<span class="small-note">This is a computational research classification, '
    'not a clinical treatment recommendation.</span></div>',
    unsafe_allow_html=True,
)

st.markdown("### Inverse research analysis")
st.write(
    "The model estimates the largest **positive rotation magnitude** within the "
    "supplied evidence domain for which LETd deviation remains within the selected "
    "research tolerance. It is not a clinically validated setup threshold."
)

grid = np.linspace(amin, amax, 400)

if model_choice == "Gaussian Process Regression" and gpr_model is not None:
    grid_pred, grid_std = gpr_model.predict(
        grid.reshape(-1, 1),
        return_std=True,
    )
    grid_metric = pct(grid_pred, base_letd)
else:
    grid_pred = np.interp(
        grid,
        xs,
        sub.letd_keV_um.to_numpy(float),
    )
    grid_std = np.zeros_like(grid)
    grid_metric = pct(grid_pred, base_letd)

theta_tol = inverse_tolerance(grid, grid_metric, tolerance)

if theta_tol is None:
    st.metric(
        "Maximum modeled positive rotation within tolerance",
        "None in evidence domain",
    )
else:
    st.metric(
        "Maximum modeled positive rotation within tolerance",
        f"{theta_tol:.2f}°",
    )
    st.caption(
        "This is a model-derived research boundary for the supplied positive-angle "
        "dataset. It is not a clinically validated tolerance. Negative rotations and "
        "other rotational axes have not been validated."
    )

st.markdown("### FLUKA evidence and model")

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.scatter(
    xs,
    sub.letd_keV_um,
    label="FLUKA simulation",
    zorder=3,
)

if model_choice == "Gaussian Process Regression" and gpr_model is not None:
    lo = grid_pred - 1.96 * grid_std
    hi = grid_pred + 1.96 * grid_std
    ax.plot(grid, grid_pred, label="GPR mean estimate")
    ax.fill_between(
        grid,
        lo,
        hi,
        alpha=0.18,
        label="GPR 95% model interval",
    )
else:
    ax.plot(
        grid,
        grid_pred,
        label="Piecewise-linear estimate",
    )

ax.axhline(
    base_letd,
    linestyle="--",
    linewidth=1,
    label=f"{amin:g}° reference",
)
ax.set_xlabel("Rotation magnitude (°)")
ax.set_ylabel("LETd (keV/µm)")
ax.set_title("Dose-weighted LET versus rotational setup magnitude")
ax.legend()
ax.grid(alpha=0.2)
st.pyplot(fig, use_container_width=True)
plt.close(fig)

x1, x2 = st.columns(2)

with x1:
    st.markdown("**Observed FLUKA configurations**")
    observed_table = sub.copy()
    observed_table["angle_deg"] = observed_table["angle_deg"].map(
        lambda x: f"{x:g}"
    )
    observed_table["letd_keV_um"] = observed_table["letd_keV_um"].map(
        lambda x: f"{x:.4f}"
    )
    st.dataframe(
        observed_table[["angle_deg", "letd_keV_um"]].rename(
            columns={
                "angle_deg": "Rotation (°)",
                "letd_keV_um": "LETd (keV/µm)",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

with x2:
    st.markdown("**Evidence provenance**")
    st.write("**Actual evidence:** supplied FLUKA configurations.")
    st.write(
        f"**Available rotation magnitudes:** "
        f"{', '.join(f'{x:g}°' for x in xs)}"
    )
    st.write(f"**Reference magnitude:** {amin:g}°")
    st.write(f"**Current result:** {model_label}")
    st.write("**Extrapolation:** disabled")
    st.write("**Negative-angle evidence:** not available")

with st.expander("Model validation diagnostics"):
    if len(sub) >= 3:
        actuals, gp_preds, gp_lo, gp_hi = gpr_loocv(
            xs,
            sub.letd_keV_um.to_numpy(float),
        )

        lin_preds = []
        for i in range(len(xs)):
            mask = np.arange(len(xs)) != i
            lin_preds.append(
                linear_predict(
                    xs[i],
                    xs[mask],
                    actuals[mask],
                )
            )
        lin_preds = np.asarray(lin_preds)

        diag = pd.DataFrame({
            "Metric": [
                "GPR LOOCV RMSE (keV/µm)",
                "Linear LOOCV RMSE (keV/µm)",
                "GPR LOOCV MAE (keV/µm)",
                "Linear LOOCV MAE (keV/µm)",
                "GPR 95% interval coverage",
            ],
            "Value": [
                rmse(gp_preds - actuals),
                rmse(lin_preds - actuals),
                mae(gp_preds - actuals),
                mae(lin_preds - actuals),
                f"{100*np.mean((actuals >= gp_lo) & (actuals <= gp_hi)):.1f}%",
            ],
        })

        st.dataframe(
            diag,
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "LOOCV is an internal computational validation of prediction against "
            "held-out supplied observations. With only a few simulated angles, these "
            "diagnostics should be interpreted cautiously and do not establish clinical validity."
        )
    else:
        st.warning(
            "At least three observations are needed for this model diagnostic."
        )

st.markdown("### Metrics not currently available")
st.caption(
    "D95, D98, V95, V100, and other DVH-derived target-coverage metrics are "
    "intentionally not displayed because they are not present in the supplied dataset. "
    "They should only be added after actual 3D dose-volume data are generated."
)

with st.expander("Underlying research dataset"):
    st.caption(
        "Displayed rows are read directly from the supplied Excel workbook's "
        "Framework_Data sheet. No new simulation values are generated by the app."
    )
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
    )
    csv_bytes = df.to_csv(index=False).encode()
    st.download_button(
        "Download normalized dataset (CSV)",
        csv_bytes,
        "framework_data_normalized.csv",
        "text/csv",
    )
    try:
        excel_bytes = (Path(__file__).resolve().parent / "proton_setup_framework_evidence_audited_v2.xlsx").read_bytes()
        st.download_button(
            "Download original Excel evidence workbook",
            excel_bytes,
            "proton_setup_framework_evidence_audited_v2.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    except FileNotFoundError:
        st.warning("Original Excel workbook is not available in the deployed app files.")

st.divider()
st.caption(
    "Evidence level: computational proof-of-concept. The current dataset was "
    "read from the supplied Excel evidence workbook and generated from a self-developed simplified lower-leg FLUKA geometry. Future "
    "work should include independent FLUKA configurations, uncertainty validation, "
    "and anatomically realistic voxelized/anthropomorphic models before any clinical interpretation."
)
