# Proton Rotational Sensitivity Framework V3.1

V3.1 is a refinement of the V3 research prototype.

## What was fixed
- Removed the potentially misleading `±` from the inverse-analysis result. The current dataset contains positive rotation magnitudes only, so the tool now reports a **maximum modeled positive rotation**.
- Changed “angle” terminology to **rotation magnitude** where appropriate.
- Moved units into metric labels so values such as `4.220 keV/µm` are not visually truncated.
- Shortened scenario/profile labels so Streamlit metric cards remain readable.
- Renamed the inverse slider to **LETd research tolerance (%)**, because the current inverse calculation is based on LETd only.
- Explicitly states that negative rotations and other rotational axes are not validated.
- Clarified that GPR is a statistical surrogate, not a physics-informed transport model.
- Strengthened the warning that LOOCV with a very small number of simulated angles is exploratory rather than evidence of clinical validity.
- Preserved the supplied FLUKA dataset without adding fabricated observations.
- Continues to withhold D95/V100 because those metrics are not present in the supplied dataset.

## Supplied evidence domain
- Whole leg: 0°, 4°, 10°, 15°
- Tibial 1D profile: 0°, 6°, 10°, 15°, 20°
- Tibial other profile: 0°, 6°, 10°, 15°, 20°

## Run locally
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Scientific status
Computational proof-of-concept. GPR estimates are model outputs conditioned on the supplied FLUKA points. They are not additional Monte Carlo simulations and are not clinically validated confidence intervals.


## V3.2 display/interpretation fixes

- The verified FLUKA dataset is unchanged.
- LETd metric cards now wrap the full `keV/µm` unit instead of truncating it.
- The whole-leg dose card now reports dose relative to the supplied 0° baseline as a percentage.
- The underlying `dose_rel` values remain unchanged and are not treated as newly generated clinical measurements.
- GPR intervals are explicitly labeled as statistical model intervals, not clinical confidence limits.


## V3.3 Excel evidence build

- The app now reads the supplied `proton_setup_framework_evidence_audited_v2.xlsx` workbook directly.
- The `Framework_Data` sheet is the primary data source used by the prototype.
- The original Excel workbook is bundled with the application for provenance and can be downloaded from the app.
- No simulation values are generated or altered by the app.
- Rows without LETd are retained in the underlying workbook-derived table but are excluded from LETd modeling because the metric is unavailable for those rows.
