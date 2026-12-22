"""Compute all 6 empirical-to-model bridge analyses connecting W_data1125.xlsx to China ERW modeling.

Modules:
  1. Mineralogy & feedstock benchmark audit (W694 2.6% CaCO3, BET 0.33 m2/g, PSD <= 75 um)
  2. Empirical f_field inversion from 12 measured weathering rates (Studies 7, 12, 13)
  3. Empirical Delta_pH = f(initial_pH, dose, setting) response & kinetic self-passivation
  4. Safe application dose redline (SIC gain vs SOC stability vs high-dose CO2 priming)
  5. Agronomic yield co-benefit cost offset across 5-tier mineral price ladder & 4 major crops
  6. China cropland pH-climate Evidence Gap Map quantification (24 studies vs 168.90 Mha cropland)
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LIB = str(_Path(__file__).resolve().parent.parent / "lib")
if _LIB not in _sys.path:
    _sys.path.insert(0, _LIB)
import config_paths as _CP  # noqa: E402
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
BASE = _CP.ROOT
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(BASE / "code"))

import assumptions as A                                   # noqa: E402
import erw_model as M                                       # noqa: E402
import meta_engine as ME                                    # noqa: E402

DATA_DIR = _CP.OUTPUTS_DIR
DATA_DIR.mkdir(exist_ok=True)


def module1_mineralogy(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize feedstock mineralogy, native CaCO3, BET SSA, and PSD across the 24 studies."""
    mat = M.MATERIALS["wollastonite_w694"]
    rows = []
    for study_id, g in df.groupby("Study"):
        caco3 = pd.to_numeric(g["Rock_CaCO3_pct"], errors="coerce").dropna()
        cao = pd.to_numeric(g["CaO"], errors="coerce").dropna()
        sio2 = pd.to_numeric(g["SiO2"], errors="coerce").dropna()
        bet = pd.to_numeric(g["BET"], errors="coerce").dropna()
        psd = pd.to_numeric(g["PSD_um"], errors="coerce").dropna()
        psd_val = float(psd.iloc[0]) if len(psd) else np.nan
        # Predicted BET SSA (m2/g) from anchored W694 SSA law (b=5.440, m=-1.000; cm2/g -> /1e4 for m2/g)
        pred_bet_m2g = (
            float((10.0 ** (mat.ssa_a + mat.ssa_b * np.log10(psd_val))) / 1e4)
            if not np.isnan(psd_val) and psd_val > 0 else np.nan
        )
        rows.append({
            "Study": int(study_id),
            "Year": int(g["Year"].iloc[0]),
            "Experiment_setting": str(g["Experiment_setting"].iloc[0]),
            "setting_group": str(g["setting_group"].iloc[0]),
            "Vegetation": str(g["Vegetation_type"].iloc[0]),
            "Rock_CaCO3_pct": float(caco3.iloc[0]) if len(caco3) else np.nan,
            "CaO_pct": float(cao.iloc[0]) if len(cao) else np.nan,
            "SiO2_pct": float(sio2.iloc[0]) if len(sio2) else np.nan,
            "BET_m2_g": float(bet.iloc[0]) if len(bet) else np.nan,
            "PSD_um": psd_val,
            "PSD_basis": str(g["PSD_basis"].dropna().iloc[0]) if g["PSD_basis"].notna().any() else "",
            "Anchored_SSA_at_PSD_m2_g": pred_bet_m2g,
            "Dose_t_ha_list": "; ".join(sorted({str(v) for v in g["Mineral_application_amount"].dropna()})),
        })
    out = pd.DataFrame(rows)
    out.to_csv(_CP.OUTPUTS_DIR / "Bridge1_mineralogy_benchmark.csv", index=False, encoding="utf-8-sig")
    return out


def invert_f_field(target_x: float, ph: float, temp_c: float, p80_um: float, t_yr: float, mat) -> float:
    """Solve dissolved_fraction(bet_rate(pH, T) * f, t_yr, mat, p80_um) == target_x for f."""
    if not (0.0 < target_x < 0.999999):
        return np.nan
    r_lab = float(M.bet_rate(mat.kinetics, np.array([ph]), np.array([temp_c + 273.15]))[0])

    def resid(log10_f: float) -> float:
        f = 10.0 ** log10_f
        x = float(M.dissolved_fraction(np.array([r_lab * f]), t_yr, mat, p80_um)[0])
        return x - target_x

    # Bracket across [1e-6, 100]
    lo, hi = -6.0, 2.0
    if resid(lo) > 0:
        return 10.0 ** lo
    if resid(hi) < 0:
        return 10.0 ** hi
    sol = optimize.brentq(resid, lo, hi, xtol=1e-7)
    return float(10.0 ** sol)


def module2_ffield_inversion(df: pd.DataFrame) -> pd.DataFrame:
    """Invert apparent f_field from all 12 measured weathering observations (Studies 7, 12, 13)."""
    mat = M.MATERIALS["wollastonite_w694"]
    sub = df.loc[df["Weathering_rate_reported"].notna()].copy()

    rows = []
    for r in sub.itertuples():
        study = int(r.Study)
        site = str(r.Site_label) if pd.notna(r.Site_label) else ""
        setting = str(r.Experiment_setting)
        x_meas = float(r.Weathering_rate_reported) / 100.0
        # pH: use Initial_soil_pH if available, else pH_control (Study 13 Shenyang pH_control = 7.01)
        ph_init = float(r.Initial_soil_pH) if pd.notna(r.Initial_soil_pH) else float(r.pH_control)
        ph_end = float(r.pH_treatment) if pd.notna(r.pH_treatment) else ph_init
        ph_mid = 0.5 * (ph_init + ph_end)

        # Temperature: laboratory incubation/pot/column vs field growing-season / MAT
        # Study 7 & 12: room temperature pot/column (~22-25 C; check Incubation_temperature or MAT)
        # Note: Study 7 & 12 are indoor lab pot/column at ~25 C (standard indoor), while Study 13 is
        # Shenyang/JiAn paddy rice field (growing season May-Oct ~20 C Shenyang, ~25 C JiAn vs annual MAT 8.4 / 18.0 C)
        t_mat = float(r.Temperature) if pd.notna(r.Temperature) else 15.0
        if setting in ("Pot", "Column"):
            t_eff = float(r.Incubation_temperature) if pd.notna(r.Incubation_temperature) else 25.0
            t_basis = "Lab room/incubation (25 C)"
        else:
            # Study 13: single rice growing season (~150 d = 5 months, May-Oct); use growing-season temp
            # Shenyang MAT 8.4 C -> May-Oct growing season ~20.0 C; JiAn MAT 18.0 C -> May-Oct ~25.0 C
            t_eff = 20.0 if "Shenyang" in site else 25.0
            t_basis = f"Growing-season T ({t_eff:.0f} C; MAT={t_mat:.1f} C)"

        # Duration (days -> yr)
        if pd.notna(r.Duration_days):
            days = float(r.Duration_days)
            dur_basis = "reported_days"
        else:
            # Study 13: single rice season (~150 days, May-Oct harvest)
            days = 150.0
            dur_basis = "1_rice_season_150d"
        t_yr = days / 365.25

        # PSD -> P80 (Study 7/12/13 report 75 um mean/D50/max; sensitivity: P80 = 75 um & 58 um)
        psd = float(r.PSD_um) if pd.notna(r.PSD_um) else 75.0
        p80_ref = 75.0 if psd >= 70 else psd

        f_init = invert_f_field(x_meas, ph_init, t_eff, p80_ref, t_yr, mat)
        f_mid = invert_f_field(x_meas, ph_mid, t_eff, p80_ref, t_yr, mat)
        f_mat = invert_f_field(x_meas, ph_mid, t_mat, p80_ref, t_yr, mat)
        # Also test P80 = 58 um (if 75 um is maximum sieve opening, D80 ~ 55-60 um)
        f_mid_58 = invert_f_field(x_meas, ph_mid, t_eff, 58.0, t_yr, mat)

        rows.append({
            "ID": int(r.ID),
            "Study": study,
            "Experiment_setting": setting,
            "Site": site,
            "Dose_t_ha": float(r.Mineral_application_amount) if pd.notna(r.Mineral_application_amount) else np.nan,
            "Duration_days": days,
            "Duration_basis": dur_basis,
            "pH_init": ph_init,
            "pH_end": ph_end,
            "pH_mid": ph_mid,
            "T_eff_C": t_eff,
            "T_MAT_C": t_mat,
            "T_basis": t_basis,
            "P80_ref_um": p80_ref,
            "Weathering_measured_pct": x_meas * 100.0,
            "Weathering_basis": str(r.Weathering_rate_basis),
            "f_field_init_pH": f_init,
            "f_field_mid_pH": f_mid,
            "f_field_mid_pH_58um": f_mid_58,
            "f_field_MAT": f_mat,
        })

    out = pd.DataFrame(rows)
    out.to_csv(_CP.INPUTS_DIR / "empirical_dissolution_n12.csv", index=False, encoding="utf-8-sig")
    return out


def module3_dph_response(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Build empirical Delta_pH = f(initial_pH, dose, setting) dataset & regressions."""
    sub = ME.filter_primary_rows(df, "pH")
    rows = []
    for r in sub.itertuples():
        ph_c = float(r.pH_control)
        ph_t = float(r.pH_treatment)
        ph0 = float(r.Initial_soil_pH) if pd.notna(r.Initial_soil_pH) else ph_c
        dph = ph_t - ph_c
        # Harmonize dose into t/ha equivalent (for controlled g/kg, 10 g/kg ~ 13 t/ha at 10 cm, rho=1.3)
        if pd.notna(r.Mineral_application_amount):
            dose_tha = float(r.Mineral_application_amount)
            dose_src = "reported_t_ha"
        elif pd.notna(r.Dose_reported) and "g/kg" in str(r.Dose_unit):
            # 0-10 cm bulk density ~1.3 g/cm3 -> 1,300 t soil/ha -> 1 g/kg = 1.3 t/ha
            # 0-20 cm -> 2,600 t soil/ha -> 1 g/kg = 2.6 t/ha
            layer = str(r.Soil_layer) if pd.notna(r.Soil_layer) else "0-10"
            factor = 2.6 if "20" in layer else 1.3
            dose_tha = float(r.Dose_reported) * factor
            dose_src = f"converted_g_kg_x{factor}"
        else:
            dose_tha = np.nan
            dose_src = "missing"

        # Kinetic self-passivation ratio on acid branch (n_H+ = 0.40): R(pH_t)/R(pH_c) = 10^(-0.40 * dph)
        # Account for neutral branch floor at pH ~ 8.775
        mat = M.MATERIALS["wollastonite_w694"]
        r_c = float(M.bet_rate(mat.kinetics, np.array([ph_c]), np.array([298.15]))[0])
        r_t = float(M.bet_rate(mat.kinetics, np.array([ph_t]), np.array([298.15]))[0])
        rate_ratio = r_t / r_c

        rows.append({
            "ID": int(r.ID),
            "Study": int(r.Study),
            "site_cluster": str(r.site_cluster),
            "Experiment_setting": str(r.Experiment_setting),
            "setting_group": str(r.setting_group),
            "pH_init": ph0,
            "pH_control": ph_c,
            "pH_treatment": ph_t,
            "delta_pH": dph,
            "dose_t_ha_eq": dose_tha,
            "dose_source": dose_src,
            "kinetic_rate_ratio": rate_ratio,
            "kinetic_slowdown_pct": (1.0 - rate_ratio) * 100.0,
        })

    out = pd.DataFrame(rows)
    out.to_csv(_CP.OUTPUTS_DIR / "Bridge3_dph_response.csv", index=False, encoding="utf-8-sig")

    # Fit linear regressions Delta_pH = a + b * pH_control separately for Field and Controlled
    reg_stats = {}
    for grp_name in ("Field", "Controlled"):
        g = out.loc[out.setting_group == grp_name].dropna(subset=["pH_control", "delta_pH"])
        slope, intercept, r_val, p_val, std_err = stats.linregress(g["pH_control"], g["delta_pH"])
        reg_stats[grp_name] = {
            "n": len(g), "slope": slope, "intercept": intercept,
            "r2": r_val ** 2, "p": p_val, "se": std_err,
            "mean_dph_acid": float(g.loc[g.pH_control < 6.5, "delta_pH"].mean()),
            "mean_dph_neut_alk": float(g.loc[g.pH_control >= 6.5, "delta_pH"].mean()),
            "med_slowdown_acid_pct": float(g.loc[g.pH_control < 6.5, "kinetic_slowdown_pct"].median()),
        }
    return out, reg_stats


def module4_dose_redline(df: pd.DataFrame) -> pd.DataFrame:
    """Compile dose-resolved SIC, SOC, and Soil CO2 flux responses (incl. Study 5 high-dose priming)."""
    rows = []
    # Map every row to harmonized dose_t_ha_eq
    def get_dose(r) -> float:
        if pd.notna(r.Mineral_application_amount):
            return float(r.Mineral_application_amount)
        if pd.notna(r.Dose_reported) and "g/kg" in str(r.Dose_unit):
            layer = str(r.Soil_layer) if pd.notna(r.Soil_layer) else "0-10"
            factor = 2.6 if "20" in layer else 1.3
            return float(r.Dose_reported) * factor
        return np.nan

    # 1. SIC, SOC, absolute Soil_CO2_flux from deduplicated primary sets
    for var in ("SIC", "SOC", "Soil_CO2_flux"):
        sub = ME.filter_primary_rows(df, var)
        for r in sub.itertuples():
            mc = float(getattr(r, f"{var}_control"))
            mt = float(getattr(r, f"{var}_treatment"))
            dose = get_dose(r)
            if np.isnan(dose):
                continue
            pct = ((mt - mc) / mc * 100.0) if mc > 0 else np.nan
            rows.append({
                "ID": int(r.ID), "Study": int(r.Study), "site_cluster": str(r.site_cluster),
                "Experiment_setting": str(r.Experiment_setting), "setting_group": str(r.setting_group),
                "endpoint": var, "dose_t_ha_eq": dose,
                "control": mc, "treatment": mt, "pct_change": pct,
                "pH_init": float(r.Initial_soil_pH) if pd.notna(r.Initial_soil_pH) else np.nan,
                "note": "zero_baseline_SIC" if (var == "SIC" and mc == 0) else "absolute_pair",
            })

    # 2. Study 5 (Yan 2023): 12 subtropical soils relative CO2 flux priming at 100 g/kg (~130 t/ha)
    s5 = df.loc[(df["Study"] == 5) & (df["ID"] != 21) & df["Soil_CO2_flux_change_pct"].notna()]
    for r in s5.itertuples():
        rows.append({
            "ID": int(r.ID), "Study": 5, "site_cluster": f"S05_{r.Site_label}",
            "Experiment_setting": "Incubation", "setting_group": "Controlled",
            "endpoint": "Soil_CO2_flux", "dose_t_ha_eq": 130.0,  # 100 g/kg * 1.3 t/ha per g/kg (0-10 cm)
            "control": np.nan, "treatment": np.nan,
            "pct_change": float(r.Soil_CO2_flux_change_pct),
            "pH_init": float(r.Initial_soil_pH) if pd.notna(r.Initial_soil_pH) else np.nan,
            "note": "Study5_100g_kg_priming",
        })

    out = pd.DataFrame(rows)
    out.to_csv(_CP.OUTPUTS_DIR / "Bridge4_dose_redline.csv", index=False, encoding="utf-8-sig")
    return out


def module5_yield_cost_offset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify agronomic yield revenue offset on wollastonite CDR net cost across 5 price tiers & 4 crops."""
    # 1. Extract Meta field yield effect (overall + rice vs soybean)
    sub_y = ME.filter_primary_rows(df, "Yield")
    eff_y = ME.compute_effects(sub_y, "Yield", "lnRR")
    r_all = ME.fit_three_level_reml(eff_y.yi, eff_y.vi, eff_y.site_cluster)
    meta_gain_mean = ME.lnrr_to_pct(r_all["est"])   # +14.8%
    meta_gain_lo = ME.lnrr_to_pct(r_all["ci_lo"])   # +5.5%
    meta_gain_hi = ME.lnrr_to_pct(r_all["ci_hi"])   # +24.8%

    # 2. Load exact 5-tier mineral price CDR costs from FigS17_price_sensitivity.csv (W694 Central f=0.045)
    #    Mode A for 7.5 / 18.1 / 36.0; Mode B (zero double-counting) for 55.6 / 104.2
    price_csv = _CP.INPUTS_DIR / "price_sensitivity.csv"
    pr = pd.read_csv(price_csv)
    pr_cen = pr.loc[pr["scenario"] == "central_f0.045"].copy()

    tiers = [
        ("aggregate_proxy", "Aggregate proxy (7.5 USD/t)"),
        ("raw_ore", "Raw ore (130 CNY/t)"),
        ("concentrate", "Mine conc. (259 CNY/t)"),
        ("trial_powder", "Trial powder (400 CNY/t)"),
        ("comm_200mesh", "200-mesh powder (750 CNY/t)"),
    ]
    tier_costs = []
    for t_key, t_label in tiers:
        for pw in (1, 2):
            m = pr_cen.loc[(pr_cen["pathway"] == pw) & (pr_cen["tier_key"] == t_key)]
            if len(m) == 0:
                continue
            tier_costs.append((
                t_label,
                float(m["price_usd_t"].iloc[0]),
                str(m["accounting_mode"].iloc[0]),
                pw,
                float(m["weighted_cost_usd_t_co2"].iloc[0]),
            ))

    # National mean net CO2 removal per ha (Central f=0.045, 100 um):
    # P1: 1.425 Gt / 168.90 Mha = 8.436 tCO2/ha @ 20 t/ha (4.218 tCO2/ha @ 10 t/ha)
    # P2: 0.837 Gt / 168.90 Mha = 4.956 tCO2/ha @ 20 t/ha (2.478 tCO2/ha @ 10 t/ha)
    ncdr_per_ha = {
        (1, 20): 8.436, (1, 10): 4.218,
        (2, 20): 4.956, (2, 10): 2.478,
    }

    # Official China national average crop yields & farm-gate prices (NBS / MARA 2023-2024; FX = 6.7138 CNY/USD, 2026-10-30)
    fx = A.CNY_PER_USD
    crops = [
        ("Rice", 7.13, 2700.0 / fx),
        ("Maize", 6.53, 2300.0 / fx),
        ("Wheat", 5.85, 2500.0 / fx),
        ("Soybean", 2.00, 4800.0 / fx),
    ]

    offset_rows = []
    # Main rice-benchmark table across 5 price tiers x 2 pathways x 2 doses x yield-gain scenarios
    rice_rev_ha_yr = 7.13 * (2700.0 / fx)
    for t_label, p_usd, mode_lbl, pw, gross_cost in tier_costs:
        for dose in (20, 10):
            ncdr_ha = ncdr_per_ha[(pw, dose)]
            for gain_lbl, gain_pct, yrs in [
                ("No yield credit", 0.0, 0),
                ("Conservative (+5.5%, 1 yr)", meta_gain_lo, 1),
                ("Meta mean (+14.8%, 1 yr)", meta_gain_mean, 1),
                ("Conservative (+5.5%, 3 yr)", meta_gain_lo, 3),
                ("Meta mean (+14.8%, 3 yr)", meta_gain_mean, 3),
            ]:
                rev_usd_ha = rice_rev_ha_yr * (gain_pct / 100.0) * yrs
                credit_usd_tco2 = rev_usd_ha / ncdr_ha
                net_cost = gross_cost - credit_usd_tco2
                offset_rows.append({
                    "price_tier": t_label, "rock_price_usd_t": p_usd, "cost_mode": mode_lbl,
                    "pathway": pw, "dose_t_ha": dose, "ncdr_t_ha": ncdr_ha,
                    "yield_scenario": gain_lbl, "yield_gain_pct": gain_pct, "persistence_yr": yrs,
                    "gross_cdr_cost_usd_t": gross_cost,
                    "yield_revenue_usd_ha": rev_usd_ha,
                    "yield_credit_usd_t": credit_usd_tco2,
                    "net_effective_cost_usd_t": net_cost,
                })
    offset_df = pd.DataFrame(offset_rows)
    offset_df.to_csv(_CP.OUTPUTS_DIR / "Bridge5_yield_cost_offset.csv", index=False, encoding="utf-8-sig")

    # Break-even yield gain (%) for 1-year persistence across 4 crops x 5 price tiers (P1, 10 & 20 t/ha)
    be_rows = []
    for crop_name, y_tha, p_crop_usd in crops:
        rev_ha = y_tha * p_crop_usd
        for t_label, p_usd, mode_lbl, pw, gross_cost in tier_costs:
            if pw != 1:
                continue
            for dose in (10, 20):
                ncdr_ha = ncdr_per_ha[(1, dose)]
                tot_cost_ha = gross_cost * ncdr_ha
                be_0_1yr = (tot_cost_ha / rev_ha) * 100.0
                be_0_3yr = be_0_1yr / 3.0
                be_50_1yr = max(0.0, (gross_cost - 50.0) * ncdr_ha / rev_ha * 100.0)
                be_rows.append({
                    "crop": crop_name, "base_yield_t_ha": y_tha, "crop_price_usd_t": p_crop_usd,
                    "base_revenue_usd_ha_yr": rev_ha, "price_tier": t_label, "rock_price_usd_t": p_usd,
                    "dose_t_ha": dose, "gross_p1_cost_usd_t": gross_cost,
                    "breakeven_0usd_1yr_pct": be_0_1yr,
                    "breakeven_0usd_3yr_pct": be_0_3yr,
                    "breakeven_50usd_1yr_pct": be_50_1yr,
                })
    be_df = pd.DataFrame(be_rows)
    be_df.to_csv(_CP.OUTPUTS_DIR / "Bridge5_breakeven_by_crop.csv", index=False, encoding="utf-8-sig")
    return offset_df, be_df


def module6_evidence_gap(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare China's 2,459 cropland cells (168.90 Mha) against the 24 empirical Meta studies."""
    grid = pd.read_csv(_CP.INPUTS_DIR / "grid_master.csv")
    grid = grid.loc[grid.viable.astype(bool)].copy()
    tot_area = float(grid.cropland_ha.sum())

    # Bin cropland & Meta studies into pH classes (<6.5, 6.5-7.5, >7.5)
    ph_grid = grid.pH_alternative_HWSD_D1
    def ph_bin(series: pd.Series) -> pd.Series:
        return pd.cut(series, bins=[0, 6.5, 7.5, 14.0], labels=["Acidic (<6.5)", "Neutral (6.5\u20137.5)", "Alkaline (>7.5)"], right=False)

    grid["ph_class"] = ph_bin(ph_grid)

    # Study-site unique points (note: preserve exact Lon/Lat from W_data1125.xlsx untouched)
    site_rows = []
    for (study_id, site_lbl), g in df.groupby(["Study", "Site_label"], dropna=False):
        ph0 = pd.to_numeric(g["Initial_soil_pH"], errors="coerce").dropna()
        ph_c = pd.to_numeric(g["pH_control"], errors="coerce").dropna()
        ph_val = float(ph0.mean()) if len(ph0) else (float(ph_c.mean()) if len(ph_c) else np.nan)
        t_val = pd.to_numeric(g["Temperature"], errors="coerce").dropna()
        p_val = pd.to_numeric(g["Precipitation"], errors="coerce").dropna()
        dur_m = pd.to_numeric(g["Mineral_duration"], errors="coerce").dropna()
        site_rows.append({
            "Study": int(study_id),
            "Site_label": str(site_lbl) if pd.notna(site_lbl) else "",
            "Lon": float(g["Lon"].iloc[0]),
            "Lat": float(g["Lat"].iloc[0]),
            "Experiment_setting": str(g["Experiment_setting"].iloc[0]),
            "setting_group": str(g["setting_group"].iloc[0]),
            "Vegetation": str(g["Vegetation_type"].iloc[0]),
            "soil_pH": ph_val,
            "MAT_C": float(t_val.iloc[0]) if len(t_val) else np.nan,
            "MAP_mm": float(p_val.iloc[0]) if len(p_val) else np.nan,
            "duration_months": float(dur_m.max()) if len(dur_m) else np.nan,
            "n_obs_rows": int(len(g)),
        })
    sites_df = pd.DataFrame(site_rows)
    sites_df["ph_class"] = ph_bin(sites_df["soil_pH"])
    sites_df.to_csv(_CP.OUTPUTS_DIR / "Bridge6_meta_sites.csv", index=False, encoding="utf-8-sig")

    # Summary gap table by pH class
    gap_rows = []
    n_obs_tot = int(df["Initial_soil_pH"].notna().sum())
    n_sites_tot = int(sites_df["soil_pH"].notna().sum())
    n_field_sites = int(sites_df.loc[sites_df.setting_group == "Field", "soil_pH"].notna().sum())

    df_ph_cls = ph_bin(pd.to_numeric(df["Initial_soil_pH"], errors="coerce"))
    for cls in ["Acidic (<6.5)", "Neutral (6.5\u20137.5)", "Alkaline (>7.5)"]:
        c_area = float(grid.loc[grid.ph_class == cls, "cropland_ha"].sum())
        m_obs = int((df_ph_cls == cls).sum())
        m_sites = int((sites_df.ph_class == cls).sum())
        m_field = int(((sites_df.ph_class == cls) & (sites_df.setting_group == "Field")).sum())
        gap_rows.append({
            "pH_class": cls,
            "china_cropland_mha": c_area / 1e6,
            "china_cropland_share_pct": c_area / tot_area * 100.0,
            "meta_obs_rows": m_obs,
            "meta_obs_share_pct": m_obs / n_obs_tot * 100.0,
            "meta_site_entries": m_sites,
            "meta_site_share_pct": m_sites / n_sites_tot * 100.0,
            "meta_field_sites": m_field,
            "meta_field_share_pct": m_field / n_field_sites * 100.0 if n_field_sites else 0.0,
        })
    gap_df = pd.DataFrame(gap_rows)
    gap_df.to_csv(_CP.OUTPUTS_DIR / "Bridge6_evidence_gap.csv", index=False, encoding="utf-8-sig")
    return sites_df, gap_df


def main() -> None:
    df = ME.load_meta_data()

    print("=== MODULE 1: Mineralogy & Feedstock Benchmark ===")
    m1 = module1_mineralogy(df)
    caco3_s = m1["Rock_CaCO3_pct"].dropna()
    bet_s = m1["BET_m2_g"].dropna()
    psd_s = m1["PSD_um"].dropna()
    print(f"  Studies reporting CaCO3: {len(caco3_s)} | values: {caco3_s.value_counts().to_dict()}")
    print(f"  Studies reporting BET:   {len(bet_s)} | values: {bet_s.tolist()} m2/g")
    mat_w = M.MATERIALS["wollastonite_w694"]
    ssa_75 = (10.0 ** (mat_w.ssa_a + mat_w.ssa_b * np.log10(75.0))) / 1e4
    ssa_58 = (10.0 ** (mat_w.ssa_a + mat_w.ssa_b * np.log10(58.0))) / 1e4
    print(f"  Anchored W694 SSA @ 75 um = {ssa_75:.3f} m2/g; @ 58 um = {ssa_58:.3f} m2/g")
    print(f"  Studies reporting PSD:   {len(psd_s)} | min={psd_s.min()}, med={psd_s.median()}, max={psd_s.max()} um")

    print("\n=== MODULE 2: Empirical f_field Inversion (12 measured weathering rates) ===")
    m2 = module2_ffield_inversion(df)
    print(m2[["Study", "Experiment_setting", "Site", "Dose_t_ha", "Duration_days", "pH_init", "pH_end",
              "Weathering_measured_pct", "f_field_init_pH", "f_field_mid_pH", "f_field_mid_pH_58um"]].round(4).to_string(index=False))
    for grp, g in [("All 12 obs", m2), ("Field (Study 13)", m2[m2.Experiment_setting == "Field"]),
                   ("Column (Study 12)", m2[m2.Experiment_setting == "Column"]),
                   ("Pot (Study 7)", m2[m2.Experiment_setting == "Pot"])]:
        v = g["f_field_mid_pH"].dropna()
        print(f"  {grp:18s}: geom_mean={np.exp(np.mean(np.log(v))):.4f}, med={v.median():.4f}, IQR=[{v.quantile(0.25):.4f}, {v.quantile(0.75):.4f}], range=[{v.min():.4f}, {v.max():.4f}]")

    print("\n=== MODULE 3: Empirical Delta_pH Response & Kinetic Self-Passivation ===")
    m3, reg3 = module3_dph_response(df)
    for k, st in reg3.items():
        print(f"  {k:11s} (n={st['n']:2d}): dph = {st['intercept']:+.2f} {st['slope']:+.3f}*pH0 | "
              f"R2={st['r2']:.3f}, p={st['p']:.3g} | Acid mean={st['mean_dph_acid']:+.2f}, Neut/Alk={st['mean_dph_neut_alk']:+.2f} | "
              f"Med acid slowdown={st['med_slowdown_acid_pct']:.1f}%")

    print("\n=== MODULE 4: Safe Dose Redline ===")
    m4 = module4_dose_redline(df)
    for ep in ("SIC", "SOC", "Soil_CO2_flux"):
        sub = m4.loc[(m4["endpoint"] == ep) & m4["pct_change"].notna()]
        lo = sub.loc[sub["dose_t_ha_eq"] <= 20, "pct_change"]
        hi = sub.loc[sub["dose_t_ha_eq"] > 20, "pct_change"]
        print(f"  {ep:14s}: <=20 t/ha (n={len(lo):2d}) med={lo.median():+6.1f}% [{lo.min():+.1f}%, {lo.max():+.1f}%] | "
              f">20 t/ha (n={len(hi):2d}) med={hi.median():+6.1f}% [{hi.min():+.1f}%, {hi.max():+.1f}%]")

    print("\n=== MODULE 5: Agronomic Yield Co-Benefit Cost Offset (Rice Benchmark, P1) ===")
    m5_off, m5_be = module5_yield_cost_offset(df)
    p1_20 = m5_off.loc[(m5_off.pathway == 1) & (m5_off.dose_t_ha == 20)]
    piv = p1_20.pivot(index="price_tier", columns="yield_scenario", values="net_effective_cost_usd_t")
    print("  20 t/ha P1 Net Effective Cost (USD/tCO2):")
    print(piv[["No yield credit", "Conservative (+5.5%, 1 yr)", "Meta mean (+14.8%, 1 yr)", "Conservative (+5.5%, 3 yr)"]].round(1).to_string())
    p1_10 = m5_off.loc[(m5_off.pathway == 1) & (m5_off.dose_t_ha == 10)]
    piv10 = p1_10.pivot(index="price_tier", columns="yield_scenario", values="net_effective_cost_usd_t")
    print("  10 t/ha P1 Net Effective Cost (USD/tCO2):")
    print(piv10[["No yield credit", "Conservative (+5.5%, 1 yr)", "Meta mean (+14.8%, 1 yr)"]].round(1).to_string())

    print("\n=== MODULE 6: China Evidence Gap ===")
    sites6, gap6 = module6_evidence_gap(df)
    print(gap6.round(2).to_string(index=False))
    print(f"  Max trial duration across all 24 studies: {sites6['duration_months'].max():.1f} months ({sites6['duration_months'].max()/12:.2f} yr)")


if __name__ == "__main__":
    main()
