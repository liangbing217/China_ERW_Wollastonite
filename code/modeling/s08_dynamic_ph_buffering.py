"""Four prioritized robustness & audit analyses (1128 enhancement follow-up):
  Task 1: Carbon accounting audit (Strict Pathway 2 eta<=1.0 vs Mixed IC delta_SIC+delta_DIC;
          mass-balance verification & zero double-counting check).
  Task 2: Full annual (2025-2100) regional NCDR curves & exact rank-reversal crossover years
          across efficiency scenarios and weathering rates (Central & Conservative).
  Task 3: Dynamic coupling of pH feedback & pH-dependent efficiency (M1 vs M2 vs M3).
  Task 4: Incremental benefit & penalty of particle-size optimization over 100 um
          (extra CDR, extra energy, extra LCA emissions, incremental cost USD / t extra CO2)
          under S1 (original) and S2 (uniform dry).

All outputs written exclusively under 1128/data/ and 1128/figures/.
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

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_ROOT = _CP.ROOT
OUT_DATA = _CP.AUDIT_DATA_DIR
OUT_FIGS = _CP.OUT_FIG_DIR / "diagnostics"
BASE = _CP.ROOT
_CP.ensure_import_paths()
sys.path.insert(0, str(HERE))

import assumptions as A  # noqa: E402
import erw_model as M  # noqa: E402
import s06_size_horizon_sweep as I13  # noqa: E402
import s07_ph_efficiency_contrast as I5  # noqa: E402

OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)

MAT = M.MATERIALS["wollastonite_w694"]
UWP2 = M.CARBONATION_KG_PER_T["wollastonite_w694"]  # 262.9403 kg CO2/t rock at eta = 1.0
REG_ORDER = [
    "Southwest China", "Central and South China", "East China",
    "Northeast China", "North China", "Northwest China",
]


def eta_from_ph(ph: np.ndarray, scheme: str) -> np.ndarray:
    """Return grid-level effective stoichiometry eta_eff [mol CO2 / mol Ca]."""
    if scheme == "Ref_Pathway2_pure":
        return np.ones_like(ph, dtype=float)
    if scheme == "Su2026_StrictP2_Central":
        # Strictly capped at eta <= 1.0 (pure soil carbonate boundary)
        return np.where(ph < 6.5, 0.80, np.where(ph <= 7.5, 0.90, 1.00))
    if scheme == "Su2026_StrictP2_Low":
        return np.where(ph < 6.5, 0.63, np.where(ph <= 7.5, 0.75, 1.00))
    if scheme == "Su2026_MixedIC_Central":
        # Mixed solid SIC + leachate DIC (Su et al. 2026 Kaifeng up to 1.30 -> central 1.15)
        return np.where(ph < 6.5, 0.80, np.where(ph <= 7.5, 0.95, 1.15))
    if scheme == "Su2026_NetAcid_StrictP2":
        # Acidic soil short-term delta_CO2 offset, capped at 1.00 for alkaline
        return np.where(ph < 5.5, 0.20,
                        np.where(ph < 6.5, 0.65,
                                 np.where(ph <= 7.5, 0.90, 1.00)))
    raise ValueError(f"Unknown scheme: {scheme}")


def step_shrinking_core_dynamic(
    vgrid: pd.DataFrame,
    rate_factor: float,
    p80_um: float,
    scheme: str,
    dph_mode: str = "none",
    years: int = 75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Annual step-by-step shrinking-core integration (years 1..75) with optional dynamic pH & eta coupling.

    Returns
    -------
    X_hist : shape (years+1, N_grids) cumulative dissolved fraction (year 0..years)
    gross_hist : shape (years+1, N_grids) cumulative gross CO2 uptake [kg CO2 / t rock]
    ph_hist : shape (years+1, N_grids) soil pH trajectory
    """
    n_g = len(vgrid)
    ph0 = vgrid["pH_alternative_HWSD_D1"].to_numpy(dtype=float)
    temp_k = vgrid["temperature_proxy_C_0_15"].to_numpy(dtype=float) + 273.15
    f_ht = vgrid["f_hydro_thermal_a15"].to_numpy(dtype=float)

    d0 = M.diameter_bins(p80_um)           # shape (128,)
    rf_geo = M.roughness_ratio(d0, MAT)    # shape (128,)
    d_rem = np.broadcast_to(d0[None, :], (n_g, len(d0))).copy()

    # Determine max pH increase at full dissolution X=1
    if dph_mode == "none":
        dph_max = np.zeros(n_g, dtype=float)
    elif dph_mode == "uniform_0p3":
        dph_max = np.full(n_g, 0.3)
    elif dph_mode == "uniform_0p5":
        dph_max = np.full(n_g, 0.5)
    elif dph_mode == "uniform_1p0":
        dph_max = np.full(n_g, 1.0)
    elif dph_mode == "buffered_realistic":
        # Acidic soils buffer less / rise more (+0.5), neutral (+0.3), alkaline (+0.1),
        # consistent with Meta field mean (+0.31) and Su et al. (2026) pH-dependent delta_pH
        dph_max = np.where(ph0 < 6.5, 0.5, np.where(ph0 <= 7.5, 0.3, 0.1))
    elif dph_mode == "buffered_strong":
        dph_max = np.where(ph0 < 6.5, 1.0, np.where(ph0 <= 7.5, 0.5, 0.1))
    else:
        raise ValueError(f"Unknown dph_mode: {dph_mode}")

    X_hist = np.zeros((years + 1, n_g), dtype=float)
    gross_hist = np.zeros((years + 1, n_g), dtype=float)
    ph_hist = np.zeros((years + 1, n_g), dtype=float)
    ph_hist[0] = ph0

    X_prev = np.zeros(n_g, dtype=float)
    gross_acc = np.zeros(n_g, dtype=float)

    for t in range(1, years + 1):
        ph_cur = np.clip(ph0 + dph_max * X_prev, 3.0, 10.5)
        r_bet = M.bet_rate(MAT.kinetics, ph_cur, temp_k) * rate_factor * f_ht
        r_geo = r_bet[:, None] * rf_geo[None, :]
        retreat_dt = 2.0 * r_geo * MAT.molar_volume * M.SEC_PER_YEAR  # 1 year retreat
        d_rem = np.maximum(0.0, d_rem - retreat_dt)
        X_cur = np.mean(1.0 - (d_rem / d0[None, :]) ** 3, axis=1)
        dX = np.maximum(0.0, X_cur - X_prev)
        # Incremental CO2 uptake using current pH(t) effective efficiency
        eta_cur = eta_from_ph(ph_cur, scheme)
        gross_acc = gross_acc + UWP2 * eta_cur * dX

        X_hist[t] = X_cur
        gross_hist[t] = gross_acc
        ph_hist[t] = np.clip(ph0 + dph_max * X_cur, 3.0, 10.5)
        X_prev = X_cur

    return X_hist, gross_hist, ph_hist


def run_task1_carbon_audit(vgrid: pd.DataFrame) -> pd.DataFrame:
    """Task 1: Mass-balance & stoichiometric boundary audit (Strict P2 vs Mixed IC)."""
    rf = A.FIELD_RATE_SCENARIOS["central"]
    r_c = M.effective_bet_rate(MAT.kinetics, vgrid, rate_factor=rf, use_moisture=True)
    x75 = M.dissolved_fraction(r_c, 75.0, MAT, 100.0)
    ef = vgrid["elec_ef_2022_kg_kwh"].to_numpy(dtype=float)
    dist = vgrid["wollastonite_haul_km"].to_numpy(dtype=float)
    emis100 = M.process_emissions_kg_t(100.0, MAT, ef, dist)["total"]
    ph = vgrid["pH_alternative_HWSD_D1"].to_numpy(dtype=float)
    area = vgrid["cropland_ha"].to_numpy(dtype=float)

    rows = []
    for scheme in ("Ref_Pathway2_pure", "Su2026_StrictP2_Central", "Su2026_StrictP2_Low",
                   "Su2026_MixedIC_Central", "Su2026_NetAcid_StrictP2"):
        eta = eta_from_ph(ph, scheme)
        gross_t_ha = UWP2 * eta * x75 / 1000.0 * M.APPLICATION_T_PER_HA
        emis_t_ha = emis100 / 1000.0 * M.APPLICATION_T_PER_HA
        net_t_ha = np.maximum(0.0, gross_t_ha - emis_t_ha)
        p2_ceiling_t_ha = UWP2 * 1.0 * x75 / 1000.0 * M.APPLICATION_T_PER_HA

        for reg in ["China (All)"] + REG_ORDER:
            m = np.ones(len(vgrid), dtype=bool) if reg == "China (All)" else (vgrid["region"].to_numpy() == reg)
            w = area[m]
            rows.append({
                "scheme": scheme,
                "boundary_type": "Mixed_SIC_plus_DIC" if "MixedIC" in scheme else "Strict_Pathway2_eta_le_1",
                "region": reg,
                "mean_dissolved_75yr_100um": float(np.average(x75[m], weights=w)),
                "mean_eta_eff": float(np.average(eta[m], weights=w)),
                "p2_theoretical_gross_ceiling_t_ha": float(np.average(p2_ceiling_t_ha[m], weights=w)),
                "model_gross_t_ha": float(np.average(gross_t_ha[m], weights=w)),
                "lca_emissions_kg_t_rock": float(np.average(emis100[m], weights=w)),
                "lca_emissions_t_ha": float(np.average(emis_t_ha[m], weights=w)),
                "model_net_t_ha": float(np.average(net_t_ha[m], weights=w)),
                "exceeds_strict_p2_ceiling": bool(np.average(gross_t_ha[m], weights=w) > np.average(p2_ceiling_t_ha[m], weights=w) + 1e-6),
                "total_net_mt_co2": float((net_t_ha[m] * w).sum() / 1e6),
            })
    df_a1 = pd.DataFrame(rows)
    df_a1.to_csv(_CP.OUTPUTS_DIR / "audit1_carbon_accounting_audit.csv", index=False, encoding="utf-8-sig")
    print("[Audit 1] Saved audit1_carbon_accounting_audit.csv")
    return df_a1


def run_task2_and_3_annual_and_m1m2m3(vgrid: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Task 2 (2025-2100 annual regional rank reversal) & Task 3 (M1 vs M2 vs M3 dynamic pH coupling)."""
    ef = vgrid["elec_ef_2022_kg_kwh"].to_numpy(dtype=float)
    dist = vgrid["wollastonite_haul_km"].to_numpy(dtype=float)
    emis100_t_ha = M.process_emissions_kg_t(100.0, MAT, ef, dist)["total"] / 1000.0 * M.APPLICATION_T_PER_HA
    area = vgrid["cropland_ha"].to_numpy(dtype=float)
    regions = vgrid["region"].to_numpy()

    # Scenarios to simulate annually (fixed 100 um to isolate climate-pH-efficiency dynamics cleanly)
    configs = [
        # (label, model_group, scheme, dph_mode, rate_tier)
        ("M1_RefP2_Central", "M1", "Ref_Pathway2_pure", "none", "central"),
        ("M2_StrictP2_Central", "M2", "Su2026_StrictP2_Central", "none", "central"),
        ("M2_StrictP2_Low", "M2", "Su2026_StrictP2_Low", "none", "central"),
        ("M2_MixedIC_Central", "M2", "Su2026_MixedIC_Central", "none", "central"),
        ("M2_NetAcid_StrictP2", "M2", "Su2026_NetAcid_StrictP2", "none", "central"),
        ("M2_StrictP2_ConsRate", "M2", "Su2026_StrictP2_Central", "none", "conservative"),
        ("M2_MixedIC_ConsRate", "M2", "Su2026_MixedIC_Central", "none", "conservative"),
        # M3: Dynamic pH(t) coupled to both dissolution rate AND eta_eff(pH(t))
        ("M3_StrictP2_BufReal", "M3", "Su2026_StrictP2_Central", "buffered_realistic", "central"),
        ("M3_StrictP2_BufStrong", "M3", "Su2026_StrictP2_Central", "buffered_strong", "central"),
        ("M3_MixedIC_BufReal", "M3", "Su2026_MixedIC_Central", "buffered_realistic", "central"),
        ("M3_NetAcid_BufReal", "M3", "Su2026_NetAcid_StrictP2", "buffered_realistic", "central"),
        ("M3_StrictP2_Unif0p5", "M3", "Su2026_StrictP2_Central", "uniform_0p5", "central"),
    ]

    annual_rows = []
    crossover_rows = []
    m123_summary_rows = []

    for label, mgrp, scheme, dph_mode, rtier in configs:
        rf = A.FIELD_RATE_SCENARIOS[rtier]
        X_h, gross_h, ph_h = step_shrinking_core_dynamic(vgrid, rf, 100.0, scheme, dph_mode, years=75)
        # Net cumulative CDR [t CO2 / ha] at each year t = 1..75 (process emissions paid at t=0)
        net_h = gross_h / 1000.0 * M.APPLICATION_T_PER_HA - emis100_t_ha[None, :]

        # Regional annual series
        reg_series = {}
        for reg in REG_ORDER:
            m = regions == reg
            w = area[m]
            reg_net = np.average(net_h[:, m], axis=1, weights=w)  # length 76 (2025..2100)
            reg_x = np.average(X_h[:, m], axis=1, weights=w)
            reg_ph = np.average(ph_h[:, m], axis=1, weights=w)
            reg_series[reg] = reg_net
            for t in range(1, 76):
                annual_rows.append({
                    "config": label, "model_group": mgrp, "scheme": scheme,
                    "dph_mode": dph_mode, "rate_tier": rtier,
                    "horizon_yr": t, "calendar_year": 2025 + t,
                    "region": reg,
                    "mean_dissolved_100um": float(reg_x[t]),
                    "mean_soil_ph": float(reg_ph[t]),
                    "mean_net_t_ha": float(reg_net[t]),
                })

            for t_snap in (5, 25, 75):
                m123_summary_rows.append({
                    "config": label, "model_group": mgrp, "scheme": scheme,
                    "dph_mode": dph_mode, "rate_tier": rtier,
                    "horizon_yr": t_snap, "calendar_year": 2025 + t_snap,
                    "region": reg,
                    "mean_dissolved_100um": float(reg_x[t_snap]),
                    "mean_soil_ph_start": float(reg_ph[0]),
                    "mean_soil_ph_end": float(reg_ph[t_snap]),
                    "mean_net_t_ha": float(reg_net[t_snap]),
                })

        # Detect exact crossover years (North China overtaking Southwest / Central&South / East)
        for north_reg in ("North China", "Northwest China"):
            for south_reg in ("Southwest China", "Central and South China", "East China"):
                diff = reg_series[north_reg][1:] - reg_series[south_reg][1:]  # t=1..75
                idx_pos = np.where(diff > 0)[0]
                if len(idx_pos) > 0:
                    first_t = int(idx_pos[0] + 1)
                    cross_yr = 2025 + first_t
                else:
                    first_t, cross_yr = np.nan, np.nan
                crossover_rows.append({
                    "config": label, "model_group": mgrp, "scheme": scheme,
                    "dph_mode": dph_mode, "rate_tier": rtier,
                    "northern_region": north_reg, "southern_region": south_reg,
                    "crossover_horizon_yr": first_t,
                    "crossover_calendar_year": cross_yr,
                    "gap_2030_t_ha": float(reg_series[north_reg][5] - reg_series[south_reg][5]),
                    "gap_2050_t_ha": float(reg_series[north_reg][25] - reg_series[south_reg][25]),
                    "gap_2100_t_ha": float(reg_series[north_reg][75] - reg_series[south_reg][75]),
                })

    df_ann = pd.DataFrame(annual_rows)
    df_cross = pd.DataFrame(crossover_rows)
    df_m123 = pd.DataFrame(m123_summary_rows)

    df_ann.to_csv(_CP.OUTPUTS_DIR / "annual_regional_curves_m2_m3.csv", index=False, encoding="utf-8-sig")
    df_cross.to_csv(_CP.OUTPUTS_DIR / "audit2_crossover_years.csv", index=False, encoding="utf-8-sig")
    df_m123.to_csv(_CP.OUTPUTS_DIR / "m1_m2_m3_regional_comparison.csv", index=False, encoding="utf-8-sig")
    print("[Audit 2 & 3] Saved annual_regional_curves_m2_m3.csv, audit2_crossover_years.csv, m1_m2_m3_regional_comparison.csv")
    return df_ann, df_cross, df_m123


def run_task4_incremental_grinding(vgrid: pd.DataFrame) -> pd.DataFrame:
    """Task 4: Incremental CDR, energy, LCA emissions, and marginal cost of particle-size optimization vs 100 um."""
    area = vgrid["cropland_ha"].to_numpy(dtype=float)
    regions = vgrid["region"].to_numpy()
    p80_arr = np.array(I13.P80_20, dtype=float)
    j100 = I13.P80_20.index(100)

    # Total process energy per tonne rock (mining + crushing + grinding + transport + application)
    # Note: mining, transport, application kWh/t are independent of P80, so delta_energy = delta_grinding_kwh_t!
    grind_kwh_vec = np.array([M.CRUSHING_KWH_T + M.grinding_energy_kwh_t(float(p), MAT.work_index) for p in I13.P80_20])

    rows = []
    for rtier in ("central", "conservative"):
        rf = A.FIELD_RATE_SCENARIOS[rtier]
        for sc_name in ("S1_original_100", "S2_uniform_dry", "S3_uniform_wet"):
            mode, val = I13.APP_COST_SCENARIOS[sc_name]
            for yr in (5, 25, 75):
                # Evaluate under Pathway 2 (uniform eta=1.0)
                res = I13.compute_grid_metrics(vgrid, I13.P80_20, float(yr), 2, rf, mode, val)
                # Restrict candidate pool to <=100 um to specifically evaluate "fine grinding compensation" vs 100 um
                # AND also run unrestricted 20-size pool
                for pool_label, allowed in (("fine_comp_le100um", [i for i, p in enumerate(I13.P80_20) if p <= 100]),
                                            ("all_20_sizes", list(range(len(I13.P80_20))))):
                    idx = np.array(allowed)
                    c_sub = np.where(np.isfinite(res["cost_t_co2"][:, idx]), res["cost_t_co2"][:, idx], np.inf)
                    best_local = np.argmin(c_sub, axis=1)
                    best_cost = c_sub[np.arange(len(vgrid)), best_local]
                    valid_opt = np.isfinite(best_cost)  # grids with positive NCDR in at least one candidate size
                    best_j = idx[best_local]
                    g_idx = np.arange(len(vgrid))

                    # Baseline 100 um vs Optimal P80 per grid (evaluated strictly on valid_opt grids; no zero-clipping)
                    ncdr_100 = res["net_t_ha"][:, j100]                                  # t CO2 / ha (unclipped)
                    ncdr_opt = np.where(valid_opt, res["net_t_ha"][g_idx, best_j], np.nan)
                    cost_100 = res["cost_total"][:, j100] * M.APPLICATION_T_PER_HA       # USD / ha
                    cost_opt = np.where(valid_opt, res["cost_total"][g_idx, best_j] * M.APPLICATION_T_PER_HA, np.nan)
                    emis_100 = res["emis_total"][:, j100]                                # kg CO2e / t rock
                    emis_opt = np.where(valid_opt, res["emis_total"][g_idx, best_j], np.nan)
                    ener_100 = np.full(len(vgrid), grind_kwh_vec[j100])                  # kWh / t rock
                    ener_opt = np.where(valid_opt, grind_kwh_vec[best_j], np.nan)
                    opt_p80 = np.where(valid_opt, p80_arr[best_j], np.nan)

                    for reg in ["China (All)"] + REG_ORDER:
                        m_all = np.ones(len(vgrid), dtype=bool) if reg == "China (All)" else (regions == reg)
                        m = m_all & valid_opt
                        tot_all_a = area[m_all].sum()
                        w = area[m]
                        tot_pos_a = w.sum()
                        if tot_pos_a <= 0:
                            continue

                        d_ncdr_ha = ncdr_opt[m] - ncdr_100[m]
                        d_cost_ha = cost_opt[m] - cost_100[m]
                        d_ener_t = ener_opt[m] - ener_100[m]
                        d_emis_t = emis_opt[m] - emis_100[m]

                        tot_d_ncdr_t = float((d_ncdr_ha * w).sum())       # t CO2
                        tot_d_cost_usd = float((d_cost_ha * w).sum())     # USD
                        tot_d_ener_kwh = float((d_ener_t * M.APPLICATION_T_PER_HA * w).sum())
                        tot_d_emis_kg = float((d_emis_t * M.APPLICATION_T_PER_HA * w).sum())

                        incr_cost = tot_d_cost_usd / tot_d_ncdr_t if abs(tot_d_ncdr_t) > 1e3 else np.nan
                        incr_ener = tot_d_ener_kwh / tot_d_ncdr_t if abs(tot_d_ncdr_t) > 1e3 else np.nan
                        incr_emis = tot_d_emis_kg / tot_d_ncdr_t if abs(tot_d_ncdr_t) > 1e3 else np.nan
                        # Denominator explicitly defined as positive-NCDR cropland area (valid_opt)
                        finer_area = float(w[opt_p80[m] < 100].sum())
                        share_finer_pos = finer_area / tot_pos_a
                        share_finer_all = finer_area / tot_all_a
                        share_gt100_pos = float(w[opt_p80[m] > 100].sum() / tot_pos_a)

                        rows.append({
                            "rate_tier": rtier, "app_scenario": sc_name,
                            "pool": pool_label, "horizon_yr": yr, "calendar_year": 2025 + yr,
                            "region": reg,
                            "positive_grids": int(m.sum()),
                            "total_grids": int(m_all.sum()),
                            "positive_area_share": float(tot_pos_a / tot_all_a),
                            "share_grids_finer_than_100um": share_finer_pos,
                            "share_finer_of_all_cropland": share_finer_all,
                            "share_gt_100um_pos": share_gt100_pos,
                            "mean_opt_p80_um": float(np.average(opt_p80[m], weights=w)),
                            "ncdr_100um_t_ha": float(np.average(ncdr_100[m], weights=w)),
                            "ncdr_opt_t_ha": float(np.average(ncdr_opt[m], weights=w)),
                            "extra_ncdr_t_ha": float(np.average(d_ncdr_ha, weights=w)),
                            "extra_ncdr_mt_co2": tot_d_ncdr_t / 1e6,
                            "extra_energy_kwh_t_rock": float(np.average(d_ener_t, weights=w)),
                            "extra_lca_emis_kg_t_rock": float(np.average(d_emis_t, weights=w)),
                            "extra_cost_usd_ha": float(np.average(d_cost_ha, weights=w)),
                            "incremental_cost_usd_per_t_extra_co2": incr_cost,
                            "incremental_energy_kwh_per_t_extra_co2": incr_ener,
                            "incremental_emis_kg_per_t_extra_co2": incr_emis,
                        })

    df_t4 = pd.DataFrame(rows)
    df_t4.to_csv(_CP.OUTPUTS_DIR / "incremental_grinding_cost_regional.csv", index=False, encoding="utf-8-sig")
    print("[Audit 4] Saved incremental_grinding_cost_regional.csv")
    return df_t4


def make_figures(df_ann: pd.DataFrame, df_cross: pd.DataFrame, df_m123: pd.DataFrame, df_t4: pd.DataFrame) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    # --- Figure 6: Annual 2025-2100 Regional Rank Reversal & M1/M2/M3 Comparison ---
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))
    reg_cols = {
        "Southwest China": "#059669",
        "Central and South China": "#10b981",
        "East China": "#0284c7",
        "Northeast China": "#6366f1",
        "North China": "#dc2626",
        "Northwest China": "#d97706",
    }

    # Panel a: Annual curves under Strict Pathway 2 (M2_StrictP2_Central)
    ax = axes[0]
    sub = df_ann[df_ann["config"] == "M2_StrictP2_Central"]
    for reg in REG_ORDER:
        d = sub[sub["region"] == reg]
        lw = 2.0 if reg in ("North China", "Southwest China") else 1.2
        ls = "-" if reg in ("North China", "Northwest China") else "--"
        ax.plot(d["calendar_year"], d["mean_net_t_ha"], color=reg_cols[reg], lw=lw, ls=ls,
                label=reg.replace(" China", "").replace("Central and South", "C&S"))
    # Annotate crossover North > Southwest
    cr = df_cross[(df_cross["config"] == "M2_StrictP2_Central") &
                  (df_cross["northern_region"] == "North China") &
                  (df_cross["southern_region"] == "Southwest China")].iloc[0]
    if np.isfinite(cr["crossover_calendar_year"]):
        cy = int(cr["crossover_calendar_year"])
        yv = sub[(sub["region"] == "North China") & (sub["calendar_year"] == cy)]["mean_net_t_ha"].iloc[0]
        ax.axvline(cy, color="#dc2626", ls=":", lw=1.0, alpha=0.7)
        ax.scatter([cy], [yv], color="#dc2626", s=45, zorder=5)
        ax.annotate(f"North > SW\n({cy})", (cy, yv), xytext=(6, -24), textcoords="offset points",
                    fontsize=7.2, color="#dc2626", fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Cumulative net CDR density (t CO$_2$ ha$^{-1}$, 100 µm)")
    ax.set_title("a | Annual curves: Strict Pathway 2 (η ≤ 1.0)")
    ax.legend(frameon=False, loc="lower right", ncol=2, fontsize=6.6)
    ax.grid(alpha=0.25, ls=":")

    # Panel b: Annual curves under M3 Dynamic pH coupling (M3_StrictP2_BufReal)
    ax = axes[1]
    sub3 = df_ann[df_ann["config"] == "M3_StrictP2_BufReal"]
    for reg in REG_ORDER:
        d = sub3[sub3["region"] == reg]
        lw = 2.0 if reg in ("North China", "Southwest China") else 1.2
        ls = "-" if reg in ("North China", "Northwest China") else "--"
        ax.plot(d["calendar_year"], d["mean_net_t_ha"], color=reg_cols[reg], lw=lw, ls=ls,
                label=reg.replace(" China", "").replace("Central and South", "C&S"))
    cr3 = df_cross[(df_cross["config"] == "M3_StrictP2_BufReal") &
                   (df_cross["northern_region"] == "North China") &
                   (df_cross["southern_region"] == "Southwest China")].iloc[0]
    if np.isfinite(cr3["crossover_calendar_year"]):
        cy3 = int(cr3["crossover_calendar_year"])
        yv3 = sub3[(sub3["region"] == "North China") & (sub3["calendar_year"] == cy3)]["mean_net_t_ha"].iloc[0]
        ax.axvline(cy3, color="#dc2626", ls=":", lw=1.0, alpha=0.7)
        ax.scatter([cy3], [yv3], color="#dc2626", s=45, zorder=5)
        ax.annotate(f"North > SW\n({cy3})", (cy3, yv3), xytext=(6, -24), textcoords="offset points",
                    fontsize=7.2, color="#dc2626", fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Cumulative net CDR density (t CO$_2$ ha$^{-1}$, 100 µm)")
    ax.set_title("b | Dynamic M3: pH(t) coupled to rate & η(t)")
    ax.grid(alpha=0.25, ls=":")

    # Panel c: North China minus Southwest China gap at 2100 across M1/M2/M3
    ax = axes[2]
    show_cfgs = [
        ("M1_RefP2_Central", "M1: Pure P2 (no η adj)"),
        ("M2_StrictP2_Central", "M2: Strict P2 (Central)"),
        ("M3_StrictP2_BufReal", "M3: Dynamic pH (+0.5/+0.3/+0.1)"),
        ("M3_StrictP2_BufStrong", "M3: Dynamic pH (+1.0/+0.5/+0.1)"),
        ("M2_StrictP2_Low", "M2: Strict P2 (Low η)"),
        ("M2_MixedIC_Central", "M2: Mixed SIC+DIC"),
        ("M2_NetAcid_StrictP2", "M2: Net+Acid ΔCO$_2$"),
        ("M3_NetAcid_BufReal", "M3: Net+Acid + Dyn pH"),
    ]
    sub_c = df_cross[(df_cross["northern_region"] == "North China") &
                     (df_cross["southern_region"] == "Southwest China")].set_index("config")
    ys = np.arange(len(show_cfgs))
    gaps = [sub_c.loc[k, "gap_2100_t_ha"] for k, _ in show_cfgs]
    cols_b = ["#dc2626" if g > 0 else "#2563eb" for g in gaps]
    ax.barh(ys, gaps, color=cols_b, alpha=0.85, height=0.62)
    ax.axvline(0, color="k", lw=0.9)
    for y_i, (k, _) in enumerate(show_cfgs):
        g = sub_c.loc[k, "gap_2100_t_ha"]
        cy = sub_c.loc[k, "crossover_calendar_year"]
        txt = f"{g:+.2f} ({int(cy)})" if np.isfinite(cy) else f"{g:+.2f} (no flip)"
        ax.text(g + (0.04 if g >= 0 else -0.04), y_i, txt, va="center",
                ha="left" if g >= 0 else "right", fontsize=6.8)
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in show_cfgs], fontsize=7.0)
    ax.invert_yaxis()
    ax.set_xlabel("2100 gap: North − Southwest (t CO$_2$ ha$^{-1}$)")
    ax.set_title("c | Rank-reversal robustness & crossover year")
    ax.set_xlim(-0.8, 2.3)
    ax.grid(axis="x", alpha=0.25, ls=":")

    fig.tight_layout()
    fig.savefig(OUT_FIGS / "Fig1128_6_Annual_RankReversal_M1_M2_M3.pdf", bbox_inches="tight")
    fig.savefig(OUT_FIGS / "Fig1128_6_Annual_RankReversal_M1_M2_M3.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig1128_6_Annual_RankReversal_M1_M2_M3.pdf / .png")

    # --- Figure 7: Incremental grinding compensation cost & energy (2030 & 2050, S1 vs S2) ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    d4 = df_t4[(df_t4["rate_tier"] == "central") & (df_t4["pool"] == "fine_comp_le100um") &
               (df_t4["region"] != "China (All)")]
    short = [r.replace(" China", "").replace("Central and South", "C&S") for r in REG_ORDER]
    x = np.arange(len(REG_ORDER))
    w = 0.35

    # Panel a: Extra CDR gained by fine grinding at 2030 (5 yr) S1 vs S2
    ax = axes[0]
    for k, (sc, col, lab) in enumerate((("S1_original_100", "#111827", "S1: Original (<100 µm wet)"),
                                        ("S2_uniform_dry", "#059669", "S2: Uniform dry"))):
        sub4 = d4[(d4["app_scenario"] == sc) & (d4["horizon_yr"] == 5)].set_index("region").reindex(REG_ORDER)
        ax.bar(x + (k - 0.5) * w, sub4["extra_ncdr_t_ha"], width=w, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.set_ylabel("Extra CDR vs 100 µm (t CO$_2$ ha$^{-1}$)")
    ax.set_title("a | 2030 (5 yr) extra CDR from fine grinding")
    ax.legend(frameon=False, loc="upper left", fontsize=7.0)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel b: Incremental cost (USD per t extra CO2) at 2030 (5 yr) S1 vs S2
    ax = axes[1]
    for k, (sc, col, lab) in enumerate((("S1_original_100", "#111827", "S1: Original (<100 µm wet)"),
                                        ("S2_uniform_dry", "#059669", "S2: Uniform dry"))):
        sub4 = d4[(d4["app_scenario"] == sc) & (d4["horizon_yr"] == 5)].set_index("region").reindex(REG_ORDER)
        ax.bar(x + (k - 0.5) * w, sub4["incremental_cost_usd_per_t_extra_co2"], width=w, color=col, label=lab)
    ax.axhline(107, color="#2563eb", ls="--", lw=1.0, label="Baseline 75-yr cost ($107/t)")
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.set_ylabel("Incremental cost (USD t$^{-1}$ extra CO$_2$)")
    ax.set_title("b | 2030 marginal cost of fine-grinding speed-up")
    ax.legend(frameon=False, loc="upper right", fontsize=6.8)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel c: Extra grinding energy (kWh/t rock) at 2030 vs 2050 (S1)
    ax = axes[2]
    for k, (yr, col, lab) in enumerate(((5, "#dc2626", "2030 (5 yr, S1)"),
                                        (25, "#d97706", "2050 (25 yr, S1)"))):
        sub4 = d4[(d4["app_scenario"] == "S1_original_100") & (d4["horizon_yr"] == yr)].set_index("region").reindex(REG_ORDER)
        ax.bar(x + (k - 0.5) * w, sub4["extra_energy_kwh_t_rock"], width=w, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.set_ylabel("Extra grinding energy (kWh t$^{-1}$ rock)")
    ax.set_title("c | Extra grinding energy penalty (S1)")
    ax.legend(frameon=False, loc="upper left", fontsize=7.0)
    ax.grid(axis="y", alpha=0.25, ls=":")

    fig.tight_layout()
    fig.savefig(OUT_FIGS / "Fig1128_7_Incremental_Grinding_Cost.pdf", bbox_inches="tight")
    fig.savefig(OUT_FIGS / "Fig1128_7_Incremental_Grinding_Cost.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig1128_7_Incremental_Grinding_Cost.pdf / .png")


def main() -> None:
    vgrid = I13.load_viable_grid()
    df_a1 = run_task1_carbon_audit(vgrid)
    df_ann, df_cross, df_m123 = run_task2_and_3_annual_and_m1m2m3(vgrid)
    df_t4 = run_task4_incremental_grinding(vgrid)
    make_figures(df_ann, df_cross, df_m123, df_t4)

    print("\n=== TASK 1: CARBON ACCOUNTING AUDIT (North China & China All) ===")
    print(df_a1[df_a1["region"].isin(["China (All)", "North China", "Southwest China"])][
        ["scheme", "region", "mean_eta_eff", "p2_theoretical_gross_ceiling_t_ha",
         "model_gross_t_ha", "lca_emissions_t_ha", "model_net_t_ha", "exceeds_strict_p2_ceiling"]
    ].to_string(index=False))

    print("\n=== TASK 2 & 3: NORTH CHINA vs SOUTHWEST CHINA CROSSOVER YEARS ===")
    print(df_cross[(df_cross["northern_region"] == "North China") &
                   (df_cross["southern_region"] == "Southwest China")][
        ["config", "crossover_horizon_yr", "crossover_calendar_year", "gap_2030_t_ha", "gap_2050_t_ha", "gap_2100_t_ha"]
    ].to_string(index=False))

    print("\n=== TASK 4: INCREMENTAL GRINDING COMPENSATION (2030 / 5 yr, Central, <=100 um pool) ===")
    print(df_t4[(df_t4["rate_tier"] == "central") & (df_t4["pool"] == "fine_comp_le100um") &
                (df_t4["horizon_yr"] == 5) & (df_t4["app_scenario"].isin(["S1_original_100", "S2_uniform_dry"]))][
        ["app_scenario", "region", "share_grids_finer_than_100um", "extra_ncdr_t_ha",
         "extra_energy_kwh_t_rock", "extra_lca_emis_kg_t_rock", "incremental_cost_usd_per_t_extra_co2"]
    ].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
