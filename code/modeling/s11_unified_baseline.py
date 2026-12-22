"""Stage 2 lightweight revision calculations (2026-12-14) for supervisor comments.

Computes without re-running heavy underlying spatial pipelines:
  1. Unified integrated baseline (M-#5):
     C4 Central alkalinity budget + C6 composite hydrology + LCA + raw ore (130 CNY/t = $19.36/t)
     + GRI MRV (+$14.43/t CO2) + 40.29 Mt MNR ore reserve cap (D3 min-cost), plus matched contrasts.
  2. Analytical & numerical critical-condition analysis for regional rank reversal (M-#17, M-#20):
     Critical efficiency ratio (eta_SW / eta_NC)_crit(t) across t = 1..75 yr, 3 weathering rates
     (P10, central, P75), and 2 hydrologic regimes (rainfed vs C6 composite); also NW vs SW under C6.
  3. Sensitivity checks:
     (a) C4 alkalinity-loss cap sensitivity: 75%, 85% (baseline), 95%, 100% (uncapped) (SI-#20)
     (b) Fig. 6a dominant-constraint threshold sensitivity: (20%/250km), (25%/300km), (30%/350km) (M-#39)
     (c) C6 paddy percolation rate sensitivity: 1.0, 2.5, 5.0 mm/d on PHREEQC M0 zones (SI-#25)
     (d) Fig. 3a paddy/irrigation visualization threshold comparison (M-#31)

Outputs saved under: data/revision_20261214/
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
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent
ROOT = _CP.ROOT
DATA = _CP.DATA_DIR
OUT = _CP.REV_DATA_DIR
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))

import assumptions as A  # noqa: E402
import erw_model as M  # noqa: E402

MAT = M.MATERIALS["wollastonite_w694"]
UWP2 = M.CARBONATION_KG_PER_T["wollastonite_w694"]  # 262.9403 kg CO2/t rock
DOSE = M.APPLICATION_T_PER_HA                        # 20 t/ha
MNR_RES_MT = 40.2874
ORE_PRICE_USD = 130.0 / A.CNY_PER_USD                # 19.3631 USD/t
GRI_MRV = A.MRV_COST["GRI"]                          # 14.43 USD/t CO2

REG_ORDER = [
    "Southwest China",
    "Central and South China",
    "East China",
    "Northeast China",
    "North China",
    "Northwest China",
]
REG_SHORT = {
    "Southwest China": "SW",
    "Central and South China": "SC",
    "East China": "EC",
    "Northeast China": "NE",
    "North China": "NC",
    "Northwest China": "NW",
}


def allocate_d3(df: pd.DataFrame, net_kg_t: np.ndarray, cost_usd_t_co2: np.ndarray,
                cost_usd_t_rock: np.ndarray, budget_mt: float = MNR_RES_MT) -> dict:
    """Exact partial-boundary D3 (min $/t CO2) reserve allocation."""
    valid = (net_kg_t > 0) & np.isfinite(cost_usd_t_co2)
    idx = np.where(valid)[0]
    order = idx[np.argsort(cost_usd_t_co2[idx], kind="mergesort")]

    area = df["cropland_ha"].to_numpy(float)
    reg = df["region"].to_numpy()
    rock_cap_grid_mt = area * DOSE / 1e6

    rem = budget_mt
    alloc_mt = np.zeros(len(df), dtype=float)
    for i in order:
        if rem <= 1e-12:
            break
        take = min(rem, rock_cap_grid_mt[i])
        alloc_mt[i] = take
        rem -= take

    m_alloc = alloc_mt > 0.0
    tot_rock_mt = float(alloc_mt[m_alloc].sum())
    tot_net_mt = float((alloc_mt[m_alloc] * net_kg_t[m_alloc] / 1000.0).sum())
    tot_cost_with_mrv_musd = float(((alloc_mt[m_alloc] * net_kg_t[m_alloc] / 1000.0) * cost_usd_t_co2[m_alloc]).sum())
    w_cost = tot_cost_with_mrv_musd / tot_net_mt if tot_net_mt > 0 else np.nan

    reg_shares = {}
    for r in REG_ORDER:
        m = reg == r
        reg_shares[REG_SHORT[r]] = float(alloc_mt[m].sum() / max(tot_rock_mt, 1e-12) * 100.0)

    return {
        "rock_mt": tot_rock_mt,
        "net_cdr_mt": tot_net_mt,
        "weighted_cost_usd_t": w_cost,
        "ne_nc_pct": reg_shares["NE"] + reg_shares["NC"],
        **{f"share_{k}_pct": v for k, v in reg_shares.items()},
    }


def allocate_annual_cohorts_d3(df: pd.DataFrame, r_eff: np.ndarray, eta: np.ndarray,
                               emis_kg_t: np.ndarray, cost_rock_usd_t: np.ndarray,
                               mrv_usd_t: float, annual_mt: float = 0.60,
                               target_year: int = 2050, start_year: int = 2025,
                               budget_mt: float = MNR_RES_MT) -> dict:
    """Rank grids by 75-yr D3 cost, then deploy annual cohorts of 0.60 Mt/yr from 2025 to target_year."""
    x75 = M.dissolved_fraction(r_eff, 75.0, MAT, 100.0)
    net75 = UWP2 * eta * x75 - emis_kg_t
    c75 = np.where(net75 > 0, cost_rock_usd_t / (net75 / 1000.0) + mrv_usd_t, np.inf)
    valid = (net75 > 0) & np.isfinite(c75)
    order = np.where(valid)[0]
    order = order[np.argsort(c75[order], kind="mergesort")]

    area = df["cropland_ha"].to_numpy(float)
    grid_rem_mt = area * DOSE / 1e6
    n_years = target_year - start_year  # 25 annual cohorts: 2025..2049 -> evaluated in 2050 (ages 25..1 yr)
    # Match deploy_D1_D2_D3_annual_cohorts convention: let's check both 25 cohorts (2025..2049) & 26 cohorts (2025..2050)
    # In deploy script, cohorts applied in years y = 2025..target_year-1 have age (target_year - y) >= 1 yr
    tot_deployed = 0.0
    cum_net_mt = 0.0
    ptr = 0
    for y in range(start_year, target_year):
        age = float(target_year - y)
        cap_this_yr = min(annual_mt, max(0.0, budget_mt - tot_deployed))
        if cap_this_yr <= 1e-12:
            break
        x_age = M.dissolved_fraction(r_eff, age, MAT, 100.0)
        net_age = UWP2 * eta * x_age - emis_kg_t
        need = cap_this_yr
        while need > 1e-12 and ptr < len(order):
            i = order[ptr]
            avail = grid_rem_mt[i]
            if avail <= 1e-12:
                ptr += 1
                continue
            take = min(need, avail)
            grid_rem_mt[i] -= take
            need -= take
            tot_deployed += take
            cum_net_mt += take * net_age[i] / 1000.0
            if grid_rem_mt[i] <= 1e-12:
                ptr += 1
    return {"deployed_mt": tot_deployed, "cum_net_cdr_mt": cum_net_mt}


def task1_unified_integrated_baseline(df: pd.DataFrame) -> None:
    print("\n" + "=" * 80)
    print("TASK 1: UNIFIED INTEGRATED BASELINE (C4 + C6 + LCA + ORE 130 CNY + GRI MRV + 40.29 Mt)")
    print("=" * 80)

    rf = A.FIELD_RATE_SCENARIOS["central"]
    ph = df["pH_alternative_HWSD_D1"].to_numpy(float)
    t_k = df["temperature_proxy_C_0_15"].to_numpy(float) + 273.15
    r_ann = M.bet_rate(MAT.kinetics, ph, t_k)
    r_rf = r_ann * rf * df["f_hydro_thermal_a15"].to_numpy(float)
    r_c6 = r_ann * rf * df["f_ht_c6_composite"].to_numpy(float)

    area = df["cropland_ha"].to_numpy(float)
    ef = df["elec_ef_2022_kg_kwh"].to_numpy(float)
    elec = df["electricity_price_usd_mwh"].to_numpy(float)
    diesel = df["diesel_usd_l"].to_numpy(float)
    dist = df["wollastonite_haul_km"].to_numpy(float)

    emis100 = M.process_emissions_kg_t(100.0, MAT, ef, dist)["total"]
    cost_agg = M.process_cost_usd_t(100.0, MAT, elec, A.ROCK_PRICE_USD_T, diesel, dist)["total"]
    cost_ore = M.process_cost_usd_t(100.0, MAT, elec, ORE_PRICE_USD, diesel, dist)["total"]

    eta_ideal = np.ones(len(df))
    eta_sp2 = np.where(ph < 6.5, 0.80, np.where(ph <= 7.5, 0.90, 1.00))
    eta_c4 = df["eta_c4_central"].to_numpy(float)

    # IMPORTANT: under C6, NW 75-yr dissolution increases from 77.5% to 99.5%, so re-evaluate C4 eta with C6 released alk!
    alk_max = (DOSE * 1e6 * MAT.phase_fraction / MAT.molar_mass) * 2.0 / 1000.0  # 238.9807 kmol_c/ha
    x75_c6 = M.dissolved_fraction(r_c6, 75.0, MAT, 100.0)
    x25_c6 = M.dissolved_fraction(r_c6, 25.0, MAT, 100.0)
    x5_c6 = M.dissolved_fraction(r_c6, 5.0, MAT, 100.0)
    x75_rf = M.dissolved_fraction(r_rf, 75.0, MAT, 100.0)
    x25_rf = M.dissolved_fraction(r_rf, 25.0, MAT, 100.0)

    # Recompute C4 central sinks with C6 75-yr alk_rel (exact same formula as compute_fig2_c4_budget.py)
    alk_rel_c6 = alk_max * x75_c6
    s_exch = df["exch_acid_pool_kmolc_ha"].to_numpy(float) * 0.50 * np.where(ph > 7.5, 0.0, 1.0)
    s_nfer = df["nfer_acid_kmolc_ha_yr"].to_numpy(float) * 5.0 * df["non_calcareous_factor"].to_numpy(float)
    s_crop = df["crop_ca_kmolc_ha_yr"].to_numpy(float) * 5.0
    tot_sink = s_exch + s_nfer + s_crop
    denom_c6 = np.maximum(alk_rel_c6, 1e-6)
    scale_c6 = np.where(tot_sink > 0.85 * denom_c6, (0.85 * denom_c6) / np.maximum(tot_sink, 1e-6), 1.0)
    eta_c4_c6 = np.clip((denom_c6 - tot_sink * scale_c6) / denom_c6, 0.15, 1.00)

    # Build comparison table of matched & unified scenarios
    configs = [
        ("Rainfed + Ideal P2 (agg $7.5, no MRV)", r_rf, eta_ideal, cost_agg, 0.0),
        ("Rainfed + Strict P2 (agg $7.5, no MRV)", r_rf, eta_sp2, cost_agg, 0.0),
        ("Rainfed + C4 Central (agg $7.5, no MRV)", r_rf, eta_c4, cost_agg, 0.0),
        ("C6 Composite + C4 Central (agg $7.5, no MRV)", r_c6, eta_c4_c6, cost_agg, 0.0),
        ("Rainfed + Strict P2 (ore $19.4 + GRI MRV)", r_rf, eta_sp2, cost_ore, GRI_MRV),
        ("Rainfed + C4 Central (ore $19.4 + GRI MRV)", r_rf, eta_c4, cost_ore, GRI_MRV),
        ("UNIFIED MAIN: C6 + C4 Central + Ore $19.4 + GRI MRV", r_c6, eta_c4_c6, cost_ore, GRI_MRV),
    ]

    summary_rows = []
    for name, r_use, eta_use, c_rock, mrv in configs:
        x25 = M.dissolved_fraction(r_use, 25.0, MAT, 100.0)
        x75 = M.dissolved_fraction(r_use, 75.0, MAT, 100.0)
        net25_kg_t = UWP2 * eta_use * x25 - emis100
        net75_kg_t = UWP2 * eta_use * x75 - emis100
        net25_t_ha = np.maximum(0.0, net25_kg_t * DOSE / 1000.0)
        net75_t_ha = np.maximum(0.0, net75_kg_t * DOSE / 1000.0)

        c25 = np.where(net25_kg_t > 0, c_rock / (net25_kg_t / 1000.0) + mrv, np.inf)
        c75 = np.where(net75_kg_t > 0, c_rock / (net75_kg_t / 1000.0) + mrv, np.inf)

        nat25_gt = float((net25_t_ha * area).sum() / 1e9)
        nat75_gt = float((net75_t_ha * area).sum() / 1e9)
        pos75 = net75_kg_t > 0
        w_cost75 = float(np.average(c75[pos75], weights=(net75_t_ha[pos75] * area[pos75])))
        pos25 = net25_kg_t > 0
        w_cost25 = float(np.average(c25[pos25], weights=(net25_t_ha[pos25] * area[pos25])))
        econ200_75_gt = float((net75_t_ha[c75 <= 200.0] * area[c75 <= 200.0]).sum() / 1e9)
        econ250_75_gt = float((net75_t_ha[c75 <= 250.0] * area[c75 <= 250.0]).sum() / 1e9)

        d3_2050 = allocate_d3(df, net25_kg_t, c25, c_rock)
        d3_2100 = allocate_d3(df, net75_kg_t, c75, c_rock)
        coh_2050 = allocate_annual_cohorts_d3(df, r_use, eta_use, emis100, c_rock, mrv, 0.60, 2050)

        summary_rows.append({
            "scenario": name,
            "nat_25yr_Gt": nat25_gt,
            "nat_75yr_Gt": nat75_gt,
            "w_cost_25yr_usd_t": w_cost25,
            "w_cost_75yr_usd_t": w_cost75,
            "econ_le200_75yr_Gt": econ200_75_gt,
            "econ_le250_75yr_Gt": econ250_75_gt,
            "res40_2050_Mt": d3_2050["net_cdr_mt"],
            "res40_2050_cost": d3_2050["weighted_cost_usd_t"],
            "res40_2050_NE_NC_pct": d3_2050["ne_nc_pct"],
            "res40_2050_SW_pct": d3_2050["share_SW_pct"],
            "res40_2050_SC_pct": d3_2050["share_SC_pct"],
            "res40_2050_NW_pct": d3_2050["share_NW_pct"],
            "res40_2100_Mt": d3_2100["net_cdr_mt"],
            "res40_2100_cost": d3_2100["weighted_cost_usd_t"],
            "res40_2100_NE_NC_pct": d3_2100["ne_nc_pct"],
            "coh060_2050_Mt": coh_2050["cum_net_cdr_mt"],
        })

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(OUT / "unified_baseline_summary.csv", index=False)
    print(sum_df[["scenario", "nat_75yr_Gt", "w_cost_75yr_usd_t", "econ_le200_75yr_Gt",
                  "res40_2050_Mt", "res40_2050_cost", "res40_2050_NE_NC_pct",
                  "res40_2100_Mt", "res40_2100_cost", "coh060_2050_Mt"]].round(3).to_string(index=False))

    # Regional intensity comparison: Rainfed C4 vs Unified C6+C4 at 25 yr and 75 yr
    net75_rf_c4 = np.maximum(0.0, (UWP2 * eta_c4 * x75_rf - emis100) * DOSE / 1000.0)
    net75_c6_c4 = np.maximum(0.0, (UWP2 * eta_c4_c6 * x75_c6 - emis100) * DOSE / 1000.0)
    net25_rf_c4 = np.maximum(0.0, (UWP2 * eta_c4 * x25_rf - emis100) * DOSE / 1000.0)
    net25_c6_c4 = np.maximum(0.0, (UWP2 * eta_c4_c6 * x25_c6 - emis100) * DOSE / 1000.0)
    c75_uni = np.where(net75_c6_c4 > 0, (cost_ore * DOSE) / np.where(net75_c6_c4 > 0, net75_c6_c4, 1.0) + GRI_MRV, np.inf)

    reg_rows = []
    for r in REG_ORDER:
        m = (df["region"] == r).to_numpy()
        w = area[m]
        pos = net75_c6_c4[m] > 0
        reg_rows.append({
            "region": r,
            "reg_short": REG_SHORT[r],
            "diss_75yr_rf_pct": float(np.average(x75_rf[m], weights=w) * 100.0),
            "diss_75yr_c6_pct": float(np.average(x75_c6[m], weights=w) * 100.0),
            "net25_rf_c4_t_ha": float(np.average(net25_rf_c4[m], weights=w)),
            "net25_c6_c4_t_ha": float(np.average(net25_c6_c4[m], weights=w)),
            "net75_rf_c4_t_ha": float(np.average(net75_rf_c4[m], weights=w)),
            "net75_c6_c4_t_ha": float(np.average(net75_c6_c4[m], weights=w)),
            "net75_c6_c4_Mt": float((net75_c6_c4[m] * w).sum() / 1e6),
            "w_cost75_unified_usd_t": float(np.average(c75_uni[m][pos], weights=(net75_c6_c4[m][pos] * w[pos]))),
        })
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(OUT / "unified_regional_75yr.csv", index=False)
    print("\n--- Regional C4 Intensity: Rainfed vs C6 Composite ---")
    print(reg_df.round(2).to_string(index=False))


def task2_critical_reversal_condition(df: pd.DataFrame) -> None:
    print("\n" + "=" * 80)
    print("TASK 2: CRITICAL REVERSAL CONDITION (NC vs SW & NW vs SW)")
    print("=" * 80)

    ph = df["pH_alternative_HWSD_D1"].to_numpy(float)
    t_k = df["temperature_proxy_C_0_15"].to_numpy(float) + 273.15
    r_ann = M.bet_rate(MAT.kinetics, ph, t_k)
    area = df["cropland_ha"].to_numpy(float)
    ef = df["elec_ef_2022_kg_kwh"].to_numpy(float)
    dist = df["wollastonite_haul_km"].to_numpy(float)
    emis_t_ha = M.process_emissions_kg_t(100.0, MAT, ef, dist)["total"] * DOSE / 1000.0

    # Regional masks and area-weighted mean LCA emissions & C4 eta
    m_sw = (df["region"] == "Southwest China").to_numpy()
    m_nc = (df["region"] == "North China").to_numpy()
    m_nw = (df["region"] == "Northwest China").to_numpy()

    e_sw = float(np.average(emis_t_ha[m_sw], weights=area[m_sw]))
    e_nc = float(np.average(emis_t_ha[m_nc], weights=area[m_nc]))
    e_nw = float(np.average(emis_t_ha[m_nw], weights=area[m_nw]))
    eta_sw_c4 = float(np.average(df.loc[m_sw, "eta_c4_central"], weights=area[m_sw]))
    eta_nc_c4 = float(np.average(df.loc[m_nc, "eta_c4_central"], weights=area[m_nc]))
    eta_nw_c4 = float(np.average(df.loc[m_nw, "eta_c4_central"], weights=area[m_nw]))
    eta_sw_sp2 = float(np.average(np.where(ph[m_sw] < 6.5, 0.80, np.where(ph[m_sw] <= 7.5, 0.90, 1.00)), weights=area[m_sw]))
    eta_nc_sp2 = float(np.average(np.where(ph[m_nc] < 6.5, 0.80, np.where(ph[m_nc] <= 7.5, 0.90, 1.00)), weights=area[m_nc]))

    uwp_t_ha = UWP2 * DOSE / 1000.0  # 5.2588 t CO2/ha
    print(f"UWP2 (20 t/ha) = {uwp_t_ha:.3f} t CO2/ha | E_SW={e_sw:.3f}, E_NC={e_nc:.3f}, E_NW={e_nw:.3f} t CO2/ha")
    print(f"C4 Central mean eta: SW={eta_sw_c4:.3f}, NC={eta_nc_c4:.3f}, NW={eta_nw_c4:.3f} -> ratio SW/NC={eta_sw_c4/eta_nc_c4:.3f}, SW/NW={eta_sw_c4/eta_nw_c4:.3f}")
    print(f"Strict P2 mean eta : SW={eta_sw_sp2:.3f}, NC={eta_nc_sp2:.3f} -> ratio SW/NC={eta_sw_sp2/eta_nc_sp2:.3f}")

    years = np.arange(1, 76, dtype=float)
    rows = []
    cross_rows = []

    for hydro_lbl, f_col in [("Rainfed", "f_hydro_thermal_a15"), ("C6_Composite", "f_ht_c6_composite")]:
        f_ht = df[f_col].to_numpy(float)
        for rate_lbl in ["conservative", "central", "optimistic"]:
            rf = A.FIELD_RATE_SCENARIOS[rate_lbl]
            r_eff = r_ann * rf * f_ht

            x_sw_t, x_nc_t, x_nw_t = [], [], []
            for yr in years:
                x = M.dissolved_fraction(r_eff, yr, MAT, 100.0)
                xs = float(np.average(x[m_sw], weights=area[m_sw]))
                xn = float(np.average(x[m_nc], weights=area[m_nc]))
                xw = float(np.average(x[m_nw], weights=area[m_nw]))
                x_sw_t.append(xs); x_nc_t.append(xn); x_nw_t.append(xw)

                # Exact critical efficiency ratio (eta_SW / eta_NC)_crit using eta_NC = eta_nc_c4 (0.927)
                # NCDR_NC = NCDR_SW => eta_SW / eta_NC = (X_NC / X_SW) - (E_NC - E_SW) / (UWP * eta_NC * X_SW)
                lca_term_nc = (e_nc - e_sw) / (uwp_t_ha * eta_nc_c4 * max(xs, 1e-9))
                ratio_crit_nc = max(0.0, xn / max(xs, 1e-9) - lca_term_nc)
                ratio_crit_nolca = xn / max(xs, 1e-9)

                lca_term_nw = (e_nw - e_sw) / (uwp_t_ha * eta_nw_c4 * max(xs, 1e-9))
                ratio_crit_nw = max(0.0, xw / max(xs, 1e-9) - lca_term_nw)

                rows.append({
                    "hydrology": hydro_lbl,
                    "rate_tier": rate_lbl,
                    "f_meta": rf,
                    "horizon_yr": int(yr),
                    "calendar_year": int(2025 + yr),
                    "X_SW": xs,
                    "X_NC": xn,
                    "X_NW": xw,
                    "X_NC_over_X_SW": ratio_crit_nolca,
                    "eta_ratio_crit_NC_SW": ratio_crit_nc,
                    "min_extra_loss_NC_SW_pct": (1.0 - ratio_crit_nc) * 100.0,
                    "eta_ratio_crit_NW_SW": ratio_crit_nw,
                    "min_extra_loss_NW_SW_pct": (1.0 - ratio_crit_nw) * 100.0,
                })

            # Find exact grid-level crossover years for NC vs SW and NW vs SW under C4 Central & Strict P2
            for scheme_lbl, eta_arr in [
                ("C4_Central", df["eta_c4_central"].to_numpy(float)),
                ("C4_LowLoss", df["eta_c4_low"].to_numpy(float)),
                ("C4_HighLoss", df["eta_c4_high"].to_numpy(float)),
                ("Strict_P2", np.where(ph < 6.5, 0.80, np.where(ph <= 7.5, 0.90, 1.00))),
            ]:
                for north_lbl, m_n in [("NC", m_nc), ("NW", m_nw)]:
                    diffs = []
                    for yr in years:
                        x = M.dissolved_fraction(r_eff, yr, MAT, 100.0)
                        net = np.maximum(0.0, uwp_t_ha * eta_arr * x - emis_t_ha)
                        diffs.append(float(np.average(net[m_n], weights=area[m_n]) - np.average(net[m_sw], weights=area[m_sw])))
                    diffs = np.array(diffs)
                    cross_idx = np.where(diffs >= 0.0)[0]
                    if len(cross_idx) > 0:
                        k = int(cross_idx[0])
                        if k == 0:
                            t_cross = 1.0
                        else:
                            t_cross = float(years[k - 1] + (0.0 - diffs[k - 1]) / max(diffs[k] - diffs[k - 1], 1e-12))
                        cal_yr = 2025.0 + t_cross
                    else:
                        t_cross = np.nan
                        cal_yr = np.nan
                    cross_rows.append({
                        "hydrology": hydro_lbl,
                        "rate_tier": rate_lbl,
                        "scheme": scheme_lbl,
                        "pair": f"{north_lbl}_vs_SW",
                        "crossover_yr": t_cross,
                        "crossover_calendar_year": cal_yr,
                        "gap_75yr_t_ha": float(diffs[-1]),
                    })

    crit_df = pd.DataFrame(rows)
    cross_df = pd.DataFrame(cross_rows)
    crit_df.to_csv(OUT / "critical_reversal_curves.csv", index=False)
    cross_df.to_csv(OUT / "critical_reversal_crossovers.csv", index=False)

    print("\n--- Critical efficiency ratio (eta_SW / eta_NC) & min extra SW loss (%) at key horizons ---")
    key = crit_df[crit_df["horizon_yr"].isin([5, 10, 25, 50, 75])]
    print(key[["hydrology", "rate_tier", "horizon_yr", "X_SW", "X_NC", "X_NW",
               "eta_ratio_crit_NC_SW", "min_extra_loss_NC_SW_pct", "eta_ratio_crit_NW_SW"]].round(3).to_string(index=False))

    print("\n--- Exact crossover years across hydrology x rate x scheme ---")
    print(cross_df[cross_df["scheme"].isin(["C4_Central", "C4_LowLoss", "Strict_P2"])].round(2).to_string(index=False))


def task3_sensitivities(df: pd.DataFrame) -> None:
    print("\n" + "=" * 80)
    print("TASK 3A: C4 ALKALINITY-LOSS CAP SENSITIVITY (75%, 85%, 95%, 100% UNCAPPED)")
    print("=" * 80)
    area = df["cropland_ha"].to_numpy(float)
    ph = df["pH_alternative_HWSD_D1"].to_numpy(float)
    alk_rel_75 = df["alk_released_75yr_kmolc_ha"].to_numpy(float)
    emis_t_ha = df["lca_emis_100um_t_ha"].to_numpy(float)
    uwp_t_ha = UWP2 * DOSE / 1000.0
    x75 = df["diss_100um_75yr"].to_numpy(float)

    s_exch = df["exch_acid_pool_kmolc_ha"].to_numpy(float) * 0.50 * np.where(ph > 7.5, 0.0, 1.0)
    s_nfer = df["nfer_acid_kmolc_ha_yr"].to_numpy(float) * 5.0 * df["non_calcareous_factor"].to_numpy(float)
    s_crop = df["crop_ca_kmolc_ha_yr"].to_numpy(float) * 5.0
    tot_sink = s_exch + s_nfer + s_crop
    denom = np.maximum(alk_rel_75, 1e-6)

    cap_rows = []
    for cap in [0.75, 0.85, 0.95, 1.00]:
        hit = tot_sink > cap * denom
        scale = np.where(hit, (cap * denom) / np.maximum(tot_sink, 1e-6), 1.0)
        eta = np.clip((denom - tot_sink * scale) / denom, 1.0 - cap, 1.0)
        net = np.maximum(0.0, uwp_t_ha * eta * x75 - emis_t_ha)
        nat_gt = float((net * area).sum() / 1e9)
        reg_vals = {REG_SHORT[r]: float(np.average(net[df["region"] == r], weights=area[df["region"] == r])) for r in REG_ORDER}
        order_str = ">".join(sorted(reg_vals, key=lambda k: reg_vals[k], reverse=True))
        cap_rows.append({
            "loss_cap_pct": int(cap * 100),
            "eta_floor": round(1.0 - cap, 2),
            "grids_capped_n": int(hit.sum()),
            "cropland_capped_pct": float(area[hit].sum() / area.sum() * 100.0),
            "national_75yr_Gt": nat_gt,
            **{f"{k}_t_ha": v for k, v in reg_vals.items()},
            "rank_order": order_str,
        })
    cap_df = pd.DataFrame(cap_rows)
    cap_df.to_csv(OUT / "c4_cap_sensitivity.csv", index=False)
    print(cap_df.round(3).to_string(index=False))

    print("\n" + "=" * 80)
    print("TASK 3B: FIG. 6A DOMINANT-CONSTRAINT THRESHOLD SENSITIVITY")
    print("=" * 80)
    f6 = pd.read_csv(_CP.OUTPUTS_DIR / "constraints_priority_grid.csv")
    w6 = f6["cropland_ha"].to_numpy(float)
    l_kin = f6["l_kin_25yr"].to_numpy(float)
    l_geo = f6["l_geo_c4"].to_numpy(float)
    dist = f6["wollastonite_haul_km"].to_numpy(float)
    print("National haul distance quartiles (km):", np.percentile(dist, [25, 50, 75, 90]).round(1))

    th_rows = []
    for l_th, h_th, lbl in [(0.20, 250.0, "Strict (20%, 250 km)"),
                            (0.25, 300.0, "Baseline (25%, 300 km)"),
                            (0.30, 350.0, "Relaxed (30%, 350 km)")]:
        dom = np.where(
            (l_kin >= l_th) & (l_kin >= l_geo), "kin",
            np.where(l_geo >= l_th, "geo", np.where(dist >= h_th, "haul", "core"))
        )
        m_sw = (f6["region"] == "Southwest China").to_numpy()
        m_nw = (f6["region"] == "Northwest China").to_numpy()
        m_nc = (f6["region"] == "North China").to_numpy()
        th_rows.append({
            "threshold_case": lbl,
            "China_acidity_pct": float(w6[dom == "geo"].sum() / w6.sum() * 100.0),
            "China_kinetic_pct": float(w6[dom == "kin"].sum() / w6.sum() * 100.0),
            "China_haul_pct": float(w6[dom == "haul"].sum() / w6.sum() * 100.0),
            "China_low_pct": float(w6[dom == "core"].sum() / w6.sum() * 100.0),
            "SW_acidity_pct": float(w6[m_sw & (dom == "geo")].sum() / w6[m_sw].sum() * 100.0),
            "NW_kinetic_pct": float(w6[m_nw & (dom == "kin")].sum() / w6[m_nw].sum() * 100.0),
            "NC_low_pct": float(w6[m_nc & (dom == "core")].sum() / w6[m_nc].sum() * 100.0),
        })
    th_df = pd.DataFrame(th_rows)
    th_df.to_csv(OUT / "constraint_threshold_sensitivity.csv", index=False)
    print(th_df.round(1).to_string(index=False))

    print("\n" + "=" * 80)
    print("TASK 3C: C6 PADDY PERCOLATION RATE SENSITIVITY (1.0, 2.5, 5.0 mm/d)")
    print("=" * 80)
    pq = pd.read_csv(_CP.OUTPUTS_DIR / "phreeqc_m0_lookup.csv")
    temp_vals = np.sort(pq["T_C"].unique())
    pco2_vals = np.sort(pq["log_pCO2"].unique())
    ph_vals = np.sort(pq["pH_eff"].unique())
    dca_vals = np.sort(pq["dCa_mM"].unique())
    pq_s = pq.sort_values(["T_C", "log_pCO2", "pH_eff", "dCa_mM"])
    si_arr = pq_s["si_calcite"].to_numpy(float).reshape(len(temp_vals), len(pco2_vals), len(ph_vals), len(dca_vals))
    interp_si = RegularGridInterpolator((temp_vals, pco2_vals, ph_vals, np.log10(dca_vals)), si_arr, bounds_error=False, fill_value=None)

    ext = pd.read_csv(_CP.INPUTS_DIR / "raster_extract_0p5.csv")[["grid_id", "phen_double_rice_share"]]
    g3 = df.merge(ext, on="grid_id", how="left")
    dbl_rice = g3["phen_double_rice_share"].fillna(0.0).to_numpy(float)
    flood_days = np.where(dbl_rice >= 0.25, 190.0, 110.0)
    q_rf = g3["q_perc_rainfed_mm_yr"].to_numpy(float)
    q_iu = g3["q_perc_irrig_upland_mm_yr"].to_numpy(float)
    f_rf = g3["f_rainfed"].to_numpy(float)
    f_iu = g3["f_irrig_upland"].to_numpy(float)
    f_pd = g3["f_paddy"].to_numpy(float)
    ca_rel_1yr = 11.949036 * g3["diss_1yr_c6_composite"].to_numpy(float)
    eta_mob = g3["eta_c4_central"].to_numpy(float)
    ph_eff = g3["ph_buffered_post"].to_numpy(float)
    t_clip = np.clip(g3["temperature_proxy_C_0_15"].to_numpy(float), 5.0, 25.0)
    caco3 = g3["hwsd_tcarbon_eq"].fillna(0.0).to_numpy(float)

    pad_rows = []
    for qp_rate in [1.0, 2.5, 5.0]:
        q_pd = qp_rate * flood_days + 0.4 * q_rf
        q_c6 = f_rf * q_rf + f_iu * q_iu + f_pd * q_pd
        dca_mob = (ca_rel_1yr / np.maximum(q_c6, 10.0)) * 1000.0 * eta_mob
        pts = np.column_stack([t_clip, np.full(len(g3), -2.0), ph_eff, np.log10(np.clip(dca_mob, 0.2, 50.0))])
        si_c = interp_si(pts)
        is_carb = (si_c >= 0.5) | ((caco3 >= 1.0) & (si_c >= 0.0))
        is_dic = (~is_carb) & (si_c <= -0.5) & (caco3 < 1.0) & (q_c6 >= 150.0)
        is_trn = (~is_carb) & (~is_dic)
        pad_rows.append({
            "paddy_q_mm_d": qp_rate,
            "China_Q_c6_mm_yr": float(np.average(q_c6, weights=area)),
            "Calcite_prone_pct": float(area[is_carb].sum() / area.sum() * 100.0),
            "Transitional_pct": float(area[is_trn].sum() / area.sum() * 100.0),
            "DIC_transport_pct": float(area[is_dic].sum() / area.sum() * 100.0),
        })
    pad_df = pd.DataFrame(pad_rows)
    pad_df.to_csv(OUT / "c6_paddy_percolation_sensitivity.csv", index=False)
    print(pad_df.round(2).to_string(index=False))

    print("\n" + "=" * 80)
    print("TASK 3D: FIG. 3A IMPROVED CLASSIFICATION RULE COMPARISON")
    print("=" * 80)
    # Candidate rule: Paddy-rich (f_paddy >= 0.15), else majority between Irrigated non-paddy (>= 0.50 or >= f_rainfed) vs Rainfed
    for label, cond_p, cond_i in [
        ("Old: paddy>=30%, irrig>=35%", f_pd >= 0.30, (f_pd < 0.30) & (f_iu >= 0.35)),
        ("Proposed A: paddy>=15%, irrig>=50%", f_pd >= 0.15, (f_pd < 0.15) & (f_iu >= 0.50)),
        ("Proposed B: paddy>=15%, irrig>=rainfed", f_pd >= 0.15, (f_pd < 0.15) & (f_iu >= f_rf)),
        ("Proposed C: paddy>=20%, irrig>=50%", f_pd >= 0.20, (f_pd < 0.20) & (f_iu >= 0.50)),
    ]:
        cond_r = (~cond_p) & (~cond_i)
        print(f"\n[{label}] National: Paddy={area[cond_p].sum()/area.sum()*100:.1f}%, IrrigNonPaddy={area[cond_i].sum()/area.sum()*100:.1f}%, Rainfed={area[cond_r].sum()/area.sum()*100:.1f}%")
        for r in REG_ORDER:
            m = (df["region"] == r).to_numpy()
            w = area[m]
            print(f"   {REG_SHORT[r]}: P={w[cond_p[m]].sum()/w.sum()*100:4.1f}%  I={w[cond_i[m]].sum()/w.sum()*100:4.1f}%  R={w[cond_r[m]].sum()/w.sum()*100:4.1f}%")


def main() -> None:
    gm = pd.read_csv(_CP.INPUTS_DIR / "grid_master.csv")
    vg = gm[gm["viable"] == True].copy().reset_index(drop=True)
    c4 = pd.read_csv(_CP.OUTPUTS_DIR / "c4_grid_budget.csv")
    c6 = pd.read_csv(_CP.OUTPUTS_DIR / "c6_c9_grid.csv")

    c4_extra = [c for c in c4.columns if c not in vg.columns or c == "grid_id"]
    df = vg.merge(c4[c4_extra], on="grid_id", how="inner")
    c6_extra = [c for c in c6.columns if c not in df.columns or c == "grid_id"]
    df = df.merge(c6[c6_extra], on="grid_id", how="inner")

    assert len(df) == 2459, len(df)
    task1_unified_integrated_baseline(df)
    task2_critical_reversal_condition(df)
    task3_sensitivities(df)
    print("\n[DONE] All Stage 2 tables saved to:", OUT)


if __name__ == "__main__":
    main()
