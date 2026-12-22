"""Compute grid-level dominant constraint classification and reserve-capped deployment
priority tiers for Nature Communications Fig. 6.

Outputs:
  - data/constraints_priority_grid.csv   (2,459 viable 0.5-deg grids)
  - data/constraints_regional_summary.csv (6 regions + China total)
  - data/fig6_d3_c4mech_allocation.csv         (D1/D2/D3 regional allocation under C4_Mech & StrictP2)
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

HERE = Path(__file__).resolve().parent
ROOT = _CP.ROOT
DATA = _CP.DATA_DIR
D1128 = _CP.AUDIT_DATA_DIR
sys.path.insert(0, str(HERE))
_CP.ensure_import_paths()

import assumptions as A  # noqa: E402
import erw_model as M  # noqa: E402
import s08_dynamic_ph_buffering as A4  # noqa: E402

MAT = M.MATERIALS["wollastonite_w694"]
UWP2 = M.CARBONATION_KG_PER_T["wollastonite_w694"]  # 262.9403 kg CO2/t rock
DOSE = M.APPLICATION_T_PER_HA                        # 20 t/ha
MNR_RES_MT = 40.2874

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


def assign_priority_tiers(df: pd.DataFrame, sort_col: str, ascending: bool) -> np.ndarray:
    """Return tier code for each grid under cumulative rock budgets:
       1: 0 - 40.29 Mt (1x MNR reserves)
       2: 40.29 - 201.44 Mt (5x MNR)
       3: 201.44 - 500.0 Mt
       4: > 500.0 Mt (remaining viable cropland)
       0: non-positive net CDR
    """
    tiers = np.zeros(len(df), dtype=int)
    valid_idx = np.where(df["net_kg_t_use"].to_numpy(float) > 0)[0]
    sub = df.iloc[valid_idx].copy()
    sub["_orig_idx"] = valid_idx
    sub = sub.sort_values(sort_col, ascending=ascending, kind="mergesort")

    cum_mt = np.cumsum(sub["cropland_ha"].to_numpy(float) * DOSE / 1e6)
    # Assign based on cumulative rock at entry (shifted by 1 so the grid crossing the cap is included)
    prev_mt = np.concatenate([[0.0], cum_mt[:-1]])
    t_sub = np.where(
        prev_mt < MNR_RES_MT, 1,
        np.where(prev_mt < 5.0 * MNR_RES_MT, 2,
                 np.where(prev_mt < 500.0, 3, 4))
    )
    tiers[sub["_orig_idx"].to_numpy(int)] = t_sub
    return tiers


def main() -> None:
    gm = pd.read_csv(_CP.INPUTS_DIR / "grid_master.csv")
    vg = gm[gm["viable"] == True].copy().reset_index(drop=True)
    c4 = pd.read_csv(_CP.OUTPUTS_DIR / "c4_grid_budget.csv")
    c6 = pd.read_csv(_CP.OUTPUTS_DIR / "c6_c9_grid.csv")

    df = vg[[
        "grid_id", "lon", "lat", "region", "cropland_ha",
        "pH_alternative_HWSD_D1", "wollastonite_haul_km",
        "electricity_price_usd_mwh", "diesel_usd_l", "elec_ef_2022_kg_kwh",
        "f_hydro_thermal_a15",
    ]].merge(
        c4[["grid_id", "eta_c4_central", "nfer_kg_ha_yr_clean"]],
        on="grid_id", how="inner",
    ).merge(
        c6[["grid_id", "water_regime", "pathway_tendency_zone", "diss_1yr_c6_composite"]],
        on="grid_id", how="inner",
    )

    # 25-yr (2050) and 75-yr (2100) dissolution under central f_meta & moisture limitation
    rf = A.FIELD_RATE_SCENARIOS["central"]
    r_c = M.effective_bet_rate(MAT.kinetics, vg, rate_factor=rf, use_moisture=True)
    x5 = M.dissolved_fraction(r_c, 5.0, MAT, 100.0)
    x25 = M.dissolved_fraction(r_c, 25.0, MAT, 100.0)
    x75 = M.dissolved_fraction(r_c, 75.0, MAT, 100.0)

    ef = df["elec_ef_2022_kg_kwh"].to_numpy(float)
    elec = df["electricity_price_usd_mwh"].to_numpy(float)
    diesel = df["diesel_usd_l"].to_numpy(float)
    dist = df["wollastonite_haul_km"].to_numpy(float)
    eta_c4 = df["eta_c4_central"].to_numpy(float)
    eta_sp2 = A4.eta_from_ph(df["pH_alternative_HWSD_D1"].to_numpy(float), "Su2026_StrictP2_Central")

    emis100 = M.process_emissions_kg_t(100.0, MAT, ef, dist)["total"]
    # Process cost at aggregate benchmark (USD 7.5/t, matching D1-D3) and run-of-mine ore (CNY 130/t = USD 19.36/t)
    cost_agg = M.process_cost_usd_t(100.0, MAT, elec, A.ROCK_PRICE_USD_T, diesel, dist)["total"]
    cost_ore = M.process_cost_usd_t(100.0, MAT, elec, 130.0 / A.CNY_PER_USD, diesel, dist)["total"]

    # Net CDR (kg CO2/t rock) at 25 yr (2050) & 75 yr (2100) under StrictP2 and C4_Mech
    net25_sp2 = UWP2 * eta_sp2 * x25 - emis100
    net75_sp2 = UWP2 * eta_sp2 * x75 - emis100
    net25_c4 = UWP2 * eta_c4 * x25 - emis100
    net75_c4 = UWP2 * eta_c4 * x75 - emis100

    cost25_sp2 = np.where(net25_sp2 > 0, cost_agg / (net25_sp2 / 1000.0), np.inf)
    cost75_sp2 = np.where(net75_sp2 > 0, cost_agg / (net75_sp2 / 1000.0), np.inf)
    cost25_c4_ore_mrv = np.where(net25_c4 > 0, cost_ore / (net25_c4 / 1000.0) + A.MRV_COST["GRI"], np.inf)

    # Mutually exclusive dominant constraint classification (25-yr 2050 horizon, 100 um):
    #   - If L_kin >= 0.25 and L_kin >= L_geo: "Moisture / kinetic limit" (unweathered >=25% at 25 yr)
    #   - Else if L_geo >= 0.25:               "Geochemical acidity (eta loss)" (acid/N loss >=25% of carbonic CDR)
    #   - Else if haul_km >= 300.0:            "Transport / haul barrier" (>=300 km from nearest mine, top quartile)
    #   - Else:                                "Low-constraint core" (eta>=0.75, X25>=0.75, haul<300 km)
    l_geo = 1.0 - eta_c4
    l_kin = 1.0 - x25
    dom = np.where(
        (l_kin >= 0.25) & (l_kin >= l_geo), "Moisture / kinetic limit",
        np.where(
            l_geo >= 0.25, "Geochemical acidity (eta loss)",
            np.where(dist >= 300.0, "Transport / haul barrier", "Low-constraint core")
        )
    )
    dom_code = np.where(
        dom == "Geochemical acidity (eta loss)", 0,
        np.where(dom == "Moisture / kinetic limit", 1,
                 np.where(dom == "Transport / haul barrier", 2, 3))
    )

    df["x5_100um"] = x5
    df["x25_100um"] = x25
    df["x75_100um"] = x75
    df["l_geo_c4"] = l_geo
    df["l_kin_25yr"] = l_kin
    df["dominant_constraint"] = dom
    df["dominant_code"] = dom_code
    df["net25_sp2_kg_t"] = net25_sp2
    df["net75_sp2_kg_t"] = net75_sp2
    df["net25_c4_kg_t"] = net25_c4
    df["net75_c4_kg_t"] = net75_c4
    df["cost25_sp2_agg_usd_t"] = np.where(np.isfinite(cost25_sp2), cost25_sp2, np.nan)
    df["cost75_sp2_agg_usd_t"] = np.where(np.isfinite(cost75_sp2), cost75_sp2, np.nan)
    df["cost25_c4_ore_mrv_usd_t"] = np.where(np.isfinite(cost25_c4_ore_mrv), cost25_c4_ore_mrv, np.nan)

    # Priority tiers under D3 (Min cost/t CO2, StrictP2 2050 & 2100, and C4_Mech 2050)
    df["net_kg_t_use"] = net25_sp2
    df["d3_tier_sp2_2050"] = assign_priority_tiers(df, "cost25_sp2_agg_usd_t", True)
    df["net_kg_t_use"] = net75_sp2
    df["d3_tier_sp2_2100"] = assign_priority_tiers(df, "cost75_sp2_agg_usd_t", True)
    df["net_kg_t_use"] = net25_c4
    df["d3_tier_c4_2050"] = assign_priority_tiers(df, "cost25_c4_ore_mrv_usd_t", True)
    df.drop(columns=["net_kg_t_use"], inplace=True)

    df.to_csv(_CP.OUTPUTS_DIR / "constraints_priority_grid.csv", index=False)

    # Regional summary of dominant constraints
    cats = [
        ("geo_pct", "Geochemical acidity (eta loss)"),
        ("kin_pct", "Moisture / kinetic limit"),
        ("haul_pct", "Transport / haul barrier"),
        ("core_pct", "Low-constraint core"),
    ]
    reg_rows = []
    for reg in REG_ORDER + ["China (All)"]:
        sub = df if reg == "China (All)" else df[df["region"] == reg]
        w = sub["cropland_ha"].to_numpy(float)
        wt = w.sum()
        row = {
            "region": reg,
            "reg_short": "China" if reg == "China (All)" else REG_SHORT[reg],
            "cropland_mha": wt / 1e6,
            "mean_haul_km": float(np.average(sub["wollastonite_haul_km"], weights=w)),
            "mean_x25_pct": float(np.average(sub["x25_100um"], weights=w) * 100.0),
            "mean_eta_c4": float(np.average(sub["eta_c4_central"], weights=w)),
            "d3_t1_sp2_2050_mha": float(w[sub["d3_tier_sp2_2050"] == 1].sum() / 1e6),
            "d3_t1_c4_2050_mha": float(w[sub["d3_tier_c4_2050"] == 1].sum() / 1e6),
        }
        for k, label in cats:
            row[k] = float(w[sub["dominant_constraint"] == label].sum() / wt * 100.0)
        reg_rows.append(row)
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(_CP.OUTPUTS_DIR / "constraints_regional_summary.csv", index=False)

    print("=== Fig. 6 Regional Dominant Constraint Area Shares (%) ===")
    print(reg_df[["reg_short", "cropland_mha", "geo_pct", "kin_pct", "haul_pct", "core_pct", "d3_t1_sp2_2050_mha", "d3_t1_c4_2050_mha"]].to_string(index=False))

    # Print Tier 1 (40.29 Mt) regional share comparison between StrictP2 2050 vs C4_Mech 2050
    for col, name in [("d3_tier_sp2_2050", "StrictP2 D3 2050"), ("d3_tier_sp2_2100", "StrictP2 D3 2100"), ("d3_tier_c4_2050", "C4_Mech D3 2050")]:
        t1 = df[df[col] == 1]
        tot = t1["cropland_ha"].sum()
        sh = {REG_SHORT[r]: round(t1.loc[t1["region"] == r, "cropland_ha"].sum() / tot * 100, 1) for r in REG_ORDER}
        print(f"{name} Tier-1 (~40.3 Mt, {tot/1e6:.2f} Mha) regional shares (%):", sh)


if __name__ == "__main__":
    main()
