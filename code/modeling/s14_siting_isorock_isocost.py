"""Task 3 (Comment 3): Iso-Rock & Iso-Cost Siting Comparison (Weathering Rate vs Net CDR Efficiency).

Compares three siting rules under the Unified Main configuration (C6 composite hydrology +
Raw ore $19.36/t + GRI MRV $14.43/t CO2, P80 = 100 um) across 2030 (5 yr), 2050 (25 yr),
and 2100 (75 yr), evaluated under BOTH:
  - Unified_C4_Ann_Active95 (physical annual time-explicit alkalinity budget, recommended flagship)
  - Unified_C4_Static       (frozen 2026-12-18 quasi-static C4, exact continuity check)

Strategies:
  - D1_WeatheringRate : Highest Year-1 weathering fraction X_1 (fastest initial weathering rate)
  - D1b_HorizonDiss   : Highest horizon-T dissolved fraction X_T (tie-broken by X_1)
  - D2_CarbonEff_Rock : Highest net CDR per tonne rock [kg CO2 / t rock] (iso-rock optimum)
  - D3_CostEff_Dollar : Lowest net CDR cost [$/t CO2] = max net CDR per $ (iso-cost optimum)

Experiments:
  A. Iso-Rock constraints (0.60, 10.07, 40.29 [MNR cap], 100, 201.4, 500 Mt; plus 0.60 Mt/yr cohorts)
  B. Iso-Cost constraints (anchor B* = D3 40.29 Mt expenditure, plus $100M..$5,000M; both incl. & excl. MRV)
  C. Exact LMDI additive double-penalty decomposition of Iso-Cost gap (carbon efficiency vs tonnage/logistics)
  D. Grid-level siting selection export for Fig. 6c-d and spatial Jaccard overlap audit.

Outputs saved under: data/revision_20261221/
  - siting_iso_rock_comparison.csv
  - siting_iso_cost_comparison.csv
  - siting_annual_cohorts.csv
  - siting_double_penalty_decomposition.csv
  - siting_grid_40Mt_2050.csv
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LIB = str(_Path(__file__).resolve().parent.parent / "lib")
if _LIB not in _sys.path:
    _sys.path.insert(0, _LIB)
import config_paths as _CP  # noqa: E402
import numpy as np
import pandas as pd

import core_engine as E


def allocate_iso_rock_detailed(
    df: pd.DataFrame, order: np.ndarray, rock_cap_mt: np.ndarray,
    net_kg_t: np.ndarray, cost_supply_t: np.ndarray, mrv_usd_t: float,
    x1: np.ndarray, xT: np.ndarray, etaT: np.ndarray,
    budget_mt: float
) -> tuple[dict, np.ndarray]:
    """Exact greedy allocation up to budget_mt of rock; returns summary dict and alloc_mt[N]."""
    n = len(df)
    alloc = np.zeros(n, dtype=float)
    rem = float(budget_mt)
    for idx in order:
        if rem <= 1e-12:
            break
        take = min(rem, rock_cap_mt[idx])
        alloc[idx] = take
        rem -= take

    return summarize_allocation(df, alloc, net_kg_t, cost_supply_t, mrv_usd_t, x1, xT, etaT), alloc


def allocate_iso_cost_detailed(
    df: pd.DataFrame, order: np.ndarray, rock_cap_mt: np.ndarray,
    net_kg_t: np.ndarray, cost_supply_t: np.ndarray, mrv_usd_t: float,
    x1: np.ndarray, xT: np.ndarray, etaT: np.ndarray,
    budget_musd: float, include_mrv_in_budget: bool = True,
    max_rock_mt: float = E.MNR_RES_MT
) -> tuple[dict, np.ndarray]:
    """Exact greedy allocation up to budget_musd expenditure (and optional max_rock_mt ceiling)."""
    n = len(df)
    alloc = np.zeros(n, dtype=float)
    rem_b = float(budget_musd)
    rem_r = float(max_rock_mt)

    cost_per_t_budget = cost_supply_t + (net_kg_t / 1000.0) * (mrv_usd_t if include_mrv_in_budget else 0.0)
    for idx in order:
        if rem_b <= 1e-12 or rem_r <= 1e-12:
            break
        c_unit = max(float(cost_per_t_budget[idx]), 1e-12)
        max_by_b = rem_b / c_unit
        take = min(rock_cap_mt[idx], max_by_b, rem_r)
        alloc[idx] = take
        rem_b -= take * c_unit
        rem_r -= take

    return summarize_allocation(df, alloc, net_kg_t, cost_supply_t, mrv_usd_t, x1, xT, etaT), alloc


def summarize_allocation(
    df: pd.DataFrame, alloc_mt: np.ndarray,
    net_kg_t: np.ndarray, cost_supply_t: np.ndarray, mrv_usd_t: float,
    x1: np.ndarray, xT: np.ndarray, etaT: np.ndarray
) -> dict:
    m = alloc_mt > 1e-12
    tot_rock = float(alloc_mt[m].sum())
    if tot_rock <= 1e-12:
        return {}
    w = alloc_mt[m]
    net_mt = float(np.sum(w * net_kg_t[m] / 1000.0))
    supply_musd = float(np.sum(w * cost_supply_t[m]))
    mrv_musd = net_mt * mrv_usd_t
    tot_musd = supply_musd + mrv_musd

    reg = df["region"].to_numpy()
    reg_sh = {}
    for r in E.REG_ORDER:
        mr = (reg == r) & m
        reg_sh[E.REG_SHORT[r]] = float(alloc_mt[mr].sum() / tot_rock * 100.0)

    return {
        "rock_mt": tot_rock,
        "treated_mha": tot_rock / E.DOSE,
        "n_grids": int(m.sum()),
        "net_cdr_mt": net_mt,
        "net_cdr_kg_t_rock": net_mt * 1000.0 / tot_rock,
        "supply_cost_musd": supply_musd,
        "mrv_cost_musd": mrv_musd,
        "total_cost_musd": tot_musd,
        "supply_cost_usd_t_rock": supply_musd / tot_rock,
        "total_cost_usd_t_rock": tot_musd / tot_rock,
        "weighted_cost_incl_mrv": tot_musd / net_mt if net_mt > 0 else np.nan,
        "weighted_cost_excl_mrv": supply_musd / net_mt if net_mt > 0 else np.nan,
        "mean_soil_ph": float(np.average(df["pH_alternative_HWSD_D1"].to_numpy(float)[m], weights=w)),
        "mean_haul_km": float(np.average(df["wollastonite_haul_km"].to_numpy(float)[m], weights=w)),
        "mean_x1_pct": float(np.average(x1[m], weights=w) * 100.0),
        "mean_xT_pct": float(np.average(xT[m], weights=w) * 100.0),
        "mean_etaT": float(np.average(etaT[m], weights=w)),
        "north_share_pct": reg_sh["NE"] + reg_sh["NC"] + reg_sh["NW"],
        **{f"share_{k}_pct": v for k, v in reg_sh.items()},
    }


def lmdi_decompose(cdr_ref: float, rock_ref: float, cdr_alt: float, rock_alt: float) -> tuple[float, float]:
    """Exact LMDI additive decomposition of (cdr_alt - cdr_ref) into (eff_part, tonnage_part).

    Uses identity: CDR = Rock * (CDR / Rock) = Rock * Eff.
    """
    if cdr_ref <= 0 or cdr_alt <= 0 or rock_ref <= 0 or rock_alt <= 0:
        return np.nan, np.nan
    eff_ref = cdr_ref / rock_ref
    eff_alt = cdr_alt / rock_alt
    l_wt = (cdr_alt - cdr_ref) / np.log(cdr_alt / cdr_ref) if abs(cdr_alt - cdr_ref) > 1e-12 else cdr_ref
    eff_part = float(l_wt * np.log(eff_alt / eff_ref))
    ton_part = float(l_wt * np.log(rock_alt / rock_ref))
    return eff_part, ton_part


def jaccard_rock_overlap(a1: np.ndarray, a2: np.ndarray) -> float:
    """Weighted Jaccard overlap between two rock allocation vectors: sum(min)/sum(max)."""
    denom = float(np.sum(np.maximum(a1, a2)))
    return float(np.sum(np.minimum(a1, a2)) / denom * 100.0) if denom > 1e-12 else 0.0


def run_annual_cohort_strategy(
    order: np.ndarray, rock_cap_mt: np.ndarray, net_age_kg_t: np.ndarray,
    cost_supply_t: np.ndarray, mrv_usd_t: float, ann_mt: float = 0.60,
    res_cap_mt: float = E.MNR_RES_MT, target_year: int = 2050
) -> dict:
    """Convolve annual cohorts 2025..target_year-1 under a fixed priority order."""
    n_yrs = target_year - 2025
    caps = rock_cap_mt[order]
    cum_cap = np.cumsum(caps)
    max_avail = float(cum_cap[-1])
    tot_rock = 0.0
    tot_net = 0.0
    tot_supply_musd = 0.0
    cur = 0.0
    rem_res = res_cap_mt

    for y_idx in range(n_yrs):
        age = n_yrs - y_idx
        add = min(ann_mt, rem_res, max_avail - cur)
        if add <= 1e-12:
            break
        st, en = cur, cur + add
        i0 = int(np.searchsorted(cum_cap, st, side="right"))
        i1 = min(int(np.searchsorted(cum_cap, en, side="left")), len(order) - 1)
        for pos in range(i0, i1 + 1):
            glo = cum_cap[pos - 1] if pos > 0 else 0.0
            ghi = cum_cap[pos]
            ov = min(en, ghi) - max(st, glo)
            if ov > 0:
                g = order[pos]
                net_g = max(0.0, float(net_age_kg_t[age, g]))
                tot_rock += ov
                tot_net += ov * net_g / 1000.0
                tot_supply_musd += ov * float(cost_supply_t[g])
        cur += add
        rem_res -= add

    tot_musd = tot_supply_musd + tot_net * mrv_usd_t
    return {
        "cum_rock_mt": tot_rock,
        "cum_net_cdr_mt": tot_net,
        "net_cdr_kg_t_rock": tot_net * 1000.0 / tot_rock if tot_rock > 0 else np.nan,
        "total_cost_musd": tot_musd,
        "weighted_cost_incl_mrv": tot_musd / tot_net if tot_net > 0 else np.nan,
    }


def main() -> None:
    df, arr = E.load_master_dataset()
    area = arr["area"]
    rock_cap_mt = area * E.DOSE / 1e6
    emis_t_ha = arr["emis100_t_ha"]
    cost_ore_t = E.M.process_cost_usd_t(
        100.0, E.MAT, arr["elec"], E.ORE_PRICE_USD, arr["diesel"], arr["dist"]
    )["total"]
    mrv = E.GRI_MRV

    # Compute C6 central dissolution trajectory
    kin = E.make_kinetics(0.40)
    rf = E.A.FIELD_RATE_SCENARIOS["central"]
    X_c6, ph_c6 = E.compute_dissolution_trajectory(
        arr["ph"], arr["t_ann_k"], arr["f_ht_c6"], rf, kin, p80_um=100.0, years=75, dph_mode="none"
    )

    schemes = [
        ("Unified_C4_Ann_Active95", "ann_active95_seq", 1.00),
        ("Unified_C4_Ann_Win5",     "ann_win5_seq",     1.00),
        ("Unified_C4_Static",       "static",           0.85),
    ]

    rock_budgets = [
        ("0.60 Mt (1yr output)", 0.60),
        ("10.07 Mt (25% MNR)",   0.25 * E.MNR_RES_MT),
        ("40.29 Mt (100% MNR)",  E.MNR_RES_MT),
        ("100.0 Mt (~2.5x MNR)", 100.0),
        ("201.4 Mt (5x MNR)",    5.0 * E.MNR_RES_MT),
        ("500.0 Mt",             500.0),
    ]
    fixed_cost_budgets_musd = [100.0, 250.0, 500.0, 1000.0, 1500.0, 2000.0, 5000.0]

    iso_rock_rows = []
    iso_cost_rows = []
    cohort_rows = []
    decomp_rows = []
    grid_export = df[["grid_id", "lon", "lat", "province", "region", "cropland_ha",
                      "pH_alternative_HWSD_D1", "wollastonite_haul_km"]].copy()

    for sc_name, b_mode, l_cap in schemes:
        bud = E.simulate_alkalinity_budget(X_c6, ph_c6, arr, mode=b_mode, loss_cap=l_cap)
        net_h_t_ha = E.net_cdr_from_budget(bud["cum_alk_eff"], emis_t_ha[None, :], clip_zero=True)
        net_h_kg_t = net_h_t_ha * 1000.0 / E.DOSE
        x1 = X_c6[1]

        for yr, cal_yr in ((5, 2030), (25, 2050), (75, 2100)):
            xT = X_c6[yr]
            etaT = bud["eta_cum"][yr]
            net_kg_t = net_h_kg_t[yr]
            cost_co2_incl = np.where(net_kg_t > 0, cost_ore_t / (net_kg_t / 1000.0) + mrv, np.inf)
            cost_co2_excl = np.where(net_kg_t > 0, cost_ore_t / (net_kg_t / 1000.0), np.inf)

            valid = np.where((net_kg_t > 0) & np.isfinite(cost_co2_incl))[0]
            # Orderings
            ord_d1 = valid[np.argsort(-x1[valid], kind="mergesort")]
            # D1b: horizon dissolution descending, tie-broken by X1 descending
            ord_d1b = valid[np.lexsort((-x1[valid], -xT[valid]))]
            ord_d2 = valid[np.argsort(-net_kg_t[valid], kind="mergesort")]
            ord_d3 = valid[np.argsort(cost_co2_incl[valid], kind="mergesort")]

            orders = [
                ("D1_WeatheringRate", ord_d1),
                ("D1b_HorizonDiss",   ord_d1b),
                ("D2_CarbonEff_Rock", ord_d2),
                ("D3_CostEff_Dollar", ord_d3),
            ]

            # --- Experiment A: Iso-Rock ---
            alloc_40_map = {}
            summ_40_map = {}
            for b_lbl, b_mt in rock_budgets:
                for st_name, ord_idx in orders:
                    summ, alloc_vec = allocate_iso_rock_detailed(
                        df, ord_idx, rock_cap_mt, net_kg_t, cost_ore_t, mrv, x1, xT, etaT, b_mt
                    )
                    if abs(b_mt - E.MNR_RES_MT) < 1e-3:
                        alloc_40_map[st_name] = alloc_vec
                        summ_40_map[st_name] = summ
                    iso_rock_rows.append({
                        "scheme": sc_name, "horizon_yr": yr, "target_year": cal_yr,
                        "budget_label": b_lbl, "budget_mt": b_mt, "strategy": st_name, **summ,
                    })

            # Add Jaccard overlap vs D1 at 40.29 Mt
            for row in iso_rock_rows[-len(orders) * len(rock_budgets):]:
                if abs(row["budget_mt"] - E.MNR_RES_MT) < 1e-3:
                    row["jaccard_vs_D1_pct"] = jaccard_rock_overlap(alloc_40_map[row["strategy"]], alloc_40_map["D1_WeatheringRate"])
                    row["jaccard_vs_D3_pct"] = jaccard_rock_overlap(alloc_40_map[row["strategy"]], alloc_40_map["D3_CostEff_Dollar"])
                else:
                    row["jaccard_vs_D1_pct"] = np.nan
                    row["jaccard_vs_D3_pct"] = np.nan

            # Export 2050 40.29 Mt grid selections for flagship & static
            if yr == 25 and sc_name in ("Unified_C4_Ann_Active95", "Unified_C4_Static"):
                tag = "ann" if "Ann" in sc_name else "static"
                grid_export[f"x1_{tag}"] = x1
                grid_export[f"net25_kg_t_{tag}"] = net_kg_t
                grid_export[f"cost25_usd_t_{tag}"] = np.where(np.isfinite(cost_co2_incl), cost_co2_incl, np.nan)
                for st_short, st_full in [("D1", "D1_WeatheringRate"), ("D2", "D2_CarbonEff_Rock"), ("D3", "D3_CostEff_Dollar")]:
                    grid_export[f"alloc40_{tag}_{st_short}_mt"] = alloc_40_map[st_full]

            # --- Experiment B: Iso-Cost ---
            # Anchor budget B* = D3 40.29 Mt expenditure (both incl. MRV and excl. MRV)
            b_star_incl = summ_40_map["D3_CostEff_Dollar"]["total_cost_musd"]
            b_star_excl = summ_40_map["D3_CostEff_Dollar"]["supply_cost_musd"]

            for cost_mode, incl_mrv, b_star in [
                ("Total_incl_GRI_MRV", True,  b_star_incl),
                ("Supply_excl_MRV",    False, b_star_excl),
            ]:
                b_list = [("B*_D3_40Mt", b_star, E.MNR_RES_MT)] + [
                    (f"${int(bm)}M (40Mt cap)", bm, E.MNR_RES_MT) for bm in fixed_cost_budgets_musd
                ] + [
                    (f"${int(bm)}M (uncapped)", bm, 1e6) for bm in (1000.0, 2000.0, 5000.0)
                ]
                star_res = {}
                for b_lbl, b_musd, rcap in b_list:
                    for st_name, ord_idx in orders:
                        summ, alloc_vec = allocate_iso_cost_detailed(
                            df, ord_idx, rock_cap_mt, net_kg_t, cost_ore_t, mrv, x1, xT, etaT,
                            b_musd, include_mrv_in_budget=incl_mrv, max_rock_mt=rcap
                        )
                        if b_lbl == "B*_D3_40Mt":
                            star_res[st_name] = summ
                        iso_cost_rows.append({
                            "scheme": sc_name, "horizon_yr": yr, "target_year": cal_yr,
                            "cost_basis": cost_mode, "budget_label": b_lbl,
                            "budget_musd": b_musd, "rock_cap_mt": rcap,
                            "strategy": st_name, **summ,
                        })

                # --- Experiment C: Exact LMDI Double-Penalty Decomposition at B* ---
                d1s = star_res["D1_WeatheringRate"]
                for alt_name in ("D2_CarbonEff_Rock", "D3_CostEff_Dollar"):
                    alts = star_res[alt_name]
                    eff_p, ton_p = lmdi_decompose(d1s["net_cdr_mt"], d1s["rock_mt"], alts["net_cdr_mt"], alts["rock_mt"])
                    tot_gap = alts["net_cdr_mt"] - d1s["net_cdr_mt"]
                    decomp_rows.append({
                        "scheme": sc_name, "horizon_yr": yr, "target_year": cal_yr,
                        "cost_basis": cost_mode, "budget_Bstar_musd": b_star,
                        "comparison": f"{alt_name}_vs_D1",
                        "D1_net_cdr_mt": d1s["net_cdr_mt"],
                        "Alt_net_cdr_mt": alts["net_cdr_mt"],
                        "D1_rock_mt": d1s["rock_mt"],
                        "Alt_rock_mt": alts["rock_mt"],
                        "total_gain_mt": tot_gap,
                        "rel_gain_pct": (tot_gap / d1s["net_cdr_mt"] * 100.0) if d1s["net_cdr_mt"] > 0 else np.nan,
                        "eff_gain_mt": eff_p,
                        "tonnage_logistics_gain_mt": ton_p,
                        "eff_share_pct": (eff_p / tot_gap * 100.0) if abs(tot_gap) > 1e-9 else np.nan,
                        "tonnage_share_pct": (ton_p / tot_gap * 100.0) if abs(tot_gap) > 1e-9 else np.nan,
                        "closure_err": abs((eff_p + ton_p) - tot_gap),
                    })

        # --- Annual Supply Cohorts (0.60 Mt/yr from 2025 to 2050 & 2100) using 75-yr ranking ---
        net75 = net_h_kg_t[75]
        c75 = np.where(net75 > 0, cost_ore_t / (net75 / 1000.0) + mrv, np.inf)
        v75 = np.where((net75 > 0) & np.isfinite(c75))[0]
        coh_orders = [
            ("D1_WeatheringRate", v75[np.argsort(-x1[v75], kind="mergesort")]),
            ("D2_CarbonEff_Rock", v75[np.argsort(-net75[v75], kind="mergesort")]),
            ("D3_CostEff_Dollar", v75[np.argsort(c75[v75], kind="mergesort")]),
        ]
        for ty in (2050, 2100):
            for st_name, o_idx in coh_orders:
                cr = run_annual_cohort_strategy(o_idx, rock_cap_mt, net_h_kg_t, cost_ore_t, mrv, E.USGS_PROD_MT_YR, E.MNR_RES_MT, ty)
                cohort_rows.append({"scheme": sc_name, "target_year": ty, "strategy": st_name, **cr})

    df_ir = pd.DataFrame(iso_rock_rows)
    df_ic = pd.DataFrame(iso_cost_rows)
    df_coh = pd.DataFrame(cohort_rows)
    df_dec = pd.DataFrame(decomp_rows)

    df_ir.to_csv(E.OUT_DIR / "siting_iso_rock_comparison.csv", index=False, encoding="utf-8-sig")
    df_ic.to_csv(E.OUT_DIR / "siting_iso_cost_comparison.csv", index=False, encoding="utf-8-sig")
    df_coh.to_csv(E.OUT_DIR / "siting_annual_cohorts.csv", index=False, encoding="utf-8-sig")
    df_dec.to_csv(E.OUT_DIR / "siting_double_penalty_decomposition.csv", index=False, encoding="utf-8-sig")
    grid_export.to_csv(E.OUT_DIR / "siting_grid_40Mt_2050.csv", index=False, encoding="utf-8-sig")

    print("=" * 105)
    print("TASK 3A: ISO-ROCK COMPARISON AT 40.29 Mt MNR RESERVES (Unified_C4_Ann_Active95 vs Unified_C4_Static)")
    print("=" * 105)
    sub_ir = df_ir[(df_ir["budget_label"] == "40.29 Mt (100% MNR)") &
                   (df_ir["scheme"].isin(["Unified_C4_Ann_Active95", "Unified_C4_Static"])) &
                   (df_ir["strategy"].isin(["D1_WeatheringRate", "D2_CarbonEff_Rock", "D3_CostEff_Dollar"]))]
    cols_ir = ["scheme", "target_year", "strategy", "net_cdr_mt", "net_cdr_kg_t_rock", "total_cost_musd",
               "weighted_cost_incl_mrv", "mean_soil_ph", "mean_haul_km", "mean_etaT", "north_share_pct", "jaccard_vs_D1_pct"]
    print(sub_ir[cols_ir].round(2).to_string(index=False))

    print("\n" + "=" * 105)
    print("TASK 3B: ISO-COST COMPARISON AT B* (Total incl. GRI MRV) & LMDI DOUBLE-PENALTY DECOMPOSITION")
    print("=" * 105)
    sub_dec = df_dec[(df_dec["cost_basis"] == "Total_incl_GRI_MRV") &
                     (df_dec["scheme"].isin(["Unified_C4_Ann_Active95", "Unified_C4_Static"]))]
    cols_dec = ["scheme", "target_year", "budget_Bstar_musd", "comparison", "D1_net_cdr_mt", "Alt_net_cdr_mt",
                "D1_rock_mt", "Alt_rock_mt", "total_gain_mt", "rel_gain_pct", "eff_gain_mt", "tonnage_logistics_gain_mt",
                "eff_share_pct", "tonnage_share_pct"]
    print(sub_dec[cols_dec].round(2).to_string(index=False))

    print("\n" + "=" * 105)
    print("TASK 3C: ANNUAL COHORTS (0.60 Mt/yr) — D1 vs D2 vs D3")
    print("=" * 105)
    print(df_coh[df_coh["scheme"].isin(["Unified_C4_Ann_Active95", "Unified_C4_Static"])].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
