"""Task 1 (Comment 1): Annual Time-Explicit Alkalinity Budget & Regional Crossover Audit.

Compares the frozen quasi-static C4-Static accounting against seven physically explicit
annual time-stepping alkalinity budgets (C4-Annual) across:
  - Hydrology: Rainfed baseline & C6 composite hydrology
  - Weathering rates: Conservative (P10), Central (median), Optimistic (P75)
  - Exchangeable acidity kinetics: Priority sequential (Seq) vs Exponential relaxation (Relax)
  - Flux sink duration: Fixed 5-yr window (Win5), Physical active dissolution (Active95),
    Smooth residual mineral weight (Residual), Full 75-yr flux-capped (FullFlux)
  - Dynamic pH buffering feedback coupled directly into annual alkalinity accounting (DynpH)
  - Loss cap sensitivity: uncapped (100% physical) vs matched 85% cap

Outputs saved under: data/revision_20261221/
  - annual_alkalinity_crossovers.csv
  - annual_alkalinity_trajectories.csv
  - annual_alkalinity_regional_75yr.csv
  - annual_alkalinity_ph_evolution.csv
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


def main() -> None:
    df, arr = E.load_master_dataset()
    area = arr["area"]
    reg = arr["region"]
    ph0 = arr["ph"]
    emis_t_ha = arr["emis100_t_ha"]

    m_sw = reg == "Southwest China"
    m_nc = reg == "North China"
    m_nw = reg == "Northwest China"

    kin_base = E.make_kinetics(n_h=0.40)

    # Test matrix of accounting methods
    methods = [
        # (label, budget_mode, dph_mode, loss_cap, description)
        ("C4_Static_cap85",         "static",             "none",               0.85, "Frozen 2026-12-18 quasi-static 75-yr average eta"),
        ("C4_Ann_Win5_Seq_cap100",  "ann_win5_seq",       "none",               1.00, "Annual explicit, 5-yr N/crop window, priority seq exch (uncapped)"),
        ("C4_Ann_Win5_Seq_cap85",   "ann_win5_seq",       "none",               0.85, "Annual explicit, 5-yr N/crop window, priority seq exch (85% cap)"),
        ("C4_Ann_Win5_Relax_cap100","ann_win5_relax",     "none",               1.00, "Annual explicit, 5-yr N/crop window, relax exch tau=2yr"),
        ("C4_Ann_Active95_Seq",     "ann_active95_seq",   "none",               1.00, "Annual explicit, active X<0.95 N/crop, priority seq exch"),
        ("C4_Ann_Active95_Relax",   "ann_active95_relax", "none",               1.00, "Annual explicit, active X<0.95 N/crop, relax exch tau=2yr"),
        ("C4_Ann_Residual_Seq",     "ann_residual_seq",   "none",               1.00, "Annual explicit, smooth (1-X) N/crop weight, priority seq exch"),
        ("C4_Ann_FullFlux_Seq",     "ann_fullflux_seq",   "none",               1.00, "Annual explicit, full 75-yr flux-capped N/crop, priority seq exch"),
        ("C4_Ann_Win5_DynpH",       "ann_win5_seq",       "buffered_realistic", 1.00, "Annual explicit, 5-yr window + dynamic pH buffering"),
        ("C4_Ann_Active95_DynpH",   "ann_active95_seq",   "buffered_realistic", 1.00, "Annual explicit, active X<0.95 + dynamic pH buffering"),
        ("C4_Ann_FullFlux_DynpH",   "ann_fullflux_seq",   "buffered_realistic", 1.00, "Annual explicit, full 75-yr flux-capped + dynamic pH buffering"),
    ]

    cross_rows = []
    traj_rows = []
    reg75_rows = []
    ph_evol_rows = []

    for hydro_lbl, f_ht in [("Rainfed", arr["f_ht_rainfed"]), ("C6_Composite", arr["f_ht_c6"])]:
        for rate_lbl in ("conservative", "central", "optimistic"):
            rf = E.A.FIELD_RATE_SCENARIOS[rate_lbl]

            # Precompute dissolution trajectories for none vs buffered_realistic pH
            traj_cache = {}
            for dph_m in ("none", "buffered_realistic"):
                traj_cache[dph_m] = E.compute_dissolution_trajectory(
                    ph0, arr["t_ann_k"], f_ht, rf, kin_base, p80_um=100.0, years=75, dph_mode=dph_m
                )

            for m_lbl, b_mode, dph_m, l_cap, desc in methods:
                X_h, ph_h = traj_cache[dph_m]
                bud = E.simulate_alkalinity_budget(
                    X_h, ph_h, arr, mode=b_mode, loss_cap=l_cap
                )
                max_mb_err = float(np.max(bud["mass_balance_err"]))
                assert max_mb_err < 1e-8, f"Mass balance error {max_mb_err} in {m_lbl}"

                # Signed and zero-clipped net CDR [t CO2/ha], shape (76, N)
                net_clip = E.net_cdr_from_budget(bud["cum_alk_eff"], emis_t_ha[None, :], clip_zero=True)
                net_signed = E.net_cdr_from_budget(bud["cum_alk_eff"], emis_t_ha[None, :], clip_zero=False)

                # Regional trajectories (area-weighted)
                reg_net_clip = {}
                reg_net_signed = {}
                reg_eta = {}
                for r_name in E.REG_ORDER:
                    mr = reg == r_name
                    w = area[mr]
                    reg_net_clip[r_name] = np.average(net_clip[:, mr], axis=1, weights=w)
                    reg_net_signed[r_name] = np.average(net_signed[:, mr], axis=1, weights=w)
                    reg_eta[r_name] = np.average(bud["eta_cum"][:, mr], axis=1, weights=w)

                # Crossover years (using both clipped-at-0 grid net and signed grid net to verify invariance)
                diff_nc_clip = reg_net_clip["North China"] - reg_net_clip["Southwest China"]
                diff_nw_clip = reg_net_clip["Northwest China"] - reg_net_clip["Southwest China"]
                diff_nc_sign = reg_net_signed["North China"] - reg_net_signed["Southwest China"]
                t_nc, cy_nc = E.find_crossover_year(diff_nc_clip)
                t_nw, cy_nw = E.find_crossover_year(diff_nw_clip)
                t_nc_s, cy_nc_s = E.find_crossover_year(diff_nc_sign)

                # SW carbon payback year (first year SW signed net > 0)
                sw_pos = np.where(reg_net_signed["Southwest China"][1:] > 0)[0]
                sw_payback = int(sw_pos[0] + 1) if len(sw_pos) > 0 else np.nan
                nc_pos = np.where(reg_net_signed["North China"][1:] > 0)[0]
                nc_payback = int(nc_pos[0] + 1) if len(nc_pos) > 0 else np.nan

                nat75_gt = float((net_clip[75] * area).sum() / 1e9)
                nat25_gt = float((net_clip[25] * area).sum() / 1e9)
                nat5_gt = float((net_clip[5] * area).sum() / 1e9)

                # 75-yr regional ranking string
                r75_map = {E.REG_SHORT[r]: float(reg_net_clip[r][75]) for r in E.REG_ORDER}
                rank75 = ">".join(sorted(r75_map, key=lambda k: r75_map[k], reverse=True))

                cross_rows.append({
                    "hydrology": hydro_lbl,
                    "rate_tier": rate_lbl,
                    "method": m_lbl,
                    "budget_mode": b_mode,
                    "dph_mode": dph_m,
                    "loss_cap": l_cap,
                    "max_mb_err": max_mb_err,
                    "NC_gt_SW_yr": t_nc,
                    "NC_gt_SW_cal": cy_nc,
                    "NC_gt_SW_cal_signed": cy_nc_s,
                    "NW_gt_SW_yr": t_nw,
                    "NW_gt_SW_cal": cy_nw,
                    "SW_payback_yr": sw_payback,
                    "NC_payback_yr": nc_payback,
                    "SW_1yr_t_ha": float(reg_net_clip["Southwest China"][1]),
                    "NC_1yr_t_ha": float(reg_net_clip["North China"][1]),
                    "SW_5yr_t_ha": float(reg_net_clip["Southwest China"][5]),
                    "NC_5yr_t_ha": float(reg_net_clip["North China"][5]),
                    "SW_25yr_t_ha": float(reg_net_clip["Southwest China"][25]),
                    "NC_25yr_t_ha": float(reg_net_clip["North China"][25]),
                    "SW_75yr_t_ha": float(reg_net_clip["Southwest China"][75]),
                    "NC_75yr_t_ha": float(reg_net_clip["North China"][75]),
                    "NW_75yr_t_ha": float(reg_net_clip["Northwest China"][75]),
                    "SW_eta_1yr": float(reg_eta["Southwest China"][1]),
                    "SW_eta_5yr": float(reg_eta["Southwest China"][5]),
                    "SW_eta_75yr": float(reg_eta["Southwest China"][75]),
                    "NC_eta_75yr": float(reg_eta["North China"][75]),
                    "NW_eta_75yr": float(reg_eta["Northwest China"][75]),
                    "nat_5yr_Gt": nat5_gt,
                    "nat_25yr_Gt": nat25_gt,
                    "nat_75yr_Gt": nat75_gt,
                    "rank_75yr": rank75,
                })

                # Save full annual trajectories for central rate
                if rate_lbl == "central":
                    for r_name in E.REG_ORDER:
                        mr = reg == r_name
                        w = area[mr]
                        reg75_rows.append({
                            "hydrology": hydro_lbl,
                            "method": m_lbl,
                            "region": r_name,
                            "reg_short": E.REG_SHORT[r_name],
                            "net_1yr_t_ha": float(reg_net_clip[r_name][1]),
                            "net_5yr_t_ha": float(reg_net_clip[r_name][5]),
                            "net_25yr_t_ha": float(reg_net_clip[r_name][25]),
                            "net_75yr_t_ha": float(reg_net_clip[r_name][75]),
                            "eta_1yr": float(reg_eta[r_name][1]),
                            "eta_5yr": float(reg_eta[r_name][5]),
                            "eta_25yr": float(reg_eta[r_name][25]),
                            "eta_75yr": float(reg_eta[r_name][75]),
                            "sink_exch_kmolc": float(np.average(bud["sink_exch_tot"][mr], weights=w)),
                            "sink_nfer_kmolc": float(np.average(bud["sink_nfer_tot"][mr], weights=w)),
                            "sink_crop_kmolc": float(np.average(bud["sink_crop_tot"][mr], weights=w)),
                            "total_75yr_Mt": float((net_clip[75, mr] * w).sum() / 1e6),
                        })

                    if m_lbl in ("C4_Static_cap85", "C4_Ann_Win5_Seq_cap100", "C4_Ann_Win5_Relax_cap100",
                                 "C4_Ann_Active95_Seq", "C4_Ann_Residual_Seq", "C4_Ann_FullFlux_Seq",
                                 "C4_Ann_Active95_DynpH"):
                        for t in range(1, 76):
                            traj_rows.append({
                                "hydrology": hydro_lbl,
                                "method": m_lbl,
                                "horizon_yr": t,
                                "calendar_year": 2025 + t,
                                "SW_net_t_ha": float(reg_net_clip["Southwest China"][t]),
                                "NC_net_t_ha": float(reg_net_clip["North China"][t]),
                                "NW_net_t_ha": float(reg_net_clip["Northwest China"][t]),
                                "NE_net_t_ha": float(reg_net_clip["Northeast China"][t]),
                                "EC_net_t_ha": float(reg_net_clip["East China"][t]),
                                "SC_net_t_ha": float(reg_net_clip["Central and South China"][t]),
                                "NC_minus_SW": float(diff_nc_clip[t]),
                                "NW_minus_SW": float(diff_nw_clip[t]),
                                "SW_eta_cum": float(reg_eta["Southwest China"][t]),
                                "NC_eta_cum": float(reg_eta["North China"][t]),
                                "NW_eta_cum": float(reg_eta["Northwest China"][t]),
                            })

                    # pH-class evolution for C6 composite
                    if hydro_lbl == "C6_Composite" and m_lbl in ("C4_Static_cap85", "C4_Ann_Win5_Seq_cap100", "C4_Ann_Active95_Seq", "C4_Ann_FullFlux_Seq"):
                        ph_bins = [
                            ("<5.5", ph0 < 5.5),
                            ("5.5-6.5", (ph0 >= 5.5) & (ph0 < 6.5)),
                            ("6.5-7.5", (ph0 >= 6.5) & (ph0 <= 7.5)),
                            (">7.5", ph0 > 7.5),
                        ]
                        for b_lbl, mb in ph_bins:
                            w = area[mb]
                            for t in (1, 2, 3, 5, 10, 25, 50, 75):
                                ph_evol_rows.append({
                                    "method": m_lbl,
                                    "ph_bin": b_lbl,
                                    "horizon_yr": t,
                                    "eta_cum": float(np.average(bud["eta_cum"][t, mb], weights=w)),
                                    "exch_rem_kmolc": float(np.average(bud["exch_rem_hist"][t, mb], weights=w)),
                                    "net_t_ha": float(np.average(net_clip[t, mb], weights=w)),
                                })

    df_cross = pd.DataFrame(cross_rows)
    df_traj = pd.DataFrame(traj_rows)
    df_reg75 = pd.DataFrame(reg75_rows)
    df_ph = pd.DataFrame(ph_evol_rows)

    df_cross.to_csv(E.OUT_DIR / "annual_alkalinity_crossovers.csv", index=False, encoding="utf-8-sig")
    df_traj.to_csv(E.OUT_DIR / "annual_alkalinity_trajectories.csv", index=False, encoding="utf-8-sig")
    df_reg75.to_csv(E.OUT_DIR / "annual_alkalinity_regional_75yr.csv", index=False, encoding="utf-8-sig")
    df_ph.to_csv(E.OUT_DIR / "annual_alkalinity_ph_evolution.csv", index=False, encoding="utf-8-sig")

    print("=" * 100)
    print("TASK 1 SUMMARY: CENTRAL RATE — STATIC vs ANNUAL TIME-EXPLICIT ALKALINITY BUDGETS")
    print("=" * 100)
    sub = df_cross[df_cross["rate_tier"] == "central"]
    cols = ["hydrology", "method", "NC_gt_SW_cal", "NW_gt_SW_cal", "SW_eta_1yr", "SW_eta_75yr",
            "NC_eta_75yr", "SW_75yr_t_ha", "NC_75yr_t_ha", "NW_75yr_t_ha", "nat_75yr_Gt", "rank_75yr"]
    print(sub[cols].round(3).to_string(index=False))

    print("\n" + "=" * 100)
    print("TASK 1 SUMMARY: ALL RATES (C6 COMPOSITE)")
    print("=" * 100)
    sub2 = df_cross[(df_cross["hydrology"] == "C6_Composite") &
                    (df_cross["method"].isin(["C4_Static_cap85", "C4_Ann_Win5_Seq_cap100", "C4_Ann_Win5_Relax_cap100",
                                              "C4_Ann_Active95_Seq", "C4_Ann_Residual_Seq", "C4_Ann_FullFlux_Seq",
                                              "C4_Ann_Active95_DynpH"]))]
    print(sub2[["rate_tier", "method", "NC_gt_SW_cal", "NW_gt_SW_cal", "SW_75yr_t_ha", "NC_75yr_t_ha", "nat_75yr_Gt", "rank_75yr"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
