"""Items 1-3 (1128 enhancement):
  Item 1: 20-grain-size P80 sweep (2-2000 um) with 4-stage emissions/cost breakdown.
  Item 2: Decoupling particle size from dry/wet application cost (S1, S2, S3, S4).
  Item 3: Multi-horizon P80 optimization (1, 5, 10, 25, 50, 75 yr) x soil moisture x regions.

Strictly read-only on parent code/data; all outputs written under 1128/data/.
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
OUT_ROOT = _CP.ROOT
OUT_DATA = _CP.AUDIT_DATA_DIR
BASE = _CP.ROOT
_CP.ensure_import_paths()

import assumptions as A  # noqa: E402
import erw_model as M  # noqa: E402

OUT_DATA.mkdir(parents=True, exist_ok=True)

P80_20 = (
    2, 5, 10, 20, 30, 40, 50, 60, 75, 90,
    100, 125, 150, 200, 300, 500, 750, 1000, 1500, 2000,
)
HORIZONS = (1, 5, 10, 25, 50, 75)

# Application cost scenarios (S1-S4)
APP_COST_SCENARIOS = {
    "S1_original_100": ("threshold", 100.0),
    "S2_uniform_dry": ("uniform", M.PRICE_APPLICATION_COARSE),   # 5.833 $/t
    "S3_uniform_wet": ("uniform", M.PRICE_APPLICATION_FINE),     # 14.582 $/t
    "S4_thresh_50": ("threshold", 50.0),
    "S4_thresh_75": ("threshold", 75.0),
    "S4_thresh_150": ("threshold", 150.0),
}


def app_cost_for_scenario(p80_um: float, mode: str, val: float) -> float:
    if mode == "uniform":
        return float(val)
    return M.PRICE_APPLICATION_FINE if p80_um < val else M.PRICE_APPLICATION_COARSE


def load_viable_grid() -> pd.DataFrame:
    df = pd.read_csv(_CP.INPUTS_DIR / "grid_master.csv")
    v = df.loc[df["viable"].astype(bool)].copy().reset_index(drop=True)
    return v


def compute_grid_metrics(
    vgrid: pd.DataFrame,
    p80_list: tuple[int, ...],
    horizon_yr: float,
    pathway: int,
    rate_factor: float,
    app_mode: str = "threshold",
    app_val: float = 100.0,
    rock_price: float = A.ROCK_PRICE_USD_T,
    material_key: str = "wollastonite_w694",
    use_moisture: bool = True,
) -> dict[str, np.ndarray]:
    """Vectorized evaluation over (N_grids, N_sizes) for fast multi-scenario sweeps."""
    mat = M.MATERIALS[material_key]
    uwp = M.CARBONATION_KG_PER_T[material_key] * M.PATHWAY_RATIO[pathway]
    rate = M.effective_bet_rate(
        mat.kinetics, vgrid, rate_factor=rate_factor, use_moisture=use_moisture
    )
    ef = vgrid["elec_ef_2022_kg_kwh"].to_numpy(dtype=float)
    elec = vgrid["electricity_price_usd_mwh"].to_numpy(dtype=float)
    diesel = vgrid["diesel_usd_l"].to_numpy(dtype=float)
    dist = vgrid["wollastonite_haul_km"].to_numpy(dtype=float)

    n_g = len(vgrid)
    n_s = len(p80_list)
    dissolved = np.empty((n_g, n_s), dtype=float)
    gross = np.empty((n_g, n_s), dtype=float)
    emis_total = np.empty((n_g, n_s), dtype=float)
    emis_mining = np.empty((n_g, n_s), dtype=float)
    emis_grind = np.empty((n_g, n_s), dtype=float)
    emis_trans = np.empty((n_g, n_s), dtype=float)
    emis_app = np.empty((n_g, n_s), dtype=float)
    cost_total = np.empty((n_g, n_s), dtype=float)
    cost_mining = np.empty((n_g, n_s), dtype=float)
    cost_grind = np.empty((n_g, n_s), dtype=float)
    cost_trans = np.empty((n_g, n_s), dtype=float)
    cost_app = np.empty((n_g, n_s), dtype=float)

    app_l = M.APPLICATION_DIESEL_KWH_T * 3.6 / M.LHV_DIESEL_MJ_L
    c_trans_vec = M.transport_cost_per_km_t() * dist

    for j, p80 in enumerate(p80_list):
        x = M.dissolved_fraction(rate, horizon_yr, mat, float(p80))
        em = M.process_emissions_kg_t(float(p80), mat, ef, dist)
        grind_kwh = M.CRUSHING_KWH_T + M.grinding_energy_kwh_t(float(p80), mat.work_index)
        c_grind = grind_kwh * elec / 1000.0
        c_app = app_cost_for_scenario(float(p80), app_mode, app_val) + app_l * diesel
        c_mine = np.full(n_g, rock_price, dtype=float)

        dissolved[:, j] = x
        gross[:, j] = uwp * x
        emis_mining[:, j] = em["mining"]
        emis_grind[:, j] = em["crushing_grinding"]
        emis_trans[:, j] = em["transport"]
        emis_app[:, j] = em["application"]
        emis_total[:, j] = em["total"]
        cost_mining[:, j] = c_mine
        cost_grind[:, j] = c_grind
        cost_trans[:, j] = c_trans_vec
        cost_app[:, j] = c_app
        cost_total[:, j] = c_mine + c_grind + c_trans_vec + c_app

    net_kg_t = gross - emis_total
    eff = np.where(gross > 0, net_kg_t / gross, np.nan)
    cost_t_co2 = np.where(net_kg_t > 0, cost_total / (net_kg_t / 1000.0), np.nan)
    net_t_ha = net_kg_t / 1000.0 * M.APPLICATION_T_PER_HA

    return {
        "dissolved": dissolved,
        "gross_kg_t": gross,
        "emis_total": emis_total,
        "emis_mining": emis_mining,
        "emis_grind": emis_grind,
        "emis_trans": emis_trans,
        "emis_app": emis_app,
        "cost_total": cost_total,
        "cost_mining": cost_mining,
        "cost_grind": cost_grind,
        "cost_trans": cost_trans,
        "cost_app": cost_app,
        "net_kg_t": net_kg_t,
        "eff": eff,
        "cost_t_co2": cost_t_co2,
        "net_t_ha": net_t_ha,
    }


def summarize_fixed_size(
    vgrid: pd.DataFrame, res: dict[str, np.ndarray], p80_list: tuple[int, ...], meta: dict
) -> list[dict]:
    """Area-weighted & NCDR-weighted national summary for each fixed P80."""
    area = vgrid["cropland_ha"].to_numpy(dtype=float)
    total_area = area.sum()
    rows = []
    for j, p80 in enumerate(p80_list):
        net_kg = res["net_kg_t"][:, j]
        pos = net_kg > 0
        pos_area = area[pos].sum()
        ncdr_t = res["net_t_ha"][:, j] * area  # t CO2 per grid
        pos_ncdr_sum = ncdr_t[pos].sum()
        w_cost = (
            (res["cost_t_co2"][pos, j] * ncdr_t[pos]).sum() / pos_ncdr_sum
            if pos_ncdr_sum > 0 else np.nan
        )
        rows.append({
            **meta,
            "p80_um": p80,
            "positive_grids": int(pos.sum()),
            "positive_area_share": pos_area / total_area,
            "mean_dissolved": float(np.average(res["dissolved"][:, j], weights=area)),
            "mean_gross_kg_t": float(np.average(res["gross_kg_t"][:, j], weights=area)),
            "mean_emis_total_kg_t": float(np.average(res["emis_total"][:, j], weights=area)),
            "mean_emis_mining_kg_t": float(np.average(res["emis_mining"][:, j], weights=area)),
            "mean_emis_grind_kg_t": float(np.average(res["emis_grind"][:, j], weights=area)),
            "mean_emis_trans_kg_t": float(np.average(res["emis_trans"][:, j], weights=area)),
            "mean_emis_app_kg_t": float(np.average(res["emis_app"][:, j], weights=area)),
            "mean_net_kg_t_all": float(np.average(net_kg, weights=area)),
            "mean_net_kg_t_pos": float(np.average(net_kg[pos], weights=area[pos])) if pos_area > 0 else np.nan,
            "mean_eff_pos": float(np.average(res["eff"][pos, j], weights=area[pos])) if pos_area > 0 else np.nan,
            "mean_cost_rock_usd_t": float(np.average(res["cost_total"][:, j], weights=area)),
            "mean_cost_mining_usd_t": float(np.average(res["cost_mining"][:, j], weights=area)),
            "mean_cost_grind_usd_t": float(np.average(res["cost_grind"][:, j], weights=area)),
            "mean_cost_trans_usd_t": float(np.average(res["cost_trans"][:, j], weights=area)),
            "mean_cost_app_usd_t": float(np.average(res["cost_app"][:, j], weights=area)),
            "national_net_gt_co2_pos": pos_ncdr_sum / 1e9,
            "weighted_cost_usd_t_co2": float(w_cost),
        })
    return rows


def optimize_grid_p80(
    vgrid: pd.DataFrame, res: dict[str, np.ndarray], p80_list: tuple[int, ...],
    allowed_indices: list[int] | None = None
) -> tuple[pd.DataFrame, dict]:
    """Pick cost-minimizing P80 (with NCDR > 0) per grid."""
    idx = np.arange(len(p80_list)) if allowed_indices is None else np.array(allowed_indices)
    cost_sub = res["cost_t_co2"][:, idx]
    # Replace NaN with +inf so argmin finds minimum valid cost
    cost_fill = np.where(np.isfinite(cost_sub), cost_sub, np.inf)
    best_local = np.argmin(cost_fill, axis=1)
    best_cost = cost_fill[np.arange(len(vgrid)), best_local]
    valid = np.isfinite(best_cost)
    best_j = idx[best_local]

    p80_arr = np.array(p80_list, dtype=float)
    g_idx = np.arange(len(vgrid))
    dep = pd.DataFrame({
        "grid_id": vgrid["grid_id"].to_numpy(),
        "province": vgrid["province"].to_numpy(),
        "region": vgrid["region"].to_numpy(),
        "cropland_ha": vgrid["cropland_ha"].to_numpy(dtype=float),
        "f_hydro_thermal_a15": vgrid["f_hydro_thermal_a15"].to_numpy(dtype=float),
        "soil_ph": vgrid["pH_alternative_HWSD_D1"].to_numpy(dtype=float),
        "valid_pos": valid,
        "opt_p80_um": np.where(valid, p80_arr[best_j], np.nan),
        "dissolved": np.where(valid, res["dissolved"][g_idx, best_j], np.nan),
        "gross_kg_t": np.where(valid, res["gross_kg_t"][g_idx, best_j], np.nan),
        "emis_kg_t": np.where(valid, res["emis_total"][g_idx, best_j], np.nan),
        "net_kg_t": np.where(valid, res["net_kg_t"][g_idx, best_j], np.nan),
        "net_t_ha": np.where(valid, res["net_t_ha"][g_idx, best_j], np.nan),
        "cost_usd_t_rock": np.where(valid, res["cost_total"][g_idx, best_j], np.nan),
        "cost_usd_t_co2": np.where(valid, best_cost, np.nan),
    })

    total_area = dep["cropland_ha"].sum()
    pos = dep.loc[dep["valid_pos"]]
    pos_area = pos["cropland_ha"].sum()
    pot_t = (pos["net_t_ha"] * pos["cropland_ha"]).sum()
    w_cost = (pos["cost_usd_t_co2"] * pos["net_t_ha"] * pos["cropland_ha"]).sum() / pot_t if pot_t > 0 else np.nan

    # Dominant P80 and area-weighted median/mean P80
    shares = (pos.groupby("opt_p80_um")["cropland_ha"].sum() / pos_area).to_dict() if pos_area > 0 else {}
    dom_p80 = max(shares, key=shares.get) if shares else np.nan
    # Weighted median P80
    if pos_area > 0:
        s_ord = pos.sort_values("opt_p80_um")
        cw = s_ord["cropland_ha"].cumsum() / pos_area
        med_p80 = float(s_ord.loc[cw >= 0.5, "opt_p80_um"].iloc[0])
        mean_p80 = float(np.average(pos["opt_p80_um"], weights=pos["cropland_ha"]))
        mean_diss = float(np.average(pos["dissolved"], weights=pos["cropland_ha"]))
    else:
        med_p80, mean_p80, mean_diss = np.nan, np.nan, np.nan

    summ = {
        "positive_grids": int(len(pos)),
        "positive_area_mha": pos_area / 1e6,
        "positive_area_share": pos_area / total_area,
        "potential_gt_co2": pot_t / 1e9,
        "weighted_cost_usd_t_co2": float(w_cost),
        "mean_dissolved": mean_diss,
        "dominant_p80_um": dom_p80,
        "dominant_p80_share": shares.get(dom_p80, 0.0) if np.isfinite(dom_p80) else 0.0,
        "area_weighted_mean_p80_um": mean_p80,
        "area_weighted_median_p80_um": med_p80,
        "share_le_50um": sum(v for k, v in shares.items() if k <= 50),
        "share_50_to_150um": sum(v for k, v in shares.items() if 50 <= k <= 150),
        "share_eq_100um": shares.get(100.0, 0.0),
        "share_gt_100um": sum(v for k, v in shares.items() if k > 100),
        "shares_dict": shares,
    }
    return dep, summ


def main() -> None:
    vgrid = load_viable_grid()
    print(f"Loaded {len(vgrid)} viable grids, net cropland {vgrid['cropland_ha'].sum()/1e6:.2f} Mha")

    # ------------------------------------------------------------------
    # ITEM 1: 20-grain-size sweep (75 yr, S1 original cost, P2 & P1, Central & Conservative)
    # ------------------------------------------------------------------
    item1_rows = []
    for pathway in (2, 1):
        for tier in ("central", "conservative"):
            rf = A.FIELD_RATE_SCENARIOS[tier]
            res = compute_grid_metrics(vgrid, P80_20, 75.0, pathway, rf, "threshold", 100.0)
            item1_rows.extend(summarize_fixed_size(vgrid, res, P80_20, {
                "pathway": f"Pathway_{pathway}",
                "rate_tier": tier,
                "f_meta": rf,
                "horizon_yr": 75,
                "app_scenario": "S1_original_100",
            }))
    df_item1 = pd.DataFrame(item1_rows)
    df_item1.to_csv(_CP.OUTPUTS_DIR / "size_sweep_20.csv", index=False, encoding="utf-8-sig")
    print("[Item 1] Saved size_sweep_20.csv:", len(df_item1), "rows")

    # ------------------------------------------------------------------
    # ITEM 2: Decoupling particle size & dry/wet application cost (S1-S4)
    # ------------------------------------------------------------------
    item2_sweep_rows = []
    item2_nat_rows = []
    item2_share_rows = []
    idx_le100 = [i for i, p in enumerate(P80_20) if p <= 100]
    idx_cee4 = [P80_20.index(p) for p in (10, 20, 50, 100)]

    for pathway in (2, 1):
        for tier in ("central", "conservative"):
            rf = A.FIELD_RATE_SCENARIOS[tier]
            for sc_name, (mode, val) in APP_COST_SCENARIOS.items():
                res = compute_grid_metrics(vgrid, P80_20, 75.0, pathway, rf, mode, val)
                # Fixed-size sweep
                sw = summarize_fixed_size(vgrid, res, P80_20, {
                    "pathway": f"Pathway_{pathway}",
                    "rate_tier": tier,
                    "app_scenario": sc_name,
                })
                item2_sweep_rows.extend(sw)
                sw_df = pd.DataFrame(sw)
                best_fixed = sw_df.loc[sw_df["weighted_cost_usd_t_co2"].idxmin()]

                # Grid-level optimization under 3 candidate pools: full 20, <=100, original 4
                for pool_name, allowed in (
                    ("all_20_sizes", None),
                    ("sizes_le_100um", idx_le100),
                    ("cee_4_sizes", idx_cee4),
                ):
                    _, summ = optimize_grid_p80(vgrid, res, P80_20, allowed_indices=allowed)
                    shares = summ.pop("shares_dict")
                    item2_nat_rows.append({
                        "pathway": f"Pathway_{pathway}",
                        "rate_tier": tier,
                        "app_scenario": sc_name,
                        "candidate_pool": pool_name,
                        "best_uniform_p80_um": float(best_fixed["p80_um"]),
                        "best_uniform_cost_usd_t_co2": float(best_fixed["weighted_cost_usd_t_co2"]),
                        "best_uniform_gt_co2": float(best_fixed["national_net_gt_co2_pos"]),
                        **summ,
                    })
                    if pool_name == "all_20_sizes":
                        for p_k, sh_v in sorted(shares.items()):
                            item2_share_rows.append({
                                "pathway": f"Pathway_{pathway}",
                                "rate_tier": tier,
                                "app_scenario": sc_name,
                                "p80_um": p_k,
                                "area_share": sh_v,
                            })

    pd.DataFrame(item2_sweep_rows).to_csv(_CP.OUTPUTS_DIR / "cost_decoupling_sweep.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(item2_nat_rows).to_csv(_CP.OUTPUTS_DIR / "item2_cost_decoupling_national.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(item2_share_rows).to_csv(_CP.OUTPUTS_DIR / "item2_cost_decoupling_p80_shares.csv", index=False, encoding="utf-8-sig")
    print("[Item 2] Saved item2_cost_decoupling_*.csv")

    # ------------------------------------------------------------------
    # ITEM 3: Multi-horizon P80 optimization (1, 5, 10, 25, 50, 75 yr)
    # ------------------------------------------------------------------
    # Classify grids into 4 moisture-thermal quartiles based on f_hydro_thermal_a15
    q_edges = np.quantile(vgrid["f_hydro_thermal_a15"], [0.0, 0.25, 0.50, 0.75, 1.0])
    q_labels = [
        f"Q1_Dry ({q_edges[0]:.2f}-{q_edges[1]:.2f})",
        f"Q2_Subhumid ({q_edges[1]:.2f}-{q_edges[2]:.2f})",
        f"Q3_Humid ({q_edges[2]:.2f}-{q_edges[3]:.2f})",
        f"Q4_Wet ({q_edges[3]:.2f}-{q_edges[4]:.2f})",
    ]
    vgrid["moisture_quartile"] = pd.cut(
        vgrid["f_hydro_thermal_a15"], bins=q_edges, labels=q_labels, include_lowest=True
    ).astype(str)

    item3_nat = []
    item3_reg = []
    item3_moist = []
    item3_grid_frames = []

    for pathway in (2, 1):
        for tier in ("central", "conservative"):
            rf = A.FIELD_RATE_SCENARIOS[tier]
            for sc_name in ("S1_original_100", "S2_uniform_dry"):
                mode, val = APP_COST_SCENARIOS[sc_name]
                for yr in HORIZONS:
                    res = compute_grid_metrics(vgrid, P80_20, float(yr), pathway, rf, mode, val)
                    dep, summ = optimize_grid_p80(vgrid, res, P80_20, allowed_indices=None)
                    dep["moisture_quartile"] = vgrid["moisture_quartile"].to_numpy()
                    summ.pop("shares_dict")
                    item3_nat.append({
                        "pathway": f"Pathway_{pathway}",
                        "rate_tier": tier,
                        "app_scenario": sc_name,
                        "horizon_yr": yr,
                        **summ,
                    })

                    # Regional breakdown
                    for reg, grp in dep.groupby("region"):
                        tot_a = grp["cropland_ha"].sum()
                        pos = grp.loc[grp["valid_pos"]]
                        pos_a = pos["cropland_ha"].sum()
                        pot_t = (pos["net_t_ha"] * pos["cropland_ha"]).sum()
                        wc = (pos["cost_usd_t_co2"] * pos["net_t_ha"] * pos["cropland_ha"]).sum() / pot_t if pot_t > 0 else np.nan
                        sh = (pos.groupby("opt_p80_um")["cropland_ha"].sum() / pos_a).to_dict() if pos_a > 0 else {}
                        dom_p = max(sh, key=sh.get) if sh else np.nan
                        if pos_a > 0:
                            so = pos.sort_values("opt_p80_um")
                            med_p = float(so.loc[(so["cropland_ha"].cumsum() / pos_a) >= 0.5, "opt_p80_um"].iloc[0])
                            mean_p = float(np.average(pos["opt_p80_um"], weights=pos["cropland_ha"]))
                            mean_d = float(np.average(pos["dissolved"], weights=pos["cropland_ha"]))
                        else:
                            med_p, mean_p, mean_d = np.nan, np.nan, np.nan
                        item3_reg.append({
                            "pathway": f"Pathway_{pathway}",
                            "rate_tier": tier,
                            "app_scenario": sc_name,
                            "horizon_yr": yr,
                            "region": reg,
                            "positive_area_share": pos_a / tot_a if tot_a > 0 else np.nan,
                            "potential_mt_co2": pot_t / 1e6,
                            "weighted_cost_usd_t_co2": float(wc),
                            "mean_dissolved": mean_d,
                            "dominant_p80_um": dom_p,
                            "dominant_p80_share": sh.get(dom_p, 0.0) if np.isfinite(dom_p) else 0.0,
                            "area_weighted_mean_p80_um": mean_p,
                            "area_weighted_median_p80_um": med_p,
                        })

                    # Soil moisture quartile breakdown
                    for mq, grp in dep.groupby("moisture_quartile"):
                        tot_a = grp["cropland_ha"].sum()
                        pos = grp.loc[grp["valid_pos"]]
                        pos_a = pos["cropland_ha"].sum()
                        pot_t = (pos["net_t_ha"] * pos["cropland_ha"]).sum()
                        wc = (pos["cost_usd_t_co2"] * pos["net_t_ha"] * pos["cropland_ha"]).sum() / pot_t if pot_t > 0 else np.nan
                        sh = (pos.groupby("opt_p80_um")["cropland_ha"].sum() / pos_a).to_dict() if pos_a > 0 else {}
                        dom_p = max(sh, key=sh.get) if sh else np.nan
                        if pos_a > 0:
                            so = pos.sort_values("opt_p80_um")
                            med_p = float(so.loc[(so["cropland_ha"].cumsum() / pos_a) >= 0.5, "opt_p80_um"].iloc[0])
                            mean_p = float(np.average(pos["opt_p80_um"], weights=pos["cropland_ha"]))
                            mean_d = float(np.average(pos["dissolved"], weights=pos["cropland_ha"]))
                        else:
                            med_p, mean_p, mean_d = np.nan, np.nan, np.nan
                        item3_moist.append({
                            "pathway": f"Pathway_{pathway}",
                            "rate_tier": tier,
                            "app_scenario": sc_name,
                            "horizon_yr": yr,
                            "moisture_quartile": mq,
                            "positive_area_share": pos_a / tot_a if tot_a > 0 else np.nan,
                            "potential_mt_co2": pot_t / 1e6,
                            "weighted_cost_usd_t_co2": float(wc),
                            "mean_dissolved": mean_d,
                            "dominant_p80_um": dom_p,
                            "dominant_p80_share": sh.get(dom_p, 0.0) if np.isfinite(dom_p) else 0.0,
                            "area_weighted_mean_p80_um": mean_p,
                            "area_weighted_median_p80_um": med_p,
                        })

                    # Save grid-level optimal P80 for Pathway 2 Central (S1 & S2)
                    if pathway == 2 and tier == "central":
                        sub_g = dep[["grid_id", "region", "cropland_ha", "f_hydro_thermal_a15",
                                     "valid_pos", "opt_p80_um", "dissolved", "net_t_ha", "cost_usd_t_co2"]].copy()
                        sub_g["app_scenario"] = sc_name
                        sub_g["horizon_yr"] = yr
                        item3_grid_frames.append(sub_g)

    pd.DataFrame(item3_nat).to_csv(_CP.OUTPUTS_DIR / "horizon_national.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(item3_reg).to_csv(_CP.OUTPUTS_DIR / "horizon_regional.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(item3_moist).to_csv(_CP.OUTPUTS_DIR / "item3_horizon_moisture.csv", index=False, encoding="utf-8-sig")
    pd.concat(item3_grid_frames, ignore_index=True).to_csv(
        _CP.OUTPUTS_DIR / "horizon_grid_opt_p80.csv", index=False, encoding="utf-8-sig"
    )
    print("[Item 3] Saved item3_horizon_*.csv")


if __name__ == "__main__":
    main()
