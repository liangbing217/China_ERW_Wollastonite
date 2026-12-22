"""Item 5 (1128 enhancement):
  Effective carbon removal accounting & pH feedback scenario parameterization.
  - 5A: Non-carbonic acid weathering discount f_acid = 0%, 15%, 30% (Pathway 1 & Pathway 2).
  - 5B: pH-dependent effective CDR stoichiometry eta_eff(pH) [mol CO2 / mol Ca], anchored to
        Su et al. (2026, ES&T) column charge-balance & direct IC measurements + Fig. 7 literature
        synthesis (avoiding double-discounting on Pathway 2). Evaluates whether high-weathering
        regions also achieve high effective CDR (spatial decoupling test).
  - 5C: pH feedback sensitivity (delta_pH = 0, 0.3, 0.5, 1.0) across 1, 5, 10, 25, 50, 75 yr.

Strictly read-only on parent code/data; all outputs written under 1128/data/.
Note: All pH-feedback and pH-efficiency scenarios are explicitly parameterized sensitivity bounds,
not validated long-term dynamic reactive-transport predictions.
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
sys.path.insert(0, str(HERE))

import assumptions as A  # noqa: E402
import erw_model as M  # noqa: E402
import s06_size_horizon_sweep as I13  # noqa: E402

OUT_DATA.mkdir(parents=True, exist_ok=True)
MAT = M.MATERIALS["wollastonite_w694"]
UWP_UNIT_ETA = M.CARBONATION_KG_PER_T["wollastonite_w694"]  # 262.94 kg CO2/t at eta = 1.0


def ph_class(ph: np.ndarray) -> np.ndarray:
    return np.where(ph < 6.5, "Acidic (<6.5)",
                    np.where(ph <= 7.5, "Neutral (6.5-7.5)", "Alkaline (>7.5)"))


def eval_custom_eta_grid(
    vgrid: pd.DataFrame,
    eta_grid: np.ndarray,
    rate_factor: float = A.FIELD_RATE_SCENARIOS["central"],
    horizon_yr: float = 75.0,
    p80_list: tuple[int, ...] = I13.P80_20,
    rock_price: float = A.ROCK_PRICE_USD_T,
) -> tuple[pd.DataFrame, dict]:
    """Evaluate grid-optimal P80 (S1 original 100 um threshold) given grid-specific eta_eff [mol CO2/mol Ca]."""
    rate = M.effective_bet_rate(MAT.kinetics, vgrid, rate_factor=rate_factor, use_moisture=True)
    ef = vgrid["elec_ef_2022_kg_kwh"].to_numpy(dtype=float)
    elec = vgrid["electricity_price_usd_mwh"].to_numpy(dtype=float)
    diesel = vgrid["diesel_usd_l"].to_numpy(dtype=float)
    dist = vgrid["wollastonite_haul_km"].to_numpy(dtype=float)
    uwp_vec = UWP_UNIT_ETA * eta_grid  # kg CO2/t rock at 100% dissolution

    n_g, n_s = len(vgrid), len(p80_list)
    diss = np.empty((n_g, n_s))
    gross = np.empty((n_g, n_s))
    emis = np.empty((n_g, n_s))
    cost = np.empty((n_g, n_s))

    for j, p80 in enumerate(p80_list):
        x = M.dissolved_fraction(rate, horizon_yr, MAT, float(p80))
        diss[:, j] = x
        gross[:, j] = uwp_vec * x
        emis[:, j] = M.process_emissions_kg_t(float(p80), MAT, ef, dist)["total"]
        cost[:, j] = M.process_cost_usd_t(float(p80), MAT, elec, rock_price, diesel, dist)["total"]

    net_kg = gross - emis
    cost_co2 = np.where(net_kg > 0, cost / (net_kg / 1000.0), np.inf)
    best_j = np.argmin(cost_co2, axis=1)
    best_cost = cost_co2[np.arange(n_g), best_j]
    valid = np.isfinite(best_cost)
    g_idx = np.arange(n_g)

    dep = pd.DataFrame({
        "grid_id": vgrid["grid_id"].to_numpy(),
        "province": vgrid["province"].to_numpy(),
        "region": vgrid["region"].to_numpy(),
        "cropland_ha": vgrid["cropland_ha"].to_numpy(dtype=float),
        "soil_ph": vgrid["pH_alternative_HWSD_D1"].to_numpy(dtype=float),
        "ph_class": ph_class(vgrid["pH_alternative_HWSD_D1"].to_numpy(dtype=float)),
        "f_hydro_thermal_a15": vgrid["f_hydro_thermal_a15"].to_numpy(dtype=float),
        "eta_eff": eta_grid,
        "valid_pos": valid,
        "opt_p80_um": np.where(valid, np.array(p80_list)[best_j], np.nan),
        "dissolved": np.where(valid, diss[g_idx, best_j], np.nan),
        "gross_kg_t": np.where(valid, gross[g_idx, best_j], np.nan),
        "emis_kg_t": np.where(valid, emis[g_idx, best_j], np.nan),
        "net_kg_t": np.where(valid, net_kg[g_idx, best_j], np.nan),
        "net_t_ha": np.where(valid, net_kg[g_idx, best_j] / 1000.0 * M.APPLICATION_T_PER_HA, np.nan),
        "cost_usd_t_co2": np.where(valid, best_cost, np.nan),
    })

    tot_a = dep["cropland_ha"].sum()
    pos = dep.loc[dep["valid_pos"]]
    pos_a = pos["cropland_ha"].sum()
    pot_t = (pos["net_t_ha"] * pos["cropland_ha"]).sum()
    w_cost = (pos["cost_usd_t_co2"] * pos["net_t_ha"] * pos["cropland_ha"]).sum() / pot_t if pot_t > 0 else np.nan

    summ = {
        "positive_grids": int(len(pos)),
        "positive_area_share": pos_a / tot_a,
        "mean_eta_eff": float(np.average(dep["eta_eff"], weights=dep["cropland_ha"])),
        "mean_dissolved": float(np.average(pos["dissolved"], weights=pos["cropland_ha"])) if pos_a > 0 else np.nan,
        "potential_gt_co2": pot_t / 1e9,
        "weighted_cost_usd_t_co2": float(w_cost),
    }
    return dep, summ


def main() -> None:
    vgrid = I13.load_viable_grid()
    ph = vgrid["pH_alternative_HWSD_D1"].to_numpy(dtype=float)
    area = vgrid["cropland_ha"].to_numpy(dtype=float)
    rf_central = A.FIELD_RATE_SCENARIOS["central"]

    # ------------------------------------------------------------------
    # 5A. Non-carbonic acid weathering discount: 0%, 15%, 30% (P1 & P2)
    # ------------------------------------------------------------------
    acid_rows = []
    for pathway in (2, 1):
        eta_base = M.PATHWAY_RATIO[pathway]
        for f_acid in (0.0, 0.15, 0.30):
            eta_vec = np.full(len(vgrid), eta_base * (1.0 - f_acid))
            _, summ = eval_custom_eta_grid(vgrid, eta_vec, rate_factor=rf_central)
            acid_rows.append({
                "pathway": f"Pathway_{pathway}",
                "f_acid_discount": f_acid,
                "effective_eta": eta_base * (1.0 - f_acid),
                **summ,
            })
    pd.DataFrame(acid_rows).to_csv(_CP.OUTPUTS_DIR / "item5_acid_weathering_summary.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # 5B. pH-dependent effective CDR stoichiometry eta_eff(pH) [mol CO2 / mol Ca]
    #     Anchored to Su et al. (2026, ES&T) & literature synthesis
    # ------------------------------------------------------------------
    def tier_eta(acid_v: float, neut_v: float, alk_v: float) -> np.ndarray:
        return np.where(ph < 6.5, acid_v, np.where(ph <= 7.5, neut_v, alk_v))

    def net_acid_penalty_eta(strong_acid: float, mod_acid: float, neut_v: float, alk_v: float) -> np.ndarray:
        return np.where(ph < 5.5, strong_acid,
                        np.where(ph < 6.5, mod_acid,
                                 np.where(ph <= 7.5, neut_v, alk_v)))

    eff_scenarios = {
        "Ref_Pathway1_ocean_1p662": np.full(len(vgrid), 1.662),
        "Ref_Pathway2_carbonate_1p000": np.full(len(vgrid), 1.000),
        "Lit_synthesis_uniform_0p909": np.full(len(vgrid), 2.0 / 2.2),  # Su et al. Fig 7 mean 2.2x ratio
        # Su et al. (2026) charge-balance / direct IC efficiency (delta_IC basis, excluding short-term delta_CO2)
        "Su2026_IC_pH_Low": tier_eta(0.63, 0.75, 1.00),
        "Su2026_IC_pH_Central": tier_eta(0.80, 0.95, 1.15),
        "Su2026_IC_pH_High": tier_eta(0.98, 1.15, 1.30),
        # Conservative scenario including acidic-soil native-carbonate + short-term SOC delta_CO2 offset (Su et al. Fig 6)
        "Su2026_NetCO2_AcidPenalty_Low": net_acid_penalty_eta(0.12, 0.55, 0.75, 1.00),
        "Su2026_NetCO2_AcidPenalty_Central": net_acid_penalty_eta(0.20, 0.65, 0.90, 1.15),
    }

    eff_nat_rows = []
    eff_ph_rows = []
    eff_reg_rows = []
    grid_compare = vgrid[["grid_id", "lon", "lat", "province", "region", "cropland_ha",
                          "pH_alternative_HWSD_D1", "temperature_proxy_C_0_15", "f_hydro_thermal_a15"]].copy()
    grid_compare["ph_class"] = ph_class(ph)
    # Add 1-yr and 75-yr 100-um dissolution rate as weathering speed indicator
    r_c = M.effective_bet_rate(MAT.kinetics, vgrid, rate_factor=rf_central, use_moisture=True)
    grid_compare["dissolved_100um_1yr"] = M.dissolved_fraction(r_c, 1.0, MAT, 100.0)
    grid_compare["dissolved_100um_10yr"] = M.dissolved_fraction(r_c, 10.0, MAT, 100.0)
    grid_compare["dissolved_100um_75yr"] = M.dissolved_fraction(r_c, 75.0, MAT, 100.0)

    for sc_name, eta_vec in eff_scenarios.items():
        dep, summ = eval_custom_eta_grid(vgrid, eta_vec, rate_factor=rf_central)
        eff_nat_rows.append({"scenario": sc_name, **summ})

        if sc_name in ("Ref_Pathway2_carbonate_1p000", "Su2026_IC_pH_Central",
                       "Su2026_IC_pH_Low", "Su2026_NetCO2_AcidPenalty_Central"):
            grid_compare[f"net_t_ha_{sc_name}"] = dep["net_t_ha"].to_numpy()
            grid_compare[f"cost_{sc_name}"] = dep["cost_usd_t_co2"].to_numpy()

        # By soil pH class
        for pc, grp in dep.groupby("ph_class"):
            ta = grp["cropland_ha"].sum()
            pos = grp.loc[grp["valid_pos"]]
            pa = pos["cropland_ha"].sum()
            pot = (pos["net_t_ha"] * pos["cropland_ha"]).sum()
            wc = (pos["cost_usd_t_co2"] * pos["net_t_ha"] * pos["cropland_ha"]).sum() / pot if pot > 0 else np.nan
            eff_ph_rows.append({
                "scenario": sc_name, "ph_class": pc,
                "cropland_mha": ta / 1e6, "positive_area_share": pa / ta,
                "mean_eta_eff": float(np.average(grp["eta_eff"], weights=grp["cropland_ha"])),
                "mean_dissolved_1yr_100um": float(np.average(
                    grid_compare.loc[grp.index, "dissolved_100um_1yr"], weights=grp["cropland_ha"]
                )),
                "mean_net_t_ha": pot / ta if ta > 0 else np.nan,
                "potential_mt_co2": pot / 1e6,
                "weighted_cost_usd_t_co2": float(wc),
            })

        # By agricultural region
        for reg, grp in dep.groupby("region"):
            ta = grp["cropland_ha"].sum()
            pos = grp.loc[grp["valid_pos"]]
            pa = pos["cropland_ha"].sum()
            pot = (pos["net_t_ha"] * pos["cropland_ha"]).sum()
            wc = (pos["cost_usd_t_co2"] * pos["net_t_ha"] * pos["cropland_ha"]).sum() / pot if pot > 0 else np.nan
            eff_reg_rows.append({
                "scenario": sc_name, "region": reg,
                "cropland_mha": ta / 1e6, "positive_area_share": pa / ta,
                "mean_soil_ph": float(np.average(grp["soil_ph"], weights=grp["cropland_ha"])),
                "mean_dissolved_1yr_100um": float(np.average(
                    grid_compare.loc[grp.index, "dissolved_100um_1yr"], weights=grp["cropland_ha"]
                )),
                "mean_net_t_ha": pot / ta if ta > 0 else np.nan,
                "potential_mt_co2": pot / 1e6,
                "weighted_cost_usd_t_co2": float(wc),
            })

    pd.DataFrame(eff_nat_rows).to_csv(_CP.OUTPUTS_DIR / "item5_ph_efficiency_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(eff_ph_rows).to_csv(_CP.OUTPUTS_DIR / "item5_ph_efficiency_by_pH_class.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(eff_reg_rows).to_csv(_CP.OUTPUTS_DIR / "item5_ph_efficiency_regional.csv", index=False, encoding="utf-8-sig")
    grid_compare.to_csv(_CP.OUTPUTS_DIR / "item5_weathering_vs_effective_cdr_grid.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # 5C. pH feedback sensitivity (delta_pH = 0, 0.3, 0.5, 1.0) across horizons
    # ------------------------------------------------------------------
    fb_rows = []
    for dph in (0.0, 0.3, 0.5, 1.0):
        v_shift = vgrid.copy()
        v_shift["pH_alternative_HWSD_D1"] = np.clip(vgrid["pH_alternative_HWSD_D1"] + dph, 3.0, 10.5)
        r_shift = M.effective_bet_rate(MAT.kinetics, v_shift, rate_factor=rf_central, use_moisture=True)
        mask_r = r_c > 0
        rate_ratio = float(np.average(r_shift[mask_r] / r_c[mask_r], weights=area[mask_r]))

        for pathway in (2, 1):
            for yr in (1, 5, 10, 25, 50, 75):
                res = I13.compute_grid_metrics(v_shift, I13.P80_20, float(yr), pathway, rf_central, "threshold", 100.0)
                _, summ = I13.optimize_grid_p80(v_shift, res, I13.P80_20, allowed_indices=None)
                summ.pop("shares_dict")
                x100 = float(np.average(M.dissolved_fraction(r_shift, float(yr), MAT, 100.0), weights=area))
                fb_rows.append({
                    "delta_pH": dph,
                    "mean_kinetic_rate_ratio": rate_ratio,
                    "pathway": f"Pathway_{pathway}",
                    "horizon_yr": yr,
                    "X_100um_fixed": x100,
                    **summ,
                })
    pd.DataFrame(fb_rows).to_csv(_CP.OUTPUTS_DIR / "item5_ph_feedback_summary.csv", index=False, encoding="utf-8-sig")
    print("[Item 5] Saved item5_*.csv")


if __name__ == "__main__":
    main()
