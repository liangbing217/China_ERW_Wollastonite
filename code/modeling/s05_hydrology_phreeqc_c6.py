"""Compute C6 three-class cropland hydrology (rainfed / irrigated upland / paddy)
and C9 USGS PHREEQC v3.8.6 M0 static calcite saturation screening across China's 2,459 viable grids.

Strictly adheres to project epistemic rules:
  - C6 water/percolation classes are scenario-based (M1/L), not observed drainage maps.
  - C9 PHREEQC calcite SI screening is static thermodynamic screening (M0): it classifies
    pathway tendency zones (carbonate-favorable / transitional / DIC-export-favorable) and
    is NEVER converted into precipitation flux or used to overwrite dynamic trajectories.

Outputs:
  data/phreeqc_m0_lookup.csv
  data/c6_c9_grid.csv
  data/c6_c9_regional_summary.csv
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LIB = str(_Path(__file__).resolve().parent.parent / "lib")
if _LIB not in _sys.path:
    _sys.path.insert(0, _LIB)
import config_paths as _CP  # noqa: E402
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent
ROOT = _CP.ROOT
DATA = _CP.DATA_DIR
sys.path.insert(0, str(HERE))

import assumptions as A  # noqa: E402
import erw_model as M  # noqa: E402

MAT = M.MATERIALS["wollastonite_w694"]
PHREEQC_EXE = Path(r"C:\Program Files\USGS\phreeqc-3.8.6-17100-x64\bin\Release\phreeqc.exe")
PHREEQC_BAT = Path(r"C:\Program Files\USGS\phreeqc-3.8.6-17100-x64\bin\phreeqc.bat")
PHREEQC_DB = Path(r"C:\Program Files\USGS\phreeqc-3.8.6-17100-x64\database\phreeqc.dat")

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


def run_phreeqc_m0_grid() -> tuple[pd.DataFrame, dict]:
    """Run USGS PHREEQC 3.8.6 batch thermodynamic speciation over soil-buffered porewater
    (pH_eff, log10_pCO2, dCa_mobile_mM, T_C).

    Physical rationale: unlike unbuffered pure water (where CaSiO3 dissolution jumps pH to >8.5),
    real cropland soil porewater pH is buffered by solid-phase CEC, exchangeable acidity, organic
    acids, and nitrification near pH_eff = pH0 + delta_pH_soil. Speciating Ca + dissolved CO2(g)
    at the soil-buffered pH_eff yields true thermodynamic SI_calcite.
    """
    ph_vals = np.array([4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5])
    pco2_vals = np.array([-2.5, -2.0, -1.5])            # log10(pCO2 atm): 3160, 10000, 31600 ppm
    dca_vals = np.array([0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0])  # mobile Ca increment, mmol/L
    temp_vals = np.array([5.0, 15.0, 25.0])

    with tempfile.TemporaryDirectory(prefix="phreeqc_m0_") as tmpd:
        tmp = Path(tmpd)
        pqi = tmp / "m0_screen.pqi"
        pqo = tmp / "m0_screen.pqo"
        sel = tmp / "m0_sel.tsv"

        lines = [
            "SELECTED_OUTPUT",
            f"  -file {sel.name}",
            "  -reset false",
            "  -sim true",
            "  -state true",
            "  -pH true",
            "  -alkalinity true",
            "  -totals Ca C(4)",
            "  -saturation_indices Calcite",
            "",
        ]

        sim_id = 0
        meta_rows = []
        for t_c in temp_vals:
            for lp in pco2_vals:
                for ph_eff in ph_vals:
                    for dca in dca_vals:
                        sim_id += 1
                        meta_rows.append((sim_id, ph_eff, lp, dca, t_c))
                        ca_tot = 0.5 + dca
                        lines.extend([
                            f"SOLUTION {sim_id}",
                            f"  temp {t_c:.1f}",
                            f"  pH {ph_eff:.2f}",
                            "  units mmol/L",
                            f"  C(4) 1.0 CO2(g) {lp:.2f}",
                            f"  Ca {ca_tot:.4f}",
                            "  Mg 0.5",
                            "  Na 1.0",
                            "  Cl 1.0",
                            "END",
                            "",
                        ])

        pqi.write_text("\n".join(lines), encoding="utf-8")
        exe_candidates = [
            PHREEQC_EXE,
            Path(r"C:\Program Files\USGS\phreeqc-3.8.6-17100-x64\bin\phreeqc.exe"),
        ]
        exe = next((p for p in exe_candidates if p.exists()), None)
        if exe is not None:
            cmd = [str(exe), str(pqi), str(pqo), str(PHREEQC_DB)]
            proc = subprocess.run(cmd, cwd=str(tmp), capture_output=True, text=True, timeout=120)
        else:
            cmd_str = f'"{PHREEQC_BAT}" "{pqi}" "{pqo}" "{PHREEQC_DB}"'
            proc = subprocess.run(cmd_str, cwd=str(tmp), shell=True, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0 or not sel.exists():
            tail = pqo.read_text(encoding="utf-8", errors="ignore")[-800:] if pqo.exists() else proc.stderr[-800:]
            raise RuntimeError(f"PHREEQC failed (rc={proc.returncode}): {tail}")

        raw = pd.read_csv(sel, sep="\t")
        raw.columns = [c.strip() for c in raw.columns]
        raw["state"] = raw["state"].astype(str).str.strip()
        post = raw[raw["state"] == "i_soln"].sort_values("sim").reset_index(drop=True)
        meta_df = pd.DataFrame(meta_rows, columns=["sim_id", "pH_eff", "log_pCO2", "dCa_mM", "T_C"])
        if len(post) != len(meta_df):
            raise RuntimeError(f"Expected {len(meta_df)} i_soln rows, got {len(post)}")
        out = pd.concat([meta_df, post[["pH", "Alk", "Ca", "C(4)", "si_Calcite"]].reset_index(drop=True)], axis=1)
        out = out.rename(columns={"pH": "pH_post", "Alk": "alk_eq_L", "Ca": "Ca_mol_L", "C(4)": "DIC_mol_L", "si_Calcite": "si_calcite"})

    out.to_csv(_CP.OUTPUTS_DIR / "phreeqc_m0_lookup.csv", index=False)

    si_arr = out["si_calcite"].to_numpy(dtype=float).reshape(len(temp_vals), len(pco2_vals), len(ph_vals), len(dca_vals))
    axes = (temp_vals, pco2_vals, ph_vals, np.log10(dca_vals))
    interps = {
        "si": RegularGridInterpolator(axes, si_arr, bounds_error=False, fill_value=None),
    }
    print(f"[PHREEQC M0] Completed {len(out)} soil-buffered speciation runs | SI_calcite range: [{out['si_calcite'].min():.2f}, {out['si_calcite'].max():.2f}]")
    return out, interps


def compute_three_class_hydrology(vg: pd.DataFrame, ext: pd.DataFrame, moist: pd.DataFrame,
                                  runoff: pd.DataFrame, isimip: pd.DataFrame) -> pd.DataFrame:
    df = vg[["grid_id", "lon", "lat", "province", "region", "cropland_ha",
             "pH_alternative_HWSD_D1", "temperature_proxy_C_0_15",
             "f_hydro_thermal_a15", "f_hydro_thermal_irrig"]].copy()
    df = df.merge(ext.drop(columns=["lon", "lat", "cropland_ha", "province", "region"], errors="ignore"),
                  on="grid_id", how="left")
    df = df.merge(moist, on="grid_id", how="left", suffixes=("", "_m"))
    df = df.merge(runoff[["grid_id", "runoff_mm_yr", "CEC_cmolc_kg", "sli", "dalk_f045_20t_mmol_l"]],
                  on="grid_id", how="left")
    df = df.merge(isimip[["grid_id", "cons_irr_mm_yr_mean", "withd_irr_mm_yr_mean"]], on="grid_id", how="left")

    crop_ha = np.maximum(df["cropland_ha"].to_numpy(dtype=float), 1.0)

    # 1. Three cropland hydrologic classes (Primary: APRA500 2021 + CIrrMap250 2020)
    f_paddy = np.clip(df["apra_paddy_ha_2021"].fillna(0.0).to_numpy(dtype=float) / crop_ha, 0.0, 1.0)
    f_irrig_raw = np.clip(df["cirr250_ha_2020"].fillna(0.0).to_numpy(dtype=float) / crop_ha, 0.0, 1.0)
    f_irrig_tot = np.maximum(f_paddy, f_irrig_raw)
    f_irrig_up = np.clip(f_irrig_tot - f_paddy, 0.0, 1.0)
    f_rainfed = np.clip(1.0 - f_paddy - f_irrig_up, 0.0, 1.0)

    # Sensitivity cross-check: MIRCA-OS 2020 (30-arcmin)
    f_irrig_mirca = np.clip(df["mircaos2020_ir_frac"].fillna(0.0).to_numpy(dtype=float), 0.0, 1.0)
    f_irrig_irrimap = np.clip(df["irrimap_ha_2019"].fillna(0.0).to_numpy(dtype=float) / crop_ha, 0.0, 1.0)

    df["f_paddy"] = f_paddy
    df["f_irrig_upland"] = f_irrig_up
    df["f_rainfed"] = f_rainfed
    df["f_irrig_total_cirr2020"] = f_irrig_tot
    df["f_irrig_mircaos2020"] = f_irrig_mirca
    df["f_irrig_irrimap2019"] = f_irrig_irrimap

    # Dominant cropland water regime class per grid (for mapping)
    df["water_regime"] = np.where(
        f_paddy >= 0.30, "Paddy-dominated (>=30%)",
        np.where(f_irrig_up >= 0.35, "Irrigated upland", "Rainfed upland"),
    )

    # 2. Decoupled Weathering Term: monthly hydro-thermal integration for each of the 3 classes
    ph = df["pH_alternative_HWSD_D1"].to_numpy(dtype=float)
    t_ann_k = df["temperature_proxy_C_0_15"].to_numpy(dtype=float) + 273.15
    r_ann = M.bet_rate(MAT.kinetics, ph, t_ann_k)
    por = df["porosity"].fillna(0.45).to_numpy(dtype=float)
    dbl_rice = df["phen_double_rice_share"].fillna(0.0).to_numpy(dtype=float)

    r_rain = np.zeros(len(df))
    r_irru = np.zeros(len(df))
    r_padd = np.zeros(len(df))
    for m in range(1, 13):
        sw = df[f"swvl1_m{m:02d}"].fillna(0.25).to_numpy(dtype=float)
        tc = df[f"tsoil_adj_m{m:02d}"].fillna(df["temperature_proxy_C_0_15"]).to_numpy(dtype=float)
        rm = M.bet_rate(MAT.kinetics, ph, tc + 273.15)
        s_eff = np.clip((sw - M.MOISTURE_THETA_R) / np.maximum(por - M.MOISTURE_THETA_R, 1e-6), 0.0, 1.0)
        unfrozen = (tc > M.MOISTURE_FREEZE_CUTOFF_C).astype(float)

        # Rainfed: baseline ERA5-Land s_eff^1.5 * I(T>0)
        r_rain += rm * (s_eff ** 1.5) * unfrozen

        # Irrigated upland: warm-season (Apr-Sep & T>10C) soil moisture buffered to s_eff >= 0.65
        s_ir = np.where((m >= 4) & (m <= 9) & (tc > 10.0), np.maximum(s_eff, 0.65), s_eff)
        r_irru += rm * (s_ir ** 1.5) * unfrozen

        # Paddy rice: flooded s_eff = 1.0 during rice season
        # Single-season rice: May-Aug (m=5..8); Double-season (dbl_rice >= 0.25): Apr-Oct (m=4..10)
        is_flood = np.where(dbl_rice >= 0.25, (m >= 4) & (m <= 10), (m >= 5) & (m <= 8)) & (tc > 5.0)
        s_pd = np.where(is_flood, 1.0, s_eff)
        r_padd += rm * (s_pd ** 1.5) * unfrozen

    df["f_ht_rainfed"] = (r_rain / 12.0) / np.maximum(r_ann, 1e-30)
    df["f_ht_irrig_upland"] = (r_irru / 12.0) / np.maximum(r_ann, 1e-30)
    df["f_ht_paddy"] = (r_padd / 12.0) / np.maximum(r_ann, 1e-30)
    df["f_ht_c6_composite"] = f_rainfed * df["f_ht_rainfed"] + f_irrig_up * df["f_ht_irrig_upland"] + f_paddy * df["f_ht_paddy"]

    # Resulting 1-yr and 75-yr dissolved fractions (100 um, Central f_meta=0.0805)
    rf = A.FIELD_RATE_SCENARIOS["central"]
    for tag, fcol in [("rainfed", "f_ht_rainfed"), ("irrig_upland", "f_ht_irrig_upland"),
                      ("paddy", "f_ht_paddy"), ("c6_composite", "f_ht_c6_composite")]:
        rate = r_ann * rf * df[fcol].to_numpy(dtype=float)
        df[f"diss_1yr_{tag}"] = M.dissolved_fraction(rate, 1.0, MAT, 100.0)
        df[f"diss_5yr_{tag}"] = M.dissolved_fraction(rate, 5.0, MAT, 100.0)
        df[f"diss_75yr_{tag}"] = M.dissolved_fraction(rate, 75.0, MAT, 100.0)

    # 3. Decoupled Transport / Percolation Flux Term Q_perc [mm yr-1] (Scenario M1/L)
    q_runoff = np.clip(df["runoff_mm_yr"].fillna(50.0).to_numpy(dtype=float), 5.0, 2500.0)
    # ISIMIP irrigation return flow on irrigated cropland (withd - cons), normalized by irrigated cell fraction
    irr_ret_cell = np.maximum(0.0, df["withd_irr_mm_yr_mean"].fillna(0.0).to_numpy(dtype=float) -
                              df["cons_irr_mm_yr_mean"].fillna(0.0).to_numpy(dtype=float))
    irr_cell_frac = np.maximum(df["cirr250_cell_frac_2020"].fillna(0.0).to_numpy(dtype=float), 0.05)
    q_irr_return = np.clip(irr_ret_cell / irr_cell_frac, 0.0, 400.0)
    q_irrig_upland = q_runoff + q_irr_return

    # Paddy rice percolation: 2.5 mm/d (Central; literature range 1-5 mm/d, Bouman et al. 2007)
    # * flooded days from ChinaCropPhen1km (110 d single-season, 190 d double-season) + non-flooded runoff (~40% of annual)
    flood_days = np.where(dbl_rice >= 0.25, 190.0, 110.0)
    q_paddy_low = 1.0 * flood_days + 0.4 * q_runoff
    q_paddy_cen = 2.5 * flood_days + 0.4 * q_runoff
    q_paddy_high = 5.0 * flood_days + 0.4 * q_runoff

    df["q_perc_rainfed_mm_yr"] = q_runoff
    df["q_perc_irrig_upland_mm_yr"] = q_irrig_upland
    df["q_perc_paddy_cen_mm_yr"] = q_paddy_cen
    df["q_perc_paddy_low_mm_yr"] = q_paddy_low
    df["q_perc_paddy_high_mm_yr"] = q_paddy_high
    df["q_perc_c6_composite_mm_yr"] = f_rainfed * q_runoff + f_irrig_up * q_irrig_upland + f_paddy * q_paddy_cen

    # Year-1 Ca release [mol Ca m-2 yr-1] at 100 um under C6 composite weathering
    # 20 t/ha = 2 kg/m2; * 0.694 / 0.11616 kg/mol = 11.949 mol Ca m-2 total
    ca_rel_1yr_mol_m2 = 11.949036 * df["diss_1yr_c6_composite"].to_numpy(dtype=float)
    # Porewater Ca increment [mmol L-1] = (mol m-2 yr-1) / (Q_perc [mm/yr] * 1 L m-2 mm-1) * 1000
    df["dca_porewater_c6_mmol_l"] = (ca_rel_1yr_mol_m2 / np.maximum(df["q_perc_c6_composite_mm_yr"], 10.0)) * 1000.0
    # Also compute rainfed-only porewater Ca increment for direct C6 contrast
    ca_rel_1yr_rf = 11.949036 * df["diss_1yr_rainfed"].to_numpy(dtype=float)
    df["dca_porewater_rainfed_mmol_l"] = (ca_rel_1yr_rf / np.maximum(q_runoff, 10.0)) * 1000.0

    return df


def main() -> None:
    gm = pd.read_csv(_CP.INPUTS_DIR / "grid_master.csv")
    vg = gm[gm["viable"] == True].copy().reset_index(drop=True)
    ext = pd.read_csv(_CP.INPUTS_DIR / "raster_extract_0p5.csv")
    moist = pd.read_csv(_CP.INPUTS_DIR / "grid_moisture_0p5.csv")
    runoff = pd.read_csv(_CP.INPUTS_DIR / "runoff_grid.csv")
    isimip = pd.read_csv(_CP.INPUTS_DIR / "isimip_irrigation_0p5.csv")

    _, interps = run_phreeqc_m0_grid()
    df = compute_three_class_hydrology(vg, ext, moist, runoff, isimip)

    # Evaluate PHREEQC M0 SI_calcite at soil-buffered post-amendment pH_eff & mobile Ca increment
    # Coupled with C4 mobile Ca fraction (eta_c4_central) and empirical meta-analysis pH buffer (+0.5/+0.3/+0.1)
    c4 = pd.read_csv(_CP.OUTPUTS_DIR / "c4_grid_budget.csv")[["grid_id", "eta_c4_central"]]
    df = df.merge(c4, on="grid_id", how="left")
    eta_mob = df["eta_c4_central"].fillna(0.75).to_numpy(dtype=float)

    ph0 = df["pH_alternative_HWSD_D1"].to_numpy(dtype=float)
    dph_buf = np.where(ph0 < 6.5, 0.5, np.where(ph0 <= 7.5, 0.3, 0.1))
    ph_eff = np.clip(ph0 + dph_buf, 4.5, 8.5)
    df["ph_buffered_post"] = ph_eff
    df["dca_mobile_c6_mmol_l"] = df["dca_porewater_c6_mmol_l"].to_numpy(dtype=float) * eta_mob

    t_clip = np.clip(df["temperature_proxy_C_0_15"].to_numpy(dtype=float), 5.0, 25.0)
    ldca_clip = np.log10(np.clip(df["dca_mobile_c6_mmol_l"].to_numpy(dtype=float), 0.2, 50.0))

    for tag, lp in [("low_pco2", -2.5), ("cen_pco2", -2.0), ("high_pco2", -1.5)]:
        pts = np.column_stack([t_clip, np.full(len(df), lp), ph_eff, ldca_clip])
        df[f"si_calcite_{tag}"] = interps["si"](pts)
        df[f"ph_post_{tag}"] = ph_eff

    # M0 + C6 Carbon Pathway Tendency Zones (strictly qualitative/tendency, NOT precipitation flux)
    caco3 = df["hwsd_tcarbon_eq"].fillna(0.0).to_numpy(dtype=float)
    si_c = df["si_calcite_cen_pco2"].to_numpy(dtype=float)
    q_c6 = df["q_perc_c6_composite_mm_yr"].to_numpy(dtype=float)

    # Zone definitions:
    # 1. Carbonate-favorable: SI_calcite >= +0.5 OR (calcareous CaCO3 >= 1% AND SI_calcite >= 0.0)
    # 2. DIC-export-favorable: SI_calcite <= -0.5 AND CaCO3 < 1% AND Q_perc >= 150 mm/yr
    # 3. Transitional / pCO2- & drainage-sensitive: all remaining cells
    zone = np.where(
        (si_c >= 0.5) | ((caco3 >= 1.0) & (si_c >= 0.0)),
        "Carbonate-favorable (SI >= +0.5)",
        np.where((si_c <= -0.5) & (caco3 < 1.0) & (q_c6 >= 150.0),
                 "DIC-export-favorable (SI <= -0.5, high Q)",
                 "Transitional / uncertain"),
    )
    df["pathway_tendency_zone"] = zone
    df["pathway_zone_code"] = np.where(
        zone.startswith if False else (zone == "DIC-export-favorable (SI <= -0.5, high Q)"), 0,
        np.where(zone == "Transitional / uncertain", 1, 2),
    )

    keep = [
        "grid_id", "lon", "lat", "province", "region", "cropland_ha",
        "pH_alternative_HWSD_D1", "temperature_proxy_C_0_15", "hwsd_tcarbon_eq",
        "f_paddy", "f_irrig_upland", "f_rainfed", "f_irrig_total_cirr2020",
        "f_irrig_mircaos2020", "f_irrig_irrimap2019", "water_regime",
        "f_ht_rainfed", "f_ht_irrig_upland", "f_ht_paddy", "f_ht_c6_composite",
        "diss_1yr_rainfed", "diss_1yr_irrig_upland", "diss_1yr_paddy", "diss_1yr_c6_composite",
        "diss_5yr_rainfed", "diss_5yr_c6_composite",
        "diss_75yr_rainfed", "diss_75yr_c6_composite",
        "q_perc_rainfed_mm_yr", "q_perc_irrig_upland_mm_yr", "q_perc_paddy_cen_mm_yr",
        "q_perc_c6_composite_mm_yr", "dca_porewater_rainfed_mmol_l", "dca_porewater_c6_mmol_l",
        "dca_mobile_c6_mmol_l", "ph_buffered_post",
        "si_calcite_low_pco2", "si_calcite_cen_pco2", "si_calcite_high_pco2",
        "ph_post_cen_pco2", "pathway_tendency_zone", "pathway_zone_code",
    ]
    df[keep].to_csv(_CP.OUTPUTS_DIR / "c6_c9_grid.csv", index=False, encoding="utf-8-sig")

    # Regional summary
    rows = []
    for reg in REG_ORDER + ["China (All)"]:
        sub = df if reg == "China (All)" else df[df["region"] == reg]
        w = sub["cropland_ha"].to_numpy(dtype=float)
        rows.append({
            "region": reg,
            "reg_short": "China" if reg == "China (All)" else REG_SHORT[reg],
            "cropland_mha": float(w.sum() / 1e6),
            "paddy_pct": float(100.0 * np.average(sub["f_paddy"], weights=w)),
            "irrig_upland_pct": float(100.0 * np.average(sub["f_irrig_upland"], weights=w)),
            "rainfed_pct": float(100.0 * np.average(sub["f_rainfed"], weights=w)),
            "mircaos2020_irrig_pct": float(100.0 * np.average(sub["f_irrig_mircaos2020"], weights=w)),
            "diss_1yr_rainfed_pct": float(100.0 * np.average(sub["diss_1yr_rainfed"], weights=w)),
            "diss_1yr_c6_pct": float(100.0 * np.average(sub["diss_1yr_c6_composite"], weights=w)),
            "diss_75yr_rainfed_pct": float(100.0 * np.average(sub["diss_75yr_rainfed"], weights=w)),
            "diss_75yr_c6_pct": float(100.0 * np.average(sub["diss_75yr_c6_composite"], weights=w)),
            "q_perc_rainfed_mm": float(np.average(sub["q_perc_rainfed_mm_yr"], weights=w)),
            "q_perc_c6_mm": float(np.average(sub["q_perc_c6_composite_mm_yr"], weights=w)),
            "si_calcite_cen_med": float(np.median(sub["si_calcite_cen_pco2"])),
            "zone_dic_pct": float(100.0 * w[sub["pathway_zone_code"] == 0].sum() / w.sum()),
            "zone_trans_pct": float(100.0 * w[sub["pathway_zone_code"] == 1].sum() / w.sum()),
            "zone_carb_pct": float(100.0 * w[sub["pathway_zone_code"] == 2].sum() / w.sum()),
        })
    df_reg = pd.DataFrame(rows)
    df_reg.to_csv(_CP.OUTPUTS_DIR / "c6_c9_regional_summary.csv", index=False, encoding="utf-8-sig")

    print("\n=== C6 Three-Class Cropland Hydrology & C9 PHREEQC M0 Pathway Tendency Summary ===")
    print(df_reg[["reg_short", "paddy_pct", "irrig_upland_pct", "rainfed_pct",
                  "diss_1yr_rainfed_pct", "diss_1yr_c6_pct", "q_perc_c6_mm",
                  "zone_dic_pct", "zone_trans_pct", "zone_carb_pct"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
