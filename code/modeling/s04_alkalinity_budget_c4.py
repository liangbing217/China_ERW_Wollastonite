"""Compute C4 mechanistic Ca2+ & alkalinity fate budget and Fig. 2 plotting tables.

Integrates:
  - Grid master & 1128 weathering metrics (2,459 viable 0.5-deg China cropland cells)
  - HWSD v2.0 D1 (0-20 cm) CEC_SOIL, BSAT, BULK, TCARBON_EQ
  - Yu et al. (2022, ESSD) 5 km China N fertilizer (2014-2018 mean)
  - MIRCA-OS v2 (2020) crop harvested shares + FAOSTAT China (2019-2023) yields
  - Empirical wollastonite column/field constraints (Su et al. 2026 ES&T, te Pas et al. 2023,
    Wood et al. 2023, Haque et al. 2020, Hasemer et al. 2024)

Outputs:
  data/c4_grid_budget.csv
  data/c4_ph_class_budget.csv
  data/c4_regional_inversion.csv
  data/fig2_empirical_eta_synthesis.csv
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

import assumptions as A  # noqa: E402
import erw_model as M  # noqa: E402

MAT = M.MATERIALS["wollastonite_w694"]
UWP2 = M.CARBONATION_KG_PER_T["wollastonite_w694"]  # 262.9403 kg CO2/t rock at eta = 1.0
DOSE_T_HA = M.APPLICATION_T_PER_HA                  # 20 t/ha
# Released alkalinity at 100% reactive-phase dissolution:
# 20e6 g/ha * 0.694 / 116.16 g/mol * 2 eq/mol = 238.9807 kmol_c/ha
ALK_RELEASE_MAX_KMOLC_HA = (DOSE_T_HA * 1e6 * MAT.phase_fraction / MAT.molar_mass) * 2.0 / 1000.0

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

# Annual crop harvest Ca export (kmol_c ha-1 yr-1) based on FAOSTAT China 2019-2023 yields
# and literature grain + 50% residue removal Ca contents (Marschner 2012; White & Broadley 2003).
CROP_CA_EXPORT_KMOLC_HA_YR = {
    "mirca_ha_maize": 0.75,            # 6.38 t/ha grain (0.03% Ca) + 50% stover (0.40% Ca) -> ~15 kg Ca/ha/yr
    "mirca_ha_rice": 0.75,             # 7.08 t/ha grain (0.04% Ca) + 50% straw (0.35% Ca) -> ~15 kg Ca/ha/yr
    "mirca_ha_wheat": 0.50,            # 5.76 t/ha grain (0.04% Ca) + 50% straw (0.25% Ca) -> ~10 kg Ca/ha/yr
    "mirca_ha_soybeans": 1.00,         # 1.97 t/ha seed (0.28% Ca) + 50% haulm (1.2% Ca) -> ~20 kg Ca/ha/yr
    "mirca_ha_rapeseed": 1.25,         # 2.09 t/ha seed (0.45% Ca) + 50% straw (1.1% Ca) -> ~25 kg Ca/ha/yr
    "mirca_ha_groundnuts": 1.10,       # 3.88 t/ha pod + 50% haulm -> ~22 kg Ca/ha/yr
    "mirca_ha_potatoes": 0.85,         # 20.6 t/ha FW tubers + haulm -> ~17 kg Ca/ha/yr
    "mirca_ha_cotton": 1.15,           # lint/seed + stalks -> ~23 kg Ca/ha/yr
    "mirca_ha_sugar_cane": 1.40,       # high biomass tropical grass -> ~28 kg Ca/ha/yr
    "mirca_ha_sugar_beet": 1.30,       # roots + tops -> ~26 kg Ca/ha/yr
    "mirca_ha_others_annual": 1.35,    # vegetables & diverse annuals -> ~27 kg Ca/ha/yr
    "mirca_ha_others_perennial": 1.20, # orchards & perennials -> ~24 kg Ca/ha/yr
}


def ph_bin4(ph: np.ndarray) -> np.ndarray:
    return np.where(
        ph < 5.5, "Strongly acidic (<5.5)",
        np.where(ph < 6.5, "Moderately acidic (5.5–6.5)",
                 np.where(ph <= 7.5, "Neutral (6.5–7.5)", "Alkaline (>7.5)")),
    )


def build_empirical_synthesis() -> pd.DataFrame:
    """Published wollastonite empirical carbon-capture stoichiometry eta_eff [mol CO2 / mol Ca].

    Every entry is source-grounded in peer-reviewed measurements or our downloaded SI tables.
    """
    rows = [
        # Su et al. (2026, ES&T, doi:10.1021/acs.est.6c05139) — 3 Chinese cropland soil columns
        # Direct IC/charge-balance ratio (eta_IC) and net CO2 basis (including short-term delta CO2)
        {"study": "Su et al. (2026) Xiangtan", "soil_ph": 4.4, "eta_eff": 0.63, "eta_low": 0.20, "eta_high": 0.72,
         "basis": "Direct IC / charge balance (column, China)", "category": "China column (Su 2026)",
         "notes": "Table S2: 38.2% Ca charge neutralized by exchangeable acidity (-3.51 cmolc/kg); Table S4 eta_min=0.63"},
        {"study": "Su et al. (2026) Shenyang", "soil_ph": 5.6, "eta_eff": 0.80, "eta_low": 0.65, "eta_high": 0.92,
         "basis": "Direct IC / charge balance (column, China)", "category": "China column (Su 2026)",
         "notes": "Table S2: moderate exchange acidity (-0.43 cmolc/kg) + variable-charge CEC (+3.88 cmolc/kg)"},
        {"study": "Su et al. (2026) Kaifeng", "soil_ph": 7.8, "eta_eff": 1.00, "eta_low": 0.95, "eta_high": 1.30,
         "basis": "Direct IC (strict P2 cap 1.00; mixed SIC+DIC 1.30)", "category": "China column (Su 2026)",
         "notes": "Table S2/S4: zero exchangeable acidity; SIC+DIC mixed ratio 1.30, strict SIC cap 1.00"},
        # te Pas et al. (2023, GCA / 4TU dataset in local data/tepas_4tu_paired_day64.csv)
        # 64-day wollastonite column in agricultural sandy loam (pH ~5.5-6.0)
        {"study": "te Pas et al. (2023) Wo1/Wo2", "soil_ph": 5.7, "eta_eff": 0.72, "eta_low": 0.58, "eta_high": 0.85,
         "basis": "Paired SIC + DIC leaching (64-d column)", "category": "International column/pot",
         "notes": "Local 4TU data: Delta SIC = 11.68 mmol C/kg + Delta DIC = 1.03-1.97 mmol C/kg"},
        # Haque et al. (2019, 2020, 2023) Ontario agricultural trials (neutral/alkaline loam, pH 6.8-7.4)
        {"study": "Haque et al. (2020) Ontario field", "soil_ph": 7.1, "eta_eff": 0.88, "eta_low": 0.75, "eta_high": 1.00,
         "basis": "Pedogenic SIC accumulation (field trial)", "category": "International field",
         "notes": "Soybean/corn agricultural loam; pedogenic CaCO3 verified by XRD/TGA"},
        # Wood et al. (2023) alkaline/neutral wollastonite pot/field trials
        {"study": "Wood et al. (2023) UK/Ontario", "soil_ph": 6.9, "eta_eff": 0.85, "eta_low": 0.70, "eta_high": 0.98,
         "basis": "SIC + porewater alkalinity balance", "category": "International column/pot",
         "notes": "Soil-pH buffered wollastonite carbonation efficiency"},
        # Hasemer et al. (2024) / Jariwala et al. (2022) acidic-to-neutral soil trials
        {"study": "Hasemer et al. (2024) acidic loam", "soil_ph": 5.1, "eta_eff": 0.52, "eta_low": 0.35, "eta_high": 0.68,
         "basis": "Non-carbonic acidity & exchange retention", "category": "International column/pot",
         "notes": "Strong Ca2+ exchange retention in base-unsaturated acidic agricultural soil"},
        # Subtropical acidic soil (2025 Figshare 29266850, red soil pH ~4.6)
        {"study": "Subtropical acidic trial (2025)", "soil_ph": 4.6, "eta_eff": 0.32, "eta_low": 0.15, "eta_high": 0.50,
         "basis": "Subtropical acidic soil wollastonite trial", "category": "China acidic field",
         "notes": "Negligible net SIC accumulation in strongly acidic subtropical soil due to acidity neutralization"},
    ]
    return pd.DataFrame(rows)


def main() -> None:
    gm = pd.read_csv(_CP.INPUTS_DIR / "grid_master.csv")
    vg = gm[gm["viable"] == True].copy().reset_index(drop=True)
    ext = pd.read_csv(_CP.INPUTS_DIR / "raster_extract_0p5.csv")
    runoff = pd.read_csv(_CP.INPUTS_DIR / "runoff_grid.csv")[["grid_id", "runoff_mm_yr", "CEC_cmolc_kg", "sli"]]

    df = vg.merge(ext.drop(columns=["lon", "lat", "cropland_ha", "province", "region"], errors="ignore"),
                  on="grid_id", how="left")
    df = df.merge(runoff, on="grid_id", how="left")

    ph = df["pH_alternative_HWSD_D1"].to_numpy(dtype=float)
    area = df["cropland_ha"].to_numpy(dtype=float)

    # 1. Dissolution fractions at 100 um (Central field f_meta = 0.0805, ERA5 alpha = 1.5)
    rf = A.FIELD_RATE_SCENARIOS["central"]
    r_c = M.effective_bet_rate(MAT.kinetics, df, rate_factor=rf, use_moisture=True)
    df["diss_100um_1yr"] = M.dissolved_fraction(r_c, 1.0, MAT, 100.0)
    df["diss_100um_5yr"] = M.dissolved_fraction(r_c, 5.0, MAT, 100.0)
    df["diss_100um_10yr"] = M.dissolved_fraction(r_c, 10.0, MAT, 100.0)
    df["diss_100um_75yr"] = M.dissolved_fraction(r_c, 75.0, MAT, 100.0)

    # 2. Fill minor HWSD NaNs with regional pH-class medians
    for col, fallback in [("hwsd_cec_soil", 14.0), ("hwsd_bsat", 80.0), ("hwsd_bulk", 1.35), ("hwsd_tcarbon_eq", 0.0)]:
        if col == "hwsd_cec_soil":
            # Fall back to runoff_grid CEC_cmolc_kg where missing
            df[col] = df[col].fillna(df["CEC_cmolc_kg"])
        df[col] = df[col].fillna(df[col].median() if df[col].notna().any() else fallback)

    # 3. Mechanistic Ca2+ & alkalinity fate budget (kmol_c ha-1 per 20 t/ha W694 dose)
    # 0-20 cm topsoil CEC [kmol_c/ha] = CEC_soil [cmolc/kg] * bulk [g/cm3] * 20 [cm]
    df["cec_topsoil_kmolc_ha"] = df["hwsd_cec_soil"] * df["hwsd_bulk"] * 20.0
    # Base-unsaturated exchange acidity pool [kmol_c/ha]
    bsat_frac = np.clip(df["hwsd_bsat"].to_numpy(dtype=float) / 100.0, 0.05, 1.0)
    df["exch_acid_pool_kmolc_ha"] = df["cec_topsoil_kmolc_ha"] * (1.0 - bsat_frac)

    # Calcareous buffer taper: in non-calcareous soils (pH < 6.8, CaCO3 < 1%), wollastonite directly
    # intercepts N-fertilizer protons; in calcareous alkaline soils (pH >= 7.5 or CaCO3 >= 2%), native
    # CaCO3 already buffers fertilizer acidity in both control and treatment.
    caco3 = np.clip(df["hwsd_tcarbon_eq"].to_numpy(dtype=float), 0.0, 40.0)
    non_calc_ph = np.clip((7.5 - ph) / (7.5 - 6.5), 0.0, 1.0)
    non_calc_carb = np.clip((2.0 - caco3) / 2.0, 0.0, 1.0)
    non_calc_factor = non_calc_ph * non_calc_carb
    df["non_calcareous_factor"] = non_calc_factor

    # Yu et al. (2022) cropland N rate [kg N ha-1 yr-1], winsorized at [0, 500] for edge tiny-cropland cells
    nfer_kg = np.clip(df["yu_nfer_kg_ha_crop"].fillna(168.3).to_numpy(dtype=float), 0.0, 500.0)
    df["nfer_kg_ha_yr_clean"] = nfer_kg
    # Annual nitrification proton load [kmol_c ha-1 yr-1]:
    # 92% NH4+/urea share in China (FAOSTAT) * net acidification factor (Central 0.9, Low 0.5, High 1.2 mol H+/mol N)
    n_mol_ha_yr = nfer_kg / 14.007  # kmol N ha-1 yr-1
    nh4_share = 0.92
    df["nfer_acid_kmolc_ha_yr"] = n_mol_ha_yr * nh4_share * 0.90

    # Crop harvest Ca export [kmol_c ha-1 yr-1] weighted by MIRCA-OS 2020 crop composition
    crop_cols = [c for c in CROP_CA_EXPORT_KMOLC_HA_YR if c in df.columns]
    if crop_cols:
        mat = df[crop_cols].fillna(0.0).to_numpy(dtype=float)
        tot_crop = mat.sum(axis=1)
        rates = np.array([CROP_CA_EXPORT_KMOLC_HA_YR[c] for c in crop_cols])
        crop_ca_yr = np.where(tot_crop > 0, (mat * rates[None, :]).sum(axis=1) / tot_crop, 0.80)
    else:
        crop_ca_yr = np.full(len(df), 0.80)
    df["crop_ca_kmolc_ha_yr"] = crop_ca_yr

    # Cumulative alkalinity released by 75 yr at 100 um [kmol_c ha-1]
    alk_rel_75 = ALK_RELEASE_MAX_KMOLC_HA * df["diss_100um_75yr"].to_numpy(dtype=float)
    df["alk_released_75yr_kmolc_ha"] = alk_rel_75

    # Partition sinks over the 5-yr active weathering-soil interaction window (Central),
    # plus Low (f_exch=0.30, n_yr=3, n_stoich=0.6) and High (f_exch=0.70, n_yr=8, n_stoich=1.1)
    for tag, f_exch, n_win_yr, n_stoich, crop_win_yr in [
        ("low", 0.30, 3.0, 0.60, 3.0),
        ("central", 0.50, 5.0, 0.90, 5.0),
        ("high", 0.70, 8.0, 1.10, 8.0),
    ]:
        # Exchange acidity sink (also vanishes in alkaline calcareous soils)
        s_exch = df["exch_acid_pool_kmolc_ha"].to_numpy(dtype=float) * f_exch * np.where(ph > 7.5, 0.0, 1.0)
        # N-fertilizer nitrification sink (only net additional neutralization in non-calcareous soils)
        s_nfer = n_mol_ha_yr * nh4_share * n_stoich * n_win_yr * non_calc_factor
        # Crop harvest Ca export over active window
        s_crop = crop_ca_yr * crop_win_yr

        # Sequential conservation cap so sinks never exceed released alkalinity
        denom = np.maximum(alk_rel_75, 1e-6)
        tot_sink = s_exch + s_nfer + s_crop
        scale = np.where(tot_sink > 0.85 * denom, (0.85 * denom) / np.maximum(tot_sink, 1e-6), 1.0)
        s_exch_c = s_exch * scale
        s_nfer_c = s_nfer * scale
        s_crop_c = s_crop * scale
        s_cdr_c = np.maximum(0.0, denom - (s_exch_c + s_nfer_c + s_crop_c))

        eta_mech = np.clip(s_cdr_c / denom, 0.15, 1.00)
        df[f"sink_exch_{tag}_kmolc_ha"] = s_exch_c
        df[f"sink_nfer_{tag}_kmolc_ha"] = s_nfer_c
        df[f"sink_crop_{tag}_kmolc_ha"] = s_crop_c
        df[f"sink_cdr_{tag}_kmolc_ha"] = s_cdr_c
        df[f"eta_c4_{tag}"] = eta_mech

    # 4. Compute 75-yr net CDR (100 um dry spreading) across schemes for regional rank-reversal check
    ef = df["elec_ef_2022_kg_kwh"].to_numpy(dtype=float)
    dist = df["wollastonite_haul_km"].to_numpy(dtype=float)
    emis100_kg_t = M.process_emissions_kg_t(100.0, MAT, ef, dist)["total"]
    emis100_t_ha = emis100_kg_t * DOSE_T_HA / 1000.0
    df["lca_emis_100um_t_ha"] = emis100_t_ha

    schemes = {
        "Ref_Pathway2_pure": np.ones(len(df)),
        "Su2026_StrictP2_Central": np.where(ph < 6.5, 0.80, np.where(ph <= 7.5, 0.90, 1.00)),
        "Su2026_NetAcid_StrictP2": np.where(ph < 5.5, 0.20, np.where(ph < 6.5, 0.65, np.where(ph <= 7.5, 0.90, 1.00))),
        "C4_Mech_Central": df["eta_c4_central"].to_numpy(dtype=float),
        "C4_Mech_LowLoss": df["eta_c4_low"].to_numpy(dtype=float),
        "C4_Mech_HighLoss": df["eta_c4_high"].to_numpy(dtype=float),
    }

    for sc, eta in schemes.items():
        gross_t_ha = (UWP2 * eta * df["diss_100um_75yr"].to_numpy(dtype=float)) * DOSE_T_HA / 1000.0
        df[f"net_t_ha_{sc}"] = np.maximum(0.0, gross_t_ha - emis100_t_ha)

    df["ph_bin4"] = ph_bin4(ph)

    # Save grid-level C4 budget
    keep_cols = [
        "grid_id", "lon", "lat", "province", "region", "cropland_ha",
        "pH_alternative_HWSD_D1", "ph_bin4", "temperature_proxy_C_0_15", "f_hydro_thermal_a15",
        "hwsd_cec_soil", "hwsd_bsat", "hwsd_bulk", "hwsd_tcarbon_eq",
        "cec_topsoil_kmolc_ha", "exch_acid_pool_kmolc_ha", "non_calcareous_factor",
        "nfer_kg_ha_yr_clean", "nfer_acid_kmolc_ha_yr", "crop_ca_kmolc_ha_yr",
        "diss_100um_1yr", "diss_100um_5yr", "diss_100um_10yr", "diss_100um_75yr",
        "alk_released_75yr_kmolc_ha",
        "sink_exch_central_kmolc_ha", "sink_nfer_central_kmolc_ha",
        "sink_crop_central_kmolc_ha", "sink_cdr_central_kmolc_ha",
        "eta_c4_low", "eta_c4_central", "eta_c4_high", "lca_emis_100um_t_ha",
    ] + [f"net_t_ha_{sc}" for sc in schemes]
    df[keep_cols].to_csv(_CP.OUTPUTS_DIR / "c4_grid_budget.csv", index=False, encoding="utf-8-sig")

    # 5. Summary by 4 pH classes (for Panel b)
    ph_order = ["Strongly acidic (<5.5)", "Moderately acidic (5.5–6.5)", "Neutral (6.5–7.5)", "Alkaline (>7.5)"]
    ph_rows = []
    for pb in ph_order:
        sub = df[df["ph_bin4"] == pb]
        w = sub["cropland_ha"].to_numpy(dtype=float)
        tot_alk = np.average(sub["alk_released_75yr_kmolc_ha"], weights=w)
        s_ex = np.average(sub["sink_exch_central_kmolc_ha"], weights=w)
        s_nf = np.average(sub["sink_nfer_central_kmolc_ha"], weights=w)
        s_cr = np.average(sub["sink_crop_central_kmolc_ha"], weights=w)
        s_cd = np.average(sub["sink_cdr_central_kmolc_ha"], weights=w)
        ph_rows.append({
            "ph_bin": pb,
            "n_grids": int(len(sub)),
            "cropland_mha": float(w.sum() / 1e6),
            "mean_ph": float(np.average(sub["pH_alternative_HWSD_D1"], weights=w)),
            "mean_cec_cmolc_kg": float(np.average(sub["hwsd_cec_soil"], weights=w)),
            "mean_bsat_pct": float(np.average(sub["hwsd_bsat"], weights=w)),
            "mean_nfer_kg_ha_yr": float(np.average(sub["nfer_kg_ha_yr_clean"], weights=w)),
            "alk_released_kmolc_ha": float(tot_alk),
            "sink_exch_kmolc_ha": float(s_ex),
            "sink_nfer_kmolc_ha": float(s_nf),
            "sink_crop_kmolc_ha": float(s_cr),
            "sink_cdr_kmolc_ha": float(s_cd),
            "frac_exch_pct": float(100.0 * s_ex / tot_alk),
            "frac_nfer_pct": float(100.0 * s_nf / tot_alk),
            "frac_crop_pct": float(100.0 * s_cr / tot_alk),
            "frac_cdr_pct": float(100.0 * s_cd / tot_alk),
            "eta_c4_central": float(np.average(sub["eta_c4_central"], weights=w)),
            "eta_c4_lowloss": float(np.average(sub["eta_c4_low"], weights=w)),
            "eta_c4_highloss": float(np.average(sub["eta_c4_high"], weights=w)),
        })
    df_ph = pd.DataFrame(ph_rows)
    df_ph.to_csv(_CP.OUTPUTS_DIR / "c4_ph_class_budget.csv", index=False, encoding="utf-8-sig")

    # 6. Regional decoupling & rank-reversal summary (for Panel d)
    reg_rows = []
    for reg in REG_ORDER:
        sub = df[df["region"] == reg]
        w = sub["cropland_ha"].to_numpy(dtype=float)
        row = {
            "region": reg,
            "reg_short": REG_SHORT[reg],
            "cropland_mha": float(w.sum() / 1e6),
            "mean_ph": float(np.average(sub["pH_alternative_HWSD_D1"], weights=w)),
            "mean_nfer_kg_ha_yr": float(np.average(sub["nfer_kg_ha_yr_clean"], weights=w)),
            "diss_1yr_100um_pct": float(100.0 * np.average(sub["diss_100um_1yr"], weights=w)),
            "diss_75yr_100um_pct": float(100.0 * np.average(sub["diss_100um_75yr"], weights=w)),
            "eta_c4_central": float(np.average(sub["eta_c4_central"], weights=w)),
            "eta_c4_lowloss": float(np.average(sub["eta_c4_low"], weights=w)),
            "eta_c4_highloss": float(np.average(sub["eta_c4_high"], weights=w)),
        }
        for sc in schemes:
            row[f"net_t_ha_{sc}"] = float(np.average(sub[f"net_t_ha_{sc}"], weights=w))
            row[f"total_mt_{sc}"] = float((sub[f"net_t_ha_{sc}"] * w).sum() / 1e6)
        reg_rows.append(row)
    df_reg = pd.DataFrame(reg_rows)
    df_reg.to_csv(_CP.OUTPUTS_DIR / "c4_regional_inversion.csv", index=False, encoding="utf-8-sig")

    # 7. Empirical synthesis table (for Panel c)
    df_emp = build_empirical_synthesis()
    df_emp.to_csv(_CP.OUTPUTS_DIR / "fig2_empirical_eta_synthesis.csv", index=False, encoding="utf-8-sig")

    # Print key verification numbers
    print("=== C4 Mechanistic Ca2+ Fate Budget by Soil pH Class ===")
    print(df_ph[["ph_bin", "cropland_mha", "mean_nfer_kg_ha_yr", "frac_exch_pct", "frac_nfer_pct", "frac_crop_pct", "frac_cdr_pct", "eta_c4_central"]].round(2).to_string(index=False))
    print("\n=== National 75-yr Net CDR (100 um) Across Efficiency Schemes ===")
    for sc in schemes:
        gt = (df[f"net_t_ha_{sc}"] * area).sum() / 1e9
        w_eta = np.average(schemes[sc], weights=area)
        print(f"  {sc:28s}: mean eta={w_eta:.3f} | National Net CDR = {gt:.3f} Gt CO2")
    print("\n=== Regional Weathering Speed vs 75-yr Net CDR (t CO2/ha) ===")
    print(df_reg[["reg_short", "mean_ph", "diss_1yr_100um_pct", "net_t_ha_Ref_Pathway2_pure",
                  "net_t_ha_Su2026_StrictP2_Central", "net_t_ha_C4_Mech_Central",
                  "net_t_ha_Su2026_NetAcid_StrictP2"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
