"""Shared calculation engine for the 2026-12-21 major revision package.

Freezes all 2026-12-18 baseline inputs (read-only) and provides unified, mass-conserving
implementations for:
  1. Annual time-explicit alkalinity budget (C4-Annual) vs quasi-static C4-Static
     with optional dynamic pH buffering feedback.
  2. Multi-structure kinetics (K1 constant f_meta, K2 pH-dependent f_meta, K3 low n_H)
     inverted directly from the n=12 empirical Chinese wollastonite dataset.
  3. Monthly ERA5-Land composite hydrology (rainfed / irrigated upland / paddy)
     supporting parametric perturbation of alpha, irrigated floor, paddy percolation,
     and irrigation product choice.
  4. Supply- and expenditure-constrained deployment allocators (D1 weathering-rate,
     D2 carbon-efficiency per t rock, D3 cost-efficiency per $ / min $/t CO2) under
     both iso-rock and iso-cost constraints.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import sys as _sys
from pathlib import Path as _Path
_LIB = str(_Path(__file__).resolve().parent)
if _LIB not in _sys.path:
    _sys.path.insert(0, _LIB)
import config_paths as _CP  # noqa: E402
CODE_DIR = _CP.CODE_DIR
ROOT_DIR = _CP.ROOT
DATA_DIR = _CP.DATA_DIR
META_DIR = _CP.META_DATA_DIR
OUT_DIR = _CP.REV21_DATA_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)
import assumptions as A  # noqa: E402
import erw_model as M  # noqa: E402

MAT = M.MATERIALS["wollastonite_w694"]
UWP2 = M.CARBONATION_KG_PER_T["wollastonite_w694"]   # 262.9403 kg CO2 / t rock (eta=1)
DOSE = M.APPLICATION_T_PER_HA                         # 20 t / ha
UWP2_T_HA = UWP2 * DOSE / 1000.0                      # 5.258806 t CO2 / ha at X=1, eta=1
ALK_MAX_KMOLC_HA = (DOSE * 1e6 * MAT.phase_fraction / MAT.molar_mass) * 2.0 / 1000.0  # 238.9807
MNR_RES_MT = 40.2874
USGS_PROD_MT_YR = 0.60
ORE_PRICE_USD = 130.0 / A.CNY_PER_USD                 # 19.3631 $/t
GRI_MRV = A.MRV_COST["GRI"]                           # 14.43 $/t CO2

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


def load_master_dataset() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Load and merge all frozen 2,459-grid inputs and pre-extract monthly hydrology matrices."""
    gm = pd.read_csv(_CP.INPUTS_DIR / "grid_master.csv")
    vg = gm[gm["viable"] == True].copy().reset_index(drop=True)  # noqa: E712
    c4 = pd.read_csv(_CP.OUTPUTS_DIR / "c4_grid_budget.csv")
    c6 = pd.read_csv(_CP.OUTPUTS_DIR / "c6_c9_grid.csv")
    moist = pd.read_csv(_CP.INPUTS_DIR / "grid_moisture_0p5.csv")
    ext = pd.read_csv(_CP.INPUTS_DIR / "raster_extract_0p5.csv")

    c4_extra = [c for c in c4.columns if c not in vg.columns or c == "grid_id"]
    df = vg.merge(c4[c4_extra], on="grid_id", how="inner")
    c6_extra = [c for c in c6.columns if c not in df.columns or c == "grid_id"]
    df = df.merge(c6[c6_extra], on="grid_id", how="inner")
    m_extra = [c for c in moist.columns if c not in df.columns or c == "grid_id"]
    df = df.merge(moist[m_extra], on="grid_id", how="inner")
    ext_keep = [c for c in ["grid_id", "phen_double_rice_share", "cirr250_cell_frac_2020"] if c not in df.columns or c == "grid_id"]
    df = df.merge(ext[ext_keep], on="grid_id", how="left")

    assert len(df) == 2459, f"Expected 2459 viable grids, got {len(df)}"

    # Pre-extract 12 x N monthly hydrology arrays for fast recomputation
    n = len(df)
    sw_mat = np.empty((12, n), dtype=float)
    tc_mat = np.empty((12, n), dtype=float)
    t_ann = df["temperature_proxy_C_0_15"].to_numpy(float)
    por = df["porosity"].fillna(0.45).to_numpy(float)
    for m in range(1, 13):
        sw_mat[m - 1] = df[f"swvl1_m{m:02d}"].fillna(0.25).to_numpy(float)
        tc_mat[m - 1] = df[f"tsoil_adj_m{m:02d}"].fillna(pd.Series(t_ann)).to_numpy(float)

    s_eff_raw = np.clip((sw_mat - M.MOISTURE_THETA_R) / np.maximum(por[None, :] - M.MOISTURE_THETA_R, 1e-6), 0.0, 1.0)
    unfrozen = (tc_mat > M.MOISTURE_FREEZE_CUTOFF_C).astype(float)
    dbl_rice = df["phen_double_rice_share"].fillna(0.0).to_numpy(float)
    months = np.arange(1, 13)[:, None]
    warm_irr_mask = (months >= 4) & (months <= 9) & (tc_mat > 10.0)
    paddy_flood_mask = np.where(dbl_rice[None, :] >= 0.25, (months >= 4) & (months <= 10), (months >= 5) & (months <= 8)) & (tc_mat > 5.0)

    # Pre-extract arrays used repeatedly
    ph = df["pH_alternative_HWSD_D1"].to_numpy(float)
    caco3 = np.clip(df["hwsd_tcarbon_eq"].fillna(0.0).to_numpy(float), 0.0, 40.0)
    area = df["cropland_ha"].to_numpy(float)
    ef = df["elec_ef_2022_kg_kwh"].to_numpy(float)
    elec = df["electricity_price_usd_mwh"].to_numpy(float)
    diesel = df["diesel_usd_l"].to_numpy(float)
    dist = df["wollastonite_haul_km"].to_numpy(float)
    emis100_kg_t = M.process_emissions_kg_t(100.0, MAT, ef, dist)["total"]
    emis100_t_ha = emis100_kg_t * DOSE / 1000.0

    # Downstream retention weight per grid: 0 for calcite-prone, 0.5 for transitional, 1.0 for DIC-transport
    zone = df["pathway_tendency_zone"].astype(str)
    down_frac = np.where(zone.str.contains("DIC", na=False), 1.0,
                         np.where(zone.str.contains("Trans", na=False), 0.5, 0.0))

    arrays = {
        "ph": ph,
        "t_ann": t_ann,
        "t_ann_k": t_ann + 273.15,
        "caco3": caco3,
        "area": area,
        "ef": ef,
        "elec": elec,
        "diesel": diesel,
        "dist": dist,
        "emis100_kg_t": emis100_kg_t,
        "emis100_t_ha": emis100_t_ha,
        "exch_pool": df["exch_acid_pool_kmolc_ha"].to_numpy(float),
        "nfer_mol_yr": df["nfer_kg_ha_yr_clean"].to_numpy(float) / 14.007,  # kmol N ha-1 yr-1
        "crop_ca_yr": df["crop_ca_kmolc_ha_yr"].to_numpy(float),
        "non_calc_factor": df["non_calcareous_factor"].to_numpy(float),
        "f_paddy": df["f_paddy"].to_numpy(float),
        "f_irrig_upland": df["f_irrig_upland"].to_numpy(float),
        "f_rainfed": df["f_rainfed"].to_numpy(float),
        "f_irrig_cirr": df["f_irrig_total_cirr2020"].to_numpy(float),
        "f_irrig_mirca": df["f_irrig_mircaos2020"].to_numpy(float),
        "f_irrig_irrimap": df["f_irrig_irrimap2019"].to_numpy(float),
        "f_ht_rainfed": df["f_hydro_thermal_a15"].to_numpy(float),
        "f_ht_c6": df["f_ht_c6_composite"].to_numpy(float),
        "tc_mat": tc_mat,
        "s_eff_raw": s_eff_raw,
        "unfrozen": unfrozen,
        "warm_irr_mask": warm_irr_mask,
        "paddy_flood_mask": paddy_flood_mask,
        "down_frac": down_frac,
        "region": df["region"].to_numpy(),
    }
    return df, arrays


# --------------------------------------------------------------------------------------
# Multi-structure kinetics (K1, K2, K3) from n=12 empirical observations
# --------------------------------------------------------------------------------------
def make_kinetics(n_h: float = 0.40, log_k_acid: float = -5.37,
                  log_k_neut: float = -8.88, ea_kj: float = 54.7) -> dict:
    return {
        "mechanisms": [
            {"name": "acid", "log_k": float(log_k_acid), "n_h": float(n_h), "ea_kj": float(ea_kj)},
            {"name": "neutral", "log_k": float(log_k_neut), "n_h": 0.0, "ea_kj": float(ea_kj)},
        ],
        "combine": "max",
        "t_ref": 298.15,
    }


def load_empirical_kinetic_calibration() -> dict:
    """Invert f_meta across n_H in {0.1, 0.2, 0.4} and fit K2 from n=12 Chinese observations."""
    obs = pd.read_csv(META_DIR / "empirical_dissolution_n12.csv", encoding="utf-8-sig")
    p80_ref = 75.0
    out = {"obs": obs, "f_by_nh": {}}
    for nh in (0.1, 0.2, 0.4):
        kin = make_kinetics(n_h=nh)
        f_vals = []
        for r in obs.itertuples():
            r_lab = float(M.bet_rate(kin, np.array([r.pH_mid]), np.array([r.T_eff_C + 273.15]))[0])
            yrs = r.Duration_days / 365.25
            target = r.Weathering_measured_pct / 100.0

            def resid(log10_f: float) -> float:
                return float(M.dissolved_fraction(np.array([r_lab * (10.0 ** log10_f)]), np.array([yrs]), MAT, p80_ref)[0]) - target

            f_vals.append(float(10.0 ** brentq(resid, -8.0, 4.0, xtol=1e-10)))
        out["f_by_nh"][nh] = np.array(f_vals, dtype=float)

    # K2 OLS fit on full n=12 and excl-ID51 n=11
    ph_obs = obs["pH_mid"].to_numpy(float)
    logf_04 = np.log10(out["f_by_nh"][0.4])
    b12, a12 = np.polyfit(ph_obs - 6.0, logf_04, 1)
    m11 = obs["ID"].to_numpy() != 51
    b11, a11 = np.polyfit(ph_obs[m11] - 6.0, logf_04[m11], 1)
    out["k2_full12"] = (float(a12), float(b12))
    out["k2_excl11"] = (float(a11), float(b11))
    out["ph_obs"] = ph_obs
    out["logf_04"] = logf_04
    return out


def compute_composite_f_ht(arrays: dict[str, np.ndarray],
                           alpha: float = 1.5,
                           s_eff_irr_min: float = 0.65,
                           irrig_product: str = "cirr250",
                           ea_kj: float = 54.7,
                           n_h: float = 0.40,
                           hydro_mode: str = "c6") -> np.ndarray:
    """Compute grid-level hydro-thermal modifier f_ht under specified hydrology & kinetics."""
    # Temperature-only relative Arrhenius weight per month: exp(-Ea/R * (1/Tm - 1/Tann))
    # Exact match with compute_fig3_c6_c9.py because pH cancels in R_BET(pH, Tm)/R_BET(pH, Tann)!
    tc_mat = arrays["tc_mat"]
    t_ann_k = arrays["t_ann_k"]
    arr_rel = np.exp(-ea_kj * 1000.0 / M.K_GAS * (1.0 / (tc_mat + 273.15) - 1.0 / t_ann_k[None, :]))
    unfrozen = arrays["unfrozen"]
    s_raw = arrays["s_eff_raw"]

    f_rain = np.mean(arr_rel * (s_raw ** alpha) * unfrozen, axis=0)
    if hydro_mode == "rainfed":
        return f_rain

    s_irr = np.where(arrays["warm_irr_mask"], np.maximum(s_raw, s_eff_irr_min), s_raw)
    s_pad = np.where(arrays["paddy_flood_mask"], 1.0, s_raw)
    f_irru = np.mean(arr_rel * (s_irr ** alpha) * unfrozen, axis=0)
    f_padd = np.mean(arr_rel * (s_pad ** alpha) * unfrozen, axis=0)

    f_p = arrays["f_paddy"]
    if irrig_product == "cirr250":
        f_itot = arrays["f_irrig_cirr"]
    elif irrig_product == "irrimap":
        f_itot = np.maximum(f_p, arrays["f_irrig_irrimap"])
    elif irrig_product == "mircaos":
        f_itot = np.maximum(f_p, arrays["f_irrig_mirca"])
    else:
        raise ValueError(f"Unknown irrig_product: {irrig_product}")

    f_iu = np.clip(f_itot - f_p, 0.0, 1.0)
    f_rf = np.clip(1.0 - f_p - f_iu, 0.0, 1.0)
    return f_rf * f_rain + f_iu * f_irru + f_p * f_padd


# --------------------------------------------------------------------------------------
# Dissolution trajectory integration (static pH or dynamic pH buffering)
# --------------------------------------------------------------------------------------
def compute_dissolution_trajectory(
    ph0: np.ndarray,
    t_ann_k: np.ndarray,
    f_ht: np.ndarray,
    f_meta_grid: np.ndarray | float,
    kinetics: dict,
    p80_um: float = 100.0,
    years: int = 75,
    dph_mode: str = "none",
    sigma: float = M.LOGNORMAL_SIGMA,
    ssa_a: float = MAT.ssa_a,
    molar_volume: float = MAT.molar_volume,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute annual cumulative dissolved fraction X_hist[0..years, N] and pH_hist[0..years, N]."""
    n_g = len(ph0)
    d0 = M.diameter_bins(p80_um, sigma=sigma, n=M.N_BINS)
    # Roughness ratio with configurable ssa_a
    ssa_bet = 10.0 ** (ssa_a + MAT.ssa_b * np.log10(d0 * 1e6))
    ssa_geo = 6.0 / (MAT.density * d0 * 1e2)
    rf_geo = ssa_bet / ssa_geo

    if dph_mode == "none":
        r_bet = M.bet_rate(kinetics, ph0, t_ann_k) * f_meta_grid * f_ht
        # Vectorized closed-form across all years 1..years
        yrs = np.arange(0, years + 1, dtype=float)
        # r_geo: (N, B); retreat: (T, N, B) -> compute loop over T to keep memory small
        r_geo = r_bet[:, None] * rf_geo[None, :]
        coef = 2.0 * r_geo * molar_volume * M.SEC_PER_YEAR / d0[None, :]
        X_hist = np.zeros((years + 1, n_g), dtype=float)
        for t in range(1, years + 1):
            rem = np.clip(1.0 - coef * float(t), 0.0, 1.0)
            X_hist[t] = np.mean(1.0 - rem ** 3, axis=1)
        ph_hist = np.broadcast_to(ph0[None, :], (years + 1, n_g)).copy()
        return X_hist, ph_hist

    # Dynamic pH buffering coupled step-by-step
    if dph_mode == "buffered_realistic":
        dph_max = np.where(ph0 < 6.5, 0.5, np.where(ph0 <= 7.5, 0.3, 0.1))
    elif dph_mode == "buffered_strong":
        dph_max = np.where(ph0 < 6.5, 1.0, np.where(ph0 <= 7.5, 0.5, 0.1))
    else:
        raise ValueError(f"Unknown dph_mode: {dph_mode}")

    d_rem = np.broadcast_to(d0[None, :], (n_g, len(d0))).copy()
    X_hist = np.zeros((years + 1, n_g), dtype=float)
    ph_hist = np.zeros((years + 1, n_g), dtype=float)
    ph_hist[0] = ph0
    X_prev = np.zeros(n_g, dtype=float)

    for t in range(1, years + 1):
        ph_cur = np.clip(ph0 + dph_max * X_prev, 3.0, 10.5)
        r_bet = M.bet_rate(kinetics, ph_cur, t_ann_k) * f_meta_grid * f_ht
        r_geo = r_bet[:, None] * rf_geo[None, :]
        retreat_dt = 2.0 * r_geo * molar_volume * M.SEC_PER_YEAR
        d_rem = np.maximum(0.0, d_rem - retreat_dt)
        X_cur = np.mean(1.0 - (d_rem / d0[None, :]) ** 3, axis=1)
        X_hist[t] = X_cur
        ph_hist[t] = np.clip(ph0 + dph_max * X_cur, 3.0, 10.5)
        X_prev = X_cur

    return X_hist, ph_hist


# --------------------------------------------------------------------------------------
# Annual Time-Explicit Alkalinity Budget (C4-Annual) vs Quasi-Static (C4-Static)
# --------------------------------------------------------------------------------------
def non_calc_factor_fn(ph: np.ndarray, caco3: np.ndarray) -> np.ndarray:
    return np.clip((7.5 - ph) / 1.0, 0.0, 1.0) * np.clip((2.0 - caco3) / 2.0, 0.0, 1.0)


def simulate_alkalinity_budget(
    X_hist: np.ndarray,
    ph_hist: np.ndarray,
    arrays: dict[str, np.ndarray],
    mode: str = "ann_active95_seq",
    f_exch: float = 0.50,
    s_n: float = 0.90,
    crop_mult: float = 1.0,
    win_yr: float = 5.0,
    tau_exch: float = 2.0,
    loss_cap: float = 1.00,
    alk_max: float = ALK_MAX_KMOLC_HA,
    phase_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    """Run annual time-explicit or quasi-static C4 alkalinity budget over t=1..T.

    Modes:
      - 'static'             : Frozen 2026-12-18 quasi-static 75-yr average eta * X(t)
      - 'ann_win5_seq'       : Annual explicit; 5-yr N/crop window; priority sequential exch neutralization
      - 'ann_win5_relax'     : Annual explicit; 5-yr N/crop window; exponential relaxation (tau_exch) for exch
      - 'ann_active95_seq'   : Annual explicit; physical active duration X(t-1)<0.95; priority sequential exch
      - 'ann_active95_relax' : Annual explicit; physical active duration X(t-1)<0.95; exponential relaxation exch
      - 'ann_residual_seq'   : Annual explicit; smooth residual-mineral weight w(t)=1-X(t-1); priority seq exch
      - 'ann_fullflux_seq'   : Annual explicit; all years t=1..75 flux-capped by annual release; priority seq exch
      - 'ann_fullflux_relax' : Annual explicit; all years t=1..75 flux-capped; exponential relaxation exch
    """
    T = X_hist.shape[0] - 1
    n_g = X_hist.shape[1]
    ph0 = ph_hist[0]
    caco3 = arrays["caco3"]
    exch_pool0 = arrays["exch_pool"] * f_exch * np.where(ph0 > 7.5, 0.0, 1.0)
    nfer_mol = arrays["nfer_mol_yr"]
    crop_yr = arrays["crop_ca_yr"] * crop_mult
    alk_max_use = alk_max * phase_scale

    if mode == "static":
        # Exact reproduction of compute_fig2_c4_budget.py / run_stage2_revision_20261214.py
        alk_rel_T = alk_max_use * X_hist[T]
        s_exch = exch_pool0
        s_nfer = nfer_mol * 0.92 * s_n * win_yr * non_calc_factor_fn(ph0, caco3)
        s_crop = crop_yr * win_yr
        tot_sink = s_exch + s_nfer + s_crop
        denom = np.maximum(alk_rel_T, 1e-6)
        cap_use = min(loss_cap, 0.85) if loss_cap == 0.85 else loss_cap
        scale = np.where(tot_sink > cap_use * denom, (cap_use * denom) / np.maximum(tot_sink, 1e-6), 1.0)
        eta_const = np.clip((denom - tot_sink * scale) / denom, 1.0 - cap_use, 1.0)
        cum_rel = alk_max_use * X_hist
        cum_eff = cum_rel * eta_const[None, :]
        eta_cum = np.broadcast_to(eta_const[None, :], (T + 1, n_g)).copy()
        return {
            "cum_alk_rel": cum_rel,
            "cum_alk_eff": cum_eff,
            "eta_cum": eta_cum,
            "eta_end": eta_const,
            "sink_exch_tot": s_exch * scale,
            "sink_nfer_tot": s_nfer * scale,
            "sink_crop_tot": s_crop * scale,
            "exch_rem_hist": np.zeros((T + 1, n_g)),
            "mass_balance_err": np.zeros(n_g),
        }

    # Annual time-explicit accounting
    is_relax = mode.endswith("_relax")
    relax_frac = 1.0 - np.exp(-1.0 / tau_exch)

    cum_rel = np.zeros((T + 1, n_g), dtype=float)
    cum_eff = np.zeros((T + 1, n_g), dtype=float)
    exch_rem_hist = np.zeros((T + 1, n_g), dtype=float)
    exch_rem = exch_pool0.copy()
    exch_rem_hist[0] = exch_rem

    sink_exch_tot = np.zeros(n_g, dtype=float)
    sink_nfer_tot = np.zeros(n_g, dtype=float)
    sink_crop_tot = np.zeros(n_g, dtype=float)

    for t in range(1, T + 1):
        dX = np.maximum(0.0, X_hist[t] - X_hist[t - 1])
        dA_rel = alk_max_use * dX
        ph_cur = ph_hist[t - 1]
        r_nfer_cur = nfer_mol * 0.92 * s_n * non_calc_factor_fn(ph_cur, caco3)

        # Active weighting for flux sinks (nitrification & crop Ca)
        if "win5" in mode:
            w_act = 1.0 if t <= int(round(win_yr)) else 0.0
        elif "active95" in mode:
            # Physically active while reactive mineral has not reached 95% depletion (or >0.5%/yr dissolving)
            w_act = np.where((X_hist[t - 1] < 0.95) | (dX >= 0.005), 1.0, 0.0)
        elif "residual" in mode:
            # Smoothly proportional to remaining reactive mineral fraction (1 - X(t-1))
            w_act = np.clip(1.0 - X_hist[t - 1], 0.0, 1.0)
        elif "fullflux" in mode:
            w_act = 1.0
        else:
            raise ValueError(f"Unknown mode: {mode}")

        d_exch = exch_rem * relax_frac if is_relax else exch_rem
        d_nfer = r_nfer_cur * w_act
        d_crop = crop_yr * w_act

        cap_yr = loss_cap * dA_rel
        # Priority sequential consumption:
        # 1) Exchangeable acidity (strong pre-existing acid pool)
        s_ex = np.minimum(d_exch, cap_yr)
        u1 = cap_yr - s_ex
        # 2) Annual nitrification protons (strong mineral acid HNO3)
        s_nf = np.minimum(d_nfer, u1)
        u2 = u1 - s_nf
        # 3) Crop harvest Ca export
        s_cr = np.minimum(d_crop, u2)

        dA_eff = np.maximum(0.0, dA_rel - (s_ex + s_nf + s_cr))
        exch_rem = np.maximum(0.0, exch_rem - s_ex)

        cum_rel[t] = cum_rel[t - 1] + dA_rel
        cum_eff[t] = cum_eff[t - 1] + dA_eff
        exch_rem_hist[t] = exch_rem
        sink_exch_tot += s_ex
        sink_nfer_tot += s_nf
        sink_crop_tot += s_cr

    eta_cum = np.where(cum_rel > 1e-9, cum_eff / np.maximum(cum_rel, 1e-9), 1.0)
    eta_cum[0] = 1.0
    eta_end = eta_cum[T]
    mb_err = np.abs((sink_exch_tot + sink_nfer_tot + sink_crop_tot + cum_eff[T]) - cum_rel[T])

    return {
        "cum_alk_rel": cum_rel,
        "cum_alk_eff": cum_eff,
        "eta_cum": eta_cum,
        "eta_end": eta_end,
        "sink_exch_tot": sink_exch_tot,
        "sink_nfer_tot": sink_nfer_tot,
        "sink_crop_tot": sink_crop_tot,
        "exch_rem_hist": exch_rem_hist,
        "mass_balance_err": mb_err,
    }


def net_cdr_from_budget(cum_alk_eff: np.ndarray, emis100_t_ha: np.ndarray,
                        down_retention_factor: np.ndarray | float = 1.0,
                        clip_zero: bool = True) -> np.ndarray:
    """Convert cumulative effective alkalinity [kmol_c/ha] to net CDR [t CO2/ha] (P2 basis)."""
    # 1 kmol_c alkalinity -> 0.5 kmol Ca -> 0.5 kmol CO2 (P2) = 0.5 * 44.0095 / 1000 t CO2
    gross_t_ha = cum_alk_eff * (0.5 * M.MOLAR_CO2 / 1000.0) * down_retention_factor
    net = gross_t_ha - emis100_t_ha
    return np.maximum(0.0, net) if clip_zero else net


def find_crossover_year(diff_series: np.ndarray, start_year: int = 2025) -> tuple[float, float]:
    """Find first crossing (t_yr, calendar_year) where diff_series[t] >= 0 for t=1..T.

    Expects diff_series of length T+1 (t=0..T) or T (t=1..T). Uses linear interpolation.
    """
    if len(diff_series) == 76:
        vals = diff_series[1:]
    else:
        vals = diff_series
    years = np.arange(1, len(vals) + 1, dtype=float)
    idx = np.where(vals >= 0.0)[0]
    if len(idx) == 0:
        return np.nan, np.nan
    k = int(idx[0])
    if k == 0:
        t_c = 1.0
    else:
        denom = vals[k] - vals[k - 1]
        t_c = float(years[k - 1] + (0.0 - vals[k - 1]) / denom) if abs(denom) > 1e-12 else float(years[k])
    return t_c, float(start_year + t_c)
