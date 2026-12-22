"""Task 2 (Comment 2): Joint Structural-Parametric Uncertainty & Grouped Sobol Variance Decomposition.

Implements a paired two-layer joint uncertainty analysis (N = 2,000 posterior draws from A U B,
plus 4 Saltelli cross-matrices A_B^(g) for exact grouped Sobol first-order S_g and total-effect S_Tg):
  - Layer 1 (Fixed Benchmark Supply: 40.29 Mt MNR reserves, 0.60 Mt/yr USGS output):
      G1 Kinetics (K1/K2/K3 structure + f_meta + Ea + SSA + sigma + purity + dyn-pH switch)
      G2 Acidity  (C4-Annual structure + Seq/Relax + f_exch + s_N + crop_mult + calc_shift + downstream retention)
      G3 Hydrology (CIrrMap250/IrriMapCN/MIRCA-OS + alpha + s_eff_irr + hydro_scale)
      G4 Econ/LCA (ore price + MRV + haul/energy cost + grid EF)
  - Layer 2 (Full 4D Joint including Supply Uncertainty):
      Same G1-G3, with G4 additionally propagating Reserve Cap (0.5x-2.0x MNR) and
      Annual Mine Output (0.30-1.50 Mt/yr).

Also records paired D1 vs D2 vs D3 (2050 & 2100, iso-rock & iso-cost) gap distributions for Task 3.

Outputs saved under: data/revision_20261221/
  - joint_mc_draws_2000.csv
  - joint_posterior_summary.csv
  - joint_robustness_probabilities.csv
  - sobol_variance_decomposition.csv
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LIB = str(_Path(__file__).resolve().parent.parent / "lib")
if _LIB not in _sys.path:
    _sys.path.insert(0, _LIB)
import config_paths as _CP  # noqa: E402
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

import core_engine as E


def sample_pert(u: np.ndarray, lo: float, mode: float, hi: float, lam: float = 4.0) -> np.ndarray:
    """Inverse-CDF Modified-PERT transform from Uniform(0,1) array u."""
    span = hi - lo
    if span <= 0:
        return np.full_like(u, mode, dtype=float)
    a = 1.0 + lam * (mode - lo) / span
    b = 1.0 + lam * (hi - mode) / span
    return lo + span * beta_dist.ppf(np.clip(u, 1e-6, 1.0 - 1e-6), a, b)


def draw_parameter_table(n: int, rng: np.random.Generator, cal: dict) -> pd.DataFrame:
    """Draw N independent parameter vectors grouped into G1_Kinetics, G2_Acidity, G3_Hydrology, G4_SupplyEcon."""
    # Helper for stratified Latin Hypercube Uniforms per dimension
    def lhs_u(k: int) -> np.ndarray:
        out = np.empty((n, k), dtype=float)
        base = (np.arange(n) + 0.5) / n
        for j in range(k):
            jitter = (rng.random(n) - 0.5) / n
            col = np.clip(base + jitter, 1e-6, 1.0 - 1e-6)
            rng.shuffle(col)
            out[:, j] = col
        return out

    u = lhs_u(24)

    # --- Group 1: Kinetics (structure + continuous params) ---
    # Equal 1/3 weight across empirical structures K1 (nH=0.4), K2 (pH-dep), K3 (1/6 nH=0.2, 1/6 nH=0.1)
    kin_struct = np.where(
        u[:, 0] < 1.0 / 3.0, "K1_nH04",
        np.where(u[:, 0] < 2.0 / 3.0, "K2_pHdep",
                 np.where(u[:, 0] < 5.0 / 6.0, "K3_nH02", "K3_nH01"))
    )
    # Within-structure log10(f_meta) quantile u[:, 1]
    f_u = u[:, 1]
    ea_kj = sample_pert(u[:, 2], 49.2, 54.7, 60.2)
    ssa_a = sample_pert(u[:, 3], 5.24, 5.44, 5.64)
    sigma = sample_pert(u[:, 4], 0.35, 0.50, 0.65)
    purity = sample_pert(u[:, 5], 0.625, 0.694, 0.763)
    dph_mode = np.where(u[:, 6] < 0.50, "none", "buffered_realistic")

    # Pre-map structure-specific f_meta or K2 (a, b)
    f_nh_stats = {}
    for nh in (0.1, 0.2, 0.4):
        vals = np.log10(cal["f_by_nh"][nh])
        f_nh_stats[nh] = (float(np.percentile(vals, 10)), float(np.median(vals)), float(np.percentile(vals, 90)))

    # K2 slope/intercept uncertainty from OLS fit (full12 vs excl11 + residual scatter)
    a12, b12 = cal["k2_full12"]
    a11, b11 = cal["k2_excl11"]
    k2_a = sample_pert(f_u, min(a12, a11) - 0.25, 0.5 * (a12 + a11), max(a12, a11) + 0.25)
    k2_b = sample_pert(u[:, 7], 0.12, 0.5 * (b12 + b11), 0.42)

    f_meta_scalar = np.empty(n, dtype=float)
    for i in range(n):
        ks = kin_struct[i]
        if ks == "K1_nH04":
            lo, md, hi = f_nh_stats[0.4]
            f_meta_scalar[i] = 10.0 ** float(sample_pert(np.array([f_u[i]]), lo, md, hi)[0])
        elif ks == "K3_nH02":
            lo, md, hi = f_nh_stats[0.2]
            f_meta_scalar[i] = 10.0 ** float(sample_pert(np.array([f_u[i]]), lo, md, hi)[0])
        elif ks == "K3_nH01":
            lo, md, hi = f_nh_stats[0.1]
            f_meta_scalar[i] = 10.0 ** float(sample_pert(np.array([f_u[i]]), lo, md, hi)[0])
        else:
            f_meta_scalar[i] = np.nan  # uses k2_a, k2_b

    # --- Group 2: Acidity & Alkalinity Accounting ---
    # 4 annual time-explicit structures spanning window & relaxation uncertainty
    alk_struct = np.where(
        u[:, 8] < 0.35, "ann_active95_seq",
        np.where(u[:, 8] < 0.65, "ann_win5_seq",
                 np.where(u[:, 8] < 0.85, "ann_fullflux_seq", "ann_active95_relax"))
    )
    f_exch = sample_pert(u[:, 9], 0.30, 0.50, 0.70)
    s_n = sample_pert(u[:, 10], 0.60, 0.90, 1.10)
    crop_mult = sample_pert(u[:, 11], 0.80, 1.00, 1.20)
    down_ret = 0.75 + 0.15 * u[:, 12]  # Uniform[0.75, 0.90]
    loss_cap = np.where(u[:, 13] < 0.75, 1.00, 0.85)

    # --- Group 3: Hydrology ---
    irrig_prod = np.where(
        u[:, 14] < 1.0 / 3.0, "cirr250",
        np.where(u[:, 14] < 2.0 / 3.0, "irrimap", "mircaos")
    )
    alpha = sample_pert(u[:, 15], 1.0, 1.5, 2.0)
    s_eff_irr = 0.55 + 0.20 * u[:, 16]  # Uniform[0.55, 0.75]
    hydro_scale = sample_pert(u[:, 17], 0.85, 1.00, 1.15)

    # --- Group 4: Supply & Economics ---
    ore_price = sample_pert(u[:, 18], 12.0, E.ORE_PRICE_USD, 38.6)
    mrv_cost = sample_pert(u[:, 19], 10.0, E.GRI_MRV, 50.85)
    cost_ops_mult = sample_pert(u[:, 20], 0.80, 1.00, 1.25)  # transport + energy + application
    ef_mult = sample_pert(u[:, 21], 0.60, 1.00, 1.10)        # grid decarbonization uncertainty
    res_mult = sample_pert(u[:, 22], 0.50, 1.00, 2.00)       # 20.1 - 80.6 Mt reserves
    ann_prod = sample_pert(u[:, 23], 0.30, 0.60, 1.50)       # 0.30 - 1.50 Mt/yr mine output

    return pd.DataFrame({
        # G1
        "kin_struct": kin_struct, "f_meta_scalar": f_meta_scalar, "k2_a": k2_a, "k2_b": k2_b,
        "ea_kj": ea_kj, "ssa_a": ssa_a, "sigma": sigma, "purity": purity, "dph_mode": dph_mode,
        # G2
        "alk_struct": alk_struct, "f_exch": f_exch, "s_n": s_n, "crop_mult": crop_mult,
        "down_ret": down_ret, "loss_cap": loss_cap,
        # G3
        "irrig_prod": irrig_prod, "alpha": alpha, "s_eff_irr": s_eff_irr, "hydro_scale": hydro_scale,
        # G4
        "ore_price": ore_price, "mrv_cost": mrv_cost, "cost_ops_mult": cost_ops_mult,
        "ef_mult": ef_mult, "res_mult": res_mult, "ann_prod": ann_prod,
    })


def fast_dissolution_32bin(
    ph0: np.ndarray, t_ann_k: np.ndarray, f_ht: np.ndarray, f_meta_grid: np.ndarray | float,
    kinetics: dict, dph_mode: str, sigma: float, ssa_a: float, years: int = 75
) -> tuple[np.ndarray, np.ndarray]:
    """Fast 32-bin quadrature dissolution trajectory (max error < 0.0007 vs 128-bin)."""
    n_g = len(ph0)
    d0 = E.M.diameter_bins(100.0, sigma=sigma, n=32)
    ssa_bet = 10.0 ** (ssa_a + E.MAT.ssa_b * np.log10(d0 * 1e6))
    rf_geo = ssa_bet / (6.0 / (E.MAT.density * d0 * 1e2))

    if dph_mode == "none":
        r_bet = E.M.bet_rate(kinetics, ph0, t_ann_k) * f_meta_grid * f_ht
        coef = (2.0 * E.MAT.molar_volume * E.M.SEC_PER_YEAR) * (r_bet[:, None] * rf_geo[None, :]) / d0[None, :]
        X_hist = np.zeros((years + 1, n_g), dtype=float)
        for t in range(1, years + 1):
            rem = np.clip(1.0 - coef * float(t), 0.0, 1.0)
            X_hist[t] = np.mean(1.0 - rem ** 3, axis=1)
        ph_hist = np.broadcast_to(ph0[None, :], (years + 1, n_g))
        return X_hist, ph_hist

    dph_max = np.where(ph0 < 6.5, 0.5, np.where(ph0 <= 7.5, 0.3, 0.1))
    d_rem = np.broadcast_to(d0[None, :], (n_g, 32)).copy()
    X_hist = np.zeros((years + 1, n_g), dtype=float)
    ph_hist = np.zeros((years + 1, n_g), dtype=float)
    ph_hist[0] = ph0
    X_prev = np.zeros(n_g, dtype=float)
    step_const = 2.0 * E.MAT.molar_volume * E.M.SEC_PER_YEAR

    for t in range(1, years + 1):
        ph_cur = np.clip(ph0 + dph_max * X_prev, 3.0, 10.5)
        r_bet = E.M.bet_rate(kinetics, ph_cur, t_ann_k) * f_meta_grid * f_ht
        d_rem = np.maximum(0.0, d_rem - step_const * (r_bet[:, None] * rf_geo[None, :]))
        X_cur = np.mean(1.0 - (d_rem / d0[None, :]) ** 3, axis=1)
        X_hist[t] = X_cur
        ph_hist[t] = np.clip(ph0 + dph_max * X_cur, 3.0, 10.5)
        X_prev = X_cur
    return X_hist, ph_hist


def fast_allocate_rock(order: np.ndarray, rock_cap_mt: np.ndarray, net_kg_t: np.ndarray,
                       cost_rock_usd_t: np.ndarray, mrv_usd_t: float, budget_mt: float,
                       is_north: np.ndarray, is_sw: np.ndarray) -> tuple[float, float, float, float, float]:
    """Fast vectorized rock-budget allocation returning (net_mt, tot_cost_musd, w_cost_usd_t, north_pct, sw_pct)."""
    if len(order) == 0:
        return 0.0, 0.0, np.nan, 0.0, 0.0
    caps = rock_cap_mt[order]
    cum = np.cumsum(caps)
    k = int(np.searchsorted(cum, budget_mt, side="left"))
    if k >= len(order):
        alloc = caps
        sel = order
    else:
        sel = order[: k + 1]
        alloc = caps[: k + 1].copy()
        prev = cum[k - 1] if k > 0 else 0.0
        alloc[k] = max(0.0, budget_mt - prev)

    tot_rock = float(alloc.sum())
    if tot_rock <= 1e-12:
        return 0.0, 0.0, np.nan, 0.0, 0.0
    net_mt = float(np.sum(alloc * net_kg_t[sel] / 1000.0))
    cost_supply_musd = float(np.sum(alloc * cost_rock_usd_t[sel]))
    tot_cost_musd = cost_supply_musd + net_mt * mrv_usd_t
    w_cost = tot_cost_musd / net_mt if net_mt > 0 else np.nan
    n_pct = float(np.sum(alloc[is_north[sel]]) / tot_rock * 100.0)
    sw_pct = float(np.sum(alloc[is_sw[sel]]) / tot_rock * 100.0)
    return net_mt, tot_cost_musd, w_cost, n_pct, sw_pct


def fast_allocate_cost(order: np.ndarray, rock_cap_mt: np.ndarray, net_kg_t: np.ndarray,
                       cost_rock_usd_t: np.ndarray, mrv_usd_t: float,
                       budget_musd: float, max_rock_mt: float) -> tuple[float, float]:
    """Allocate grids by order until cumulative total cost (supply + MRV) hits budget_musd (or rock cap)."""
    if len(order) == 0 or budget_musd <= 0:
        return 0.0, 0.0
    cost_per_t_rock_all = cost_rock_usd_t[order] + (net_kg_t[order] / 1000.0) * mrv_usd_t
    caps = rock_cap_mt[order]
    grid_cost = caps * cost_per_t_rock_all
    cum_c = np.cumsum(grid_cost)
    k = int(np.searchsorted(cum_c, budget_musd, side="left"))
    if k >= len(order):
        alloc = caps.copy()
        sel = order
    else:
        sel = order[: k + 1]
        alloc = caps[: k + 1].copy()
        prev = cum_c[k - 1] if k > 0 else 0.0
        rem_b = max(0.0, budget_musd - prev)
        alloc[k] = min(caps[k], rem_b / max(cost_per_t_rock_all[k], 1e-12))

    # Also enforce physical reserve ceiling max_rock_mt if exceeded
    if alloc.sum() > max_rock_mt:
        cum_r = np.cumsum(alloc)
        kr = int(np.searchsorted(cum_r, max_rock_mt, side="left"))
        sel = sel[: kr + 1]
        alloc = alloc[: kr + 1].copy()
        prev_r = cum_r[kr - 1] if kr > 0 else 0.0
        alloc[kr] = max(0.0, max_rock_mt - prev_r)

    net_mt = float(np.sum(alloc * net_kg_t[sel] / 1000.0))
    rock_mt = float(alloc.sum())
    return net_mt, rock_mt


def fast_annual_cohorts_2050(order: np.ndarray, rock_cap_mt: np.ndarray, net_age_kg_t: np.ndarray,
                             ann_mt: float, res_cap_mt: float) -> float:
    """Convolve annual cohorts 2025..2049 (ages 25..1 yr) along priority order up to res_cap_mt."""
    if len(order) == 0:
        return 0.0
    caps = rock_cap_mt[order]
    cum_cap = np.cumsum(caps)
    max_avail = float(cum_cap[-1])
    tot_net_mt = 0.0
    cur = 0.0
    rem_res = res_cap_mt
    for y_idx in range(25):
        age = 25 - y_idx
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
                tot_net_mt += ov * max(0.0, net_age_kg_t[age, g]) / 1000.0
        cur += add
        rem_res -= add
    return tot_net_mt


def evaluate_batch(params: pd.DataFrame, arr: dict[str, np.ndarray],
                   precomp: dict[str, np.ndarray]) -> pd.DataFrame:
    """Evaluate all rows of params and return paired Layer-1 (fixed supply) & Layer-2 (uncertain supply) metrics."""
    ph0 = arr["ph"]
    t_ann_k = arr["t_ann_k"]
    area = arr["area"]
    rock_cap_mt = area * E.DOSE / 1e6
    down_frac = arr["down_frac"]
    m_sw = precomp["m_sw"]
    m_nc = precomp["m_nc"]
    m_nw = precomp["m_nw"]
    is_north = precomp["is_north"]
    w_sw = area[m_sw]
    w_nc = area[m_nc]
    w_nw = area[m_nw]

    # Base stage emissions and ops cost at 100 um for fast linear scaling
    e_fixed_kg_t = precomp["e_fixed_kg_t"]  # mining + transport + application
    e_grind_kg_t = precomp["e_grind_kg_t"]  # grinding (scales with grid EF)
    c_ops_base = precomp["c_ops_base"]      # grinding + transport + application (scales with cost_ops_mult)

    rows = []
    n = len(params)
    for idx in range(n):
        p = params.iloc[idx]
        ks = p["kin_struct"]
        if ks == "K1_nH04":
            kin = E.make_kinetics(n_h=0.40, ea_kj=p["ea_kj"])
            f_meta_g = float(p["f_meta_scalar"])
        elif ks == "K3_nH02":
            kin = E.make_kinetics(n_h=0.20, ea_kj=p["ea_kj"])
            f_meta_g = float(p["f_meta_scalar"])
        elif ks == "K3_nH01":
            kin = E.make_kinetics(n_h=0.10, ea_kj=p["ea_kj"])
            f_meta_g = float(p["f_meta_scalar"])
        else:  # K2_pHdep
            kin = E.make_kinetics(n_h=0.40, ea_kj=p["ea_kj"])
            f_meta_g = np.clip(10.0 ** (p["k2_a"] + p["k2_b"] * (ph0 - 6.0)), 1e-4, 1.0)

        f_ht = E.compute_composite_f_ht(
            arr, alpha=float(p["alpha"]), s_eff_irr_min=float(p["s_eff_irr"]),
            irrig_product=str(p["irrig_prod"]), ea_kj=float(p["ea_kj"]), hydro_mode="c6"
        ) * float(p["hydro_scale"])

        X_h, ph_h = fast_dissolution_32bin(
            ph0, t_ann_k, f_ht, f_meta_g, kin, str(p["dph_mode"]),
            sigma=float(p["sigma"]), ssa_a=float(p["ssa_a"]), years=75
        )

        phase_scale = float(p["purity"]) / E.MAT.phase_fraction
        bud = E.simulate_alkalinity_budget(
            X_h, ph_h, arr, mode=str(p["alk_struct"]),
            f_exch=float(p["f_exch"]), s_n=float(p["s_n"]),
            crop_mult=float(p["crop_mult"]), loss_cap=float(p["loss_cap"]),
            phase_scale=phase_scale
        )

        # Emissions and costs
        emis_kg_t = e_fixed_kg_t + e_grind_kg_t * float(p["ef_mult"])
        emis_t_ha = emis_kg_t * E.DOSE / 1000.0
        cost_rock = float(p["ore_price"]) + c_ops_base * float(p["cost_ops_mult"])
        mrv = float(p["mrv_cost"])

        # Downstream retention factor (soil-zone vs downstream-adjusted)
        ret_grid = (1.0 - down_frac) + down_frac * float(p["down_ret"])
        # Soil-zone net CDR trajectories (t CO2 / ha)
        net_h_soil = E.net_cdr_from_budget(bud["cum_alk_eff"], emis_t_ha[None, :], 1.0, clip_zero=True)
        # Downstream-adjusted net CDR trajectories (t CO2 / ha)
        net_h_ret = E.net_cdr_from_budget(bud["cum_alk_eff"], emis_t_ha[None, :], ret_grid[None, :], clip_zero=True)

        # Regional crossover metrics (soil-zone primary & downstream-retained)
        sw_tr = np.average(net_h_soil[:, m_sw], axis=1, weights=w_sw)
        nc_tr = np.average(net_h_soil[:, m_nc], axis=1, weights=w_nc)
        nw_tr = np.average(net_h_soil[:, m_nw], axis=1, weights=w_nw)

        t_nc, cal_nc = E.find_crossover_year(nc_tr - sw_tr)
        t_nw, cal_nw = E.find_crossover_year(nw_tr - sw_tr)
        gap75_nc_sw = float(nc_tr[75] - sw_tr[75])
        gap75_nw_sw = float(nw_tr[75] - sw_tr[75])

        # National unconstrained 75-yr potential (soil-zone & downstream-retained) and <=$200/t economic potential
        net75_soil_t_ha = net_h_soil[75]
        net75_ret_t_ha = net_h_ret[75]
        net25_ret_t_ha = net_h_ret[25]
        net75_ret_kg_t = net75_ret_t_ha * 1000.0 / E.DOSE
        net25_ret_kg_t = net25_ret_t_ha * 1000.0 / E.DOSE
        net_age_ret_kg_t = net_h_ret * 1000.0 / E.DOSE

        nat75_soil_gt = float((net75_soil_t_ha * area).sum() / 1e9)
        nat75_ret_gt = float((net75_ret_t_ha * area).sum() / 1e9)

        c75 = np.where(net75_ret_kg_t > 0, cost_rock / np.maximum(net75_ret_kg_t / 1000.0, 1e-12) + mrv, np.inf)
        c25 = np.where(net25_ret_kg_t > 0, cost_rock / np.maximum(net25_ret_kg_t / 1000.0, 1e-12) + mrv, np.inf)
        econ200_gt = float((net75_ret_t_ha[c75 <= 200.0] * area[c75 <= 200.0]).sum() / 1e9)
        pos75 = net75_ret_kg_t > 0
        w_cost75_nat = float(np.average(c75[pos75], weights=(net75_ret_t_ha[pos75] * area[pos75]))) if pos75.any() else np.nan

        # Priority orderings at 25 yr (2050) and 75 yr (2100)
        v25 = np.where((net25_ret_kg_t > 0) & np.isfinite(c25))[0]
        v75 = np.where((net75_ret_kg_t > 0) & np.isfinite(c75))[0]
        ord_d3_25 = v25[np.argsort(c25[v25], kind="mergesort")]
        ord_d3_75 = v75[np.argsort(c75[v75], kind="mergesort")]
        ord_d2_25 = v25[np.argsort(-net25_ret_kg_t[v25], kind="mergesort")]
        ord_d1_25 = v25[np.argsort(-X_h[1, v25], kind="mergesort")]

        # Layer 1: Fixed benchmark supply (40.29 Mt, 0.60 Mt/yr)
        l1_2050_mt, l1_2050_bmusd, l1_2050_cost, l1_2050_npct, l1_2050_swpct = fast_allocate_rock(
            ord_d3_25, rock_cap_mt, net25_ret_kg_t, cost_rock, mrv, E.MNR_RES_MT, is_north, m_sw
        )
        l1_2100_mt, _, l1_2100_cost, l1_2100_npct, _ = fast_allocate_rock(
            ord_d3_75, rock_cap_mt, net75_ret_kg_t, cost_rock, mrv, E.MNR_RES_MT, is_north, m_sw
        )
        l1_coh_2050_mt = fast_annual_cohorts_2050(ord_d3_75, rock_cap_mt, net_age_ret_kg_t, E.USGS_PROD_MT_YR, E.MNR_RES_MT)

        # Layer 2: Uncertain supply (res_mult * 40.29 Mt, ann_prod Mt/yr)
        res_l2 = E.MNR_RES_MT * float(p["res_mult"])
        l2_2050_mt, _, l2_2050_cost, l2_2050_npct, l2_2050_swpct = fast_allocate_rock(
            ord_d3_25, rock_cap_mt, net25_ret_kg_t, cost_rock, mrv, res_l2, is_north, m_sw
        )
        l2_2100_mt, _, l2_2100_cost, _, _ = fast_allocate_rock(
            ord_d3_75, rock_cap_mt, net75_ret_kg_t, cost_rock, mrv, res_l2, is_north, m_sw
        )
        l2_coh_2050_mt = fast_annual_cohorts_2050(ord_d3_75, rock_cap_mt, net_age_ret_kg_t, float(p["ann_prod"]), res_l2)

        # Paired D1 vs D2 vs D3 at 2050 (iso-rock 40.29 Mt & iso-cost B* = l1_2050_bmusd)
        d1_rock_mt, _, d1_rock_cost, _, _ = fast_allocate_rock(
            ord_d1_25, rock_cap_mt, net25_ret_kg_t, cost_rock, mrv, E.MNR_RES_MT, is_north, m_sw
        )
        d2_rock_mt, _, d2_rock_cost, _, _ = fast_allocate_rock(
            ord_d2_25, rock_cap_mt, net25_ret_kg_t, cost_rock, mrv, E.MNR_RES_MT, is_north, m_sw
        )
        d1_cost_mt, _ = fast_allocate_cost(ord_d1_25, rock_cap_mt, net25_ret_kg_t, cost_rock, mrv, l1_2050_bmusd, E.MNR_RES_MT)
        d2_cost_mt, _ = fast_allocate_cost(ord_d2_25, rock_cap_mt, net25_ret_kg_t, cost_rock, mrv, l1_2050_bmusd, E.MNR_RES_MT)

        rows.append({
            "NC_gt_SW_yr": t_nc,
            "NC_gt_SW_cal": cal_nc,
            "NW_gt_SW_yr": t_nw,
            "NW_gt_SW_cal": cal_nw,
            "NC_gt_SW_75yr": float(gap75_nc_sw > 0.0),
            "NW_gt_SW_75yr": float(gap75_nw_sw > 0.0),
            "gap75_NC_SW_t_ha": gap75_nc_sw,
            "gap75_NW_SW_t_ha": gap75_nw_sw,
            "SW_75yr_t_ha": float(sw_tr[75]),
            "NC_75yr_t_ha": float(nc_tr[75]),
            "nat75_soil_Gt": nat75_soil_gt,
            "nat75_ret_Gt": nat75_ret_gt,
            "econ200_75yr_Gt": econ200_gt,
            "w_cost75_nat_usd_t": w_cost75_nat,
            "L1_res40_2050_Mt": l1_2050_mt,
            "L1_res40_2050_cost": l1_2050_cost,
            "L1_res40_2050_north_pct": l1_2050_npct,
            "L1_res40_2050_sw_pct": l1_2050_swpct,
            "L1_res40_2100_Mt": l1_2100_mt,
            "L1_res40_2100_cost": l1_2100_cost,
            "L1_coh060_2050_Mt": l1_coh_2050_mt,
            "L2_res_2050_Mt": l2_2050_mt,
            "L2_res_2050_cost": l2_2050_cost,
            "L2_res_2050_north_pct": l2_2050_npct,
            "L2_res_2100_Mt": l2_2100_mt,
            "L2_coh_2050_Mt": l2_coh_2050_mt,
            "D1_isoRock40_2050_Mt": d1_rock_mt,
            "D2_isoRock40_2050_Mt": d2_rock_mt,
            "D3_isoRock40_2050_Mt": l1_2050_mt,
            "D2_minus_D1_isoRock_Mt": d2_rock_mt - d1_rock_mt,
            "D3_minus_D1_isoRock_Mt": l1_2050_mt - d1_rock_mt,
            "D1_isoCost_2050_Mt": d1_cost_mt,
            "D2_isoCost_2050_Mt": d2_cost_mt,
            "D3_minus_D1_isoCost_Mt": l1_2050_mt - d1_cost_mt,
            "D2_minus_D1_isoCost_Mt": d2_cost_mt - d1_cost_mt,
            "D1_isoRock40_2050_cost": d1_rock_cost,
            "D2_isoRock40_2050_cost": d2_rock_cost,
        })
    return pd.DataFrame(rows)


def compute_sobol_jansen(yA: np.ndarray, yB: np.ndarray, yAB_dict: dict[str, np.ndarray]) -> dict[str, tuple[float, float]]:
    """Compute exact Saltelli-Jansen first-order S_i and total-effect S_Ti for each group."""
    # Filter finite entries across all matrices for each metric (for crossover year, censor non-crossing at 76 yr)
    y_all = np.concatenate([yA, yB])
    var_y = float(np.var(y_all, ddof=1))
    if var_y < 1e-18:
        return {g: (0.0, 0.0) for g in yAB_dict}
    out = {}
    for g, yAB in yAB_dict.items():
        # Saltelli (2010) first-order S_i and Jansen (1999) total-effect S_Ti
        s_i = float(np.mean(yB * (yAB - yA)) / var_y)
        s_ti = float(0.5 * np.mean((yA - yAB) ** 2) / var_y)
        out[g] = (max(0.0, s_i), max(0.0, s_ti))
    return out


_WORKER_ARR = None
_WORKER_PRE = None


def _init_worker() -> None:
    global _WORKER_ARR, _WORKER_PRE
    _, arr = E.load_master_dataset()
    em_stages = E.M.process_emissions_kg_t(100.0, E.MAT, arr["ef"], arr["dist"])
    co_stages = E.M.process_cost_usd_t(100.0, E.MAT, arr["elec"], 0.0, arr["diesel"], arr["dist"])
    _WORKER_ARR = arr
    _WORKER_PRE = {
        "m_sw": arr["region"] == "Southwest China",
        "m_nc": arr["region"] == "North China",
        "m_nw": arr["region"] == "Northwest China",
        "is_north": np.isin(arr["region"], ["Northeast China", "North China", "Northwest China"]),
        "e_fixed_kg_t": em_stages["mining"] + em_stages["transport"] + em_stages["application"],
        "e_grind_kg_t": em_stages["crushing_grinding"],
        "c_ops_base": co_stages["crushing_grinding"] + co_stages["transport"] + co_stages["application"],
    }


def _eval_chunk(chunk_df: pd.DataFrame) -> pd.DataFrame:
    return evaluate_batch(chunk_df.reset_index(drop=True), _WORKER_ARR, _WORKER_PRE)


def evaluate_parallel(params: pd.DataFrame, executor: ProcessPoolExecutor, n_chunks: int = 12) -> pd.DataFrame:
    idx_splits = np.array_split(np.arange(len(params)), n_chunks)
    chunks = [params.iloc[ix] for ix in idx_splits if len(ix) > 0]
    parts = list(executor.map(_eval_chunk, chunks))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    t0 = time.time()
    cal = E.load_empirical_kinetic_calibration()

    N_BASE = 1000  # A (1000) + B (1000) = 2000 posterior draws; + 4*1000 Sobol cross draws
    rng = np.random.default_rng(20261221)
    pA = draw_parameter_table(N_BASE, rng, cal)
    pB = draw_parameter_table(N_BASE, rng, cal)

    groups = {
        "G1_Kinetics":   ["kin_struct", "f_meta_scalar", "k2_a", "k2_b", "ea_kj", "ssa_a", "sigma", "purity", "dph_mode"],
        "G2_Acidity":    ["alk_struct", "f_exch", "s_n", "crop_mult", "down_ret", "loss_cap"],
        "G3_Hydrology":  ["irrig_prod", "alpha", "s_eff_irr", "hydro_scale"],
        "G4_SupplyEcon": ["ore_price", "mrv_cost", "cost_ops_mult", "ef_mult", "res_mult", "ann_prod"],
    }

    n_workers = min(12, max(1, (os.cpu_count() or 4) - 2))
    print(f"[Task 2] Launching {n_workers} worker processes for 6 x {N_BASE} = {6*N_BASE} evaluations...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        resA = evaluate_parallel(pA, ex, n_chunks=n_workers)
        print(f"  done A in {time.time() - t0:.1f}s.", flush=True)
        resB = evaluate_parallel(pB, ex, n_chunks=n_workers)
        print(f"  done B in {time.time() - t0:.1f}s.", flush=True)

        resAB = {}
        for gname, cols in groups.items():
            p_mix = pA.copy()
            for c in cols:
                p_mix[c] = pB[c].to_numpy()
            resAB[gname] = evaluate_parallel(p_mix, ex, n_chunks=n_workers)
            print(f"  done {gname} at {time.time() - t0:.1f}s.", flush=True)

    # Full 2,000 posterior draws (A U B)
    full_params = pd.concat([pA, pB], ignore_index=True)
    full_res = pd.concat([resA, resB], ignore_index=True)
    full_df = pd.concat([full_params, full_res], axis=1)
    full_df.to_csv(E.OUT_DIR / "joint_mc_draws_2000.csv", index=False, encoding="utf-8-sig")

    # 1. Posterior summary table
    metrics_sum = [
        ("NC_gt_SW_cal", "Crossover year NC > SW (conditional on crossing)"),
        ("NW_gt_SW_cal", "Crossover year NW > SW (conditional on crossing)"),
        ("gap75_NC_SW_t_ha", "75-yr intensity gap NC - SW (t CO2/ha)"),
        ("gap75_NW_SW_t_ha", "75-yr intensity gap NW - SW (t CO2/ha)"),
        ("nat75_soil_Gt", "75-yr national potential, soil-zone (Gt CO2)"),
        ("nat75_ret_Gt", "75-yr national potential, downstream-retained (Gt CO2)"),
        ("econ200_75yr_Gt", "75-yr economic potential <=$200/t (Gt CO2)"),
        ("w_cost75_nat_usd_t", "75-yr national weighted cost ($/t CO2)"),
        ("L1_res40_2050_Mt", "L1 Fixed-40.29Mt 2050 D3 net CDR (Mt CO2)"),
        ("L1_res40_2050_cost", "L1 Fixed-40.29Mt 2050 D3 cost ($/t CO2)"),
        ("L1_res40_2100_Mt", "L1 Fixed-40.29Mt 2100 D3 net CDR (Mt CO2)"),
        ("L1_coh060_2050_Mt", "L1 Fixed-0.60Mt/yr 2050 annual cohorts (Mt CO2)"),
        ("L2_res_2050_Mt", "L2 Uncertain-supply 2050 D3 net CDR (Mt CO2)"),
        ("L2_res_2100_Mt", "L2 Uncertain-supply 2100 D3 net CDR (Mt CO2)"),
        ("L2_coh_2050_Mt", "L2 Uncertain-supply 2050 annual cohorts (Mt CO2)"),
        ("D2_minus_D1_isoRock_Mt", "2050 Iso-Rock (40.29 Mt) D2 - D1 gain (Mt CO2)"),
        ("D3_minus_D1_isoRock_Mt", "2050 Iso-Rock (40.29 Mt) D3 - D1 gain (Mt CO2)"),
        ("D3_minus_D1_isoCost_Mt", "2050 Iso-Cost (B*) D3 - D1 gain (Mt CO2)"),
        ("D2_minus_D1_isoCost_Mt", "2050 Iso-Cost (B*) D2 - D1 gain (Mt CO2)"),
    ]
    sum_rows = []
    for col, desc in metrics_sum:
        v = full_res[col].to_numpy(float)
        vf = v[np.isfinite(v)]
        sum_rows.append({
            "metric": col,
            "description": desc,
            "n_finite": int(len(vf)),
            "mean": float(np.mean(vf)),
            "sd": float(np.std(vf, ddof=1)),
            "p2_5": float(np.percentile(vf, 2.5)),
            "p5": float(np.percentile(vf, 5.0)),
            "p25": float(np.percentile(vf, 25.0)),
            "p50": float(np.percentile(vf, 50.0)),
            "p75": float(np.percentile(vf, 75.0)),
            "p95": float(np.percentile(vf, 95.0)),
            "p97_5": float(np.percentile(vf, 97.5)),
        })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(E.OUT_DIR / "joint_posterior_summary.csv", index=False, encoding="utf-8-sig")

    # 2. Robustness probabilities
    prob_rows = [
        ("P(NC > SW at 2100)", float(np.mean(full_res["gap75_NC_SW_t_ha"] > 0.0) * 100.0)),
        ("P(NW > SW at 2100)", float(np.mean(full_res["gap75_NW_SW_t_ha"] > 0.0) * 100.0)),
        ("P(NC overtakes SW by 2050)", float(np.mean(full_res["NC_gt_SW_cal"].fillna(9999) <= 2050.0) * 100.0)),
        ("P(NC overtakes SW by 2100)", float(np.mean(full_res["NC_gt_SW_cal"].fillna(9999) <= 2100.0) * 100.0)),
        ("P(NW overtakes SW by 2050)", float(np.mean(full_res["NW_gt_SW_cal"].fillna(9999) <= 2050.0) * 100.0)),
        ("P(L1 North share >= 80% in 2050 D3)", float(np.mean(full_res["L1_res40_2050_north_pct"] >= 80.0) * 100.0)),
        ("P(L1 SW share == 0% in 2050 D3)", float(np.mean(full_res["L1_res40_2050_sw_pct"] <= 0.01) * 100.0)),
        ("P(L2 North share >= 80% in 2050 D3)", float(np.mean(full_res["L2_res_2050_north_pct"] >= 80.0) * 100.0)),
        ("P(D2 > D1 at 2050 Iso-Rock 40.29 Mt)", float(np.mean(full_res["D2_minus_D1_isoRock_Mt"] > 0.0) * 100.0)),
        ("P(D3 > D1 at 2050 Iso-Rock 40.29 Mt)", float(np.mean(full_res["D3_minus_D1_isoRock_Mt"] > 0.0) * 100.0)),
        ("P(D3 > D1 at 2050 Iso-Cost B*)", float(np.mean(full_res["D3_minus_D1_isoCost_Mt"] > 0.0) * 100.0)),
        ("P(D2 > D1 at 2050 Iso-Cost B*)", float(np.mean(full_res["D2_minus_D1_isoCost_Mt"] > 0.0) * 100.0)),
    ]
    # Also breakdown P(NC>SW by 2050) by kinetic structure K1/K2/K3
    for ks in ("K1_nH04", "K2_pHdep", "K3_nH02", "K3_nH01"):
        sub = full_df[full_df["kin_struct"] == ks]
        prob_rows.append((f"Median crossover NC>SW ({ks})", float(np.nanmedian(sub["NC_gt_SW_cal"]))))
        prob_rows.append((f"P(NC>SW by 2050 | {ks})", float(np.mean(sub["NC_gt_SW_cal"].fillna(9999) <= 2050.0) * 100.0)))
    df_prob = pd.DataFrame(prob_rows, columns=["criterion", "value"])
    df_prob.to_csv(E.OUT_DIR / "joint_robustness_probabilities.csv", index=False, encoding="utf-8-sig")

    # 3. Grouped Sobol variance decomposition
    sobol_metrics = [
        ("NC_gt_SW_yr_cens76", "Crossover yr NC>SW (censored 76yr)"),
        ("gap75_NC_SW_t_ha", "75-yr gap NC - SW (t CO2/ha)"),
        ("nat75_ret_Gt", "75-yr national potential (Gt CO2)"),
        ("econ200_75yr_Gt", "75-yr economic potential <=$200/t"),
        ("L1_res40_2050_Mt", "L1 Fixed-40.29Mt 2050 net CDR"),
        ("L1_res40_2050_cost", "L1 Fixed-40.29Mt 2050 cost"),
        ("L1_coh060_2050_Mt", "L1 Fixed-0.60Mt/yr 2050 cohorts"),
        ("L2_res_2050_Mt", "L2 Uncertain-supply 2050 net CDR"),
        ("L2_coh_2050_Mt", "L2 Uncertain-supply 2050 cohorts"),
        ("D3_minus_D1_isoCost_Mt", "2050 Iso-Cost D3 - D1 gain"),
    ]
    for df_x in [resA, resB] + list(resAB.values()):
        df_x["NC_gt_SW_yr_cens76"] = df_x["NC_gt_SW_yr"].fillna(76.0)

    sob_rows = []
    for col, desc in sobol_metrics:
        sob = compute_sobol_jansen(
            resA[col].to_numpy(float),
            resB[col].to_numpy(float),
            {g: resAB[g][col].to_numpy(float) for g in groups},
        )
        st_sum = sum(v[1] for v in sob.values())
        s1_sum = sum(v[0] for v in sob.values())
        row = {"metric": col, "description": desc, "sum_S1": s1_sum, "sum_ST": st_sum}
        for g in groups:
            row[f"S1_{g}"] = sob[g][0]
            row[f"ST_{g}"] = sob[g][1]
            row[f"ST_norm_pct_{g}"] = (sob[g][1] / st_sum * 100.0) if st_sum > 1e-12 else 0.0
        sob_rows.append(row)
    df_sob = pd.DataFrame(sob_rows)
    df_sob.to_csv(E.OUT_DIR / "sobol_variance_decomposition.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 100)
    print(f"TASK 2 COMPLETE in {time.time() - t0:.1f}s — POSTERIOR SUMMARY (N=2,000)")
    print("=" * 100)
    print(df_sum[["metric", "p50", "p2_5", "p97_5", "mean", "sd"]].round(3).to_string(index=False))

    print("\n--- ROBUSTNESS PROBABILITIES ---")
    print(df_prob.round(2).to_string(index=False))

    print("\n--- GROUPED SOBOL TOTAL-EFFECT NORMALIZED SHARES (% of total variance) ---")
    scols = ["metric", "ST_norm_pct_G1_Kinetics", "ST_norm_pct_G2_Acidity",
             "ST_norm_pct_G3_Hydrology", "ST_norm_pct_G4_SupplyEcon", "sum_S1", "sum_ST"]
    print(df_sob[scols].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
