"""Simplified supply-constrained deployment strategy comparison (D1, D2, D3)
on China's 2,459 viable cropland grids — no mine-level reserve network required.

Strategies (grid ranking criteria):
  D1: Highest mineral weathering rate first (dissolved_fraction descending)
  D2: Highest net CDR per tonne rock first (net_kg_t descending)
  D3: Lowest net CDR cost first (cost_usd_t_co2 ascending, among NCDR > 0)

Evaluated across:
  1. National cumulative rock budgets (0.60 Mt USGS annual output -> 40.29 Mt MNR 2022 reserves
     -> 201.4 Mt 5x reserves -> full cropland 3,378 Mt) at 5 yr (2030), 25 yr (2050), 75 yr (2100),
     under Ref_Pathway2_pure, Su2026_StrictP2_Central (eta<=1.0), and Su2026_NetAcid_StrictP2.
  2. Multi-year annual supply cohorts (0.06, 0.15, 0.30, 0.60, 1, 2, 5 Mt/yr starting 2025)
     convolved with exact annual weathering trajectories to 2050, 2060, and 2100, with MNR 2022
     reserve cap (40.29 Mt x {5%, 10%, 25%, 50%, 100%, 200%, 500%}).

All outputs written exclusively under 1128/data/ and 1128/figures/.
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

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_ROOT = _CP.ROOT
OUT_DATA = _CP.AUDIT_DATA_DIR
OUT_FIGS = _CP.OUT_FIG_DIR / "diagnostics"
BASE = _CP.ROOT
_CP.ensure_import_paths()
sys.path.insert(0, str(HERE))

import assumptions as A  # noqa: E402
import erw_model as M  # noqa: E402
import s06_size_horizon_sweep as I13  # noqa: E402
import s08_dynamic_ph_buffering as A4  # noqa: E402

OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)

MAT = M.MATERIALS["wollastonite_w694"]
UWP2 = M.CARBONATION_KG_PER_T["wollastonite_w694"]  # 262.9403 kg CO2/t rock
MNR_RESERVES_MT = 40.2874                           # MNR 2022 Table 9 national ore reserves (Mt)
DOSE_T_HA = M.APPLICATION_T_PER_HA                  # 20 t/ha

BUDGETS_MT = (
    ("0.60 Mt (1yr USGS prod)", 0.60),
    ("2.01 Mt (5% reserves)", 0.05 * MNR_RESERVES_MT),
    ("4.03 Mt (10% reserves)", 0.10 * MNR_RESERVES_MT),
    ("10.07 Mt (25% reserves)", 0.25 * MNR_RESERVES_MT),
    ("20.14 Mt (50% reserves)", 0.50 * MNR_RESERVES_MT),
    ("40.29 Mt (100% MNR reserves)", MNR_RESERVES_MT),
    ("100.0 Mt (~2.5x reserves)", 100.0),
    ("201.4 Mt (5x reserves)", 5.0 * MNR_RESERVES_MT),
    ("500.0 Mt (large-scale)", 500.0),
    ("3378 Mt (full cropland)", 1e6),  # sentinel for full cropland
)

REG_ORDER = [
    "Southwest China", "Central and South China", "East China",
    "Northeast China", "North China", "Northwest China",
]


def allocate_budget(df: pd.DataFrame, sort_col: str, ascending: bool, budget_mt: float) -> tuple[dict, dict]:
    """Greedily allocate rock budget (Mt) across grids sorted by strategy criterion."""
    valid = df.loc[df["net_kg_t"] > 0].copy()
    valid = valid.sort_values(sort_col, ascending=ascending, kind="mergesort")

    rock_cap_t = valid["cropland_ha"].to_numpy(dtype=float) * DOSE_T_HA  # max rock [t] per grid
    budget_t = budget_mt * 1e6
    cum_rock = np.cumsum(rock_cap_t)

    # Fractional allocation on the marginal grid
    alloc_t = np.zeros_like(rock_cap_t)
    full_mask = cum_rock <= budget_t
    alloc_t[full_mask] = rock_cap_t[full_mask]
    rem = budget_t - alloc_t.sum()
    next_idx = int(full_mask.sum())
    if rem > 1e-6 and next_idx < len(rock_cap_t):
        alloc_t[next_idx] = min(rem, rock_cap_t[next_idx])

    used_t = float(alloc_t.sum())
    used_mask = alloc_t > 0
    if used_t <= 0:
        return {}, {}

    net_co2_t = (alloc_t * valid["net_kg_t"].to_numpy(dtype=float) / 1000.0).sum()
    gross_co2_t = (alloc_t * valid["gross_kg_t"].to_numpy(dtype=float) / 1000.0).sum()
    emis_co2_t = (alloc_t * valid["emis_kg_t"].to_numpy(dtype=float) / 1000.0).sum()
    tot_cost_usd = (alloc_t * valid["cost_usd_t_rock"].to_numpy(dtype=float)).sum()
    area_ha = used_t / DOSE_T_HA

    w = alloc_t[used_mask]
    sub = valid.iloc[np.where(used_mask)[0]]
    summ = {
        "rock_allocated_mt": used_t / 1e6,
        "treated_area_mha": area_ha / 1e6,
        "treated_cropland_pct": area_ha / df["cropland_ha"].sum() * 100.0,
        "mean_dissolved": float(np.average(sub["dissolved"], weights=w)),
        "mean_soil_ph": float(np.average(sub["soil_ph"], weights=w)),
        "mean_haul_km": float(np.average(sub["haul_km"], weights=w)),
        "net_cdr_kg_t_rock": float(net_co2_t * 1000.0 / used_t),
        "gross_cdr_mt_co2": float(gross_co2_t / 1e6),
        "lca_emis_mt_co2": float(emis_co2_t / 1e6),
        "net_cdr_mt_co2": float(net_co2_t / 1e6),
        "total_cost_musd": float(tot_cost_usd / 1e6),
        "weighted_cost_usd_t_co2": float(tot_cost_usd / net_co2_t) if net_co2_t > 0 else np.nan,
    }
    reg_shares = {}
    for reg in REG_ORDER:
        m_r = sub["region"].to_numpy() == reg
        reg_shares[reg] = float(w[m_r].sum() / used_t) if m_r.any() else 0.0
    return summ, reg_shares


def run_single_budget_analysis(vgrid: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rf = A.FIELD_RATE_SCENARIOS["central"]
    r_c = M.effective_bet_rate(MAT.kinetics, vgrid, rate_factor=rf, use_moisture=True)
    ef = vgrid["elec_ef_2022_kg_kwh"].to_numpy(dtype=float)
    elec = vgrid["electricity_price_usd_mwh"].to_numpy(dtype=float)
    diesel = vgrid["diesel_usd_l"].to_numpy(dtype=float)
    dist = vgrid["wollastonite_haul_km"].to_numpy(dtype=float)
    ph = vgrid["pH_alternative_HWSD_D1"].to_numpy(dtype=float)

    emis100 = M.process_emissions_kg_t(100.0, MAT, ef, dist)["total"]
    cost100 = M.process_cost_usd_t(100.0, MAT, elec, A.ROCK_PRICE_USD_T, diesel, dist)["total"]

    strategies = (
        ("D1_MaxWeathering", "dissolved", False),
        ("D2_MaxNetCDR_per_t", "net_kg_t", False),
        ("D3_MinCost_per_tCO2", "cost_usd_t_co2", True),
    )

    budget_rows = []
    reg_alloc_rows = []

    for yr, ty in ((5, 2030), (25, 2050), (75, 2100)):
        x100 = M.dissolved_fraction(r_c, float(yr), MAT, 100.0)
        for scheme in ("Ref_Pathway2_pure", "Su2026_StrictP2_Central", "Su2026_NetAcid_StrictP2"):
            eta = A4.eta_from_ph(ph, scheme)
            gross_kg = UWP2 * eta * x100
            net_kg = gross_kg - emis100
            cost_co2 = np.where(net_kg > 0, cost100 / (net_kg / 1000.0), np.nan)

            gdf = pd.DataFrame({
                "grid_id": vgrid["grid_id"].to_numpy(),
                "region": vgrid["region"].to_numpy(),
                "cropland_ha": vgrid["cropland_ha"].to_numpy(dtype=float),
                "soil_ph": ph,
                "haul_km": dist,
                "dissolved": x100,
                "gross_kg_t": gross_kg,
                "emis_kg_t": emis100,
                "net_kg_t": net_kg,
                "cost_usd_t_rock": cost100,
                "cost_usd_t_co2": cost_co2,
            })

            for strat_name, scol, asc in strategies:
                for b_label, b_mt in BUDGETS_MT:
                    summ, rshares = allocate_budget(gdf, scol, asc, b_mt)
                    if not summ:
                        continue
                    budget_rows.append({
                        "horizon_yr": yr, "target_year": ty,
                        "scheme": scheme, "strategy": strat_name,
                        "budget_label": b_label, "budget_cap_mt": b_mt,
                        **summ,
                    })
                    if abs(b_mt - MNR_RESERVES_MT) < 1e-3 or abs(b_mt - 10.07185) < 0.05:
                        for reg, sh in rshares.items():
                            reg_alloc_rows.append({
                                "horizon_yr": yr, "target_year": ty,
                                "scheme": scheme, "strategy": strat_name,
                                "budget_label": b_label, "region": reg,
                                "rock_share": sh, "rock_mt": sh * summ["rock_allocated_mt"],
                            })

    df_b = pd.DataFrame(budget_rows)
    df_r = pd.DataFrame(reg_alloc_rows)
    df_b.to_csv(_CP.OUTPUTS_DIR / "deploy_single_budget.csv", index=False, encoding="utf-8-sig")
    df_r.to_csv(_CP.OUTPUTS_DIR / "deploy_D1_D2_D3_regional_allocation.csv", index=False, encoding="utf-8-sig")
    print("[Deploy Single Budget] Saved deploy_single_budget.csv & regional_allocation.csv")
    return df_b, df_r


def run_annual_cohort_convolution(vgrid: pd.DataFrame) -> pd.DataFrame:
    """Convolve annual supply cohorts (0.06..5 Mt/yr starting 2025) to 2050, 2060, 2100
    under D1/D2/D3 and MNR reserve caps (1x, 2x, 5x reserves + allocation shares).
    """
    rf = A.FIELD_RATE_SCENARIOS["central"]
    r_c = M.effective_bet_rate(MAT.kinetics, vgrid, rate_factor=rf, use_moisture=True)
    ef = vgrid["elec_ef_2022_kg_kwh"].to_numpy(dtype=float)
    elec = vgrid["electricity_price_usd_mwh"].to_numpy(dtype=float)
    diesel = vgrid["diesel_usd_l"].to_numpy(dtype=float)
    dist = vgrid["wollastonite_haul_km"].to_numpy(dtype=float)
    ph = vgrid["pH_alternative_HWSD_D1"].to_numpy(dtype=float)
    area = vgrid["cropland_ha"].to_numpy(dtype=float)

    emis100 = M.process_emissions_kg_t(100.0, MAT, ef, dist)["total"]
    cost100 = M.process_cost_usd_t(100.0, MAT, elec, A.ROCK_PRICE_USD_T, diesel, dist)["total"]

    # Precompute 100-um dissolved fraction matrix X_age[age, grid] for age = 0..75 yr
    ages = np.arange(0, 76, dtype=float)
    X_age = np.zeros((76, len(vgrid)), dtype=float)
    for a in range(1, 76):
        X_age[a] = M.dissolved_fraction(r_c, float(a), MAT, 100.0)

    annual_supplies = (0.06, 0.15, 0.30, 0.60, 1.0, 2.0, 5.0)  # Mt/yr
    reserve_caps = (
        ("25%_MNR_10.1Mt", 0.25 * MNR_RESERVES_MT),
        ("100%_MNR_40.3Mt", 1.0 * MNR_RESERVES_MT),
        ("200%_MNR_80.6Mt", 2.0 * MNR_RESERVES_MT),
        ("500%_MNR_201.4Mt", 5.0 * MNR_RESERVES_MT),
        ("Uncapped_reserves", 1e6),
    )

    rows = []
    # Rank grids based on 75-yr (2100) performance for each scheme
    for scheme in ("Ref_Pathway2_pure", "Su2026_StrictP2_Central"):
        eta = A4.eta_from_ph(ph, scheme)
        gross75 = UWP2 * eta * X_age[75]
        net75 = gross75 - emis100
        cost75 = np.where(net75 > 0, cost100 / (net75 / 1000.0), np.inf)
        valid_mask = net75 > 0
        valid_idx = np.where(valid_mask)[0]

        orders = {
            "D1_MaxWeathering": valid_idx[np.argsort(-X_age[75, valid_idx], kind="mergesort")],
            "D2_MaxNetCDR_per_t": valid_idx[np.argsort(-net75[valid_idx], kind="mergesort")],
            "D3_MinCost_per_tCO2": valid_idx[np.argsort(cost75[valid_idx], kind="mergesort")],
        }

        for strat_name, order in orders.items():
            cap_t_ord = area[order] * DOSE_T_HA
            cum_cap_ord = np.cumsum(cap_t_ord)

            for rc_label, rc_mt in reserve_caps:
                rc_t = rc_mt * 1e6
                for ann_mt in annual_supplies:
                    # Simulate annual application 2025..2099 (75 cohorts max)
                    # Track rock applied [t] to each grid in each year y_idx (0..74)
                    # Fast slice allocation along cumulative rock axis [start_t, end_t]
                    rem_cap_t = rc_t
                    cohort_records = []  # (apply_year, start_t, end_t)
                    cur_t = 0.0
                    for y_idx in range(75):
                        if rem_cap_t <= 1e-6 or cur_t >= cum_cap_ord[-1]:
                            break
                        add_t = min(ann_mt * 1e6, rem_cap_t, cum_cap_ord[-1] - cur_t)
                        cohort_records.append((2025 + y_idx, cur_t, cur_t + add_t))
                        cur_t += add_t
                        rem_cap_t -= add_t

                    # Evaluate cumulative net CDR & cost at target years 2050, 2060, 2100
                    for ty in (2050, 2060, 2100):
                        tot_rock_t = 0.0
                        tot_net_t = 0.0
                        tot_cost_usd = 0.0
                        for ay, st_t, en_t in cohort_records:
                            if ay >= ty:
                                continue
                            age = ty - ay
                            # Find grids overlapping [st_t, en_t]
                            i0 = int(np.searchsorted(cum_cap_ord, st_t, side="right"))
                            i1 = int(np.searchsorted(cum_cap_ord, en_t, side="left"))
                            i1 = min(i1, len(order) - 1)
                            prev_cum = cum_cap_ord[i0 - 1] if i0 > 0 else 0.0
                            for idx_pos in range(i0, i1 + 1):
                                g_lo = prev_cum if idx_pos == i0 else cum_cap_ord[idx_pos - 1]
                                g_hi = cum_cap_ord[idx_pos]
                                ov = min(en_t, g_hi) - max(st_t, g_lo)
                                if ov <= 0:
                                    continue
                                g = order[idx_pos]
                                net_kg = UWP2 * eta[g] * X_age[age, g] - emis100[g]
                                tot_rock_t += ov
                                tot_net_t += ov * net_kg / 1000.0
                                tot_cost_usd += ov * cost100[g]

                        rows.append({
                            "scheme": scheme,
                            "strategy": strat_name,
                            "reserve_cap_label": rc_label,
                            "reserve_cap_mt": rc_mt,
                            "annual_supply_mt_yr": ann_mt,
                            "target_year": ty,
                            "cum_rock_applied_mt": tot_rock_t / 1e6,
                            "cum_net_cdr_mt_co2": tot_net_t / 1e6,
                            "avg_annual_net_cdr_mt_yr": (tot_net_t / 1e6) / (ty - 2025),
                            "weighted_cost_usd_t_co2": tot_cost_usd / tot_net_t if tot_net_t > 0 else np.nan,
                        })

    df_c = pd.DataFrame(rows)
    df_c.to_csv(_CP.OUTPUTS_DIR / "deploy_annual_cohorts.csv", index=False, encoding="utf-8-sig")
    print("[Deploy Annual Cohorts] Saved deploy_annual_cohorts.csv")
    return df_c


def make_figure(df_b: pd.DataFrame, df_r: pd.DataFrame) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8, "ytick.labelsize": 8, "legend.fontsize": 7.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))
    sc_show = "Su2026_StrictP2_Central"
    st_styles = {
        "D1_MaxWeathering": ("#d97706", "o-", "D1: Max weathering rate"),
        "D2_MaxNetCDR_per_t": ("#059669", "s-", "D2: Max net CDR / t rock"),
        "D3_MinCost_per_tCO2": ("#2563eb", "^-", "D3: Min cost / tCO$_2$"),
    }

    # Panel a: Net CDR per tonne rock vs Rock Budget (2030 vs 2100, Strict-P2)
    ax = axes[0]
    sub = df_b[(df_b["scheme"] == sc_show) & (df_b["rock_allocated_mt"] <= 600)]
    for st, (col, fmt, lab) in st_styles.items():
        d75 = sub[(sub["strategy"] == st) & (sub["horizon_yr"] == 75)]
        d5 = sub[(sub["strategy"] == st) & (sub["horizon_yr"] == 5)]
        ax.plot(d75["rock_allocated_mt"], d75["net_cdr_kg_t_rock"], fmt, color=col, lw=1.7, ms=4.2, label=f"{lab} (2100)")
        ax.plot(d5["rock_allocated_mt"], d5["net_cdr_kg_t_rock"], fmt[0] + "--", color=col, lw=1.1, ms=3.3, alpha=0.65)
    ax.axvline(MNR_RESERVES_MT, color="#dc2626", ls=":", lw=1.1)
    ax.text(MNR_RESERVES_MT * 1.08, 125, "2022 MNR\nreserves\n(40.3 Mt)", color="#dc2626", fontsize=6.8)
    ax.set_xscale("log")
    ax.set_xlabel("Cumulative rock input budget (Mt rock)")
    ax.set_ylabel("Net CDR efficiency (kg CO$_2$ t$^{-1}$ rock)")
    ax.set_title("a | Net CDR / t rock (solid: 2100; dashed: 2030)")
    ax.legend(frameon=False, loc="lower left", fontsize=6.6)
    ax.grid(alpha=0.25, ls=":")

    # Panel b: Weighted net CDR cost (USD/tCO2) vs Rock Budget (2100, Strict-P2)
    ax = axes[1]
    for st, (col, fmt, lab) in st_styles.items():
        d75 = sub[(sub["strategy"] == st) & (sub["horizon_yr"] == 75)]
        ax.plot(d75["rock_allocated_mt"], d75["weighted_cost_usd_t_co2"], fmt, color=col, lw=1.7, ms=4.2, label=lab)
    ax.axvline(MNR_RESERVES_MT, color="#dc2626", ls=":", lw=1.1)
    ax.set_xscale("log")
    ax.set_xlabel("Cumulative rock input budget (Mt rock)")
    ax.set_ylabel("Weighted net CDR cost (USD tCO$_2^{-1}$)")
    ax.set_title("b | Economic cost under supply constraints (2100)")
    ax.legend(frameon=False, loc="upper left", fontsize=7.0)
    ax.grid(alpha=0.25, ls=":")

    # Panel c: Regional allocation share at 40.29 Mt MNR reserves (2100, Strict-P2)
    ax = axes[2]
    rsub = df_r[(df_r["scheme"] == sc_show) & (df_r["horizon_yr"] == 75) &
                (df_r["budget_label"].str.contains("40.29"))]
    reg_cols = {
        "Southwest China": "#059669",
        "Central and South China": "#34d399",
        "East China": "#0284c7",
        "Northeast China": "#6366f1",
        "North China": "#dc2626",
        "Northwest China": "#f59e0b",
    }
    strats = ["D1_MaxWeathering", "D2_MaxNetCDR_per_t", "D3_MinCost_per_tCO2"]
    x = np.arange(len(strats))
    bottom = np.zeros(len(strats))
    for reg in REG_ORDER:
        vals = [rsub[(rsub["strategy"] == s) & (rsub["region"] == reg)]["rock_share"].iloc[0] * 100.0 for s in strats]
        ax.bar(x, vals, bottom=bottom, width=0.55, color=reg_cols[reg],
               label=reg.replace(" China", "").replace("Central and South", "C&S"))
        bottom += np.array(vals)
    ax.set_xticks(x)
    ax.set_xticklabels(["D1\n(Max Weath.)", "D2\n(Max CDR/t)", "D3\n(Min Cost)"])
    ax.set_ylabel("Share of 40.29 Mt rock budget (%)")
    ax.set_title("c | Regional priority at 40.29 Mt reserves (2100)")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.02, 1.0), fontsize=6.6, ncol=2)
    ax.set_ylim(0, 118)

    fig.tight_layout()
    fig.savefig(OUT_FIGS / "Fig1128_9_Deployment_D1_D2_D3.pdf", bbox_inches="tight")
    fig.savefig(OUT_FIGS / "Fig1128_9_Deployment_D1_D2_D3.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig1128_9_Deployment_D1_D2_D3.pdf / .png")


def main() -> None:
    vgrid = I13.load_viable_grid()
    df_b, df_r = run_single_budget_analysis(vgrid)
    df_c = run_annual_cohort_convolution(vgrid)
    make_figure(df_b, df_r)

    print("\n=== D1 vs D2 vs D3 AT KEY ROCK BUDGETS (Su2026_StrictP2_Central, 100 um) ===")
    show_b = ["0.60 Mt (1yr USGS prod)", "10.07 Mt (25% reserves)", "40.29 Mt (100% MNR reserves)", "201.4 Mt (5x reserves)"]
    for yr, ty in ((5, 2030), (25, 2050), (75, 2100)):
        print(f"\n--- {yr} yr ({ty}) ---")
        sub = df_b[(df_b["scheme"] == "Su2026_StrictP2_Central") & (df_b["horizon_yr"] == yr) &
                   (df_b["budget_label"].isin(show_b))]
        print(sub[["budget_label", "strategy", "net_cdr_mt_co2", "net_cdr_kg_t_rock",
                   "weighted_cost_usd_t_co2", "mean_soil_ph", "mean_haul_km"]].round(2).to_string(index=False))

    print("\n=== ANNUAL COHORT CONVOLUTION TO 2050/2060/2100 (100% MNR Reserve Cap 40.3 Mt, Su2026_StrictP2_Central) ===")
    sub_c = df_c[(df_c["scheme"] == "Su2026_StrictP2_Central") &
                 (df_c["reserve_cap_label"] == "100%_MNR_40.3Mt") &
                 (df_c["annual_supply_mt_yr"].isin([0.60, 1.0, 2.0, 5.0])) &
                 (df_c["target_year"].isin([2050, 2060, 2100]))]
    print(sub_c[["target_year", "annual_supply_mt_yr", "strategy", "cum_rock_applied_mt",
                 "cum_net_cdr_mt_co2", "weighted_cost_usd_t_co2"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
