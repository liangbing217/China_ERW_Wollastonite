"""Nature Communications Fig. 2 (Revised): Fast-weathering trap and South-to-North net CDR inversion.

Core claim (Act 2 / C4): Acidic, high-N southern croplands dissolve wollastonite up to 8x faster
in Year 1 (SW 58% vs NW 7%), but lose 42-60% of released alkalinity to soil exchange acidity and
N-fertilizer nitrification. Consequently, 75-yr modelled net CDR potential drops across all
regions, with Southwest China dropping far more (5.02 -> 2.73 t CO2 ha-1) than North China
(4.79 -> 4.49 t CO2 ha-1), reversing their regional ranking (NC #1 vs SW #6).

Revised NC editorial layout (180 mm x 168 mm):
  a  Full-territory China map: Year-1 dissolution speed (100 um, Central), lightened province lines,
     no embedded regional text blocks
  b  Full-territory China map: 75-yr modelled net CDR potential (C4 budget), aligned extent and colorbar
  c  Equal-width 100% stacked alkalinity-fate bars across topsoil pH classes (area Mha under labels)
  d  Enlarged stoichiometric carbon efficiency (eta_eff) vs topsoil pH with distinct evidence roles:
     C4 area-weighted pH-binned model + high-low loss scenario band, grey Strict P2 step line,
     Su2026 charge-balance constraints (n=3), direct-labelled Kaifeng mixed SIC+DIC single value,
     and direct-labelled te Pas (2023) external column check
  e  Hero largest quantitative panel: six-region horizontal dumbbell on true 75-yr modelled net CDR
     axis (Ideal P2 -> C4 central), highlighting NC (4.79 -> 4.49) and SW (5.02 -> 2.73) rank reversal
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
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = _CP.ROOT
DATA = _CP.DATA_DIR
sys.path.insert(0, str(HERE))
_CP.ensure_import_paths()

import china_map as CM  # noqa: E402
import nc_fig_utils as U  # noqa: E402
import s08_dynamic_ph_buffering as A4  # noqa: E402


def build_auditable_empirical_eta() -> pd.DataFrame:
    """Build 100% raw-table-reproducible empirical eta_eff benchmarks (mol CO2 per mol Ca2+-eq, P2 basis)."""
    rows = [
        {
            "study": "Su et al. (2026) Xiangtan",
            "treatment_group": "12.5 t/ha wollastonite vs CK, 10-mo column (n=6)",
            "soil_ph": 4.41,
            "eta_eff": 0.51,
            "eta_low": 0.45,
            "eta_high": 0.63,
            "raw_numerator": "Residual non-acidic charge: 9.20 - (3.51+0.45+0.56) = 4.68 cmol_c/kg (inorganic sinks -> 0.51); 4.18 (incl. dTOC -> 0.45); 5.69 (exch. acid only -> 0.62; Table S4 eta_min = 0.63)",
            "raw_denominator": "dCations_total = 1.32 (leach Ca) + 8.25 (exch Ca) - 0.37 (other) = 9.20 cmol_c/kg (P2: 0.5 mol CO2/mol_c)",
            "interval_method": "Lower: all non-C sinks (0.45); Central: inorganic sinks (0.51); Upper: exch. acid only / Table S4 eta_min (0.63)",
            "source_citation": "Su et al. (2026) ES&T SI Tables S1, S2 & S4",
            "role": "Parameter constraint (Su et al. 2026 charge balance)",
            "plot_group": "su_charge",
        },
        {
            "study": "Su et al. (2026) Shenyang",
            "treatment_group": "12.5 t/ha wollastonite vs CK, 10-mo column (n=6)",
            "soil_ph": 5.64,
            "eta_eff": 0.86,
            "eta_low": 0.78,
            "eta_high": 0.94,
            "raw_numerator": "Residual non-acidic charge: 6.77 - (0.43+0.40+0.13) = 5.81 cmol_c/kg (inorganic sinks -> 0.86); 5.28 (incl. dTOC -> 0.78); 6.34 (exch. acid only -> 0.94)",
            "raw_denominator": "dCations_total = 1.03 (leach Ca) + 6.37 (exch Ca) - 0.63 (other) = 6.77 cmol_c/kg",
            "interval_method": "Lower: all non-C sinks (0.78); Central: inorganic sinks (0.86); Upper: exch. acid only (0.94)",
            "source_citation": "Su et al. (2026) ES&T SI Tables S1 & S2",
            "role": "Parameter constraint (Su2026 charge balance)",
            "plot_group": "su_charge",
        },
        {
            "study": "Su et al. (2026) Kaifeng (Strict P2)",
            "treatment_group": "12.5 t/ha wollastonite vs CK, 10-mo column (n=6)",
            "soil_ph": 8.31,
            "eta_eff": 0.96,
            "eta_low": 0.95,
            "eta_high": 1.00,
            "raw_numerator": "Residual non-acidic charge: 4.67 - (0.20+0.01) = 4.46 cmol_c/kg (inorganic -> 0.96); 4.42 (incl. dTOC -> 0.95); 4.67 (Strict P2 cap -> 1.00)",
            "raw_denominator": "dCations_total = 0.25 (leach Ca) + 5.00 (exch Ca) - 0.58 (other) = 4.67 cmol_c/kg",
            "interval_method": "Lower: -dNO3-dSO4-dTOC (0.95); Central: -dNO3-dSO4 (0.96); Upper: Strict P2 cap (1.00)",
            "source_citation": "Su et al. (2026) ES&T SI Tables S1 & S2",
            "role": "Parameter constraint (Su2026 charge balance)",
            "plot_group": "su_charge",
        },
        {
            "study": "Su et al. (2026) Kaifeng (mixed SIC+DIC)",
            "treatment_group": "12.5 t/ha wollastonite vs CK, 10-mo column (n=6; mixed SIC+DIC)",
            "soil_ph": 8.31,
            "eta_eff": 1.30,
            "eta_low": 1.30,
            "eta_high": 1.30,
            "raw_numerator": "Combined solid SIC + leachate DIC carbon capture (Table S4 eta_max = 1.30 mol CO2/mol Ca)",
            "raw_denominator": "Dissolved wollastonite Ca2+ stoichiometry (Su et al. 2026 Table S4)",
            "interval_method": "Single reported value (no error bar); plotted as open square",
            "source_citation": "Su et al. (2026) ES&T SI Table S4 (eta_max = 1.30)",
            "role": "Mixed SIC+DIC single value (open marker)",
            "plot_group": "su_mixed",
        },
        {
            "study": "te Pas et al. (2023) Wo1/Wo2",
            "treatment_group": "125 g/kg Canadian wollastonite vs initial soil, 64-d columns (Wo1 & Wo2, n=2)",
            "soil_ph": 5.16,
            "eta_eff": 0.63,
            "eta_low": 0.53,
            "eta_high": 0.73,
            "raw_numerator": "Eq. 3 IC = Scheibler dSIC + day-64 leachate Alk: Wo1 = 13.75; Wo2 = 14.24 mmol C/kg",
            "raw_denominator": "Total base-cation charge (P2 = 0.5 mol CO2/mol_c): Wo1 = 25.91; Wo2 = 19.42 mmol C/kg",
            "interval_method": "Exact duplicate span [0.53, 0.73], mean 0.63",
            "source_citation": "te Pas et al. (2023) Front. Clim. 4:954064 Table 1 & 4TU dataset",
            "role": "External column check (4TU raw data)",
            "plot_group": "indep_check",
        },
    ]
    return pd.DataFrame(rows)


def compute_acidity_only_check(grid: pd.DataFrame) -> pd.DataFrame:
    """Arithmetic check: fix dissolution & LCA emissions, deduct ONLY exchange acidity + N-fertilizer acidity."""
    gross_p2 = 262.9403 * grid["diss_100um_75yr"].to_numpy(float) * 20.0 / 1000.0
    emis_ha = gross_p2 - grid["net_t_ha_Ref_Pathway2_pure"].to_numpy(float)
    eta_acid = np.clip(
        1.0 - (grid["sink_exch_central_kmolc_ha"].to_numpy(float) + grid["sink_nfer_central_kmolc_ha"].to_numpy(float))
        / np.maximum(grid["alk_released_75yr_kmolc_ha"].to_numpy(float), 1e-9),
        0.0, 1.0,
    )
    net_acid = gross_p2 * eta_acid - emis_ha

    g = grid[["region", "cropland_ha", "net_t_ha_Ref_Pathway2_pure", "net_t_ha_C4_Mech_Central"]].copy()
    g["net_t_ha_AcidityOnly_Central"] = net_acid
    rows = []
    for reg_name in U.REGION_ORDER:
        sub = g[g["region"] == reg_name]
        w = sub["cropland_ha"].to_numpy(float)
        rows.append({
            "region": reg_name,
            "reg_short": U.REGION_SHORT[reg_name],
            "cropland_Mha": float(w.sum() / 1e6),
            "Ideal_P2_t_ha": float(np.average(sub["net_t_ha_Ref_Pathway2_pure"], weights=w)),
            "AcidityOnly_noCropCa_t_ha": float(np.average(sub["net_t_ha_AcidityOnly_Central"], weights=w)),
            "C4_Central_full_t_ha": float(np.average(sub["net_t_ha_C4_Mech_Central"], weights=w)),
        })
    w_all = g["cropland_ha"].to_numpy(float)
    rows.append({
        "region": "China (All)",
        "reg_short": "China",
        "cropland_Mha": float(w_all.sum() / 1e6),
        "Ideal_P2_t_ha": float(np.average(g["net_t_ha_Ref_Pathway2_pure"], weights=w_all)),
        "AcidityOnly_noCropCa_t_ha": float(np.average(g["net_t_ha_AcidityOnly_Central"], weights=w_all)),
        "C4_Central_full_t_ha": float(np.average(g["net_t_ha_C4_Mech_Central"], weights=w_all)),
    })
    return pd.DataFrame(rows)


def main() -> None:
    U.apply_nc_style()

    grid = pd.read_csv(_CP.OUTPUTS_DIR / "c4_grid_budget.csv")
    ph_b = pd.read_csv(_CP.OUTPUTS_DIR / "c4_ph_class_budget.csv")
    reg = pd.read_csv(_CP.OUTPUTS_DIR / "c4_regional_inversion.csv")
    emp = build_auditable_empirical_eta()
    acid_chk = compute_acidity_only_check(grid)

    # Strict P2 step curve directly from A4.eta_from_ph (0.80 / 0.90 / 1.00)
    ph_step = np.array([4.30, 6.4999, 6.5001, 7.5000, 7.5001, 8.50])
    eta_step = A4.eta_from_ph(ph_step, "Su2026_StrictP2_Central")
    step_df = pd.DataFrame({"soil_pH": ph_step, "eta_Su2026_StrictP2_Central": eta_step})

    # Area-weighted pH-binned C4 curve
    bins = np.linspace(5.0, 8.2, 17)
    g_tmp = grid.copy()
    g_tmp["pbin"] = pd.cut(g_tmp["pH_alternative_HWSD_D1"], bins=bins)
    curve = g_tmp.groupby("pbin", observed=True).apply(
        lambda d: pd.Series({
            "ph": np.average(d["pH_alternative_HWSD_D1"], weights=d["cropland_ha"]),
            "cen": np.average(d["eta_c4_central"], weights=d["cropland_ha"]),
            "lo": np.average(d["eta_c4_high"], weights=d["cropland_ha"]),
            "hi": np.average(d["eta_c4_low"], weights=d["cropland_ha"]),
        }),
        include_groups=False,
    ).dropna().reset_index(drop=True)

    # Regional dumbbell table ordered by C4 central descending (NC #1 -> SW #6)
    r_sub = reg[reg["region"] != "China (All)"].copy().reset_index(drop=True)
    r_sub["reg_short"] = r_sub["region"].map(U.REGION_SHORT)
    uni_reg = pd.read_csv(_CP.OUTPUTS_DIR / "unified_regional_75yr.csv")[["reg_short", "net75_c6_c4_t_ha"]]
    r_sub = r_sub.merge(uni_reg, on="reg_short", how="left")
    r_sub["rank_p2"] = r_sub["net_t_ha_Ref_Pathway2_pure"].rank(ascending=False).astype(int)
    r_sub["rank_c4"] = r_sub["net_t_ha_C4_Mech_Central"].rank(ascending=False).astype(int)
    r_sub["delta_t_ha"] = r_sub["net_t_ha_C4_Mech_Central"] - r_sub["net_t_ha_Ref_Pathway2_pure"]
    r_sub = r_sub.sort_values("net_t_ha_C4_Mech_Central", ascending=False).reset_index(drop=True)

    # Export clean Excel source data
    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.2.xlsx", engine="openpyxl") as xw:
        grid.to_excel(xw, sheet_name="grid_c4_budget", index=False)
        ph_b.to_excel(xw, sheet_name="ph_class_budget", index=False)
        r_sub.to_excel(xw, sheet_name="regional_inversion", index=False)
        acid_chk.to_excel(xw, sheet_name="acidity_only_check", index=False)
        curve.to_excel(xw, sheet_name="c4_ph_binned_curve", index=False)
        step_df.to_excel(xw, sheet_name="strict_p2_step_curve", index=False)
        emp.to_excel(xw, sheet_name="empirical_eta_synthesis", index=False)

    cmap_diss = LinearSegmentedColormap.from_list(
        "nc_warm_diss", ["#fbf6e9", "#f0c878", "#df7d44", "#c84b31", "#7a1f14"], N=256
    )
    cmap_cdr = LinearSegmentedColormap.from_list(
        "nc_teal_cdr", ["#f7f2e7", "#cfe6e2", "#76b7b2", "#177e77", "#0b4642"], N=256
    )

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 170.0 * U.MM_TO_IN), facecolor="white")

    # Top row: Twin Hero Maps (strictly aligned extent, size, and colorbars)
    ax_a = fig.add_axes([0.015, 0.548, 0.468, 0.405])
    ax_b = fig.add_axes([0.517, 0.548, 0.468, 0.405])

    # Bottom row: 2c (equal-width bars) | 2d (enlarged eta vs pH) | 2e (LARGEST quantitative hero dumbbell)
    ax_c = fig.add_axes([0.062, 0.088, 0.192, 0.355])
    ax_d = fig.add_axes([0.326, 0.088, 0.278, 0.355])
    ax_e = fig.add_axes([0.662, 0.088, 0.323, 0.355])

    # ------------------------------------------------------------------
    # Panel a: Year-1 dissolution speed (lightened province lines, no regional text)
    # ------------------------------------------------------------------
    mesh_a, _ = CM.plot_china_nc_map(
        ax_a,
        grid["lon"].to_numpy(float),
        grid["lat"].to_numpy(float),
        grid["diss_100um_1yr"].to_numpy(float) * 100.0,
        cmap=cmap_diss,
        vmin=0.0,
        vmax=80.0,
        prov_lw=0.20,
        prov_color="#b5bec7",
        prov_alpha=0.80,
        country_lw=0.48,
        dash_lw=0.65,
    )
    cax_a = ax_a.inset_axes([0.02, 0.09, 0.40, 0.044])
    cb_a = fig.colorbar(mesh_a, cax=cax_a, orientation="horizontal", extend="max")
    cb_a.set_ticks([0, 20, 40, 60, 80])
    cb_a.ax.tick_params(labelsize=5.8, length=2.0, pad=1.4)
    cb_a.outline.set_linewidth(0.45)
    cb_a.set_label("Year-1 dissolved fraction (%)", fontsize=6.2, labelpad=2.0)

    ax_a.set_title("Year-1 dissolution speed (100 \u03bcm, Central)", pad=4, fontsize=7.6)
    U.add_panel_label(fig, ax_a, "a", dx_pt=-4, dy_pt=5)

    # ------------------------------------------------------------------
    # Panel b: 75-yr modelled net CDR potential (aligned colorbar, no regional text)
    # ------------------------------------------------------------------
    mesh_b, _ = CM.plot_china_nc_map(
        ax_b,
        grid["lon"].to_numpy(float),
        grid["lat"].to_numpy(float),
        grid["net_t_ha_C4_Mech_Central"].to_numpy(float),
        cmap=cmap_cdr,
        vmin=1.5,
        vmax=4.8,
        prov_lw=0.20,
        prov_color="#b5bec7",
        prov_alpha=0.80,
        country_lw=0.48,
        dash_lw=0.65,
    )
    cax_b = ax_b.inset_axes([0.02, 0.09, 0.40, 0.044])
    cb_b = fig.colorbar(mesh_b, cax=cax_b, orientation="horizontal", extend="both")
    cb_b.set_ticks([1.5, 2.5, 3.5, 4.5])
    cb_b.ax.tick_params(labelsize=5.8, length=2.0, pad=1.4)
    cb_b.outline.set_linewidth(0.45)
    cb_b.set_label("75-yr modeled net CDR (t CO2/ha)", fontsize=6.2, labelpad=2.0)

    ax_b.set_title("75-yr modeled net CDR potential (C4 budget)", pad=4, fontsize=7.6)
    U.add_panel_label(fig, ax_b, "b", dx_pt=-4, dy_pt=5)

    # ------------------------------------------------------------------
    # Panel c: Equal-width 100% stacked alkalinity-fate bars (Mha under labels)
    # ------------------------------------------------------------------
    xc = np.arange(len(ph_b), dtype=float)
    w_c = 0.62
    s_cdr = ph_b["frac_cdr_pct"].to_numpy(float)
    s_nfr = ph_b["frac_nfer_pct"].to_numpy(float)
    s_exc = ph_b["frac_exch_pct"].to_numpy(float)
    s_crp = ph_b["frac_crop_pct"].to_numpy(float)

    ax_c.bar(xc, s_cdr, width=w_c, color=U.TEAL, edgecolor="white", lw=0.5, label="Residual alkalinity")
    ax_c.bar(xc, s_nfr, width=w_c, bottom=s_cdr, color=U.AMBER, edgecolor="white", lw=0.5, label="N nitrification")
    ax_c.bar(xc, s_exc, width=w_c, bottom=s_cdr + s_nfr, color=U.CORAL, edgecolor="white", lw=0.5, label="Exchange acid")
    ax_c.bar(xc, s_crp, width=w_c, bottom=s_cdr + s_nfr + s_exc, color=U.MUTED, edgecolor="white", lw=0.5, label="Crop Ca")

    for i in range(len(xc)):
        if s_cdr[i] >= 18:
            ax_c.text(xc[i], s_cdr[i] / 2.0, f"{s_cdr[i]:.0f}%", ha="center", va="center",
                      fontsize=5.4, color="white", fontweight="bold")
        if s_nfr[i] >= 12:
            ax_c.text(xc[i], s_cdr[i] + s_nfr[i] / 2.0, f"{s_nfr[i]:.0f}%", ha="center", va="center",
                      fontsize=5.4, color=U.INK, fontweight="bold")
        if s_exc[i] >= 10:
            ax_c.text(xc[i], s_cdr[i] + s_nfr[i] + s_exc[i] / 2.0, f"{s_exc[i]:.0f}%", ha="center", va="center",
                      fontsize=5.3, color="white", fontweight="bold")

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["<5.5\n13 Mha", "5.5\u20136.5\n65 Mha", "6.5\u20137.5\n49 Mha", ">7.5\n42 Mha"], fontsize=5.4)
    ax_c.set_xlim(-0.55, 3.55)
    ax_c.set_ylim(0, 128)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Plow-layer pH (cropland area)", fontsize=6.5, labelpad=2.5)
    ax_c.set_ylabel("Alkalinity fate share (%)", fontsize=7.0)
    ax_c.set_title("Alkalinity fate (20 t/ha)", pad=4, fontsize=7.4)
    ax_c.legend(loc="upper center", ncol=2, fontsize=5.0, handlelength=0.75,
                columnspacing=0.70, handletextpad=0.28, labelspacing=0.22,
                bbox_to_anchor=(0.48, 1.02), frameon=False)
    U.add_panel_label(fig, ax_c, "c", dx_pt=-24, dy_pt=5)

    # ------------------------------------------------------------------
    # Panel d: Enlarged eta_eff vs soil pH with Nature/NC literature benchmarks
    # ------------------------------------------------------------------
    ax_d.fill_between(curve["ph"], curve["lo"], curve["hi"], color=U.TEAL_LIGHT, alpha=0.30, lw=0, zorder=2)
    ax_d.plot(curve["ph"], curve["cen"], color=U.TEAL_DARK, lw=1.9, zorder=4)
    ax_d.axhline(1.0, color=U.MUTED, lw=0.70, ls=":", zorder=1)
    ax_d.text(6.15, 1.025, "Strict P2 cap (\u03b7 = 1.0)", fontsize=5.2, color=U.SLATE, va="bottom", ha="left")

    # Strict P2 grey step line
    ax_d.plot(ph_step, eta_step, color=U.SLATE, lw=1.15, ls="--", zorder=3)

    m_su = emp["plot_group"] == "su_charge"
    m_mx = emp["plot_group"] == "su_mixed"
    m_in = emp["plot_group"] == "indep_check"

    # Su et al. (2026) parameter constraints (Plan 2d-A: vertical range bars with lower/upper endpoint squares, no false mean+/-SD)
    for row in emp.loc[m_su].itertuples():
        ax_d.plot([row.soil_ph, row.soil_ph], [row.eta_low, row.eta_high],
                  color=U.NAVY, lw=1.65, solid_capstyle="butt", zorder=5)
        ax_d.plot([row.soil_ph, row.soil_ph], [row.eta_low, row.eta_high],
                  marker="s", ms=2.9, ls="none", mfc=U.NAVY, mec="white", mew=0.35, zorder=5.5)
    # Subtle site tags for Su et al. (2026) points (clear of curves)
    ax_d.text(4.41, 0.39, "Xiangtan", fontsize=5.0, color=U.NAVY, ha="left", va="top")
    ax_d.text(5.48, 0.87, "Shenyang", fontsize=5.0, color=U.NAVY, ha="right", va="center")

    # Kaifeng mixed SIC+DIC single value (open square, direct Nature-style label, no legend duplication)
    kf_x = float(emp.loc[m_mx, "soil_ph"].iloc[0])
    kf_y = float(emp.loc[m_mx, "eta_eff"].iloc[0])
    ax_d.plot(kf_x, kf_y, marker="s", ms=4.3, ls="none", mfc="white", mec=U.NAVY, mew=1.15, zorder=6)
    ax_d.annotate(
        "Kaifeng SIC+DIC (1.30)\nSu et al. (2026)",
        xy=(kf_x - 0.08, kf_y), xytext=(7.22, 1.27),
        fontsize=5.05, color=U.NAVY, ha="right", va="center",
        arrowprops=dict(arrowstyle="->", color=U.NAVY, lw=0.65, shrinkA=1, shrinkB=2),
    )

    # te Pas et al. (2023) external column check (Plan 2d-A: plot both individual columns Wo1=0.53 & Wo2=0.73 connected)
    tp_x = float(emp.loc[m_in, "soil_ph"].iloc[0])
    tp_y_lo = float(emp.loc[m_in, "eta_low"].iloc[0])
    tp_y_hi = float(emp.loc[m_in, "eta_high"].iloc[0])
    ax_d.plot([tp_x, tp_x], [tp_y_lo, tp_y_hi], color="#a86a00", lw=1.45, zorder=5.5)
    ax_d.plot([tp_x, tp_x], [tp_y_lo, tp_y_hi], marker="o", ms=3.9, ls="none",
              mfc=U.AMBER, mec=U.INK, mew=0.55, zorder=6)

    leg_d = [
        Line2D([0], [0], color=U.TEAL_DARK, lw=1.9, label="C4 model (area-wt. mean)"),
        Patch(facecolor=U.TEAL_LIGHT, alpha=0.40, edgecolor="none", label="C4 low\u2013high loss range"),
        Line2D([0], [0], color=U.SLATE, lw=1.15, ls="--", label="Strict P2 step"),
        Line2D([0], [0], color=U.NAVY, lw=1.5, marker="s", mfc=U.NAVY, mec="white", mew=0.3, ms=3.5,
               label="Su et al. (2026) range (n = 3)"),
        Line2D([0], [0], color="#a86a00", lw=1.35, marker="o", mfc=U.AMBER, mec=U.INK, mew=0.5, ms=3.9,
               label="te Pas et al. (2023) columns (n = 2)"),
    ]
    ax_d.legend(
        handles=leg_d, loc="lower right", bbox_to_anchor=(0.99, 0.01), fontsize=5.0,
        handlelength=1.15, labelspacing=0.18, handletextpad=0.35,
        frameon=True, facecolor="white", edgecolor=U.LIGHT_GRAY, framealpha=0.94,
    )

    ax_d.set_xlim(4.22, 8.58)
    ax_d.set_ylim(0.0, 1.40)
    ax_d.set_xticks([4.5, 5.5, 6.5, 7.5, 8.5])
    ax_d.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00, 1.25])
    ax_d.set_xlabel("Plow-layer pH (0\u201320 cm)", fontsize=6.9, labelpad=2.5)
    ax_d.set_ylabel("Effective efficiency \u03b7 (mol CO$_2$ mol$^{-1}$ Ca)", fontsize=7.3)
    ax_d.set_title("Stoichiometric carbon efficiency", pad=4, fontsize=7.4)
    U.add_panel_label(fig, ax_d, "d", dx_pt=-26, dy_pt=5)

    # ------------------------------------------------------------------
    # Panel e: HERO LARGEST QUANTITATIVE PANEL — True-axis horizontal dumbbell
    #          All regions decline (arrows point left); SW drops far more -> rank inversion
    # ------------------------------------------------------------------
    ye = np.arange(len(r_sub), dtype=float)

    # Subtle row shading behind hero NC (row 0) and SW (row 5)
    ax_e.axhspan(-0.42, 0.42, facecolor=U.BLUE_PALE, alpha=0.75, zorder=0)
    ax_e.axhspan(4.58, 5.42, facecolor=U.CORAL_PALE, alpha=0.80, zorder=0)

    for i, r in enumerate(r_sub.itertuples()):
        sh = r.reg_short
        x_p2 = float(r.net_t_ha_Ref_Pathway2_pure)
        x_c4 = float(r.net_t_ha_C4_Mech_Central)
        hero = sh in ("NC", "SW")
        col_main = U.REGION_COLORS[r.region]

        lw_bar = 2.3 if hero else 1.35
        ms_open = 36 if hero else 26
        ms_fill = 44 if hero else 30
        z_base = 5 if hero else 3

        # Directional connector arrow from Ideal P2 (right) -> C4 central (left)
        ax_e.annotate(
            "", xy=(x_c4 + 0.08, ye[i]), xytext=(x_p2 - 0.06, ye[i]),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.32,head_width=0.20" if hero else "-|>,head_length=0.24,head_width=0.15",
                color=col_main, lw=lw_bar, shrinkA=0, shrinkB=0,
            ),
            zorder=z_base,
        )
        # Ideal P2 (open circle) & C4 central (filled circle) — pure rainfed acidity mechanism contrast
        ax_e.scatter([x_p2], [ye[i]], s=ms_open, facecolor="white", edgecolor=col_main,
                     lw=1.3 if hero else 1.0, zorder=z_base + 1)
        ax_e.scatter([x_c4], [ye[i]], s=ms_fill, facecolor=col_main, edgecolor="white",
                     lw=0.65, zorder=z_base + 2)

        # Direct quantitative annotations (clear of band boundaries)
        if sh == "NC":
            ax_e.text(
                x_c4 - 0.12, ye[i],
                "4.79\u21924.49 (#5\u2192#1)",
                ha="right", va="center", fontsize=5.7, color=U.BLUE, fontweight="bold",
            )
        elif sh == "SW":
            ax_e.text(
                0.5 * (x_p2 + x_c4), ye[i] - 0.48,
                "5.02\u21922.73 (\u22122.29; #1\u2192#6)",
                ha="center", va="bottom", fontsize=5.7, color=U.CORAL, fontweight="bold",
            )
        else:
            ax_e.text(
                x_c4 - 0.10, ye[i],
                f"{x_p2:.2f}\u2192{x_c4:.2f}",
                ha="right", va="center", fontsize=5.15, color=col_main, fontweight="bold",
            )

    ax_e.set_yticks(ye)
    yt_labels = [f"#{int(r.rank_c4)} {r.reg_short}" for r in r_sub.itertuples()]
    ax_e.set_yticklabels(yt_labels, fontsize=6.4)
    for tick_lbl, r in zip(ax_e.get_yticklabels(), r_sub.itertuples()):
        tick_lbl.set_color(U.REGION_COLORS[r.region])
        tick_lbl.set_fontweight("bold")

    ax_e.invert_yaxis()
    ax_e.set_xlim(2.12, 5.42)
    ax_e.set_ylim(5.65, -1.25)
    ax_e.set_xticks([2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
    ax_e.set_xlabel("75-yr modeled net CDR (t CO$_2$ ha$^{-1}$)", fontsize=7.3, labelpad=2.5)
    ax_e.set_title("Acidity-driven regional drop & rank reversal", pad=4, fontsize=7.4)

    leg_e = [
        Line2D([0], [0], marker="o", ls="", mfc="white", mec=U.INK, mew=1.15, ms=4.8, label="Ideal P2"),
        Line2D([0], [0], marker="o", ls="", mfc=U.INK, mec="white", mew=0.55, ms=5.0, label="C4 central"),
    ]
    ax_e.legend(
        handles=leg_e, loc="upper center", ncol=2, bbox_to_anchor=(0.50, 1.02),
        fontsize=5.4, handletextpad=0.25, columnspacing=1.0, frameon=False,
    )
    U.add_panel_label(fig, ax_e, "e", dx_pt=-28, dy_pt=5)

    U.export_and_audit(
        fig,
        pdf_name="Fig2_weathering_vs_carbon_efficiency_NC_rev.pdf",
        qa_stem="Fig2_weathering_vs_carbon_efficiency_NC_rev",
        exclude_axes=[cax_a, cax_b],
        row_groups=[["a", "b"], ["c", "d", "e"]],
        exemptions=[
            {"panels": ["c", "d", "e"], "checks": ["panel-width", "horizontal-gutter"],
             "reason": "Asymmetric editorial hierarchy: compact 4-bar 2c, enlarged 2d, largest hero dumbbell 2e"},
        ],
        run_alignment=True,
    )


if __name__ == "__main__":
    main()
