"""Supplementary Fig. 9: PHREEQC v3.8.6 static M0 calcite saturation sensitivity, Year-1 porewater alkalinity,
and literature-bounded downstream carbon preservation envelope (C9 + Gap 3).

Strict epistemic boundaries:
  - M0 static PHREEQC screening indicates geochemical tendency only (never converted to dynamic precipitation flux)
  - L literature retention bounds (0.75-0.90) bracket downstream river-to-ocean alkalinity transport

Panels:
  a  PHREEQC v3.8.6 static M0 calcite SI vs soil pH across pCO2 (0.3%, 1%, 3%) & T (5-25 deg C) at dCa=5 mM
  b  Peak Year-1 porewater Ca/alkalinity increment across China (C6 composite hydrology, mmol/L)
  c  Regional static M0 pathway tendency shares across pCO2 regimes (0.3%, 1.0%, 3.0% pCO2)
  d  Literature-bounded downstream preservation envelope (M0 static split x L retention 75-90%)

Exports:
  - 论文图片/FigS9_phreeqc_downstream_bounds.pdf
  - 绘图数据/Fig.S9.xlsx
  - qa/nc_revision_qa/FigS9_phreeqc_downstream_bounds.{png,svg}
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
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = _CP.ROOT
sys.path.insert(0, str(HERE))

import china_map as CM  # noqa: E402
import nc_fig_utils as U  # noqa: E402

REG_MAP = {
    "Southwest China": "SW",
    "Central and South China": "SC",
    "South China": "SC",
    "East China": "EC",
    "Northeast China": "NE",
    "North China": "NC",
    "Northwest China": "NW",
}
REG_ORDER = ["SW", "SC", "EC", "NE", "NC", "NW"]


def main() -> None:
    U.apply_nc_style()

    _CP.ensure_import_paths()
    import s08_dynamic_ph_buffering as A4  # noqa: E402

    phq = pd.read_csv(_CP.OUTPUTS_DIR / "phreeqc_m0_lookup.csv")
    f3 = pd.read_csv(_CP.OUTPUTS_DIR / "c6_c9_grid.csv")
    c4 = pd.read_csv(_CP.OUTPUTS_DIR / "c4_grid_budget.csv")

    g = f3.merge(
        c4[["grid_id", "diss_100um_75yr", "eta_c4_central", "lca_emis_100um_t_ha",
            "net_t_ha_Ref_Pathway2_pure", "net_t_ha_Su2026_StrictP2_Central", "net_t_ha_C4_Mech_Central"]],
        on="grid_id", how="left",
    )
    g["reg_short"] = g["region"].map(REG_MAP)

    # Panel c: regional share of cropland with static M0 SI_calcite >= 0 (SIC-prone) across pCO2
    reg_si_rows = []
    for reg in REG_ORDER:
        sub = g.loc[g["reg_short"] == reg]
        w = sub["cropland_ha"].to_numpy()
        wsum = max(w.sum(), 1.0)
        reg_si_rows.append({
            "region": reg,
            "sic_prone_pco2_0p3_pct": float(np.sum((sub["si_calcite_low_pco2"] >= 0.0) * w) / wsum * 100.0),
            "sic_prone_pco2_1p0_pct": float(np.sum((sub["si_calcite_cen_pco2"] >= 0.0) * w) / wsum * 100.0),
            "sic_prone_pco2_3p0_pct": float(np.sum((sub["si_calcite_high_pco2"] >= 0.0) * w) / wsum * 100.0),
            "dic_favored_pco2_1p0_pct": float(np.sum((sub["si_calcite_cen_pco2"] <= -0.5) * w) / wsum * 100.0),
        })
    reg_si = pd.DataFrame(reg_si_rows)

    # Panel d: Allocation & retention sensitivity
    # Read direct unclipped grid LCA emissions (lca_emis_100um_t_ha) instead of back-calculating from
    # zero-clipped net CDR (which previously under-deducted ~0.54 Mt CO2e nationwide).
    # Left bars: soil-zone net CDR (zero-clipped per grid); Right bars: signed sum (retaining negatives)
    # with transitional zone split 50% in-situ (1.0) + 50% downstream retention (L = 75-90%).
    w_ha = g["cropland_ha"].to_numpy(float)
    z_code = g["pathway_zone_code"].to_numpy(int)
    gross_p2 = 262.9403 * g["diss_100um_75yr"].to_numpy(float) * 20.0 / 1000.0
    emis_ha = g["lca_emis_100um_t_ha"].to_numpy(float)
    eta_sp2 = A4.eta_from_ph(g["pH_alternative_HWSD_D1"].to_numpy(float), "Su2026_StrictP2_Central")
    eta_c4 = g["eta_c4_central"].to_numpy(float)

    env_rows = []
    for scheme_lbl, col, eta_arr in [
        ("Strict P2 (Su 2026)", "net_t_ha_Su2026_StrictP2_Central", eta_sp2),
        ("C4 Mech (Central)", "net_t_ha_C4_Mech_Central", eta_c4),
    ]:
        gross_s = gross_p2 * eta_arr
        tot_gt = float((g[col].to_numpy(float) * w_ha).sum() / 1e9)
        dic_gt = float((g.loc[z_code == 0, col].to_numpy(float) * w_ha[z_code == 0]).sum() / 1e9)
        trn_gt = float((g.loc[z_code == 1, col].to_numpy(float) * w_ha[z_code == 1]).sum() / 1e9)
        sic_gt = float((g.loc[z_code == 2, col].to_numpy(float) * w_ha[z_code == 2]).sum() / 1e9)
        res = {
            "scheme": scheme_lbl,
            "soil_zone_Gt": tot_gt,
            "M0_DIC_favored_Gt": dic_gt,
            "M0_Transitional_Gt": trn_gt,
            "M0_SIC_prone_Gt": sic_gt,
        }
        for rL, tag in [(0.75, "L75"), (0.82, "L82"), (0.90, "L90")]:
            f_ret = np.where(z_code == 2, 1.0, np.where(z_code == 1, 0.5 + 0.5 * rL, rL))
            # True post-preservation net CDR: gross * f_ret - full LCA emissions (signed sum)
            res[f"preserved_{tag}_Gt"] = float(((gross_s * f_ret - emis_ha) * w_ha).sum() / 1e9)
            res[f"legacy_net_scaled_{tag}_Gt"] = float((g[col].to_numpy(float) * f_ret * w_ha).sum() / 1e9)
        env_rows.append(res)
    env_df = pd.DataFrame(env_rows)

    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.S9.xlsx", engine="openpyxl") as xw:
        phq.to_excel(xw, sheet_name="phreeqc_m0_648_runs", index=False)
        g[["grid_id", "lon", "lat", "region", "cropland_ha", "dca_porewater_c6_mmol_l",
           "si_calcite_low_pco2", "si_calcite_cen_pco2", "si_calcite_high_pco2", "pathway_tendency_zone"]].to_excel(
            xw, sheet_name="grid_alkalinity_si", index=False
        )
        reg_si.to_excel(xw, sheet_name="regional_si_pco2_sensitivity", index=False)
        env_df.to_excel(xw, sheet_name="downstream_preservation_M0_L", index=False)

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 144.0 * U.MM_TO_IN))

    # ---- Panel a: PHREEQC v3.8.6 static M0 calcite SI sensitivity to pCO2 & T ----
    ax_a = fig.add_axes([0.075, 0.560, 0.395, 0.365])
    ax_a.axhline(0.0, color=U.INK, ls="--", lw=0.85, zorder=2)
    ax_a.axhspan(0.0, 3.2, facecolor=U.AMBER_PALE, edgecolor="none", lw=0, alpha=0.55, zorder=0)
    ax_a.axhspan(-5.6, -0.5, facecolor=U.BLUE_PALE, edgecolor="none", lw=0, alpha=0.45, zorder=0)

    sub_dca = phq.loc[phq["dCa_mM"] == 5.0]
    pco2_specs = [
        (-2.5, "pCO2 = 0.3% (10^-2.5)", U.CORAL),
        (-2.0, "pCO2 = 1.0% (central)", U.TEAL),
        (-1.5, "pCO2 = 3.0% (10^-1.5)", U.BLUE),
    ]
    for lp, lbl, col in pco2_specs:
        s15 = sub_dca[(sub_dca["log_pCO2"] == lp) & (sub_dca["T_C"] == 15.0)].sort_values("pH_eff")
        s05 = sub_dca[(sub_dca["log_pCO2"] == lp) & (sub_dca["T_C"] == 5.0)].sort_values("pH_eff")
        s25 = sub_dca[(sub_dca["log_pCO2"] == lp) & (sub_dca["T_C"] == 25.0)].sort_values("pH_eff")
        ax_a.fill_between(s15["pH_eff"], s05["si_calcite"], s25["si_calcite"],
                          facecolor=col, edgecolor="none", alpha=0.16, zorder=1)
        ax_a.plot(s15["pH_eff"], s15["si_calcite"], "o-", color=col, lw=1.35, ms=3.5,
                  zorder=4, label=lbl)

    ax_a.text(4.58, 2.15, "Calcite saturation tendency (SI \u2265 0)", fontsize=5.1, color=U.AMBER, fontweight="bold")
    ax_a.text(4.58, -1.25, "Undersaturated (SI \u2264 \u22120.5)", fontsize=5.2, color=U.BLUE, fontweight="bold")
    ax_a.set_xlim(4.4, 8.6)
    ax_a.set_ylim(-5.5, 3.1)
    ax_a.set_yticks([-5, -3, -1, 0, 1, 3])
    ax_a.set_xlabel("Buffered soil pH (PHREEQC M0 input)", fontsize=6.6)
    ax_a.set_ylabel("Static calcite SI (dCa = 5 mM)", fontsize=6.6)
    ax_a.set_title("PHREEQC v3.8.6 static M0 SI (bands: 5\u201325 \u00b0C)", pad=6, fontsize=7.1, fontweight="bold")
    ax_a.legend(frameon=False, loc="lower right", fontsize=5.2, handletextpad=0.25, labelspacing=0.18)
    U.add_panel_label(fig, ax_a, "a", dx_pt=-28, dy_pt=6, fontsize=8.4)

    # ---- Panel b: Peak Year-1 porewater alkalinity map ----
    ax_b = fig.add_axes([0.525, 0.545, 0.455, 0.405])
    cmap_alk = LinearSegmentedColormap.from_list("nc_alk", ["#f4f7f7", U.TEAL_PALE, U.TEAL_LIGHT, U.AMBER, U.CORAL])
    CM.plot_china_nc_map(
        ax_b, g["lon"].to_numpy(), g["lat"].to_numpy(), g["dca_porewater_c6_mmol_l"].to_numpy(),
        cmap=cmap_alk, norm=Normalize(0.0, 40.0),
        scs_rect=(0.825, 0.00, 0.175, 0.280), country_lw=0.48, prov_lw=0.22,
    )
    ax_b.set_title("Year-1 porewater \u0394Ca (C6 hydrology)", pad=4, fontsize=7.1, fontweight="bold")
    U.add_panel_label(fig, ax_b, "b", dx_pt=-24, dy_pt=5, fontsize=8.4)
    cax_b = fig.add_axes([0.595, 0.518, 0.315, 0.012])
    cb_b = fig.colorbar(mpl.cm.ScalarMappable(cmap=cmap_alk, norm=Normalize(0.0, 40.0)), cax=cax_b, orientation="horizontal")
    cb_b.set_ticks([0, 10, 20, 30, 40])
    cb_b.ax.tick_params(labelsize=5.5, length=2.0, pad=1.2)
    cb_b.outline.set_linewidth(0.45)
    cb_b.set_label("Porewater \u0394Ca (mmol/L, static screening)", fontsize=5.8, labelpad=1.5)

    # ---- Panel c: Regional SIC-prone cropland share across pCO2 ----
    ax_c = fig.add_axes([0.075, 0.095, 0.405, 0.320])
    xc = np.arange(len(REG_ORDER))
    bw = 0.25
    ax_c.bar(xc - bw, reg_si["sic_prone_pco2_0p3_pct"], width=bw * 0.92, color=U.CORAL, edgecolor="white", lw=0.3,
             label="pCO2 = 0.3%", zorder=3)
    ax_c.bar(xc, reg_si["sic_prone_pco2_1p0_pct"], width=bw * 0.92, color=U.TEAL, edgecolor="white", lw=0.3,
             label="pCO2 = 1.0% (central)", zorder=3)
    ax_c.bar(xc + bw, reg_si["sic_prone_pco2_3p0_pct"], width=bw * 0.92, color=U.BLUE, edgecolor="white", lw=0.3,
             label="pCO2 = 3.0%", zorder=3)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(REG_ORDER, fontsize=6.4, fontweight="bold")
    ax_c.set_ylim(0, 114)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_ylabel("Calcite-saturation-tendency share (SI \u2265 0, %)", fontsize=6.1)
    ax_c.set_title("Regional M0 calcite-tendency sensitivity", pad=5, fontsize=7.1, fontweight="bold")
    ax_c.legend(frameon=False, loc="upper left", fontsize=5.25, handletextpad=0.3, labelspacing=0.18)
    U.add_panel_label(fig, ax_c, "c", dx_pt=-28, dy_pt=6, fontsize=8.4)

    # ---- Panel d: Downstream preservation envelope (M0 static split x L retention) ----
    ax_d = fig.add_axes([0.565, 0.095, 0.415, 0.320])
    xd = np.arange(len(env_df))
    w = 0.30

    # Left stacked bar: soil-zone potential split by M0 tendency (DIC / Transitional / SIC)
    ax_d.bar(xd - w * 0.58, env_df["M0_DIC_favored_Gt"], width=w, color=U.BLUE, edgecolor="white", lw=0.35,
             label="M0 DIC-favored", zorder=3)
    ax_d.bar(xd - w * 0.58, env_df["M0_Transitional_Gt"], width=w, bottom=env_df["M0_DIC_favored_Gt"],
             color=U.TEAL_LIGHT, edgecolor="white", lw=0.35, label="M0 Transitional", zorder=3)
    ax_d.bar(xd - w * 0.58, env_df["M0_SIC_prone_Gt"], width=w,
             bottom=env_df["M0_DIC_favored_Gt"] + env_df["M0_Transitional_Gt"],
             color=U.AMBER, edgecolor="white", lw=0.35, label="M0 SIC-prone", zorder=3)

    # Right bar: literature-bounded preserved CDR (central 82% + errorbar 75%-90%)
    y_cen = env_df["preserved_L82_Gt"].to_numpy()
    y_err_lo = y_cen - env_df["preserved_L75_Gt"].to_numpy()
    y_err_hi = env_df["preserved_L90_Gt"].to_numpy() - y_cen
    ax_d.bar(xd + w * 0.58, y_cen, width=w, color=U.PLUM, edgecolor="white", lw=0.35,
             label="Preserved (L: 75\u201390%)", zorder=3)
    ax_d.errorbar(xd + w * 0.58, y_cen, yerr=[y_err_lo, y_err_hi], fmt="none",
                  ecolor=U.INK, elinewidth=1.0, capsize=3.0, zorder=5)

    for i, r in env_df.iterrows():
        ax_d.text(xd[i] - w * 0.58, r["soil_zone_Gt"] + 0.022, f"{r['soil_zone_Gt']:.2f}",
                  ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=U.INK)
        ax_d.text(xd[i] + w * 0.58, r["preserved_L90_Gt"] + 0.022,
                  f"{r['preserved_L75_Gt']:.2f}\u2013{r['preserved_L90_Gt']:.2f}",
                  ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=U.PLUM)

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(["Strict P2\n(Su 2026)", "C4 Mech\n(Central)"], fontsize=6.2, fontweight="bold")
    ax_d.set_xlim(-0.55, 1.55)
    ax_d.set_ylim(0, 1.06)
    ax_d.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_d.set_ylabel("National 75-yr CDR (Gt CO2)", fontsize=6.6)
    ax_d.set_title("Allocation & retention sensitivity (M0 \u00d7 L)", pad=10, fontsize=6.9, fontweight="bold")
    ax_d.text(0.50, 1.015, "Gross \u00d7 [in-situ + (DIC+0.5\u00d7Tr)\u00d775\u201390%] \u2212 full LCA",
              transform=ax_d.transAxes, ha="center", va="bottom", fontsize=5.0, color=U.SLATE)
    ax_d.legend(frameon=False, loc="upper right", ncol=2, fontsize=5.05, columnspacing=0.6, handletextpad=0.3)
    U.add_panel_label(fig, ax_d, "d", dx_pt=-28, dy_pt=10, fontsize=8.4)

    U.export_and_audit(
        fig,
        pdf_name="FigS9_phreeqc_downstream_bounds_NC_rev.pdf",
        qa_stem="FigS9_phreeqc_downstream_bounds_NC_rev",
        exclude_axes=[cax_b],
        run_alignment=False,
    )


if __name__ == "__main__":
    main()
