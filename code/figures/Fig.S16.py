"""Supplementary Fig. 16 (2026-12-21 Revision): 4D joint uncertainty, Sobol variance attribution,
GB 15618-2018 heavy-metal ceilings, and WDPA protected-area exclusion.

Completely upgrades Panels a-b from outdated Ideal P1 Monte Carlo to the Unified Main 4D Joint
Structural-Parametric Uncertainty & Grouped Saltelli-Sobol Variance Decomposition (N=2,000 draws;
6,000 Sobol evaluations), while preserving Panels c-d verbatim.

Panels (180 mm x 146 mm):
  a  Joint posterior distribution of NC->SW crossover year (N=2,000), stratified by kinetic structure K1 vs K2/K3
  b  Grouped Saltelli-Sobol total-effect variance attribution (%) across 8 core outputs
  c  GB 15618-2018 permissible feedstock heavy-metal ceilings (mg/kg rock, acidic dryland pH<=5.5)
  d  WDPA protected-area cropland exclusion across China's 6 macro-regions

Exports:
  - outputs/figures/FigS16_mc_metals_wdpa_NC_rev.pdf & Fig.S16.tif
  - outputs/qa/nc_revision_qa_v2/FigS16_mc_metals_wdpa_NC_rev.{png,svg}
  - data/source_data/Fig.S16.xlsx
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
import numpy as np
import pandas as pd
from PIL import Image

CODE = _CP.CODE_DIR
ROOT = _CP.ROOT
DATA = _CP.DATA_DIR
REV21 = _CP.REV21_DATA_DIR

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


def save_tif_from_png(png_path: Path, tif_path: Path) -> None:
    tif_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(png_path) as im:
        im.convert("RGB").save(tif_path, format="TIFF", compression="tiff_lzw", dpi=(300, 300))


def main() -> None:
    U.apply_nc_style()

    mc = pd.read_csv(_CP.OUTPUTS_DIR / "joint_mc_draws_2000.csv")
    mc_sum = pd.read_csv(_CP.OUTPUTS_DIR / "joint_posterior_summary.csv")
    sob = pd.read_csv(_CP.OUTPUTS_DIR / "sobol_variance_decomposition.csv").set_index("metric")
    prob = pd.read_csv(_CP.OUTPUTS_DIR / "joint_robustness_probabilities.csv").set_index("criterion")["value"]
    hm = pd.read_csv(_CP.INPUTS_DIR / "heavy_metal_limits_gb15618.csv")
    pa = pd.read_csv(_CP.INPUTS_DIR / "pa_fraction_by_grid.csv")
    gm = pd.read_csv(_CP.INPUTS_DIR / "grid_master.csv")

    hm_worst = hm[(hm["land_use"] == "dryland") & (hm["soil_depth_cm"] == 30) &
                  (hm["ph_class"] == "pH <= 5.5")].sort_values("c_rock_max_20t_ha_mg_kg", ascending=True).reset_index(drop=True)

    g = gm.loc[gm["viable"] == True, ["grid_id", "region", "cropland_ha", "cropland_ha_raw"]].merge(  # noqa: E712
        pa[["grid_id", "pa_fraction"]], on="grid_id", how="left"
    )
    g["reg_short"] = g["region"].map(REG_MAP)
    g["pa_fraction"] = g["pa_fraction"].fillna(0.0)
    g["pa_crop_ha"] = g["cropland_ha_raw"] * g["pa_fraction"]
    pa_reg = pd.DataFrame([
        {
            "region": r,
            "raw_cropland_Mha": g.loc[g["reg_short"] == r, "cropland_ha_raw"].sum() / 1e6,
            "excluded_pa_Mha": g.loc[g["reg_short"] == r, "pa_crop_ha"].sum() / 1e6,
            "pa_overlap_pct": float(g.loc[g["reg_short"] == r, "pa_crop_ha"].sum() / max(g.loc[g["reg_short"] == r, "cropland_ha_raw"].sum(), 1.0) * 100.0),
        }
        for r in REG_ORDER
    ])
    nat_pa_pct = float(g["pa_crop_ha"].sum() / max(g["cropland_ha_raw"].sum(), 1.0) * 100.0)

    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.S16.xlsx", engine="openpyxl") as xw:
        mc_sum.to_excel(xw, sheet_name="joint_mc_summary_2000", index=False)
        sob.reset_index().to_excel(xw, sheet_name="sobol_variance_decomp", index=False)
        prob.reset_index().to_excel(xw, sheet_name="robustness_probabilities", index=False)
        hm_worst.to_excel(xw, sheet_name="gb15618_worst_case_limits", index=False)
        pa_reg.to_excel(xw, sheet_name="wdpa_regional_exclusion", index=False)

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 148.0 * U.MM_TO_IN), facecolor="white")
    ax_a = fig.add_axes([0.088, 0.575, 0.375, 0.355])
    ax_b = fig.add_axes([0.618, 0.565, 0.362, 0.330])
    ax_c = fig.add_axes([0.088, 0.095, 0.375, 0.340])
    ax_d = fig.add_axes([0.585, 0.095, 0.395, 0.340])

    # ---- Panel a: Joint posterior distribution of NC->SW crossover year (K1 vs K2/K3) ----
    k1_yr = mc.loc[mc["kin_struct"] == "K1_nH04", "NC_gt_SW_cal"].dropna().to_numpy(float)
    k23_yr = mc.loc[mc["kin_struct"] != "K1_nH04", "NC_gt_SW_cal"].dropna().to_numpy(float)
    all_yr = mc["NC_gt_SW_cal"].dropna().to_numpy(float)

    bins = np.arange(2025, 2068, 2.0)
    ax_a.hist([k23_yr, k1_yr], bins=bins, stacked=True, color=[U.TEAL_LIGHT, U.BLUE],
              edgecolor="white", lw=0.35, alpha=0.88,
              label=[f"K2/K3 low-nH (med. {np.median(k23_yr):.0f})", f"K1 const. fmeta (med. {np.median(k1_yr):.0f})"],
              zorder=3)
    med_all = float(np.median(all_yr))
    p95_lo, p95_hi = float(np.percentile(all_yr, 2.5)), float(np.percentile(all_yr, 97.5))
    ax_a.axvline(med_all, color=U.NAVY, lw=1.35, ls="-", zorder=5, label=f"Joint median ({med_all:.0f})")
    ax_a.axvline(2050.0, color=U.CORAL, lw=1.0, ls="--", zorder=4, label=f"2050 ({prob['P(NC overtakes SW by 2050)']:.1f}% cross)")

    ax_a.text(0.97, 0.52,
              f"95% CI: {p95_lo:.0f}\u2013{p95_hi:.0f}\nP(NC>SW at 2100):\n{prob['P(NC > SW at 2100)']:.2f}%",
              transform=ax_a.transAxes, ha="right", va="top", fontsize=5.1, fontweight="bold", color=U.NAVY,
              bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=U.LIGHT_GRAY, lw=0.55))

    ax_a.set_xlim(2024, 2066)
    ax_a.set_xlabel("Calendar year NC overtakes SW", fontsize=6.5)
    ax_a.set_ylabel("Monte Carlo draws (n = 2,000)", fontsize=6.5)
    ax_a.set_title("Joint posterior of crossover year (K1\u2013K3)", pad=5, fontsize=6.8, fontweight="bold")
    ax_a.legend(loc="upper right", fontsize=5.0, handlelength=1.1, labelspacing=0.16, frameon=False)
    U.add_panel_label(fig, ax_a, "a", dx_pt=-32, dy_pt=6, fontsize=8.4)

    # ---- Panel b: Grouped Saltelli-Sobol total-effect variance attribution ----
    sob_specs = [
        ("NC_gt_SW_yr_cens76",     "Crossover yr (NC>SW)"),
        ("gap75_NC_SW_t_ha",       "75-yr gap (NC\u2212SW)"),
        ("nat75_ret_Gt",           "75-yr nat. potential"),
        ("econ200_75yr_Gt",        "Econ. pot. (\u2264$200/t)"),
        ("L1_res40_2050_cost",     "2050 D3 cost ($/t)"),
        ("D3_minus_D1_isoCost_Mt", "Iso-Cost D3\u2212D1 gain"),
        ("L2_res_2050_Mt",         "2050 cap total (L2)"),
        ("L2_coh_2050_Mt",         "2050 cohorts (L2)"),
    ]
    yb = np.arange(len(sob_specs), dtype=float)
    g_cols = [
        ("ST_norm_pct_G1_Kinetics",   U.BLUE,  "Kinetics & purity"),
        ("ST_norm_pct_G2_Acidity",    U.CORAL, "Acidity budget"),
        ("ST_norm_pct_G3_Hydrology",  U.TEAL,  "Hydrology"),
        ("ST_norm_pct_G4_SupplyEcon", U.AMBER, "Supply & cost/MRV"),
    ]
    left_b = np.zeros(len(sob_specs))
    for gcol, col, glbl in g_cols:
        vals = np.array([float(sob.loc[m, gcol]) for m, _ in sob_specs])
        ax_b.barh(yb, vals, left=left_b, height=0.60, color=col, edgecolor="white", lw=0.45, label=glbl, zorder=3)
        for i, v in enumerate(vals):
            if v >= 12.0:
                tc = U.INK if col == U.AMBER else "white"
                ax_b.text(left_b[i] + v / 2.0, yb[i], f"{v:.0f}%", ha="center", va="center",
                          fontsize=5.0, fontweight="bold", color=tc)
        left_b += vals

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([lbl for _, lbl in sob_specs], fontsize=5.3)
    ax_b.set_ylim(len(sob_specs) - 0.35, -0.65)
    ax_b.set_xlim(0, 100)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Sobol total-effect variance share (%)", fontsize=6.5)
    ax_b.set_title("4D Sobol variance attribution (6,000 runs)", pad=23, fontsize=6.8, fontweight="bold")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.46, 1.16), ncol=2, fontsize=5.0,
                handlelength=0.85, columnspacing=0.65, handletextpad=0.25, frameon=False)
    U.add_panel_label(fig, ax_b, "b", dx_pt=-64, dy_pt=20, fontsize=8.4)

    # ---- Panel c: GB 15618-2018 heavy-metal maximum permissible feedstock concentrations ----
    yc = np.arange(len(hm_worst))
    h = 0.36
    left_floor = 1.0
    ax_c.barh(yc + h / 2, hm_worst["c_rock_max_20t_ha_mg_kg"] - left_floor, left=left_floor, height=h,
              color=U.TEAL, edgecolor="white", lw=0.4, label="Single 20 t/ha")
    ax_c.barh(yc - h / 2, hm_worst["c_rock_max_150t_ha_mg_kg"] - left_floor, left=left_floor, height=h,
              color=U.AMBER, edgecolor="white", lw=0.4, label="Cumulative 150 t/ha")
    ax_c.axvline(20.0, color=U.CORAL, ls="--", lw=1.0, zorder=4)
    ax_c.text(26.0, 8.0, "Ref. ore Ni: 20 mg/kg\n(te Pas et al., 2023)", ha="left", va="center",
              fontsize=5.0, color=U.CORAL, fontweight="bold")
    ax_c.set_xscale("log")
    ax_c.set_xlim(left_floor, 60000)
    ax_c.set_ylim(-0.6, 8.6)
    ax_c.set_xticks([1, 10, 100, 1000, 10000])
    ax_c.set_xticklabels(["1", "10", "100", "1,000", "10,000"], fontsize=6.0)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([f"{r.metal} ({r.gb15618_limit_mg_kg:g})" for r in hm_worst.itertuples()], fontsize=5.5)
    ax_c.set_xlabel("Back-calculated max feedstock conc. (mg/kg, log)", fontsize=6.4)
    ax_c.set_title("GB 15618\u20132018 impurity ceilings (pH \u2264 5.5)", pad=5, fontsize=6.7, fontweight="bold")
    ax_c.legend(frameon=False, loc="lower right", fontsize=5.0)
    U.add_panel_label(fig, ax_c, "c", dx_pt=-32, dy_pt=6, fontsize=8.4)

    # ---- Panel d: WDPA protected-area cropland overlap ----
    xd = np.arange(len(pa_reg))
    bars_d = ax_d.bar(xd, pa_reg["pa_overlap_pct"], width=0.56,
                      color=[U.REGION_COLORS[k] for k in U.REGION_ORDER], edgecolor="white", lw=0.5, zorder=3)
    ax_d.axhline(nat_pa_pct, color=U.NAVY, ls="--", lw=1.0, zorder=4)
    ax_d.text(5.38, 1.98, f"National mean: {nat_pa_pct:.1f}% ({g['pa_crop_ha'].sum()/1e6:.2f} Mha)",
              ha="right", va="top", fontsize=5.1, color=U.NAVY, fontweight="bold")
    for b, row in zip(bars_d, pa_reg.itertuples()):
        y_off = 0.12 if abs(row.pa_overlap_pct - nat_pa_pct) < 0.08 else 0.05
        ax_d.text(b.get_x() + b.get_width() / 2.0, row.pa_overlap_pct + y_off,
                  f"{row.pa_overlap_pct:.1f}%\n({row.excluded_pa_Mha:.2f} Mha)",
                  ha="center", va="bottom", fontsize=5.0, color=U.INK)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(pa_reg["region"].tolist(), fontsize=6.0, fontweight="bold")
    ax_d.set_ylim(0, 2.20)
    ax_d.set_ylabel("WDPA-excluded cropland (%)", fontsize=6.4)
    ax_d.set_title("Cropland exclusion by WDPA protected areas", pad=5, fontsize=6.7, fontweight="bold")
    U.add_panel_label(fig, ax_d, "d", dx_pt=-28, dy_pt=6, fontsize=8.4)

    out_fig_dir = _CP.OUT_FIG_DIR
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    res = U.export_and_audit(
        fig,
        pdf_name="FigS16_mc_metals_wdpa_NC_rev.pdf",
        qa_stem="FigS16_mc_metals_wdpa_NC_rev",
        qa_subdir="nc_revision_qa_v2",
        run_alignment=False,
    )
    save_tif_from_png(Path(res["png"]), out_fig_dir / "Fig.S16.tif")


if __name__ == "__main__":
    main()
