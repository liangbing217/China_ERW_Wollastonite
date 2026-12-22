"""Supplementary Fig. 11: Dynamic soil pH buffering feedback (M1-M3) and spatial evolution of cost-optimal P80 (2030, 2050, 2100) (C3).

Panels:
  a-c  Frameless China maps of cost-optimal grain size P80 (um) at 2030 (5 yr), 2050 (25 yr), and 2100 (75 yr)
  d    Annual regional net CDR trajectories (2026-2100): M2 static pH vs M3 dynamic pH buffering (NC overtakes SW at 2058-2060)
  e    Regional 2050 (25-yr) net CDR comparison across M1 (Ideal P2), M2 (Strict P2), M3 (BufReal), and M3 (BufStrong)

Exports:
  - 论文图片/FigS11_dynamic_ph_horizon_p80.pdf
  - 绘图数据/Fig.S11.xlsx
  - qa/nc_revision_qa/FigS11_dynamic_ph_horizon_p80.{png,svg}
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
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = _CP.ROOT
D1128 = _CP.AUDIT_DATA_DIR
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

    gm = pd.read_csv(_CP.INPUTS_DIR / "grid_master.csv")[["grid_id", "lon", "lat"]]
    op = pd.read_csv(_CP.OUTPUTS_DIR / "horizon_grid_opt_p80.csv")
    a2 = pd.read_csv(_CP.OUTPUTS_DIR / "annual_regional_curves_m2_m3.csv")
    a3 = pd.read_csv(_CP.OUTPUTS_DIR / "m1_m2_m3_regional_comparison.csv")

    op_s1 = op[(op["app_scenario"] == "S1_original_100") & (op["horizon_yr"].isin([5, 25, 75]))].merge(
        gm, on="grid_id", how="left"
    )
    a2["reg_short"] = a2["region"].map(REG_MAP)
    a3["reg_short"] = a3["region"].map(REG_MAP)

    # Export clean workbook
    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.S11.xlsx", engine="openpyxl") as xw:
        op_s1.to_excel(xw, sheet_name="grid_opt_p80_2030_2050_2100", index=False)
        a2[a2["config"].isin(["M2_StrictP2_Central", "M3_StrictP2_BufReal"])].to_excel(
            xw, sheet_name="annual_M2_vs_M3_curves", index=False
        )
        a3.to_excel(xw, sheet_name="regional_M1_M2_M3_summary", index=False)

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 138.0 * U.MM_TO_IN))

    # Discrete particle-size colormap (upper bin boundary 20.5 includes P80 = 20 um inside <=20 um bin)
    bounds = [0, 20.5, 55, 110, 260, 550, 2500]
    colors = [U.CORAL, U.AMBER, U.TEAL_LIGHT, U.TEAL, U.BLUE, U.NAVY]
    cmap_p80 = ListedColormap(colors)
    norm_p80 = BoundaryNorm(bounds, cmap_p80.N)

    map_specs = [
        ("a", "2030 horizon (5 yr): fine-grain dominated", 5),
        ("b", "2050 horizon (25 yr): regional transition", 25),
        ("c", "2100 horizon (75 yr): coarse-grain shift", 75),
    ]
    col_x = [0.015, 0.345, 0.675]
    mw, mh = 0.315, 0.385
    y_map = 0.555

    for idx, (letter, title, hyr) in enumerate(map_specs):
        ax = fig.add_axes([col_x[idx], y_map, mw, mh])
        sub = op_s1[(op_s1["horizon_yr"] == hyr) & (op_s1["valid_pos"] == True)]
        CM.plot_china_nc_map(
            ax, sub["lon"].to_numpy(), sub["lat"].to_numpy(), sub["opt_p80_um"].to_numpy(),
            cmap=cmap_p80, norm=norm_p80,
            scs_rect=(0.820, 0.00, 0.180, 0.285),
            country_lw=0.45, prov_lw=0.22,
        )
        ax.set_title(title, pad=4, fontsize=6.4, fontweight="bold")
        U.add_panel_label(fig, ax, letter, dx_pt=-14, dy_pt=5, fontsize=8.4)

    # Shared horizontal discrete colorbar centered beneath a-c
    cax = fig.add_axes([0.21, 0.515, 0.58, 0.013])
    sm = mpl.cm.ScalarMappable(cmap=cmap_p80, norm=norm_p80)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[10.25, 37.75, 82.5, 185, 405, 1525])
    cb.ax.set_xticklabels(["\u226420", "25\u201350", "55\u2013100", "110\u2013250", "260\u2013500", ">500 \u03bcm"])
    cb.ax.tick_params(labelsize=5.5, length=0, pad=2.0)
    cb.outline.set_linewidth(0.45)
    cb.set_label("Cost-optimal particle size P80 (\u03bcm; S1 baseline)", fontsize=5.9, labelpad=2.0)

    # ---- Panel d: Annual regional net CDR curves (M2 static pH vs M3 dynamic buffering) ----
    # Match Fig. 4c line styles: Solid = M2 static pH | Dashed = M3 dynamic pH; y starts at 0.0 (no clipping of NC yr 1-2)
    ax_d = fig.add_axes([0.075, 0.095, 0.410, 0.325])
    regs_d = [
        ("SW", "SW (acidic)", U.CORAL),
        ("SC", "SC (acidic)", U.AMBER),
        ("NE", "NE (sub-acidic)", U.TEAL),
        ("NC", "NC (neutral/alk.)", U.BLUE),
    ]
    for reg, lbl, col in regs_d:
        d_m2 = a2[(a2["config"] == "M2_StrictP2_Central") & (a2["reg_short"] == reg)].sort_values("calendar_year")
        d_m3 = a2[(a2["config"] == "M3_StrictP2_BufReal") & (a2["reg_short"] == reg)].sort_values("calendar_year")
        ax_d.plot(d_m2["calendar_year"], d_m2["mean_net_t_ha"], color=col, ls="-", lw=1.45, label=lbl, zorder=4)
        ax_d.plot(d_m3["calendar_year"], d_m3["mean_net_t_ha"], color=col, ls="--", lw=1.05, alpha=0.80, zorder=3)

    # Mark NC vs SW crossover (~2058-2060); stop vertical guide below top note
    ax_d.plot([2059, 2059], [0.0, 4.65], color=U.SLATE, ls=":", lw=0.85, zorder=1)
    ax_d.text(2061, 1.35, "2058\u20132060:\nNC overtakes SW", fontsize=5.2, color=U.INK, fontweight="bold")
    ax_d.text(2028, 4.95, "Solid: M2 static pH  |  Dashed: M3 dynamic pH", fontsize=5.15, color=U.SLATE)

    ax_d.set_xlim(2025, 2101)
    ax_d.set_ylim(0.0, 5.4)
    ax_d.set_xticks([2030, 2050, 2070, 2090, 2100])
    ax_d.set_xlabel("Calendar year (single 20 t/ha application, 100 \u03bcm)", fontsize=6.4)
    ax_d.set_ylabel("Mean cumulative net CDR (t CO2/ha)", fontsize=6.5)
    ax_d.set_title("Dynamic pH buffering trajectories (M2 vs M3)", pad=5, fontsize=7.0, fontweight="bold")
    ax_d.legend(frameon=False, loc="lower right", ncol=2, fontsize=5.15, columnspacing=0.6, handletextpad=0.3)
    U.add_panel_label(fig, ax_d, "d", dx_pt=-28, dy_pt=6, fontsize=8.4)

    # ---- Panel e: Regional 2050 (25-yr) comparison across M1, M2, M3 ----
    ax_e = fig.add_axes([0.568, 0.095, 0.412, 0.325])
    cfgs = [
        ("M1_RefP2_Central", "M1 Ideal P2", U.BLUE),
        ("M2_StrictP2_Central", "M2 Strict P2 (static pH)", U.TEAL),
        ("M3_StrictP2_BufReal", "M3 BufReal (dyn. pH)", U.AMBER),
        ("M3_StrictP2_BufStrong", "M3 BufStrong (dyn. pH)", U.CORAL),
    ]
    a3_25 = a3[a3["horizon_yr"] == 25].copy()
    xe = np.arange(len(REG_ORDER))
    bw = 0.78 / len(cfgs)
    for i, (cfg, lbl, col) in enumerate(cfgs):
        sub = a3_25[a3_25["config"] == cfg].set_index("reg_short").reindex(REG_ORDER)
        off = (i - 1.5) * bw
        ax_e.bar(xe + off, sub["mean_net_t_ha"], width=bw * 0.92, color=col, edgecolor="white", lw=0.3,
                 label=lbl, zorder=3)

    ax_e.set_xticks(xe)
    ax_e.set_xticklabels(REG_ORDER, fontsize=6.4, fontweight="bold")
    ax_e.set_ylim(0, 6.2)
    ax_e.set_ylabel("2050 mean net CDR (t CO2/ha)", fontsize=6.5)
    ax_e.set_title("Dynamic pH feedback at 2050 (25 yr, 100 \u03bcm)", pad=5, fontsize=7.0, fontweight="bold")
    ax_e.legend(frameon=False, loc="upper right", ncol=2, fontsize=5.0, columnspacing=0.5, handletextpad=0.25)
    U.add_panel_label(fig, ax_e, "e", dx_pt=-28, dy_pt=6, fontsize=8.4)

    U.export_and_audit(
        fig,
        pdf_name="FigS11_dynamic_ph_horizon_p80.pdf",
        qa_stem="FigS11_dynamic_ph_horizon_p80",
        run_alignment=False,
    )


if __name__ == "__main__":
    main()
