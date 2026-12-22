"""Supplementary Fig. 14: Spatial net CDR cost under GRI and Frontier MRV regimes
and regional marginal abatement cost (MAC) curves.

Panels:
  a  Spatial net CDR cost with GRI MRV (+USD 14.4/t CO2) across China's cropland grids
  b  Spatial net CDR cost with Frontier MRV (+USD 50.9/t CO2) on the identical color scale
  c  Regional base rock-supply cost + GRI & Frontier MRV cost increments (USD/t CO2)
  d  Regional Pathway 2 marginal abatement cost (MAC) curves across 6 Chinese macro-regions

Exports:
  - 论文图片/FigS14_mrv_regional_mac.pdf
  - 绘图数据/Fig.S14.xlsx
  - qa/nc_revision_qa/FigS14_mrv_regional_mac.{png,svg}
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
OUT_DATA = _CP.OUTPUTS_DIR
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

    mrv_g = pd.read_csv(_CP.OUTPUTS_DIR / "mrv_p1_spatial_grid.csv")
    mrv_r = pd.read_csv(_CP.OUTPUTS_DIR / "mrv_p1_regional_summary.csv")
    mac = pd.read_csv(_CP.OUTPUTS_DIR / "mac_curve_p2_regional.csv")

    mrv_r["reg_short"] = mrv_r["region"].map(REG_MAP)
    mrv_r = mrv_r.set_index("reg_short").loc[REG_ORDER].reset_index()
    mac["reg_short"] = mac["group"].map(REG_MAP)

    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.S14.xlsx", engine="openpyxl") as xw:
        mrv_g.to_excel(xw, sheet_name="mrv_spatial_grid", index=False)
        mrv_r.to_excel(xw, sheet_name="mrv_regional_summary", index=False)
        mac.to_excel(xw, sheet_name="regional_P2_MAC_curves", index=False)

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 144.0 * U.MM_TO_IN))

    # Shared cost scale across a & b so MRV jump is immediately visible
    cmap_cost = LinearSegmentedColormap.from_list("nc_cost", [U.TEAL_PALE, U.TEAL_LIGHT, U.AMBER_LIGHT, U.AMBER, U.CORAL, "#6b1912"])
    norm_cost = Normalize(60.0, 210.0)

    ax_a = fig.add_axes([0.025, 0.545, 0.455, 0.410])
    CM.plot_china_nc_map(
        ax_a, mrv_g["lon"].to_numpy(), mrv_g["lat"].to_numpy(), mrv_g["cost_gri_usd_t_co2"].to_numpy(),
        cmap=cmap_cost, norm=norm_cost,
        scs_rect=(0.825, 0.00, 0.175, 0.280), country_lw=0.48, prov_lw=0.22,
    )
    ax_a.set_title("Pathway 1 cost with GRI MRV (+USD 14.4/t)", pad=4, fontsize=7.0, fontweight="bold")
    U.add_panel_label(fig, ax_a, "a", dx_pt=-28, dy_pt=5, fontsize=8.4)

    ax_b = fig.add_axes([0.520, 0.545, 0.455, 0.410])
    CM.plot_china_nc_map(
        ax_b, mrv_g["lon"].to_numpy(), mrv_g["lat"].to_numpy(), mrv_g["cost_frontier_usd_t_co2"].to_numpy(),
        cmap=cmap_cost, norm=norm_cost,
        scs_rect=(0.825, 0.00, 0.175, 0.280), country_lw=0.48, prov_lw=0.22,
    )
    ax_b.set_title("Pathway 1 cost with Frontier MRV (+USD 50.9/t)", pad=4, fontsize=7.0, fontweight="bold")
    U.add_panel_label(fig, ax_b, "b", dx_pt=-28, dy_pt=5, fontsize=8.4)

    cax = fig.add_axes([0.24, 0.515, 0.52, 0.012])
    cb = fig.colorbar(mpl.cm.ScalarMappable(cmap=cmap_cost, norm=norm_cost), cax=cax,
                      orientation="horizontal", extend="both")
    cb.set_ticks([60, 90, 120, 150, 180, 210])
    cb.ax.tick_params(labelsize=5.5, length=2.0, pad=1.2)
    cb.outline.set_linewidth(0.45)
    cb.set_label("Levelized Pathway 1 net CDR cost (USD/t CO2; <60 & >210 clipped)", fontsize=5.6, labelpad=1.5)

    # ---- Panel c: Regional stacked cost (Base + GRI adder + extra Frontier adder) ----
    ax_c = fig.add_axes([0.075, 0.095, 0.405, 0.320])
    xc = np.arange(len(REG_ORDER))
    base = mrv_r["cost_no_mrv_usd_t_co2"].to_numpy()
    gri_add = mrv_r["cost_gri_usd_t_co2"].to_numpy() - base
    fr_extra = mrv_r["cost_frontier_usd_t_co2"].to_numpy() - mrv_r["cost_gri_usd_t_co2"].to_numpy()

    ax_c.bar(xc, base, width=0.58, color=U.TEAL, edgecolor="white", lw=0.4, label="Base supply & spreading", zorder=3)
    ax_c.bar(xc, gri_add, bottom=base, width=0.58, color=U.AMBER, edgecolor="white", lw=0.4, label="GRI MRV (+14.4)", zorder=3)
    ax_c.bar(xc, fr_extra, bottom=base + gri_add, width=0.58, color=U.CORAL, edgecolor="white", lw=0.4,
             label="Frontier MRV extra (+36.4)", zorder=3)

    for i, r in mrv_r.iterrows():
        tot = r["cost_frontier_usd_t_co2"]
        ax_c.text(xc[i], tot + 2.5, f"{tot:.0f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=U.INK)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(REG_ORDER, fontsize=6.4, fontweight="bold")
    ax_c.set_ylim(0, 165)
    ax_c.set_ylabel("Weighted P1 net cost (USD/t CO2)", fontsize=6.5)
    ax_c.set_title("Regional Pathway 1 MRV cost burden", pad=5, fontsize=7.0, fontweight="bold")
    ax_c.legend(frameon=False, loc="upper left", fontsize=5.15, handletextpad=0.3, labelspacing=0.18)
    U.add_panel_label(fig, ax_c, "c", dx_pt=-28, dy_pt=6, fontsize=8.4)

    # ---- Panel d: Regional Pathway 2 MAC curves ----
    ax_d = fig.add_axes([0.568, 0.095, 0.412, 0.320])
    ax_d.axhline(100.0, color=U.SLATE, ls="--", lw=0.75, zorder=1)
    ax_d.axhline(150.0, color=U.MUTED, ls=":", lw=0.75, zorder=1)

    reg_color_short = {
        "SW": U.REGION_COLORS["Southwest China"],
        "SC": U.REGION_COLORS["Central and South China"],
        "EC": U.REGION_COLORS["East China"],
        "NE": U.REGION_COLORS["Northeast China"],
        "NC": U.REGION_COLORS["North China"],
        "NW": U.REGION_COLORS["Northwest China"],
    }
    for reg in REG_ORDER:
        d = mac[mac["reg_short"] == reg].sort_values("cumulative_gt_co2")
        d = d[d["cost_usd_t_co2"] <= 238]
        ax_d.plot(d["cumulative_gt_co2"] * 1000.0, d["cost_usd_t_co2"],
                  color=reg_color_short[reg], lw=1.45, label=reg, zorder=3)

    ax_d.text(174, 103.5, "USD 100/t", ha="right", va="bottom", fontsize=5.1, color=U.SLATE)
    ax_d.text(4, 153.5, "USD 150/t", ha="left", va="bottom", fontsize=5.1, color=U.MUTED)
    ax_d.set_xlim(0, 178)
    ax_d.set_ylim(50, 240)
    ax_d.set_xlabel("Regional cumulative Pathway 2 CDR (Mt CO2)", fontsize=6.5)
    ax_d.set_ylabel("Marginal P2 net cost (USD/t CO2)", fontsize=6.5)
    ax_d.set_title("Regional Pathway 2 MAC curves (no MRV)", pad=5, fontsize=7.0, fontweight="bold")
    ax_d.legend(frameon=False, loc="upper left", ncol=3, fontsize=5.2, columnspacing=0.6, handletextpad=0.3)
    U.add_panel_label(fig, ax_d, "d", dx_pt=-28, dy_pt=6, fontsize=8.4)

    U.export_and_audit(
        fig,
        pdf_name="FigS14_mrv_regional_mac.pdf",
        qa_stem="FigS14_mrv_regional_mac",
        run_alignment=False,
    )


if __name__ == "__main__":
    main()
