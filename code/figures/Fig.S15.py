"""Supplementary Fig. 15 (2026-12-21 Revision): Matched priority-tier migration & Unified Iso-Rock / Iso-Cost strategy sweeps.

Panels (180 mm x 148 mm):
  a  D3 priority tiers (2050, Strict P2 vs matched $7.5/t)
  b  D3 priority tiers (2050, C4 Mech matched $7.5/t -> NE+NC 70.1% -> 85.2%, Unified 92.0% North)
  c  Iso-Rock budget sweep (0.6-500 Mt, Unified C4-Annual, 2050): D1 vs D2 vs D3 weighted net cost ($/t CO2)
  d  Iso-Cost expenditure sweep ($100M-$2,000M, Unified C4-Annual, 2050, 40.29 Mt cap): D1 vs D2 vs D3 net CDR (Mt CO2)

Exports:
  - outputs/figures/FigS15_reserve_deployment_priority_NC_rev.pdf & Fig.S15.tif
  - outputs/qa/nc_revision_qa_v2/FigS15_reserve_deployment_priority_NC_rev.{png,svg}
  - data/source_data/Fig.S15.xlsx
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
from matplotlib.collections import PolyCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image

CODE = _CP.CODE_DIR
ROOT = _CP.ROOT
DATA = _CP.DATA_DIR
REV21 = _CP.REV21_DATA_DIR

import china_map as CM  # noqa: E402
import erw_model as M  # noqa: E402
import nc_fig_utils as U  # noqa: E402

MAT = M.MATERIALS["wollastonite_w694"]


def save_tif_from_png(png_path: Path, tif_path: Path) -> None:
    tif_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(png_path) as im:
        im.convert("RGB").save(tif_path, format="TIFF", compression="tiff_lzw", dpi=(300, 300))


def _assign_d3_tiers_matched(df: pd.DataFrame, net_col: str, rock_p: float = 7.5) -> np.ndarray:
    elec = df["electricity_price_usd_mwh"].to_numpy(float)
    diesel = df["diesel_usd_l"].to_numpy(float)
    dist = df["wollastonite_haul_km"].to_numpy(float)
    cost_t = M.process_cost_usd_t(100.0, MAT, elec, rock_p, diesel, dist)["total"]
    net_kg = df[net_col].to_numpy(float)
    cost_co2 = np.where(net_kg > 0, cost_t / np.maximum(net_kg / 1000.0, 1e-12), np.inf)
    order = np.argsort(cost_co2)
    rock_mt = df["cropland_ha"].to_numpy(float) * 20.0 / 1e6
    tiers = np.where(net_kg <= 0, 0, 4).astype(int)
    cum = 0.0
    for idx in order:
        if not np.isfinite(cost_co2[idx]):
            continue
        if cum < 40.2874:
            tiers[idx] = 1
        elif cum < 201.437:
            tiers[idx] = 2
        elif cum < 500.0:
            tiers[idx] = 3
        cum += rock_mt[idx]
    return tiers


def _overlay_unranked(ax, df: pd.DataFrame, mask: np.ndarray) -> None:
    if not mask.any():
        return
    slon = df.loc[mask, "lon"].to_numpy(float)
    slat = df.loc[mask, "lat"].to_numpy(float)
    c_lon = np.column_stack([slon - 0.25, slon + 0.25, slon + 0.25, slon - 0.25])
    c_lat = np.column_stack([slat - 0.25, slat - 0.25, slat + 0.25, slat + 0.25])
    px, py = CM.project_albers(c_lon, c_lat)
    quads = np.stack([px, py], axis=-1)
    ax.add_collection(PolyCollection(quads, facecolors="#ffffff", edgecolors="#6c7a88", linewidths=0.28, zorder=3.5))


def main() -> None:
    U.apply_nc_style()

    g6 = pd.read_csv(_CP.OUTPUTS_DIR / "constraints_priority_grid.csv")
    g6["d3_tier_c4_2050_matched"] = _assign_d3_tiers_matched(g6, "net25_c4_kg_t", rock_p=7.5)
    t3_ir = pd.read_csv(_CP.OUTPUTS_DIR / "siting_iso_rock_comparison.csv")
    t3_ic = pd.read_csv(_CP.OUTPUTS_DIR / "siting_iso_cost_comparison.csv")

    ir_25 = t3_ir[(t3_ir["scheme"] == "Unified_C4_Ann_Active95") & (t3_ir["target_year"] == 2050)].copy()
    ic_25 = t3_ic[(t3_ic["scheme"] == "Unified_C4_Ann_Active95") & (t3_ic["target_year"] == 2050) &
                  (t3_ic["cost_basis"] == "Total_incl_GRI_MRV") & (t3_ic["rock_cap_mt"] < 100.0)].copy()

    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.S15.xlsx", engine="openpyxl") as xw:
        g6[["grid_id", "lon", "lat", "region", "cropland_ha", "d3_tier_sp2_2050", "d3_tier_c4_2050_matched"]].to_excel(
            xw, sheet_name="priority_tier_maps", index=False)
        ir_25.to_excel(xw, sheet_name="unified_isorock_2050", index=False)
        ic_25.to_excel(xw, sheet_name="unified_isocost_2050", index=False)

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 148.0 * U.MM_TO_IN), facecolor="white")
    tier_cmap = ListedColormap([U.TEAL_DARK, U.BLUE, "#a5c8df", "#dfe5eb"])
    tier_norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], tier_cmap.N)

    t_sp2 = g6["d3_tier_sp2_2050"].to_numpy(int)
    t_c4 = g6["d3_tier_c4_2050_matched"].to_numpy(int)
    n0_sp2, n0_c4 = int((t_sp2 == 0).sum()), int((t_c4 == 0).sum())

    ax_a = fig.add_axes([0.025, 0.545, 0.455, 0.410])
    CM.plot_china_nc_map(ax_a, g6["lon"].to_numpy(), g6["lat"].to_numpy(), np.where(t_sp2 == 0, np.nan, t_sp2.astype(float)),
                         cmap=tier_cmap, norm=tier_norm, scs_rect=(0.825, 0.00, 0.175, 0.280), country_lw=0.48, prov_lw=0.22)
    _overlay_unranked(ax_a, g6, t_sp2 == 0)
    ax_a.set_title("D3 priority: Strict P2 (2050; 70.1% NE+NC)", pad=4, fontsize=6.7, fontweight="bold")
    U.add_panel_label(fig, ax_a, "a", dx_pt=-28, dy_pt=5, fontsize=8.4)

    ax_b = fig.add_axes([0.520, 0.545, 0.455, 0.410])
    CM.plot_china_nc_map(ax_b, g6["lon"].to_numpy(), g6["lat"].to_numpy(), np.where(t_c4 == 0, np.nan, t_c4.astype(float)),
                         cmap=tier_cmap, norm=tier_norm, scs_rect=(0.825, 0.00, 0.175, 0.280), country_lw=0.48, prov_lw=0.22)
    _overlay_unranked(ax_b, g6, t_c4 == 0)
    ax_b.set_title("D3 priority: C4 Mech. (2050; 85.2% NE+NC)", pad=4, fontsize=6.7, fontweight="bold")
    U.add_panel_label(fig, ax_b, "b", dx_pt=-28, dy_pt=5, fontsize=8.4)

    leg_ab = [
        Patch(facecolor=U.TEAL_DARK, edgecolor="none", label="Tier 1 (\u226440.3 Mt cap)"),
        Patch(facecolor=U.BLUE, edgecolor="none", label="Tier 2 (40\u2013201 Mt)"),
        Patch(facecolor="#a5c8df", edgecolor="none", label="Tier 3 (201\u2013500 Mt)"),
        Patch(facecolor="#dfe5eb", edgecolor="none", label="Tier 4 (>500 Mt)"),
        Patch(facecolor="#ffffff", edgecolor="#6c7a88", lw=0.65, label=f"Net CDR \u2264 0 (a:{n0_sp2}; b:{n0_c4})"),
    ]
    fig.legend(handles=leg_ab, loc="center", bbox_to_anchor=(0.50, 0.512), ncol=5,
               fontsize=5.15, handlelength=0.95, columnspacing=0.80, handletextpad=0.32, frameon=False)

    # ---- Panel c (UPGRADED): Iso-Rock cost sweep under Unified C4-Annual (2050) ----
    ax_c = fig.add_axes([0.078, 0.088, 0.402, 0.305])
    ax_c.axvline(40.29, color=U.PLUM, ls="--", lw=0.95, zorder=2)
    strat_specs = [
        ("D1_WeatheringRate", "D1 Weathering rate", U.CORAL, "o-"),
        ("D2_CarbonEff_Rock", "D2 Carbon eff. (/t rock)", U.AMBER, "s--"),
        ("D3_CostEff_Dollar", "D3 Cost eff. (min $/t)", U.TEAL_DARK, "D-"),
    ]
    for st, lbl, col, fmt in strat_specs:
        d = ir_25[ir_25["strategy"] == st].sort_values("budget_mt")
        ax_c.plot(d["budget_mt"], d["weighted_cost_incl_mrv"], fmt, color=col, lw=1.45, ms=3.2, mec="white", mew=0.35, label=lbl, zorder=4)

    ax_c.text(48.0, 232, "40.3 Mt MNR\nreserve cap", fontsize=5.1, color=U.PLUM, fontweight="bold", va="center")
    ax_c.set_xscale("log")
    ax_c.set_xlim(0.45, 650)
    ax_c.set_xticks([0.6, 2, 10, 40, 100, 200, 500])
    ax_c.set_xticklabels(["0.6", "2", "10", "40", "100", "200", "500"])
    max_y_c = float(ir_25["weighted_cost_incl_mrv"].max())
    ax_c.set_ylim(105, max(480.0, max_y_c * 1.08))
    ax_c.set_xlabel("Cumulative rock budget (Mt wollastonite, log)", fontsize=6.8)
    ax_c.set_ylabel("Weighted net cost (USD t$^{-1}$ CO$_2$)", fontsize=7.2)
    ax_c.set_title("Iso-Rock siting cost (2050, Unified C4-Annual)", pad=5, fontsize=6.8, fontweight="bold")
    ax_c.legend(frameon=False, loc="upper right", fontsize=5.0, handletextpad=0.25, labelspacing=0.16)
    U.add_panel_label(fig, ax_c, "c", dx_pt=-28, dy_pt=6, fontsize=8.4)

    # ---- Panel d (UPGRADED): Iso-Cost expenditure sweep (Unified C4-Annual, 2050, 40.29 Mt cap) ----
    ax_d = fig.add_axes([0.570, 0.088, 0.408, 0.305])
    b_star = float(ic_25[ic_25["budget_label"] == "B*_D3_40Mt"]["budget_musd"].iloc[0])
    ax_d.axvline(b_star / 1000.0, color=U.PLUM, ls="--", lw=0.95, zorder=2)

    for st, lbl, col, fmt in strat_specs:
        d = ic_25[(ic_25["strategy"] == st) & (ic_25["budget_musd"] <= 2050.0)].sort_values("budget_musd")
        ax_d.plot(d["budget_musd"] / 1000.0, d["net_cdr_mt"], fmt, color=col, lw=1.45, ms=3.2, mec="white", mew=0.35, label=lbl, zorder=4)

    # Annotate exact anchor gap at B* = $1.27B
    v_d1 = float(ic_25[(ic_25["strategy"] == "D1_WeatheringRate") & (ic_25["budget_label"] == "B*_D3_40Mt")]["net_cdr_mt"].iloc[0])
    v_d3 = float(ic_25[(ic_25["strategy"] == "D3_CostEff_Dollar") & (ic_25["budget_label"] == "B*_D3_40Mt")]["net_cdr_mt"].iloc[0])
    ax_d.annotate("", xy=(b_star / 1000.0, v_d3 - 0.15), xytext=(b_star / 1000.0, v_d1 + 0.15),
                  arrowprops=dict(arrowstyle="<->", color=U.NAVY, lw=1.0), zorder=5)
    ax_d.text(b_star / 1000.0 + 0.06, 0.5 * (v_d1 + v_d3), f"+{v_d3 - v_d1:.2f} Mt\n(+121%)",
              fontsize=5.2, color=U.NAVY, fontweight="bold", va="center", ha="left")
    ax_d.text(b_star / 1000.0 - 0.04, 9.5, "B* = $1.27B\n(D3 hits 40.3 Mt)", fontsize=5.0,
              color=U.PLUM, fontweight="bold", ha="right", va="top")

    ax_d.set_xlim(0.0, 2.15)
    ax_d.set_ylim(0.0, 10.2)
    ax_d.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_d.set_xlabel("Total expenditure budget (USD billion, incl. GRI MRV)", fontsize=6.8)
    ax_d.set_ylabel("2050 cumulative net CDR (Mt CO$_2$)", fontsize=7.2)
    ax_d.set_title("Iso-Cost siting gain (40.3 Mt cap, Unified)", pad=5, fontsize=6.8, fontweight="bold")
    ax_d.legend(frameon=False, loc="upper left", fontsize=5.0, handletextpad=0.25, labelspacing=0.16)
    U.add_panel_label(fig, ax_d, "d", dx_pt=-28, dy_pt=6, fontsize=8.4)

    out_fig_dir = _CP.OUT_FIG_DIR
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    res = U.export_and_audit(
        fig,
        pdf_name="FigS15_reserve_deployment_priority_NC_rev.pdf",
        qa_stem="FigS15_reserve_deployment_priority_NC_rev",
        qa_subdir="nc_revision_qa_v2",
        run_alignment=False,
    )
    save_tif_from_png(Path(res["png"]), out_fig_dir / "Fig.S15.tif")


if __name__ == "__main__":
    main()
