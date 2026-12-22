"""Supplementary Fig. 8: Soil moisture-freeze kinetic scaling, exponent sensitivity, and China irrigation cross-validation (C6).

Panels:
  a  Composite hydro-thermal kinetic modifier f(theta, T) across China's 2,459 cropland grids (C6 3-class composite)
  b  Total irrigated cropland fraction (CIrrMap250 2020 + APRA500 2021 paddy)
  c  Moisture exponent & freeze treatment sensitivity of national dissolution at 1, 5, 10, and 75 yr
  d  Multi-dataset regional irrigation cross-validation (CIrrMap250 2020, IrriMap_CN 2019, MIRCA-OS 2020, ISIMIP3a)

Exports:
  - 论文图片/FigS8_moisture_irrigation_audit.pdf
  - 绘图数据/Fig.S8.xlsx
  - qa/nc_revision_qa/FigS8_moisture_irrigation_audit.{png,svg}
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

    f3 = pd.read_csv(_CP.OUTPUTS_DIR / "c6_c9_grid.csv")
    isi = pd.read_csv(_CP.INPUTS_DIR / "isimip_irrigation_0p5.csv")
    ms = pd.read_csv(_CP.INPUTS_DIR / "moisture_sensitivity.csv")

    g = f3.merge(isi[["grid_id", "withd_irr_mm_yr_mean"]], on="grid_id", how="left")
    g["reg_short"] = g["region"].map(REG_MAP)
    g["isimip_irrig_flag"] = (g["withd_irr_mm_yr_mean"].fillna(0.0) >= 50.0).astype(float)

    # Regional irrigation cross-validation (area-weighted fractions, %)
    reg_rows = []
    for reg in REG_ORDER:
        sub = g.loc[g["reg_short"] == reg]
        w = sub["cropland_ha"].to_numpy()
        wsum = max(w.sum(), 1.0)
        reg_rows.append({
            "region": reg,
            "cropland_Mha": wsum / 1e6,
            "CIrrMap250_2020_pct": float(np.sum(sub["f_irrig_total_cirr2020"] * w) / wsum * 100.0),
            "IrriMap_CN_2019_pct": float(np.sum(sub["f_irrig_irrimap2019"] * w) / wsum * 100.0),
            "MIRCA_OS_2020_pct": float(np.sum(sub["f_irrig_mircaos2020"] * w) / wsum * 100.0),
            "ISIMIP3a_gt50mm_pct": float(np.sum(sub["isimip_irrig_flag"] * w) / wsum * 100.0),
        })
    reg_irr = pd.DataFrame(reg_rows)

    ms_cen = ms.loc[ms["tier"] == "central"].copy()
    mode_order = ["none", "freeze_only", "linear_a10", "nonlinear_a15", "steep_a20", "irrigated_floor"]
    mode_labels = ["No moisture\n(none)", "Freeze\nonly", "Linear\n(\u03b1=1.0)", "Baseline\n(\u03b1=1.5)", "Steep\n(\u03b1=2.0)", "Irrig.\nfloor"]
    ms_cen = ms_cen.set_index("moisture_mode").loc[mode_order].reset_index()

    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.S8.xlsx", engine="openpyxl") as xw:
        g[["grid_id", "lon", "lat", "region", "cropland_ha", "f_ht_c6_composite",
           "f_irrig_total_cirr2020", "f_irrig_irrimap2019", "f_irrig_mircaos2020", "withd_irr_mm_yr_mean"]].to_excel(
            xw, sheet_name="grid_hydrology_inputs", index=False
        )
        ms_cen.to_excel(xw, sheet_name="moisture_exponent_sensitivity", index=False)
        reg_irr.to_excel(xw, sheet_name="irrigation_cross_validation", index=False)

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 144.0 * U.MM_TO_IN))

    # Top row: 2 larger China maps (a, b)
    cmap_ht = LinearSegmentedColormap.from_list("nc_ht", ["#f7f0dc", U.AMBER_LIGHT, U.TEAL_LIGHT, U.TEAL, U.NAVY])
    cmap_ir = LinearSegmentedColormap.from_list("nc_irr", ["#f4f6f7", U.BLUE_PALE, U.BLUE_LIGHT, U.BLUE, U.NAVY])

    ax_a = fig.add_axes([0.025, 0.540, 0.455, 0.415])
    CM.plot_china_nc_map(
        ax_a, g["lon"].to_numpy(), g["lat"].to_numpy(), g["f_ht_c6_composite"].to_numpy(),
        cmap=cmap_ht, norm=Normalize(0.0, 1.2),
        scs_rect=(0.825, 0.00, 0.175, 0.280), country_lw=0.48, prov_lw=0.22,
    )
    ax_a.set_title("Composite hydro-thermal modifier f(\u03b8, T)", pad=4, fontsize=7.2, fontweight="bold")
    U.add_panel_label(fig, ax_a, "a", dx_pt=-28, dy_pt=5, fontsize=8.4)
    cax_a = fig.add_axes([0.095, 0.515, 0.315, 0.012])
    cb_a = fig.colorbar(mpl.cm.ScalarMappable(cmap=cmap_ht, norm=Normalize(0.0, 1.2)), cax=cax_a, orientation="horizontal")
    cb_a.set_ticks([0.0, 0.3, 0.6, 0.9, 1.2])
    cb_a.ax.tick_params(labelsize=5.5, length=2.0, pad=1.2)
    cb_a.outline.set_linewidth(0.45)
    cb_a.set_label("f(\u03b8, T) kinetic modifier (dimensionless)", fontsize=5.9, labelpad=1.5)

    ax_b = fig.add_axes([0.520, 0.540, 0.455, 0.415])
    CM.plot_china_nc_map(
        ax_b, g["lon"].to_numpy(), g["lat"].to_numpy(), (g["f_irrig_total_cirr2020"] * 100.0).to_numpy(),
        cmap=cmap_ir, norm=Normalize(0.0, 100.0),
        scs_rect=(0.825, 0.00, 0.175, 0.280), country_lw=0.48, prov_lw=0.22,
    )
    ax_b.set_title("Total irrigated cropland share (CIrrMap250 2020)", pad=4, fontsize=7.2, fontweight="bold")
    U.add_panel_label(fig, ax_b, "b", dx_pt=-28, dy_pt=5, fontsize=8.4)
    cax_b = fig.add_axes([0.590, 0.515, 0.315, 0.012])
    cb_b = fig.colorbar(mpl.cm.ScalarMappable(cmap=cmap_ir, norm=Normalize(0.0, 100.0)), cax=cax_b, orientation="horizontal")
    cb_b.set_ticks([0, 25, 50, 75, 100])
    cb_b.ax.tick_params(labelsize=5.5, length=2.0, pad=1.2)
    cb_b.outline.set_linewidth(0.45)
    cb_b.set_label("Irrigated share of cropland (%)", fontsize=5.9, labelpad=1.5)

    # ---- Panel c: Moisture exponent & freeze sensitivity across horizons ----
    ax_c = fig.add_axes([0.072, 0.095, 0.415, 0.320])
    xc = np.arange(len(mode_order))
    horizons = [
        ("X_1yr_100um", "1 yr", U.CORAL),
        ("X_5yr_100um", "5 yr", U.AMBER),
        ("X_10yr_100um", "10 yr", U.TEAL),
        ("X_75yr_100um", "75 yr", U.NAVY),
    ]
    bw = 0.78 / len(horizons)
    for i, (col, lbl, color) in enumerate(horizons):
        off = (i - 1.5) * bw
        ax_c.bar(xc + off, ms_cen[col] * 100.0, width=bw * 0.92, color=color, edgecolor="white", lw=0.3,
                 label=lbl, zorder=3)
    ax_c.axvspan(2.55, 3.45, color=U.PALE_BG, zorder=0)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(mode_labels, fontsize=5.3)
    ax_c.set_ylim(0, 118)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_ylabel("Dissolved fraction at 100 \u03bcm (%)", fontsize=6.6)
    ax_c.set_title("Moisture-exponent sensitivity (P80 = 100 \u03bcm)", pad=5, fontsize=7.1, fontweight="bold")
    ax_c.legend(frameon=False, loc="upper left", ncol=4, fontsize=5.3, columnspacing=0.7, handletextpad=0.3)
    U.add_panel_label(fig, ax_c, "c", dx_pt=-28, dy_pt=6, fontsize=8.4)

    # ---- Panel d: Multi-dataset regional irrigation cross-validation ----
    ax_d = fig.add_axes([0.568, 0.095, 0.412, 0.320])
    xd = np.arange(len(REG_ORDER))
    ds_specs = [
        ("CIrrMap250_2020_pct", "CIrrMap250 (2020)", U.BLUE),
        ("IrriMap_CN_2019_pct", "IrriMap_CN (2019)", U.TEAL),
        ("MIRCA_OS_2020_pct", "MIRCA-OS (2020)", U.AMBER),
        ("ISIMIP3a_gt50mm_pct", "ISIMIP3a (\u226550 mm)", U.PLUM),
    ]
    bw2 = 0.78 / len(ds_specs)
    for i, (col, lbl, color) in enumerate(ds_specs):
        off = (i - 1.5) * bw2
        ax_d.bar(xd + off, reg_irr[col], width=bw2 * 0.92, color=color, edgecolor="white", lw=0.3,
                 label=lbl, zorder=3)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(REG_ORDER, fontsize=6.4, fontweight="bold")
    ax_d.set_ylim(0, 112)
    ax_d.set_yticks([0, 25, 50, 75, 100])
    ax_d.set_ylabel("Regional irrigated cropland (%)", fontsize=6.6)
    ax_d.set_title("Four-product irrigation comparison", pad=5, fontsize=7.1, fontweight="bold")
    ax_d.legend(frameon=False, loc="upper left", ncol=2, fontsize=5.15, columnspacing=0.7, handletextpad=0.3)
    U.add_panel_label(fig, ax_d, "d", dx_pt=-28, dy_pt=6, fontsize=8.4)

    U.export_and_audit(
        fig,
        pdf_name="FigS8_moisture_irrigation_audit.pdf",
        qa_stem="FigS8_moisture_irrigation_audit",
        run_alignment=False,
    )


if __name__ == "__main__":
    main()
