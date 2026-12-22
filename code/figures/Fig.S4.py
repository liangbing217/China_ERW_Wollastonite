"""Supplementary Fig. 4: National geospatial input layers across China's 2,459 cropland grids (0.5 deg).

Maps:
  a  Topsoil pH (HWSD v2.0 D1)
  b  Mean soil temperature 0-15 cm (ERA5-Land / SoilTemp, deg C)
  c  Effective topsoil saturation S_eff (ERA5-Land, 0-1)
  d  Cropland nitrogen fertilizer application (Yu2022 5 km, kg N/ha/yr)
  e  Road-tortuous wollastonite haul distance (km) & 383 available deposits / active mines
  f  Provincial 2023 electricity grid emission factor (kg CO2/kWh)

Exports:
  - 论文图片/FigS4_inputs.pdf
  - 绘图数据/Fig.S4.xlsx
  - qa/nc_revision_qa/FigS4_inputs.{png,svg}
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


def main() -> None:
    U.apply_nc_style()

    gm = pd.read_csv(_CP.INPUTS_DIR / "grid_master.csv")
    c4 = pd.read_csv(_CP.OUTPUTS_DIR / "c4_grid_budget.csv")
    dep = pd.read_csv(_CP.INPUTS_DIR / "wollastonite_deposits_2021.csv")

    g = gm.loc[gm["viable"] == True].copy()
    g = g.merge(c4[["grid_id", "nfer_kg_ha_yr_clean", "hwsd_cec_soil", "hwsd_bsat"]],
                on="grid_id", how="left")

    # Export clean source table (model baseline uses elec_ef_2022_kg_kwh; archive 2023 alongside for transparency)
    export_cols = [
        "grid_id", "lon", "lat", "province", "region", "cropland_ha",
        "soil_ph", "soil_temp_C", "s_eff_ann_mean", "nfer_kg_ha_yr_clean",
        "wollastonite_haul_km", "elec_ef_2022_kg_kwh", "elec_ef_2023_kg_kwh",
        "elec_price_two_part_cny_kwh", "hwsd_cec_soil", "hwsd_bsat",
    ]
    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.S4.xlsx", engine="openpyxl") as xw:
        g[export_cols].to_excel(xw, sheet_name="cropland_input_grids", index=False)
        dep[["name", "lon", "lat", "size", "status", "province_zh", "available"]].to_excel(
            xw, sheet_name="wollastonite_deposits", index=False
        )

    # Custom harmonious colormaps aligned to NC palette
    cmap_ph = LinearSegmentedColormap.from_list(
        "nc_ph", [U.CORAL, U.AMBER_LIGHT, "#f7f3e3", U.TEAL_LIGHT, U.BLUE]
    )
    cmap_t = LinearSegmentedColormap.from_list(
        "nc_temp", [U.NAVY, U.BLUE_LIGHT, "#eef4f5", U.AMBER_LIGHT, U.CORAL]
    )
    cmap_s = LinearSegmentedColormap.from_list(
        "nc_seff", ["#f6eedc", U.AMBER_LIGHT, U.TEAL_LIGHT, U.TEAL, U.NAVY]
    )
    cmap_n = LinearSegmentedColormap.from_list(
        "nc_nfer", ["#f5f4ee", U.AMBER_LIGHT, U.AMBER, U.CORAL, "#7a1f16"]
    )
    cmap_d = LinearSegmentedColormap.from_list(
        "nc_haul", [U.TEAL_PALE, U.TEAL_LIGHT, U.BLUE_LIGHT, U.BLUE, U.NAVY]
    )
    cmap_ef = LinearSegmentedColormap.from_list(
        "nc_ef", [U.TEAL_PALE, U.TEAL_LIGHT, U.PLUM_LIGHT, U.PLUM, "#4a1b3d"]
    )

    specs = [
        ("a", "Topsoil pH (HWSD v2.0)", "soil_ph", cmap_ph, Normalize(4.8, 8.4),
         "Soil pH", [5.0, 6.0, 7.0, 8.0], False),
        ("b", "Topsoil temperature (0\u201315 cm)", "soil_temp_C", cmap_t, Normalize(0.0, 24.0),
         "Temperature (\u00b0C)", [0, 6, 12, 18, 24], False),
        ("c", "Effective soil saturation (ERA5-Land)", "s_eff_ann_mean", cmap_s, Normalize(0.15, 0.95),
         "Annual mean S_eff", [0.2, 0.4, 0.6, 0.8], False),
        ("d", "N fertilizer load (Yu2022 5 km)", "nfer_kg_ha_yr_clean", cmap_n, Normalize(0.0, 420.0),
         "kg N/ha/yr", [0, 100, 200, 300, 400], False),
        ("e", "Haul distance & 383 available records", "wollastonite_haul_km", cmap_d, Normalize(0.0, 700.0),
         "Road haul distance (km)", [0, 200, 400, 600], True),
        ("f", "Provincial grid EF (2022 model input)", "elec_ef_2022_kg_kwh", cmap_ef, Normalize(0.10, 0.73),
         "kg CO2/kWh (2022)", [0.15, 0.30, 0.45, 0.60, 0.72], False),
    ]

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 146.0 * U.MM_TO_IN))
    col_x = [0.015, 0.345, 0.675]
    row_y = [0.555, 0.085]
    mw, mh = 0.315, 0.375

    # Pre-project deposit coordinates to Albers km
    avail_dep = dep.loc[dep["available"] == True].copy()
    ax_dep, ay_dep = CM.project_albers(avail_dep["lon"].to_numpy(), avail_dep["lat"].to_numpy())
    is_active = (avail_dep["status"] == "开采").to_numpy()
    in_main = (ax_dep >= -2750) & (ax_dep <= 2350) & (ay_dep >= 200) & (ay_dep <= 6080)

    for idx, (letter, title, col, cmap, norm, cbar_lbl, ticks, show_dep) in enumerate(specs):
        r, c = idx // 3, idx % 3
        ax = fig.add_axes([col_x[c], row_y[r], mw, mh])
        CM.plot_china_nc_map(
            ax, g["lon"].to_numpy(), g["lat"].to_numpy(), g[col].to_numpy(),
            cmap=cmap, norm=norm,
            scs_rect=(0.820, 0.00, 0.180, 0.285),
            country_lw=0.45, prov_lw=0.22,
        )
        if show_dep:
            m_other = in_main & (~is_active)
            m_act = in_main & is_active
            ax.scatter(ax_dep[m_other], ay_dep[m_other], s=3.0, color=U.AMBER,
                       edgecolor="none", alpha=0.75, zorder=5, label="Other avail. (n=334; tot. 383)")
            ax.scatter(ax_dep[m_act], ay_dep[m_act], s=11.0, marker="^", color=U.CORAL,
                       edgecolor="white", lw=0.30, zorder=6, label="Status 'Mining' (n=49)")
            ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.01),
                      fontsize=5.2, handletextpad=0.2, labelspacing=0.15)

        ax.set_title(title, pad=4, fontsize=6.5, fontweight="bold")
        U.add_panel_label(fig, ax, letter, dx_pt=-14, dy_pt=4, fontsize=8.4)

        # Compact horizontal colorbar below each map
        cax = fig.add_axes([col_x[c] + 0.040, row_y[r] - 0.024, mw - 0.080, 0.011])
        sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_ticks(ticks)
        cb.ax.tick_params(labelsize=5.4, length=2.0, pad=1.2)
        cb.outline.set_linewidth(0.45)
        cb.set_label(cbar_lbl, fontsize=5.8, labelpad=1.5)

    U.export_and_audit(
        fig,
        pdf_name="FigS4_inputs.pdf",
        qa_stem="FigS4_inputs",
        run_alignment=False,
    )


if __name__ == "__main__":
    main()
