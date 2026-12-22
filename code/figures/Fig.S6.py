"""Supplementary Fig. 6: Spatial acid-source and native carbonate budgets and regional CDR efficiency sensitivity (C4).

Panels:
  a  Topsoil exchangeable acidity pool (HWSD v2.0 CEC * (1 - BSAT), kmol_c/ha)
  b  Cumulative N-fertilizer acidification load (Yu2022 5 km, kmol_c/ha)
  c  Native topsoil calcium carbonate content (HWSD v2.0 T_CaCO3, % eq.)
  d  Regional net CDR sensitivity across 6 efficiency/acid-loss schemes (regional rank reversal)
  e  National 75-yr net CDR envelope across accounting schemes (Gt CO2)

Exports:
  - 论文图片/FigS6_acid_carbonate_sensitivity.pdf
  - 绘图数据/Fig.S6.xlsx
  - qa/nc_revision_qa/FigS6_acid_carbonate_sensitivity.{png,svg}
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

SCHEMES = [
    ("net_t_ha_Ref_Pathway2_pure", "Ideal P2 (baseline)", U.BLUE),
    ("net_t_ha_Su2026_StrictP2_Central", "Strict P2 (Su 2026)", U.TEAL),
    ("net_t_ha_C4_Mech_LowLoss", "C4 Mech (low loss)", U.SAGE),
    ("net_t_ha_C4_Mech_Central", "C4 Mech (central)", U.AMBER),
    ("net_t_ha_Su2026_NetAcid_StrictP2", "Net-acid Strict P2", U.PLUM),
    ("net_t_ha_C4_Mech_HighLoss", "C4 Mech (high loss)", U.CORAL),
]


def main() -> None:
    U.apply_nc_style()

    c4 = pd.read_csv(_CP.OUTPUTS_DIR / "c4_grid_budget.csv")
    c4["reg_short"] = c4["region"].map(REG_MAP)

    # Aggregate regional & national totals (Mt CO2 & Gt CO2)
    reg_rows = []
    for reg in REG_ORDER:
        sub = c4.loc[c4["reg_short"] == reg]
        row = {"region": reg, "cropland_Mha": sub["cropland_ha"].sum() / 1e6}
        for col, lbl, _ in SCHEMES:
            row[col] = float((sub[col] * sub["cropland_ha"]).sum() / 1e6)  # Mt CO2
        reg_rows.append(row)
    reg_df = pd.DataFrame(reg_rows)

    nat_rows = []
    for col, lbl, _ in SCHEMES:
        tot_gt = float((c4[col] * c4["cropland_ha"]).sum() / 1e9)
        w_eta = float((c4[col] * c4["cropland_ha"]).sum() / (c4["net_t_ha_Ref_Pathway2_pure"] * c4["cropland_ha"]).sum())
        nat_rows.append({"scheme_col": col, "scheme_label": lbl, "national_Gt_CO2": tot_gt, "ratio_to_ideal_P2": w_eta})
    nat_df = pd.DataFrame(nat_rows)

    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.S6.xlsx", engine="openpyxl") as xw:
        c4[["grid_id", "lon", "lat", "region", "cropland_ha", "exch_acid_pool_kmolc_ha",
            "sink_nfer_central_kmolc_ha", "hwsd_tcarbon_eq", "eta_c4_low", "eta_c4_central", "eta_c4_high"]].to_excel(
            xw, sheet_name="grid_acid_carbonate", index=False
        )
        reg_df.to_excel(xw, sheet_name="regional_sensitivity_Mt", index=False)
        nat_df.to_excel(xw, sheet_name="national_sensitivity_Gt", index=False)

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 134.0 * U.MM_TO_IN))

    # Top row: 3 China maps
    cmap_exch = LinearSegmentedColormap.from_list("nc_exch", ["#f5f4ee", U.AMBER_LIGHT, U.AMBER, U.CORAL, "#7a1f16"])
    cmap_nfer = LinearSegmentedColormap.from_list("nc_nacid", ["#f3f6f7", U.PLUM_LIGHT, U.PLUM, "#4a1b3d"])
    cmap_carb = LinearSegmentedColormap.from_list("nc_carb", ["#f6f7f5", U.TEAL_PALE, U.TEAL_LIGHT, U.TEAL, U.NAVY])

    map_specs = [
        ("a", "Exchangeable acidity pool", "exch_acid_pool_kmolc_ha", cmap_exch, Normalize(0, 220),
         "kmol_c ha$^{-1}$ (HWSD v2.0)", [0, 50, 100, 150, 200]),
        ("b", "5-yr N acidification deduction (C4)", "sink_nfer_central_kmolc_ha", cmap_nfer, Normalize(0, 110),
         "kmol_c ha$^{-1}$ (5-yr capped)", [0, 25, 50, 75, 100]),
        ("c", "Native topsoil CaCO3", "hwsd_tcarbon_eq", cmap_carb, Normalize(0, 14),
         "CaCO3 eq. (% wt)", [0, 3, 6, 9, 12]),
    ]
    col_x = [0.015, 0.345, 0.675]
    mw, mh = 0.315, 0.395
    y_map = 0.545

    for idx, (letter, title, col, cmap, norm, clbl, ticks) in enumerate(map_specs):
        ax = fig.add_axes([col_x[idx], y_map, mw, mh])
        CM.plot_china_nc_map(
            ax, c4["lon"].to_numpy(), c4["lat"].to_numpy(), c4[col].to_numpy(),
            cmap=cmap, norm=norm,
            scs_rect=(0.820, 0.00, 0.180, 0.285),
            country_lw=0.45, prov_lw=0.22,
        )
        ax.set_title(title, pad=3, fontsize=7.0, fontweight="bold")
        U.add_panel_label(fig, ax, letter, dx_pt=0, dy_pt=4, fontsize=8.4)

        cax = fig.add_axes([col_x[idx] + 0.038, y_map - 0.026, mw - 0.076, 0.012])
        sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_ticks(ticks)
        cb.ax.tick_params(labelsize=5.4, length=2.0, pad=1.2)
        cb.outline.set_linewidth(0.45)
        cb.set_label(clbl, fontsize=6.0 if "$" not in clbl else 7.2, labelpad=1.5)

    # ---- Panel d: Regional grouped sensitivity across 6 schemes ----
    ax_d = fig.add_axes([0.072, 0.105, 0.505, 0.320])
    xr = np.arange(len(REG_ORDER))
    n_s = len(SCHEMES)
    bw = 0.78 / n_s
    for i, (col, lbl, color) in enumerate(SCHEMES):
        off = (i - (n_s - 1) / 2.0) * bw
        ax_d.bar(xr + off, reg_df[col], width=bw * 0.92, color=color, edgecolor="white", lw=0.3,
                 label=lbl, zorder=3)

    ax_d.set_xticks(xr)
    ax_d.set_xticklabels(REG_ORDER, fontsize=6.4, fontweight="bold")
    ax_d.set_ylim(0, 275)
    ax_d.set_ylabel("75-yr regional net CDR (Mt CO2)", fontsize=6.7)
    ax_d.set_title("Regional net CDR sensitivity & rank shift", pad=5, fontsize=7.1, fontweight="bold")
    ax_d.legend(frameon=False, loc="upper left", ncol=2, fontsize=5.15,
                columnspacing=0.8, handletextpad=0.3, labelspacing=0.2)
    U.add_panel_label(fig, ax_d, "d", dx_pt=-26, dy_pt=6, fontsize=8.4)

    # ---- Panel e: National sensitivity horizontal bar summary ----
    ax_e = fig.add_axes([0.745, 0.105, 0.235, 0.320])
    ye = np.arange(len(nat_df))[::-1]
    cols_e = [s[2] for s in SCHEMES]
    ax_e.barh(ye, nat_df["national_Gt_CO2"], height=0.62, color=cols_e, edgecolor="white", lw=0.4, zorder=3)
    for y_pos, row in zip(ye, nat_df.itertuples()):
        ax_e.text(row.national_Gt_CO2 + 0.018, y_pos, f"{row.national_Gt_CO2:.2f} Gt",
                  ha="left", va="center", fontsize=5.5, fontweight="bold", color=U.INK)

    ax_e.set_yticks(ye)
    ax_e.set_yticklabels(nat_df["scheme_label"], fontsize=5.4)
    ax_e.set_xlim(0, 1.05)
    ax_e.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_e.set_xlabel("National 75-yr net CDR (Gt CO2)", fontsize=6.5)
    ax_e.set_title("National sensitivity envelope", pad=5, fontsize=7.1, fontweight="bold")
    U.add_panel_label(fig, ax_e, "e", dx_pt=-66, dy_pt=6, fontsize=8.4)

    U.export_and_audit(
        fig,
        pdf_name="FigS6_acid_carbonate_sensitivity.pdf",
        qa_stem="FigS6_acid_carbonate_sensitivity",
        run_alignment=False,
    )


if __name__ == "__main__":
    main()
