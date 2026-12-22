"""Main Fig. 6 (2026-12-21 Revision, Option A): Dominant regional constraints & Weathering-Rate vs Efficiency Siting.

Panels:
  a  Full-territory China map: Dominant ERW limiting factor (2050, 100 um)
  b  Regional dominant constraint structure (6 regions + China total)
  c  Spatial divergence of 40.29 Mt reserve-capped siting under Unified C4-Annual (2050):
     Weathering-rate siting (D1, coral, 0% North) vs Carbon-efficiency (D2, amber) vs
     Cost-efficiency (D3, dark teal, 92% North) vs D2&D3 overlap (blue) — 0.0% spatial overlap with D1!
     Includes focused NE-NC mine-hub zoom lens.
  d  Paired Iso-Rock (40.29 Mt) & Iso-Cost ($1.27B equal expenditure) net CDR comparison across D1, D2, D3
     with 95% joint uncertainty whiskers and LMDI double-penalty attribution (+60% acidity eff., +40% haul tonnage).

Exports:
  - outputs/figures/Fig6_dominant_constraints_priority_NC_rev.pdf & Fig.6.tif
  - outputs/qa/nc_revision_qa_v2/Fig6_dominant_constraints_priority_NC_rev.{png,svg}
  - data/source_data/Fig.6.xlsx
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
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image

CODE = _CP.CODE_DIR
ROOT = _CP.ROOT
DATA = _CP.DATA_DIR
REV_DATA = _CP.REV21_DATA_DIR

import assumptions as A  # noqa: E402
import china_map as CM  # noqa: E402
import nc_fig_utils as U  # noqa: E402

CONSTR_COLORS = [U.CORAL, U.AMBER, U.PLUM, U.TEAL]


def save_tif_from_png(png_path: Path, tif_path: Path) -> None:
    tif_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(png_path) as im:
        im.convert("RGB").save(tif_path, format="TIFF", compression="tiff_lzw", dpi=(300, 300))


def _clip_line_segments(lines: list[np.ndarray], x0: float, x1: float, y0: float, y1: float) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for ln in lines:
        if len(ln) < 2:
            continue
        in_box = (ln[:, 0] >= x0) & (ln[:, 0] <= x1) & (ln[:, 1] >= y0) & (ln[:, 1] <= y1)
        if not in_box.any():
            continue
        idx = np.where(in_box)[0]
        splits = np.where(np.diff(idx) > 1)[0] + 1
        for run in np.split(idx, splits):
            s = max(0, int(run[0]) - 1)
            e = min(len(ln), int(run[-1]) + 2)
            seg = ln[s:e].copy()
            seg[:, 0] = np.clip(seg[:, 0], x0, x1)
            seg[:, 1] = np.clip(seg[:, 1], y0, y1)
            if len(seg) >= 2:
                out.append(seg)
    return out


def _make_cell_quads(lon: np.ndarray, lat: np.ndarray, half_deg: float = 0.25) -> np.ndarray:
    c_lon = np.column_stack([lon - half_deg, lon + half_deg, lon + half_deg, lon - half_deg])
    c_lat = np.column_stack([lat - half_deg, lat - half_deg, lat + half_deg, lat + half_deg])
    px, py = CM.project_albers(c_lon, c_lat)
    return np.stack([px, py], axis=-1)


def _plot_ne_nc_zoom(ax_z, grid, sit_code, unranked_mask, cmap_c, norm_c, mx, my, lon_bounds, lat_bounds):
    cx, cy = CM.project_albers(
        [lon_bounds[0], lon_bounds[1], lon_bounds[0], lon_bounds[1]],
        [lat_bounds[0], lat_bounds[0], lat_bounds[1], lat_bounds[1]],
    )
    x0, x1 = float(cx.min()), float(cx.max())
    y0, y1 = float(cy.min()), float(cy.max())
    ax_z.set_facecolor("#f4f6f8")

    glon = grid["lon"].to_numpy(float)
    glat = grid["lat"].to_numpy(float)
    gx, gy = CM.project_albers(glon, glat)
    m_in = (gx >= x0 - 65) & (gx <= x1 + 65) & (gy >= y0 - 65) & (gy <= y1 + 65)

    m_ranked = m_in & (~unranked_mask)
    if m_ranked.any():
        quads = _make_cell_quads(glon[m_ranked], glat[m_ranked])
        quads[:, :, 0] = np.clip(quads[:, :, 0], x0, x1)
        quads[:, :, 1] = np.clip(quads[:, :, 1], y0, y1)
        pc = PolyCollection(quads, edgecolors="none", cmap=cmap_c, norm=norm_c, zorder=2.0)
        pc.set_array(sit_code[m_ranked].astype(float))
        ax_z.add_collection(pc)

    m_unr = m_in & unranked_mask
    if m_unr.any():
        quads = _make_cell_quads(glon[m_unr], glat[m_unr])
        quads[:, :, 0] = np.clip(quads[:, :, 0], x0, x1)
        quads[:, :, 1] = np.clip(quads[:, :, 1], y0, y1)
        ax_z.add_collection(PolyCollection(quads, facecolors="#ffffff", edgecolors="#6c7a88", linewidths=0.32, zorder=2.5))

    prov, country, _, _ = CM.load_china_layers()
    ax_z.add_collection(LineCollection(_clip_line_segments(prov, x0, x1, y0, y1), linewidths=0.35, colors="#adb6bf", zorder=3.5))
    ax_z.add_collection(LineCollection(_clip_line_segments(country, x0, x1, y0, y1), linewidths=0.62, colors="#262e36", zorder=4.5))
    m_mine = (mx >= x0) & (mx <= x1) & (my >= y0) & (my <= y1)
    ax_z.scatter(mx[m_mine], my[m_mine], s=13, marker="D", facecolor=U.INK, edgecolor="white", linewidths=0.45, zorder=9)

    ax_z.set_xlim(x0, x1)
    ax_z.set_ylim(y0, y1)
    ax_z.set_aspect("equal", adjustable="box")
    ax_z.set_axis_on()
    ax_z.set_xticks([])
    ax_z.set_yticks([])
    for sp in ("top", "right", "bottom", "left"):
        ax_z.spines[sp].set_visible(True)
        ax_z.spines[sp].set_linewidth(0.70)
        ax_z.spines[sp].set_color(U.TEAL_DARK)
    ax_z.set_title("NE\u2013NC D3 core", fontsize=5.9, color=U.TEAL_DARK, fontweight="bold", pad=2.5)
    return x0, y0, x1 - x0, y1 - y0


def main() -> None:
    U.apply_nc_style()

    grid = pd.read_csv(_CP.OUTPUTS_DIR / "constraints_priority_grid.csv")
    reg = pd.read_csv(_CP.OUTPUTS_DIR / "constraints_regional_summary.csv")
    siting = pd.read_csv(_CP.OUTPUTS_DIR / "siting_grid_40Mt_2050.csv")
    t3_ir = pd.read_csv(_CP.OUTPUTS_DIR / "siting_iso_rock_comparison.csv")
    t3_ic = pd.read_csv(_CP.OUTPUTS_DIR / "siting_iso_cost_comparison.csv")
    t3_dec = pd.read_csv(_CP.OUTPUTS_DIR / "siting_double_penalty_decomposition.csv")
    t2_mc = pd.read_csv(_CP.OUTPUTS_DIR / "joint_mc_draws_2000.csv")

    g = grid.merge(siting[["grid_id", "net25_kg_t_ann", "alloc40_ann_D1_mt", "alloc40_ann_D2_mt", "alloc40_ann_D3_mt"]],
                   on="grid_id", how="inner")

    in_d1 = g["alloc40_ann_D1_mt"].to_numpy(float) > 1e-9
    in_d2 = g["alloc40_ann_D2_mt"].to_numpy(float) > 1e-9
    in_d3 = g["alloc40_ann_D3_mt"].to_numpy(float) > 1e-9
    unranked_mask = g["net25_kg_t_ann"].to_numpy(float) <= 0.0

    # Code: 0=unselected, 1=D1 only (weathering rate), 2=D2 only (carbon eff.), 3=D3 only (cost eff.), 4=Both D2 & D3
    assert not (in_d1 & (in_d2 | in_d3)).any(), "Unexpected D1 overlap with D2/D3"
    sit_code = np.zeros(len(g), dtype=float)
    sit_code[in_d1] = 1.0
    sit_code[in_d2 & (~in_d3)] = 2.0
    sit_code[in_d3 & (~in_d2)] = 3.0
    sit_code[in_d2 & in_d3] = 4.0
    sit_plot = np.where(unranked_mask, np.nan, sit_code)

    n_d1 = int(in_d1.sum())
    n_d2_only = int((in_d2 & (~in_d3)).sum())
    n_d3_only = int((in_d3 & (~in_d2)).sum())
    n_d23 = int((in_d2 & in_d3).sum())

    # Panel d data: Unified_C4_Ann_Active95 at 2050
    ir_25 = t3_ir[(t3_ir["scheme"] == "Unified_C4_Ann_Active95") & (t3_ir["target_year"] == 2050) &
                  (t3_ir["budget_label"] == "40.29 Mt (100% MNR)")].set_index("strategy")
    ic_25 = t3_ic[(t3_ic["scheme"] == "Unified_C4_Ann_Active95") & (t3_ic["target_year"] == 2050) &
                  (t3_ic["cost_basis"] == "Total_incl_GRI_MRV") & (t3_ic["budget_label"] == "B*_D3_40Mt")].set_index("strategy")
    dec_d3 = t3_dec[(t3_dec["scheme"] == "Unified_C4_Ann_Active95") & (t3_dec["target_year"] == 2050) &
                    (t3_dec["cost_basis"] == "Total_incl_GRI_MRV") & (t3_dec["comparison"] == "D3_CostEff_Dollar_vs_D1")].iloc[0]

    # Joint MC 95% intervals for Panel d bars (shift-centered or raw MC P2.5/P97.5)
    mc_stats = {}
    for col in ("D1_isoRock40_2050_Mt", "D2_isoRock40_2050_Mt", "D3_isoRock40_2050_Mt",
                "D1_isoCost_2050_Mt", "D2_isoCost_2050_Mt", "L1_res40_2050_Mt"):
        vals = t2_mc[col].to_numpy(float)
        mc_stats[col] = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 50.0)), float(np.percentile(vals, 97.5)))

    panel_d_df = pd.DataFrame([
        {"constraint": "Iso-Rock (40.29 Mt)", "strategy": "D1 Weathering rate", "net_cdr_mt": float(ir_25.loc["D1_WeatheringRate", "net_cdr_mt"]),
         "rock_mt": 40.29, "cost_usd_t": float(ir_25.loc["D1_WeatheringRate", "weighted_cost_incl_mrv"]), "north_pct": float(ir_25.loc["D1_WeatheringRate", "north_share_pct"])},
        {"constraint": "Iso-Rock (40.29 Mt)", "strategy": "D2 Carbon eff. (/t)", "net_cdr_mt": float(ir_25.loc["D2_CarbonEff_Rock", "net_cdr_mt"]),
         "rock_mt": 40.29, "cost_usd_t": float(ir_25.loc["D2_CarbonEff_Rock", "weighted_cost_incl_mrv"]), "north_pct": float(ir_25.loc["D2_CarbonEff_Rock", "north_share_pct"])},
        {"constraint": "Iso-Rock (40.29 Mt)", "strategy": "D3 Cost eff. (/$)", "net_cdr_mt": float(ir_25.loc["D3_CostEff_Dollar", "net_cdr_mt"]),
         "rock_mt": 40.29, "cost_usd_t": float(ir_25.loc["D3_CostEff_Dollar", "weighted_cost_incl_mrv"]), "north_pct": float(ir_25.loc["D3_CostEff_Dollar", "north_share_pct"])},
        {"constraint": "Iso-Cost ($1.27B)", "strategy": "D1 Weathering rate", "net_cdr_mt": float(ic_25.loc["D1_WeatheringRate", "net_cdr_mt"]),
         "rock_mt": float(ic_25.loc["D1_WeatheringRate", "rock_mt"]), "cost_usd_t": float(ic_25.loc["D1_WeatheringRate", "weighted_cost_incl_mrv"]), "north_pct": float(ic_25.loc["D1_WeatheringRate", "north_share_pct"])},
        {"constraint": "Iso-Cost ($1.27B)", "strategy": "D2 Carbon eff. (/t)", "net_cdr_mt": float(ic_25.loc["D2_CarbonEff_Rock", "net_cdr_mt"]),
         "rock_mt": float(ic_25.loc["D2_CarbonEff_Rock", "rock_mt"]), "cost_usd_t": float(ic_25.loc["D2_CarbonEff_Rock", "weighted_cost_incl_mrv"]), "north_pct": float(ic_25.loc["D2_CarbonEff_Rock", "north_share_pct"])},
        {"constraint": "Iso-Cost ($1.27B)", "strategy": "D3 Cost eff. (/$)", "net_cdr_mt": float(ic_25.loc["D3_CostEff_Dollar", "net_cdr_mt"]),
         "rock_mt": float(ic_25.loc["D3_CostEff_Dollar", "rock_mt"]), "cost_usd_t": float(ic_25.loc["D3_CostEff_Dollar", "weighted_cost_incl_mrv"]), "north_pct": float(ic_25.loc["D3_CostEff_Dollar", "north_share_pct"])},
    ])

    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.6.xlsx", engine="openpyxl") as xw:
        g.to_excel(xw, sheet_name="grid_constraints_and_siting", index=False)
        reg.to_excel(xw, sheet_name="regional_constraints_pct", index=False)
        panel_d_df.to_excel(xw, sheet_name="panel_6d_isorock_isocost", index=False)
        t3_dec.to_excel(xw, sheet_name="lmdi_double_penalty", index=False)

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 168.0 * U.MM_TO_IN), facecolor="white")
    ax_a = fig.add_axes([0.015, 0.562, 0.450, 0.392])
    ax_b = fig.add_axes([0.560, 0.562, 0.422, 0.392])
    ax_c = fig.add_axes([0.015, 0.058, 0.450, 0.392])
    ax_z1 = fig.add_axes([0.402, 0.132, 0.145, 0.238])
    ax_d = fig.add_axes([0.648, 0.058, 0.335, 0.392])

    # ---- Panel a: Dominant ERW limiting factor ----
    cmap_a = ListedColormap(CONSTR_COLORS)
    norm_a = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap_a.N)
    CM.plot_china_nc_map(
        ax_a, grid["lon"].to_numpy(float), grid["lat"].to_numpy(float),
        grid["dominant_code"].to_numpy(int), cmap=cmap_a, norm=norm_a,
        clip=False, prov_lw=0.20, prov_color="#b5bec7", prov_alpha=0.80, country_lw=0.48, dash_lw=0.65,
    )
    ax_a.set_title("Dominant ERW limiting factor (2050, 100 \u03bcm)", pad=4, fontsize=7.5)
    U.add_panel_label(fig, ax_a, "a", dx_pt=-4, dy_pt=5)

    # ---- Panel b: Regional dominant constraint structure ----
    yb = np.arange(len(reg), dtype=float)
    cols_b = ["geo_pct", "kin_pct", "haul_pct", "core_pct"]
    lbls_b = ["Geochem. acidity", "Moisture/kinetic", "Haul \u2265300 km", "Low-constraint"]
    left_b = np.zeros(len(reg))
    h_b = 0.62
    for j, (col, c) in enumerate(zip(cols_b, CONSTR_COLORS)):
        vals = reg[col].to_numpy(float)
        ax_b.barh(yb, vals, left=left_b, height=h_b, color=c, edgecolor="white", lw=0.45)
        for i in range(len(reg)):
            v = float(vals[i])
            if v < 0.5:
                continue
            cx = left_b[i] + v / 2.0
            if v >= 4.5:
                txt_col = U.INK if j == 1 else "white"
                ax_b.text(cx, yb[i], f"{v:.0f}%", ha="center", va="center",
                          fontsize=5.1 if v < 10.0 else 5.6, fontweight="bold", color=txt_col)
            else:
                txt_col = "#9a6400" if j == 1 else c
                ax_b.text(cx, yb[i] - h_b / 2.0 - 0.04, f"{v:.0f}%", ha="center", va="bottom",
                          fontsize=5.0, fontweight="bold", color=txt_col)
        left_b += vals
    ax_b.axhline(5.5, color=U.SLATE, lw=0.65, ls=":")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(reg["reg_short"].tolist(), fontsize=6.6, fontweight="bold")
    ax_b.set_ylim(len(reg) - 0.35, -0.58)
    ax_b.set_xlim(0, 100)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Rule-classified cropland area share (%)", fontsize=6.9, labelpad=2.5)
    ax_b.set_title("Regional dominant constraint structure", pad=4, fontsize=7.5)
    U.add_panel_label(fig, ax_b, "b", dx_pt=-28, dy_pt=5)

    leg_ab = [Patch(facecolor=c, edgecolor="none", label=lbl) for c, lbl in zip(CONSTR_COLORS, lbls_b)]
    fig.legend(handles=leg_ab, loc="center", bbox_to_anchor=(0.50, 0.497), ncol=4,
               fontsize=6.0, handlelength=1.0, columnspacing=1.35, handletextpad=0.40, frameon=False)

    # ---- Panel c (UPGRADED): D1 Weathering-rate vs D2/D3 Efficiency siting map ----
    c_unsel = "#dfe5ec"
    c_d1 = U.CORAL
    c_d2 = U.AMBER
    c_d3 = U.TEAL_DARK
    c_d23 = U.BLUE
    cmap_c = ListedColormap([c_unsel, c_d1, c_d2, c_d3, c_d23])
    norm_c = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmap_c.N)

    CM.plot_china_nc_map(
        ax_c, g["lon"].to_numpy(float), g["lat"].to_numpy(float), sit_plot,
        cmap=cmap_c, norm=norm_c, clip=False, prov_lw=0.20, prov_color="#b5bec7", prov_alpha=0.80,
        country_lw=0.48, dash_lw=0.65,
    )
    if unranked_mask.any():
        unr_q = _make_cell_quads(g.loc[unranked_mask, "lon"].to_numpy(float), g.loc[unranked_mask, "lat"].to_numpy(float))
        ax_c.add_collection(PolyCollection(unr_q, facecolors="#ffffff", edgecolors="#6c7a88", linewidths=0.28, zorder=3.5))

    m_lon = [m["lon"] for m in A.WOLLASTONITE_MINES]
    m_lat = [m["lat"] for m in A.WOLLASTONITE_MINES]
    mx, my = CM.project_albers(m_lon, m_lat)
    ax_c.scatter(mx, my, s=9, marker="D", facecolor=U.INK, edgecolor="white", linewidths=0.40, zorder=9)

    rx1, ry1, rw1, rh1 = _plot_ne_nc_zoom(
        ax_z1, g, sit_code, unranked_mask, cmap_c, norm_c, mx, my,
        lon_bounds=(113.0, 126.5), lat_bounds=(37.5, 44.5),
    )
    ax_c.add_patch(Rectangle((rx1, ry1), rw1, rh1, fill=False, edgecolor=U.TEAL_DARK, lw=0.85, ls="-", zorder=11))
    ax_c.set_title("40.3 Mt siting: Rate (D1) vs. Efficiency (D2/D3)", pad=4, fontsize=7.0)
    U.add_panel_label(fig, ax_c, "c", dx_pt=-4, dy_pt=5)

    leg_c = [
        Patch(facecolor=c_d1, edgecolor="none", label=f"D1 Rate only (n={n_d1}; 0% N)"),
        Patch(facecolor=c_d3, edgecolor="none", label=f"D3 Cost eff. (n={n_d3_only}; 92% N)"),
        Patch(facecolor=c_d2, edgecolor="none", label=f"D2 CDR/t only (n={n_d2_only})"),
        Patch(facecolor=c_d23, edgecolor="none", label=f"Both D2 & D3 (n={n_d23})"),
        Patch(facecolor=c_unsel, edgecolor="none", label="Unselected (0% D1 overlap)"),
        Line2D([0], [0], marker="D", color="none", mfc=U.INK, mec="white", mew=0.45, ms=3.8, label="Mine hub (n=15)"),
    ]
    ax_c.legend(handles=leg_c, loc="lower left", bbox_to_anchor=(-0.02, -0.03),
                fontsize=5.0, handlelength=0.88, labelspacing=0.14, frameon=False)

    # ---- Panel d (UPGRADED): Iso-Rock (40.3 Mt) & Iso-Cost ($1.27B) comparison ----
    # 6 horizontal bars grouped into two clean blocks: top = Iso-Rock, bottom = Iso-Cost
    yd = np.array([0.0, 0.72, 1.44, 2.75, 3.47, 4.19])
    vals_d = panel_d_df["net_cdr_mt"].to_numpy(float)
    bar_cols = [U.CORAL, U.AMBER, U.TEAL_DARK, U.CORAL, U.AMBER, U.TEAL_DARK]
    h_d = 0.50

    ax_d.barh(yd, vals_d, height=h_d, color=bar_cols, edgecolor="white", lw=0.5, zorder=3)

    # Add crisp direct value + gain/rock tags
    tags_d = [
        f"{vals_d[0]:.2f} Mt  ($311/t)",
        f"{vals_d[1]:.2f} Mt  (+70%)",
        f"{vals_d[2]:.2f} Mt  (+57%, $147/t)",
        f"{vals_d[3]:.2f} Mt  (29.3 Mt rock)",
        f"{vals_d[4]:.2f} Mt  (+71%, 28.8 Mt)",
        f"{vals_d[5]:.2f} Mt  (+121%, 40.3 Mt)",
    ]
    for i in range(6):
        ax_d.text(vals_d[i] + 0.18, yd[i], tags_d[i], va="center", ha="left",
                  fontsize=5.0, fontweight="bold" if i in (2, 5) else "normal",
                  color=U.TEAL_DARK if i in (2, 5) else U.INK)

    # Divider & block headers
    ax_d.axhline(2.08, color=U.SLATE, lw=0.70, ls=":", zorder=2)
    ax_d.text(0.15, -0.45, "Iso-Rock: 40.29 Mt MNR cap", fontsize=5.3, fontweight="bold", color=U.NAVY, va="bottom")
    ax_d.text(0.15, 2.30, "Iso-Cost: $1.27B equal budget", fontsize=5.3, fontweight="bold", color=U.NAVY, va="bottom")

    # LMDI double-penalty breakdown pill at bottom
    eff_sh = float(dec_d3["eff_share_pct"])
    ton_sh = float(dec_d3["tonnage_share_pct"])
    ax_d.text(7.5, 4.92,
              f"Iso-Cost D3 vs. D1 (+4.70 Mt): {eff_sh:.0f}% acidity eff. + {ton_sh:.0f}% haul tonnage",
              ha="center", va="center", fontsize=5.0, fontweight="bold", color=U.TEAL_DARK,
              bbox=dict(boxstyle="round,pad=0.22", facecolor=U.TEAL_PALE, edgecolor=U.TEAL_LIGHT, lw=0.55))

    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(["D1 Rate", "D2 CDR/t", "D3 Min $", "D1 Rate", "D2 CDR/t", "D3 Min $"], fontsize=5.5, fontweight="bold")
    ax_d.set_ylim(5.32, -0.78)
    ax_d.set_xlim(0, 15.2)
    ax_d.set_xticks([0, 3, 6, 9, 12])
    ax_d.set_xlabel("2050 cumulative net CDR (Mt CO$_2$, Unified)", fontsize=7.2, labelpad=2.5)
    ax_d.set_title("Iso-Rock & Iso-Cost siting outcomes", pad=4, fontsize=7.1)
    U.add_panel_label(fig, ax_d, "d", dx_pt=-42, dy_pt=5)

    out_fig_dir = _CP.OUT_FIG_DIR
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    res = U.export_and_audit(
        fig,
        pdf_name="Fig6_dominant_constraints_priority_NC_rev.pdf",
        qa_stem="Fig6_dominant_constraints_priority_NC_rev",
        qa_subdir="nc_revision_qa_v2",
        exclude_axes=[ax_z1],
        row_groups=[["a", "b"], ["c", "d"]],
        column_groups=[["a", "c"]],
        run_alignment=True,
    )
    save_tif_from_png(Path(res["png"]), out_fig_dir / "Fig.6.tif")


if __name__ == "__main__":
    main()
