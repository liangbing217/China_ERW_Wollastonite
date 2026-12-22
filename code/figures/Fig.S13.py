"""Supplementary Fig. 13: Ideal bounding end-members (Pathway 1 vs Pathway 2 spatial potentials)
and single- vs multi-year unconstrained removal trajectories (2025-2100).

Explicit epistemic framing:
  All panels show ideal bounding end-members (pre-C4 alkalinity loss & pre-40.3 Mt reserve cap)
  for structural comparison with literature upper bounds.

Panels:
  a  Ideal Pathway 1 (alkalinity export) 75-yr net CDR intensity across China (national sum = 1.40 Gt CO2)
  b  Ideal Pathway 2 (carbonate endpoint) 75-yr net CDR intensity across China (national sum = 0.82 Gt CO2)
  c  Single-application cumulative net removal & <1 yr upfront carbon payback (2025-2100, P1 vs P2)
  d  Multi-year repeated-application unconstrained upper-bound trajectories (M_A, M_B, M_C; log scale)

Exports:
  - 论文图片/FigS13_ideal_pathways_multiyear.pdf
  - 绘图数据/Fig.S13.xlsx
  - qa/nc_revision_qa/FigS13_ideal_pathways_multiyear.{png,svg}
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


def main() -> None:
    U.apply_nc_style()

    p1_raw = pd.read_csv(_CP.OUTPUTS_DIR / "ideal_p1_grid_results.csv")
    # Pick minimum-cost positive-net size per viable grid (matches 1.40 Gt national P1 bound)
    p1_v = p1_raw[(p1_raw["viable"] == True) & (p1_raw["net_t_per_ha"] > 0)].copy()
    p1_opt = p1_v.sort_values("cost_usd_t_co2").groupby("grid_id", as_index=False).first()

    p2_opt = pd.read_csv(_CP.OUTPUTS_DIR / "ideal_p2_grid_results.csv")
    ann = pd.read_csv(_CP.OUTPUTS_DIR / "single_app_trajectories.csv")
    mul = pd.read_csv(_CP.OUTPUTS_DIR / "multiyear_upper_bounds.csv")

    p1_gt = float((p1_opt["net_t_per_ha"] * p1_opt["cropland_ha"]).sum() / 1e9)
    p2_gt = float((p2_opt["net_t_per_ha_central"] * p2_opt["cropland_ha"]).sum() / 1e9)

    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.S13.xlsx", engine="openpyxl") as xw:
        p1_opt[["grid_id", "lon", "lat", "province", "region", "cropland_ha", "p80_um",
                "dissolved_fraction", "net_t_per_ha", "cost_usd_t_co2"]].to_excel(
            xw, sheet_name="ideal_P1_grid", index=False
        )
        p2_opt[["grid_id", "lon", "lat", "province", "region", "cropland_ha", "p80_um_central",
                "dissolved_fraction_central", "net_t_per_ha_central", "cost_usd_t_co2_central"]].to_excel(
            xw, sheet_name="ideal_P2_grid", index=False
        )
        ann.to_excel(xw, sheet_name="single_app_trajectories", index=False)
        mul.to_excel(xw, sheet_name="multiyear_unconstrained", index=False)

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 144.0 * U.MM_TO_IN))

    # Top row: 2 China maps sharing a common scale (0-10 t CO2/ha) to visually show the P1->P2 gap
    cmap_cdr = LinearSegmentedColormap.from_list("nc_cdr", ["#f5f6f2", U.TEAL_PALE, U.TEAL_LIGHT, U.TEAL, U.NAVY])
    norm_cdr = Normalize(0.0, 9.5)

    ax_a = fig.add_axes([0.025, 0.545, 0.455, 0.410])
    CM.plot_china_nc_map(
        ax_a, p1_opt["lon"].to_numpy(), p1_opt["lat"].to_numpy(), p1_opt["net_t_per_ha"].to_numpy(),
        cmap=cmap_cdr, norm=norm_cdr,
        scs_rect=(0.825, 0.00, 0.175, 0.280), country_lw=0.48, prov_lw=0.22,
    )
    ax_a.set_title(f"Ideal Pathway 1 upper bound ({p1_gt:.2f} Gt CO2)", pad=4, fontsize=7.1, fontweight="bold")
    U.add_panel_label(fig, ax_a, "a", dx_pt=-28, dy_pt=5, fontsize=8.4)

    ax_b = fig.add_axes([0.520, 0.545, 0.455, 0.410])
    CM.plot_china_nc_map(
        ax_b, p2_opt["lon"].to_numpy(), p2_opt["lat"].to_numpy(), p2_opt["net_t_per_ha_central"].to_numpy(),
        cmap=cmap_cdr, norm=norm_cdr,
        scs_rect=(0.825, 0.00, 0.175, 0.280), country_lw=0.48, prov_lw=0.22,
    )
    ax_b.set_title(f"Ideal Pathway 2 carbonate bound ({p2_gt:.2f} Gt CO2)", pad=4, fontsize=7.1, fontweight="bold")
    U.add_panel_label(fig, ax_b, "b", dx_pt=-28, dy_pt=5, fontsize=8.4)

    cax = fig.add_axes([0.24, 0.515, 0.52, 0.012])
    cb = fig.colorbar(mpl.cm.ScalarMappable(cmap=cmap_cdr, norm=norm_cdr), cax=cax, orientation="horizontal")
    cb.set_ticks([0, 2, 4, 6, 8, 9.5])
    cb.ax.tick_params(labelsize=5.5, length=2.0, pad=1.2)
    cb.outline.set_linewidth(0.45)
    cb.set_label("75-yr ideal net CDR intensity (t CO2/ha at 20 t/ha; pre-C4 & pre-supply cap)", fontsize=5.8, labelpad=1.5)

    # ---- Panel c: Single-application cumulative removal & payback (2025-2100) ----
    ax_c = fig.add_axes([0.075, 0.095, 0.405, 0.320])
    ax_c.axhline(0.0, color=U.SLATE, ls=":", lw=0.75, zorder=1)
    c_specs = [
        ("pathway_1_alkalinity", "central_f0.045", "P1 Central (1.40 Gt)", U.BLUE, "-", 1.5),
        ("pathway_1_alkalinity", "conservative_f0.0075", "P1 Cons. p10 (1.35 Gt)", U.BLUE_LIGHT, "--", 1.2),
        ("pathway_2_carbonate", "central_f0.045", "P2 Central (0.82 Gt)", U.TEAL, "-", 1.5),
        ("pathway_2_carbonate", "conservative_f0.0075", "P2 Cons. p10 (0.79 Gt)", U.AMBER, "--", 1.2),
    ]
    for pw, sc, lbl, col, ls, lw in c_specs:
        d = ann[(ann["pathway"] == pw) & (ann["scenario"] == sc)].sort_values("year")
        ax_c.plot(d["year"], d["cumulative_net_gt_co2"], color=col, ls=ls, lw=lw, label=lbl, zorder=3)

    ax_c.text(2030, 0.14, "Net positive by Year 1\n(central rate)", fontsize=5.2, color=U.SLATE)
    ax_c.set_xlim(2025, 2101)
    ax_c.set_ylim(-0.12, 1.58)
    ax_c.set_xticks([2025, 2040, 2060, 2080, 2100])
    ax_c.set_xlabel("Calendar year (single 20 t/ha application)", fontsize=6.5)
    ax_c.set_ylabel("Cumulative net CDR (Gt CO2)", fontsize=6.5)
    ax_c.set_title("Single-application trajectories (ideal bounds)", pad=5, fontsize=7.0, fontweight="bold")
    ax_c.legend(frameon=False, loc="lower right", bbox_to_anchor=(0.99, 0.08),
                fontsize=5.1, handletextpad=0.25, labelspacing=0.18)
    U.add_panel_label(fig, ax_c, "c", dx_pt=-28, dy_pt=6, fontsize=8.4)

    # ---- Panel d: Multi-year unconstrained upper-bound trajectories (log scale) ----
    ax_d = fig.add_axes([0.568, 0.095, 0.412, 0.320])
    m_specs = [
        ("pathway_1_alkalinity", "M_B_cee_residue_150", "M_B Residue (P1: 87 Gt)", U.CORAL, "--", 1.15),
        ("pathway_2_carbonate", "M_B_cee_residue_150", "M_B Residue (P2: 51 Gt)", U.CORAL, "-", 1.45),
        ("pathway_1_alkalinity", "M_A_cum_cap_150", "M_A 150 t/ha (P1: 10.4 Gt)", U.AMBER, "--", 1.15),
        ("pathway_2_carbonate", "M_A_cum_cap_150", "M_A 150 t/ha (P2: 6.1 Gt)", U.AMBER, "-", 1.45),
        ("pathway_1_alkalinity", "M_C_hydro_paced_150", "M_C Hydro (P1: 2.1 Gt)", U.TEAL, "--", 1.15),
        ("pathway_2_carbonate", "M_C_hydro_paced_150", "M_C Hydro (P2: 1.2 Gt)", U.TEAL, "-", 1.45),
    ]
    for pw, rg, lbl, col, ls, lw in m_specs:
        d = mul[(mul["pathway"] == pw) & (mul["regime"] == rg) & (mul["cumulative_net_gt_co2"] > 0.01)].sort_values("year")
        ax_d.plot(d["year"], d["cumulative_net_gt_co2"], color=col, ls=ls, lw=lw, label=lbl, zorder=3)

    # Reference line: China's MNR 40.3 Mt reserve cap (~0.0096 Gt = 9.6 Mt CO2)
    ax_d.axhline(0.0096, color=U.PLUM, ls=":", lw=1.1, zorder=4)
    ax_d.text(2027, 0.012, "75-yr Strict P2 reserve batch (9.6 Mt)", ha="left", va="bottom",
              fontsize=5.0, color=U.PLUM, fontweight="bold")

    ax_d.set_yscale("log")
    ax_d.set_xlim(2025, 2101)
    ax_d.set_ylim(0.006, 160)
    ax_d.set_xticks([2025, 2040, 2060, 2080, 2100])
    ax_d.set_yticks([0.01, 0.1, 1.0, 10.0, 100.0])
    ax_d.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    ax_d.set_xlabel("Calendar year (unconstrained supply)", fontsize=6.5)
    ax_d.set_ylabel("Cumulative net CDR (Gt CO2, log)", fontsize=6.5)
    ax_d.set_title("Multi-year upper bounds vs MNR reserve cap", pad=5, fontsize=7.0, fontweight="bold")
    ax_d.legend(frameon=False, loc="lower right", bbox_to_anchor=(0.99, 0.07),
                fontsize=5.0, handletextpad=0.25, labelspacing=0.14)
    U.add_panel_label(fig, ax_d, "d", dx_pt=-28, dy_pt=6, fontsize=8.4)

    U.export_and_audit(
        fig,
        pdf_name="FigS13_ideal_pathways_multiyear.pdf",
        qa_stem="FigS13_ideal_pathways_multiyear",
        run_alignment=False,
    )


if __name__ == "__main__":
    main()
