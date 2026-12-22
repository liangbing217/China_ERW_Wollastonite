"""Supplementary Fig. 10: Full 20-size grain-size sweep across spreading modes (S1-S4), rate tiers,
and 0-200 yr kinetic weathering convergence.

Panels:
  a  20-size sweep (2-2,000 um): weighted net CDR cost across spreading scenarios S1-S4 (50-150 um plateau)
  b  20-size sweep: national net CDR potential & mean dissolved fraction (Central vs Conservative p10)
  c  0-200 yr dissolution trajectories for 100 um wollastonite (pH 7, 20 deg C) across 6 rate multipliers
  d  3-order-of-magnitude kinetic sensitivity (0.0005x to 10x lab rate) of national potential & cost

Exports:
  - 论文图片/FigS10_grainsize_kinetic_sweeps.pdf
  - 绘图数据/Fig.S10.xlsx
  - qa/nc_revision_qa/FigS10_grainsize_kinetic_sweeps.{png,svg}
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

HERE = Path(__file__).resolve().parent
ROOT = _CP.ROOT
D1128 = _CP.AUDIT_DATA_DIR
OUT_DATA = _CP.OUTPUTS_DIR
sys.path.insert(0, str(HERE))

import nc_fig_utils as U  # noqa: E402


def main() -> None:
    U.apply_nc_style()

    sw = pd.read_csv(_CP.OUTPUTS_DIR / "cost_decoupling_sweep.csv")
    s20 = pd.read_csv(_CP.OUTPUTS_DIR / "size_sweep_20.csv")
    kc = pd.read_csv(_CP.OUTPUTS_DIR / "kinetic_200yr_curves.csv")
    ks = pd.read_csv(_CP.INPUTS_DIR / "kinetic_sensitivity.csv")

    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.S10.xlsx", engine="openpyxl") as xw:
        sw.to_excel(xw, sheet_name="spreading_mode_sweep_S1_S4", index=False)
        s20.to_excel(xw, sheet_name="size_sweep_20", index=False)
        kc.to_excel(xw, sheet_name="kinetic_curves_0_200yr", index=False)
        ks.to_excel(xw, sheet_name="kinetic_multiplier_sweep", index=False)

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 138.0 * U.MM_TO_IN))
    ax_a = fig.add_axes([0.080, 0.575, 0.390, 0.355])
    ax_b = fig.add_axes([0.575, 0.575, 0.345, 0.355])
    ax_c = fig.add_axes([0.080, 0.110, 0.390, 0.340])
    ax_d = fig.add_axes([0.575, 0.110, 0.345, 0.340])

    # ---- Panel a: Spreading-mode cost decoupling across 20 particle sizes ----
    ax_a.axvspan(50, 150, facecolor=U.TEAL_PALE, edgecolor="none", lw=0, alpha=0.80, zorder=0)
    sw_p2 = sw[(sw["pathway"] == "Pathway_2") & (sw["rate_tier"] == "central")]
    sc_specs = [
        ("S1_original_100", "S1 Original (<100 wet)", U.CORAL, "-", 1.5),
        ("S2_uniform_dry", "S2 Uniform dry", U.TEAL, "-", 1.3),
        ("S3_uniform_wet", "S3 Uniform wet", U.BLUE, "--", 1.15),
        ("S4_thresh_50", "S4 Wet <50 \u03bcm", U.AMBER, "-.", 1.1),
        ("S4_thresh_75", "S4 Wet <75 \u03bcm", U.PLUM, ":", 1.15),
        ("S4_thresh_150", "S4 Wet <150 \u03bcm", U.SLATE, "--", 0.95),
    ]
    for code, lbl, col, ls, lw in sc_specs:
        d = sw_p2[sw_p2["app_scenario"] == code].sort_values("p80_um")
        ax_a.plot(d["p80_um"], d["weighted_cost_usd_t_co2"], color=col, ls=ls, lw=lw, label=lbl, zorder=3)

    ax_a.set_xscale("log")
    ax_a.set_xlim(1.8, 2200)
    ax_a.set_ylim(85, 255)
    ax_a.set_xticks([2, 10, 50, 150, 500, 2000])
    ax_a.set_xticklabels(["2", "10", "50", "150", "500", "2000"])
    ax_a.text(88, 92, "50\u2013150 \u03bcm\nplateau", ha="center", va="bottom",
              fontsize=5.3, color=U.TEAL_DARK, fontweight="bold")
    ax_a.set_xlabel("Particle size P80 (\u03bcm, log scale)", fontsize=6.6)
    ax_a.set_ylabel("Weighted net CDR cost (USD/t CO2)", fontsize=6.6)
    ax_a.set_title("Cost decoupling across spreading modes (S1\u2013S4)", pad=5, fontsize=7.1, fontweight="bold")
    ax_a.legend(frameon=False, loc="upper left", ncol=2, fontsize=5.05, columnspacing=0.5, handletextpad=0.25)
    U.add_panel_label(fig, ax_a, "a", dx_pt=-28, dy_pt=6, fontsize=8.4)

    # ---- Panel b: 20-size sweep potential & dissolved fraction (Central vs Conservative p10) ----
    ax_b.axvspan(50, 150, facecolor=U.TEAL_PALE, edgecolor="none", lw=0, alpha=0.75, zorder=0)
    s_cen = s20[(s20["pathway"] == "Pathway_2") & (s20["rate_tier"] == "central")].sort_values("p80_um")
    s_con = s20[(s20["pathway"] == "Pathway_2") & (s20["rate_tier"] == "conservative")].sort_values("p80_um")

    ax_b.plot(s_cen["p80_um"], s_cen["national_net_gt_co2_pos"], "o-", color=U.TEAL, lw=1.4, ms=3.0,
              label="Net CDR (central)", zorder=4)
    ax_b.plot(s_con["p80_um"], s_con["national_net_gt_co2_pos"], "s--", color=U.BLUE, lw=1.2, ms=2.8,
              label="Net CDR (p10 cons.)", zorder=4)
    ax_b.set_xscale("log")
    ax_b.set_xlim(1.8, 2200)
    ax_b.set_ylim(0.25, 0.96)
    ax_b.set_xticks([2, 10, 50, 150, 500, 2000])
    ax_b.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_b.set_xlabel("Particle size P80 (\u03bcm, log scale)", fontsize=6.6)
    ax_b.set_ylabel("National 75-yr P2 CDR (Gt CO2)", fontsize=6.6, color=U.TEAL_DARK)
    ax_b.tick_params(axis="y", labelcolor=U.TEAL_DARK)

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(True)
    ax_b2.spines["right"].set_color(U.AMBER)
    ax_b2.plot(s_cen["p80_um"], s_cen["mean_dissolved"] * 100.0, ":", color=U.AMBER, lw=1.3,
               label="Dissolved % (central)", zorder=3)
    ax_b2.plot(s_con["p80_um"], s_con["mean_dissolved"] * 100.0, "-.", color=U.CORAL, lw=1.1,
               label="Dissolved % (p10)", zorder=3)
    ax_b2.set_ylim(25, 112)
    ax_b2.set_yticks([30, 50, 70, 90, 100])
    ax_b2.set_ylabel("Mean 75-yr dissolution (%)", fontsize=6.4, color=U.AMBER)
    ax_b2.tick_params(axis="y", labelsize=5.9, colors=U.AMBER)

    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, frameon=False, loc="lower left", fontsize=5.0,
                handletextpad=0.25, labelspacing=0.16)
    ax_b.set_title("Potential & dissolution across 20 grain sizes", pad=5, fontsize=7.1, fontweight="bold")
    U.add_panel_label(fig, ax_b, "b", dx_pt=-28, dy_pt=6, fontsize=8.4)

    # ---- Panel c: 0-200 yr weathering curves across 6 kinetic rate multipliers ----
    kc_specs = [
        (1.0000, "1.0\u00d7 (Lab)", U.MUTED, ":"),
        (0.1286, "0.129\u00d7 (Meta-p75)", U.BLUE, "--"),
        (0.0805, "0.081\u00d7 (Central)", U.TEAL, "-"),
        (0.0234, "0.023\u00d7 (Meta-p10)", U.AMBER, "-"),
        (0.0010, "0.001\u00d7 (Extreme slow)", U.CORAL, "-."),
        (0.0005, "0.0005\u00d7 (Ultra-slow)", U.PLUM, ":"),
    ]
    ax_c.axvline(75, color=U.SLATE, ls="--", lw=0.75, zorder=1)
    for mult, lbl, col, ls in kc_specs:
        d = kc[np.isclose(kc["rate_multiplier"], mult)].sort_values("year")
        lw = 1.6 if np.isclose(mult, 0.0805) else 1.15
        ax_c.plot(d["year"], d["dissolved_pct"], color=col, ls=ls, lw=lw, label=lbl, zorder=3)
    ax_c.text(78, 8, "2100\n(75 yr)", fontsize=5.3, color=U.SLATE, fontweight="bold")
    ax_c.set_xlim(0, 200)
    ax_c.set_ylim(-2, 106)
    ax_c.set_xlabel("Time after application (yr)", fontsize=6.6)
    ax_c.set_ylabel("Dissolved fraction (100 \u03bcm, %)", fontsize=6.6)
    ax_c.set_title("0\u2013200 yr weathering convergence (pH 7, 20 \u00b0C)", pad=5, fontsize=7.1, fontweight="bold")
    ax_c.legend(frameon=False, loc="lower right", fontsize=5.1, handletextpad=0.25, labelspacing=0.16)
    U.add_panel_label(fig, ax_c, "c", dx_pt=-28, dy_pt=6, fontsize=8.4)

    # ---- Panel d: National potential & cost across 3+ orders of kinetic multiplier ----
    ax_d.axvspan(0.0234, 0.1286, facecolor=U.TEAL_PALE, edgecolor="none", lw=0, alpha=0.80, zorder=0)
    ax_d.axvline(0.0805, color=U.TEAL, ls="--", lw=0.85, zorder=1)
    ax_d.plot(ks["rate_multiplier"], ks["potential_gt_co2"], "o-", color=U.TEAL, lw=1.4, ms=3.5,
              label="Ideal P1 potential (Gt)", zorder=4)
    ax_d.set_xscale("log")
    ax_d.set_xlim(4e-4, 14)
    ax_d.set_xticks([0.001, 0.01, 0.1, 1.0, 10.0])
    ax_d.set_xticklabels(["0.001", "0.01", "0.1", "1", "10"])
    ax_d.set_ylim(0.75, 1.55)
    ax_d.set_xlabel("Field kinetic multiplier f_meta (log scale)", fontsize=6.6)
    ax_d.set_ylabel("National 75-yr P1 potential (Gt CO2)", fontsize=6.5, color=U.TEAL_DARK)
    ax_d.tick_params(axis="y", labelcolor=U.TEAL_DARK)

    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(True)
    ax_d2.spines["right"].set_color(U.CORAL)
    ax_d2.plot(ks["rate_multiplier"], ks["weighted_cost_usd_t_co2"], "s--", color=U.CORAL, lw=1.25, ms=3.2,
               label="Weighted cost (USD/t)", zorder=4)
    ax_d2.set_ylim(45, 155)
    ax_d2.set_ylabel("Weighted net cost (USD/t CO2)", fontsize=6.4, color=U.CORAL)
    ax_d2.tick_params(axis="y", labelsize=5.9, colors=U.CORAL)

    ax_d.text(0.20, 0.79, "P10\u2013P75\n(0.023\u20130.13)", fontsize=5.2, color=U.TEAL_DARK, fontweight="bold")
    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, frameon=False, loc="center right", fontsize=5.15,
                handletextpad=0.25, labelspacing=0.18)
    ax_d.set_title("Kinetic rate multiplier sensitivity (75 yr)", pad=5, fontsize=7.1, fontweight="bold")
    U.add_panel_label(fig, ax_d, "d", dx_pt=-28, dy_pt=6, fontsize=8.4)

    U.export_and_audit(
        fig,
        pdf_name="FigS10_grainsize_kinetic_sweeps.pdf",
        qa_stem="FigS10_grainsize_kinetic_sweeps",
        run_alignment=False,
    )


if __name__ == "__main__":
    main()
