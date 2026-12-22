"""Main Fig. 4 (2026-12-21 Revision): Grain-size switching, coarsening, annual-alkalinity NC-SW crossover, and 2D trade-off.

Updates Panel c to directly address Comment 1 (annual time-explicit alkalinity budget vs quasi-static C4)
and Comment 2 (joint structural-parametric uncertainty posterior for crossover timing).
Panels a, b, d preserve exact Nature Communications visual continuity.

Exports:
  - outputs/figures/Fig4_horizon_grainsize_cost_tradeoff_NC_rev.pdf & Fig.4.tif
  - outputs/qa/nc_revision_qa_v2/Fig4_horizon_grainsize_cost_tradeoff_NC_rev.{png,svg}
  - data/source_data/Fig.4.xlsx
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image

CODE = _CP.CODE_DIR
ROOT = _CP.ROOT
DATA = _CP.DATA_DIR
REV_DATA = _CP.REV21_DATA_DIR
D1128 = _CP.AUDIT_DATA_DIR

import nc_fig_utils as U  # noqa: E402


def save_tif_from_png(png_path: Path, tif_path: Path) -> None:
    tif_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(png_path) as im:
        im.convert("RGB").save(tif_path, format="TIFF", compression="tiff_lzw", dpi=(300, 300))


def main() -> None:
    U.apply_nc_style()

    s20 = pd.read_csv(_CP.OUTPUTS_DIR / "cost_decoupling_sweep.csv")
    h_nat = pd.read_csv(_CP.OUTPUTS_DIR / "horizon_national.csv")
    h_reg = pd.read_csv(_CP.OUTPUTS_DIR / "horizon_regional.csv")
    ann = pd.read_csv(_CP.OUTPUTS_DIR / "annual_regional_curves_m2_m3.csv")
    a4 = pd.read_csv(_CP.OUTPUTS_DIR / "incremental_grinding_cost_regional.csv")

    t1_traj = pd.read_csv(_CP.OUTPUTS_DIR / "annual_alkalinity_trajectories.csv")
    t1_cross = pd.read_csv(_CP.OUTPUTS_DIR / "annual_alkalinity_crossovers.csv")
    t2_prob = pd.read_csv(_CP.OUTPUTS_DIR / "joint_robustness_probabilities.csv").set_index("criterion")["value"]
    t2_sum = pd.read_csv(_CP.OUTPUTS_DIR / "joint_posterior_summary.csv").set_index("metric")

    # Build clean S1 vs S2 2030 2D table
    s1_5_full = a4[(a4["rate_tier"] == "central") & (a4["app_scenario"] == "S1_original_100") &
                   (a4["pool"] == "fine_comp_le100um") & (a4["horizon_yr"] == 5)].set_index("region")
    s2_5_full = a4[(a4["rate_tier"] == "central") & (a4["app_scenario"] == "S2_uniform_dry") &
                   (a4["pool"] == "fine_comp_le100um") & (a4["horizon_yr"] == 5)].set_index("region")
    comp_4d = pd.DataFrame([
        {
            "region": r,
            "reg_short": U.REGION_SHORT[r],
            "S1_extra_ncdr_t_ha": float(s1_5_full.loc[r, "extra_ncdr_t_ha"]),
            "S2_extra_ncdr_t_ha": float(s2_5_full.loc[r, "extra_ncdr_t_ha"]),
            "S1_marginal_cost_usd_t": float(s1_5_full.loc[r, "incremental_cost_usd_per_t_extra_co2"]),
            "S2_marginal_cost_usd_t": float(s2_5_full.loc[r, "incremental_cost_usd_per_t_extra_co2"]),
        }
        for r in U.REGION_ORDER
    ])

    # Panel c curves
    def _diff_curve(cfg: str):
        sub = ann[ann["config"] == cfg]
        sw = sub[sub["region"] == "Southwest China"].sort_values("calendar_year")
        nc = sub[sub["region"] == "North China"].sort_values("calendar_year")
        return nc["calendar_year"].to_numpy(float), nc["mean_net_t_ha"].to_numpy(float) - sw["mean_net_t_ha"].to_numpy(float)

    yrs_sp2, d_m2 = _diff_curve("M2_StrictP2_Central")
    _, d_cons = _diff_curve("M2_StrictP2_ConsRate")

    def _t1_curve(hydro: str, method: str):
        sub = t1_traj[(t1_traj["hydrology"] == hydro) & (t1_traj["method"] == method)].sort_values("calendar_year")
        return sub["calendar_year"].to_numpy(float), sub["NC_minus_SW"].to_numpy(float)

    yrs_t1, d_c6_ann_act = _t1_curve("C6_Composite", "C4_Ann_Active95_Seq")
    _, d_c6_static = _t1_curve("C6_Composite", "C4_Static_cap85")
    _, d_c6_win5 = _t1_curve("C6_Composite", "C4_Ann_Win5_Seq_cap100")
    _, d_c6_full = _t1_curve("C6_Composite", "C4_Ann_FullFlux_Seq")
    _, d_c6_relax = _t1_curve("C6_Composite", "C4_Ann_Win5_Relax_cap100")
    _, d_rf_ann_act = _t1_curve("Rainfed", "C4_Ann_Active95_Seq")

    # Envelope across all C6 annual time-explicit variants
    c6_ann_stack = np.vstack([d_c6_ann_act, d_c6_win5, d_c6_full, d_c6_relax])
    c6_env_lo = np.min(c6_ann_stack, axis=0)
    c6_env_hi = np.max(c6_ann_stack, axis=0)

    diff_export = pd.DataFrame({
        "calendar_year": yrs_t1,
        "NC_minus_SW_C6_C4Ann_Active95": d_c6_ann_act,
        "NC_minus_SW_C6_C4Ann_EnvLo": c6_env_lo,
        "NC_minus_SW_C6_C4Ann_EnvHi": c6_env_hi,
        "NC_minus_SW_C6_C4Static": d_c6_static,
        "NC_minus_SW_Rainfed_C4Ann_Active95": d_rf_ann_act,
    })

    # Export synced plotting data Excel
    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.4.xlsx", engine="openpyxl") as xw:
        s20.to_excel(xw, sheet_name="cost_decoupling_20sizes", index=False)
        h_nat.to_excel(xw, sheet_name="horizon_national", index=False)
        h_reg.to_excel(xw, sheet_name="horizon_regional", index=False)
        diff_export.to_excel(xw, sheet_name="panel_4c_annual_vs_static", index=False)
        t1_cross[t1_cross["rate_tier"] == "central"].to_excel(xw, sheet_name="task1_crossover_audit", index=False)
        comp_4d.to_excel(xw, sheet_name="panel_4d_S1_vs_S2_2030", index=False)

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 154.0 * U.MM_TO_IN), facecolor="white")
    ax_a = fig.add_axes([0.078, 0.568, 0.382, 0.365])
    ax_b = fig.add_axes([0.558, 0.568, 0.382, 0.365])
    ax_c = fig.add_axes([0.078, 0.088, 0.382, 0.360])
    ax_d = fig.add_axes([0.558, 0.088, 0.382, 0.360])

    # ---- Panel a: Grain-size cost decoupling ----
    sc_base = s20[(s20["pathway"] == "Pathway_2") & (s20["rate_tier"] == "central")].copy()
    s1 = sc_base[sc_base["app_scenario"] == "S1_original_100"].sort_values("p80_um")
    s2 = sc_base[sc_base["app_scenario"] == "S2_uniform_dry"].sort_values("p80_um")
    s3 = sc_base[sc_base["app_scenario"] == "S3_uniform_wet"].sort_values("p80_um")

    ax_a.axvspan(50.0, 150.0, facecolor=U.TEAL_PALE, alpha=0.32, zorder=0)
    ax_a.plot([100.0, 100.0], [96.0, 268.0], color=U.SLATE, lw=0.75, ls=":", zorder=1)
    ax_a.plot(s3["p80_um"], s3["weighted_cost_usd_t_co2"], color=U.BLUE, lw=1.25, ls="--", marker="^", ms=2.5,
              mec="white", mew=0.30, label="S3: Uniform wet slurry", zorder=3)

    s1_wet = s1[s1["p80_um"] < 100.0]
    s1_dry = s1[s1["p80_um"] >= 100.0]
    y_wet_100 = float(s3.loc[s3["p80_um"] == 100.0, "weighted_cost_usd_t_co2"].iloc[0])
    y_dry_100 = float(s1_dry.loc[s1_dry["p80_um"] == 100.0, "weighted_cost_usd_t_co2"].iloc[0])

    ax_a.plot(s1_wet["p80_um"], s1_wet["weighted_cost_usd_t_co2"], color=U.CORAL, lw=1.7, marker="o", ms=2.8,
              mec="white", mew=0.35, label="S1: <100 \u03bcm wet / \u2265100 dry", zorder=5)
    ax_a.plot(s2["p80_um"], s2["weighted_cost_usd_t_co2"], color=U.TEAL, lw=1.65, marker="s", ms=2.5,
              mec="white", mew=0.35, label="S2: Uniform dry spread", zorder=4)
    ax_a.plot([float(s1_wet["p80_um"].iloc[-1]), 100.0], [float(s1_wet["weighted_cost_usd_t_co2"].iloc[-1]), y_wet_100],
              color=U.CORAL, lw=1.0, ls=":", zorder=5)
    ax_a.plot([100.0, 100.0], [y_wet_100, y_dry_100], color=U.CORAL, lw=1.05, ls="--", zorder=5)
    ax_a.scatter([100.0], [y_wet_100], s=22, facecolor="white", edgecolor=U.CORAL, lw=1.0, zorder=6)
    ax_a.scatter([100.0], [y_dry_100], s=24, facecolor=U.CORAL, edgecolor="white", lw=0.5, zorder=6)
    ax_a.plot(s1_dry["p80_um"], s1_dry["weighted_cost_usd_t_co2"], color=U.CORAL, lw=1.15, ls="-", alpha=0.80, zorder=4.5)

    y_br = 88.0
    ax_a.plot([50.0, 50.0, 150.0, 150.0], [y_br + 4.5, y_br, y_br, y_br + 4.5], color=U.TEAL_DARK, lw=0.85, zorder=5)
    ax_a.text(87.0, y_br - 4.0, "50\u2013150 \u03bcm plateau", ha="center", va="top",
              fontsize=5.3, color=U.TEAL_DARK, fontweight="bold")
    ax_a.annotate("100 \u03bcm switch\n(wet \u2192 dry)", xy=(100.0, 126.0), xytext=(285.0, 178.0),
                  fontsize=5.3, color=U.CORAL, ha="center", fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=U.CORAL, lw=0.75, shrinkA=1, shrinkB=2))
    ax_a.set_xscale("log")
    ax_a.set_xlim(1.8, 2400)
    ax_a.set_ylim(72, 268)
    ax_a.set_xticks([2, 10, 50, 100, 500, 2000])
    ax_a.set_xticklabels(["2", "10", "50", "100", "500", "2,000"])
    ax_a.set_yticks([75, 125, 175, 225])
    ax_a.set_xlabel("Particle size P80 (\u03bcm, log scale)", fontsize=7.0, labelpad=2.5)
    ax_a.set_ylabel("Net CDR cost (USD t$^{-1}$ CO$_2$)", fontsize=7.3)
    ax_a.set_title("Grain-size cost decoupling (75 yr)", pad=4, fontsize=7.5)
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.01, 1.00), fontsize=5.2,
                handlelength=1.1, labelspacing=0.18, frameon=False)
    U.add_panel_label(fig, ax_a, "a", dx_pt=-28, dy_pt=5)

    # ---- Panel b: Time-dependent coarsening ----
    hr = h_reg[(h_reg["pathway"] == "Pathway_2") & (h_reg["rate_tier"] == "central") & (h_reg["app_scenario"] == "S2_uniform_dry")].copy()
    hn = h_nat[(h_nat["pathway"] == "Pathway_2") & (h_nat["rate_tier"] == "central") & (h_nat["app_scenario"] == "S2_uniform_dry")].sort_values("horizon_yr")
    ax_b.axhline(100.0, color=U.MUTED, lw=0.75, ls=":", zorder=1)
    ax_b.text(1.08, 112.0, "100 \u03bcm ref.", fontsize=5.3, color=U.SLATE, va="bottom", ha="left")

    end_vals = {}
    for reg_name in U.REGION_ORDER:
        sr = hr[hr["region"] == reg_name].sort_values("horizon_yr")
        xh = sr["horizon_yr"].to_numpy(float)
        vals = sr["area_weighted_mean_p80_um"].to_numpy(float)
        sh = U.REGION_SHORT[reg_name]
        hero = sh in ("SW", "NC")
        col = U.REGION_COLORS[reg_name]
        ax_b.plot(xh, vals, color=col, lw=1.75 if hero else 1.20, alpha=0.98 if hero else 0.90,
                  marker="o", ms=3.1 if hero else 2.4, mec="white", mew=0.35, zorder=4 if hero else 2.5)
        end_vals[sh] = (vals[-1], col, hero)

    xh_nat = hn["horizon_yr"].to_numpy(float)
    nat_vals = hn["area_weighted_mean_p80_um"].to_numpy(float)
    ax_b.plot(xh_nat, nat_vals, color=U.NAVY, lw=2.2, ls="--", marker="D", ms=3.5,
              mfc="white", mec=U.NAVY, mew=0.95, zorder=5)
    end_vals["China"] = (nat_vals[-1], U.NAVY, True)

    y_nudges = {"SW": 1.18, "SC": 0.96, "EC": 1.00, "China": 0.88, "NE": 0.94, "NC": 1.14, "NW": 0.80}
    for sh, (yv, col, hero) in end_vals.items():
        ax_b.text(83.0, yv * y_nudges[sh], sh, va="center", ha="left",
                  fontsize=5.8 if hero else 5.35, color=col, fontweight="bold", clip_on=False)

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(0.85, 88.0)
    ax_b.set_ylim(1.8, 1350)
    ax_b.set_xticks([1, 5, 10, 25, 50, 75])
    ax_b.set_xticklabels(["1", "5", "10", "25", "50", "75"], fontsize=6.4)
    ax_b.set_yticks([2, 5, 10, 25, 50, 100, 250, 500, 1000])
    ax_b.set_yticklabels(["2", "5", "10", "25", "50", "100", "250", "500", "1,000"])
    ax_b.set_xlabel("Evaluation horizon (yr since application, log)", fontsize=6.9, labelpad=2.5)
    ax_b.set_ylabel("Area-weighted mean opt. P80 (\u03bcm, log)", fontsize=6.9)
    ax_b.set_title("Time-dependent coarsening of optimal size", pad=4, fontsize=7.5)
    U.add_panel_label(fig, ax_b, "b", dx_pt=-28, dy_pt=5)

    # ---- Panel c (UPGRADED): Annual time-explicit vs Static C4 NC-SW crossover ----
    ax_c.axhspan(0.0, 2.55, facecolor=U.BLUE_PALE, alpha=0.38, zorder=0)
    ax_c.axhspan(-3.35, 0.0, facecolor=U.CORAL_PALE, alpha=0.30, zorder=0)
    ax_c.axvline(2050.0, color="#c2cbd4", lw=0.80, ls=":", zorder=1)
    ax_c.text(2049.0, 2.38, "2050", fontsize=5.1, color=U.SLATE, va="top", ha="right")
    ax_c.axhline(0.0, color=U.INK, lw=0.85, ls="--", zorder=2)

    # Shaded envelope across all C6 annual time-explicit variants (Win5 / Active95 / FullFlux / Relax)
    ax_c.fill_between(yrs_t1, c6_env_lo, c6_env_hi, facecolor=U.TEAL_LIGHT, alpha=0.38, edgecolor="none",
                      label="C6 annual budget range (2035\u20132039)", zorder=3)
    # Flagship C6 + C4-Annual (Active95)
    ax_c.plot(yrs_t1, d_c6_ann_act, color=U.TEAL_DARK, lw=2.0, ls="-",
              label="C6 + C4-Annual Active (2036)", zorder=6.5)
    # Frozen C6 + C4-Static contrast
    ax_c.plot(yrs_t1, d_c6_static, color=U.NAVY, lw=1.25, ls=":",
              label="C6 + C4-Static ref. (2034)", zorder=6)
    # Rainfed C4-Annual
    ax_c.plot(yrs_t1, d_rf_ann_act, color=U.CORAL, lw=1.45, ls="--",
              label="Rainfed C4-Annual (2040)", zorder=5.5)
    # Strict P2 M2 & Conservative reference
    ax_c.plot(yrs_sp2, d_m2, color=U.BLUE, lw=1.30, ls="-", label="Strict P2 M2 (2058)", zorder=5)
    ax_c.plot(yrs_sp2, d_cons, color=U.PLUM, lw=1.25, ls="-.", label="Strict P2 cons. (>2100)", zorder=4)

    def _cross_x(x_arr, y_arr):
        for k in range(1, len(y_arr)):
            if y_arr[k - 1] < 0.0 <= y_arr[k]:
                return float(x_arr[k - 1] + (0.0 - y_arr[k - 1]) / (y_arr[k] - y_arr[k - 1]))
        return np.nan

    x_ann = _cross_x(yrs_t1, d_c6_ann_act)
    x_sta = _cross_x(yrs_t1, d_c6_static)
    x_rf = _cross_x(yrs_t1, d_rf_ann_act)
    x_m2 = _cross_x(yrs_sp2, d_m2)

    ax_c.scatter([x_sta, x_ann, x_rf, x_m2], [0.0, 0.0, 0.0, 0.0], s=26,
                 facecolor=[U.NAVY, U.TEAL_DARK, U.CORAL, U.BLUE], edgecolor="white", lw=0.55, zorder=7)

    # Joint MC posterior interval bar along y = 0 (2026-2050, median 2031)
    mc_med = float(t2_sum.loc["NC_gt_SW_cal", "p50"])
    mc_lo = float(t2_sum.loc["NC_gt_SW_cal", "p2_5"])
    mc_hi = float(t2_sum.loc["NC_gt_SW_cal", "p97_5"])
    p_by50 = float(t2_prob["P(NC overtakes SW by 2050)"])

    # Crisp clean callout in open upper-middle area (clear of all curves!)
    ax_c.text(2052.5, 2.38,
              f"Joint MC (n=2,000): {mc_med:.0f} ({mc_lo:.0f}\u2013{mc_hi:.0f})\n{p_by50:.1f}% cross by 2050",
              fontsize=5.0, color=U.NAVY, fontweight="bold", ha="left", va="top",
              bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=U.LIGHT_GRAY, lw=0.55, alpha=0.95),
              zorder=8)

    ax_c.text(2026.5, 2.38, "NC > SW", fontsize=5.5, color=U.BLUE, fontweight="bold", va="top", ha="left")
    ax_c.text(2026.5, -3.22, "SW > NC", fontsize=5.5, color=U.CORAL, fontweight="bold", va="bottom", ha="left")

    ax_c.set_xlim(2025, 2101)
    ax_c.set_ylim(-3.35, 2.55)
    ax_c.set_xticks([2025, 2040, 2055, 2070, 2085, 2100])
    ax_c.set_yticks([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0])
    ax_c.set_xlabel("Calendar year (100 \u03bcm dry spread in 2025)", fontsize=6.9, labelpad=2.5)
    ax_c.set_ylabel("Cum. net CDR diff., NC \u2212 SW (t CO$_2$ ha$^{-1}$)", fontsize=7.25)
    ax_c.set_title("Annual vs. static alkalinity crossover timing", pad=4, fontsize=7.2)
    ax_c.legend(loc="lower right", bbox_to_anchor=(0.99, 0.01), fontsize=5.0,
                handlelength=1.15, labelspacing=0.14, frameon=True,
                facecolor="white", edgecolor=U.LIGHT_GRAY, framealpha=0.94)
    U.add_panel_label(fig, ax_c, "c", dx_pt=-28, dy_pt=5)

    # ---- Panel d: 2030 fine-grinding trade-off ----
    lbl_offsets = {
        "SW": (0.14, 1.0, "left", "center"),
        "SC": (0.12, 2.0, "left", "center"),
        "EC": (-0.14, 5.0, "right", "bottom"),
        "NE": (0.13, 4.0, "left", "bottom"),
        "NC": (-0.10, 4.5, "right", "bottom"),
        "NW": (0.04, 5.5, "center", "bottom"),
    }
    for r in comp_4d.itertuples():
        sh = r.reg_short
        col = U.REGION_COLORS[r.region]
        hero = sh in ("SW", "NC", "NW")
        x2, y2 = float(r.S2_extra_ncdr_t_ha), float(r.S2_marginal_cost_usd_t)
        x1, y1 = float(r.S1_extra_ncdr_t_ha), float(r.S1_marginal_cost_usd_t)
        ax_d.annotate("", xy=(x1, y1), xytext=(x2, y2),
                      arrowprops=dict(arrowstyle="-|>,head_length=0.30,head_width=0.16" if hero else "-|>,head_length=0.25,head_width=0.14",
                                      color=col, lw=1.60 if hero else 1.15, alpha=0.92 if hero else 0.78, shrinkA=3.5, shrinkB=4.5), zorder=3)
        ax_d.scatter([x2], [y2], s=32 if hero else 24, marker="o", facecolor=col, edgecolor="white", lw=0.55, zorder=5)
        ax_d.scatter([x1], [y1], s=36 if hero else 27, marker="^", facecolor=col, edgecolor="white", lw=0.55, zorder=6)
        dx, dy, ha, va = lbl_offsets[sh]
        ax_d.text(x1 + dx, y1 + dy, sh, fontsize=5.7 if hero else 5.35, color=col, fontweight="bold", ha=ha, va=va)

    ax_d.annotate("Preferred:\nhigher 2030 gain,\nlower cost", xy=(2.58, 13.0), xytext=(1.98, 40.0),
                  fontsize=5.05, color=U.SLATE, ha="center", va="center",
                  arrowprops=dict(arrowstyle="->", color=U.SLATE, lw=0.70, shrinkA=2, shrinkB=2))
    ax_d.set_xlim(-0.08, 3.38)
    ax_d.set_ylim(0, 146)
    ax_d.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax_d.set_yticks([0, 30, 60, 90, 120])
    ax_d.set_xlabel("Extra 2030 net CDR vs 100 \u03bcm (t CO$_2$ ha$^{-1}$)", fontsize=7.25, labelpad=2.5)
    ax_d.set_ylabel("Marginal cost (USD t$^{-1}$ extra CO$_2$)", fontsize=7.25)
    ax_d.set_title("2030 fine-grinding benefit\u2013cost trade-off", pad=4, fontsize=7.3)
    leg_d = [
        Line2D([0], [0], marker="o", ls="", mfc=U.INK, mec="white", ms=4.8, label="S2: Dry grinding only"),
        Line2D([0], [0], marker="^", ls="", mfc=U.INK, mec="white", ms=5.0, label="S1: + Wet-slurry"),
    ]
    ax_d.legend(handles=leg_d, loc="upper right", bbox_to_anchor=(0.99, 0.99),
                fontsize=5.25, handletextpad=0.25, labelspacing=0.20, frameon=False)
    U.add_panel_label(fig, ax_d, "d", dx_pt=-28, dy_pt=5)

    out_fig_dir = _CP.OUT_FIG_DIR
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    res = U.export_and_audit(
        fig,
        pdf_name="Fig4_horizon_grainsize_cost_tradeoff_NC_rev.pdf",
        qa_stem="Fig4_horizon_grainsize_cost_tradeoff_NC_rev",
        qa_subdir="nc_revision_qa_v2",
        row_groups=[["a", "b"], ["c", "d"]],
        column_groups=[["a", "c"], ["b", "d"]],
        run_alignment=True,
    )
    save_tif_from_png(Path(res["png"]), out_fig_dir / "Fig.4.tif")


if __name__ == "__main__":
    main()
