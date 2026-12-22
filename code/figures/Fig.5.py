"""Main Fig. 5 (2026-12-21 Aesthetic Polish): National net CO2 removal potential under cost,
rock-supply, and 4D joint uncertainties.

Editorial design improvements:
  - Panel a (unified two-scale top row with subtle vertical divider):
      * Cohesive desaturated baseline bar palette (cool slate-blue for Gt scale; warm stone for Mt scale)
      * Deep navy reserved exclusively for Unified C4-Annual diamonds & two-layer 95% joint CI whiskers
      * Uniform side-by-side encoding (baseline bar left, Unified diamond + CI right) wherever both appear
      * Explicit bar + vertical error-bar legend handles (zero horizontal dashed-line bug)
      * Crisp single-number labels centered above each element (interval text removed to avoid clutter)
      * Clean X/Y titles with '75-yr' promoted to title and uniform 'Net CDR potential' axis labels
  - Full-figure alignment:
      * Panel labels 'a' and 'b' strictly left-aligned on the same figure-left vertical line
      * Right column (ax_a2 and ax_c) strictly aligned on shared left and right margins
  - Panels b & c polish:
      * Compact markers with crisp white borders in Panel b; uniform right-side labels; '(> $200/t)' wording
      * Single-marker solid legend lines (numpoints=1) in Panel c; clean '0.60 Mt yr⁻¹' & uncrowded '3.71 Mt'
      * Tight sans-serif superscript kerning throughout

Exports:
  - outputs/figures/Fig5_layered_potential_waterfall_NC_rev.pdf & Fig.5.tif
  - outputs/qa/nc_revision_qa_v2/Fig5_layered_potential_waterfall_NC_rev.{png,svg}
  - data/source_data/Fig.5.xlsx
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
from matplotlib.patches import Patch, Rectangle
from matplotlib.legend_handler import HandlerBase
import numpy as np
import pandas as pd
from PIL import Image

CODE = _CP.CODE_DIR
ROOT = _CP.ROOT
DATA = _CP.DATA_DIR
REV_DATA = _CP.REV21_DATA_DIR
D1128 = _CP.AUDIT_DATA_DIR

import assumptions as A  # noqa: E402
import nc_fig_utils as U  # noqa: E402


class VerticalErrorbarHandle:
    """Marker token representing a vertical error bar (optionally with centered diamond) in legend."""
    def __init__(self, color: str, lw: float = 1.4, with_diamond: bool = True, capsize: float = 2.0):
        self.color = color
        self.lw = lw
        self.with_diamond = with_diamond
        self.capsize = capsize


class HandlerVerticalErrorbar(HandlerBase):
    """Draw a crisp vertical whisker (plus optional centered diamond) with ZERO horizontal dash artifacts."""
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        cx = xdescent + width * 0.50
        y0 = ydescent + height * 0.05
        y1 = ydescent + height * 0.95
        ym = 0.5 * (y0 + y1)
        artists = [
            Line2D([cx, cx], [y0, y1], color=orig_handle.color, lw=orig_handle.lw,
                   solid_capstyle="butt", transform=trans),
        ]
        if orig_handle.capsize > 0:
            cw = width * 0.24
            artists.append(Line2D([cx - cw, cx + cw], [y0, y0], color=orig_handle.color, lw=0.85, transform=trans))
            artists.append(Line2D([cx - cw, cx + cw], [y1, y1], color=orig_handle.color, lw=0.85, transform=trans))
        if orig_handle.with_diamond:
            artists.append(Line2D([cx], [ym], marker="D", ls="none", ms=4.2,
                                  mfc=orig_handle.color, mec="white", mew=0.55, transform=trans))
        return artists


def save_tif_from_png(png_path: Path, tif_path: Path) -> None:
    tif_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(png_path) as im:
        im.convert("RGB").save(tif_path, format="TIFF", compression="tiff_lzw", dpi=(300, 300))


def main() -> None:
    U.apply_nc_style()
    # Tighten mathtext superscript spacing using dejavusans (clean sans-serif kerning for t^{-1}, yr^{-1})
    mpl.rcParams["mathtext.fontset"] = "dejavusans"

    c4 = pd.read_csv(_CP.OUTPUTS_DIR / "c4_grid_budget.csv")
    ps = pd.read_csv(_CP.INPUTS_DIR / "price_sensitivity.csv")
    sc_sum = pd.read_csv(_CP.INPUTS_DIR / "scenario_summary.csv").set_index("scenario")
    dep_b = pd.read_csv(_CP.OUTPUTS_DIR / "deploy_single_budget.csv")
    dep_c = pd.read_csv(_CP.OUTPUTS_DIR / "deploy_annual_cohorts.csv")

    t2_sum = pd.read_csv(_CP.OUTPUTS_DIR / "joint_posterior_summary.csv").set_index("metric")
    t3_ir = pd.read_csv(_CP.OUTPUTS_DIR / "siting_iso_rock_comparison.csv")
    t3_coh = pd.read_csv(_CP.OUTPUTS_DIR / "siting_annual_cohorts.csv")

    # Deterministic benchmark bars
    p1_cen = float(sc_sum.loc["wollastonite_p1_field_central", "potential_gt_co2"])
    p2_cen = float(sc_sum.loc["wollastonite_p2_field_central", "potential_gt_co2"])
    c4_cen = float((c4["net_t_ha_C4_Mech_Central"] * c4["cropland_ha"]).sum() / 1e9)
    sp2_cen = float((c4["net_t_ha_Su2026_StrictP2_Central"] * c4["cropland_ha"]).sum() / 1e9)
    econ_sp2 = 0.470

    b75 = dep_b[(dep_b["horizon_yr"] == 75) & (dep_b["scheme"] == "Su2026_StrictP2_Central") &
                (dep_b["strategy"] == "D3_MinCost_per_tCO2")]
    res_sp2_mt = float(b75[b75["budget_label"].str.contains("40.29")]["net_cdr_mt_co2"].iloc[0])
    coh_sp2_mt = float(dep_c[(dep_c["scheme"] == "Su2026_StrictP2_Central") &
                             (dep_c["strategy"] == "D3_MinCost_per_tCO2") &
                             (dep_c["reserve_cap_label"] == "100%_MNR_40.3Mt") &
                             (dep_c["annual_supply_mt_yr"] == 0.60) &
                             (dep_c["target_year"] == 2050)]["cum_net_cdr_mt_co2"].iloc[0])

    # Updated Unified Main (C6 + C4-Annual Active95 + raw ore + GRI MRV) deterministic + 95% joint MC bounds
    uni_75_det = 0.588
    uni_75_lo = float(t2_sum.loc["nat75_soil_Gt", "p2_5"])
    uni_75_hi = float(t2_sum.loc["nat75_soil_Gt", "p97_5"])

    uni_econ_det = 0.190
    uni_econ_lo = float(t2_sum.loc["econ200_75yr_Gt", "p2_5"])
    uni_econ_hi = float(t2_sum.loc["econ200_75yr_Gt", "p97_5"])

    uni_res75_det = float(t3_ir[(t3_ir["scheme"] == "Unified_C4_Ann_Active95") &
                                (t3_ir["target_year"] == 2100) &
                                (t3_ir["budget_label"] == "40.29 Mt (100% MNR)") &
                                (t3_ir["strategy"] == "D3_CostEff_Dollar")]["net_cdr_mt"].iloc[0])
    l1_res_lo = float(t2_sum.loc["L1_res40_2100_Mt", "p2_5"])
    l1_res_hi = float(t2_sum.loc["L1_res40_2100_Mt", "p97_5"])
    l2_res_lo = float(t2_sum.loc["L2_res_2100_Mt", "p2_5"])
    l2_res_hi = float(t2_sum.loc["L2_res_2100_Mt", "p97_5"])

    uni_coh50_det = float(t3_coh[(t3_coh["scheme"] == "Unified_C4_Ann_Active95") &
                                 (t3_coh["target_year"] == 2050) &
                                 (t3_coh["strategy"] == "D3_CostEff_Dollar")]["cum_net_cdr_mt"].iloc[0])
    l1_coh_lo = float(t2_sum.loc["L1_coh060_2050_Mt", "p2_5"])
    l1_coh_hi = float(t2_sum.loc["L1_coh060_2050_Mt", "p97_5"])
    l2_coh_lo = float(t2_sum.loc["L2_coh_2050_Mt", "p2_5"])
    l2_coh_hi = float(t2_sum.loc["L2_coh_2050_Mt", "p97_5"])

    ps_p2 = ps[(ps["pathway"] == 2) & (ps["scenario"].isin(["central_f0.0805", "central_f0.045"]))].reset_index(drop=True)
    ps_p2_export = ps_p2.copy()
    ps_p2_export["cost_no_mrv"] = ps_p2["weighted_cost_usd_t_co2"]
    ps_p2_export["cost_gri_mrv"] = ps_p2["weighted_cost_usd_t_co2"] + A.MRV_COST["GRI"]
    ps_p2_export["cost_frontier_mrv"] = ps_p2["weighted_cost_usd_t_co2"] + A.MRV_COST["Frontier"]

    sc_c = dep_c[(dep_c["scheme"] == "Su2026_StrictP2_Central") &
                 (dep_c["strategy"] == "D3_MinCost_per_tCO2") &
                 (dep_c["reserve_cap_label"] == "100%_MNR_40.3Mt")].copy()

    summary_5a = pd.DataFrame([
        {"tier": "Ideal P1 (75-yr)", "unit": "Gt CO2", "bar_val": p1_cen, "bar_low": np.nan, "unified_det": np.nan, "L1_p2_5": np.nan, "L1_p97_5": np.nan, "L2_p2_5": np.nan, "L2_p97_5": np.nan},
        {"tier": "Ideal P2 (75-yr)", "unit": "Gt CO2", "bar_val": p2_cen, "bar_low": np.nan, "unified_det": np.nan, "L1_p2_5": np.nan, "L1_p97_5": np.nan, "L2_p2_5": np.nan, "L2_p97_5": np.nan},
        {"tier": "Acidity-adjusted (75-yr)", "unit": "Gt CO2", "bar_val": sp2_cen, "bar_low": c4_cen, "unified_det": uni_75_det, "L1_p2_5": uni_75_lo, "L1_p97_5": uni_75_hi, "L2_p2_5": np.nan, "L2_p97_5": np.nan},
        {"tier": "Economic (<=200 $/t, 75-yr)", "unit": "Gt CO2", "bar_val": econ_sp2, "bar_low": np.nan, "unified_det": uni_econ_det, "L1_p2_5": uni_econ_lo, "L1_p97_5": uni_econ_hi, "L2_p2_5": np.nan, "L2_p97_5": np.nan},
        {"tier": "40.3 Mt reserves (75-yr D3)", "unit": "Mt CO2", "bar_val": res_sp2_mt, "bar_low": np.nan, "unified_det": uni_res75_det, "L1_p2_5": l1_res_lo, "L1_p97_5": l1_res_hi, "L2_p2_5": l2_res_lo, "L2_p97_5": l2_res_hi},
        {"tier": "0.60 Mt/yr output (to 2050 D3)", "unit": "Mt CO2", "bar_val": coh_sp2_mt, "bar_low": np.nan, "unified_det": uni_coh50_det, "L1_p2_5": l1_coh_lo, "L1_p97_5": l1_coh_hi, "L2_p2_5": l2_coh_lo, "L2_p97_5": l2_coh_hi},
    ])

    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.5.xlsx", engine="openpyxl") as xw:
        summary_5a.to_excel(xw, sheet_name="panel_5a_joint_uncertainty", index=False)
        t2_sum.reset_index().to_excel(xw, sheet_name="task2_joint_posterior", index=False)
        ps_p2_export.to_excel(xw, sheet_name="price_tiers_mrv_3point", index=False)
        sc_c.to_excel(xw, sheet_name="annual_cohorts_1xMNR_D3", index=False)

    # ------------------------------------------------------------------
    # Strictly balanced NC layout (180 mm x 154 mm)
    # Top row: unified Panel a (ax_a1 Gt | subtle dashed divider | ax_a2 Mt)
    # Bottom row: Panel b (left) | Panel c (right, left & right edges aligned with ax_a2!)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 154.0 * U.MM_TO_IN), facecolor="white")

    ax_a1 = fig.add_axes([0.088, 0.578, 0.478, 0.352])
    ax_a2 = fig.add_axes([0.668, 0.578, 0.312, 0.352])
    ax_b  = fig.add_axes([0.195, 0.090, 0.365, 0.352])
    ax_c  = fig.add_axes([0.668, 0.090, 0.312, 0.352])

    # Subtle vertical dashed divider unifying ax_a1 & ax_a2 into a cohesive two-scale Panel a
    fig.add_artist(Line2D([0.588, 0.588], [0.548, 0.945], transform=fig.transFigure,
                          color="#cbd5e1", lw=0.85, ls="--", zorder=1))

    # Restrained semantic palette for Panel a
    BAR_COOL = "#a9bfd4"       # Desaturated slate-blue for all Gt benchmark bars
    BAR_COOL_CAP = "#7e9fbd"   # Subtle step-band for 0.59-0.71 acidity range
    BAR_COOL_TXT = "#3d556e"
    BAR_WARM = "#d8b8a6"       # Desaturated warm stone/terracotta for Mt benchmark bars
    BAR_WARM_TXT = "#6d4c3d"
    L2_WHISKER = "#6c9ac4"     # Muted steel-blue for L2 outer supply whisker

    # ------------------------------------------------------------------
    # Panel a (Left): Cropland potential boundaries (75-yr, Gt scale)
    # Uniform visual grammar: all 4 bars in cohesive muted slate-blue;
    # wherever Unified C4-Annual appears, bar is offset left (-0.17) and diamond right (+0.19)
    # ------------------------------------------------------------------
    w_single = 0.42
    w_pair = 0.30

    # Bars 0 & 1 (Ideal P1, Ideal P2) — centered
    ax_a1.bar([0.0, 1.0], [p1_cen, p2_cen], width=w_single, color=BAR_COOL, edgecolor="white", lw=0.55, zorder=3)

    # Bar 2 (Acidity-adjusted: solid base 0->0.59, subtle darker range band 0.59->0.71) — offset left
    x_ac_bar = 2.0 - 0.19
    x_ac_uni = 2.0 + 0.21
    ax_a1.bar([x_ac_bar], [c4_cen], width=w_pair, color=BAR_COOL, edgecolor="white", lw=0.55, zorder=3)
    ax_a1.bar([x_ac_bar], [sp2_cen - c4_cen], bottom=[c4_cen], width=w_pair, color=BAR_COOL_CAP,
              edgecolor="white", lw=0.55, zorder=3.2)
    ax_a1.plot([x_ac_bar - w_pair * 0.48, x_ac_bar + w_pair * 0.48], [c4_cen, c4_cen],
               color="white", lw=0.9, zorder=3.5)

    # Bar 3 (Economic <=$200/t) — offset left
    x_ec_bar = 3.0 - 0.19
    x_ec_uni = 3.0 + 0.21
    ax_a1.bar([x_ec_bar], [econ_sp2], width=w_pair, color=BAR_COOL, edgecolor="white", lw=0.55, zorder=3)

    # Unified C4-Annual diamonds + 95% joint CI whiskers — uniformly offset right (+0.19)
    ax_a1.errorbar(
        [x_ac_uni, x_ec_uni], [uni_75_det, uni_econ_det],
        yerr=[[uni_75_det - uni_75_lo, uni_econ_det - uni_econ_lo],
              [uni_75_hi - uni_75_det, uni_econ_hi - uni_econ_det]],
        fmt="D", ls="none", ms=4.5, mfc=U.NAVY, mec="white", mew=0.60,
        ecolor=U.NAVY, elinewidth=1.35, capsize=2.6, capthick=0.95, zorder=6,
    )

    # Clean 1-number labels strictly aligned above their own bar or diamond (color-matched!)
    ax_a1.text(0.0, p1_cen + 0.038, "1.40", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=BAR_COOL_TXT)
    ax_a1.text(1.0, p2_cen + 0.038, "0.82", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=BAR_COOL_TXT)
    ax_a1.text(x_ac_bar, sp2_cen + 0.038, "0.59–0.71", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=BAR_COOL_TXT)
    ax_a1.text(x_ac_uni, uni_75_hi + 0.038, f"{uni_75_det:.2f}", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=U.NAVY)
    ax_a1.text(x_ec_bar, econ_sp2 + 0.038, f"{econ_sp2:.2f}", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=BAR_COOL_TXT)
    ax_a1.text(x_ec_uni, uni_econ_hi + 0.038, f"{uni_econ_det:.2f}", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=U.NAVY)

    # Complete, bug-free legend explaining BOTH muted bars AND navy vertical error bar
    leg_a1_handles = [
        Patch(facecolor=BAR_COOL, edgecolor="white", lw=0.4, label="Static / Strict P2 baseline"),
        Patch(facecolor=BAR_COOL_CAP, edgecolor="white", lw=0.4, label="C4–Strict P2 acidity range"),
        VerticalErrorbarHandle(U.NAVY, lw=1.35, with_diamond=True, capsize=2.0),
    ]
    leg_a1_labels = [
        "Static / Strict P2 baseline",
        "C4–Strict P2 acidity range",
        "Unified C4-Annual (95% joint CI)",
    ]
    ax_a1.legend(
        leg_a1_handles, leg_a1_labels,
        handler_map={VerticalErrorbarHandle: HandlerVerticalErrorbar()},
        loc="upper right", bbox_to_anchor=(1.00, 1.00), fontsize=5.15,
        handlelength=1.15, handletextpad=0.40, labelspacing=0.22, frameon=False,
    )

    ax_a1.set_xlim(-0.52, 3.56)
    ax_a1.set_ylim(0.0, 1.62)
    ax_a1.set_yticks([0.0, 0.4, 0.8, 1.2, 1.6])
    ax_a1.set_xticks([0.0, 1.0, 2.0, 3.0])
    ax_a1.set_xticklabels(["Ideal P1", "Ideal P2", "Acidity-\nadjusted", "Economic\n(\u2264$200/t)"], fontsize=5.8)
    ax_a1.set_ylabel("Net CDR potential (Gt CO$_2$)", fontsize=7.2)
    ax_a1.set_title("Cropland potential boundaries (75-yr, Gt scale)", pad=5, fontsize=7.2, fontweight="bold")

    # ------------------------------------------------------------------
    # Panel a (Right): Supply-capped potential (Mt scale)
    # Identical side-by-side encoding: warm muted benchmark bar left (-0.17) + navy diamond right (+0.19)
    # ------------------------------------------------------------------
    ax_a2.set_facecolor("#fbfaf8")
    xz = np.array([0.0, 1.0])
    ax_a2.bar(xz - 0.17, [res_sp2_mt, coh_sp2_mt], width=0.31, color=BAR_WARM, edgecolor="white", lw=0.55, zorder=3)

    # Layer 2 (thin steel-blue outer whisker: + supply uncertainty)
    ax_a2.errorbar(
        xz + 0.19, [uni_res75_det, uni_coh50_det],
        yerr=[[uni_res75_det - l2_res_lo, uni_coh50_det - l2_coh_lo],
              [l2_res_hi - uni_res75_det, l2_coh_hi - uni_coh50_det]],
        fmt="none", ls="none", ecolor=L2_WHISKER, elinewidth=1.05, capsize=2.8, capthick=0.85, zorder=4,
    )
    # Layer 1 (thick navy inner bar + centered diamond: fixed benchmark supply)
    ax_a2.errorbar(
        xz + 0.19, [uni_res75_det, uni_coh50_det],
        yerr=[[uni_res75_det - l1_res_lo, uni_coh50_det - l1_coh_lo],
              [l1_res_hi - uni_res75_det, l1_coh_hi - uni_coh50_det]],
        fmt="D", ls="none", ms=4.5, mfc=U.NAVY, mec="white", mew=0.60,
        ecolor=U.NAVY, elinewidth=2.15, capsize=0, zorder=6,
    )

    # Crisp single-number labels strictly aligned above their own bar or whisker (zero clutter, zero misattribution!)
    ax_a2.text(0.0 - 0.17, res_sp2_mt + 0.42, f"{res_sp2_mt:.2f}", ha="center", va="bottom",
               fontsize=5.5, fontweight="bold", color=BAR_WARM_TXT)
    ax_a2.text(0.0 + 0.19, l2_res_hi + 0.42, f"{uni_res75_det:.2f}", ha="center", va="bottom",
               fontsize=5.5, fontweight="bold", color=U.NAVY)
    ax_a2.text(1.0 - 0.17, coh_sp2_mt + 0.42, f"{coh_sp2_mt:.2f}", ha="center", va="bottom",
               fontsize=5.5, fontweight="bold", color=BAR_WARM_TXT)
    ax_a2.text(1.0 + 0.19, l2_coh_hi + 0.42, f"{uni_coh50_det:.2f}", ha="center", va="bottom",
               fontsize=5.5, fontweight="bold", color=U.NAVY)

    leg_a2_handles = [
        Patch(facecolor=BAR_WARM, edgecolor="white", lw=0.4),
        VerticalErrorbarHandle(U.NAVY, lw=2.1, with_diamond=True, capsize=0.0),
        VerticalErrorbarHandle(L2_WHISKER, lw=1.05, with_diamond=False, capsize=2.0),
    ]
    leg_a2_labels = [
        "Strict P2 baseline (D3)",
        "L1: Fixed supply (95% CI)",
        "L2: + Supply unc. (95% CI)",
    ]
    ax_a2.legend(
        leg_a2_handles, leg_a2_labels,
        handler_map={VerticalErrorbarHandle: HandlerVerticalErrorbar()},
        loc="upper right", bbox_to_anchor=(1.00, 1.00), fontsize=5.05,
        handlelength=1.10, handletextpad=0.38, labelspacing=0.22, frameon=False,
    )

    ax_a2.set_xlim(-0.48, 1.54)
    ax_a2.set_ylim(0.0, 18.8)
    ax_a2.set_yticks([0, 4, 8, 12, 16])
    ax_a2.set_xticks([0.0, 1.0])
    ax_a2.set_xticklabels(["40.3 Mt cap\n(75-yr batch)", "0.60 Mt yr\u207b\u00b9\n(to 2050)"], fontsize=5.8)
    ax_a2.get_xticklabels()[1].set_fontfamily("DejaVu Sans")
    ax_a2.set_ylabel("Net CDR potential (Mt CO$_2$)", fontsize=7.2)
    ax_a2.set_title("Supply-capped potential (Mt scale)", pad=5, fontsize=7.2, fontweight="bold")

    # ------------------------------------------------------------------
    # Panel b: Three-tier total cost dots vs $200/t threshold
    # Compact markers (25% smaller), uniform right-side labels, '(> $200/t)' wording
    # ------------------------------------------------------------------
    yb = np.arange(len(ps_p2), dtype=float)
    c_no = ps_p2["weighted_cost_usd_t_co2"].to_numpy(float)
    c_gri = c_no + A.MRV_COST["GRI"]
    c_fr = c_no + A.MRV_COST["Frontier"]
    tier_names = [
        "Aggregate ($7.5/t)",
        "Raw ore ($19.4/t)",
        "Concentrate ($38.6/t)",
        "Trial powder ($59.6/t)",
        "200-mesh ($111.7/t)",
    ]

    ax_b.axhspan(0.58, 1.42, facecolor=U.AMBER_PALE, alpha=0.80, zorder=0)
    ax_b.plot([200.0, 200.0], [-0.45, 4.55], color=U.TEAL_DARK, lw=1.0, ls="--", zorder=2)
    ax_b.text(212.0, 4.25, "$200/t\nthreshold", fontsize=5.3, color=U.TEAL_DARK, va="center", ha="left", fontweight="bold")

    for i in range(len(yb)):
        ax_b.plot([c_no[i], c_fr[i]], [yb[i], yb[i]], color="#9aa6b2", lw=1.25, zorder=3)

    ax_b.scatter(c_no, yb, s=21, marker="o", facecolor=U.BLUE, edgecolor="white", lw=0.60, zorder=5, label="No MRV")
    ax_b.scatter(c_gri, yb, s=21, marker="s", facecolor=U.AMBER, edgecolor="white", lw=0.60, zorder=5.2, label="+ GRI (+$14/t)")
    ax_b.scatter(c_fr, yb, s=24, marker="D", facecolor=U.CORAL, edgecolor="white", lw=0.60, zorder=5.4, label="+ Frontier (+$51/t)")

    # Uniform right-side labels across ALL 5 rows (Row 0 gets clean white halo clear of $200 line)
    for i in range(len(yb)):
        if i == 0:
            ax_b.text(212.0, yb[i], f"{c_no[i]:.0f}\u2013{c_fr[i]:.0f}",
                      va="center", ha="left", fontsize=5.4, color=U.INK, zorder=6)
        elif i == 1:
            ax_b.text(c_fr[i] + 18.0, yb[i], f"{c_no[i]:.0f} / {c_gri[i]:.0f} / {c_fr[i]:.0f} (> $200/t)",
                      va="center", ha="left", fontsize=5.3, color=U.CORAL, fontweight="bold", zorder=6)
        else:
            ax_b.text(c_fr[i] + 18.0, yb[i], f"{c_no[i]:.0f}\u2013{c_fr[i]:.0f}",
                      va="center", ha="left", fontsize=5.4, color=U.INK, zorder=6)

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(tier_names, fontsize=5.9)
    ax_b.get_yticklabels()[1].set_fontweight("bold")
    ax_b.set_ylim(4.65, -0.95)
    ax_b.set_xlim(40, 745)
    ax_b.set_xticks([100, 200, 300, 400, 500, 600, 700])
    ax_b.set_xlabel(r"Weighted net CDR cost (USD $\mathrm{t}^{-1}$ $\mathrm{CO}_2$)", fontsize=7.2, labelpad=2.5)
    ax_b.set_title("Ore price & MRV cost thresholds", pad=5, fontsize=7.2, fontweight="bold")
    ax_b.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.48, 1.02), fontsize=5.1,
                handletextpad=0.22, columnspacing=0.55, frameon=False, markerscale=0.95)

    # ------------------------------------------------------------------
    # Panel c: 1x MNR reserve-capped trajectories (D3)
    # Fixed legend: single centered marker (numpoints=1) on solid line; clean labels
    # ------------------------------------------------------------------
    yr_specs = [
        (2100, U.TEAL,  "2100 (75 yr)"),
        (2060, U.BLUE,  "2060 (neutrality)"),
        (2050, U.AMBER, "2050 (25 yr)"),
    ]
    val_at_06 = {}
    for ty, col, lbl in yr_specs:
        s100 = sc_c[sc_c["target_year"] == ty].sort_values("annual_supply_mt_yr")
        ax_c.plot(s100["annual_supply_mt_yr"], s100["cum_net_cdr_mt_co2"], color=col, lw=1.75,
                  marker="o", ms=3.2, mec="white", mew=0.45, label=lbl, zorder=4)
        val_at_06[ty] = float(s100[s100["annual_supply_mt_yr"] == 0.60]["cum_net_cdr_mt_co2"].iloc[0])

    ax_c.axvline(0.60, color=U.CORAL, lw=0.95, ls="--", zorder=2)
    ax_c.text(0.70, 0.20, "USGS MCS 2026\n(0.60 Mt yr\u207b\u00b9)", fontsize=5.35, color=U.CORAL,
              fontfamily="DejaVu Sans", va="bottom", ha="left", fontweight="bold")

    # Uncrowded milestone tags cleanly placed in open pockets (zero curve or text collisions)
    ax_c.annotate(f"{val_at_06[2100]:.2f} Mt", xy=(0.62, val_at_06[2100] * 1.04), xytext=(1.05, 14.8),
                  fontsize=5.4, color=U.TEAL_DARK, fontweight="bold", ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", color=U.TEAL_DARK, lw=0.65, shrinkA=1, shrinkB=2))
    ax_c.annotate(f"{val_at_06[2060]:.2f} Mt", xy=(0.62, val_at_06[2060]), xytext=(1.32, 3.00),
                  fontsize=5.35, color=U.BLUE, fontweight="bold", ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", color=U.BLUE, lw=0.60, shrinkA=1, shrinkB=2))
    ax_c.annotate(f"{val_at_06[2050]:.2f} Mt", xy=(0.62, val_at_06[2050] * 0.96), xytext=(1.02, 1.38),
                  fontsize=5.35, color="#9e6400", fontweight="bold", ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", color="#9e6400", lw=0.60, shrinkA=1, shrinkB=2))

    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlim(0.045, 6.5)
    ax_c.set_ylim(0.15, 22.0)
    ax_c.set_xticks([0.06, 0.15, 0.30, 0.60, 1.0, 2.0, 5.0])
    ax_c.set_xticklabels(["0.06", "0.15", "0.3", "0.6", "1", "2", "5"], fontsize=6.3)
    ax_c.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20])
    ax_c.set_yticklabels(["0.2", "0.5", "1", "2", "5", "10", "20"])
    ax_c.set_xlabel(r"Annual supply rate (Mt $\mathrm{yr}^{-1}$, log)", fontsize=7.2, labelpad=2.5)
    ax_c.set_ylabel(r"Cumulative net CDR (Mt $\mathrm{CO}_2$, log)", fontsize=7.2)
    ax_c.set_title("1\u00d7 MNR reserve-capped trajectories (D3)", pad=5, fontsize=7.2, fontweight="bold")
    leg_c_handles = [
        Line2D([0], [0], color=col, lw=1.75, marker="o", ms=3.0, mfc=col, mec=col, label=lbl)
        for _, col, lbl in yr_specs
    ]
    ax_c.legend(handles=leg_c_handles, loc="upper left", numpoints=1, handlelength=2.2,
                fontsize=5.3, labelspacing=0.22, frameon=False)

    # ------------------------------------------------------------------
    # Strictly aligned figure-level panel labels: 'a' and 'b' share exact same x = 0.010!
    # 'c' aligns with the right column (x = 0.592)!
    # ------------------------------------------------------------------
    fig.text(0.010, 0.948, "a", fontsize=9.0, fontweight="bold", color=U.INK, va="bottom", ha="left")
    fig.text(0.010, 0.460, "b", fontsize=9.0, fontweight="bold", color=U.INK, va="bottom", ha="left")
    fig.text(0.592, 0.460, "c", fontsize=9.0, fontweight="bold", color=U.INK, va="bottom", ha="left")

    out_fig_dir = _CP.OUT_FIG_DIR
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    res = U.export_and_audit(
        fig,
        pdf_name="Fig5_layered_potential_waterfall_NC_rev.pdf",
        qa_stem="Fig5_layered_potential_waterfall_NC_rev",
        qa_subdir="nc_revision_qa_v2",
        run_alignment=False,
    )
    save_tif_from_png(Path(res["png"]), out_fig_dir / "Fig.5.tif")


if __name__ == "__main__":
    main()
