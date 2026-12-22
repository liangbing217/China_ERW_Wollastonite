"""Supplementary Fig. 7 (2026-12-21 Revision): Analytical reversal boundary, annual vs. static crossover matrix,
and time-evolving alkalinity efficiency & exchangeable-acidity depletion.

Panels (180 mm x 146 mm):
  a  Analytical critical efficiency ratio (eta_SW / eta_NC)_crit vs horizon across rates & hydrology
  b  Crossover timing comparison across C4-Static and annual time-explicit alkalinity budgets (NC & NW vs SW)
  c  Time-evolving cumulative alkalinity efficiency eta_cum(t) across soil pH classes (C6 + C4-Annual Active95 vs Static)
  d  Exchangeable acidity pool depletion E_exch(t) over years 1-25 across soil pH classes

Exports:
  - outputs/figures/FigS7_critical_reversal_boundary.pdf & Fig.S7.tif
  - outputs/qa/nc_revision_qa_v2/FigS7_critical_reversal_boundary.{png,svg}
  - data/source_data/Fig.S7.xlsx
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
import numpy as np
import pandas as pd
from PIL import Image

CODE = _CP.CODE_DIR
ROOT = _CP.ROOT
DATA = _CP.DATA_DIR
REV14 = _CP.REV_DATA_DIR
REV21 = _CP.REV21_DATA_DIR

import nc_fig_utils as U  # noqa: E402


def save_tif_from_png(png_path: Path, tif_path: Path) -> None:
    tif_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(png_path) as im:
        im.convert("RGB").save(tif_path, format="TIFF", compression="tiff_lzw", dpi=(300, 300))


def main() -> None:
    U.apply_nc_style()

    crit = pd.read_csv(_CP.OUTPUTS_DIR / "critical_reversal_curves.csv")
    t1_cross = pd.read_csv(_CP.OUTPUTS_DIR / "annual_alkalinity_crossovers.csv")
    t1_ph = pd.read_csv(_CP.OUTPUTS_DIR / "annual_alkalinity_ph_evolution.csv")

    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.S7.xlsx", engine="openpyxl") as xw:
        crit.to_excel(xw, sheet_name="critical_ratio_curves", index=False)
        t1_cross.to_excel(xw, sheet_name="annual_vs_static_crossovers", index=False)
        t1_ph.to_excel(xw, sheet_name="ph_class_time_evolution", index=False)

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 148.0 * U.MM_TO_IN), facecolor="white")
    ax_a = fig.add_axes([0.082, 0.565, 0.365, 0.365])
    ax_b = fig.add_axes([0.628, 0.565, 0.352, 0.365])
    ax_c = fig.add_axes([0.082, 0.090, 0.365, 0.355])
    ax_d = fig.add_axes([0.578, 0.090, 0.402, 0.355])

    # ---- Panel a: Analytical reversal boundary ----
    c_rf_cen = crit[(crit["hydrology"] == "Rainfed") & (crit["rate_tier"] == "central")].sort_values("horizon_yr")
    ax_a.fill_between(c_rf_cen["horizon_yr"], 0.0, c_rf_cen["eta_ratio_crit_NC_SW"], color=U.BLUE_PALE, alpha=0.50, zorder=0)
    for r_key, col in [("optimistic", U.TEAL), ("central", U.BLUE), ("conservative", U.PLUM)]:
        d_rf = crit[(crit["hydrology"] == "Rainfed") & (crit["rate_tier"] == r_key)].sort_values("horizon_yr")
        d_c6 = crit[(crit["hydrology"] == "C6_Composite") & (crit["rate_tier"] == r_key)].sort_values("horizon_yr")
        ax_a.plot(d_rf["horizon_yr"], d_rf["eta_ratio_crit_NC_SW"], color=col, lw=1.7 if r_key == "central" else 1.15, ls="-", zorder=4)
        ax_a.plot(d_c6["horizon_yr"], d_c6["eta_ratio_crit_NC_SW"], color=col, lw=1.35 if r_key == "central" else 0.95, ls="--", zorder=4)

    ax_a.axhline(0.600, color=U.CORAL, lw=1.05, ls=":", zorder=3)
    ax_a.text(73.5, 0.580, "C4-Static (0.60)", ha="right", va="top", fontsize=5.0, color=U.CORAL, fontweight="bold")
    ax_a.axhline(0.700, color=U.TEAL_DARK, lw=1.05, ls=":", zorder=3)
    ax_a.text(73.5, 0.680, "C4-Annual (0.70)", ha="right", va="top", fontsize=5.0, color=U.TEAL_DARK, fontweight="bold")
    ax_a.text(28.0, 0.25, "Reversal regime\n(NC > SW)", fontsize=5.2, color=U.BLUE, fontweight="bold", ha="center", va="center")
    ax_a.text(3.0, 1.01, "SW > NC", fontsize=5.2, color=U.SLATE, fontweight="bold", ha="left", va="top")

    leg_a = [
        Line2D([0], [0], color=U.TEAL, lw=1.3, label="Opt. (P75)"),
        Line2D([0], [0], color=U.BLUE, lw=1.7, label="Central"),
        Line2D([0], [0], color=U.PLUM, lw=1.3, label="Cons. (P10)"),
        Line2D([0], [0], color=U.INK, lw=1.1, ls="-", label="Solid: Rainfed"),
        Line2D([0], [0], color=U.INK, lw=1.1, ls="--", label="Dash: C6 irrig."),
    ]
    ax_a.legend(handles=leg_a, loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=5.0,
                handlelength=1.25, labelspacing=0.14, frameon=True, facecolor="white", edgecolor=U.LIGHT_GRAY, framealpha=0.95)
    ax_a.set_xlim(1, 75); ax_a.set_ylim(0.0, 1.05)
    ax_a.set_xticks([1, 10, 25, 50, 75]); ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_xlabel("Evaluation horizon (yr since application)", fontsize=6.6)
    ax_a.set_ylabel("Critical ratio, \u03b7_SW / \u03b7_NC", fontsize=6.6)
    ax_a.set_title("Analytical reversal boundary (NC vs. SW)", pad=4, fontsize=7.0, fontweight="bold")
    U.add_panel_label(fig, ax_a, "a", dx_pt=-28, dy_pt=5, fontsize=8.4)

    # ---- Panel b: Crossover timing matrix across time-accounting methods ----
    specs_b = [
        ("C6_Composite", "optimistic",   "C4_Ann_Active95_Seq",     "C6 Opt., C4-Ann Active"),
        ("C6_Composite", "central",      "C4_Static_cap85",         "C6 Cen., C4-Static ref."),
        ("C6_Composite", "central",      "C4_Ann_Win5_Seq_cap100",  "C6 Cen., C4-Ann Win5"),
        ("C6_Composite", "central",      "C4_Ann_Active95_Seq",     "C6 Cen., C4-Ann Active*"),
        ("C6_Composite", "central",      "C4_Ann_Active95_DynpH",   "C6 Cen., C4-Ann Dyn-pH"),
        ("C6_Composite", "central",      "C4_Ann_FullFlux_Seq",     "C6 Cen., C4-Ann FullFlux"),
        ("C6_Composite", "central",      "C4_Ann_Active95_Relax",   "C6 Cen., C4-Ann Relax"),
        ("Rainfed",      "central",      "C4_Ann_Active95_Seq",     "Rainfed Cen., C4-Ann"),
        ("C6_Composite", "conservative", "C4_Ann_Active95_Seq",     "C6 Cons., C4-Ann Active"),
    ]
    yp = np.arange(len(specs_b), dtype=float)
    ax_b.axvline(2050, color=U.LIGHT_GRAY, lw=0.80, ls="--", zorder=1)
    ax_b.axvline(2100, color=U.SLATE, lw=0.80, ls=":", zorder=1)
    ax_b.text(2051.5, -0.58, "2050", ha="left", va="top", fontsize=5.0, color=U.SLATE)

    for idx, (hyd, rt, meth, _) in enumerate(specs_b):
        row = t1_cross[(t1_cross["hydrology"] == hyd) & (t1_cross["rate_tier"] == rt) & (t1_cross["method"] == meth)].iloc[0]
        v_nc = float(row["NC_gt_SW_cal"])
        v_nw = float(row["NW_gt_SW_cal"])
        if np.isfinite(v_nc) and np.isfinite(v_nw):
            ax_b.plot([v_nc, v_nw], [idx, idx], color=U.MUTED, lw=1.1, zorder=2)
        if np.isfinite(v_nc):
            ax_b.scatter([v_nc], [idx], s=26, marker="o", facecolor=U.BLUE, edgecolor="white", lw=0.45, zorder=4)
            if 2046 <= v_nc <= 2064:
                ax_b.text(v_nc, idx - 0.28, f"{v_nc:.0f}", ha="center", va="bottom", fontsize=5.0, color=U.BLUE, fontweight="bold")
            else:
                ax_b.text(v_nc - 2.2, idx, f"{v_nc:.0f}", ha="right", va="center", fontsize=5.0, color=U.BLUE, fontweight="bold")
        if np.isfinite(v_nw):
            ax_b.scatter([v_nw], [idx], s=24, marker="s", facecolor=U.TEAL, edgecolor="white", lw=0.45, zorder=4)
            ax_b.text(v_nw + 2.4, idx, f"{v_nw:.0f}", ha="left", va="center", fontsize=5.0, color=U.TEAL, fontweight="bold")
        else:
            ax_b.scatter([2104], [idx], s=22, marker="x", color=U.CORAL, lw=0.95, zorder=4)
            ax_b.text(2107, idx, "NW>2100", ha="left", va="center", fontsize=5.0, color=U.CORAL)

    leg_b = [
        Line2D([0], [0], marker="o", ls="", mfc=U.BLUE, mec="white", ms=4.5, label="NC > SW"),
        Line2D([0], [0], marker="s", ls="", mfc=U.TEAL, mec="white", ms=4.3, label="NW > SW"),
        Line2D([0], [0], marker="x", ls="", color=U.CORAL, ms=4.3, label="No cross \u22642100"),
    ]
    ax_b.legend(handles=leg_b, loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=5.0,
                handletextpad=0.22, labelspacing=0.14, frameon=True, facecolor="white", edgecolor=U.LIGHT_GRAY, framealpha=0.96)
    ax_b.set_yticks(yp)
    ax_b.set_yticklabels([s[3] for s in specs_b], fontsize=5.1)
    ax_b.get_yticklabels()[3].set_fontweight("bold")
    ax_b.set_ylim(len(specs_b) - 0.35, -0.75)
    ax_b.set_xlim(2020, 2132)
    ax_b.set_xticks([2030, 2050, 2075, 2100])
    ax_b.set_xlabel("Calendar year of regional rank reversal", fontsize=6.6)
    ax_b.set_title("Crossover timing across annual budgets", pad=4, fontsize=7.0, fontweight="bold")
    U.add_panel_label(fig, ax_b, "b", dx_pt=-64, dy_pt=5, fontsize=8.4)

    # ---- Panel c: Time-evolving cumulative efficiency eta_cum(t) by soil pH class ----
    ph_styles = [
        ("<5.5",    U.CORAL,     "o-", "pH < 5.5 (strongly acidic)"),
        ("5.5-6.5", U.AMBER,     "s-", "pH 5.5\u20136.5 (mod. acidic)"),
        ("6.5-7.5", U.TEAL,      "^-", "pH 6.5\u20137.5 (neutral)"),
        (">7.5",    U.BLUE,      "D-", "pH > 7.5 (alkaline)"),
    ]
    for b_lbl, col, fmt, leg_lbl in ph_styles:
        da = t1_ph[(t1_ph["method"] == "C4_Ann_Active95_Seq") & (t1_ph["ph_bin"] == b_lbl)].sort_values("horizon_yr")
        ds = t1_ph[(t1_ph["method"] == "C4_Static_cap85") & (t1_ph["ph_bin"] == b_lbl)].sort_values("horizon_yr")
        ax_c.plot(da["horizon_yr"], da["eta_cum"], fmt, color=col, lw=1.55, ms=3.0, mec="white", mew=0.35, label=leg_lbl, zorder=4)
        ax_c.axhline(float(ds["eta_cum"].iloc[-1]), color=col, lw=0.80, ls=":", alpha=0.65, zorder=2)

    ax_c.set_xscale("log")
    ax_c.set_xlim(0.9, 82)
    ax_c.set_ylim(0.15, 1.05)
    ax_c.set_xticks([1, 2, 5, 10, 25, 50, 75])
    ax_c.set_xticklabels(["1", "2", "5", "10", "25", "50", "75"])
    ax_c.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_xlabel("Years since application (log scale)", fontsize=6.6)
    ax_c.set_ylabel("Cumulative efficiency, \u03b7_cum(t)", fontsize=6.6)
    ax_c.set_title("Time-evolving efficiency (solid: annual; dot: static)", pad=4, fontsize=6.8, fontweight="bold")
    ax_c.legend(loc="lower right", fontsize=5.0, handlelength=1.25, labelspacing=0.14, frameon=True,
                facecolor="white", edgecolor=U.LIGHT_GRAY, framealpha=0.94)
    U.add_panel_label(fig, ax_c, "c", dx_pt=-28, dy_pt=5, fontsize=8.4)

    # ---- Panel d: Remaining exchangeable acidity pool depletion from t=0 to t=10 yr (Seq vs Relax) ----
    import core_engine as E
    _, arr = E.load_master_dataset()
    ph0 = arr["ph"]
    area = arr["area"]
    kin = E.make_kinetics(0.40)
    X_c6, ph_c6 = E.compute_dissolution_trajectory(ph0, arr["t_ann_k"], arr["f_ht_c6"], E.A.FIELD_RATE_SCENARIOS["central"], kin, 100.0, 15, "none")
    bud_seq = E.simulate_alkalinity_budget(X_c6, ph_c6, arr, mode="ann_active95_seq", loss_cap=1.00)
    bud_rel = E.simulate_alkalinity_budget(X_c6, ph_c6, arr, mode="ann_active95_relax", loss_cap=1.00)

    ph_masks = [
        ("<5.5",    ph0 < 5.5,                    U.CORAL, "pH < 5.5 (strongly acidic)"),
        ("5.5-6.5", (ph0 >= 5.5) & (ph0 < 6.5),   U.AMBER, "pH 5.5\u20136.5 (mod. acidic)"),
        ("6.5-7.5", (ph0 >= 6.5) & (ph0 <= 7.5),  U.TEAL,  "pH 6.5\u20137.5 (neutral)"),
    ]
    t_pts = np.arange(0, 11)
    for b_lbl, mb, col, leg_lbl in ph_masks:
        w = area[mb]
        y_seq = [float(np.average(bud_seq["exch_rem_hist"][t, mb], weights=w)) for t in t_pts]
        y_rel = [float(np.average(bud_rel["exch_rem_hist"][t, mb], weights=w)) for t in t_pts]
        ax_d.plot(t_pts, y_seq, "o-", color=col, lw=1.6, ms=3.0, mec="white", mew=0.35, label=leg_lbl, zorder=4)
        ax_d.plot(t_pts, y_rel, "--", color=col, lw=1.05, alpha=0.75, zorder=3)

    ax_d.text(3.2, 42.0, "Solid: priority sequential\nDashed: relaxation (\u03c4=2 yr)",
              fontsize=5.0, color=U.SLATE, fontweight="bold", ha="left", va="center")
    ax_d.set_xlim(-0.3, 10.4)
    ax_d.set_ylim(-2.0, 72.0)
    ax_d.set_xticks([0, 1, 2, 4, 6, 8, 10])
    ax_d.set_xlabel("Years since application (t = 0 is initial pool)", fontsize=6.6)
    ax_d.set_ylabel("Remaining exch. acidity (kmol$_c$ ha$^{-1}$)", fontsize=7.2)
    ax_d.set_title("Plow-layer exchangeable acidity depletion (C4-Annual)", pad=4, fontsize=6.8, fontweight="bold")
    ax_d.legend(loc="upper right", fontsize=5.0, handlelength=1.25, labelspacing=0.14, frameon=False)
    U.add_panel_label(fig, ax_d, "d", dx_pt=-28, dy_pt=5, fontsize=8.4)

    out_fig_dir = _CP.OUT_FIG_DIR
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    res = U.export_and_audit(
        fig,
        pdf_name="FigS7_critical_reversal_boundary.pdf",
        qa_stem="FigS7_critical_reversal_boundary",
        qa_subdir="nc_revision_qa_v2",
        run_alignment=False,
    )
    save_tif_from_png(Path(res["png"]), out_fig_dir / "Fig.S7.tif")


if __name__ == "__main__":
    main()
