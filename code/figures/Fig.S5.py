"""Supplementary Fig. 5: Kinetic model comparison (K0-K3), cross-validation diagnostics, and P80 calibration sensitivity (C8).

Panels:
  a  Observed vs LOSO-CV predicted wollastonite dissolution (n=12): K0 (lab), K1 (const f_meta), K3 (nested n_H)
  b  Prediction residual vs soil pH diagnostic: K1 negative pH bias (r=-0.65, p=0.022) neutralized by K2/K3
  c  LOSO-CV RMSE (%) & R2 across K0-K3 variants for All (n=12) and Excl. ID51 (n=11) -> justifies scenario framing
  d  Reference P80 calibration sensitivity (50-100 um): f_meta IQR scaling vs stable 75-yr national P2 potential

Exports:
  - 论文图片/FigS5_kinetic_cv_audit.pdf
  - 绘图数据/Fig.S5.xlsx
  - qa/nc_revision_qa/FigS5_kinetic_cv_audit.{png,svg}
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
sys.path.insert(0, str(HERE))

import nc_fig_utils as U  # noqa: E402


def main() -> None:
    U.apply_nc_style()

    met = pd.read_csv(_CP.OUTPUTS_DIR / "kinetics_k0_k3_loso_metrics.csv")
    pred = pd.read_csv(_CP.OUTPUTS_DIR / "kinetics_k0_k3_predictions.csv")
    p80_cal = pd.read_csv(_CP.OUTPUTS_DIR / "calibration_p80_sensitivity.csv")
    nat_prop = pd.read_csv(_CP.OUTPUTS_DIR / "calibration_national_propagation.csv")

    # Export workbook
    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.S5.xlsx", engine="openpyxl") as xw:
        met.to_excel(xw, sheet_name="K0_K3_loso_metrics", index=False)
        pred.to_excel(xw, sheet_name="K0_K3_predictions", index=False)
        p80_cal.to_excel(xw, sheet_name="p80_calibration_sensitivity", index=False)
        nat_prop.to_excel(xw, sheet_name="national_propagation", index=False)

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 138.0 * U.MM_TO_IN))
    ax_a = fig.add_axes([0.080, 0.575, 0.390, 0.355])
    ax_b = fig.add_axes([0.580, 0.575, 0.395, 0.355])
    ax_c = fig.add_axes([0.080, 0.115, 0.390, 0.335])
    ax_d = fig.add_axes([0.580, 0.115, 0.335, 0.335])

    # ---- Panel a: Observed vs LOSO-CV predicted dissolution ----
    ax_a.plot([0, 105], [0, 105], color=U.SLATE, ls="--", lw=0.85, zorder=1, label="1:1 line")
    ax_a.fill_between([0, 105], [max(0, x - 20) for x in [0, 105]], [min(105, x + 20) for x in [0, 105]],
                      color=U.PALE_BG, alpha=0.8, zorder=0)

    # Plot ALL n=12 points for K0, K1, and K3 (Plan B: report RMSE rather than negative R2)
    ax_a.scatter(pred["Measured_pct"], pred["Pred_K0_Lab"],
                 s=22, marker="^", facecolor="white", edgecolor=U.MUTED, lw=0.85, zorder=2,
                 label="K0 Lab (RMSE = 52%)")
    ax_a.scatter(pred["Measured_pct"], pred["Pred_K1_Const_fmeta"],
                 s=26, marker="o", facecolor=U.CORAL, edgecolor="white", lw=0.4, zorder=4,
                 label="K1 Const f_meta (RMSE = 35%)")
    ax_a.scatter(pred["Measured_pct"], pred["Pred_K3_Nested_nH"],
                 s=26, marker="s", facecolor=U.TEAL, edgecolor="white", lw=0.4, zorder=5,
                 label="K3 Nested n_H (RMSE = 28%)")

    # Highlight ID51 outlier cluster (1 t/ha low-dose Ji'an paddy outlier)
    is_51 = pred["ID"] == 51
    r51 = pred.loc[is_51].iloc[0]
    ax_a.scatter([r51["Measured_pct"]], [r51["Pred_K1_Const_fmeta"]],
                 s=62, marker="o", facecolor="none", edgecolor=U.CORAL, lw=1.2, zorder=6)
    ax_a.annotate("ID51\n(1 t/ha low-dose)",
                  xy=(r51["Measured_pct"] + 0.8, r51["Pred_K1_Const_fmeta"] - 4.5),
                  xytext=(5, 58), fontsize=5.1, color=U.CORAL, fontweight="bold",
                  arrowprops=dict(arrowstyle="-|>", lw=0.75, color=U.CORAL, shrinkA=1, shrinkB=2))
    ax_a.text(97, 90, "1:1", fontsize=5.4, color=U.SLATE, ha="right", va="top")

    ax_a.set_xlim(-3, 106)
    ax_a.set_ylim(-14, 108)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_xlabel("Observed dissolution (%)", fontsize=6.7)
    ax_a.set_ylabel("LOSO-CV predicted dissolution (%)", fontsize=6.7)
    ax_a.set_title("Observed vs LOSO-CV predictions (n = 12)", pad=5, fontsize=7.2, fontweight="bold")
    handles_a, labels_a = ax_a.get_legend_handles_labels()
    ax_a.legend(handles_a[1:], labels_a[1:], frameon=False, loc="lower right",
                bbox_to_anchor=(0.99, 0.01), fontsize=5.1, handletextpad=0.25, labelspacing=0.16)
    U.add_panel_label(fig, ax_a, "a", dx_pt=-28, dy_pt=6, fontsize=8.4)

    # ---- Panel b: Residual vs Soil pH diagnostic ----
    ax_b.axhline(0.0, color=U.SLATE, ls="--", lw=0.85, zorder=1)
    res_k1 = pred["Pred_K1_Const_fmeta"] - pred["Measured_pct"]
    res_k3 = pred["Pred_K3_Nested_nH"] - pred["Measured_pct"]
    ph = pred["pH_mid"].to_numpy()

    ax_b.scatter(ph, res_k1, s=26, marker="o", facecolor=U.CORAL, edgecolor="white", lw=0.4,
                 zorder=4, label="K1 const f_meta (r=\u22120.65, p=0.022)")
    ax_b.scatter(ph, res_k3, s=24, marker="s", facecolor=U.TEAL, edgecolor="white", lw=0.4,
                 zorder=5, label="K3 nested n_H (r=\u22120.14, p=0.66)")

    # OLS trend lines
    xg = np.linspace(ph.min() - 0.1, ph.max() + 0.1, 80)
    c1 = np.polyfit(ph, res_k1, 1)
    c3 = np.polyfit(ph, res_k3, 1)
    ax_b.plot(xg, np.polyval(c1, xg), color=U.CORAL, lw=1.15, zorder=3)
    ax_b.plot(xg, np.polyval(c3, xg), color=U.TEAL, lw=1.15, ls="-.", zorder=3)

    ax_b.set_xlim(4.8, 7.6)
    ax_b.set_ylim(-68, 102)
    ax_b.set_xlabel("Trial midpoint soil pH", fontsize=6.7)
    ax_b.set_ylabel("Prediction residual (Pred \u2212 Obs, %)", fontsize=6.7)
    ax_b.set_title("Residual pH structure across kinetic forms", pad=5, fontsize=7.2, fontweight="bold")
    ax_b.legend(frameon=False, loc="lower left", fontsize=5.3, handletextpad=0.25, labelspacing=0.22)
    U.add_panel_label(fig, ax_b, "b", dx_pt=-30, dy_pt=6, fontsize=8.4)

    # ---- Panel c: LOSO-CV RMSE comparison across K0-K3 ----
    order = ["K0_Lab", "K1_Const_fmeta", "K2_pH_fmeta", "K3_Nested_nH", "K3_fixed_nH_0.2", "K3_fixed_nH_0.1"]
    short = ["K0\nLab", "K1\nConst", "K2\npH-fit", "K3\nNested", "K3\nnH=0.2", "K3\nnH=0.1"]
    m_all = met.loc[met["subset"] == "All_n12"].set_index("model").loc[order]
    m_ex = met.loc[met["subset"] == "Excl_ID51_n11"].set_index("model").loc[order]

    xc = np.arange(len(order))
    w = 0.36
    b1 = ax_c.bar(xc - w / 2, m_all["RMSE_pct"], width=w, color=U.CORAL, edgecolor="white", lw=0.4,
                  label="All observations (n = 12)", zorder=3)
    b2 = ax_c.bar(xc + w / 2, m_ex["RMSE_pct"], width=w, color=U.BLUE, edgecolor="white", lw=0.4,
                  label="Excl. ID51 (n = 11; K1 r = 0.70, p = 0.017)", zorder=3)

    for i, (v1, v2) in enumerate(zip(m_all["RMSE_pct"], m_ex["RMSE_pct"])):
        ax_c.text(xc[i] - w / 2, v1 + 1.1, f"{v1:.0f}", ha="center", va="bottom", fontsize=5.2, color=U.CORAL, fontweight="bold")
        ax_c.text(xc[i] + w / 2, v2 + 1.1, f"{v2:.0f}", ha="center", va="bottom", fontsize=5.2, color=U.BLUE, fontweight="bold")

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(short, fontsize=5.6)
    ax_c.set_ylim(0, 62)
    ax_c.set_ylabel("LOSO-CV RMSE (%)", fontsize=6.7)
    ax_c.set_title("Cross-validation error (f_meta = scenario)", pad=5, fontsize=7.2, fontweight="bold")
    ax_c.legend(frameon=False, loc="upper right", fontsize=5.3, handletextpad=0.3)
    U.add_panel_label(fig, ax_c, "c", dx_pt=-28, dy_pt=6, fontsize=8.4)

    # ---- Panel d: P80 calibration sensitivity & national propagation ----
    p80 = p80_cal["calibration_p80_um"].to_numpy()
    f_med = p80_cal["f_meta_median_central"].to_numpy()
    f_p10 = p80_cal["f_meta_p10_empirical_cons"].to_numpy()
    f_p75 = p80_cal["f_meta_p75_opt"].to_numpy()

    ax_d.fill_between(p80, f_p10, f_p75, color=U.TEAL_PALE, alpha=0.85, zorder=1, label="f_meta p10\u2013p75 band")
    ax_d.plot(p80, f_med, "o-", color=U.TEAL, lw=1.4, ms=4.5, zorder=3, label="Median f_meta")
    ax_d.axvline(75.0, color=U.MUTED, ls=":", lw=0.85, zorder=2)

    ax_d.set_xlim(45, 105)
    ax_d.set_ylim(0.0, 0.190)
    ax_d.set_yticks([0.00, 0.04, 0.08, 0.12, 0.16])
    ax_d.set_xticks([50, 58, 75, 100])
    ax_d.set_xlabel("Assumed trial reference P80 (\u03bcm)", fontsize=6.7)
    ax_d.set_ylabel("Inferred field factor f_meta", fontsize=6.7, color=U.TEAL)
    ax_d.tick_params(axis="y", labelcolor=U.TEAL)

    # Secondary axis: national 75-yr Pathway 2 central & p10 potential (Gt CO2)
    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(True)
    ax_d2.spines["right"].set_color(U.PLUM)

    p2_c = nat_prop[(nat_prop["pathway"] == "Pathway_2") & (nat_prop["rate_tier"] == "Central_median")].sort_values("calibration_p80_um")
    p2_l = nat_prop[(nat_prop["pathway"] == "Pathway_2") & (nat_prop["rate_tier"] == "Conservative_p10")].sort_values("calibration_p80_um")
    ax_d2.plot(p2_c["calibration_p80_um"], p2_c["potential_gt_co2"], "s--", color=U.PLUM, lw=1.25, ms=4.2,
               zorder=4, label="75-yr P2 central (Gt)")
    ax_d2.plot(p2_l["calibration_p80_um"], p2_l["potential_gt_co2"], "d:", color=U.AMBER, lw=1.15, ms=4.0,
               zorder=4, label="75-yr P2 p10 (Gt)")
    ax_d2.set_ylim(0.65, 0.94)
    ax_d2.set_yticks([0.70, 0.75, 0.80, 0.85, 0.90])
    ax_d2.set_ylabel("National 75-yr P2 CDR (Gt CO2)", fontsize=6.5, color=U.PLUM)
    ax_d2.tick_params(axis="y", labelsize=5.9, colors=U.PLUM)

    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", fontsize=5.1,
                handletextpad=0.25, labelspacing=0.16)
    ax_d.set_title("P80 assumption vs national potential", pad=7, fontsize=7.2, fontweight="bold")
    U.add_panel_label(fig, ax_d, "d", dx_pt=-30, dy_pt=6, fontsize=8.4)

    U.export_and_audit(
        fig,
        pdf_name="FigS5_kinetic_cv_audit.pdf",
        qa_stem="FigS5_kinetic_cv_audit",
        run_alignment=False,
    )


if __name__ == "__main__":
    main()
