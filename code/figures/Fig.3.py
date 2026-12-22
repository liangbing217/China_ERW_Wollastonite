"""Nature Communications Fig. 3 (Revised): Cropland hydrology, rainfed/C6 pairing, M0 saturation, and carbon-fate tendency.

Core claim (Act 2 / C6 & C9): Cropland water management (dominant classes: 15% paddy, 46% irrigated
upland, 39% rainfed; grid-fractional shares in caption/Fig. S7) dramatically lifts northern
percolation flux (NC 28->143, NW 29->181 mm yr-1) while modestly increasing Year-1 dissolution
(NC 9.0->11.2%, NW 7.2->12.1%). PHREEQC v3.8.6 static M0 calcite saturation screening in buffered
pH vs mobile porewater Delta Ca space—combined with native soil CaCO3 (>=1%) and C6 percolation
(>=150 mm yr-1)—partitions China's croplands into calcite-prone (52%), transitional/pCO2-sensitive
(22%), and DIC-transport-prone (27%) tendency zones.

Revised NC reading order (180 mm x 162 mm):
  a  Compact background China map: Dominant cropland hydrologic regimes (dominant-class area shares
     only; fractional shares in caption/Fig. S7; saved canvas goes to hero phase diagram c)
  b  Paired Rainfed -> C6 (irrig. + paddy) shift dumbbells with ONE shared scenario legend at top
     (left: percolation flux; right: Year-1 dissolution), highlighting NC and NW only
  c  Hero enlarged PHREEQC static M0 calcite saturation phase space: low-alpha grid scatter, bold
     SI = 0 contour + 0.3-3% pCO2 band, three hydrologic regime medians with unified IQR legend
  d  Joint carbon-fate tendency map (M0 + C6) keeping "tendency" framing and concise screening rule
     showing how native CaCO3 and C6 percolation complement static M0 saturation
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
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent
ROOT = _CP.ROOT
DATA = _CP.DATA_DIR
sys.path.insert(0, str(HERE))

import china_map as CM  # noqa: E402
import nc_fig_utils as U  # noqa: E402


def main() -> None:
    U.apply_nc_style()

    grid = pd.read_csv(_CP.OUTPUTS_DIR / "c6_c9_grid.csv")
    reg = pd.read_csv(_CP.OUTPUTS_DIR / "c6_c9_regional_summary.csv")
    pq = pd.read_csv(_CP.OUTPUTS_DIR / "phreeqc_m0_lookup.csv")

    reg6 = reg[reg["region"] != "China (All)"].reset_index(drop=True)
    cn = reg[reg["region"] == "China (All)"].iloc[0]

    reg_out = reg.copy()
    reg_out["diss_1yr_rel_shift_pct"] = (
        (reg_out["diss_1yr_c6_pct"] - reg_out["diss_1yr_rainfed_pct"])
        / np.maximum(reg_out["diss_1yr_rainfed_pct"], 1e-9) * 100.0
    )
    reg_out["q_perc_abs_shift_mm"] = reg_out["q_perc_c6_mm"] - reg_out["q_perc_rainfed_mm"]

    # Visualization rule (revised 2026-12-14): Paddy-rich (>=15% paddy area; above China mean 12.7%),
    # otherwise majority Irrigated non-paddy (>=50%), else Rainfed non-paddy.
    # Note: All C6 hydrological calculations use continuous sub-grid shares (12.7% / 40.7% / 46.6%).
    f_pad = grid["f_paddy"].to_numpy(float)
    f_irr_np = grid["f_irrig_upland"].to_numpy(float)
    regime_code = np.where(
        f_pad >= 0.15, 2,
        np.where(f_irr_np >= 0.50, 1, 0),
    )
    raw_ph = grid["ph_buffered_post"].to_numpy(float)
    raw_dca = grid["dca_mobile_c6_mmol_l"].to_numpy(float)

    q_rows = []
    for code, rlbl in [(2, "Paddy-rich (>=15%)"), (1, "Irrigated non-paddy (>=50%)"), (0, "Rainfed non-paddy")]:
        m = regime_code == code
        p25, p50, p75 = np.percentile(raw_ph[m], [25, 50, 75])
        c25, c50, c75 = np.percentile(raw_dca[m], [25, 50, 75])
        q_rows.append({
            "regime": rlbl,
            "n_grids": int(m.sum()),
            "n_dca_clipped_gt48": int((raw_dca[m] > 48.0).sum()),
            "ph_q25": float(p25),
            "ph_median": float(p50),
            "ph_q75": float(p75),
            "dca_q25_mmol_l": float(c25),
            "dca_median_mmol_l": float(c50),
            "dca_q75_mmol_l": float(c75),
        })
    q_df = pd.DataFrame(q_rows)

    w_all = grid["cropland_ha"].to_numpy(float)
    dom_paddy_pct = float(w_all[regime_code == 2].sum() / w_all.sum() * 100.0)
    dom_irrig_pct = float(w_all[regime_code == 1].sum() / w_all.sum() * 100.0)
    dom_rain_pct = float(w_all[regime_code == 0].sum() / w_all.sum() * 100.0)
    regime_share_df = pd.DataFrame([
        {"regime": "Paddy-rich (>=15%)", "dominant_map_area_pct": dom_paddy_pct, "grid_fractional_area_pct": float(cn["paddy_pct"]), "n_grids": int((regime_code == 2).sum())},
        {"regime": "Irrigated non-paddy (>=50%)", "dominant_map_area_pct": dom_irrig_pct, "grid_fractional_area_pct": float(cn["irrig_upland_pct"]), "n_grids": int((regime_code == 1).sum())},
        {"regime": "Rainfed non-paddy", "dominant_map_area_pct": dom_rain_pct, "grid_fractional_area_pct": float(cn["rainfed_pct"]), "n_grids": int((regime_code == 0).sum())},
    ])

    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.3.xlsx", engine="openpyxl") as xw:
        grid.to_excel(xw, sheet_name="c6_c9_grid", index=False)
        reg_out.to_excel(xw, sheet_name="c6_c9_regional", index=False)
        regime_share_df.to_excel(xw, sheet_name="regime_dom_vs_frac_shares", index=False)
        q_df.to_excel(xw, sheet_name="regime_median_q1_q3", index=False)
        pq.to_excel(xw, sheet_name="phreeqc_m0_lookup", index=False)

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 162.0 * U.MM_TO_IN), facecolor="white")

    # Top row (Inputs -> Paired Hydrologic Shift): strictly aligned y-bounds
    #   a: Compact hydrologic regime map | b1 & b2: Paired Rainfed->C6 dumbbells with shared legend
    ax_a = fig.add_axes([0.015, 0.560, 0.425, 0.368])
    ax_b1 = fig.add_axes([0.528, 0.560, 0.205, 0.368])
    ax_b2 = fig.add_axes([0.768, 0.560, 0.205, 0.368])

    # Bottom row (Static Saturation Screening -> Joint Tendency Zones): strictly aligned y-bounds
    #   c: HERO enlarged PHREEQC M0 phase diagram | d: Joint carbon-fate tendency map
    ax_c = fig.add_axes([0.075, 0.080, 0.445, 0.388])
    ax_d = fig.add_axes([0.545, 0.080, 0.440, 0.388])

    # ------------------------------------------------------------------
    # Panel a: Compact hydrologic regimes background map (dominant class % only)
    # ------------------------------------------------------------------
    c_rain, c_irrig, c_paddy = "#dfb065", "#6ba0ce", U.TEAL
    cmap_a = ListedColormap([c_rain, c_irrig, c_paddy])
    norm_a = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap_a.N)

    CM.plot_china_nc_map(
        ax_a,
        grid["lon"].to_numpy(float),
        grid["lat"].to_numpy(float),
        regime_code,
        cmap=cmap_a,
        norm=norm_a,
        clip=False,
        prov_lw=0.20,
        prov_color="#b5bec7",
        prov_alpha=0.80,
        country_lw=0.46,
        dash_lw=0.64,
    )
    ax_a.set_title("Dominant cropland hydrologic regimes", pad=4, fontsize=7.5)
    U.add_panel_label(fig, ax_a, "a", dx_pt=-4, dy_pt=5)

    leg_a = [
        Patch(facecolor=c_paddy, edgecolor="none", label=f"Paddy-rich \u226515% ({dom_paddy_pct:.0f}%)"),
        Patch(facecolor=c_irrig, edgecolor="none", label=f"Irrig. non-paddy \u226550% ({dom_irrig_pct:.0f}%)"),
        Patch(facecolor=c_rain, edgecolor="none", label=f"Rainfed non-paddy ({dom_rain_pct:.0f}%)"),
    ]
    ax_a.legend(handles=leg_a, loc="lower left", bbox_to_anchor=(0.00, 0.04),
                fontsize=5.35, handlelength=0.90, labelspacing=0.20, frameon=False)

    # ------------------------------------------------------------------
    # Panel b: Paired Rainfed -> C6 dumbbells with ONE shared scenario legend
    # ------------------------------------------------------------------
    y_r = np.arange(len(reg6), dtype=float)
    q_rf = reg6["q_perc_rainfed_mm"].to_numpy(float)
    q_c6 = reg6["q_perc_c6_mm"].to_numpy(float)
    d1_rf = reg6["diss_1yr_rainfed_pct"].to_numpy(float)
    d1_c6 = reg6["diss_1yr_c6_pct"].to_numpy(float)

    # Shared neutral-ink scenario legend centered above b1 & b2
    leg_b = [
        Line2D([0], [0], marker="o", ls="", mfc="white", mec=U.INK, mew=1.15, ms=4.8, label="Rainfed baseline"),
        Line2D([0], [0], marker="o", ls="", mfc=U.INK, mec="white", mew=0.5, ms=5.2, label="C6 (irrig. + paddy)"),
    ]
    fig.legend(
        handles=leg_b, loc="center", bbox_to_anchor=(0.752, 0.975), ncol=2,
        fontsize=5.6, handletextpad=0.30, columnspacing=0.95, frameon=False,
    )

    # b1: Percolation flux shift (mm/yr)
    for i in range(len(y_r)):
        hero = i in (4, 5)
        ax_b1.plot([q_rf[i], q_c6[i]], [y_r[i], y_r[i]], color=U.BLUE if hero else U.BLUE_LIGHT,
                   lw=2.1 if hero else 1.4, zorder=2)
    ax_b1.scatter(q_rf, y_r, s=26, facecolor="white", edgecolor=U.BLUE, lw=1.15, zorder=3)
    ax_b1.scatter(q_c6, y_r, s=30, facecolor=U.BLUE, edgecolor="white", lw=0.45, zorder=4)

    # Annotate ALL 6 regions cleanly: SW/SC/EC to the left of open circle; NE/NC/NW to the right of filled circle
    for i in range(len(y_r)):
        hero = i in (4, 5)
        lbl = f"{q_rf[i]:.0f}\u2192{q_c6[i]:.0f}"
        if i in (0, 1, 2):
            ax_b1.text(q_rf[i] - 18, y_r[i], lbl, va="center", ha="right",
                       fontsize=5.2, color=U.SLATE, fontweight="regular")
        else:
            ax_b1.text(q_c6[i] + 18, y_r[i], lbl, va="center", ha="left",
                       fontsize=5.45 if hero else 5.2,
                       color=U.BLUE if hero else U.SLATE,
                       fontweight="bold" if hero else "regular")

    ax_b1.set_yticks(y_r)
    ax_b1.set_yticklabels(reg6["reg_short"].tolist(), fontsize=6.4, fontweight="bold")
    ax_b1.invert_yaxis()
    ax_b1.set_xlim(0, 480)
    ax_b1.set_xticks([0, 200, 400])
    ax_b1.set_xlabel("Percolation (mm yr$^{-1}$)", fontsize=7.25, labelpad=2.5)
    ax_b1.set_title("Percolation shift", pad=4, fontsize=7.2)
    U.add_panel_label(fig, ax_b1, "b", dx_pt=-24, dy_pt=5)

    # b2: Year-1 dissolution shift (%)
    for i in range(len(y_r)):
        hero = i in (4, 5)
        ax_b2.plot([d1_rf[i], d1_c6[i]], [y_r[i], y_r[i]], color=U.CORAL if hero else U.CORAL_LIGHT,
                   lw=2.1 if hero else 1.4, zorder=2)
    ax_b2.scatter(d1_rf, y_r, s=26, facecolor="white", edgecolor=U.CORAL, lw=1.15, zorder=3)
    ax_b2.scatter(d1_c6, y_r, s=30, facecolor=U.CORAL, edgecolor="white", lw=0.45, zorder=4)

    for i in range(len(y_r)):
        hero = i in (4, 5)
        lbl = f"{d1_rf[i]:.1f}\u2192{d1_c6[i]:.1f}%"
        if i in (0, 1, 2):
            ax_b2.text(d1_rf[i] - 2.6, y_r[i], lbl, va="center", ha="right",
                       fontsize=5.2, color=U.SLATE, fontweight="regular")
        else:
            ax_b2.text(d1_c6[i] + 2.8, y_r[i], lbl, va="center", ha="left",
                       fontsize=5.45 if hero else 5.2,
                       color=U.CORAL if hero else U.SLATE,
                       fontweight="bold" if hero else "regular")

    ax_b2.set_yticks(y_r)
    ax_b2.set_yticklabels([])
    ax_b2.invert_yaxis()
    ax_b2.set_xlim(0, 68)
    ax_b2.set_xticks([0, 20, 40, 60])
    ax_b2.set_xlabel("Year-1 dissolved (%)", fontsize=7.25, labelpad=2.5)
    ax_b2.set_title("Dissolution shift", pad=4, fontsize=7.2)

    # ------------------------------------------------------------------
    # Panel c: HERO ENLARGED PHREEQC v3.8.6 Static M0 Calcite Saturation Phase Space
    # ------------------------------------------------------------------
    c_dic, c_trn, c_carb = "#215587", "#e3b34c", "#588b5e"
    sub_c = pq[(pq["T_C"] == 15.0) & (pq["log_pCO2"] == -2.0)].pivot(index="dCa_mM", columns="pH_eff", values="si_calcite")
    sub_lo = pq[(pq["T_C"] == 15.0) & (pq["log_pCO2"] == -2.5)].pivot(index="dCa_mM", columns="pH_eff", values="si_calcite")
    sub_hi = pq[(pq["T_C"] == 15.0) & (pq["log_pCO2"] == -1.5)].pivot(index="dCa_mM", columns="pH_eff", values="si_calcite")

    ph_ax = sub_c.columns.to_numpy(float)
    ca_ax = sub_c.index.to_numpy(float)
    log_ca_ax = np.log10(ca_ax)
    ph_fine = np.linspace(ph_ax.min(), ph_ax.max(), 220)
    log_ca_fine = np.linspace(log_ca_ax.min(), log_ca_ax.max(), 220)
    X_ph, L_ca = np.meshgrid(ph_fine, log_ca_fine)
    Y_ca = 10.0 ** L_ca
    pts = np.column_stack([L_ca.ravel(), X_ph.ravel()])

    Z_c = RegularGridInterpolator((log_ca_ax, ph_ax), sub_c.to_numpy(float))(pts).reshape(X_ph.shape)
    Z_lo = RegularGridInterpolator((log_ca_ax, ph_ax), sub_lo.to_numpy(float))(pts).reshape(X_ph.shape)
    Z_hi = RegularGridInterpolator((log_ca_ax, ph_ax), sub_hi.to_numpy(float))(pts).reshape(X_ph.shape)

    ax_c.contourf(X_ph, Y_ca, Z_c, levels=[-10.0, 0.0, 10.0], colors=["#eff5fb", "#fcf5ec"], zorder=0)
    in_band = ((Z_hi >= 0.0) & (Z_lo <= 0.0)).astype(float)
    ax_c.contourf(X_ph, Y_ca, in_band, levels=[0.5, 1.5], colors=["#d6dee6"], alpha=0.58, zorder=1)
    ax_c.contour(X_ph, Y_ca, Z_c, levels=[0.0], colors=[U.INK], linewidths=1.6, zorder=3)
    ax_c.contour(X_ph, Y_ca, Z_lo, levels=[0.0], colors=[U.SLATE], linewidths=0.85, linestyles="--", zorder=2)
    ax_c.contour(X_ph, Y_ca, Z_hi, levels=[0.0], colors=[U.SLATE], linewidths=0.85, linestyles=":", zorder=2)
    ax_c.text(6.98, 0.25, "3%", fontsize=5.0, color=U.SLATE, ha="right", va="bottom")
    ax_c.text(7.82, 0.25, "0.3%", fontsize=5.0, color=U.SLATE, ha="left", va="bottom")

    g_ph_plot = np.clip(raw_ph, 4.55, 8.45)
    g_dca_plot = np.clip(raw_dca, 0.25, 48.0)

    regime_specs = [
        (2, c_paddy, "Paddy-rich"),
        (1, c_irrig, "Irrig. non-paddy"),
        (0, c_rain, "Rainfed non-paddy"),
    ]
    # Reduced grid scatter opacity so SI=0 boundary, pCO2 band, and regime medians dominate
    for code, col, _ in regime_specs:
        m = regime_code == code
        ax_c.scatter(g_ph_plot[m], g_dca_plot[m], s=3.6, c=col, alpha=0.085, edgecolors="none", rasterized=True, zorder=2)

    for code, col, _ in regime_specs:
        m = regime_code == code
        ph_q25, ph_q50, ph_q75 = np.percentile(raw_ph[m], [25, 50, 75])
        ca_q25, ca_q50, ca_q75 = np.percentile(raw_dca[m], [25, 50, 75])
        ax_c.plot([ph_q25, ph_q75], [ca_q50, ca_q50], color=col, lw=1.8, zorder=5)
        ax_c.plot([ph_q50, ph_q50], [ca_q25, ca_q75], color=col, lw=1.8, zorder=5)
        ax_c.scatter([ph_q50], [ca_q50], s=44, facecolor=col, edgecolor="white", lw=0.9, zorder=6)

    ax_c.text(4.62, 0.27, "Calcite undersaturated\n(SI < 0)", fontsize=5.5, color=c_dic,
              va="bottom", ha="left", fontweight="bold")
    ax_c.text(8.42, 1.15, "Calcite SI > 0\n(static tendency)", fontsize=5.4, color=c_carb,
              va="bottom", ha="right", fontweight="bold")

    # Unified IQR crossbar entry + concise regime medians + SI/pCO2 boundary legend
    leg_c = [
        Line2D([0], [0], color=U.INK, lw=1.6, label="SI = 0 (1% pCO2)"),
        Line2D([0], [0], color=U.SLATE, lw=0.80, ls="--", label="0.3\u20133% pCO2 shift"),
        Line2D([0], [0], marker="o", ls="-", lw=1.5, color=U.SLATE, mfc=U.SLATE, mec="white", ms=4.5, label="Crossbars: Median [Q1\u2013Q3]"),
        Line2D([0], [0], marker="o", ls="", mfc=c_paddy, mec="white", ms=5.0, label="Paddy-rich median"),
        Line2D([0], [0], marker="o", ls="", mfc=c_irrig, mec="white", ms=5.0, label="Irrig. non-paddy median"),
        Line2D([0], [0], marker="o", ls="", mfc=c_rain, mec="white", ms=5.0, label="Rainfed non-paddy median"),
    ]
    ax_c.legend(handles=leg_c, loc="upper left", bbox_to_anchor=(0.01, 0.99),
                fontsize=5.05, handlelength=1.10, labelspacing=0.17, frameon=True,
                facecolor="white", edgecolor=U.LIGHT_GRAY, framealpha=0.94)

    ax_c.set_yscale("log")
    ax_c.set_xlim(4.5, 8.5)
    ax_c.set_ylim(0.20, 58.0)
    ax_c.set_xticks([4.5, 5.5, 6.5, 7.5, 8.5])
    ax_c.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20, 50])
    ax_c.set_yticklabels(["0.2", "0.5", "1", "2", "5", "10", "20", "50"])
    ax_c.set_xlabel("Buffered post-ERW plow-layer pH", fontsize=7.0, labelpad=2.5)
    ax_c.set_ylabel("Mobile porewater \u0394Ca (mmol L$^{-1}$)", fontsize=7.3)
    ax_c.set_title("PHREEQC static M0 saturation screening", pad=4, fontsize=7.5)
    U.add_panel_label(fig, ax_c, "c", dx_pt=-28, dy_pt=5)

    # ------------------------------------------------------------------
    # Panel d: Joint Carbon-Fate Tendency Map (M0 SI + native CaCO3 + C6 percolation)
    # ------------------------------------------------------------------
    cmap_d = ListedColormap([c_dic, c_trn, c_carb])
    norm_d = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap_d.N)

    CM.plot_china_nc_map(
        ax_d,
        grid["lon"].to_numpy(float),
        grid["lat"].to_numpy(float),
        grid["pathway_zone_code"].to_numpy(int),
        cmap=cmap_d,
        norm=norm_d,
        clip=False,
        prov_lw=0.20,
        prov_color="#b5bec7",
        prov_alpha=0.80,
        country_lw=0.46,
        dash_lw=0.64,
    )
    ax_d.set_title("Joint carbon-fate tendency (M0 + C6)", pad=11, fontsize=7.5)
    U.add_panel_label(fig, ax_d, "d", dx_pt=-4, dy_pt=5)

    # Concise rule note placed cleanly above map border (zero border crossing)
    ax_d.text(
        0.50, 1.012,
        "Rule: M0 SI + native CaCO3 (\u22651%) + C6 Q (\u2265150 mm/yr)",
        transform=ax_d.transAxes, fontsize=5.15, color=U.SLATE, va="bottom", ha="center",
    )

    leg_d = [
        Patch(facecolor=c_carb, edgecolor="none", label=f"Calcite-prone ({cn['zone_carb_pct']:.0f}% area)"),
        Patch(facecolor=c_trn, edgecolor="none", label=f"Transitional / pCO2 ({cn['zone_trans_pct']:.0f}% area)"),
        Patch(facecolor=c_dic, edgecolor="none", label=f"DIC-transport prone ({cn['zone_dic_pct']:.0f}% area)"),
    ]
    ax_d.legend(handles=leg_d, loc="lower left", bbox_to_anchor=(0.00, 0.03),
                fontsize=5.45, handlelength=0.90, labelspacing=0.20, frameon=False)

    U.export_and_audit(
        fig,
        pdf_name="Fig3_hydrology_carbon_fate_NC_rev.pdf",
        qa_stem="Fig3_hydrology_carbon_fate_NC_rev",
        exclude_axes=[ax_b2],
        row_groups=[["a", "b"], ["c", "d"]],
        run_alignment=True,
    )


if __name__ == "__main__":
    main()
