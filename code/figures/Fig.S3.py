"""Supplementary Fig. 3 (Revised): Four-panel equation-rich modeling workflow & epistemic architecture.

Retains the clean 4-panel (a-d) architecture with core kinetic, alkalinity-fate, and carbon-accounting
equations, fully updated to the locked Nature Communications framework:
  a  Spatial inputs (0.5 deg: CACD/WDPA, HWSD CEC/BSAT/CaCO3, Yu2022 N, crop Ca, SoilTemp/ERA5,
     3-class paddy/irrigated/rainfed sub-grid hydrology, 15 mines, MEE 2022 grid EF) & empirical roles
     (meta-analysis, scenario f_meta inversion, Su2026 parameter constraints, te Pas 2023 external check)
  b  Hydro-kinetics (4 shrinking-sphere equations + C6 3-class hydrology & Q_perc) + C4 mechanistic
     alkalinity-fate equation (exchange acidity + N nitrification + crop Ca) + PHREEQC static M0 screening
  c  Carbon accounting (NCDR = UWP_p * eta_eff * X_diss - E_LCA; P1=526.0, P2=262.9 kg CO2/t),
     4-stage LCA & Cost (W694, Bond Wi=9.18 -> 9.53 kWh/t at 100 um, road haul, S1-S4, MRV),
     and 3 quantified output blocks (soil-zone 0.59-0.71 Gt, cost/econ 0.47 Gt, M0xL 0.55-0.57 / 0.64-0.68 Gt)
  d  Multi-horizon optimization (1-75 yr), sensitivity/uncertainty, and physical/supply limits
     (dominant constraints, D1-D3 40.29 Mt & 0.60 Mt/yr caps, GB 15618 scenario limits, WDPA)

Exports:
  - 论文图片/FigS3_framework_NC_rev.pdf (original FigS3_framework.pdf untouched)
  - 绘图数据/Fig.S3.xlsx
  - qa/nc_revision_qa_v2/FigS3_framework_NC_rev.{png,svg}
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = _CP.ROOT
sys.path.insert(0, str(HERE))

import nc_fig_utils as U  # noqa: E402


def _box(ax, x, y, w, h, fc="white", ec=U.INK, lw=0.85, rad=0.010, zorder=2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    ))


def _arrow(ax, p0, p1, col=U.INK, lw=1.05, ms=9.5, zorder=6):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=ms,
        linewidth=lw, color=col, shrinkA=0, shrinkB=0, zorder=zorder,
    ))


def _badge(ax, x_right, y_top, text, fc, tc="white"):
    bw = 0.0112 * len(text) + 0.012
    bh = 0.034
    _box(ax, x_right - bw, y_top - bh, bw, bh, fc=fc, ec="none", lw=0, rad=0.006, zorder=4)
    ax.text(x_right - bw / 2.0, y_top - bh / 2.0, text, ha="center", va="center",
            fontsize=5.2, fontweight="bold", color=tc, zorder=5)


def main() -> None:
    U.apply_nc_style()

    wf_rows = [
        ("Panel a", "L / V", "Spatial inputs & empirical evidence roles",
         "2,459 grids (168.9 Mha; CACD + WDPA); HWSD v2.0 (pH, CEC, BSAT, CaCO3, phi) + Yu2022 5 km N + crop Ca; "
         "SoilTemp + ERA5-Land + sub-grid hydrology (Paddy 13%, Irrigated upland 41%, Rainfed 47%); 15 mines (383 MNR deposits) + MEE 2022 grid EF; "
         "Meta-analysis (24 studies, 30 clusters, 310 ES); Rate inversion (n=12, f_meta=0.0805 scenario bound); Su2026 parameter constraints; te Pas 2023 external column comparison",
         "Fig. 1, 2d, S1, S2, S4, S5, Tables S1-S6"),
        ("Panel b", "B + M1 + M0", "Hydro-kinetics, C6 hydrology & C4 alkalinity fate",
         "128-bin shrinking-sphere kinetics with C6 3-class paddy/irrigated/rainfed f(theta,T) and Q_perc; "
         "C4 mechanistic alkalinity-fate budget eta_eff = clip(1 - (S_exch + S_Nfert + S_cropCa)/Alk_rel, 0, 1); "
         "PHREEQC v3.8.6 static M0 calcite SI screening (648 runs, 0.3-3% pCO2) + CaCO3 + Q_perc -> tendency zones only (no dynamic flux)",
         "Fig. 2, 3, S6, S7, S8, Tables S7-S8"),
        ("Panel c", "B + M1", "Carbon accounting, 4-stage LCA & cost",
         "NCDR(t) = UWP_p * eta_eff * X_diss(t) - E_LCA (Ideal UWP: P1 = 526.0, P2 = 262.9 kg CO2/t W694); "
         "4-stage LCA (Mining, Crushing 3.25 + Bond grinding 6.28 = 9.53 kWh/t at 100 um [Wi=9.18], Road haul tortuosity 1.25, Spreading S1-S4) + 5-tier ore prices + GRI/Frontier MRV; "
         "Outputs: Acidity-adj. 0.59-0.71 Gt, Econ <=$200/t 0.47 Gt, M0xL downstream 0.55-0.57 Gt (C4) / 0.64-0.68 Gt (SP2)",
         "Fig. 4, 5, S8d, S9-S13, Tables S4, S9-S10"),
        ("Panel d", "B + M1 + L", "Multi-horizon deployment, sensitivity & hard limits",
         "Optimal P80 coarsening (1-75 yr) & dynamic pH M1-M3 (NC > SW at 2058-2060 central; no crossing under conservative rate); "
         "f_meta/moisture/4-irrigation/price/MRV/dual-layer MC (n=1,000); Dominant constraints & 31-province ledger; "
         "D1-D3 reserve cap (40.29 Mt -> 9.59 Mt CO2 [75-yr], matched 2050 NE+NC 70.1% -> 85.2%) & 0.60 Mt/yr USGS MCS 2026 output (2.32 Mt to 2050); "
         "GB 15618-2018 scenario rock limits (CNEMC background; te Pas 2023 Ni=20 mg/kg ref.) & WDPA exclusion (0.7%)",
         "Fig. 4-6, S10, S14, S15, Tables S9-S12"),
    ]
    wf_df = pd.DataFrame(wf_rows, columns=["panel", "epistemic_class", "title", "core_components", "linked_figures"])

    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.S3.xlsx", engine="openpyxl") as xw:
        wf_df.to_excel(xw, sheet_name="workflow_epistemic_ledger", index=False)

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 136.0 * U.MM_TO_IN), facecolor="white")
    ax = fig.add_axes([0.004, 0.004, 0.992, 0.992], xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    ax.axis("off")

    # ==================================================================
    # Layout coordinates (4 panels a-d + bottom epistemic legend bar)
    # ==================================================================
    ra = (0.022, 0.565, 0.488, 0.975)  # x0, y0, x1, y1
    rb = (0.518, 0.565, 0.988, 0.975)
    rc = (0.022, 0.088, 0.628, 0.525)
    rd = (0.658, 0.088, 0.988, 0.525)

    for rect in (ra, rb, rc, rd):
        _box(ax, rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1], fc="white", ec=U.INK, lw=0.85, rad=0.008)

    # Panel letters outside top-left corners (matching NC & uploaded 4-panel style)
    ax.text(ra[0] - 0.016, ra[3] + 0.002, "a", fontsize=8.8, fontweight="bold", ha="left", va="top", color=U.INK)
    ax.text(rb[0] - 0.016, rb[3] + 0.002, "b", fontsize=8.8, fontweight="bold", ha="left", va="top", color=U.INK)
    ax.text(rc[0] - 0.016, rc[3] + 0.002, "c", fontsize=8.8, fontweight="bold", ha="left", va="top", color=U.INK)
    ax.text(rd[0] - 0.016, rd[3] + 0.002, "d", fontsize=8.8, fontweight="bold", ha="left", va="top", color=U.INK)

    # ==================================================================
    # Panel a: Spatial inputs & empirical evidence roles
    # ==================================================================
    ax.text(ra[0] + 0.012, ra[3] - 0.016, "Spatial inputs & empirical evidence roles",
            fontsize=7.3, fontweight="bold", ha="left", va="top", color=U.INK)
    _badge(ax, ra[2] - 0.010, ra[3] - 0.010, "L / V", U.CORAL)

    ax.text(ra[0] + 0.014, ra[3] - 0.058,
            "Spatial inputs (0.5\u00b0; 2,459 grids; 168.9 Mha)",
            fontsize=5.7, fontweight="bold", ha="left", va="top", color=U.INK, zorder=3)
    ax.text(ra[0] + 0.014, ra[3] - 0.084,
            "1. Cropland & protected areas: CACD + WDPA 2024 (0.7% excl.)\n"
            "2. Soil & N acidity: HWSD v2.0 (pH, CEC, BSAT, CaCO3, \u03c6),\n"
            "    Yu et al. (2022) 5 km N fertilizer & FAOSTAT crop Ca\n"
            "3. Climate & 3-class hydrology: SoilTemp + ERA5-Land (\u03b8, T);\n"
            "    Paddy (APRA500, 13%), Irrig. (CIrrMap250, 41%), Rainfed (47%)*\n"
            "4. Supply & cost: 15 mines (383 deposits, W694), MEE 2022\n"
            "    provincial grid EF (0.107\u20130.725 kg/kWh), 5-tier prices & MRV",
            fontsize=5.55, ha="left", va="top", color=U.INK, linespacing=1.42, zorder=3)

    # Empirical roles inner tint card
    _box(ax, ra[0] + 0.012, ra[1] + 0.014, (ra[2] - ra[0]) - 0.024, 0.104,
         fc=U.CORAL_PALE, ec=U.CORAL_LIGHT, lw=0.65, rad=0.007, zorder=2.5)
    ax.text(ra[0] + 0.022, ra[1] + 0.109,
            "Empirical evidence roles (Meta-analysis & column checks)",
            fontsize=5.5, fontweight="bold", ha="left", va="top", color=U.CORAL, zorder=3.5)
    ax.text(ra[0] + 0.022, ra[1] + 0.085,
            "\u2022 Meta synthesis (L): 24 studies, 30 clusters, 310 ES (SIC +118.5%)\n"
            "\u2022 Rate inversion (L, n=12): f_meta = 0.0805 (P10\u2013P75: 0.023\u20130.129; LOSO R\u00b2<0)\n"
            "\u2022 Benchmarks (V): Su et al. (2026) parameter constraints; te Pas (2023) ext. check",
            fontsize=5.25, ha="left", va="top", color=U.INK, linespacing=1.34, zorder=3.5)

    # ==================================================================
    # Panel b: Hydro-kinetics, C6 hydrology & C4 alkalinity fate
    # ==================================================================
    ax.text(rb[0] + 0.012, rb[3] - 0.016, "Hydro-kinetics, C6 hydrology & C4 alkalinity fate",
            fontsize=7.1, fontweight="bold", ha="left", va="top", color=U.INK)
    _badge(ax, rb[2] - 0.010, rb[3] - 0.010, "B+M1+M0", U.TEAL)

    # Upper block: shrinking-sphere kinetics + C6 3-class hydrology
    ax.text(rb[0] + 0.012, rb[3] - 0.060,
            "Hydro-kinetic inputs",
            fontsize=5.55, fontweight="bold", ha="left", va="top", color=U.INK, zorder=3)
    ax.text(rb[0] + 0.012, rb[3] - 0.084,
            "\u2022 Paddy / Irrig. / Rainfed\n"
            "\u2022 Monthly \u03b8_m, T_m & pH\n"
            "\u2022 Scenario f_meta, R_f\n"
            "\u2022 128-bin PSD (P80)",
            fontsize=5.3, ha="left", va="top", color=U.INK, linespacing=1.42, zorder=3)

    _arrow(ax, (rb[0] + 0.144, rb[3] - 0.112), (rb[0] + 0.162, rb[3] - 0.112), col=U.TEAL_DARK, lw=1.0, ms=8.5)

    # Crisp kinetic equations cleanly inside box width
    ax.text(rb[0] + 0.168, rb[3] - 0.060,
            "f(\u03b8_m, T_m) = S_eff,m^1.5 \u00b7 I(T_m > 0 \u00b0C)\n"
            "R_geo,eff = f_meta \u00b7 R_f \u00b7 mean[R_BET(pH,T_m) \u00b7 f(\u03b8_m)]\n"
            "d_j(t) = max(0, d_0,j \u2212 2 R_geo,eff \u00b7 \u03a9 \u00b7 t)\n"
            "X_diss(t) = (1/128) \u2211 [1 \u2212 (d_j(t) / d_0,j)\u00b3]\n"
            "C6 composite percolation: Q_perc (mm/yr)",
            fontsize=5.2, ha="left", va="top", color=U.NAVY, fontweight="bold", linespacing=1.45, zorder=3)

    # Lower C4 + M0 mechanism box
    _box(ax, rb[0] + 0.012, rb[1] + 0.014, (rb[2] - rb[0]) - 0.024, 0.148,
         fc=U.TEAL_PALE, ec=U.TEAL_LIGHT, lw=0.70, rad=0.007, zorder=2.5)
    ax.text(rb[0] + 0.022, rb[1] + 0.151,
            "C4 Alkalinity-fate budget (M1) & Static PHREEQC screening (M0)",
            fontsize=5.6, fontweight="bold", ha="left", va="top", color=U.TEAL_DARK, zorder=3.5)
    ax.text(rb[0] + 0.022, rb[1] + 0.120,
            "\u03b7_eff = clip[ 1 \u2212 (S_exch + S_N-fert + S_cropCa) / Alk_rel , 0 , 1 ]",
            fontsize=5.8, fontweight="bold", ha="left", va="top", color=U.INK, zorder=3.5)
    ax.text(rb[0] + 0.022, rb[1] + 0.086,
            "\u2022 Non-carbonic sinks: CEC(1\u2212BSAT) exch. acid + Yu2022 N nitrif. + crop Ca\n"
            "\u2022 PHREEQC v3.8.6 M0 (648 runs, 0.3\u20133% pCO2) + CaCO3 + Q_perc\n"
            "  \u2192 Calcite-prone (52%) / Transitional (22%) / DIC-prone (27%) [tendency only]",
            fontsize=5.15, ha="left", va="top", color=U.SLATE, linespacing=1.34, zorder=3.5)

    # ==================================================================
    # Panel c: Carbon accounting, 4-stage LCA & Cost
    # ==================================================================
    ax.text(rc[0] + 0.012, rc[3] - 0.016, "Carbon accounting, 4-stage LCA & cost",
            fontsize=7.3, fontweight="bold", ha="left", va="top", color=U.INK)
    _badge(ax, rc[2] - 0.010, rc[3] - 0.010, "B + M1", U.BLUE)

    # Left blue LCA & Cost card
    lca_x0, lca_y0, lca_w, lca_h = rc[0] + 0.014, rc[1] + 0.016, 0.278, 0.362
    _box(ax, lca_x0, lca_y0, lca_w, lca_h, fc=U.BLUE_PALE, ec=U.BLUE_LIGHT, lw=0.75, rad=0.007, zorder=2.5)
    ax.text(lca_x0 + 0.010, lca_y0 + lca_h - 0.014, "Wollastonite 4-stage LCA & cost",
            fontsize=6.1, fontweight="bold", ha="left", va="top", color=U.BLUE, zorder=3.5)
    ax.text(lca_x0 + 0.010, lca_y0 + lca_h - 0.050,
            "(1) Feedstock: W694 (69.4% CaSiO3;\n"
            "     2.6% native CaCO3 excl.), 20 t/ha\n"
            "(2) Grain size: 20 sizes (2\u20132,000 \u03bcm)\n"
            "     across 1\u201375 yr (2026\u20132100)\n"
            "(3) Four stages (Bond Wi = 9.18 kWh/t;\n"
            "     100 \u03bcm: 3.25 crush + 6.28 grind =\n"
            "     9.53 kWh/t total):\n"
            "  \u2022 Mining (5-tier prices, Mode A/B)\n"
            "  \u2022 Crushing & grinding (MEE 2022 EF)\n"
            "  \u2022 Road haulage (15 hubs, tort. 1.25)\n"
            "  \u2022 Spreading (S1\u2013S4: dry vs wet)\n"
            "  \u2022 MRV adders (GRI +USD 14; Frontier +USD 51)",
            fontsize=5.35, ha="left", va="top", color=U.INK, linespacing=1.50, zorder=3.5)

    # Right equation block + 3 amber output pills
    eq_x0, eq_w = lca_x0 + lca_w + 0.036, (rc[2] - 0.014) - (lca_x0 + lca_w + 0.036)
    _box(ax, eq_x0, rc[3] - 0.132, eq_w, 0.076, fc=U.PALE_BG, ec=U.LIGHT_GRAY, lw=0.65, rad=0.006, zorder=2.5)
    ax.text(eq_x0 + eq_w / 2.0, rc[3] - 0.074,
            "NCDR(t) = UWP_p \u00b7 \u03b7_eff \u00b7 X_diss(t) \u2212 E_LCA",
            fontsize=5.95, fontweight="bold", ha="center", va="center", color=U.NAVY, zorder=3.5)
    ax.text(eq_x0 + eq_w / 2.0, rc[3] - 0.110,
            "Ideal UWP: P1 = 526.0  |  P2 = 262.9 kg CO2/t",
            fontsize=5.35, ha="center", va="center", color=U.SLATE, zorder=3.5)

    out_specs = [
        (rc[1] + 0.212, U.TEAL_PALE, U.TEAL, "Acidity-adj. soil-zone CDR (75 yr)", "0.59\u20130.71 Gt (C4\u2013SP2) vs P1 1.40 / P2 0.82 Gt"),
        (rc[1] + 0.114, U.AMBER_PALE, U.AMBER, "Levelized net cost + MRV (USD/t CO2)", "Econ. filter \u2264USD 200/t (ore + GRI): 0.47 Gt"),
        (rc[1] + 0.016, U.PLUM_PALE, U.PLUM, "Downstream check (M0 \u00d7 L, 75\u201390%)", "C4: 0.55\u20130.57 Gt  |  Strict P2: 0.64\u20130.68 Gt"),
    ]
    pill_h = 0.076
    for py, pfc, pec, ptitle, psub in out_specs:
        _box(ax, eq_x0, py, eq_w, pill_h, fc=pfc, ec=pec, lw=0.75, rad=0.006, zorder=2.5)
        ax.text(eq_x0 + eq_w / 2.0, py + pill_h * 0.66, ptitle,
                fontsize=5.55, fontweight="bold", ha="center", va="center", color=U.INK, zorder=3.5)
        ax.text(eq_x0 + eq_w / 2.0, py + pill_h * 0.27, psub,
                fontsize=5.15, ha="center", va="center", color=U.SLATE, zorder=3.5)
        _arrow(ax, (lca_x0 + lca_w, py + pill_h / 2.0), (eq_x0 - 0.002, py + pill_h / 2.0), col=U.SLATE, lw=0.85, ms=7.5)

    _arrow(ax, (eq_x0 + eq_w / 2.0, rc[3] - 0.132), (eq_x0 + eq_w / 2.0, out_specs[0][0] + pill_h + 0.002),
           col=U.NAVY, lw=0.90, ms=7.5)

    # ==================================================================
    # Panel d: Deployment, sensitivity & hard limits
    # ==================================================================
    ax.text(rd[0] + 0.012, rd[3] - 0.016, "Deployment, sensitivity & limits",
            fontsize=6.6, fontweight="bold", ha="left", va="top", color=U.INK)
    _badge(ax, rd[2] - 0.010, rd[3] - 0.010, "B+M1+L", U.PLUM)

    ax.text(rd[0] + 0.012, rd[3] - 0.060,
            "Horizon & regional trade-offs",
            fontsize=5.6, fontweight="bold", ha="left", va="top", color=U.INK, zorder=3)
    ax.text(rd[0] + 0.012, rd[3] - 0.084,
            "\u2022 Optimal P80 coarsening (1\u201375 yr, S1\u2013S4)\n"
            "\u2022 Dynamic pH (M1\u2013M3): NC > SW at 2058\u2013\n"
            "  2060 (central; no cross under cons. rate)\n"
            "\u2022 2030 fine-grinding 2D cost\u2013gain (Fig. 4d)",
            fontsize=5.3, ha="left", va="top", color=U.INK, linespacing=1.40, zorder=3)

    ax.text(rd[0] + 0.012, rd[3] - 0.188,
            "Sensitivity & uncertainty",
            fontsize=5.6, fontweight="bold", ha="left", va="top", color=U.INK, zorder=3)
    ax.text(rd[0] + 0.012, rd[3] - 0.212,
            "\u2022 f_meta tiers, \u03b1 = 1.0\u20132.0, 4 irrig. products\n"
            "\u2022 5-tier ore prices, GRI/Frontier MRV\n"
            "\u2022 Dual-layer Monte Carlo (MC1/MC2, n=1,000)",
            fontsize=5.3, ha="left", va="top", color=U.INK, linespacing=1.40, zorder=3)

    _box(ax, rd[0] + 0.010, rd[1] + 0.016, (rd[2] - rd[0]) - 0.020, 0.126,
         fc=U.PALE_BG, ec=U.PLUM_LIGHT, lw=0.70, rad=0.007, zorder=2.5)
    ax.text(rd[0] + 0.018, rd[1] + 0.132,
            "Physical, mineral & deployment limits",
            fontsize=5.5, fontweight="bold", ha="left", va="top", color=U.PLUM, zorder=3.5)
    ax.text(rd[0] + 0.018, rd[1] + 0.106,
            "\u2022 Dominant constraints & 31-province ledger\n"
            "\u2022 D1\u2013D3 cap: 40.29 Mt res. (9.59 Mt CO2, 75-yr;\n"
            "  2050 NE+NC 70.1\u219285.2%); 0.60 Mt/yr (2.32 Mt)\n"
            "\u2022 GB 15618 limits (Ni 20 mg/kg ref.) & WDPA",
            fontsize=5.15, ha="left", va="top", color=U.INK, linespacing=1.35, zorder=3.5)

    # ==================================================================
    # Connecting workflow arrows between panels a, b, c, d
    # ==================================================================
    _arrow(ax, (ra[2] + 0.002, 0.770), (rb[0] - 0.002, 0.770), col=U.INK, lw=1.25, ms=10)
    _arrow(ax, (0.255, ra[1] - 0.002), (0.255, rc[3] + 0.002), col=U.INK, lw=1.25, ms=10)
    _arrow(ax, (0.575, rb[1] - 0.002), (0.575, rc[3] + 0.002), col=U.INK, lw=1.25, ms=10)
    _arrow(ax, (rc[2] + 0.002, 0.306), (rd[0] - 0.002, 0.306), col=U.INK, lw=1.25, ms=10)

    # ==================================================================
    # Bottom Epistemic-Status Ledger & Sub-grid Footnote
    # ==================================================================
    _box(ax, 0.022, 0.010, 0.966, 0.058, fc=U.PALE_BG, ec=U.LIGHT_GRAY, lw=0.65, rad=0.007, zorder=2)
    ax.text(0.505, 0.039,
            "Epistemic status:  B = Simplified baseline  |  M1 = Dynamic mechanism contrast (C4 / C6 / pH)  |  "
            "M0 = Static PHREEQC tendency screening (no flux)  |  L = Literature bound  |  V = Empirical validation\n"
            "*Hydrologic shares (13% / 41% / 47%) denote sub-grid fractional cropland areas (mapped dominant-class shares in Fig. 3a are 15% / 46% / 39%).",
            ha="center", va="center", fontsize=5.15, color=U.SLATE, linespacing=1.35, zorder=3)

    U.export_and_audit(
        fig,
        pdf_name="FigS3_framework_NC_rev.pdf",
        qa_stem="FigS3_framework_NC_rev",
        run_alignment=False,
    )


if __name__ == "__main__":
    main()
