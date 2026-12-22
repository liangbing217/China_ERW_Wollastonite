"""Supplementary Fig. 12: Four-stage LCA emissions attribution, cross-province electricity check,
Bond comminution audit, and BET specific surface area (SSA) scaling validation.

Panels:
  a  Stacked 4-stage LCA emissions (kg CO2e/t rock) across P80 = 2-100 um (mining, grinding, transport, spreading)
  b  Cross-province electricity EF check: mine-province vs cropland-province EF across 31 provinces
  c  Bond comminution energy check across 20 particle sizes (raw Bond vs clamped model + crushing = total kWh/t)
  d  Experimental BET SSA scaling validation (anchored b=5.44 vs local fit vs generic b=5.20 vs geometric spheres)

Exports:
  - 论文图片/FigS12_lca_bond_bet.pdf
  - 绘图数据/Fig.S12.xlsx
  - qa/nc_revision_qa/FigS12_lca_bond_bet.{png,svg}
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

    lca = pd.read_csv(_CP.OUTPUTS_DIR / "lca_stage_breakdown.csv")
    prov = pd.read_csv(_CP.OUTPUTS_DIR / "lca_mine_vs_cropland_province.csv")
    bond = pd.read_csv(_CP.OUTPUTS_DIR / "bond_energy_check.csv")
    bet = pd.read_csv(_CP.OUTPUTS_DIR / "bet_ssa_validation.csv")

    lca_sub = lca[
        (lca["pathway"] == "pathway_2_carbonate")
        & (lca["electricity_attribution"] == "cropland_grid")
        & (lca["scenario"] == "meta_central_f0.0805")
    ].copy()

    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.S12.xlsx", engine="openpyxl") as xw:
        lca_sub.to_excel(xw, sheet_name="lca_stage_breakdown_P2", index=False)
        prov.to_excel(xw, sheet_name="mine_vs_cropland_EF", index=False)
        bond.to_excel(xw, sheet_name="bond_energy_20sizes", index=False)
        bet.to_excel(xw, sheet_name="bet_ssa_validation", index=False)

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 136.0 * U.MM_TO_IN))
    ax_a = fig.add_axes([0.080, 0.575, 0.390, 0.355])
    ax_b = fig.add_axes([0.580, 0.575, 0.395, 0.355])
    ax_c = fig.add_axes([0.080, 0.110, 0.390, 0.340])
    ax_d = fig.add_axes([0.580, 0.110, 0.395, 0.340])

    # ---- Panel a: Stacked 4-stage LCA emissions across grain sizes ----
    sizes = [2, 10, 20, 50, 75, 100]
    piv = lca_sub.pivot_table(index="p80_um", columns="stage", values="emissions_kgCO2e_per_t_rock", aggfunc="mean").loc[sizes]
    stages = [
        ("mining", "Mining", U.NAVY),
        ("crushing_grinding", "Crushing & grinding", U.CORAL),
        ("transport", "Road transport", U.AMBER),
        ("application", "Field spreading", U.TEAL),
    ]
    xa = np.arange(len(sizes))
    bot = np.zeros(len(sizes))
    for st, lbl, col in stages:
        vals = piv[st].to_numpy()
        ax_a.bar(xa, vals, bottom=bot, width=0.60, color=col, edgecolor="white", lw=0.4, label=lbl, zorder=3)
        bot += vals
    for i, tot in enumerate(bot):
        ax_a.text(xa[i], tot + 1.0, f"{tot:.1f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=U.INK)

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([f"{s}" for s in sizes], fontsize=6.0)
    ax_a.set_ylim(0, 56)
    ax_a.set_xlabel("Particle size P80 (\u03bcm)", fontsize=6.6)
    ax_a.set_ylabel("LCA emissions (kg CO2e/t rock)", fontsize=6.6)
    ax_a.set_title("Four-stage LCA emissions by grain size", pad=5, fontsize=7.1, fontweight="bold")
    ax_a.legend(frameon=False, loc="upper right", fontsize=5.2, handletextpad=0.3, labelspacing=0.18)
    U.add_panel_label(fig, ax_a, "a", dx_pt=-28, dy_pt=6, fontsize=8.4)

    # ---- Panel b: Cross-province electricity EF attribution check (2022 model grid EF) ----
    ax_b.plot([0.06, 0.78], [0.06, 0.78], color=U.SLATE, ls="--", lw=0.85, zorder=1)
    sz = np.clip(prov["cropland_mha"].to_numpy() * 5.0 + 10.0, 12.0, 95.0)
    sc = ax_b.scatter(prov["cropland_ef_kg_kwh"], prov["mine_ef_kg_kwh"], s=sz,
                      c=prov["cross_province_area_pct"], cmap="PuBu", vmin=0, vmax=100,
                      edgecolor=U.NAVY, lw=0.45, alpha=0.88, zorder=3)
    # Compact colorbar inside lower-right of panel b explaining bubble color = cross-province share (%)
    cax_b = ax_b.inset_axes([0.52, 0.14, 0.42, 0.048])
    cb_b = fig.colorbar(sc, cax=cax_b, orientation="horizontal")
    cb_b.set_ticks([0, 50, 100])
    cb_b.ax.tick_params(labelsize=5.0, length=1.8, pad=1.0)
    cb_b.outline.set_linewidth(0.4)
    cb_b.set_label("Cross-prov. haul (%)", fontsize=5.0, labelpad=1.2)

    d_mean = float(np.average(prov["delta_ef_kg_kwh"], weights=prov["cropland_mha"]))
    ax_b.text(0.09, 0.74, f"Area-weighted \u0394EF = {d_mean:+.03f} kg/kWh\n(2022 EF; size = cropland Mha)",
              fontsize=5.15, color=U.INK, va="top")
    ax_b.text(0.32, 0.25, "1:1", fontsize=5.3, color=U.SLATE, ha="left", va="top")

    ax_b.set_xlim(0.06, 0.78)
    ax_b.set_ylim(0.06, 0.78)
    ax_b.set_xlabel("Cropland-province grid EF (kg CO2/kWh)", fontsize=6.5)
    ax_b.set_ylabel("Nearest-mine province grid EF (kg CO2/kWh)", fontsize=6.5)
    ax_b.set_title("Electricity attribution audit (31 provinces)", pad=5, fontsize=7.1, fontweight="bold")
    U.add_panel_label(fig, ax_b, "b", dx_pt=-28, dy_pt=6, fontsize=8.4)

    # ---- Panel c: Bond comminution energy check across 20 particle sizes ----
    ax_c.axhline(0.0, color=U.SLATE, ls=":", lw=0.75, zorder=1)
    ax_c.axvline(100.0, color=U.TEAL, ls="--", lw=0.85, zorder=1)
    ax_c.plot(bond["p80_um"], bond["raw_bond_formula_kwh_t"], "o--", color=U.CORAL, lw=1.15, ms=2.8,
              label="Raw Bond work (unclamped)", zorder=3)
    ax_c.plot(bond["p80_um"], bond["model_clamped_bond_kwh_t"], "s-", color=U.TEAL, lw=1.35, ms=2.8,
              label="Clamped Bond grinding", zorder=4)
    ax_c.plot(bond["p80_um"], bond["total_comminution_kwh_t"], "-", color=U.NAVY, lw=1.50,
              label="Total (+3.25 kWh/t crushing)", zorder=5)

    r100 = bond.loc[bond["p80_um"] == 100].iloc[0]
    g100 = float(r100["model_clamped_bond_kwh_t"])
    t100 = float(r100["total_comminution_kwh_t"])
    ax_c.annotate(f"100 \u03bcm (Wi = 9.18):\n{g100:.2f} grind / {t100:.2f} tot.", xy=(100, t100), xytext=(155, 27),
                  fontsize=5.1, color=U.TEAL_DARK, fontweight="bold",
                  arrowprops=dict(arrowstyle="-|>", lw=0.75, color=U.TEAL_DARK, shrinkA=1, shrinkB=2))
    ax_c.set_xscale("log")
    ax_c.set_xlim(1.8, 2200)
    ax_c.set_xticks([2, 10, 50, 100, 500, 2000])
    ax_c.set_xticklabels(["2", "10", "50", "100", "500", "2000"])
    ax_c.set_ylim(-6, 72)
    ax_c.set_xlabel("Particle size P80 (\u03bcm, log scale)", fontsize=6.6)
    ax_c.set_ylabel("Specific energy (kWh/t rock)", fontsize=6.6)
    ax_c.set_title("Bond comminution energy audit (20 sizes)", pad=5, fontsize=7.1, fontweight="bold")
    ax_c.legend(frameon=False, loc="upper right", fontsize=5.1, handletextpad=0.25, labelspacing=0.18)
    U.add_panel_label(fig, ax_c, "c", dx_pt=-28, dy_pt=6, fontsize=8.4)

    # ---- Panel d: BET SSA scaling validation ----
    ax_d.plot(bet["diameter_um"], bet["ssa_anchored_b5.44_cm2_g"], color=U.TEAL, lw=1.55,
              label="Anchored wollastonite (b=5.44)", zorder=5)
    ax_d.plot(bet["diameter_um"], bet["ssa_local_fit_cm2_g"], color=U.AMBER, ls="--", lw=1.25,
              label="Local experimental BET fit", zorder=4)
    ax_d.plot(bet["diameter_um"], bet["ssa_generic_b5.20_cm2_g"], color=U.BLUE, ls="-.", lw=1.20,
              label="Generic basalt scaling (b=5.20)", zorder=3)
    ax_d.plot(bet["diameter_um"], bet["ssa_geometric_cm2_g"], color=U.MUTED, ls=":", lw=1.20,
              label="Smooth geometric sphere", zorder=2)

    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_xlim(1.8, 2200)
    ax_d.set_xticks([2, 10, 50, 100, 500, 2000])
    ax_d.set_xticklabels(["2", "10", "50", "100", "500", "2000"])
    ax_d.set_yticks([10, 100, 1000, 10000, 100000])
    ax_d.set_yticklabels(["10", "100", "1k", "10k", "100k"])
    ax_d.set_xlabel("Particle diameter (\u03bcm, log scale)", fontsize=6.6)
    ax_d.set_ylabel("Specific surface area (cm\u00b2/g, log)", fontsize=6.5)
    ax_d.set_title("BET SSA scaling comparison", pad=5, fontsize=7.1, fontweight="bold")
    ax_d.legend(frameon=False, loc="lower left", fontsize=5.15, handletextpad=0.25, labelspacing=0.18)
    U.add_panel_label(fig, ax_d, "d", dx_pt=-28, dy_pt=6, fontsize=8.4)

    U.export_and_audit(
        fig,
        pdf_name="FigS12_lca_bond_bet.pdf",
        qa_stem="FigS12_lca_bond_bet",
        run_alignment=False,
    )


if __name__ == "__main__":
    main()
