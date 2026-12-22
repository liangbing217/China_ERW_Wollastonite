"""Supplementary Fig. 1: PRISMA 2020 study identification and screening flow diagram.

Unified Nature Communications style matching Main Figs. 1-6 (180 mm double-column width,
Arial editable vector text, unified semantic palette).
Exports:
  - 论文图片/FigS1_meta_prisma.pdf
  - 绘图数据/Fig.S1.xlsx
  - qa/nc_revision_qa/FigS1_meta_prisma.{png,svg}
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


def _card(ax, rect, fc="white", ec=U.INK, lw=0.85, rad=0.015):
    x0, y0, x1, y1 = rect
    ax.add_patch(FancyBboxPatch(
        (x0, y0), x1 - x0, y1 - y0,
        boxstyle=f"round,pad=0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
    ))


def _arrow(ax, p0, p1, color=U.SLATE):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=10,
        linewidth=1.0, color=color, shrinkA=0, shrinkB=0, zorder=4,
    ))


def main() -> None:
    U.apply_nc_style()

    # Unified audited PRISMA 2020 ledger from prisma_fix_2026-11-28/prisma_screening_counts.csv
    # aligned with W_data1125.xlsx (24 studies, 88 paired rows, 85 with pH, 30 mineral-topsoil site clusters, 310 primary ES)
    prisma_csv = _CP.INPUTS_DIR / "prisma_screening_counts.csv"
    pc = pd.read_csv(prisma_csv)
    c_raw = dict(zip(pc["item"], pc["n"]))
    assert c_raw["Web of Science"] + c_raw["Google Scholar"] + c_raw["CNKI"] == c_raw["Records identified (total)"]
    assert c_raw["Records identified (total)"] - c_raw["Duplicates removed before screening"] == c_raw["Titles screened"]
    assert c_raw["Titles screened"] - c_raw["Titles excluded"] == c_raw["Abstracts screened"]
    assert c_raw["Abstracts screened"] - c_raw["Abstracts excluded"] == c_raw["Full texts screened"]
    assert c_raw["Full texts screened"] - c_raw["Full texts excluded"] == c_raw["Studies included"]

    rows = [
        ("Identification", "Web of Science", int(c_raw["Web of Science"]), "Database search"),
        ("Identification", "Google Scholar", int(c_raw["Google Scholar"]), "Supplementary search"),
        ("Identification", "CNKI", int(c_raw["CNKI"]), "Chinese database search"),
        ("Identification", "Records identified (total)", int(c_raw["Records identified (total)"]), "614 + 867 + 70"),
        ("Identification", "Duplicate records removed", int(c_raw["Duplicates removed before screening"]), "Removed before screening"),
        ("Screening", "Titles screened", int(c_raw["Titles screened"]), "1,551 - 695"),
        ("Screening", "Titles excluded", int(c_raw["Titles excluded"]), "Excluded at title stage"),
        ("Screening", "Abstract screened", int(c_raw["Abstracts screened"]), "856 - 348"),
        ("Screening", "Abstract excluded", int(c_raw["Abstracts excluded"]), "Excluded at abstract stage"),
        ("Screening", "Full article screened", int(c_raw["Full texts screened"]), "508 - 145"),
        ("Screening", "Full article excluded", int(c_raw["Full texts excluded"]), "363 - 24 (total only archived; itemized reason counts not retained; missing SD imputed as 10% CV when means reported)"),
        ("Included", "Studies included in quantitative synthesis (meta-analysis)", int(c_raw["Studies included"]),
         "30 mineral-topsoil site clusters (31 raw); 88 paired rows (85 with pH); 310 primary effect sizes (17 endpoints)"),
    ]
    df = pd.DataFrame(rows, columns=["stage", "item", "count_n", "note"])
    c = dict(zip(df["item"], df["count_n"]))

    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.S1.xlsx", engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="prisma_flow", index=False)

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 118.0 * U.MM_TO_IN))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    # Top header banner
    hdr = (0.068, 0.905, 0.985, 0.978)
    _card(ax, hdr, fc=U.NAVY, ec="none", rad=0.014)
    ax.text(0.5 * (hdr[0] + hdr[2]), 0.5 * (hdr[1] + hdr[3]),
            "PRISMA 2020 identification & screening of Chinese wollastonite ERW studies (to 2026-10-15)",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color="white", zorder=3)

    # Left stage pills (unified palette)
    for rect, lbl, fc, tc in [
        ((0.010, 0.655, 0.052, 0.880), "Identification", U.BLUE_PALE, U.BLUE),
        ((0.010, 0.195, 0.052, 0.625), "Screening", U.TEAL_PALE, U.TEAL_DARK),
        ((0.010, 0.020, 0.052, 0.165), "Included", U.TEAL, "white"),
    ]:
        _card(ax, rect, fc=fc, ec=tc if tc != "white" else U.TEAL_DARK, lw=0.75, rad=0.012)
        ax.text(0.5 * (rect[0] + rect[2]), 0.5 * (rect[1] + rect[3]), lbl,
                rotation=90, ha="center", va="center", fontsize=6.6, fontweight="bold", color=tc, zorder=3)

    # Main vertical cascade boxes
    r1 = (0.068, 0.655, 0.525, 0.880)
    r2 = (0.068, 0.510, 0.525, 0.625)
    r3 = (0.068, 0.352, 0.525, 0.468)
    r4 = (0.068, 0.195, 0.525, 0.310)
    r5 = (0.068, 0.020, 0.525, 0.155)

    # Right exclusion boxes (soft coral)
    q1 = (0.585, 0.715, 0.985, 0.822)
    q2 = (0.585, 0.515, 0.985, 0.620)
    q3 = (0.585, 0.358, 0.985, 0.462)
    q4 = (0.585, 0.195, 0.985, 0.310)

    _card(ax, r1, fc=U.PALE_BG, ec=U.BLUE, lw=0.9)
    ax.text(r1[0] + 0.016, r1[3] - 0.018, f"Records identified from databases (n = {c['Records identified (total)']:,})",
            ha="left", va="top", fontsize=7.0, fontweight="bold", color=U.BLUE, zorder=3)
    ax.text(r1[0] + 0.016, r1[3] - 0.062,
            f"\u2022  Web of Science (n = {c['Web of Science']:,})\n"
            f"\u2022  Google Scholar (n = {c['Google Scholar']:,})\n"
            f"\u2022  CNKI Chinese database (n = {c['CNKI']:,})",
            ha="left", va="top", fontsize=6.5, color=U.INK, linespacing=1.45, zorder=3)

    for r, title_s, sub_s in [
        (r2, f"Titles screened (n = {c['Titles screened']:,})", "After deduplication across WoS, Scholar & CNKI"),
        (r3, f"Abstracts screened (n = {c['Abstract screened']:,})", "Screened for wollastonite soil/crop experiments"),
        (r4, f"Full-text articles assessed (n = {c['Full article screened']:,})", "Evaluated for paired control, dose, and soil endpoints"),
    ]:
        _card(ax, r, fc="white", ec=U.TEAL, lw=0.85)
        ax.text(r[0] + 0.016, r[3] - 0.018, title_s, ha="left", va="top",
                fontsize=6.9, fontweight="bold", color=U.INK, zorder=3)
        ax.text(r[0] + 0.016, r[3] - 0.060, sub_s, ha="left", va="top",
                fontsize=6.1, color=U.SLATE, zorder=3)

    _card(ax, r5, fc=U.TEAL_PALE, ec=U.TEAL_DARK, lw=1.15)
    ax.text(r5[0] + 0.016, r5[3] - 0.016,
            f"Studies included in quantitative synthesis (n = {c['Studies included in quantitative synthesis (meta-analysis)']})",
            ha="left", va="top", fontsize=6.9, fontweight="bold", color=U.TEAL_DARK, zorder=3)
    ax.text(r5[0] + 0.016, r5[3] - 0.056,
            "88 raw paired rows (85 with pH) | 30 site clusters | 310 primary ES (17 endpoints)\n"
            "Direct mineral weathering inversion subset: n = 12 (3 studies, 4 sites)",
            ha="left", va="top", fontsize=5.8, color=U.INK, linespacing=1.35, zorder=3)

    for q, title_s, sub_s in [
        (q1, f"Duplicate records removed (n = {c['Duplicate records removed']:,})", "Removed prior to title screening"),
        (q2, f"Excluded at title stage (n = {c['Titles excluded']:,})", "Non-agricultural / industrial ceramic wollastonite"),
        (q3, f"Excluded at abstract stage (n = {c['Abstract excluded']:,})", "Reviews, non-wollastonite silicates, or no soil data"),
        (q4, f"Excluded at full-text stage (n = {c['Full article excluded']:,})", "No control, missing mean/dose, or non-soil (total only archived)"),
    ]:
        _card(ax, q, fc=U.CORAL_PALE, ec=U.CORAL_LIGHT, lw=0.8)
        ax.text(q[0] + 0.016, q[3] - 0.018, title_s, ha="left", va="top",
                fontsize=6.7, fontweight="bold", color=U.CORAL, zorder=3)
        ax.text(q[0] + 0.016, q[3] - 0.058, sub_s, ha="left", va="top",
                fontsize=5.9, color=U.SLATE, zorder=3)

    # Arrows
    xm = 0.5 * (r1[0] + r1[2])
    for ra, rb in [(r1, r2), (r2, r3), (r3, r4), (r4, r5)]:
        _arrow(ax, (xm, ra[1]), (xm, rb[3]), color=U.TEAL_DARK)
    for rm, qm in [(r1, q1), (r2, q2), (r3, q3), (r4, q4)]:
        ym = 0.5 * (qm[1] + qm[3])
        _arrow(ax, (rm[2], ym), (qm[0], ym), color=U.CORAL)

    U.export_and_audit(
        fig,
        pdf_name="FigS1_meta_prisma_NC_rev.pdf",
        qa_stem="FigS1_meta_prisma_NC_rev",
        run_alignment=False,
    )


if __name__ == "__main__":
    main()
