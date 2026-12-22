"""Supplementary Fig. 2: Publication bias, subgroup moderation, and SD-imputation robustness.

Addresses Gap 1 (Section 1: SIC, SOC, CO2 flux, and Crop Yield empirical responses):
  a-f  Contour-enhanced funnel plots for Soil pH, Available Si, Exchangeable Ca, SIC, SOC, Yield
  g    Egger's regression intercept t-statistic across 18 meta-analysis endpoints
  h    Subgroup moderation & SD-imputation robustness (All pooled, Field, Controlled, Acidic pH<6.5,
       Neutral/Alkaline pH>=6.5, Original-SD only) for SIC, SOC, Soil CO2 flux, and Crop yield

Exports:
  - 论文图片/FigS2_publication_bias.pdf
  - 绘图数据/Fig.S2.xlsx
  - qa/nc_revision_qa/FigS2_publication_bias.{png,svg}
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
OUT_DATA = _CP.OUTPUTS_DIR
sys.path.insert(0, str(HERE))

import meta_engine as ME  # noqa: E402
import nc_fig_utils as U  # noqa: E402


def compute_subgroup_robustness() -> pd.DataFrame:
    """Compute 3-level REML subgroup & original-SD-only robustness for SIC, SOC, CO2 flux, Yield."""
    df_all = ME.load_meta_data()
    # Read forest summary from Fig1 backup for exact original-SD-only sensitivity
    fsum = pd.read_csv(_CP.OUTPUTS_DIR / "meta_forest_summary.csv")
    fmap = fsum[fsum["panel"] == "b"].set_index("variable")

    targets = [
        ("SIC", "Soil inorganic C (SIC)"),
        ("SOC", "Soil organic C (SOC)"),
        ("Soil_CO2_flux", "Soil CO2 flux"),
        ("Yield", "Crop yield (field)"),
    ]
    rows = []
    for var, lbl in targets:
        sub = ME.filter_primary_rows(df_all, var)
        eff = ME.compute_effects(sub, var, metric="lnRR")
        ph_col = pd.to_numeric(eff.get("Initial_soil_pH", pd.Series(dtype=float)), errors="coerce")

        subsets = [
            ("All pooled", eff),
            ("Field trials", eff[eff["setting_group"] == "Field"]),
            ("Controlled trials", eff[eff["setting_group"] != "Field"]),
            ("Acidic (pH < 6.5)", eff[ph_col < 6.5]),
            ("Neutral/alk. (pH \u2265 6.5)", eff[ph_col >= 6.5]),
        ]
        for sg_name, sdf in subsets:
            if len(sdf) < 2:
                continue
            res = ME.fit_three_level_reml(sdf["yi"].to_numpy(), sdf["vi"].to_numpy(), sdf["site_cluster"].to_numpy())
            rows.append({
                "variable": var,
                "label": lbl,
                "subgroup": sg_name,
                "k": int(res["k"]),
                "n_clusters": int(res["n_clusters"]),
                "est_lnRR": float(res["est"]),
                "ci_lo": float(res["ci_lo"]),
                "ci_hi": float(res["ci_hi"]),
                "pct_est": float((np.exp(res["est"]) - 1.0) * 100.0),
                "p_value": float(res["p"]),
            })
        # Also include original-SD-only benchmark from meta_forest_summary
        if var in fmap.index and pd.notna(fmap.loc[var, "orig_sd_est"]):
            pct0 = float(fmap.loc[var, "orig_sd_est"])
            k0 = int(fmap.loc[var, "orig_sd_k"])
            ln0 = float(np.log(1.0 + pct0 / 100.0))
            rows.append({
                "variable": var,
                "label": lbl,
                "subgroup": "Original SD only",
                "k": k0,
                "n_clusters": np.nan,
                "est_lnRR": ln0,
                "ci_lo": np.nan,
                "ci_hi": np.nan,
                "pct_est": pct0,
                "p_value": np.nan,
            })
    return pd.DataFrame(rows)


def main() -> None:
    U.apply_nc_style()

    pts = pd.read_csv(_CP.OUTPUTS_DIR / "meta_funnel_points.csv")
    bias_df = pd.read_csv(_CP.OUTPUTS_DIR / "meta_egger_bias.csv").sort_values("egger_t", ascending=True).reset_index(drop=True)
    bias_idx = bias_df.set_index("variable")

    sub_df = compute_subgroup_robustness()

    # Export updated source data
    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.S2.xlsx", engine="openpyxl") as xw:
        pts.to_excel(xw, sheet_name="funnel_points", index=False)
        bias_df.to_excel(xw, sheet_name="egger_regression", index=False)
        sub_df.to_excel(xw, sheet_name="subgroup_sd_robustness", index=False)

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 198.0 * U.MM_TO_IN))

    # Top 2 rows: a-f funnel plots (3 columns) | Bottom row: g (horizontal Egger t) & h (Subgroup moderation)
    funnel_specs = [
        ("a", "pH", "Soil pH (\u0394pH)", "\u0394pH"),
        ("b", "Si", "Available Si", "lnRR"),
        ("c", "Ca_exch", "Exchangeable Ca", "lnRR"),
        ("d", "SIC", "Soil inorganic C (SIC)", "lnRR"),
        ("e", "SOC", "Soil organic C (SOC)", "lnRR"),
        ("f", "Yield", "Crop yield", "lnRR"),
    ]

    xs = [0.072, 0.396, 0.720]
    ys = [0.755, 0.485]
    fw, fh = 0.258, 0.178

    for idx, (letter, var, title, xlabel) in enumerate(funnel_specs):
        ax = fig.add_axes([xs[idx % 3], ys[idx // 3], fw, fh])
        sub = pts.loc[pts["variable"] == var]
        r = bias_idx.loc[var]
        if isinstance(r, pd.DataFrame):
            r = r[r["subgroup"] == "All"].iloc[0]
        mu = float(r["pooled_est"])
        se_max = float(max(sub["se"].max() * 1.18, 0.12))
        se_grid = np.linspace(0.0, se_max, 120)

        ax.fill_betweenx(se_grid, mu - 1.96 * se_grid, mu + 1.96 * se_grid,
                         color=U.BLUE_PALE, alpha=0.80, zorder=0)
        ax.plot(mu - 1.96 * se_grid, se_grid, color=U.MUTED, ls="--", lw=0.75, zorder=1)
        ax.plot(mu + 1.96 * se_grid, se_grid, color=U.MUTED, ls="--", lw=0.75, zorder=1)
        ax.axvline(mu, color=U.NAVY, lw=1.05, zorder=1)
        ax.axvline(0.0, color=U.LIGHT_GRAY, lw=0.75, ls=":", zorder=1)

        fld = sub.loc[sub["setting_group"] == "Field"]
        ctl = sub.loc[sub["setting_group"] != "Field"]
        if len(fld):
            ax.scatter(fld["yi"], fld["se"], s=17, color=U.TEAL, edgecolor="white", lw=0.35, zorder=3, label="Field")
        if len(ctl):
            ax.scatter(ctl["yi"], ctl["se"], s=15, marker="s", color=U.BLUE, edgecolor="white", lw=0.35, zorder=3, label="Controlled")

        ax.invert_yaxis()
        ax.set_ylim(se_max, -se_max * 0.04)
        ax.set_xlabel(xlabel, fontsize=6.5, labelpad=2)
        ax.set_ylabel("SE" if idx % 3 == 0 else "", fontsize=6.5)
        ax.tick_params(labelsize=5.9)

        p_txt = f"p={r['egger_p']:.2f}" if r["egger_p"] >= 0.01 else ("p<.001" if r["egger_p"] < 0.001 else f"p={r['egger_p']:.3f}")
        ax.set_title(title, pad=11, fontsize=7.1, fontweight="bold")
        ax.text(0.50, 1.018, f"k={int(r['k'])}, t={r['egger_t']:+.1f} ({p_txt}), Nfs={int(r['rosenthal_fsn']):,}",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=5.2, color=U.SLATE)
        U.add_panel_label(fig, ax, letter, dx_pt=-18 if idx % 3 == 0 else -12, dy_pt=12, fontsize=8.4)

        if idx == 0:
            ax.legend(frameon=False, loc="upper right", fontsize=5.3, handletextpad=0.25, labelspacing=0.18)

    # Panel g: Horizontal Egger's regression intercept t across endpoints (zero tick overlap)
    ax_g = fig.add_axes([0.165, 0.062, 0.320, 0.335])
    yg = np.arange(len(bias_df))
    cols_g = [U.CORAL if p < 0.05 else U.BLUE for p in bias_df["egger_p"]]
    ax_g.barh(yg, bias_df["egger_t"], color=cols_g, height=0.68, edgecolor="white", lw=0.35, zorder=3)
    ax_g.axvline(0.0, color=U.INK, lw=0.75, zorder=2)

    lbls_g = [f"{r.variable}" + (" (F)" if str(r.subgroup) == "Field" else "") for r in bias_df.itertuples()]
    ax_g.set_yticks(yg)
    ax_g.set_yticklabels(lbls_g, fontsize=5.2)
    ax_g.set_xlabel("Egger's regression t", fontsize=6.7, labelpad=2)
    ax_g.set_xlim(-4.2, 6.2)
    ax_g.set_xticks([-4, -2, 0, 2, 4, 6])
    ax_g.tick_params(axis="x", labelsize=5.9)
    ax_g.set_title("Egger's asymmetry test (coral: p < 0.05)", pad=5, fontsize=7.1, fontweight="bold")
    U.add_panel_label(fig, ax_g, "g", dx_pt=-54, dy_pt=6, fontsize=8.4)

    # Panel h: Subgroup moderation & SD-imputation robustness (SIC, SOC, CO2 flux, Yield)
    ax_h = fig.add_axes([0.665, 0.062, 0.315, 0.335])
    ax_h.axvline(0.0, color=U.SLATE, ls="--", lw=0.75, zorder=1)

    ep_order = [
        ("SIC", "SIC", U.AMBER, U.AMBER_PALE),
        ("SOC", "SOC", U.TEAL, U.TEAL_PALE),
        ("Soil_CO2_flux", "CO2 flux", U.CORAL, U.CORAL_PALE),
        ("Yield", "Yield", U.BLUE, U.BLUE_PALE),
    ]
    sg_keep = ["All pooled", "Field trials", "Controlled trials", "Acidic (pH < 6.5)", "Original SD only"]

    y_ticks, y_lbls = [], []
    cur_y = 0.0
    for ep_idx, (var, short_ep, col, bg) in enumerate(ep_order):
        sub_ep = sub_df[(sub_df["variable"] == var) & (sub_df["subgroup"].isin(sg_keep))].copy()
        y_start = cur_y
        for sg in sg_keep:
            m = sub_ep[sub_ep["subgroup"] == sg]
            if m.empty:
                continue
            r = m.iloc[0]
            if sg == "Original SD only":
                ax_h.scatter([r["est_lnRR"]], [cur_y], s=22, marker="D", facecolor="white",
                             edgecolor=col, lw=1.1, zorder=5)
            else:
                sig = pd.notna(r["p_value"]) and r["p_value"] < 0.05
                ax_h.plot([r["ci_lo"], r["ci_hi"]], [cur_y, cur_y], color=col, lw=1.05, zorder=3)
                ax_h.scatter([r["est_lnRR"]], [cur_y], s=18, marker="o",
                             facecolor=col if sig else "white", edgecolor=col, lw=0.9, zorder=4)
            y_ticks.append(cur_y)
            tag = "Orig. SD" if sg == "Original SD only" else ("pH<6.5" if sg.startswith("Acidic") else sg.replace(" trials", ""))
            y_lbls.append(f"{short_ep}: {tag} ({int(r['k'])})")
            cur_y -= 1.0
        ax_h.axhspan(cur_y + 0.45, y_start + 0.45, facecolor=bg, alpha=0.50, zorder=0)
        cur_y -= 0.45

    ax_h.set_yticks(y_ticks)
    ax_h.set_yticklabels(y_lbls, fontsize=5.15)
    ax_h.set_xlim(-0.75, 2.35)
    ax_h.set_ylim(cur_y + 0.75, 0.75)
    ax_h.set_xticks([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    ax_h.tick_params(axis="x", labelsize=5.9)
    ax_h.set_xlabel("Subgroup effect size (lnRR)", fontsize=6.7, labelpad=2)
    ax_h.set_title("Subgroup & SD-imputation check", pad=5, fontsize=7.1, fontweight="bold")
    U.add_panel_label(fig, ax_h, "h", dx_pt=-54, dy_pt=6, fontsize=8.4)

    U.export_and_audit(
        fig,
        pdf_name="FigS2_publication_bias.pdf",
        qa_stem="FigS2_publication_bias",
        run_alignment=False,
    )


if __name__ == "__main__":
    main()
