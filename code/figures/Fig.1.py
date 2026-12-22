"""Nature Communications Fig. 1 (Revised): Trial spatial coverage, pH sampling gap, and focused REML synthesis.

Core claim (Act 1): Published Chinese wollastonite trials (n = 24 studies) heavily oversample
acidic soils (pH < 6.5: 84% of pH-recorded observations vs 46% of China's cropland area).
Three-level REML synthesis demonstrates strong soil acidity neutralization with a marked
between-setting difference (Field +0.31 vs Controlled +1.95 Delta pH; Q_M = 24.30, p < 0.001),
accompanied by significant increases in available Si, exchangeable Ca, soil inorganic carbon
(SIC), and field crop yield, with neutral responses in SOC and soil CO2 flux.

Revised NC editorial layout (180 mm x 114 mm):
  a  Compact China topsoil pH map (subdued pH basemap & lightened province borders so Field
     triangles and Controlled circles read as the primary visual layer) + 3-row paired dot plot
     contrasting national cropland share vs meta-observation share (46% vs 84% as sole numeric focus)
  b  Clean white-canvas 3-row Delta pH forest plot (Overall, Field trials, Controlled) with aligned
     Field vs Controlled intervals and single-line between-setting Q_M / p summary on the right
  c  Focused 6-endpoint 3-level REML forest plot (Available Si, Exchangeable Ca, SIC, SOC, Soil CO2
     flux, Crop yield [field]), giving dark visual priority to SIC and neutral slate to the rest
     (no redundant significance color scheme; full 15-endpoint synthesis moved to SI)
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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
ROOT = _CP.ROOT
DATA = _CP.DATA_DIR
D1128 = _CP.AUDIT_DATA_DIR
OUT_DIR_DATA = _CP.OUTPUTS_DIR
sys.path.insert(0, str(HERE))

import china_map as CM  # noqa: E402
import meta_engine as ME  # noqa: E402
import nc_fig_utils as U  # noqa: E402


def compute_ph_moderator_tests(ph_df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact joint three-level REML moderator test (rma.mv Q_M) and separate-REML Wald Q_M."""
    df_meta = ME.load_meta_data()
    sub = ME.filter_primary_rows(df_meta, "pH")
    eff = ME.compute_effects(sub, "pH", metric="MD")

    y = eff["yi"].to_numpy(float)
    v = eff["vi"].to_numpy(float)
    x = (eff["setting_group"] == "Controlled").to_numpy(float)
    X = np.column_stack([np.ones(len(y)), x])
    clusters = eff["site_cluster"].to_numpy()
    idx_list = [np.where(clusters == c)[0] for c in np.unique(clusters)]

    def reml_nll(params: np.ndarray) -> float:
        s2b, s2w = np.exp(params[0]), np.exp(params[1])
        XtViX = np.zeros((2, 2))
        XtViy = np.zeros(2)
        logdetV = 0.0
        for idx in idx_list:
            d = v[idx] + s2w
            di = 1.0 / d
            denom = 1.0 + s2b * di.sum()
            logdetV += np.log(d).sum() + np.log(denom)
            Xi, yi = X[idx], y[idx]
            ViXi = di[:, None] * Xi - (s2b / denom) * np.outer(di, (di[:, None] * Xi).sum(axis=0))
            Viyi = di * yi - (s2b / denom) * di * (di * yi).sum()
            XtViX += Xi.T @ ViXi
            XtViy += Xi.T @ Viyi
        beta = np.linalg.solve(XtViX, XtViy)
        quad = 0.0
        for idx in idx_list:
            d = v[idx] + s2w
            di = 1.0 / d
            denom = 1.0 + s2b * di.sum()
            ri = y[idx] - X[idx] @ beta
            Viri = di * ri - (s2b / denom) * di * (di * ri).sum()
            quad += float(ri @ Viri)
        _, logdet_x = np.linalg.slogdet(XtViX)
        return 0.5 * (logdetV + logdet_x + quad)

    res = optimize.minimize(reml_nll, [np.log(0.5), np.log(0.1)], method="Nelder-Mead")
    s2b, s2w = float(np.exp(res.x[0])), float(np.exp(res.x[1]))
    XtViX = np.zeros((2, 2))
    XtViy = np.zeros(2)
    for idx in idx_list:
        d = v[idx] + s2w
        di = 1.0 / d
        denom = 1.0 + s2b * di.sum()
        Xi, yi = X[idx], y[idx]
        ViXi = di[:, None] * Xi - (s2b / denom) * np.outer(di, (di[:, None] * Xi).sum(axis=0))
        Viyi = di * yi - (s2b / denom) * di * (di * yi).sum()
        XtViX += Xi.T @ ViXi
        XtViy += Xi.T @ Viyi
    beta = np.linalg.solve(XtViX, XtViy)
    cov = np.linalg.inv(XtViX)
    qm_joint = float(beta[1] ** 2 / cov[1, 1])
    p_joint = float(stats.chi2.sf(qm_joint, df=1))

    fld = ph_df[ph_df["label"].str.contains("Field")].iloc[0]
    ctl = ph_df[ph_df["label"].str.contains("Controlled")].iloc[0]
    qm_sep = float((ctl["est"] - fld["est"]) ** 2 / (ctl["se"] ** 2 + fld["se"] ** 2))
    p_sep = float(stats.chi2.sf(qm_sep, df=1))

    return pd.DataFrame([
        {
            "model": "Joint 3-level REML moderator (rma.mv shared sigma2_b, sigma2_w)",
            "k_total": int(len(eff)),
            "n_studies": int(eff["Study"].nunique()),
            "n_clusters": int(eff["site_cluster"].nunique()),
            "Q_M": qm_joint,
            "df": 1,
            "p_value": p_joint,
            "sigma2_between": s2b,
            "sigma2_within": s2w,
            "used_in_fig1b": True,
        },
        {
            "model": "Separate-REML subgroup Wald contrast (unpooled subgroup variances)",
            "k_total": int(len(eff)),
            "n_studies": int(eff["Study"].nunique()),
            "n_clusters": int(eff["site_cluster"].nunique()),
            "Q_M": qm_sep,
            "df": 1,
            "p_value": p_sep,
            "sigma2_between": np.nan,
            "sigma2_within": np.nan,
            "used_in_fig1b": False,
        },
    ])


def main() -> None:
    U.apply_nc_style()

    gm = pd.read_csv(_CP.INPUTS_DIR / "grid_master.csv")
    vg = gm[gm["viable"] == True].copy().reset_index(drop=True)

    sites_raw = pd.read_csv(_CP.OUTPUTS_DIR / "meta_sites.csv")
    forest = pd.read_csv(_CP.OUTPUTS_DIR / "meta_forest_summary.csv")
    dose_df = pd.read_csv(_CP.OUTPUTS_DIR / "meta_dose_redline.csv")
    gap_df = pd.read_csv(_CP.OUTPUTS_DIR / "meta_evidence_gap.csv")
    cv_pred = pd.read_csv(_CP.OUTPUTS_DIR / "calibration_cv_predictions.csv")

    ph_df = forest[forest["panel"] == "a"].copy().reset_index(drop=True)
    lnrr_all = forest[(forest["panel"] == "b") & (forest["variable"] != "Ca")].copy().reset_index(drop=True)
    # Focused 6 core endpoints for Main Fig. 1c (complete 15 endpoints remain in SI & Excel workbook)
    core_vars = ["Si", "Ca_exch", "SIC", "SOC", "Soil_CO2_flux", "Yield"]
    lnrr_core = lnrr_all.set_index("variable").loc[core_vars].reset_index()

    mod_df = compute_ph_moderator_tests(ph_df)
    qm_val = float(mod_df.loc[mod_df["used_in_fig1b"], "Q_M"].iloc[0])
    qm_p = float(mod_df.loc[mod_df["used_in_fig1b"], "p_value"].iloc[0])

    sites = sites_raw.drop_duplicates(subset=["Study", "Lon", "Lat"]).copy()

    plot_dir = _CP.SOURCE_DATA_DIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(plot_dir / "Fig.1.xlsx", engine="openpyxl") as xw:
        vg[["grid_id", "lon", "lat", "region", "cropland_ha", "pH_alternative_HWSD_D1"]].rename(
            columns={"pH_alternative_HWSD_D1": "topsoil_pH"}
        ).to_excel(xw, sheet_name="cropland_topsoil_pH", index=False)
        sites.to_excel(xw, sheet_name="wollastonite_sites", index=False)
        gap_df.to_excel(xw, sheet_name="ph_coverage_gap", index=False)
        ph_df.to_excel(xw, sheet_name="delta_ph_reml", index=False)
        mod_df.to_excel(xw, sheet_name="delta_ph_moderator_test", index=False)
        lnrr_core.to_excel(xw, sheet_name="lnrr_6core_main_fig1c", index=False)
        lnrr_all.to_excel(xw, sheet_name="lnrr_15endpoints_reml", index=False)
        cv_pred.to_excel(xw, sheet_name="c8_fmeta_loso_cv", index=False)
        dose_df.to_excel(xw, sheet_name="safe_dose_redline", index=False)

    # Subdued diverging pH colormap so trial markers dominate visually
    ph_cmap = LinearSegmentedColormap.from_list(
        "nc_ph_soft",
        ["#d98d77", "#e8b69d", "#f6e5cd", "#f6f7f5", "#b7d0e2", "#7ca4c4", "#5582aa"],
        N=256,
    )

    fig = plt.figure(figsize=(U.NC_DOUBLE_W, 114.0 * U.MM_TO_IN), facecolor="white")

    # Left column: Compact map (1a top) + 3-row paired dot plot (1a bottom)
    ax_a = fig.add_axes([0.012, 0.305, 0.425, 0.635])
    ax_gap = fig.add_axes([0.105, 0.088, 0.310, 0.165])

    # Right column: Generous space for statistical discoveries (1b Delta pH + 1c focused 6 endpoints)
    ax_b = fig.add_axes([0.585, 0.665, 0.395, 0.255])
    ax_c = fig.add_axes([0.585, 0.088, 0.395, 0.415])

    # ------------------------------------------------------------------
    # Panel a: Compact China topsoil pH map (low-contrast basemap; trials foregrounded)
    # ------------------------------------------------------------------
    mesh, _ = CM.plot_china_nc_map(
        ax_a,
        vg["lon"].to_numpy(float),
        vg["lat"].to_numpy(float),
        vg["pH_alternative_HWSD_D1"].to_numpy(float),
        cmap=ph_cmap,
        vmin=4.5,
        vmax=8.5,
        prov_lw=0.18,
        prov_color="#c6ced6",
        prov_alpha=0.75,
        country_lw=0.45,
        country_color="#49535c",
        dash_lw=0.60,
        mesh_alpha=0.75,
    )

    m_fld = sites["setting_group"] == "Field"
    sx_f, sy_f = CM.project_albers(sites.loc[m_fld, "Lon"].to_numpy(float), sites.loc[m_fld, "Lat"].to_numpy(float))
    sx_c, sy_c = CM.project_albers(sites.loc[~m_fld, "Lon"].to_numpy(float), sites.loc[~m_fld, "Lat"].to_numpy(float))
    ax_a.scatter(sx_c, sy_c, s=26, marker="o", facecolor=U.CORAL, edgecolor="white", lw=0.60, zorder=8)
    ax_a.scatter(sx_f, sy_f, s=34, marker="^", facecolor=U.INK, edgecolor="white", lw=0.65, zorder=9)

    cax = ax_a.inset_axes([0.02, 0.08, 0.42, 0.042])
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    cb.set_ticks([4.5, 5.5, 6.5, 7.5, 8.5])
    cb.ax.tick_params(labelsize=5.7, length=2.0, pad=1.4)
    cb.outline.set_linewidth(0.45)
    cb.set_label("Topsoil pH (HWSD v2.0)", fontsize=6.0, labelpad=1.8)

    leg_a = [
        Line2D([0], [0], marker="^", ls="", mfc=U.INK, mec="white", ms=5.4, label="Field trials"),
        Line2D([0], [0], marker="o", ls="", mfc=U.CORAL, mec="white", ms=5.0, label="Controlled trials"),
    ]
    ax_a.legend(handles=leg_a, loc="lower left", bbox_to_anchor=(0.00, 0.165),
                fontsize=5.8, handletextpad=0.35, labelspacing=0.22, frameon=False)
    ax_a.set_title("Chinese wollastonite trials (n = 24 studies)", pad=5, fontsize=7.5)
    U.add_panel_label(fig, ax_a, "a", dx_pt=-4, dy_pt=5, fontsize=9.0)

    # 3-row paired dot plot: National cropland share vs meta-observation share (46% vs 84% sole focus)
    y_g = np.arange(len(gap_df), dtype=float)
    crop_sh = gap_df["china_cropland_share_pct"].to_numpy(float)
    meta_sh = gap_df["meta_obs_share_pct"].to_numpy(float)

    for i in range(len(y_g)):
        hero = (i == 0)
        col_line = U.CORAL if hero else "#adb6bf"
        ax_gap.plot([crop_sh[i], meta_sh[i]], [y_g[i], y_g[i]], color=col_line,
                    lw=2.1 if hero else 1.15, zorder=2)
        ax_gap.scatter([crop_sh[i]], [y_g[i]], s=34 if hero else 24, facecolor="white",
                       edgecolor=U.BLUE if hero else U.SLATE, lw=1.25 if hero else 0.95, zorder=4)
        ax_gap.scatter([meta_sh[i]], [y_g[i]], s=38 if hero else 26,
                       facecolor=U.CORAL if hero else U.SLATE, edgecolor="white", lw=0.60, zorder=5)

    # Sole numeric emphasis: 46% vs 84% for acidic soils (pH < 6.5)
    ax_gap.text(0.5 * (crop_sh[0] + meta_sh[0]), y_g[0] - 0.25,
                f"{crop_sh[0]:.0f}% vs {meta_sh[0]:.0f}%",
                ha="center", va="bottom", fontsize=5.8, color=U.CORAL, fontweight="bold")

    ax_gap.set_yticks(y_g)
    ax_gap.set_yticklabels(["pH < 6.5", "6.5\u20137.5", "pH > 7.5"], fontsize=6.0)
    ax_gap.get_yticklabels()[0].set_fontweight("bold")
    ax_gap.get_yticklabels()[0].set_color(U.CORAL)
    ax_gap.invert_yaxis()
    ax_gap.set_xlim(0, 100)
    ax_gap.set_ylim(2.55, -0.82)
    ax_gap.set_xticks([0, 25, 50, 75, 100])
    ax_gap.tick_params(axis="x", labelsize=6.0)
    ax_gap.set_xlabel("Share of cropland area or meta obs. (%)", fontsize=6.4, labelpad=2.0)

    leg_gap = [
        Line2D([0], [0], marker="o", ls="", mfc="white", mec=U.SLATE, mew=1.1, ms=4.5, label="China cropland"),
        Line2D([0], [0], marker="o", ls="", mfc=U.CORAL, mec="white", ms=4.8, label="Meta obs. (n = 85)"),
    ]
    ax_gap.legend(handles=leg_gap, loc="lower right", bbox_to_anchor=(1.00, 0.00),
                  fontsize=5.35, handletextpad=0.25, labelspacing=0.18, frameon=False)

    # ------------------------------------------------------------------
    # Panel b: Soil acidity neutralization (clean white background, aligned Field vs Controlled)
    # ------------------------------------------------------------------
    yb = np.arange(len(ph_df))[::-1].astype(float)
    ax_b.axvline(0.0, color=U.SLATE, ls="--", lw=0.80, zorder=1)
    ph_cols = [U.INK, U.TEAL, U.CORAL]
    ph_short = ["Overall", "Field trials", "Controlled"]

    for yp, r, col in zip(yb, ph_df.itertuples(), ph_cols):
        mk = "D" if yp == 2 else "o"
        ax_b.plot([r.ci_lo, r.ci_hi], [yp, yp], color=col, lw=1.65, zorder=3)
        ax_b.scatter([r.est], [yp], s=30, marker=mk, facecolor=col, edgecolor="white", lw=0.55, zorder=4)
        ax_b.text(2.60, yp, f"{int(r.k)} ({int(r.n_clusters)})", va="center", ha="left",
                  fontsize=6.0, color=U.INK, fontweight="bold" if yp == 2 else "regular")

    ax_b.text(2.58, 2.55, "k (clusters)", va="bottom", ha="left", fontsize=5.6, color=U.SLATE, fontweight="bold")
    p_txt = "p < 0.001" if qm_p < 0.001 else f"p = {qm_p:.3f}"
    ax_b.text(3.38, -0.52, f"Between-setting: QM = {qm_val:.2f}, {p_txt}",
              fontsize=5.4, va="top", ha="right", color=U.SLATE)

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(ph_short, fontsize=6.5)
    ax_b.set_xlim(-0.22, 3.45)
    ax_b.set_ylim(-0.78, 2.55)
    ax_b.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax_b.tick_params(axis="x", labelsize=6.2)
    ax_b.set_xlabel("Soil pH shift, \u0394pH (treatment \u2212 control)", fontsize=6.8, labelpad=2.0)
    ax_b.set_title("Soil acidity neutralization (3-level REML)", pad=8, fontsize=7.5)
    U.add_panel_label(fig, ax_b, "b", dx_pt=-54, dy_pt=9, fontsize=9.0)

    # ------------------------------------------------------------------
    # Panel c: Focused 6-endpoint REML forest plot (SIC dark visual hero; neutral slate others)
    # ------------------------------------------------------------------
    short_names = {
        "Si": "Available Si",
        "Ca_exch": "Exchangeable Ca",
        "SIC": "Soil inorganic C (SIC)",
        "SOC": "Soil organic C (SOC)",
        "Soil_CO2_flux": "Soil CO2 flux",
        "Yield": "Crop yield (field)",
    }

    yc = np.arange(len(lnrr_core))[::-1].astype(float)
    # Subtle highlight strip behind SIC hero row (index 2 -> yc = 3.0)
    sic_y = float(yc[2])
    ax_c.axhspan(sic_y - 0.42, sic_y + 0.42, facecolor=U.TEAL_PALE, alpha=0.80, zorder=0)
    ax_c.axvline(0.0, color=U.SLATE, ls="--", lw=0.80, zorder=1)

    disp_labels = []
    for yp, r in zip(yc, lnrr_core.itertuples()):
        is_sic = (r.variable == "SIC")
        col = U.TEAL_DARK if is_sic else "#6c7a86"
        lw_ci = 2.2 if is_sic else 1.30
        ms_pt = 42 if is_sic else 24
        mk_pt = "D" if is_sic else "o"

        ax_c.plot([r.ci_lo, r.ci_hi], [yp, yp], color=col, lw=lw_ci, zorder=3)
        ax_c.scatter([r.est], [yp], s=ms_pt, marker=mk_pt, facecolor=col, edgecolor="white", lw=0.60, zorder=4)
        ax_c.text(1.75, yp, f"{int(r.k)} ({int(r.n_clusters)})", va="center", ha="left",
                  fontsize=6.0, color=U.TEAL_DARK if is_sic else U.INK,
                  fontweight="bold" if is_sic else "regular")
        disp_labels.append(short_names[r.variable])

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(disp_labels, fontsize=6.4)
    ax_c.get_yticklabels()[2].set_fontweight("bold")
    ax_c.get_yticklabels()[2].set_color(U.TEAL_DARK)

    ax_c.set_xlim(-0.42, 2.38)
    ax_c.set_ylim(-0.62, 5.62)
    ax_c.set_xticks([0.0, 0.5, 1.0, 1.5])
    ax_c.tick_params(axis="x", labelsize=6.2)
    ax_c.set_xlabel("Log response ratio, lnRR (95% CI)", fontsize=6.8, labelpad=2.0)

    ax_c_top = ax_c.twiny()
    ax_c_top.spines["right"].set_visible(False)
    ax_c_top.spines["bottom"].set_visible(False)
    ax_c_top.spines["top"].set_visible(True)
    ax_c_top.spines["top"].set_linewidth(0.55)
    ax_c_top.set_xlim(ax_c.get_xlim())
    pct_ticks = [-25, 0, 100, 300]
    ax_c_top.set_xticks([np.log(1.0 + p / 100.0) for p in pct_ticks])
    ax_c_top.set_xticklabels([f"{p:+d}%" if p != 0 else "0%" for p in pct_ticks], fontsize=5.9)
    ax_c_top.set_xlabel("Percentage change (%)", fontsize=6.5, labelpad=2.5)
    ax_c.text(1.73, 5.72, "k (clusters)", va="bottom", ha="left", fontsize=5.6, color=U.SLATE, fontweight="bold")

    U.add_panel_label(fig, ax_c, "c", dx_pt=-54, dy_pt=18, fontsize=9.0)

    U.export_and_audit(
        fig,
        pdf_name="Fig1_meta_empirical_NC_rev.pdf",
        qa_stem="Fig1_meta_empirical_NC_rev",
        exclude_axes=[cax, ax_c_top, ax_gap],
        column_groups=[["b", "c"]],
        run_alignment=True,
    )


if __name__ == "__main__":
    main()
