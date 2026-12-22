"""Kinetic model comparison (K0, K1, K2, K3) under strict nested LOSO-CV +
Audit of Bond grinding energy and 75-yr optimal P80 distribution (452.4 um check).

Models compared on n=12 empirical wollastonite weathering observations (3 studies):
  K0: Raw laboratory kinetics (f_meta = 1.0, n_H = 0.40)
  K1: Constant f_meta (training-fold median f_meta, n_H = 0.40)
  K2: pH-dependent f_meta: log10(f_meta,i) = a + b * (pH_i - 6), fit strictly inside training fold
  K3: Adjusted acid reaction order n_H in {0.1, 0.2, 0.3, 0.4}, with BOTH n_H and f_meta
      selected strictly inside each LOSO-CV training fold (nested CV).

All outputs written exclusively under 1128/data/ and 1128/figures/.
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
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
OUT_ROOT = _CP.ROOT
OUT_DATA = _CP.AUDIT_DATA_DIR
OUT_FIGS = _CP.OUT_FIG_DIR / "diagnostics"
BASE = _CP.ROOT
_CP.ensure_import_paths()
sys.path.insert(0, str(HERE))

import assumptions as A  # noqa: E402
import erw_model as M  # noqa: E402
import s06_size_horizon_sweep as I13  # noqa: E402

OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)

MAT = M.MATERIALS["wollastonite_w694"]
P80_REF = 75.0
N_H_CANDIDATES = (0.1, 0.2, 0.3, 0.4)


def make_kinetics(n_h: float) -> dict:
    return {
        "mechanisms": [
            {"name": "acid", "log_k": -5.37, "n_h": float(n_h), "ea_kj": 54.7},
            {"name": "neutral", "log_k": -8.88, "n_h": 0.0, "ea_kj": 54.7},
        ],
        "combine": "max",
        "t_ref": 298.15,
    }


def predict_pct(ph: float, temp_c: float, days: float, f_val: float, n_h: float = 0.40) -> float:
    kin = make_kinetics(n_h)
    r_bet = float(M.bet_rate(kin, np.array([ph]), np.array([temp_c + 273.15]))[0]) * f_val
    x = float(M.dissolved_fraction(np.array([r_bet]), np.array([days / 365.25]), MAT, P80_REF)[0])
    return x * 100.0


def invert_f(ph: float, temp_c: float, days: float, meas_pct: float, n_h: float = 0.40) -> float:
    kin = make_kinetics(n_h)
    target = meas_pct / 100.0
    r_lab = float(M.bet_rate(kin, np.array([ph]), np.array([temp_c + 273.15]))[0])
    years = days / 365.25

    def resid(log10_f: float) -> float:
        x = float(M.dissolved_fraction(np.array([r_lab * (10.0 ** log10_f)]), np.array([years]), MAT, P80_REF)[0])
        return x - target

    return float(10.0 ** brentq(resid, -8.0, 4.0, xtol=1e-10))


def calc_metrics(y_obs: np.ndarray, y_pred: np.ndarray, ph_arr: np.ndarray) -> dict:
    err = y_pred - y_obs
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_obs - np.mean(y_obs)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    pr, pp = pearsonr(y_obs, y_pred) if (len(y_obs) >= 3 and np.std(y_pred) > 1e-9) else (np.nan, np.nan)
    sr, sp = spearmanr(y_obs, y_pred) if (len(y_obs) >= 3 and np.std(y_pred) > 1e-9) else (np.nan, np.nan)
    r_ph, p_ph = pearsonr(ph_arr, err) if (len(y_obs) >= 3 and np.std(err) > 1e-9) else (np.nan, np.nan)
    return {
        "n": int(len(y_obs)),
        "R2": r2,
        "RMSE_pct": rmse,
        "MAE_pct": mae,
        "Bias_pct": bias,
        "Pearson_r": float(pr),
        "Pearson_p": float(pp),
        "Spearman_rho": float(sr),
        "Spearman_p": float(sp),
        "Residual_vs_pH_r": float(r_ph),
        "Residual_vs_pH_p": float(p_ph),
    }


def run_kinetic_comparison() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(_CP.INPUTS_DIR / "empirical_dissolution_n12.csv", encoding="utf-8-sig")
    y_obs = df["Weathering_measured_pct"].to_numpy(dtype=float)
    ph_arr = df["pH_mid"].to_numpy(dtype=float)
    studies = df["Study"].to_numpy()
    unique_studies = sorted(np.unique(studies))

    # Pre-invert f_i for each candidate n_H
    f_by_nh = {}
    for nh in N_H_CANDIDATES:
        f_by_nh[nh] = np.array([
            invert_f(r.pH_mid, r.T_eff_C, r.Duration_days, r.Weathering_measured_pct, n_h=nh)
            for r in df.itertuples()
        ])

    # Run both full n=12 and sensitivity excluding ID=51 (Ji'an 1 t/ha extreme outlier)
    metric_rows = []
    fold_rows = []
    pred_records = []

    for subset_name, mask_sub in (("All_n12", np.ones(len(df), dtype=bool)),
                                  ("Excl_ID51_n11", df["ID"].to_numpy() != 51)):
        sub_idx = np.where(mask_sub)[0]
        sub_df = df.iloc[sub_idx].reset_index(drop=True)
        y_sub = sub_df["Weathering_measured_pct"].to_numpy(dtype=float)
        ph_sub = sub_df["pH_mid"].to_numpy(dtype=float)
        st_sub = sub_df["Study"].to_numpy()
        n_sub = len(sub_df)

        preds = {k: np.empty(n_sub, dtype=float) for k in ("K0_Lab", "K1_Const_fmeta", "K2_pH_fmeta", "K3_Nested_nH")}
        # Also track fixed n_H LOSO-CV for diagnostics
        for nh in N_H_CANDIDATES:
            preds[f"K3_fixed_nH_{nh:.1f}"] = np.empty(n_sub, dtype=float)

        for hold_study in unique_studies:
            tr = st_sub != hold_study
            te = st_sub == hold_study
            tr_orig = sub_idx[tr]
            te_orig = sub_idx[te]

            # K0: Lab kinetics (f = 1.0, n_H = 0.40)
            for idx_local, idx_orig in zip(np.where(te)[0], te_orig):
                r = df.iloc[idx_orig]
                preds["K0_Lab"][idx_local] = predict_pct(r.pH_mid, r.T_eff_C, r.Duration_days, 1.0, n_h=0.40)

            # K1: Constant f_meta (median of training fold at n_H = 0.40)
            f_tr_04 = f_by_nh[0.4][tr_orig]
            f_med_k1 = float(np.median(f_tr_04))
            for idx_local, idx_orig in zip(np.where(te)[0], te_orig):
                r = df.iloc[idx_orig]
                preds["K1_Const_fmeta"][idx_local] = predict_pct(r.pH_mid, r.T_eff_C, r.Duration_days, f_med_k1, n_h=0.40)

            # K2: log10(f_meta) = a + b*(pH - 6) fit by OLS strictly on training fold
            x_tr = ph_sub[tr] - 6.0
            y_logf_tr = np.log10(f_tr_04)
            b_k2, a_k2 = np.polyfit(x_tr, y_logf_tr, 1)  # slope b, intercept a
            for idx_local, idx_orig in zip(np.where(te)[0], te_orig):
                r = df.iloc[idx_orig]
                f_hat = float(10.0 ** (a_k2 + b_k2 * (r.pH_mid - 6.0)))
                preds["K2_pH_fmeta"][idx_local] = predict_pct(r.pH_mid, r.T_eff_C, r.Duration_days, f_hat, n_h=0.40)

            # K3: Select best n_H in {0.1, 0.2, 0.3, 0.4} strictly inside training fold by training RMSE
            best_nh, best_fmed, best_tr_rmse = None, None, np.inf
            for nh in N_H_CANDIDATES:
                f_tr_nh = f_by_nh[nh][tr_orig]
                f_med_nh = float(np.median(f_tr_nh))
                y_tr_hat = np.array([
                    predict_pct(df.iloc[io].pH_mid, df.iloc[io].T_eff_C, df.iloc[io].Duration_days, f_med_nh, n_h=nh)
                    for io in tr_orig
                ])
                tr_rmse = float(np.sqrt(np.mean((y_tr_hat - y_sub[tr]) ** 2)))
                if tr_rmse < best_tr_rmse:
                    best_tr_rmse = tr_rmse
                    best_nh = nh
                    best_fmed = f_med_nh
                # Also record fixed-nH LOSO predictions
                for idx_local, idx_orig in zip(np.where(te)[0], te_orig):
                    r = df.iloc[idx_orig]
                    preds[f"K3_fixed_nH_{nh:.1f}"][idx_local] = predict_pct(
                        r.pH_mid, r.T_eff_C, r.Duration_days, f_med_nh, n_h=nh
                    )

            for idx_local, idx_orig in zip(np.where(te)[0], te_orig):
                r = df.iloc[idx_orig]
                preds["K3_Nested_nH"][idx_local] = predict_pct(
                    r.pH_mid, r.T_eff_C, r.Duration_days, best_fmed, n_h=best_nh
                )

            fold_rows.append({
                "subset": subset_name,
                "held_out_study": int(hold_study),
                "n_train": int(tr.sum()),
                "n_test": int(te.sum()),
                "K1_train_f_med": f_med_k1,
                "K2_train_a": float(a_k2),
                "K2_train_b": float(b_k2),
                "K3_selected_nH": best_nh,
                "K3_train_f_med": best_fmed,
                "K3_train_RMSE": best_tr_rmse,
            })

        for mname, y_hat in preds.items():
            metric_rows.append({
                "subset": subset_name,
                "model": mname,
                **calc_metrics(y_sub, y_hat, ph_sub),
            })

        if subset_name == "All_n12":
            for i in range(n_sub):
                r = sub_df.iloc[i]
                pred_records.append({
                    "ID": int(r.ID), "Study": int(r.Study), "Setting": r.Experiment_setting,
                    "Site": r.Site, "pH_mid": r.pH_mid, "Duration_days": r.Duration_days,
                    "Measured_pct": r.Weathering_measured_pct,
                    **{f"Pred_{k}": preds[k][i] for k in ("K0_Lab", "K1_Const_fmeta", "K2_pH_fmeta", "K3_Nested_nH",
                                                          "K3_fixed_nH_0.1", "K3_fixed_nH_0.2", "K3_fixed_nH_0.3", "K3_fixed_nH_0.4")},
                })

    # Also fit full-sample K2 parameters (for reporting)
    b_full, a_full = np.polyfit(ph_arr - 6.0, np.log10(f_by_nh[0.4]), 1)
    mask11 = df["ID"].to_numpy() != 51
    b_11, a_11 = np.polyfit(ph_arr[mask11] - 6.0, np.log10(f_by_nh[0.4][mask11]), 1)
    print(f"[K2 Full-sample fit] n=12: log10(f) = {a_full:.4f} + {b_full:.4f}*(pH-6) | "
          f"n=11 (excl ID51): log10(f) = {a_11:.4f} + {b_11:.4f}*(pH-6)")

    df_met = pd.DataFrame(metric_rows)
    df_fold = pd.DataFrame(fold_rows)
    df_pred = pd.DataFrame(pred_records)

    df_met.to_csv(_CP.OUTPUTS_DIR / "kinetics_k0_k3_loso_metrics.csv", index=False, encoding="utf-8-sig")
    df_fold.to_csv(_CP.OUTPUTS_DIR / "audit5_K0_K3_fold_params.csv", index=False, encoding="utf-8-sig")
    df_pred.to_csv(_CP.OUTPUTS_DIR / "kinetics_k0_k3_predictions.csv", index=False, encoding="utf-8-sig")
    print("[Audit 5] Saved audit5_K0_K3_*.csv")
    return df_met, df_fold, df_pred


def run_bond_and_75yr_p80_audit() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit Bond grinding energy (>=0 check) and full 75-yr optimal P80 distribution."""
    # 1. Bond energy table across all 20 sizes
    bond_rows = []
    for p80 in I13.P80_20:
        raw_bond = 10.0 * MAT.work_index * (1.0 / np.sqrt(p80) - 1.0 / np.sqrt(M.F80_UM))
        clamped_bond = M.grinding_energy_kwh_t(float(p80), MAT.work_index)
        bond_rows.append({
            "p80_um": p80,
            "raw_bond_formula_kwh_t": float(raw_bond),
            "model_clamped_bond_kwh_t": float(clamped_bond),
            "crushing_kwh_t": M.CRUSHING_KWH_T,
            "total_comminution_kwh_t": M.CRUSHING_KWH_T + float(clamped_bond),
            "is_negative_in_model": bool(clamped_bond < 0.0),
        })
    df_bond = pd.DataFrame(bond_rows)
    assert not df_bond["is_negative_in_model"].any(), "Negative Bond energy detected!"
    df_bond.to_csv(_CP.OUTPUTS_DIR / "bond_energy_check.csv", index=False, encoding="utf-8-sig")

    # 2. Full 75-yr optimal P80 distribution (area share per P80, median, IQR, mean)
    vgrid = I13.load_viable_grid()
    dist_rows = []
    summary_rows = []
    for rtier in ("central", "conservative"):
        rf = A.FIELD_RATE_SCENARIOS[rtier]
        for sc_name in ("S1_original_100", "S2_uniform_dry"):
            mode, val = I13.APP_COST_SCENARIOS[sc_name]
            res = I13.compute_grid_metrics(vgrid, I13.P80_20, 75.0, 2, rf, mode, val)
            dep, summ = I13.optimize_grid_p80(vgrid, res, I13.P80_20, allowed_indices=None)
            shares = summ.pop("shares_dict")
            pos = dep.loc[dep["valid_pos"]].sort_values("opt_p80_um")
            cw = pos["cropland_ha"].cumsum() / pos["cropland_ha"].sum()
            p25 = float(pos.loc[cw >= 0.25, "opt_p80_um"].iloc[0])
            p50 = float(pos.loc[cw >= 0.50, "opt_p80_um"].iloc[0])
            p75 = float(pos.loc[cw >= 0.75, "opt_p80_um"].iloc[0])
            p90 = float(pos.loc[cw >= 0.90, "opt_p80_um"].iloc[0])

            summary_rows.append({
                "rate_tier": rtier, "app_scenario": sc_name, "horizon_yr": 75,
                "area_weighted_mean_p80_um": summ["area_weighted_mean_p80_um"],
                "area_weighted_p25_p80_um": p25,
                "area_weighted_median_p80_um": p50,
                "area_weighted_p75_p80_um": p75,
                "area_weighted_p90_p80_um": p90,
                "share_le_100um": sum(v for k, v in shares.items() if k <= 100),
                "share_125_to_300um": sum(v for k, v in shares.items() if 125 <= k <= 300),
                "share_500_to_1000um": sum(v for k, v in shares.items() if 500 <= k <= 1000),
                "share_gt_1000um": sum(v for k, v in shares.items() if k > 1000),
                "weighted_cost_usd_t_co2": summ["weighted_cost_usd_t_co2"],
            })
            for p_k in I13.P80_20:
                sh = shares.get(float(p_k), 0.0)
                if sh > 0 or p_k in (10, 20, 50, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000):
                    dist_rows.append({
                        "rate_tier": rtier, "app_scenario": sc_name,
                        "p80_um": p_k, "area_share": sh, "area_pct": sh * 100.0,
                    })

    df_dist = pd.DataFrame(dist_rows)
    df_summ = pd.DataFrame(summary_rows)
    df_dist.to_csv(_CP.OUTPUTS_DIR / "audit6_75yr_p80_area_shares.csv", index=False, encoding="utf-8-sig")
    df_summ.to_csv(_CP.OUTPUTS_DIR / "audit6_75yr_p80_distribution_summary.csv", index=False, encoding="utf-8-sig")
    print("[Audit 6] Saved bond_energy_check.csv & audit6_75yr_p80_*.csv")
    return df_bond, df_summ


def make_figure(df_met: pd.DataFrame, df_pred: pd.DataFrame) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 4, figsize=(15.2, 3.8), sharex=True, sharey=True)
    models = [
        ("K0_Lab", "a | K0: Lab kinetics (f = 1)"),
        ("K1_Const_fmeta", "b | K1: Constant f_meta"),
        ("K2_pH_fmeta", "c | K2: pH-dependent f_meta"),
        ("K3_Nested_nH", "d | K3: Nested n_H selection"),
    ]
    study_cols = {7: "#2563eb", 12: "#d97706", 13: "#059669"}
    study_labs = {7: "Study 7 (Pot)", 12: "Study 12 (Column)", 13: "Study 13 (Paddy)"}
    m_all = df_met[df_met["subset"] == "All_n12"].set_index("model")

    for ax, (mkey, title) in zip(axes, models):
        for st, grp in df_pred.groupby("Study"):
            ax.scatter(grp["Measured_pct"], grp[f"Pred_{mkey}"], s=50, color=study_cols[st],
                       edgecolors="black", lw=0.6, label=study_labs[st], zorder=4)
        ax.plot([0, 100], [0, 100], "k--", lw=0.9, alpha=0.7)
        row = m_all.loc[mkey]
        ax.text(0.04, 0.96,
                f"LOSO-CV (n=12)\nR² = {row['R2']:.2f}\nRMSE = {row['RMSE_pct']:.1f}%\nMAE = {row['MAE_pct']:.1f}%\nBias = {row['Bias_pct']:+.1f}%",
                transform=ax.transAxes, va="top", fontsize=7.2,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d1d5db", alpha=0.92))
        ax.set_xlim(0, 103)
        ax.set_ylim(0, 103)
        ax.set_title(title)
        ax.set_xlabel("Measured weathering (%)")
        ax.grid(alpha=0.25, ls=":")
    axes[0].set_ylabel("LOSO-CV predicted weathering (%)")
    axes[3].legend(frameon=False, loc="lower right", fontsize=6.8)

    fig.tight_layout()
    fig.savefig(OUT_FIGS / "Fig1128_8_K0_K1_K2_K3_LOSO_CV.pdf", bbox_inches="tight")
    fig.savefig(OUT_FIGS / "Fig1128_8_K0_K1_K2_K3_LOSO_CV.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig1128_8_K0_K1_K2_K3_LOSO_CV.pdf / .png")


def main() -> None:
    df_met, df_fold, df_pred = run_kinetic_comparison()
    df_bond, df_summ = run_bond_and_75yr_p80_audit()
    make_figure(df_met, df_pred)

    print("\n=== K0-K3 LOSO-CV METRICS (All n=12) ===")
    print(df_met[df_met["subset"] == "All_n12"][
        ["model", "R2", "RMSE_pct", "MAE_pct", "Bias_pct", "Pearson_r", "Residual_vs_pH_r"]
    ].round(3).to_string(index=False))

    print("\n=== K0-K3 LOSO-CV METRICS (Excl ID=51, n=11) ===")
    print(df_met[df_met["subset"] == "Excl_ID51_n11"][
        ["model", "R2", "RMSE_pct", "MAE_pct", "Bias_pct", "Pearson_r", "Residual_vs_pH_r"]
    ].round(3).to_string(index=False))

    print("\n=== FOLD-LEVEL PARAMETERS (All n=12) ===")
    print(df_fold[df_fold["subset"] == "All_n12"].round(4).to_string(index=False))

    print("\n=== BOND ENERGY CHECK (>=500 um) ===")
    print(df_bond[df_bond["p80_um"] >= 500].round(3).to_string(index=False))

    print("\n=== 75-YR OPTIMAL P80 DISTRIBUTION SUMMARY ===")
    print(df_summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
