"""Item 4 (1128 enhancement):
  Empirical calibration and cross-validation of the wollastonite weathering model.
  - Calibration P80 sensitivity: 50, 75, 100 um (+58 um reference) Brent-root inversion of f_meta.
  - Cross-validation on n=12 observations (3 studies, 4 sites):
      * Leave-One-Study-Out CV (LOSO-CV, 3 folds)
      * Leave-One-Site-Out CV (4 folds)
      * Leave-One-Observation-Out CV (LOO-CV, 12 folds)
      * In-sample fit (full n=12 and excluding ID=51 low-dose outlier n=11)
  - Metrics: R2, RMSE, MAE, Bias, Pearson r, Spearman rho, residual vs pH correlation.
  - Propagation of 50/75/100 um calibrated f_meta into national 75-yr model (P2 & P1).

Strictly read-only on parent code/data; all outputs written under 1128/data/.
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

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
OUT_ROOT = _CP.ROOT
OUT_DATA = _CP.AUDIT_DATA_DIR
BASE = _CP.ROOT
_CP.ensure_import_paths()
sys.path.insert(0, str(HERE))

import assumptions as A  # noqa: E402
import erw_model as M  # noqa: E402
import s06_size_horizon_sweep as I13  # noqa: E402

OUT_DATA.mkdir(parents=True, exist_ok=True)
MAT = M.MATERIALS["wollastonite_w694"]


def predict_weathering_pct(ph: float, temp_c: float, duration_days: float,
                           p80_um: float, f_meta: float) -> float:
    r_bet = float(M.bet_rate(MAT.kinetics, np.array([ph]), np.array([temp_c + 273.15]))[0]) * f_meta
    years = duration_days / 365.25
    x = float(M.dissolved_fraction(np.array([r_bet]), np.array([years]), MAT, p80_um)[0])
    return x * 100.0


def invert_f_meta(ph: float, temp_c: float, duration_days: float,
                  p80_um: float, meas_pct: float) -> float:
    target = meas_pct / 100.0
    r_lab = float(M.bet_rate(MAT.kinetics, np.array([ph]), np.array([temp_c + 273.15]))[0])
    years = duration_days / 365.25

    def resid(log10_f: float) -> float:
        f_val = 10.0 ** log10_f
        x = float(M.dissolved_fraction(np.array([r_lab * f_val]), np.array([years]), MAT, p80_um)[0])
        return x - target

    lo, hi = -6.0, 2.0
    return float(10.0 ** brentq(resid, lo, hi, xtol=1e-10))


def calc_metrics(y_obs: np.ndarray, y_pred: np.ndarray, ph_arr: np.ndarray) -> dict:
    err = y_pred - y_obs
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_obs - np.mean(y_obs)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    pr, pp = pearsonr(y_obs, y_pred) if len(y_obs) >= 3 else (np.nan, np.nan)
    sr, sp = spearmanr(y_obs, y_pred) if len(y_obs) >= 3 else (np.nan, np.nan)
    res_ph_r, res_ph_p = pearsonr(ph_arr, err) if len(y_obs) >= 3 else (np.nan, np.nan)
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
        "Residual_vs_pH_r": float(res_ph_r),
        "Residual_vs_pH_p": float(res_ph_p),
    }


def main() -> None:
    src = _CP.INPUTS_DIR / "empirical_dissolution_n12.csv"
    df = pd.read_csv(src, encoding="utf-8-sig")
    assert len(df) == 12, f"Expected 12 rows, got {len(df)}"

    # 1. Calibration P80 sensitivity: 50, 58, 75, 100 um
    p80_refs = (50.0, 58.0, 75.0, 100.0)
    cal_rows = []
    inv_table = df[["ID", "Study", "Experiment_setting", "Site", "Dose_t_ha",
                    "Duration_days", "pH_init", "pH_end", "pH_mid", "T_eff_C",
                    "Weathering_measured_pct", "Weathering_basis"]].copy()

    for p_ref in p80_refs:
        f_vals = [
            invert_f_meta(r.pH_mid, r.T_eff_C, r.Duration_days, p_ref, r.Weathering_measured_pct)
            for r in df.itertuples()
        ]
        f_arr = np.array(f_vals)
        inv_table[f"f_meta_p80_{int(p_ref)}um"] = f_arr
        cal_rows.append({
            "calibration_p80_um": p_ref,
            "n_obs": len(f_arr),
            "f_meta_median_central": float(np.median(f_arr)),
            "f_meta_geom_mean": float(np.exp(np.mean(np.log(f_arr)))),
            "f_meta_p10_empirical_cons": float(np.percentile(f_arr, 10, method="inverted_cdf")),
            "f_meta_p10_linear": float(np.percentile(f_arr, 10)),
            "f_meta_p25": float(np.percentile(f_arr, 25)),
            "f_meta_p75_opt": float(np.percentile(f_arr, 75)),
            "f_meta_min": float(np.min(f_arr)),
            "f_meta_max": float(np.max(f_arr)),
            "ratio_to_75um_median": float(np.median(f_arr) / np.median(inv_table["f_meta_p80_75um"])) if "f_meta_p80_75um" in inv_table.columns else np.nan,
        })

    # Recompute exact ratio_to_75um_median
    med_75 = float(np.median(inv_table["f_meta_p80_75um"]))
    for row in cal_rows:
        row["ratio_to_75um_median"] = row["f_meta_median_central"] / med_75

    # Consistency check against frozen Bridge2 75 um values
    max_diff = float(np.max(np.abs(inv_table["f_meta_p80_75um"] - df["f_field_mid_pH"])))
    print(f"[Item 4] Inversion check vs Bridge2 75 um: max abs diff = {max_diff:.2e}")

    pd.DataFrame(cal_rows).to_csv(_CP.OUTPUTS_DIR / "calibration_p80_sensitivity.csv", index=False, encoding="utf-8-sig")
    inv_table.to_csv(_CP.OUTPUTS_DIR / "item4_obs_inversions_by_p80.csv", index=False, encoding="utf-8-sig")

    # 2. Cross-validation at reference P80 = 75 um (and sensitivity at 50 & 100 um)
    pred_rows = []
    metric_rows = []
    for p_ref in (50.0, 75.0, 100.0):
        f_col = f"f_meta_p80_{int(p_ref)}um"
        f_all = inv_table[f_col].to_numpy()
        y_obs = inv_table["Weathering_measured_pct"].to_numpy()
        ph_arr = inv_table["pH_mid"].to_numpy()

        for agg_name, agg_fn in (("median", np.median), ("geom_mean", lambda a: float(np.exp(np.mean(np.log(a)))))):
            # (a) In-sample full n=12
            f_full = float(agg_fn(f_all))
            y_in = np.array([
                predict_weathering_pct(r.pH_mid, r.T_eff_C, r.Duration_days, p_ref, f_full)
                for r in inv_table.itertuples()
            ])
            metric_rows.append({
                "calibration_p80_um": p_ref, "cv_scheme": "In_sample_n12",
                "estimator": agg_name, "f_meta_used_mean": f_full,
                **calc_metrics(y_obs, y_in, ph_arr),
            })

            # (b) In-sample excluding ID=51 (Ji'an 1 t/ha outlier)
            mask_no51 = inv_table["ID"].to_numpy() != 51
            f_no51 = float(agg_fn(f_all[mask_no51]))
            y_in_no51 = np.array([
                predict_weathering_pct(r.pH_mid, r.T_eff_C, r.Duration_days, p_ref, f_no51)
                for r in inv_table.loc[mask_no51].itertuples()
            ])
            metric_rows.append({
                "calibration_p80_um": p_ref, "cv_scheme": "In_sample_excl_ID51_n11",
                "estimator": agg_name, "f_meta_used_mean": f_no51,
                **calc_metrics(y_obs[mask_no51], y_in_no51, ph_arr[mask_no51]),
            })

            # (c) Leave-One-Study-Out CV (3 folds)
            y_loso = np.empty(len(inv_table))
            f_loso_used = np.empty(len(inv_table))
            for i, r in enumerate(inv_table.itertuples()):
                train_mask = inv_table["Study"].to_numpy() != r.Study
                f_tr = float(agg_fn(f_all[train_mask]))
                f_loso_used[i] = f_tr
                y_loso[i] = predict_weathering_pct(r.pH_mid, r.T_eff_C, r.Duration_days, p_ref, f_tr)
            metric_rows.append({
                "calibration_p80_um": p_ref, "cv_scheme": "LOSO_CV_3studies",
                "estimator": agg_name, "f_meta_used_mean": float(np.mean(f_loso_used)),
                **calc_metrics(y_obs, y_loso, ph_arr),
            })

            # (d) Leave-One-Site-Out CV (4 folds)
            y_losite = np.empty(len(inv_table))
            f_losite_used = np.empty(len(inv_table))
            for i, r in enumerate(inv_table.itertuples()):
                train_mask = inv_table["Site"].to_numpy() != r.Site
                f_tr = float(agg_fn(f_all[train_mask]))
                f_losite_used[i] = f_tr
                y_losite[i] = predict_weathering_pct(r.pH_mid, r.T_eff_C, r.Duration_days, p_ref, f_tr)
            metric_rows.append({
                "calibration_p80_um": p_ref, "cv_scheme": "Leave_One_Site_Out_4sites",
                "estimator": agg_name, "f_meta_used_mean": float(np.mean(f_losite_used)),
                **calc_metrics(y_obs, y_losite, ph_arr),
            })

            # (e) Leave-One-Observation-Out CV (12 folds)
            y_loo = np.empty(len(inv_table))
            f_loo_used = np.empty(len(inv_table))
            for i, r in enumerate(inv_table.itertuples()):
                train_mask = np.arange(len(inv_table)) != i
                f_tr = float(agg_fn(f_all[train_mask]))
                f_loo_used[i] = f_tr
                y_loo[i] = predict_weathering_pct(r.pH_mid, r.T_eff_C, r.Duration_days, p_ref, f_tr)
            metric_rows.append({
                "calibration_p80_um": p_ref, "cv_scheme": "LOO_CV_12obs",
                "estimator": agg_name, "f_meta_used_mean": float(np.mean(f_loo_used)),
                **calc_metrics(y_obs, y_loo, ph_arr),
            })

            # Save observation-level predictions for median estimator at 75 um (primary)
            if p_ref == 75.0 and agg_name == "median":
                for i, r in enumerate(inv_table.itertuples()):
                    pred_rows.append({
                        "ID": r.ID, "Study": r.Study, "Setting": r.Experiment_setting,
                        "Site": r.Site, "Dose_t_ha": r.Dose_t_ha, "Duration_days": r.Duration_days,
                        "pH_init": r.pH_init, "pH_end": r.pH_end, "pH_mid": r.pH_mid,
                        "T_eff_C": r.T_eff_C, "Measured_pct": r.Weathering_measured_pct,
                        "f_meta_obs_75um": f_all[i],
                        "Pred_in_sample_pct": y_in[i],
                        "Pred_LOSO_pct": y_loso[i],
                        "f_meta_LOSO_train": f_loso_used[i],
                        "Pred_LOSite_pct": y_losite[i],
                        "Pred_LOO_pct": y_loo[i],
                        "Resid_LOSO_pct": y_loso[i] - r.Weathering_measured_pct,
                    })

    pd.DataFrame(pred_rows).to_csv(_CP.OUTPUTS_DIR / "calibration_cv_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(metric_rows).to_csv(_CP.OUTPUTS_DIR / "item4_cv_metrics.csv", index=False, encoding="utf-8-sig")

    # 3. Propagate 50, 75, 100 um calibrated f_meta into national 75-yr simulations
    vgrid = I13.load_viable_grid()
    prop_rows = []
    for row in cal_rows:
        if row["calibration_p80_um"] not in (50.0, 75.0, 100.0):
            continue
        for tier_label, f_col in (("Central_median", "f_meta_median_central"),
                                  ("Conservative_p10", "f_meta_p10_empirical_cons")):
            rf = row[f_col]
            for pathway in (2, 1):
                res = I13.compute_grid_metrics(vgrid, I13.P80_20, 75.0, pathway, rf, "threshold", 100.0)
                _, summ = I13.optimize_grid_p80(vgrid, res, I13.P80_20, allowed_indices=None)
                summ.pop("shares_dict")
                # Also 100 um fixed dissolved fraction at 1, 10, 75 yr
                r_eff = M.effective_bet_rate(MAT.kinetics, vgrid, rate_factor=rf, use_moisture=True)
                area = vgrid["cropland_ha"].to_numpy(dtype=float)
                x1 = float(np.average(M.dissolved_fraction(r_eff, 1.0, MAT, 100.0), weights=area))
                x10 = float(np.average(M.dissolved_fraction(r_eff, 10.0, MAT, 100.0), weights=area))
                x75 = float(np.average(M.dissolved_fraction(r_eff, 75.0, MAT, 100.0), weights=area))
                prop_rows.append({
                    "calibration_p80_um": row["calibration_p80_um"],
                    "rate_tier": tier_label,
                    "f_meta": rf,
                    "pathway": f"Pathway_{pathway}",
                    "X_100um_1yr": x1,
                    "X_100um_10yr": x10,
                    "X_100um_75yr": x75,
                    **summ,
                })
    pd.DataFrame(prop_rows).to_csv(_CP.OUTPUTS_DIR / "calibration_national_propagation.csv", index=False, encoding="utf-8-sig")
    print("[Item 4] Saved item4_*.csv")


if __name__ == "__main__":
    main()
