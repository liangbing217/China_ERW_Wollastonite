"""Three-level random-effects REML meta-analysis engine for Chinese wollastonite trials.

Implements exact three-level REML estimation (identical to metafor::rma.mv with
random = ~ 1 | site_cluster / obs_id, method = 'REML') via closed-form Sherman-Morrison
covariance inversion, plus standard two-level REML fallback when each cluster has 1 observation.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LIB = str(_Path(__file__).resolve().parent)
if _LIB not in _sys.path:
    _sys.path.insert(0, _LIB)
import config_paths as _CP  # noqa: E402
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import optimize, stats

BASE = _CP.ROOT
XLSX = _CP.INPUTS_DIR / "Wollastonite_meta_data.xlsx"


def assign_site_cluster(row: pd.Series) -> str:
    s = int(row["Study"])
    site = str(row.get("Site_label", "") or "").strip()
    if s in (1, 4, 17, 19):
        return "XSBN_Rubber_2021"
    if s in (3, 10):
        return "Shenyang_Paddy_2022"
    if s == 13:
        return f"S13_Paddy_{site}" if site else "S13_Paddy"
    if s in (7, 12):
        return f"S{s}_{site}" if site else f"S{s}"
    if s in (11, 20, 24):
        return f"S{s}_{site}" if site else f"S{s}"
    if s == 16:
        return f"S16_{site}" if site else "S16"
    return f"S{s:02d}"


def load_meta_data(xlsx_path: Path = XLSX) -> pd.DataFrame:
    df = pd.read_excel(xlsx_path, sheet_name="data")
    df["ID"] = pd.to_numeric(df["ID"], errors="coerce").astype("Int64")
    df["Study"] = pd.to_numeric(df["Study"], errors="coerce").astype("Int64")
    df["site_cluster"] = df.apply(assign_site_cluster, axis=1)
    df["setting_group"] = np.where(df["Experiment_setting"] == "Field", "Field", "Controlled")
    return df


def filter_primary_rows(df: pd.DataFrame, var: str) -> pd.DataFrame:
    """Apply transparent, non-redundant ecological & statistical inclusion rules per endpoint."""
    cc, tc = f"{var}_control", f"{var}_treatment"
    sdc, sdt = f"{var}_SD_control", f"{var}_SD_treatment"
    if cc not in df.columns or tc not in df.columns:
        return df.iloc[0:0].copy()

    sub = df.copy()
    for col in (cc, tc, sdc, sdt, "control_n", "treatment_n"):
        if col in sub.columns:
            sub[col] = pd.to_numeric(sub[col], errors="coerce")

    ok = sub[cc].notna() & sub[tc].notna() & sub["control_n"].notna() & sub["treatment_n"].notna()
    if sdc in sub.columns and sdt in sub.columns:
        ok = ok & sub[sdc].notna() & sub[sdt].notna()
    sub = sub.loc[ok].copy()
    if sub.empty:
        return sub

    whole_profile_only = {"Biomass", "Root_biomass", "Leach_DIC", "Leach_Ca", "Leach_Mg"}
    sub = sub.loc[~((sub["Study"] == 1) & (sub["Compartment"] == "Rhizosheath"))]
    if var not in whole_profile_only:
        sub = sub.loc[~((sub["Study"] == 6) & (sub["Compartment"].isin(["organic horizon", "whole profile + leachate"])))]
    sub = sub.loc[~((sub["Study"] == 10) & (sub["Soil_layer"].isin(["20-40", "40-60"])))]

    xsbn = sub["site_cluster"] == "XSBN_Rubber_2021"
    if xsbn.any():
        xsbn_studies = set(sub.loc[xsbn, "Study"].dropna().astype(int))
        if 4 in xsbn_studies:
            sub = sub.loc[~(xsbn & (sub["Study"] != 4))]
        elif 1 in xsbn_studies and 17 in xsbn_studies:
            sub = sub.loc[~(xsbn & (sub["Study"] == 17))]

    sy = sub["site_cluster"] == "Shenyang_Paddy_2022"
    if sy.any():
        sy_studies = set(sub.loc[sy, "Study"].dropna().astype(int))
        if 3 in sy_studies and 10 in sy_studies:
            sub = sub.loc[~(sy & (sub["Study"] == 10))]

    s16 = sub["Study"] == 16
    if s16.any() and (sub.loc[s16, "Duration_days"] == 60).any():
        sub = sub.loc[~(s16 & (sub["Duration_days"] != 60))]

    return sub.reset_index(drop=True)


def compute_effects(sub: pd.DataFrame, var: str, metric: str = "lnRR") -> pd.DataFrame:
    """Compute per-observation effect size yi and sampling variance vi."""
    cc, tc = f"{var}_control", f"{var}_treatment"
    sdc, sdt = f"{var}_SD_control", f"{var}_SD_treatment"
    df = sub.copy()
    mc = df[cc].to_numpy(dtype=float)
    mt = df[tc].to_numpy(dtype=float)
    sc = df[sdc].to_numpy(dtype=float)
    st = df[sdt].to_numpy(dtype=float)
    nc = df["control_n"].to_numpy(dtype=float)
    nt = df["treatment_n"].to_numpy(dtype=float)

    if metric == "lnRR":
        valid = (mc > 0) & (mt > 0) & (nc > 0) & (nt > 0)
        df = df.loc[valid].copy()
        mc, mt, sc, st, nc, nt = mc[valid], mt[valid], sc[valid], st[valid], nc[valid], nt[valid]
        yi = np.log(mt / mc)
        vi = (st ** 2) / (nt * (mt ** 2)) + (sc ** 2) / (nc * (mc ** 2))
        vi = np.maximum(vi, 1e-8)
    elif metric == "MD":
        valid = (nc > 0) & (nt > 0)
        df = df.loc[valid].copy()
        mc, mt, sc, st, nc, nt = mc[valid], mt[valid], sc[valid], st[valid], nc[valid], nt[valid]
        yi = mt - mc
        vi = (st ** 2) / nt + (sc ** 2) / nc
        vi = np.maximum(vi, 1e-8)
    elif metric == "hedges_g":
        valid = (nc > 1) & (nt > 1)
        df = df.loc[valid].copy()
        mc, mt, sc, st, nc, nt = mc[valid], mt[valid], sc[valid], st[valid], nc[valid], nt[valid]
        dof = nc + nt - 2.0
        sp = np.sqrt(((nc - 1.0) * sc ** 2 + (nt - 1.0) * st ** 2) / dof)
        sp = np.where(sp > 1e-12, sp, np.maximum(np.abs(mt - mc) * 0.1, 1e-6))
        J = 1.0 - 3.0 / (4.0 * dof - 1.0)
        g = J * (mt - mc) / sp
        vi = (nc + nt) / (nc * nt) + (g ** 2) / (2.0 * (nc + nt))
        yi = g
    else:
        raise ValueError(f"Unknown metric: {metric}")

    df["yi"] = yi
    df["vi"] = vi
    return df.reset_index(drop=True)


def fit_three_level_reml(yi: np.ndarray, vi: np.ndarray, clusters: np.ndarray) -> dict:
    """Exact 3-level random-effects REML: y_ij = mu + u_cluster + e_obs + eps_ij."""
    yi = np.asarray(yi, dtype=float)
    vi = np.asarray(vi, dtype=float)
    clusters = np.asarray(clusters)
    k = len(yi)
    uniq_c = np.unique(clusters)
    n_c = len(uniq_c)

    if k == 0:
        return {"k": 0, "n_clusters": 0, "est": np.nan, "se": np.nan, "ci_lo": np.nan,
                "ci_hi": np.nan, "p": np.nan, "tau2_b": np.nan, "tau2_w": np.nan, "I2": np.nan}
    if k == 1:
        se = float(np.sqrt(vi[0]))
        return {"k": 1, "n_clusters": 1, "est": float(yi[0]), "se": se,
                "ci_lo": float(yi[0] - 1.96 * se), "ci_hi": float(yi[0] + 1.96 * se),
                "p": float(2 * stats.norm.sf(abs(yi[0] / se))),
                "tau2_b": 0.0, "tau2_w": 0.0, "I2": 0.0}

    grp_idx = [np.where(clusters == c)[0] for c in uniq_c]
    has_multi = any(len(idx) > 1 for idx in grp_idx)

    def eval_reml(tb: float, tw: float) -> tuple[float, float, float]:
        logdet_V = 0.0
        sum_1V1 = 0.0
        sum_1Vy = 0.0
        sum_yVy = 0.0

        for idx in grp_idx:
            d = vi[idx] + tw
            inv_d = 1.0 / d
            s_d = float(np.sum(inv_d))
            denom = 1.0 + tb * s_d
            logdet_V += float(np.sum(np.log(d))) + float(np.log(denom))

            yc = yi[idx]
            s_dy = float(np.sum(inv_d * yc))
            s_dyy = float(np.sum(inv_d * yc * yc))

            sum_1V1 += s_d / denom
            sum_1Vy += s_dy / denom
            sum_yVy += s_dyy - (tb * s_dy * s_dy) / denom

        mu = sum_1Vy / sum_1V1
        rss = sum_yVy - 2.0 * mu * sum_1Vy + (mu * mu) * sum_1V1
        n2ll = logdet_V + float(np.log(sum_1V1)) + rss
        se = float(np.sqrt(1.0 / sum_1V1))
        return n2ll, float(mu), se

    y_var = float(np.var(yi, ddof=1)) if k > 1 else 0.0
    scale = max(y_var, float(np.median(vi)), 1e-6)

    if has_multi and n_c >= 2:
        def obj(params):
            tb, tw = float(params[0]), float(params[1])
            return eval_reml(tb, tw)[0]

        best = None
        for init in [(0.0, 0.0), (scale * 0.5, scale * 0.1), (scale * 0.1, scale * 0.5), (scale, scale)]:
            res = optimize.minimize(
                obj, x0=np.array(init, dtype=float),
                bounds=[(0.0, scale * 500.0), (0.0, scale * 500.0)],
                method="L-BFGS-B",
            )
            if best is None or res.fun < best.fun:
                best = res
        tb_hat, tw_hat = float(best.x[0]), float(best.x[1])
    else:
        def obj1(x):
            v = float(x[0])
            return eval_reml(v, 0.0)[0] if n_c >= 2 else eval_reml(0.0, v)[0]

        best = None
        for init in [0.0, scale * 0.25, scale]:
            res = optimize.minimize(
                obj1, x0=np.array([init], dtype=float),
                bounds=[(0.0, scale * 500.0)],
                method="L-BFGS-B",
            )
            if best is None or res.fun < best.fun:
                best = res
        if n_c >= 2:
            tb_hat, tw_hat = float(best.x[0]), 0.0
        else:
            tb_hat, tw_hat = 0.0, float(best.x[0])

    _, mu_hat, se_hat = eval_reml(tb_hat, tw_hat)

    w_fe = 1.0 / vi
    mu_fe = float(np.sum(w_fe * yi) / np.sum(w_fe))
    Q = float(np.sum(w_fe * (yi - mu_fe) ** 2))
    s2_typ = float((k - 1.0) * np.sum(w_fe) / (np.sum(w_fe) ** 2 - np.sum(w_fe ** 2))) if k > 1 else 0.0
    tau2_tot = tb_hat + tw_hat
    I2_tot = float(tau2_tot / (tau2_tot + s2_typ) * 100.0) if (tau2_tot + s2_typ) > 0 else 0.0

    z = mu_hat / se_hat if se_hat > 0 else 0.0
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    ci_lo = mu_hat - 1.959964 * se_hat
    ci_hi = mu_hat + 1.959964 * se_hat

    return {
        "k": int(k),
        "n_clusters": int(n_c),
        "est": float(mu_hat),
        "se": float(se_hat),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "z": float(z),
        "p": float(p_val),
        "tau2_b": float(tb_hat),
        "tau2_w": float(tw_hat),
        "Q": float(Q),
        "I2": float(I2_tot),
    }


def lnrr_to_pct(val: float) -> float:
    return float((np.exp(val) - 1.0) * 100.0)


def sig_stars(p: float) -> str:
    if np.isnan(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"
