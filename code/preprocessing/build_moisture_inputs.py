"""Build 0.5-degree monthly soil-moisture & freeze limitation inputs for China's croplands.

Sources
-------
1. ERA5-Land 2001-2020 monthly climatology (0.5 deg, 360x720):
   ERA5/monthly/processed/0p5/climatology_0p5_monthly.nc
   Variables: swvl1 (0-7 cm volumetric soil water, m3/m3), soil_temp_c (0-7 cm soil temp, C).
2. HWSD v2.0 bulk density (0-20 cm) via china_cacd2021_model_inputs.csv:
   porosity phi = clip(1 - bulk_density / 2.65, 0.30, 0.65).
3. Lembrechts SBIO1 0-15 cm annual mean soil temperature (from grid_master.csv):
   monthly ERA5 soil temperature is bias-adjusted so its 12-month mean equals the
   Lembrechts annual mean (preserving the annual soil temperature baseline while adding
   ERA5-Land seasonality and frozen-soil cutoff T <= 0 C).

Nonlinear moisture limitation
-----------------------------
    s_eff(m) = clip((swvl1(m) - theta_r) / (phi - theta_r), 0, 1),   theta_r = 0.04 m3/m3
    f(theta_m) = s_eff(m)^alpha * I(T_adj(m) > 0 C)

Primary exponent alpha = 1.5 (nonlinear unsaturated water-rock contact scaling;
Cipolla et al. 2021; Calabrese et al. 2022; Anand et al. 2026), with sensitivity
variants alpha = 1.0 (linear), alpha = 2.0 (steep pore-connectivity), and an
irrigated warm-season floor (s_eff >= 0.60 when T_adj > 5 C).

Output
------
    data/grid_moisture_0p5.csv
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LIB = str(_Path(__file__).resolve().parent.parent / "lib")
if _LIB not in _sys.path:
    _sys.path.insert(0, _LIB)
import config_paths as _CP  # noqa: E402
import os
import sys
import time
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import erw_model as M                                       # noqa: E402

PKG = _CP.ROOT
ROOT = _CP.ROOT
DATA = _CP.INPUTS_DIR
ANALYSIS = _CP.RAW_THIRD_PARTY_DIR / "cacd_inputs"
ERA5_CLIM = _CP.RAW_THIRD_PARTY_DIR / "ERA5/climatology_0p5_monthly.nc"


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.stem + ".part" + path.suffix)
    frame.to_csv(tmp, index=False)
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.25 * (attempt + 1))
    raise PermissionError(f"could not replace {path}")


def build_moisture_table(grid: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compute monthly moisture & freeze limitation factors for all grids in grid_master."""
    if grid is None:
        grid = pd.read_csv(_CP.INPUTS_DIR / "grid_master.csv")

    inp = pd.read_csv(ANALYSIS / "china_cacd2021_model_inputs.csv")[
        ["grid_id", "physical_modal_bulk_density_g_cm3"]
    ]
    g = grid[["grid_id", "row", "col", "lon", "lat", "viable",
              "temperature_proxy_C_0_15"]].merge(inp, on="grid_id", how="left",
                                                 validate="one_to_one")

    bd = g["physical_modal_bulk_density_g_cm3"].to_numpy(dtype=float)
    # Fallback to national median BD (1.41 g/cm3 -> phi = 0.468) only for non-viable NaNs
    bd_med = float(np.nanmedian(bd))
    bd_filled = np.where(np.isfinite(bd), bd, bd_med)
    porosity = np.clip(1.0 - bd_filled / 2.65, 0.30, 0.65)

    ds = nc.Dataset(ERA5_CLIM)
    swvl1_all = np.ma.filled(ds.variables["swvl1"][:], np.nan).astype(float)      # (12, 360, 720)
    stemp_all = np.ma.filled(ds.variables["soil_temp_c"][:], np.nan).astype(float)
    ds.close()

    r_idx = g["row"].to_numpy(dtype=int) - 1
    c_idx = g["col"].to_numpy(dtype=int) - 1
    sw = swvl1_all[:, r_idx, c_idx].copy()   # (12, N)
    st = stemp_all[:, r_idx, c_idx].copy()   # (12, N)

    coastal_filled = np.zeros(len(g), dtype=bool)
    nan_cols = np.where(np.isnan(sw).any(axis=0) | np.isnan(st).any(axis=0))[0]
    for k in nan_cols:
        ri, ci = int(r_idx[k]), int(c_idx[k])
        found = False
        for radius in (1, 2):
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = ri + dr, ci + dc
                    if 0 <= rr < 360 and 0 <= cc < 720:
                        c_sw = swvl1_all[:, rr, cc]
                        c_st = stemp_all[:, rr, cc]
                        if np.isfinite(c_sw).all() and np.isfinite(c_st).all():
                            sw[:, k] = c_sw
                            st[:, k] = c_st
                            coastal_filled[k] = True
                            found = True
                            break
                if found:
                    break
            if found:
                break

    t_ann_lem = g["temperature_proxy_C_0_15"].to_numpy(dtype=float)
    # Bias-adjust monthly ERA5 soil temperature to match Lembrechts 0-15 cm annual mean
    st_mean = np.nanmean(st, axis=0, keepdims=True)
    st_adj = np.where(
        np.isfinite(t_ann_lem[None, :]),
        st - st_mean + t_ann_lem[None, :],
        st,
    )

    # Effective saturation & unfrozen indicator
    theta_r = M.MOISTURE_THETA_R
    s_eff = np.clip((sw - theta_r) / (porosity[None, :] - theta_r), 0.0, 1.0)
    unfrozen = (st_adj > M.MOISTURE_FREEZE_CUTOFF_C).astype(float)

    # Arrhenius ratio relative to static Lembrechts annual temperature (wollastonite Ea = 54.7 kJ/mol)
    ea_j = M.WOLLASTONITE_KINETICS["mechanisms"][0]["ea_kj"] * 1000.0
    t_ann_k = np.where(np.isfinite(t_ann_lem), t_ann_lem + 273.15, 288.15)
    arr_static = np.exp(-ea_j / M.K_GAS * (1.0 / t_ann_k - 1.0 / 298.15))
    arr_monthly = np.exp(-ea_j / M.K_GAS * (1.0 / (st_adj + 273.15) - 1.0 / 298.15))

    def hydro_thermal_ratio(s_arr: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        f_m = (s_arr ** alpha) * unfrozen
        f_mean = np.mean(f_m, axis=0)
        ht_ratio = np.mean(arr_monthly * f_m, axis=0) / arr_static
        return f_mean, ht_ratio

    f_a10, ht_a10 = hydro_thermal_ratio(s_eff, 1.0)
    f_a15, ht_a15 = hydro_thermal_ratio(s_eff, 1.5)
    f_a20, ht_a20 = hydro_thermal_ratio(s_eff, 2.0)

    # Irrigated warm-season sensitivity: minimum s_eff >= 0.60 when T_adj > 5 C
    s_eff_irrig = np.where(st_adj > 5.0, np.maximum(s_eff, 0.60), s_eff)
    f_irrig, ht_irrig = hydro_thermal_ratio(s_eff_irrig, 1.5)

    # Seasonality-only Arrhenius ratio (no moisture limit, only monthly T + freeze cutoff)
    ht_freeze_only = np.mean(arr_monthly * unfrozen, axis=0) / arr_static

    out = pd.DataFrame({
        "grid_id": g["grid_id"],
        "porosity": porosity,
        "swvl1_ann_mean": np.mean(sw, axis=0),
        "swvl1_grow_mean": np.mean(sw[3:10, :], axis=0),     # Apr-Oct
        "s_eff_ann_mean": np.mean(s_eff, axis=0),
        "unfrozen_months": np.sum(unfrozen, axis=0),
        "era5_coastal_filled": coastal_filled,
        "f_moisture_a10": f_a10,
        "f_moisture_a15": f_a15,
        "f_moisture_a20": f_a20,
        "f_moisture_irrig": f_irrig,
        "f_hydro_thermal_a10": ht_a10,
        "f_hydro_thermal_a15": ht_a15,
        "f_hydro_thermal_a20": ht_a20,
        "f_hydro_thermal_irrig": ht_irrig,
        "f_hydro_thermal_freeze_only": ht_freeze_only,
    })

    for m in range(12):
        out[f"swvl1_m{m+1:02d}"] = sw[m]
        out[f"tsoil_adj_m{m+1:02d}"] = st_adj[m]

    save_csv(out, _CP.INPUTS_DIR / "grid_moisture_0p5.csv")
    return out


def main() -> None:
    out = build_moisture_table()
    grid = pd.read_csv(_CP.INPUTS_DIR / "grid_master.csv")
    m = grid.loc[grid.viable.astype(bool), ["grid_id", "region", "cropland_ha"]].merge(
        out, on="grid_id", how="left"
    )
    print(f"Saved data/grid_moisture_0p5.csv ({len(out)} grids, "
          f"{int(m.era5_coastal_filled.sum())} viable coastal-filled)")
    print(f"National area-weighted f_moisture_a15 = "
          f"{np.average(m.f_moisture_a15, weights=m.cropland_ha):.3f}, "
          f"f_hydro_thermal_a15 = {np.average(m.f_hydro_thermal_a15, weights=m.cropland_ha):.3f}")
    for reg, sub in m.groupby("region"):
        print(f"  {reg:24s}: swvl1={np.average(sub.swvl1_ann_mean, weights=sub.cropland_ha):.3f}, "
              f"unfrozen={np.average(sub.unfrozen_months, weights=sub.cropland_ha):.1f} mo, "
              f"f_m15={np.average(sub.f_moisture_a15, weights=sub.cropland_ha):.3f}, "
              f"f_ht15={np.average(sub.f_hydro_thermal_a15, weights=sub.cropland_ha):.3f}")


if __name__ == "__main__":
    main()
