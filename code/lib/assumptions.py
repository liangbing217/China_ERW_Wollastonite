"""Scenario assumptions and empirical parameterization for Chinese cropland wollastonite ERW.

Every entry is an explicit, sourced choice used across the spatial weathering,
life-cycle emission, cost, and sensitivity modules.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LIB = str(_Path(__file__).resolve().parent)
if _LIB not in _sys.path:
    _sys.path.insert(0, _LIB)
import config_paths as _CP  # noqa: E402
# --------------------------------------------------------------------------------------
# Supply geography for wollastonite
# --------------------------------------------------------------------------------------
# Major Chinese wollastonite mining districts compiled from official mining-right valuations,
# provincial mineral-resource plans, and MNR mining-right notices.
WOLLASTONITE_MINES = (
    {"name": "Fengjiashan, Daye (Hubei)", "province": "Hubei Province",
     "lon": 114.970, "lat": 30.050, "basis": "mine"},
    {"name": "Xiamalin/Xiaoqipu, Daye (Hubei)", "province": "Hubei Province",
     "lon": 114.950, "lat": 30.050, "basis": "town"},
    {"name": "Lijiawan/Fengshandong, Yangxin (Hubei)", "province": "Hubei Province",
     "lon": 115.220, "lat": 29.830, "basis": "county"},
    {"name": "Shizhushan-Zhangmuqiao, Xinyu (Jiangxi)", "province": "Jiangxi Province",
     "lon": 114.930, "lat": 28.080, "basis": "derived"},
    {"name": "Licun, Shanggao (Jiangxi)", "province": "Jiangxi Province",
     "lon": 114.920, "lat": 28.240, "basis": "county"},
    {"name": "Yueguangshan, Shanggao (Jiangxi)", "province": "Jiangxi Province",
     "lon": 114.920, "lat": 28.240, "basis": "county"},
    {"name": "Dading Shan, Siping/Lishu (Jilin)", "province": "Jilin Province",
     "lon": 124.630, "lat": 43.210, "basis": "mine"},
    {"name": "Changwaizi, Panshi (Jilin)", "province": "Jilin Province",
     "lon": 126.060, "lat": 42.940, "basis": "county"},
    {"name": "Chengzishan/Fengbaopu, Faku (Liaoning)", "province": "Liaoning Province",
     "lon": 123.410, "lat": 42.500, "basis": "county"},
    {"name": "Miaoxi, Guangde (Anhui)", "province": "Anhui Province",
     "lon": 119.416, "lat": 31.167, "basis": "mine"},
    {"name": "Lijiaxiang, Changxing (Zhejiang)", "province": "Zhejiang Province",
     "lon": 119.910, "lat": 31.000, "basis": "county"},
    {"name": "Baishiyan, Tengchong (Yunnan)", "province": "Yunnan Province",
     "lon": 98.490, "lat": 25.020, "basis": "county"},
    {"name": "Haisi, Dulan (Qinghai)", "province": "Qinghai Province",
     "lon": 98.240, "lat": 36.360, "basis": "mine"},
    {"name": "Changfeng, Yizhang (Hunan)", "province": "Hunan Province",
     "lon": 112.950, "lat": 25.400, "basis": "county"},
    {"name": "Hezhou (Guangxi)", "province": "Guangxi Zhuang Autonomous Region",
     "lon": 111.550, "lat": 24.400, "basis": "city"},
)

# Chinese wollastonite mine production, Mt/yr (USGS Mineral Commodity Summaries 2026,
# 2025 estimate). Used for the supply-constraint analysis.
CHINA_WOLLASTONITE_PRODUCTION_MT_YR = 0.60

# --------------------------------------------------------------------------------------
# Prices
# --------------------------------------------------------------------------------------
# Base case values rock at the quarry-gate aggregate proxy price (7.5 US$/t);
# sensitivity cases span observed Chinese industrial wollastonite price tiers:
#   7.5   US$/t  area-weighted quarry-gate aggregate proxy (sand and gravel benchmark)
#   19.4  US$/t  run-of-mine ore, CNY 130/t excl. VAT (Hezhou mining-right valuation, 2023)
#   38.6  US$/t  mine concentrate, CNY 258.85/t excl. VAT (Jiangxi valuation, 2023-2025)
#   59.6  US$/t  field-trial powder used in NE-China paddy ERW trial, CNY 400/t
#   111.7 US$/t  200-mesh ground powder, CNY 750/t (FX = 6.7138 CNY/USD, 2026-10-30)
ROCK_PRICE_USD_T = 7.50
CNY_PER_USD = 6.7138
WOLLASTONITE_PRICE_CASES = (
    {"label": "Aggregate proxy", "usd_t": 7.5},
    {"label": "Ore, CNY 130/t excl. VAT", "usd_t": round(130.0 / CNY_PER_USD, 1)},
    {"label": "Mine product, CNY 258.9/t excl. VAT", "usd_t": round(258.85 / CNY_PER_USD, 1)},
    {"label": "ERW trial powder, CNY 400/t", "usd_t": round(400.0 / CNY_PER_USD, 1)},
    {"label": "200-mesh powder, CNY 750/t", "usd_t": round(750.0 / CNY_PER_USD, 1)},
)

# Meta-analysis-constrained non-moisture field reduction factors (f_meta = f_A * f_P),
# inverted from n = 12 measured wollastonite weathering observations under well-watered
# pot/column and flooded paddy-field conditions (mid-pH P80 = 75 um):
#   - optimistic   (p75, n=12): 0.1286
#   - central      (median, n=12): 0.0805
#   - conservative (p10, n=12): 0.0234
FIELD_RATE_SCENARIOS = {
    "lab": 1.0,
    "optimistic": 0.1286,
    "central": 0.0805,
    "conservative": 0.0234,
}

LEGACY_STATIC_FIELD_RATE_SCENARIOS = {
    "lab": 1.0,
    "optimistic": 0.192,
    "central": 0.045,
    "conservative": 0.0075,
}

# Soil-moisture limitation modes (columns in data/grid_moisture_0p5.csv)
MOISTURE_MODES = {
    "none": None,                              # Static annual-T baseline (no moisture limit)
    "freeze_only": "f_hydro_thermal_freeze_only",
    "linear_a10": "f_hydro_thermal_a10",       # f(theta) = s_eff^1.0 * I(T > 0 C)
    "nonlinear_a15": "f_hydro_thermal_a15",    # Primary: f(theta) = s_eff^1.5 * I(T > 0 C)
    "steep_a20": "f_hydro_thermal_a20",        # f(theta) = s_eff^2.0 * I(T > 0 C)
    "irrigated_floor": "f_hydro_thermal_irrig", # Warm-season s_eff >= 0.60 floor (alpha=1.5)
}
PRIMARY_MOISTURE_MODE = "nonlinear_a15"

DIESEL_PRICE_USD_L = 0.85
ELECTRICITY_EF_KG_KWH = 0.5703   # 2022 national average grid factor, MEE China

# Bond work index of wollastonite (kWh t-1)
WOLLASTONITE_WORK_INDEX = 9.18

# Kinetic-rate multiplier sweep for the weathering sensitivity analysis
KINETIC_MULTIPLIERS = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5, 1.0,
                       2.0, 10.0)

# Benchmark MRV adders, US$/tCO2 removed
MRV_COST = {"none": 0.0, "GRI": 14.43, "Frontier": 50.85}
