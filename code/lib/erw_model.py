"""Enhanced rock weathering process, LCA, and techno-economic model for wollastonite.

Implements a modified shrinking-core weathering model driven by grid soil pH,
ERA5-Land monthly soil moisture and temperature, coupled to a four-stage life-cycle
assessment (mining, crushing & grinding, multimodal transport, field application).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LIB = str(_Path(__file__).resolve().parent)
if _LIB not in _sys.path:
    _sys.path.insert(0, _LIB)
import config_paths as _CP  # noqa: E402
from dataclasses import dataclass, field

import numpy as np
from scipy.special import ndtri

# --------------------------------------------------------------------------------------
# Physical constants
# --------------------------------------------------------------------------------------
K_GAS = 8.314462618          # J mol-1 K-1
SEC_PER_YEAR = 365.25 * 86400.0
MOLAR_CO2 = 44.0095          # g mol-1

# --------------------------------------------------------------------------------------
# Materials
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Material:
    key: str
    label: str
    molar_mass: float           # g mol-1 of the reactive phase
    molar_volume: float         # m3 mol-1 of the reactive phase
    density: float              # g cm-3 (grain density)
    phase_fraction: float       # mass fraction of reactive phase in the applied powder
    work_index: float           # Bond work index, kWh t-1
    ssa_a: float                # log10 BET SSA [cm2/g] = ssa_a + ssa_b * log10(d0 [um])
    ssa_b: float
    kinetics: dict = field(default_factory=dict)


# Wollastonite dissolution kinetics: Palandri & Kharaka (2004) USGS OFR 2004-1068 Table 26,
# reproduced in Haque et al. (2023, ACS Earth Space Chem. 7:1294, Table 1): acid log k = -5.37,
# n_H = 0.40, Ea = 54.7 kJ/mol; neutral log k = -8.88, n_H = 0, Ea = 54.7 kJ/mol.
WOLLASTONITE_KINETICS = {
    "mechanisms": [
        {"name": "acid", "log_k": -5.37, "n_h": 0.40, "ea_kj": 54.7},
        {"name": "neutral", "log_k": -8.88, "n_h": 0.0, "ea_kj": 54.7},
    ],
    "combine": "max",
    "t_ref": 298.15,
    "source": ("Palandri & Kharaka (2004) USGS OFR 2004-1068 Table 26, reproduced in "
               "Haque et al. (2023) ACS Earth Space Chem. 7:1294 Table 1"),
}

MATERIALS = {
    "wollastonite_w694": Material(
        key="wollastonite_w694",
        label="Wollastonite powder (69.4% CaSiO3)",
        molar_mass=116.16,
        molar_volume=3.983e-05,
        density=2.90,
        phase_fraction=0.694,
        work_index=9.18,
        ssa_a=5.440,
        ssa_b=-1.000,
        kinetics=WOLLASTONITE_KINETICS,
    ),
    "wollastonite_pure": Material(
        key="wollastonite_pure",
        label="Pure wollastonite (100% CaSiO3)",
        molar_mass=116.16,
        molar_volume=3.983e-05,
        density=2.90,
        phase_fraction=1.0,
        work_index=9.18,
        ssa_a=5.440,
        ssa_b=-1.000,
        kinetics=WOLLASTONITE_KINETICS,
    ),
}

# Theoretical carbonation capacity (Pathway 2, full reaction) in kg CO2 per tonne of
# applied powder: 1000 * 44.0095 / 116.16 = 378.9 kg CO2 t-1 of pure CaSiO3.
CARBONATION_KG_PER_T = {
    "wollastonite_w694": 1000.0 * MOLAR_CO2 / 116.16 * 0.694,   # 262.94
    "wollastonite_pure": 1000.0 * MOLAR_CO2 / 116.16,           # 378.87
}

# --------------------------------------------------------------------------------------
# Scenario / system parameters
# --------------------------------------------------------------------------------------
PATHWAY_RATIO = {1: 1.662, 2: 1.0}
APPLICATION_T_PER_HA = 20.0
MULTI_YEAR_RATE_T_PER_HA = 20.0
MULTI_YEAR_CAP_T_PER_HA = 150.0
HORIZON_YEARS = 75.0                 # 2025 -> 2100

# Candidate grain sizes (P80, um); 100 um is the dry-spreading application-cost boundary.
GRAIN_SIZES = (10, 20, 50, 100)
LOGNORMAL_SIGMA = 0.5
N_BINS = 128

# Life-cycle energy and emission parameters
MINING_DIESEL_KWH_T = 4.17
CRUSHING_KWH_T = 3.25
F80_UM = 1000.0
ROAD_KWH_KM_T = 0.1146
RAIL_KWH_KM_T = 0.0177
SHIP_KWH_KM_T = 0.0303
APPLICATION_DIESEL_KWH_T = 4.92
LHV_DIESEL_MJ_L = 35.98
LHV_HFO_MJ_L = 21.28
EF_DIRECT_DIESEL = 2.67              # kg CO2e / l
EF_INDIRECT_DIESEL = 0.63
EF_DIRECT_HFO = 1.65
EF_INDIRECT_HFO = 0.60
EXPLOSIVE_KG_T = 0.15
AN_RATE = 0.46
NH4NO3_TO_N = 0.34
N2ON_TO_N2O = 1.57
GWP_N2O = 273.0
EF_N2O_DIRECT = 0.01
EF_EXPLOSIVES_PROD = 3.72            # kg CO2e / kg N
VOLATILISATION_N = 0.10
N_LOST_VOLATILISATION = 0.01
LEACHING_N = 0.23
N_LOST_LEACHING = 0.03
MODE_SHARE = {"road": 0.737, "rail": 0.092, "ship": 0.171}

# Cost parameters
PRICE_ROAD = 0.069                   # $ km-1 t-1
PRICE_RAIL = 0.022
PRICE_SHIP = 0.005
PRICE_APPLICATION_FINE = 14.582      # $ t-1, powder <100 um (slurry handling)
PRICE_APPLICATION_COARSE = 5.833     # $ t-1, >=100 um (dry spreading)
TORTUOSITY = 1.2                     # Fajardy road tortuosity fallback factor


def transport_cost_per_km_t() -> float:
    return (PRICE_ROAD * MODE_SHARE["road"] + PRICE_RAIL * MODE_SHARE["rail"]
            + PRICE_SHIP * MODE_SHARE["ship"])


def transport_emission_kg_per_km_t() -> float:
    """kg CO2e per km per tonne rock, direct + indirect, all three modes."""
    diesel_l = ((ROAD_KWH_KM_T * MODE_SHARE["road"] + RAIL_KWH_KM_T * MODE_SHARE["rail"])
                * 3.6 / LHV_DIESEL_MJ_L)
    ship_l = SHIP_KWH_KM_T * MODE_SHARE["ship"] * 3.6 / LHV_HFO_MJ_L
    return (diesel_l * (EF_DIRECT_DIESEL + EF_INDIRECT_DIESEL)
            + ship_l * (EF_DIRECT_HFO + EF_INDIRECT_HFO))


def application_cost_per_t(p80_um: float) -> float:
    return PRICE_APPLICATION_FINE if p80_um < 100 else PRICE_APPLICATION_COARSE


def grinding_energy_kwh_t(p80_um: float, work_index: float) -> float:
    """Bond's law comminution energy; clamped >= 0 when P80 >= F80 (1 mm crushing product)."""
    return float(np.maximum(0.0, 10.0 * work_index * (1.0 / np.sqrt(p80_um) - 1.0 / np.sqrt(F80_UM))))


# --------------------------------------------------------------------------------------
# Soil moisture & freeze limitation (ERA5-Land monthly hydro-thermal integration)
# --------------------------------------------------------------------------------------
MOISTURE_ALPHA_DEFAULT = 1.5         # nonlinear unsaturated water-rock contact exponent
MOISTURE_THETA_R = 0.04              # residual immobile soil water content, m3 m-3
MOISTURE_FREEZE_CUTOFF_C = 0.0       # frozen soil cutoff (liquid water reaction stops <= 0 C)
DEFAULT_MOISTURE_COL = "f_hydro_thermal_a15"


def moisture_factor(swvl: np.ndarray, porosity: np.ndarray,
                    temp_c: np.ndarray | None = None,
                    alpha: float = MOISTURE_ALPHA_DEFAULT,
                    theta_r: float = MOISTURE_THETA_R,
                    freeze_cutoff_c: float = MOISTURE_FREEZE_CUTOFF_C) -> np.ndarray:
    """Nonlinear soil-moisture limitation factor f(theta) in [0, 1]."""
    s_eff = np.clip((np.asarray(swvl, dtype=float) - theta_r)
                    / np.maximum(np.asarray(porosity, dtype=float) - theta_r, 1e-6),
                    0.0, 1.0)
    f_val = s_eff ** alpha
    if temp_c is not None:
        f_val = f_val * (np.asarray(temp_c, dtype=float) > freeze_cutoff_c)
    return f_val


def bet_rate_moisture(kinetics: dict, ph: np.ndarray,
                      temp_monthly_c: np.ndarray, swvl_monthly: np.ndarray,
                      porosity: np.ndarray,
                      alpha: float = MOISTURE_ALPHA_DEFAULT,
                      theta_r: float = MOISTURE_THETA_R,
                      freeze_cutoff_c: float = MOISTURE_FREEZE_CUTOFF_C) -> np.ndarray:
    """Monthly-integrated moisture- and freeze-limited BET dissolution rate, mol m-2 s-1."""
    ph_arr = np.asarray(ph, dtype=float)
    r_acc = np.zeros_like(ph_arr, dtype=float)
    n_months = temp_monthly_c.shape[0]
    for m in range(n_months):
        f_m = moisture_factor(swvl_monthly[m], porosity, temp_monthly_c[m],
                              alpha=alpha, theta_r=theta_r,
                              freeze_cutoff_c=freeze_cutoff_c)
        r_acc += bet_rate(kinetics, ph_arr, temp_monthly_c[m] + 273.15) * f_m
    return r_acc / float(n_months)


def effective_bet_rate(kinetics: dict, grid, rate_factor: float = 1.0,
                       use_moisture: bool = True,
                       moisture_col: str = DEFAULT_MOISTURE_COL) -> np.ndarray:
    """Grid-level effective BET dissolution rate (mol m-2 s-1)."""
    ph = grid["pH_alternative_HWSD_D1"].to_numpy(dtype=float)
    temp_k = grid["temperature_proxy_C_0_15"].to_numpy(dtype=float) + 273.15
    rate = bet_rate(kinetics, ph, temp_k) * float(rate_factor)
    if use_moisture and moisture_col in grid.columns:
        rate = rate * grid[moisture_col].to_numpy(dtype=float)
    return rate


# --------------------------------------------------------------------------------------
# Weathering
# --------------------------------------------------------------------------------------
def diameter_bins(p80_um: float, sigma: float = LOGNORMAL_SIGMA, n: int = N_BINS) -> np.ndarray:
    """Equal-mass log-normal quadrature with the requested P80 (metres)."""
    probs = (np.arange(n) + 0.5) / n
    return p80_um * 1e-6 * np.exp(sigma * (ndtri(probs) - ndtri(0.8)))


def bet_rate(kinetics: dict, ph: np.ndarray, temperature_k: np.ndarray) -> np.ndarray:
    """BET-normalised dissolution rate, mol m-2 s-1 (Palandri-Kharaka convention)."""
    terms = []
    for mech in kinetics["mechanisms"]:
        rate = np.full(np.shape(ph), 10.0 ** mech["log_k"], dtype=float)
        if mech["n_h"]:
            rate = rate * 10.0 ** (-mech["n_h"] * ph)
        rate = rate * np.exp(-mech["ea_kj"] * 1000.0 / K_GAS
                             * (1.0 / temperature_k - 1.0 / kinetics["t_ref"]))
        terms.append(rate)
    return np.maximum.reduce(terms) if kinetics["combine"] == "max" else np.sum(terms, axis=0)


def roughness_ratio(d0_m: np.ndarray, material: Material) -> np.ndarray:
    """BET-over-geometric surface-area ratio anchored to Min et al. (2017)."""
    ssa_bet = 10.0 ** (material.ssa_a + material.ssa_b * np.log10(d0_m * 1e6))   # cm2/g
    ssa_geo = 6.0 / (material.density * d0_m * 1e2)                              # cm2/g
    return ssa_bet / ssa_geo


def dissolved_fraction(rate_bet: np.ndarray, years: np.ndarray, material: Material,
                       p80_um: float) -> np.ndarray:
    """Fraction of the reactive phase dissolved, averaged over the P80 distribution."""
    d0 = diameter_bins(p80_um)
    r_geo = rate_bet[..., None] * roughness_ratio(d0, material)
    retreat = 2.0 * r_geo * material.molar_volume * np.asarray(years)[..., None] * SEC_PER_YEAR
    remaining = np.clip(1.0 - retreat / d0, 0.0, 1.0)
    return np.mean(1.0 - remaining ** 3, axis=-1)


# --------------------------------------------------------------------------------------
# LCA
# --------------------------------------------------------------------------------------
def process_emissions_kg_t(p80_um: float, material: Material,
                           electricity_ef_kg_kwh: float, transport_distance_km: float,
                           application_diesel_kwh_t: float = APPLICATION_DIESEL_KWH_T
                           ) -> dict:
    """Stage-level life-cycle emissions, kg CO2e per tonne of rock."""
    diesel_l_per_t = MINING_DIESEL_KWH_T * 3.6 / LHV_DIESEL_MJ_L
    mining_direct = diesel_l_per_t * EF_DIRECT_DIESEL
    mining_indirect = diesel_l_per_t * EF_INDIRECT_DIESEL
    n_applied = EXPLOSIVE_KG_T * AN_RATE * NH4NO3_TO_N
    n2o_term = (EF_N2O_DIRECT + VOLATILISATION_N * N_LOST_VOLATILISATION
                + LEACHING_N * N_LOST_LEACHING) * N2ON_TO_N2O * GWP_N2O
    mining_material = n_applied * (EF_EXPLOSIVES_PROD + n2o_term)

    grind_kwh = CRUSHING_KWH_T + grinding_energy_kwh_t(p80_um, material.work_index)
    grinding = grind_kwh * electricity_ef_kg_kwh

    transport = transport_emission_kg_per_km_t() * transport_distance_km

    app_l = application_diesel_kwh_t * 3.6 / LHV_DIESEL_MJ_L
    application = app_l * (EF_DIRECT_DIESEL + EF_INDIRECT_DIESEL)

    stages = {
        "mining": mining_direct + mining_indirect + mining_material,
        "crushing_grinding": grinding,
        "transport": transport,
        "application": application,
    }
    stages["total"] = sum(stages.values())
    return stages


def process_cost_usd_t(p80_um: float, material: Material, electricity_price_usd_mwh: float,
                       rock_price_usd_t: float, diesel_price_usd_l: float,
                       transport_distance_km: float) -> dict:
    """Stage-level cost, US$ per tonne of rock."""
    grind_kwh = CRUSHING_KWH_T + grinding_energy_kwh_t(p80_um, material.work_index)
    app_l = APPLICATION_DIESEL_KWH_T * 3.6 / LHV_DIESEL_MJ_L
    stages = {
        "mining": rock_price_usd_t,
        "crushing_grinding": grind_kwh * electricity_price_usd_mwh / 1000.0,
        "transport": transport_cost_per_km_t() * transport_distance_km,
        "application": application_cost_per_t(p80_um) + app_l * diesel_price_usd_l,
    }
    stages["total"] = sum(stages.values())
    return stages


# --------------------------------------------------------------------------------------
# Transport distance
# --------------------------------------------------------------------------------------
def great_circle_km(lon1, lat1, lon2, lat2) -> np.ndarray:
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))
