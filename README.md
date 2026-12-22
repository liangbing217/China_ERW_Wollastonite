# Soil acidity reverses long-term carbon removal priorities for enhanced wollastonite weathering in China's croplands

Reproducible code and minimal supporting dataset accompanying the manuscript *"Soil acidity reverses long-term carbon removal priorities for enhanced wollastonite weathering in China's croplands"* (Bing Liang, Zhirong Ma & Xian Xue).

---

## 1. Repository Layout

The default project root is configured in `code/lib/config_paths.py` as `E:\liangbing\PHD\Paper\China_ERW_Wollastonite` (and automatically falls back to the repository root on other systems, or can be overridden via the `CHINA_ERW_ROOT` environment variable).

```text
China_ERW_Wollastonite/
├── LICENSE                                  # MIT License for custom code
├── README.md                                # Overview, data provenance & reproduction guide
├── requirements.txt                         # Python package dependencies
├── code/
│   ├── lib/                                 # Core shared libraries (7 modules)
│   │   ├── config_paths.py                  # Centralized directory configuration
│   │   ├── assumptions.py                   # Mineral, kinetic, price & MRV constants
│   │   ├── erw_model.py                     # Shrinking-sphere dissolution, LCA & cost kernel
│   │   ├── core_engine.py                   # Coupled annual alkalinity, K1–K3, C6 & D1–D3 engine
│   │   ├── meta_engine.py                   # Three-level REML meta-analysis engine
│   │   ├── china_map.py                     # China Albers equal-area map renderer
│   │   └── nc_fig_utils.py                  # Publication figure styling & export utilities
│   ├── preprocessing/                       # Raw third-party geospatial -> 0.5° inputs (1 R + 3 Python)
│   │   ├── extract_rasters_0p5.R            # R (terra): HWSD v2.0, Yu2022 N, APRA500, CIrrMap250, MIRCA-OS
│   │   ├── build_moisture_inputs.py         # ERA5-Land + SoilTemp monthly hydrothermal factors
│   │   ├── build_deposit_inventory.py       # MNR 2021 wollastonite deposit inventory extraction
│   │   └── build_pa_mask.py                 # WDPA protected-area cropland overlap (ArcPy)
│   ├── modeling/                            # Ordered mechanistic simulation & audit pipeline (14 scripts)
│   │   ├── s01_empirical_bridge.py          # Empirical f_meta inversion from n = 12 field/column/pot trials
│   │   ├── s02_kinetics_loso_cv.py          # Nested LOSO-CV across K0–K3 kinetic structures & Bond check
│   │   ├── s03_calibration_validation.py    # Empirical validation & reference P80 calibration sensitivity
│   │   ├── s04_alkalinity_budget_c4.py      # Quasi-static C4 mechanistic alkalinity fate budget
│   │   ├── s05_hydrology_phreeqc_c6.py      # C6 three-class hydrology + USGS PHREEQC v3.8.6 M0 screening
│   │   ├── s06_size_horizon_sweep.py        # 20-size sweep (2–2,000 μm), cost decoupling & horizon coarsening
│   │   ├── s07_ph_efficiency_contrast.py    # pH-tiered alkalinity efficiency contrast
│   │   ├── s08_dynamic_ph_buffering.py      # Dynamic soil pH buffering (M1–M3) & incremental grinding cost
│   │   ├── s09_deployment_supply_cap.py     # Reserve-capped D1–D3 deployment & annual supply cohorts
│   │   ├── s10_constraints_priority.py      # Four-tier dominant constraint mapping & provincial quotas
│   │   ├── s11_unified_baseline.py          # Unified C6+C4+LCA+ore+GRI baseline & critical reversal bounds
│   │   ├── s12_annual_alkalinity.py         # Annual time-explicit C4-Annual vs C4-Static alkalinity dynamics
│   │   ├── s13_joint_uncertainty_sobol.py   # 2,000-draw joint structural-parametric MC & grouped Sobol
│   │   └── s14_siting_isorock_isocost.py    # Iso-rock & iso-cost D1–D3 siting & LMDI double-penalty decomposition
│   └── figures/                             # One-to-one publication figure scripts (22 scripts)
│       ├── Fig.1.py – Fig.6.py              # Main manuscript Figures 1–6
│       └── Fig.S1.py – Fig.S16.py           # Supplementary Figures S1–S16
└── data/
    ├── inputs/                              # Minimal analysis-ready inputs & self-compiled datasets (22 files)
    │   ├── china_geodata/                   # China Albers boundary GeoJSONs
    │   ├── Wollastonite_meta_data.xlsx      # 24-study Chinese wollastonite meta-analysis database
    │   ├── prisma_screening_counts.csv      # PRISMA 2020 screening ledger
    │   ├── empirical_dissolution_n12.csv    # n = 12 measured wollastonite dissolution benchmarks
    │   ├── tepas_4tu_paired_day64.csv       # Independent column efficiency benchmark
    │   └── *.csv                            # Harmonized 0.5° cropland, soil, climate, irrigation, deposit & limit inputs
    ├── outputs/                             # Final model & sensitivity outputs read by figure scripts (61 CSVs)
    └── source_data/                         # Nature Communications Source Data workbooks (Fig.1–6, S1–S16 .xlsx)
```

---

## 2. Data Provenance & Third-Party Public Datasets

Following *Nature Communications* Data Availability guidelines, `data/` contains the **minimal reproducible dataset**: self-compiled empirical databases, harmonized 0.5° grid inputs, final simulation outputs, and panel-level Source Data Excel workbooks.

Large public third-party raw rasters and shapefiles (CACD 30 m, HWSD v2.0, SoilTemp SBIO1, ERA5-Land, Yu et al. 2022 N fertilizer, APRA500, ChinaCropPhen1km, CIrrMap250, IrriMap_CN, MIRCA-OS v2, TerraClimate, ISIMIP3a, MNR 2021 National Mineral Database, and WDPA) are not redistributed here; all sources, versions, and DOIs are documented in Supplementary Table S5. To re-run raw geospatial aggregation from scratch, place downloaded public rasters under `data/inputs/raw_third_party/` and run the scripts in `code/preprocessing/`.

---

## 3. Software Requirements

- **Python** ≥ 3.10 (see `requirements.txt`; typical runtime for all figure scripts is < 2 min on a standard desktop CPU; `s13_joint_uncertainty_sobol.py` uses multiprocessing for 2,000 joint Monte Carlo draws).
- **R** ≥ 4.2 with package `terra` (only required for `code/preprocessing/extract_rasters_0p5.R`).
- **USGS PHREEQC** v3.8.6 (`phreeqc.dat`; only required to re-execute the 648 equilibrium speciation runs in `code/modeling/s05_hydrology_phreeqc_c6.py`; precomputed outputs are provided in `data/outputs/phreeqc_m0_lookup.csv`).

---

## 4. Reproducing Analyses and Figures

Install Python dependencies:

```bash
pip install -r requirements.txt
```

### Option A — Reproduce all Manuscript & Supplementary Figures directly from final outputs

Generated vector PDFs/SVGs/PNGs are written to `outputs/figures/` and Source Data Excel files to `data/source_data/`:

```bash
python code/figures/Fig.1.py
python code/figures/Fig.2.py
python code/figures/Fig.3.py
python code/figures/Fig.4.py
python code/figures/Fig.5.py
python code/figures/Fig.6.py
# Supplementary Figures S1–S16:
python code/figures/Fig.S1.py   # ... through Fig.S16.py
```

### Option B — Re-run the full mechanistic modeling pipeline from `data/inputs/`

```bash
python code/modeling/s01_empirical_bridge.py
python code/modeling/s02_kinetics_loso_cv.py
python code/modeling/s03_calibration_validation.py
python code/modeling/s04_alkalinity_budget_c4.py
python code/modeling/s05_hydrology_phreeqc_c6.py
python code/modeling/s06_size_horizon_sweep.py
python code/modeling/s07_ph_efficiency_contrast.py
python code/modeling/s08_dynamic_ph_buffering.py
python code/modeling/s09_deployment_supply_cap.py
python code/modeling/s10_constraints_priority.py
python code/modeling/s11_unified_baseline.py
python code/modeling/s12_annual_alkalinity.py
python code/modeling/s13_joint_uncertainty_sobol.py
python code/modeling/s14_siting_isorock_isocost.py
```
