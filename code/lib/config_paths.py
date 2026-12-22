r"""Centralized path configuration for the China cropland wollastonite ERW repository.

Default root is E:\liangbing\PHD\Paper\China_ERW_Wollastonite.
On other machines (e.g., Zenodo/GitHub reproduction), set the CHINA_ERW_ROOT
environment variable or rely on automatic relative fallback to the repository root.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

DEFAULT_ROOT = Path(r"E:\liangbing\PHD\Paper\China_ERW_Wollastonite")

if "CHINA_ERW_ROOT" in os.environ:
    ROOT = Path(os.environ["CHINA_ERW_ROOT"]).resolve()
elif DEFAULT_ROOT.exists():
    ROOT = DEFAULT_ROOT
else:
    # This file lives in <ROOT>/code/lib/config_paths.py
    ROOT = Path(__file__).resolve().parents[2]

CODE_DIR = ROOT / "code"
LIB_DIR = CODE_DIR / "lib"
MODELING_DIR = CODE_DIR / "modeling"
FIGURES_DIR = CODE_DIR / "figures"

DATA_DIR = ROOT / "data"
INPUTS_DIR = DATA_DIR / "inputs"
OUTPUTS_DIR = DATA_DIR / "outputs"
SOURCE_DATA_DIR = DATA_DIR / "source_data"
GEO_DIR = INPUTS_DIR / "china_geodata"
RAW_THIRD_PARTY_DIR = INPUTS_DIR / "raw_third_party"

OUT_DIR = ROOT / "outputs"
OUT_FIG_DIR = OUT_DIR / "figures"
OUT_QA_DIR = OUT_DIR / "qa"

# Backward-compatible aliases for clean internal module resolution
DATA_ROOT = DATA_DIR
META_DATA_DIR = INPUTS_DIR
AUDIT_DATA_DIR = OUTPUTS_DIR
REV_DATA_DIR = OUTPUTS_DIR
REV21_DATA_DIR = OUTPUTS_DIR


def ensure_import_paths() -> None:
    """Expose code/lib and code/modeling on sys.path for clean imports."""
    for p in (str(LIB_DIR), str(MODELING_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


ensure_import_paths()
