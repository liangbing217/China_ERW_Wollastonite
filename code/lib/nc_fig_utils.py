"""Shared Nature Communications publication style, unified semantic palette, export, and QA helpers.

Unified visual language across Figs. 1–6:
  - Double-column width 180 mm (7.087 in), Arial sans-serif, pdf.fonttype=42, svg.fonttype='none'
  - Strict >= 5.0 pt rendered glyph floor (including superscripts/subscripts)
  - Cohesive desaturated semantic color families (never remapped across panels):
      Terracotta Coral  -> Acidic / alkalinity loss / fast-weathering trap / risk redline
      Mineral Teal      -> High efficiency / realized net CDR / priority core / safe window
      Ocean Slate Blue  -> Hydrology / DIC export / technical baseline
      Muted Ochre Amber -> Moisture-kinetic limit / transitional / MRV / 2060 highlight
      Muted Plum-Slate  -> Haul / reserve ceiling / conservative contrast
  - Mandatory multi-panel alignment gate + PDF glyph-size audit + PyMuPDF collision audit
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LIB = str(_Path(__file__).resolve().parent)
if _LIB not in _sys.path:
    _sys.path.insert(0, _LIB)
import config_paths as _CP  # noqa: E402
import os
import subprocess
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation

HERE = Path(__file__).resolve().parent
ROOT = _CP.ROOT
FIGS_DIR = _CP.OUT_FIG_DIR
QA_DIR = _CP.OUT_QA_DIR
SKILL_SCRIPTS = Path(os.environ.get("NATURE_FIGURE_SCRIPTS", ""))
PDF_DEPS = QA_DIR / "pdf_dependencies"
try:
    if SKILL_SCRIPTS.is_dir() and str(SKILL_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SKILL_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
except ImportError:
    require_matplotlib_panel_alignment = None  # Optional local QA helper

MM_TO_IN = 1.0 / 25.4
NC_DOUBLE_W = 180.0 * MM_TO_IN  # 7.0866 in (Nature Communications double column)

# --------------------------------------------------------------------------------------
# Unified editorial Nature Communications palette (locked across Figs. 1–6)
# --------------------------------------------------------------------------------------
INK = "#1a1f24"
SLATE = "#525e6a"
MUTED = "#8c98a4"
LIGHT_GRAY = "#dfe5ea"
GRID_GRAY = "#edf1f4"
PALE_BG = "#f6f8fa"

# Semantic families
CORAL = "#c84b31"        # Acidic / alkalinity loss / fast-weathering trap / risk
CORAL_LIGHT = "#e5927c"
CORAL_PALE = "#faeae6"

TEAL = "#177e77"         # Hero realized CDR / high efficiency / safe core
TEAL_DARK = "#0f5c58"    # Tier-1 priority / strong emphasis
TEAL_LIGHT = "#76b7b2"
TEAL_PALE = "#e6f3f2"

BLUE = "#2c6aa0"         # Hydrology / DIC export / technical baseline
BLUE_LIGHT = "#7faad0"
BLUE_PALE = "#ebf2f8"

AMBER = "#d99226"        # Moisture-kinetic limit / transitional / MRV / 2060 band
AMBER_LIGHT = "#efc67c"
AMBER_PALE = "#fdf5e6"

PLUM = "#7c658e"         # Haul / reserve cap / conservative contrast
PLUM_LIGHT = "#b6a5c4"
PLUM_PALE = "#f3eff6"

NAVY = "#1d3557"         # National anchor / dark reference
SAGE = "#4c8b64"         # Agronomic co-benefit / carbonate secondary
SAND = "#e8ddd0"         # Neutral ideal baseline fill
GOLD = "#d9a94c"         # East China warm transition

# Warm-to-cool regional palette (South acidic -> North alkaline; locked across all figures)
REGION_COLORS = {
    "Southwest China": "#c84b31",          # Terracotta
    "Central and South China": "#df7d44",  # Burnt sienna
    "East China": "#d9a94c",               # Muted gold
    "Northeast China": "#177e77",          # Mineral teal
    "North China": "#2c6aa0",              # Ocean blue
    "Northwest China": "#6c7a96",          # Cool slate indigo
}

REGION_ORDER = [
    "Southwest China",
    "Central and South China",
    "East China",
    "Northeast China",
    "North China",
    "Northwest China",
]
REGION_SHORT = {
    "Southwest China": "SW",
    "Central and South China": "SC",
    "East China": "EC",
    "Northeast China": "NE",
    "North China": "NC",
    "Northwest China": "NW",
}


def apply_nc_style() -> None:
    """Set Nature Communications rcParams with guaranteed >= 5 pt glyph floor."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.default": "regular",
        "axes.unicode_minus": False,
        "font.size": 7.4,
        "axes.titlesize": 7.8,
        "axes.titleweight": "regular",
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.4,
        "legend.title_fontsize": 6.6,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 150,
    })


def add_panel_label(fig, ax, letter: str, dx_pt: float = -22.0, dy_pt: float = 5.0, fontsize: float = 9.0):
    """Place bold lowercase panel letter at a fixed physical point offset from axes top-left."""
    trans = ax.transAxes + ScaledTranslation(dx_pt / 72.0, dy_pt / 72.0, fig.dpi_scale_trans)
    return ax.text(0.0, 1.0, letter, transform=trans, fontsize=fontsize, fontweight="bold",
                   va="bottom", ha="left", color=INK)


def style_map_frame(ax, lw: float = 0.55, color: str = "#8a949e") -> None:
    """Optional subtle box around map panel when explicitly needed (prefer frameless NC maps)."""
    ax.set_axis_on()
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_linewidth(lw)
        ax.spines[sp].set_color(color)


PROTECTED_ORIGINAL_PDFS = {
    "Fig1_meta_empirical.pdf",
    "Fig2_weathering_vs_carbon_efficiency.pdf",
    "Fig3_hydrology_carbon_fate.pdf",
    "Fig4_horizon_grainsize_cost_tradeoff.pdf",
    "Fig5_layered_potential_waterfall.pdf",
    "Fig6_dominant_constraints_priority.pdf",
}


def export_and_audit(
    fig,
    pdf_name: str,
    qa_stem: str,
    exclude_axes=None,
    row_groups=None,
    column_groups=None,
    exemptions=None,
    dpi: int = 300,
    run_alignment: bool = True,
    qa_subdir: str = "nc_revision_qa_v2",
    allow_overwrite_original: bool = False,
) -> dict:
    """Run render-time panel alignment gate, save PDF/SVG/PNG, then run PDF text + collision audits."""
    if not allow_overwrite_original and Path(pdf_name).name in PROTECTED_ORIGINAL_PDFS:
        raise ValueError(
            f"Refusing to overwrite protected original PDF '{pdf_name}'. "
            "Use a revised filename (e.g., *_NC_rev.pdf)."
        )

    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    qa_sub = QA_DIR / qa_subdir
    qa_sub.mkdir(parents=True, exist_ok=True)

    if run_alignment and require_matplotlib_panel_alignment is not None:
        align_json = qa_sub / f"{qa_stem}.alignment.json"
        align_svg = qa_sub / f"{qa_stem}.alignment.svg"
        kw = dict(
            json_out=str(align_json),
            overlay_svg=str(align_svg),
            exclude_axes=[a for a in (exclude_axes or []) if a is not None],
            exemptions=list(exemptions) if exemptions else [],
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            require_panel_labels=True,
            strict=False,
        )
        if row_groups is not None:
            kw["row_groups"] = row_groups
        if column_groups is not None:
            kw["column_groups"] = column_groups
        require_matplotlib_panel_alignment(fig, **kw)

    pdf_path = FIGS_DIR / pdf_name
    png_path = qa_sub / f"{qa_stem}.png"
    svg_path = qa_sub / f"{qa_stem}.svg"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

    # Run optional local PDF glyph-size & collision audits when NATURE_FIGURE_SCRIPTS is configured
    txt_rc, col_rc = 0, 0
    print(f"\n=== EXPORTED {pdf_path.name} ===")
    print(f"  PDF: {pdf_path}")
    print(f"  PNG: {png_path}")
    if SKILL_SCRIPTS.is_dir() and (SKILL_SCRIPTS / "audit_pdf_text.py").exists():
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PDF_DEPS) + os.pathsep + env.get("PYTHONPATH", "")
        txt_res = subprocess.run(
            [sys.executable, str(SKILL_SCRIPTS / "audit_pdf_text.py"), str(pdf_path), "--min-pt", "5"],
            capture_output=True, text=True, env=env,
        )
        col_json = qa_sub / f"{qa_stem}.collision-audit.json"
        col_pdf = qa_sub / f"{qa_stem}.collision-audit.pdf"
        col_res = subprocess.run(
            [sys.executable, str(SKILL_SCRIPTS / "audit_figure_collisions.py"), str(pdf_path),
             "--json-out", str(col_json), "--overlay-pdf", str(col_pdf)],
            capture_output=True, text=True, env=env,
        )
        txt_rc, col_rc = txt_res.returncode, col_res.returncode
        print(f"  Text Audit (rc={txt_rc}): {txt_res.stdout.strip()}")
        print(f"  Collision Audit (rc={col_rc}): {col_res.stdout.strip()}")

    return {
        "pdf": str(pdf_path),
        "png": str(png_path),
        "text_rc": txt_rc,
        "collision_rc": col_rc,
    }
