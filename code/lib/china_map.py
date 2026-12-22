"""Standard China Albers map renderer using ChinaGeoData_2026-11-23.

Displays the complete territory in a single frame (mainland, Taiwan, Hainan,
South China Sea islands, and the ten-dash line) with NO separate corner inset box,
matching the layout of Fig. S2.

Projection: China Albers Equal-Area Conic (WGS84, lon_0=105E, lat_1=25N, lat_2=47N).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LIB = str(_Path(__file__).resolve().parent)
if _LIB not in _sys.path:
    _sys.path.insert(0, _LIB)
import config_paths as _CP  # noqa: E402
import json
from functools import lru_cache
from pathlib import Path

import matplotlib as mpl
from matplotlib.collections import LineCollection, PolyCollection
import numpy as np

PKG = _CP.ROOT
GEO_DIR = _CP.GEO_DIR

# WGS84 ellipsoid + standard China Albers Equal-Area Conic parameters
_A = 6378137.0
_F = 1.0 / 298.257223563
_E2 = 2.0 * _F - _F * _F
_E = np.sqrt(_E2)
_LON0 = np.radians(105.0)
_LAT1 = np.radians(25.0)
_LAT2 = np.radians(47.0)
_LAT0 = np.radians(0.0)


def _q(phi: np.ndarray | float) -> np.ndarray | float:
    s = np.sin(phi)
    return (1.0 - _E2) * (s / (1.0 - _E2 * s * s) - (1.0 / (2.0 * _E)) * np.log((1.0 - _E * s) / (1.0 + _E * s)))


def _m(phi: float) -> float:
    s = np.sin(phi)
    return np.cos(phi) / np.sqrt(1.0 - _E2 * s * s)


_Q1 = float(_q(_LAT1))
_Q2 = float(_q(_LAT2))
_Q0 = float(_q(_LAT0))
_M1 = _m(_LAT1)
_M2 = _m(_LAT2)
_N = (_M1 * _M1 - _M2 * _M2) / (_Q2 - _Q1)
_C = _M1 * _M1 + _N * _Q1
_RHO0 = _A * np.sqrt(_C - _N * _Q0) / _N


def project_albers(lon_deg, lat_deg) -> tuple[np.ndarray, np.ndarray]:
    """Project WGS84 (lon, lat) in degrees to China Albers (x, y) in km."""
    lam = np.radians(np.asarray(lon_deg, dtype=float))
    phi = np.radians(np.asarray(lat_deg, dtype=float))
    theta = _N * (lam - _LON0)
    rho = _A * np.sqrt(np.maximum(0.0, _C - _N * _q(phi))) / _N
    x_km = (rho * np.sin(theta)) / 1000.0
    y_km = (_RHO0 - rho * np.cos(theta)) / 1000.0
    return x_km, y_km


def _thin_ring(xy: np.ndarray, min_step_km: float = 2.5) -> np.ndarray:
    """Keep all small islands verbatim; thin dense mainland rings for sleek vector PDFs."""
    if len(xy) <= 25:
        return xy
    keep = [0]
    last = xy[0]
    for i in range(1, len(xy) - 1):
        dx = xy[i, 0] - last[0]
        dy = xy[i, 1] - last[1]
        if dx * dx + dy * dy >= min_step_km * min_step_km:
            keep.append(i)
            last = xy[i]
    keep.append(len(xy) - 1)
    return xy[keep]


def _extract_projected_lines(geojson_path: Path, thin_km: float = 2.5) -> list[np.ndarray]:
    data = json.loads(geojson_path.read_text("utf-8"))
    lines: list[np.ndarray] = []
    for feat in data["features"]:
        geom = feat.get("geometry")
        if not geom:
            continue
        gtype = geom["type"]
        coords = geom["coordinates"]
        if gtype == "Polygon":
            raw_rings = coords
        elif gtype == "MultiPolygon":
            raw_rings = [r for poly in coords for r in poly]
        elif gtype == "LineString":
            raw_rings = [coords]
        elif gtype == "MultiLineString":
            raw_rings = coords
        else:
            continue
        for ring in raw_rings:
            arr = np.asarray(ring, dtype=float)
            if arr.ndim != 2 or len(arr) < 2:
                continue
            x, y = project_albers(arr[:, 0], arr[:, 1])
            xy = np.column_stack([x, y])
            lines.append(_thin_ring(xy, thin_km) if thin_km > 0 else xy)
    return lines


@lru_cache(maxsize=1)
def load_china_layers() -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], tuple[float, float, float, float]]:
    """Return (province_lines, country_lines, ten_dash_lines, full_bounds_km)."""
    prov = _extract_projected_lines(GEO_DIR / "china.geojson", thin_km=2.5)
    country = _extract_projected_lines(GEO_DIR / "china_country.geojson", thin_km=2.5)
    dashes = _extract_projected_lines(GEO_DIR / "china_nine_dotted_line.geojson", thin_km=0.0)

    all_pts = np.vstack(country + dashes)
    xmin, ymin = all_pts.min(axis=0)
    xmax, ymax = all_pts.max(axis=0)
    pad_x = (xmax - xmin) * 0.025
    pad_y = (ymax - ymin) * 0.025
    bounds = (float(xmin - pad_x), float(xmax + pad_x), float(ymin - pad_y), float(ymax + pad_y))
    return prov, country, dashes, bounds


def plot_grid_on_china_map(
    ax,
    lon: np.ndarray,
    lat: np.ndarray,
    values: np.ndarray,
    cmap,
    vmin: float | None = None,
    vmax: float | None = None,
    half_deg: float = 0.25,
    log: bool = False,
    norm=None,
    clip: bool = True,
    prov_lw: float = 0.35,
    country_lw: float = 0.60,
    dash_lw: float = 0.75,
):
    """Render 0.5-deg cells projected into China Albers + complete official China boundaries."""
    prov, country, dashes, (xmin, xmax, ymin, ymax) = load_china_layers()

    # Project 4 corners of each 0.5-deg grid cell into Albers quadrilaterals
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    c_lon = np.column_stack([lon - half_deg, lon + half_deg, lon + half_deg, lon - half_deg])
    c_lat = np.column_stack([lat - half_deg, lat - half_deg, lat + half_deg, lat + half_deg])
    px, py = project_albers(c_lon, c_lat)
    quads = np.stack([px, py], axis=-1)

    if norm is None:
        norm = mpl.colors.LogNorm(vmin, vmax) if log else mpl.colors.Normalize(vmin, vmax)
    mesh = PolyCollection(quads, edgecolors="none", cmap=cmap, norm=norm, zorder=2)
    arr = np.asarray(values, dtype=float)
    if clip and vmin is not None and vmax is not None:
        arr = np.clip(arr, vmin, vmax)
    mesh.set_array(arr)
    ax.add_collection(mesh)

    # Crisp provincial & national boundaries + Taiwan + South China Sea islands + 10-dash line
    ax.add_collection(LineCollection(prov, linewidths=prov_lw, colors="#4d5357", zorder=3))
    ax.add_collection(LineCollection(country, linewidths=country_lw, colors="#1c2123", zorder=4))
    ax.add_collection(LineCollection(dashes, linewidths=dash_lw, colors="#1c2123", zorder=5))

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return mesh


@lru_cache(maxsize=1)
def _load_country_clip_path() -> mpl.path.Path:
    """Build a compound Matplotlib Path from china_country.geojson for clean polygon clipping."""
    data = json.loads((GEO_DIR / "china_country.geojson").read_text("utf-8"))
    verts: list[np.ndarray] = []
    codes: list[np.ndarray] = []
    for feat in data["features"]:
        geom = feat.get("geometry")
        if not geom:
            continue
        gtype = geom["type"]
        coords = geom["coordinates"]
        polys = [coords] if gtype == "Polygon" else (coords if gtype == "MultiPolygon" else [])
        for poly in polys:
            for ring in poly:
                arr = np.asarray(ring, dtype=float)
                if arr.ndim != 2 or len(arr) < 3:
                    continue
                x, y = project_albers(arr[:, 0], arr[:, 1])
                xy = _thin_ring(np.column_stack([x, y]), min_step_km=1.8)
                if len(xy) < 3:
                    continue
                if not np.allclose(xy[0], xy[-1]):
                    xy = np.vstack([xy, xy[0]])
                c = np.full(len(xy), mpl.path.Path.LINETO, dtype=np.uint8)
                c[0] = mpl.path.Path.MOVETO
                c[-1] = mpl.path.Path.CLOSEPOLY
                verts.append(xy)
                codes.append(c)
    return mpl.path.Path(np.vstack(verts), np.concatenate(codes))


def plot_china_nc_map(
    ax,
    lon: np.ndarray,
    lat: np.ndarray,
    values: np.ndarray,
    cmap,
    vmin: float | None = None,
    vmax: float | None = None,
    half_deg: float = 0.25,
    log: bool = False,
    norm=None,
    clip: bool = True,
    prov_lw: float = 0.28,
    prov_color: str = "#7a8590",
    prov_alpha: float = 1.0,
    country_lw: float = 0.55,
    country_color: str = "#1c2123",
    dash_lw: float = 0.72,
    land_color: str = "#f4f6f8",
    mesh_alpha: float = 1.0,
    show_scs_inset: bool = False,
    scs_rect: tuple[float, float, float, float] = (0.835, 0.00, 0.165, 0.275),
):
    """Nature Communications editorial China Albers map matching Fig. 1a:
    - Single unified frame displaying complete China territory (mainland, Hainan,
      Taiwan, South China Sea islands, and ten-dash line in true geographic position;
      NO separate corner inset box by default).
    - Soft land-tint polygon background + exact polygon-clipped 0.5-deg grid cells.
    Returns (mesh, scs_inset_ax_or_None).
    """
    prov, country, dashes, (xmin, xmax, ymin, ymax) = load_china_layers()
    clip_path = _load_country_clip_path()

    # Soft terrestrial background for non-cropland China territory
    land_patch = mpl.patches.PathPatch(
        clip_path, facecolor=land_color, edgecolor="none", zorder=1
    )
    ax.add_patch(land_patch)

    # Project 4 corners of each 0.5-deg grid cell into Albers quadrilaterals
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    c_lon = np.column_stack([lon - half_deg, lon + half_deg, lon + half_deg, lon - half_deg])
    c_lat = np.column_stack([lat - half_deg, lat - half_deg, lat + half_deg, lat + half_deg])
    px, py = project_albers(c_lon, c_lat)
    quads = np.stack([px, py], axis=-1)

    if norm is None:
        norm = mpl.colors.LogNorm(vmin, vmax) if log else mpl.colors.Normalize(vmin, vmax)
    mesh = PolyCollection(quads, edgecolors="none", cmap=cmap, norm=norm, alpha=mesh_alpha, zorder=2)
    arr = np.asarray(values, dtype=float)
    if clip and vmin is not None and vmax is not None:
        arr = np.clip(arr, vmin, vmax)
    mesh.set_array(arr)
    ax.add_collection(mesh)
    mesh.set_clip_path(land_patch)

    scs_ax = None
    if show_scs_inset:
        prov_main = [ln for ln in prov if float(ln[:, 1].max()) >= 1750.0]
        country_main = [ln for ln in country if float(ln[:, 1].max()) >= 1750.0]
        ax.add_collection(LineCollection(prov_main, linewidths=prov_lw, colors=prov_color, alpha=prov_alpha, zorder=3))
        ax.add_collection(LineCollection(country_main, linewidths=country_lw, colors=country_color, zorder=4))
        ax.set_xlim(-2720.0, 2340.0)
        ax.set_ylim(1820.0, 5980.0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()

        scs_ax = ax.inset_axes(list(scs_rect), zorder=10)
        scs_ax.set_facecolor("white")
        scs_land = mpl.patches.PathPatch(
            clip_path, facecolor=land_color, edgecolor="none", zorder=1
        )
        scs_ax.add_patch(scs_land)
        scs_ax.add_collection(LineCollection(prov, linewidths=prov_lw * 0.75, colors=prov_color, alpha=prov_alpha, zorder=2))
        scs_ax.add_collection(LineCollection(country, linewidths=country_lw * 0.85, colors=country_color, zorder=3))
        scs_ax.add_collection(LineCollection(dashes, linewidths=dash_lw, colors=country_color, zorder=4))
        scs_ax.set_xlim(180.0, 1920.0)
        scs_ax.set_ylim(240.0, 2820.0)
        scs_ax.set_aspect("equal", adjustable="box")
        scs_ax.set_xticks([])
        scs_ax.set_yticks([])
        for sp in ("top", "right", "bottom", "left"):
            scs_ax.spines[sp].set_visible(True)
            scs_ax.spines[sp].set_linewidth(0.45)
            scs_ax.spines[sp].set_color("#5c6773")
    else:
        # Full China territory in a single frame matching Fig. 1a (no separate SCS inset box)
        ax.add_collection(LineCollection(prov, linewidths=prov_lw, colors=prov_color, alpha=prov_alpha, zorder=3))
        ax.add_collection(LineCollection(country, linewidths=country_lw, colors=country_color, zorder=4))
        ax.add_collection(LineCollection(dashes, linewidths=dash_lw, colors=country_color, zorder=5))
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
    return mesh, scs_ax
