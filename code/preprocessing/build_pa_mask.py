"""Protected-area mask: WDPA China (official Nov-2026 country package) against the 0.5 deg grid.

Steps
    1  merge the three split polygon shapefiles of the CHN package
    2  project grid and WDPA to EPSG:6933 (equal area)
    3  intersect and summarise the protected area per cropland cell
    4  write data/pa_fraction_by_grid.csv and report masked / unmasked cropland

Outputs
    qa/arcgis/pa_mask/wdpa_chn.shp        merged WDPA polygons (EPSG:4326)
    data/pa_fraction_by_grid.csv          grid_id, pa_km2, cell_km2, pa_fraction
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LIB = str(_Path(__file__).resolve().parent.parent / "lib")
if _LIB not in _sys.path:
    _sys.path.insert(0, _LIB)
import config_paths as _CP  # noqa: E402
import time
from pathlib import Path

import arcpy
import pandas as pd

PKG = _CP.ROOT
SRC = _CP.RAW_THIRD_PARTY_DIR / "WDPA_China" / "chn_pkg"
PARTS = sorted(SRC.glob("*/*-polygons.shp"))
WORK = _CP.OUT_QA_DIR / "arcgis" / "pa_mask"
OUT = _CP.INPUTS_DIR / "pa_fraction_by_grid.csv"

EQUAL_AREA = arcpy.SpatialReference(6933)
arcpy.env.overwriteOutput = True


def clean(path: Path) -> None:
    for suffix in (".shp", ".shx", ".dbf", ".prj", ".cpg", ".sbn", ".sbx", ".shp.xml"):
        p = path.with_suffix(suffix)
        if p.exists():
            try:
                p.unlink()
            except OSError:
                time.sleep(1)
                p.unlink(missing_ok=True)


def wait_for(path: Path, timeout: float = 60.0) -> None:
    start = time.time()
    while not path.exists() and time.time() - start < timeout:
        time.sleep(1)
    if not path.exists():
        raise RuntimeError(f"missing output {path}")


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    print("parts:", [p.name for p in PARTS])
    merged = WORK / "wdpa_chn.shp"
    clean(merged)
    arcpy.management.Merge([str(p) for p in PARTS], str(merged))
    wait_for(merged)
    print("merged WDPA polygons:", int(arcpy.management.GetCount(str(merged))[0]))

    grid_ea = WORK / "grid_ea.shp"
    wdpa_ea = WORK / "wdpa_ea.shp"
    clean(grid_ea)
    clean(wdpa_ea)
    arcpy.management.Project(str(_CP.OUT_QA_DIR / "arcgis" / "shp" / "grid.shp"), str(grid_ea),
                             EQUAL_AREA)
    arcpy.management.Project(str(merged), str(wdpa_ea), EQUAL_AREA)
    wait_for(grid_ea)
    wait_for(wdpa_ea)
    print("projected both layers to EPSG:6933")

    area: dict[str, float] = {}
    for _ in range(10):
        try:
            with arcpy.da.SearchCursor(str(grid_ea), ["grid_id", "SHAPE@AREA"]) as cur:
                for grid_id, value in cur:
                    area[grid_id] = value / 1e6
            break
        except RuntimeError:
            time.sleep(2)
    print("grid cells read:", len(area))

    inter = WORK / "inter.shp"
    clean(inter)
    arcpy.analysis.PairwiseIntersect([str(grid_ea), str(wdpa_ea)], str(inter))
    wait_for(inter)
    protected: dict[str, float] = {}
    with arcpy.da.SearchCursor(str(inter), ["grid_id", "SHAPE@AREA"]) as cur:
        for grid_id, value in cur:
            protected[grid_id] = protected.get(grid_id, 0.0) + value / 1e6

    rows = []
    for grid_id, cell in area.items():
        pa = min(protected.get(grid_id, 0.0), cell)
        rows.append({"grid_id": grid_id, "pa_km2": pa, "cell_km2": cell,
                     "pa_fraction": pa / cell if cell else 0.0})
    frame = pd.DataFrame(rows).sort_values("pa_fraction", ascending=False)
    frame.to_csv(OUT, index=False, encoding="utf-8-sig")

    grid = pd.read_csv(PKG / "data" / "grid_master.csv")
    grid = grid.loc[grid.viable.astype(bool)].merge(frame[["grid_id", "pa_fraction"]],
                                                    on="grid_id", how="left")
    grid["pa_fraction"] = grid.pa_fraction.fillna(0.0)
    total = grid.cropland_ha.sum() / 1e6
    masked = (grid.cropland_ha * (1 - grid.pa_fraction)).sum() / 1e6
    print("WDPA polygons:", int(arcpy.management.GetCount(str(merged))[0]))
    print("PA area inside cropland cells (km2):", round(frame.pa_km2.sum()))
    print(f"cropland unmasked {total:.2f} Mha -> masked {masked:.2f} Mha "
          f"(-{total - masked:.2f} Mha, {100 * (total - masked) / total:.1f}%)")
    print("cells with any PA:", int((frame.pa_fraction > 0).sum()), "of", len(frame))


if __name__ == "__main__":
    main()
