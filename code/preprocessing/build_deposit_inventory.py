"""Extract the wollastonite deposit inventory from the 2021 national mineral database.

Source: 全国矿产地分布（2021版）.csv (National Mineral Resource Database, 2021 edition),
GB18030 encoded, 228,189 records.  Records whose 矿种 field contains 硅灰石 are kept;
closed/abandoned workings (利用现状 = 闭坑 / 关闭) are flagged following the active-mine screening
rule.  Each point is assigned to a province by point-in-polygon against the CHN ADM1
boundaries used for the maps.

Outputs
    data/wollastonite_deposits_2021.csv     one row per record
    data/wollastonite_deposits_by_province.csv
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LIB = str(_Path(__file__).resolve().parent.parent / "lib")
if _LIB not in _sys.path:
    _sys.path.insert(0, _LIB)
import config_paths as _CP  # noqa: E402
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

HERE = Path(__file__).resolve().parent
ROOT = _CP.ROOT
PKG = _CP.ROOT
DATA = _CP.INPUTS_DIR
CSV = (_CP.RAW_THIRD_PARTY_DIR / "02_岩石分布_全国矿产地数据库2021"
       / "2021年中国矿产地分布数据（shpcsv）/全国矿产地分布（2021版）.csv")

PROVINCE_ZH = {
    "Anhui Province": "安徽", "Beijing Municipality": "北京", "Chongqing Municipality": "重庆",
    "Fujian Province": "福建", "Gansu Province": "甘肃", "Guangxi Zhuang Autonomous Region": "广西",
    "Guangzhou Province": "广东", "Guizhou Province": "贵州", "Hainan Province": "海南",
    "Hebei Province": "河北", "Heilongjiang Province": "黑龙江", "Henan Province": "河南",
    "Hubei Province": "湖北", "Hunan Province": "湖南", "Inner Mongolia Autonomous Region": "内蒙古",
    "Jiangsu Province": "江苏", "Jiangxi Province": "江西", "Jilin Province": "吉林",
    "Liaoning Province": "辽宁", "Ningxia Ningxia Hui Autonomous Region": "宁夏",
    "Qinghai Province": "青海", "Shaanxi Province": "陕西", "Shandong Province": "山东",
    "Shanghai Municipality": "上海", "Shanxi Province": "山西", "Sichuan Province": "四川",
    "Tianjin Municipality": "天津", "Tibet Autonomous Region": "西藏",
    "Xinjiang Uyghur Autonomous Region": "新疆", "Yunnan Province": "云南",
    "Zhejiang Province": "浙江",
}

# Deposit names often begin with the province; that is a more reliable locator than a
# point-in-polygon against simplified ADM1 boundaries when a coordinate is imprecise.
NAME_KEYWORDS = {
    "浙江": "浙江", "江苏": "江苏", "安徽": "安徽", "江西": "江西", "湖北": "湖北",
    "湖南": "湖南", "广东": "广东", "广西": "广西", "云南": "云南", "贵州": "贵州",
    "四川": "四川", "青海": "青海", "新疆": "新疆", "甘肃": "甘肃", "陕西": "陕西",
    "山西": "山西", "河北": "河北", "河南": "河南", "山东": "山东", "辽宁": "辽宁",
    "吉林": "吉林", "黑龙江": "黑龙江", "福建": "福建", "内蒙古": "内蒙古",
    "宁夏": "宁夏", "海南": "海南", "西藏": "西藏", "北京": "北京", "天津": "天津",
    "上海": "上海", "重庆": "重庆",
}


def name_province(name: str) -> str:
    for keyword, province in NAME_KEYWORDS.items():
        if keyword in name:
            return province
    return ""


def province_paths() -> list[tuple[str, MplPath]]:
    geo = json.loads((_CP.GEO_DIR / "CHN-ADM1.geojson").read_text("utf-8"))
    skip = ("taiwan", "hong kong", "macau", "macao")
    paths = []
    for feature in geo["features"]:
        name = feature["properties"]["shapeName"]
        if any(s in name.lower() for s in skip):
            continue
        geom = feature["geometry"]
        polygons = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for poly in polygons:
            ring = np.asarray(poly[0])
            paths.append((name, MplPath(ring)))
    return paths


def assign(lon: float, lat: float, paths) -> str:
    for name, path in paths:
        if path.contains_point((lon, lat)):
            return name
    return ""


def main() -> None:
    df = pd.read_csv(CSV, encoding="gb18030", low_memory=False)
    print(f"database records: {len(df)}")
    sub = df.loc[df["矿种"].astype(str).str.contains("硅灰石", na=False)].copy()
    print(f"records whose 矿种 mentions 硅灰石: {len(sub)}")

    sub = sub.rename(columns={"矿产地名称": "name", "经度": "lon", "纬度": "lat",
                              "规模": "size", "利用现状": "status",
                              "地质工作程度": "work_level", "矿床成因类": "genesis",
                              "矿种": "minerals"})
    sub = sub[["name", "lon", "lat", "minerals", "size", "status", "work_level", "genesis"]]
    sub["lon"] = pd.to_numeric(sub.lon, errors="coerce")
    sub["lat"] = pd.to_numeric(sub.lat, errors="coerce")
    sub = sub.dropna(subset=["lon", "lat"])
    sub = sub.loc[sub.lon.between(73, 136) & sub.lat.between(17, 54)]
    sub = sub.drop_duplicates(subset=["name", "lon", "lat"])

    paths = province_paths()
    polygon_province = [assign(x, y, paths) for x, y in zip(sub.lon, sub.lat)]
    sub["province_polygon"] = [PROVINCE_ZH.get(p, "未匹配") for p in polygon_province]
    sub["province_name"] = [name_province(str(n)) for n in sub.name]
    sub["province_zh"] = np.where(sub.province_name.ne(""), sub.province_name,
                                  sub.province_polygon)
    sub["province_source"] = np.where(sub.province_name.ne(""), "矿名", "点位")
    sub["closed"] = sub.status.isin(["闭坑", "关闭"])

    sub = sub.sort_values(["province_zh", "size", "name"]).reset_index(drop=True)
    sub.to_csv(_CP.INPUTS_DIR / "wollastonite_deposits_2021.csv", index=False, encoding="utf-8-sig")

    live = sub.loc[~sub.closed]
    rows = []
    for province, group in sub.groupby("province_zh"):
        rows.append({
            "province": province,
            "records": len(group),
            "records_open": int((~group.closed).sum()),
            "extra_large": int(group["size"].eq("特大型").sum()),
            "large": int(group["size"].eq("大型").sum()),
            "medium": int(group["size"].eq("中型").sum()),
            "small": int(group["size"].eq("小型").sum()),
            "producing": int(group.status.isin(["生产", "开采", "已利用", "在建", "基建"]).sum()),
        })
    table = pd.DataFrame(rows).sort_values("records", ascending=False)
    table.to_csv(_CP.OUTPUTS_DIR / "wollastonite_deposits_by_province.csv", index=False,
                 encoding="utf-8-sig")
    print(table.to_string(index=False))
    print(f"\nopen (non-closed) records: {len(live)}; provinces with records: {len(table)}")
    print("size mix (all):", sub["size"].value_counts(dropna=False).to_dict())

    # ---- Grid-level "rock area": 0.5 degree cells that contain at least one deposit
    lat = sub.lat.to_numpy()
    lon = sub.lon.to_numpy()
    row = np.floor((90.0 - lat) / 0.5).astype(int)
    col = np.floor((lon + 180.0) / 0.5).astype(int)
    sub["cell_row"], sub["cell_col"] = row, col
    cell_area = (6371.0 ** 2) * np.radians(0.5) * (
        np.sin(np.radians(90.0 - row * 0.5)) - np.sin(np.radians(90.0 - (row + 1) * 0.5)))
    cells = (sub[["province_zh", "cell_row", "cell_col"]]
             .drop_duplicates()
             .assign(cell_km2=lambda d: cell_area[d.cell_row.to_numpy()]))
    rock_area = cells.groupby("province_zh").agg(
        cells_with_deposit=("cell_row", "size"), rock_area_km2=("cell_km2", "sum"))

    province_en = (ROOT / "analysis_erw/china_wollastonite_2026-11-22"
                   / "china_cacd2021_grid_province.csv")
    pv = pd.read_csv(province_en).groupby("province")["cropland_ha"].sum()
    alias = {"Guangdong Province": "广东", "Guangzhou Province": "广东"}
    pv.index = [PROVINCE_ZH.get(p, alias.get(p, p)) for p in pv.index]
    pv = pv.groupby(level=0).sum()
    area = (table.set_index("province")
            .join(rock_area, how="left")
            .join(pv.rename("cropland_ha"), how="left"))
    area["cropland_mha"] = area.cropland_ha / 1e6
    area["rock_area_Mha"] = area.rock_area_km2 / 1000.0
    area[["records", "records_open", "cells_with_deposit", "rock_area_km2",
          "cropland_ha", "cropland_mha"]].to_csv(
        _CP.OUTPUTS_DIR / "wollastonite_rock_area_by_province.csv", encoding="utf-8-sig")
    print("\nrock area proxy (0.5 deg cells with deposits) and cropland by province:")
    print(area[["records", "cells_with_deposit", "rock_area_km2", "cropland_mha"]]
          .head(12).round(1).to_string())


if __name__ == "__main__":
    sys.exit(main())


