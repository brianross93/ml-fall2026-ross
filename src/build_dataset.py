"""Build the 1 km grid-cell table from the raw source files.

Run from the repository root:

    python -m src.build_dataset

Inputs are the raw files described in data/README.md. Outputs:

    data/processed/cells.csv          one row per grid cell (features + labels)
    data/processed/gold_records.csv   MRDS gold records with cluster and type flags
    results/data_audit.json           counts quoted in the report
    results/data_manifest.json        SHA-256 of every raw input

No step here looks at the label when computing a feature, and nothing is
fitted: imputation, encoding and scaling happen later, inside cross-validation.
"""
from __future__ import annotations

import hashlib
import json
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
from scipy.cluster.hierarchy import fcluster, linkage
from shapely.geometry import Polygon, box

from . import config as C

FAULT_TYPES = {"Faults", "Faults Concealed", "Thrust Fault", "Thrust Fault Concealed"}
CONTACT_TYPES = {"Contacts"}

# Assay audit rule (fixed before modelling, never fitted). A value reported as
# "less than L" is kept as L/2 only when L is at or below the typical detected
# concentration of that element in this area; a higher limit says nothing about
# whether the sample is elevated, so that value is treated as not measured.
MAX_INFORMATIVE_LIMIT_PPM = {"Ag": 1.0, "As": 10.0, "Sb": 3.0, "Bi": 1.0,
                             "Pb": 5.0, "Zn": 100.0}
SEDIMENT_SOURCES = {"stream", "stream/river"}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def study_rectangle() -> Polygon:
    """Lon/lat rectangle projected to the grid CRS with densified edges."""
    n = 200
    lon = np.linspace(C.LON_MIN, C.LON_MAX, n)
    lat = np.linspace(C.LAT_MIN, C.LAT_MAX, n)
    ring = ([(x, C.LAT_MIN) for x in lon] + [(C.LON_MAX, y) for y in lat]
            + [(x, C.LAT_MAX) for x in lon[::-1]] + [(C.LON_MIN, y) for y in lat[::-1]])
    return gpd.GeoSeries([Polygon(ring)], crs=4326).to_crs(C.GRID_CRS).iloc[0]


def make_grid(rect: Polygon) -> gpd.GeoDataFrame:
    s = C.CELL_M
    minx, miny, maxx, maxy = rect.bounds
    xs = np.arange(np.floor(minx / s) * s, maxx, s)
    ys = np.arange(np.floor(miny / s) * s, maxy, s)
    rows = []
    for x in xs:
        for y in ys:
            cell = box(x, y, x + s, y + s)
            if cell.intersects(rect):
                rows.append({"col": int(x // s), "row": int(y // s),
                             "x_center": x + s / 2, "y_center": y + s / 2,
                             "geometry": cell.intersection(rect)})
    grid = gpd.GeoDataFrame(rows, crs=C.GRID_CRS)
    grid["cell_id"] = grid["col"].astype(str) + "_" + grid["row"].astype(str)
    grid["area_km2"] = grid.geometry.area / 1e6
    return grid.set_index("cell_id")


def cell_ids(x, y) -> pd.Series:
    s = C.CELL_M
    return pd.Series(np.floor(np.asarray(x) / s).astype(int).astype(str) + "_"
                     + np.floor(np.asarray(y) / s).astype(int).astype(str))


# ----------------------------------------------------------------- geology --
def geology_features(grid: gpd.GeoDataFrame) -> pd.DataFrame:
    units = gpd.read_file(C.RS37_UNITS).to_crs(C.GRID_CRS)[["MapUnit", "geometry"]]
    lines = gpd.read_file(C.RS37_LINES).to_crs(C.GRID_CRS)[["Type", "geometry"]]
    cells = grid.reset_index()[["cell_id", "geometry"]]

    pieces = gpd.overlay(cells, units, how="intersection", keep_geom_type=True)
    pieces["a"] = pieces.geometry.area
    by_unit = pieces.groupby(["cell_id", "MapUnit"])["a"].sum().reset_index()
    by_unit = by_unit.sort_values(["cell_id", "a", "MapUnit"], ascending=[True, False, True])
    out = pd.DataFrame(index=grid.index)
    out["dominant_unit"] = by_unit.groupby("cell_id")["MapUnit"].first()
    out["unit_count"] = by_unit.groupby("cell_id")["MapUnit"].nunique()
    mapped_km2 = by_unit.groupby("cell_id")["a"].sum() / 1e6
    out["mapped_km2"] = mapped_km2
    out["geology_fraction"] = (out["mapped_km2"] / grid["area_km2"]).clip(upper=1.0)

    centers = gpd.GeoDataFrame(
        {"cell_id": grid.index},
        geometry=gpd.points_from_xy(grid["x_center"], grid["y_center"]), crs=C.GRID_CRS)
    for name, types in (("fault", FAULT_TYPES), ("contact", CONTACT_TYPES)):
        sub = lines[lines["Type"].isin(types)]
        merged = sub.geometry.union_all()
        out[f"{name}_dist_m"] = centers.set_index("cell_id").geometry.distance(merged)
        cut = gpd.overlay(sub, cells, how="intersection", keep_geom_type=True)
        length_km = cut.assign(L=cut.geometry.length / 1e3).groupby("cell_id")["L"].sum()
        out[f"{name}_density"] = (length_km.reindex(out.index).fillna(0.0)
                                  / out["mapped_km2"])
    return out.drop(columns="mapped_km2")


# ------------------------------------------------------------ geochemistry --
def geochem_features(grid: gpd.GeoDataFrame, audit: dict) -> pd.DataFrame:
    g = gpd.read_file(C.SEDIMENT_GEOJSON)
    g = g[g["sample_source"].isin(SEDIMENT_SOURCES)].to_crs(C.GRID_CRS)
    audit["sediment_records"] = int(len(g))
    audit["sediment_coordinates"] = int(
        g[["latitude", "longitude"]].drop_duplicates().shape[0])
    g["cell_id"] = cell_ids(g.geometry.x, g.geometry.y).values
    g = g[g["cell_id"].isin(grid.index)]
    censor_audit = {}
    vals = pd.DataFrame({"cell_id": g["cell_id"].values})
    for e in C.CHEM_ELEMENTS:
        v = g[f"{e}_ppm"].to_numpy(dtype=float)
        limit = np.where(v < 0, -v, np.nan)
        informative = limit <= MAX_INFORMATIVE_LIMIT_PPM[e]
        clean = np.where(v > 0, v, np.where(informative, limit / 2.0, np.nan))
        clean[v == 0] = np.nan
        vals[f"chem_{e}"] = clean
        censor_audit[e] = {
            "not_reported": int(np.isnan(v).sum()),
            "detected": int((v > 0).sum()),
            "below_limit_kept_as_half_limit": int(np.nansum(informative)),
            "below_limit_dropped_as_uninformative": int(((v < 0) & ~informative).sum()),
        }
    audit["sediment_censoring"] = censor_audit
    out = pd.DataFrame(index=grid.index)
    med = vals.groupby("cell_id").median()
    for e in C.CHEM_ELEMENTS:
        out[f"chem_{e}"] = med[f"chem_{e}"].reindex(out.index)
        out[f"chem_{e}_missing"] = out[f"chem_{e}"].isna().astype(int)
    out["chem_n_samples"] = vals.groupby("cell_id").size().reindex(out.index).fillna(0).astype(int)
    return out


# -------------------------------------------------------------- geophysics --
def _cell_stats(path, rect, how: str) -> pd.DataFrame:
    """Aggregate 50 m pixels to 1 km cells. Pixel centres decide membership."""
    with rasterio.open(path) as src:
        minx, miny, maxx, maxy = rect.bounds
        pad = 2 * C.CELL_M
        win = from_bounds(minx - pad, miny - pad, maxx + pad, maxy + pad, src.transform)
        win = win.round_offsets().round_lengths().intersection(
            rasterio.windows.Window(0, 0, src.width, src.height))
        a = src.read(1, window=win).astype("float64")
        t = src.window_transform(win)
        nodata = src.nodata
    rows, cols = np.indices(a.shape)
    x = t.c + (cols + 0.5) * t.a
    y = t.f + (rows + 0.5) * t.e
    valid = np.isfinite(a) & (a != nodata)
    df = pd.DataFrame({"cell_id": cell_ids(x[valid], y[valid]).values, "v": a[valid]})
    if how == "absmean":
        df["v"] = df["v"].abs()
    grp = df.groupby("cell_id")["v"]
    stat = grp.median() if how == "median" else grp.mean()
    pixels_per_cell = (C.CELL_M / abs(t.a)) ** 2
    return pd.DataFrame({"stat": stat, "fraction": grp.size() / pixels_per_cell})


def geophysics_features(grid: gpd.GeoDataFrame, rect) -> pd.DataFrame:
    spec = {"mag_rtp_median": ("rtp", "median"), "mag_hg_mean": ("hg", "mean"),
            "mag_vg_absmean": ("vg", "absmean"), "rad_k_median": ("k", "median"),
            "rad_th_median": ("th", "median"), "rad_u_median": ("u", "median")}
    out = pd.DataFrame(index=grid.index)
    fractions = []
    for feature, (key, how) in spec.items():
        s = _cell_stats(C.MIDBLOCK_DIR / C.MIDBLOCK_GRIDS[key], rect, how)
        out[feature] = s["stat"].reindex(out.index)
        fractions.append(s["fraction"].reindex(out.index).fillna(0.0))
    out["airborne_fraction"] = pd.concat(fractions, axis=1).min(axis=1).clip(upper=1.0)
    return out


# ------------------------------------------------------------------ labels --
def gold_records(rect, audit: dict) -> gpd.GeoDataFrame:
    with zipfile.ZipFile(C.MRDS_ZIP) as z:
        df = pd.read_csv(z.open("mrds.csv"), low_memory=False)
    audit["mrds_records_total"] = int(len(df))
    inbox = df[df["longitude"].between(C.LON_MIN, C.LON_MAX)
               & df["latitude"].between(C.LAT_MIN, C.LAT_MAX)]
    commod = inbox[["commod1", "commod2", "commod3"]].fillna("").agg(",".join, axis=1)
    g = inbox[commod.str.contains("gold", case=False)].copy()
    g = gpd.GeoDataFrame(g, geometry=gpd.points_from_xy(g["longitude"], g["latitude"]),
                         crs=4326).to_crs(C.GRID_CRS)
    xy = np.c_[g.geometry.x, g.geometry.y]
    g["cluster"] = fcluster(linkage(xy, "single"), C.CLUSTER_LINK_M, "distance")
    dep = g["dep_type"].fillna("").str.strip().str.lower()
    g["record_placer"] = (dep.eq("placer")
                          | g["site_name"].fillna("").str.contains("placer", case=False))
    g["record_lode_type"] = dep.isin(["vein", "replacement"])
    by = g.groupby("cluster")
    g["cluster_placer"] = by["record_placer"].transform("any")
    g["cluster_known_lode"] = by["record_lode_type"].transform("any") & ~g["cluster_placer"]
    g["cluster_unknown_type"] = ~g["cluster_placer"] & ~g["cluster_known_lode"]
    g["cell_id"] = cell_ids(g.geometry.x, g.geometry.y).values
    clusters = g.drop_duplicates("cluster")
    audit["gold_records"] = int(len(g))
    audit["gold_distinct_coordinates"] = int(g[["latitude", "longitude"]].drop_duplicates().shape[0])
    audit["gold_clusters"] = int(len(clusters))
    audit["placer_clusters"] = int(clusters["cluster_placer"].sum())
    audit["non_placer_clusters"] = int((~clusters["cluster_placer"]).sum())
    audit["non_placer_clusters_known_lode"] = int(clusters["cluster_known_lode"].sum())
    audit["non_placer_clusters_unknown_type"] = int(clusters["cluster_unknown_type"].sum())
    return g


def cell_labels(grid: gpd.GeoDataFrame, g: gpd.GeoDataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=grid.index)
    by = g.groupby("cell_id")
    out["n_gold_records"] = by.size().reindex(out.index).fillna(0).astype(int)
    for col, src in (("has_placer", "cluster_placer"), ("has_known_lode", "cluster_known_lode"),
                     ("has_unknown_type", "cluster_unknown_type")):
        out[col] = by[src].any().reindex(out.index).fillna(False).astype(bool)
    out["label"] = (out["has_known_lode"] | out["has_unknown_type"]).astype(int)
    out["label_known_lode"] = out["has_known_lode"].astype(int)
    out["placer_only"] = out["has_placer"] & (out["label"] == 0)
    # Sites from one cluster must stay in one spatial group: record, per cell,
    # the smallest cluster id it touches (used by src/splits.py).
    non_placer = g[~g["cluster_placer"]]
    out["cluster_link"] = non_placer.groupby("cell_id")["cluster"].min().reindex(out.index)
    return out


def main() -> None:
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    audit: dict = {}
    rect = study_rectangle()
    grid = make_grid(rect)
    audit["rectangle_km2"] = round(rect.area / 1e6, 1)
    audit["grid_cells_intersecting"] = int(len(grid))

    geo = geology_features(grid)
    chem = geochem_features(grid, audit)
    phys = geophysics_features(grid, rect)
    recs = gold_records(rect, audit)
    lab = cell_labels(grid, recs)

    cells = pd.concat([grid[["col", "row", "x_center", "y_center", "area_km2"]],
                       geo, chem, phys, lab], axis=1)
    cells["covered_airborne"] = cells["airborne_fraction"] >= C.MIN_AIRBORNE_FRACTION
    cells["covered_geology"] = cells["geology_fraction"].fillna(0) >= 0.5
    cells["in_study"] = (cells["covered_airborne"] & cells["covered_geology"]
                         & ~cells["placer_only"])

    s = cells[cells["in_study"]]
    audit.update({
        "cells_airborne_covered": int(cells["covered_airborne"].sum()),
        "cells_geology_covered": int(cells["covered_geology"].sum()),
        "cells_both_covered": int((cells["covered_airborne"] & cells["covered_geology"]).sum()),
        "cells_placer_only_excluded": int((cells["covered_airborne"] & cells["covered_geology"]
                                           & cells["placer_only"]).sum()),
        "cells_in_study": int(len(s)),
        "positive_cells_all_grid": int(cells["label"].sum()),
        "positive_cells_in_study": int(s["label"].sum()),
        "positive_cells_in_study_known_lode": int(s["label_known_lode"].sum()),
        "positive_cells_in_study_unknown_type_only": int(
            (s["label"].eq(1) & s["label_known_lode"].eq(0)).sum()),
        "prevalence_in_study": round(float(s["label"].mean()), 4),
        "cells_in_study_with_sediment_sample": int((s["chem_n_samples"] > 0).sum()),
        "chem_missing_fraction_in_study": {
            e: round(float(s[f"chem_{e}_missing"].mean()), 3) for e in C.CHEM_ELEMENTS},
        "dominant_units_in_study": int(s["dominant_unit"].nunique()),
        "non_placer_clusters_in_study_cells": int(
            recs[~recs["cluster_placer"] & recs["cell_id"].isin(s.index)]["cluster"].nunique()),
    })

    cells.to_csv(C.PROCESSED / "cells.csv", float_format="%.6g")
    keep = ["dep_id", "site_name", "latitude", "longitude", "dep_type", "dev_stat",
            "cluster", "record_placer", "cluster_placer", "cluster_known_lode",
            "cluster_unknown_type", "cell_id"]
    pd.DataFrame(recs[keep]).to_csv(C.PROCESSED / "gold_records.csv", index=False)
    (C.RESULTS / "data_audit.json").write_text(json.dumps(audit, indent=2))

    raw_files = ([C.MRDS_ZIP, C.SEDIMENT_GEOJSON]
                 + sorted(C.RS37_UNITS.parent.glob("GM_*"))
                 + [C.MIDBLOCK_DIR / f for f in C.MIDBLOCK_GRIDS.values()])
    manifest = {str(p.relative_to(C.ROOT)).replace("\\", "/"):
                {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in raw_files}
    (C.RESULTS / "data_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
