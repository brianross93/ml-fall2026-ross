# Data

All inputs are public, observed datasets. No synthetic data is used.

`data/processed/cells.csv` is committed. It is the 1 km grid-cell table that
every model reads (1,993 rows; one row per cell with its features, labels and
coverage flags), so the experiments run from a clean clone without any
download. The raw files are not committed: together they are about 135 MB, and
the repository keeps access instructions instead. To rebuild `cells.csv`, place
the raw files as listed below and run `python -m src.build_dataset`.

`data/processed/study_area_usgs_imagery.jpg` is the public-domain USGS The
National Map satellite basemap cached for Figure 1 (`USGSImageryOnly`,
NAD83 / UTM zone 13N). `src/make_figures.py` auto-fetches it if absent;
the local cache is not committed. If imagery is unavailable, Figure 1 uses
a neutral background.

## Raw files and where they go

| Path under `data/raw/` | Source | Used for |
|---|---|---|
| `mrds/mrds-csv.zip` | USGS Mineral Resources Data System, bulk CSV download, edition 20160315. https://mrdata.usgs.gov/mrds/ | Gold-occurrence labels |
| `rs37/GM_MapUnitPolys.*`, `rs37/GM_ContactsAndFaults.*` | Colorado Geological Survey Resource Series 37, Gunnison County, 2022 GIS compilation (`RS-37_Gunnison_County_Geology_Map-open` folder of the download). https://doi.org/10.58783/cgs.rs37.xdoz4005 | Geology features |
| `geochem/usgs_geochem_sediment.geojson` | USGS geochemical data release (https://doi.org/10.5066/P1FXE9GK), sediment samples inside the study rectangle, exported from the USGS `Geochem_features` feature service with the fields `sample_source`, `primary_class`, `date_collect` and `<element>_ppm` | Stream-sediment features |
| `midblock/CO_MID_{rtp,hg_rtp,vg_rtp,k,th,u}.tif` | USGS airborne magnetic and radiometric survey, Colorado Mineral Belt Mid Block, 2023 (https://doi.org/10.5066/P13GZYNT), 50 m GeoTIFF grids from the contractor grid folder | Geophysics features |

`results/data_manifest.json` records the size and SHA-256 of every raw file
that produced the committed table. Retrieval of the local copies: MRDS,
RS-37 and the sediment export on 14 August 2026; airborne grids on
18 August 2026.

## Study area and grid

Rectangle 106.80°W to 106.35°W, 38.58°N to 39.02°N (about 1,909 km²), gridded
at 1 km in NAD83 / UTM zone 13N (EPSG:26913). 1,993 cells intersect the
rectangle. Edge cells are clipped to the rectangle.

A cell enters the study when all three hold:

- at least 50 % of the cell has valid airborne pixels;
- at least 50 % of the cell is covered by RS-37 map units (the map stops at the
  Gunnison County line, so cells east of the Continental Divide drop out);
- it is not a placer-only cell.

That leaves 1,095 study cells, 48 of them gold cells. `results/data_audit.json`
holds every count.

## Labels

MRDS records inside the rectangle whose commodity lists include gold: 164
records at 114 distinct coordinates. Records closer than 150 m are linked into
one cluster (single linkage): 106 clusters. A cluster is placer when any of its
records has deposit type "Placer" or "placer" in the site name: 25 clusters,
removed. Of the 81 remaining clusters, 24 include a record typed vein or
replacement and 57 have no deposit type.

- `label` = 1 when the cell holds at least one non-placer cluster record.
- `label_known_lode` = 1 when the cell holds a cluster with a vein or
  replacement record.
- A 0 means no qualifying MRDS record. It does not mean gold is absent.

MRDS site names appear only in `data/processed/gold_records.csv`, which is
rebuilt locally and not committed. `cells.csv` holds no names or narrative
fields.

## Features (24 before encoding)

| Group | Columns | Definition |
|---|---|---|
| Geology | `dominant_unit` | RS-37 map unit with the largest area in the cell (categorical) |
| | `unit_count` | number of map units in the cell |
| | `fault_dist_m`, `contact_dist_m` | distance from the cell centre to the nearest mapped fault / contact |
| | `fault_density`, `contact_density` | mapped length per mapped area, km per km² |
| Geochemistry | `chem_Ag`, `chem_As`, `chem_Sb`, `chem_Bi`, `chem_Pb`, `chem_Zn` | median concentration (ppm) of stream and stream/river sediment samples located in the cell |
| | `chem_<element>_missing` | 1 when the cell has no usable value for that element |
| Geophysics | `mag_rtp_median` | median reduced-to-pole magnetic intensity |
| | `mag_hg_mean`, `mag_vg_absmean` | mean horizontal gradient, mean absolute vertical gradient |
| | `rad_k_median`, `rad_th_median`, `rad_u_median` | median potassium, thorium, uranium |

`chem_n_samples` (sediment samples in the cell) is kept for the coverage-only
check and is not a model input in the main comparison.

### Sediment values below the detection limit

The export stores a value below the detection limit as the negative of that
limit. A fixed rule, set before modelling and never fitted, handles them: the
value is kept as half the limit when the limit is at or below a per-element
threshold (Ag 1, As 10, Sb 3, Bi 1, Pb 5, Zn 100 ppm, close to the typical
detected value in this area) and is treated as not measured otherwise. The
1979 NURE samples report silver and bismuth only as "less than 5 ppm", so those
two elements are missing in about 94 % of study cells.

### Notes on the airborne grids

The three magnetic grids carry a local coordinate system without an EPSG code;
their extents match the radiometric grids, which are WGS 84 / UTM zone 13N.
They are read as UTM 13N coordinates. The difference between WGS 84 and NAD83
UTM is about a metre and is ignored at a 1 km cell size.

## Licences and redistribution

USGS products are in the public domain. The Colorado Geological Survey
publication is free to download; the repository redistributes only quantities
derived from it (unit codes, distances and densities per cell), not the map
files. Check the CGS terms before publishing the raw map data anywhere.
