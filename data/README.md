# Data sources

## 1. Documented mineral occurrences: USGS MRDS

**Source:** U.S. Geological Survey, Mineral Resources Data System.  
**Access:** https://mrdata.usgs.gov/mrds/

Use the MRDS bulk-download option to obtain the CSV and its metadata. Keep the original download unchanged in local storage, record the retrieval date and SHA-256 checksum, and retain the supplied metadata. The metadata packaged with the existing project copy identifies edition 20160315.

### Inspected local copy

| Selection | Records |
|---|---:|
| Full MRDS CSV, all commodities | 304,632 |
| Records with state equal to Colorado | 17,669 |
| Colorado records listing Gold in any commodity field | 6,165 |
| Gold records with county equal to Gunnison | 378 |

These are source-record counts from the existing copy inspected in September 2026. They precede geographic validation, eligibility filtering, deduplication, and grid aggregation. The Gunnison count uses the recorded county text.

The CSV contains 46 columns. Key fields include:

| Field | Type | Use |
|---|---|---|
| dep_id | Text identifier | Track source records and duplicate review |
| site_name | Text | Record review |
| latitude, longitude | Numeric, decimal degrees, WGS84 | Assign records to grid cells |
| state, county | Text | Initial geographic filtering and location checks |
| commod1, commod2, commod3 | Commodity lists | Select records listing Gold |
| dev_stat | Category | Review occurrence, prospect, mine, and plant records |
| dep_type | Text | Review deposit type, including lode and placer |
| hrock_type, alteration, ore_ctrl | Text | Source-record context |
| ref, url | Text | Trace supporting references and record pages |

Initial selection: state equals Colorado and at least one comma-separated commodity list contains Gold, matched without case sensitivity. Keep the original record identifiers.

MRDS commodity fields supply the response-label evidence. Site-level ore descriptions and other occurrence-derived fields will be excluded from the independent geological predictor set.

### Label preparation and limitations

1. Check coordinates against the study boundary and review county-coordinate conflicts.
2. Review plants and ambiguous records before defining qualifying occurrences.
3. Group duplicate or nearby records according to a documented rule.
4. Assign qualifying records to cells in the projected analysis grid.
5. Set the cell label to 1 for at least one qualifying record, and 0 for none.

The Colorado gold subset has 5,205 distinct coordinate pairs. Coordinate coincidence can reflect duplicate descriptions, shared locations, or limited source precision. Deposit type is blank in 5,233 of the 6,165 records. The main scope is documented gold occurrence; a lode-only analysis would need additional deposit classification.

Exploration effort, reporting practices, and location error affect these labels. A cell with no record can still contain undiscovered or unreported gold. Several nearby records can also belong to one mineral system.

## 2. Geological predictors: USGS Colorado geological maps

**Source:** USGS Open-File Report 2005-1351, Preliminary Integrated Geologic Map Databases for the United States, Central States, Colorado.  
**Access:** https://pubs.usgs.gov/of/2005/1351/

Download the Colorado geology, fault, and dike layers and the accompanying metadata and unit-description tables. The existing project uses COgeol_dd, COfaults_dd, and COdikes_dd. Retain all shapefile companion files together.

| Layer | Mapped features in the inspected copy |
|---|---:|
| Rock-unit polygons | 7,335 |
| Fault-line segments | 11,505 |
| Dike-line segments | 1,309 |

The rock-unit layer contains 11 attribute columns plus polygon geometry. Useful attributes include ROCKTYPE1, ROCKTYPE2, UNIT_AGE, ORIG_LABEL, UNIT_LINK, and SOURCE. Faults supply line geometry and map codes; dikes additionally contain DIKE_LITH and DIKE_AGE.

The source CRS is NAD27 (EPSG:4267). Reproject map and occurrence layers to a common metric CRS before calculating areas, lengths, and distances. The proposed grid uses NAD83 / Conus Albers (EPSG:5070).

Candidate features include rock-type area fractions, geological age fractions, fault length per cell area, and distances to dikes or intrusive units. Final feature definitions and feature counts will be recorded with the preprocessing code.

UNIT_AGE is missing in 291 rock polygons, and ROCKTYPE2 is missing in 2,228. Blank secondary lithology can mean that no second rock type was recorded. Map scale and unit generalization limit the detail supported by these layers.

## 3. Study boundary and optional extensions

The existing project also holds a USGS state-boundary layer used to clip Colorado. The boundary source, version, and checksum will be fixed in the study data manifest before grid generation.

Existing geochemistry and Colorado Mineral Belt airborne magnetic/radiometric data may support later feature comparisons. Availability varies across Colorado. They are outside the initial geology-only model specification until their coverage and measurement definitions are audited.

## Storage, access, and privacy

The inputs are real-world data. No synthetic dataset is planned.

The source pages provide public access. Review each download's metadata, attribution requirements, and any third-party terms before redistribution. This repository contains access instructions rather than data copies.

MRDS includes historical names and narrative descriptions. Modeling will use location-based features and occurrence labels; personal names, contact details, and unnecessary narrative fields will stay outside the training table.

Downloaded CSV, Excel, GIS, imagery, and raster files are excluded by .gitignore. Store raw and processed files locally under data/raw/ and data/processed/. Preserve retrieval dates, checksums, CRS, and preprocessing decisions in a versioned manifest when the study dataset is assembled.
