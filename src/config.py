"""Shared constants for the Taylor Park gold-occurrence study.

Everything that defines the study (area, grid, feature names, seeds, paths)
lives here so that every script and notebook uses the same definitions.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

# --- raw inputs (see data/README.md for how to obtain each one) -------------
MRDS_ZIP = RAW / "mrds" / "mrds-csv.zip"
RS37_UNITS = RAW / "rs37" / "GM_MapUnitPolys.shp"
RS37_LINES = RAW / "rs37" / "GM_ContactsAndFaults.shp"
SEDIMENT_GEOJSON = RAW / "geochem" / "usgs_geochem_sediment.geojson"
MIDBLOCK_DIR = RAW / "midblock"
MIDBLOCK_GRIDS = {
    "rtp": "CO_MID_rtp.tif",        # reduced-to-pole magnetic intensity
    "hg": "CO_MID_hg_rtp.tif",      # horizontal gradient of RTP
    "vg": "CO_MID_vg_rtp.tif",      # vertical gradient of RTP
    "k": "CO_MID_k.tif",            # potassium
    "th": "CO_MID_th.tif",          # thorium
    "u": "CO_MID_u.tif",            # uranium
}

# --- study area and grid (Milestone 1 proposal) -----------------------------
LON_MIN, LON_MAX = -106.80, -106.35
LAT_MIN, LAT_MAX = 38.58, 39.02
GRID_CRS = "EPSG:26913"            # NAD83 / UTM zone 13N
CELL_M = 1000.0                    # 1 km cells
MIN_AIRBORNE_FRACTION = 0.5        # cell kept when >= 50 % of it has valid pixels

# --- label rules -------------------------------------------------------------
CLUSTER_LINK_M = 150.0             # records closer than this are one cluster

# --- evaluation protocol -----------------------------------------------------
BLOCK_M = 6000.0                   # side of a spatial block
SEED = 20261112                    # master seed
N_OUTER = 5                        # outer spatial folds
N_REPEATS = 5                      # repeats of the outer split
N_INNER = 4                        # inner spatial folds for tuning
TEST_FRACTION_FOLDS = 5            # 1 of 5 block-folds is the held-out test set
TOP_FRACTION = 0.10                # recall is reported in the top 10 % of cells

# --- features ----------------------------------------------------------------
CATEGORICAL = ["dominant_unit"]
GEOLOGY_NUM = ["unit_count", "fault_dist_m", "contact_dist_m",
               "fault_density", "contact_density"]
CHEM_ELEMENTS = ["Ag", "As", "Sb", "Bi", "Pb", "Zn"]
GEOCHEM_NUM = [f"chem_{e}" for e in CHEM_ELEMENTS]
GEOCHEM_FLAGS = [f"chem_{e}_missing" for e in CHEM_ELEMENTS]
GEOPHYS_NUM = ["mag_rtp_median", "mag_hg_mean", "mag_vg_absmean",
               "rad_k_median", "rad_th_median", "rad_u_median"]

FEATURE_GROUPS = {
    "geology": CATEGORICAL + GEOLOGY_NUM,
    "geochemistry": GEOCHEM_NUM + GEOCHEM_FLAGS,
    "geophysics": GEOPHYS_NUM,
}
ALL_FEATURES = (FEATURE_GROUPS["geology"] + FEATURE_GROUPS["geochemistry"]
                + FEATURE_GROUPS["geophysics"])

# Fixed, label-free transforms applied before any fitting (not learned).
LOG1P_FEATURES = ["fault_dist_m", "contact_dist_m", "fault_density",
                  "contact_density", "mag_hg_mean", "mag_vg_absmean"]
LOG_FEATURES = GEOCHEM_NUM         # concentrations are positive and right-skewed
