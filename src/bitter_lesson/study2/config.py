"""Frozen constants for Study 2 (design v1.1). Changing any value here after the freeze is a
deviation and must be logged in prereg/CHANGELOG.md."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# ------------------------------------------------------------------ paths
CODE_ROOT = Path(__file__).resolve().parents[3]   # this repository
ROOT = Path(os.environ.get("BL_STUDY2_ROOT", CODE_ROOT))   # where data, runs and results live (scripts/reproduce.py)
DATA = ROOT / "data" / "study2"
CACHE = DATA / "cache"            # downloaded source files (untrusted data; read with python -I)
POOLS = DATA / "pools"            # one JSONL per study: eligible pool after unit grouping
PREPARED = DATA / "prepared"      # canvases, references and mappings per image
SELECTION = DATA / "selection_v1.1.json"
RUNS = ROOT / "runs" / "study2"   # model outputs, call log, ledger
OUT = ROOT / "output" / "study2"  # scores, analysis tables, figures
AUDIT = ROOT / "audit" / "independence"
PREREG = ROOT / "prereg"
ENV_FILES = (CODE_ROOT / ".env.study2", CODE_ROOT / ".env")   # API keys, if not in the environment; never committed

# ------------------------------------------------------------------ seeds
SEED_BASE = 20261218                 # selector seed = SEED_BASE + study number
SEED_MANIP = SEED_BASE + 1000        # zoom crop ties, noise fields
SEED_SCHEDULE = SEED_BASE + 2000     # block order
SEED_BOOT = SEED_BASE + 3000         # bootstraps
N_BOOT = 10_000

# ------------------------------------------------------------------ canvas
CANVAS_LONG = 1024
PAD_GREY = (128, 128, 128)
ASPECTS = ("1:1", "4:3", "3:4", "16:9", "9:16")
ASPECT_TOL = 0.01                    # returned aspect differing by more than 1 % is flagged

# ------------------------------------------------------------------ scoring (lengths in output px of the 1024 grid)
TOL_OUT_PX = 3                       # tolerant F1 and boundary F1
SHIFT_MAX_OUT_PX = 40                # shift-corrected score
RING_OUT_PX = 10                     # contrast ring for bhatt
COLONY_MIN_AREA_OUT_PX = 4           # connected components smaller than this are dropped
PALETTE_QC_RGB = 60.0                # a pixel "fits the palette" if within this RGB distance
PURE_RGB = 16.0                      # a pixel is a "pure" palette colour if within this RGB distance

# ------------------------------------------------------------------ sampling
N_SEQUENCE = 20
N_STAGE1 = 10
N_T0 = 5
N_RESERVES = 3
N_SECOND_DRAWS = 10                  # second draws: position 1 of every study (CHANGELOG 43; was 16)
N_DEV = 1
N_ZOOM_PARENTS = 3
N_SEP_PARENTS = 3

# ------------------------------------------------------------------ Experiment 3b
ZOOM_FACTOR = 2.0
NOISE_TARGET_FRACTION = 0.5          # realised bhatt / parent bhatt
NOISE_TOL = 0.03                     # accept |realised/target - 1| <= 3 %
NOISE_CLIP_MAX_PCT = 5.0             # H5' dose attained only if <= 5 % of pixels clipped (§9.2)
AGAR_USE_DEMO = True                 # colony study uses the AGAR public demo as its pool (author's decision,
                                     # 2026-12-20; CHANGELOG 44). False = the full AGAR set at data/raw/new_sets/agar/full
RELEASE_WITHHOLD_INPUTS: tuple[str, ...] = ()  # studies whose source images are not redistributed. Empty since
                                     # CHANGELOG 68: the AGAR demo is released under AGAR's CC BY-NC 2.0, with attribution
STRETCH_FACTOR = 2.0                 # optional dissociation arm

# ------------------------------------------------------------------ analysis
ALPHA_FAMILY = 0.05
H1_MARGIN = 0.8                      # Delta = model - 0.8 x NB3
H1_MIN_MODELS = 2
H1_MIN_STUDIES = 5
H1_LOWER_LEVEL = 0.975               # simultaneous one-sided lower bounds
RHO_CLIP = 0.97

# ------------------------------------------------------------------ benchmark scorecard (§7.4, descriptive)
PAD_BLACK_MIN_PCT = 90.0             # padding "painted black" if at least this share of it is near-black
SKILL_MIN_RANGE = 0.05               # an image's skill is undefined if ceiling - floor is below this
ALIGN_MIN_SKILL = 0.2                # alignment is judged only where the shift-corrected skill reaches this
ALIGN_MIN_GAIN = 0.05                # misaligned: best shift > TOL_OUT_PX and it recovers >= this much skill

# ------------------------------------------------------------------ budget
BUDGET_CAP_USD = 110.0                # $100 registered; raised by the author for the anatomy rerun (CHANGELOG 73)
PROVIDER_CAPS_USD = {"fal": 50.0, "openrouter": 70.0}  # fal: ~$43 expected (CHANGELOG 49); OpenRouter: the dedicated key's $70 limit (CHANGELOG 45)
# OpenRouter key: the dedicated benchmark key if set, else the general key (never logged or written)
OPENROUTER_KEY_VARS = ("OPENROUTER_BENCH_KEY", "OPENROUTER_API_KEY")
# optional: a file outside the repository that holds only the dedicated OpenRouter key
BENCH_KEY_FILE = Path(os.environ["BL_BENCH_KEY_FILE"]) if os.environ.get("BL_BENCH_KEY_FILE") else None


@dataclass(frozen=True)
class StudyDef:
    number: int
    key: str
    title: str
    task: str                # semantic | binary | instance | thin | colony
    primary: str             # name of the primary score column
    trait: str               # name of the trait column
    target: str              # what the H3 image metrics are computed on
    zoom: bool = False       # zoom parent study (H4)
    separation: bool = False  # separation-challenge parent study (H5')
    in_h3: bool = True
    caps: tuple = field(default_factory=tuple)   # ((cluster_field, value_or_*), ((prefix, max), ...))


STUDIES: tuple[StudyDef, ...] = (
    StudyDef(1, "wheat", "Wheat organs (GWFSS)", "semantic", "miou", "head_area_bias", "heads",
             zoom=True, separation=True,
             caps=(("no_unit_id_institution", ((20, 2),)),)),
    StudyDef(2, "rosettes", "Rosette leaves (ALED)", "instance", "sbd", "count_error", "instance interiors"),
    StudyDef(3, "cells", "Epidermal cells (StomataQuant S2)", "instance", "f1_050", "count_error", "instance interiors",
             caps=(("cluster", ((10, 2), (20, 3))),)),
    StudyDef(4, "lesions", "Disease lesions (PlantSeg)", "binary", "iou", "area_bias", "lesion", zoom=True, separation=True),
    StudyDef(5, "anatomy", "Root anatomy (Zenodo 17726414)", "semantic", "miou", "aerenchyma_area_bias",
             "tissue union", zoom=True),
    StudyDef(6, "prmi", "Soil roots (PRMI)", "binary", "iou", "area_bias", "root", zoom=True, separation=True),
    StudyDef(7, "veins", "Leaf veins (LeafVeinCNN)", "thin", "iou", "density_bias", "vein", zoom=True, separation=True),
    StudyDef(8, "colonies", "Colony counting (AGAR)", "colony", "det_f1", "count_bias", "colonies", in_h3=False),
    StudyDef(9, "scs", "Soybean canopy UAV (SCS)", "binary", "iou", "area_bias", "canopy", zoom=True, separation=True),
    StudyDef(10, "fungal", "Fungal colonies (MV003)", "binary", "iou", "area_bias", "colony", zoom=True, separation=True),
)
STUDY = {s.key: s for s in STUDIES}
