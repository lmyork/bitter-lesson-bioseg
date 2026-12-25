"""Adapters for studies 8-10: colony counting (AGAR), soybean canopy UAV (SCS), fungal plates (MV003)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

from .. import config as C
from .base import Candidate, Sample, StudyAdapter, ZipSource, to_bgr8

BLACK = (0, 0, 0)
from .base import BINARY_TARGET_RGB as TARGET  # noqa: E402


# ====================================================================== 8 colonies (AGAR)
class Colonies(StudyAdapter):
    """AGAR (Majchrowska et al. 2021). Expected layout once downloaded (set AGAR_ROOT to override):
    data/raw/new_sets/agar/full/**/<id>.jpg with <id>.json beside it, as in the public demo:
      {"background": ..., "classes": [...], "colonies_number": n (-1 uncountable),
       "sample_id": ..., "labels": [{"class", "x", "y", "width", "height", "id"}, ...]}
    Optional split lists (any *.txt whose name contains 'test') restrict the pool to the test split."""

    key, task = "colonies", "colony"
    palette = [("background", BLACK), ("colony", TARGET)]
    ROOT_DEFAULT = C.ROOT / "data/raw/new_sets/agar/full"
    DEMO = C.ROOT / "data/raw/new_sets/agar/demo/AGAR_representative"
    MIN_COLONIES, MAX_COLONIES = 5, 80
    INCLUDE_CONTAMINATION = True       # contaminant colonies are colonies for a class-agnostic count
    SPECIES = ("B.subtilis", "C.albicans", "E.coli", "P.aeruginosa", "S.aureus")

    def __init__(self, root: Path | None = None, allow_demo: bool | None = None):
        env = os.environ.get("AGAR_ROOT")
        self.root = Path(env) if env else (root or self.ROOT_DEFAULT)
        # the registered choice (config.AGAR_USE_DEMO) decides; the argument only overrides it in tests and tools
        self.allow_demo = C.AGAR_USE_DEMO if allow_demo is None else allow_demo
        self.use_demo = self.allow_demo and (C.AGAR_USE_DEMO or not self.root.is_dir())

    @staticmethod
    def stratum(species: list[str]) -> str:
        sp = sorted(set(species) - {"Contamination"})
        if sp == ["B.subtilis"]:
            return "1_bsubtilis_single"
        if len(sp) >= 2 and "P.aeruginosa" in sp:
            return "2_mixed_with_paeruginosa"
        if len(sp) >= 2:
            return "3_other_mixed"
        return "4_other_single"

    def _root(self) -> Path:
        if self.use_demo:
            return self.DEMO
        if self.root.is_dir():
            return self.root
        raise FileNotFoundError(f"AGAR not found at {self.root}. Download it (registration at neurosys.com/agar), "
                                "unpack it there or set AGAR_ROOT. --allow-demo uses the public demo, the declared fallback "
                                "(design §2.1, CHANGELOG 36).")

    def _test_ids(self, root: Path) -> set[str] | None:
        lists = [p for p in root.rglob("*.txt") if "test" in p.name.lower()]
        if not lists:
            return None
        ids = set()
        for p in lists:
            for line in p.read_text(errors="replace").split():
                ids.add(Path(line.strip()).stem)
        return ids

    def demo_ids(self) -> set[str]:
        return {p.stem for p in self.DEMO.rglob("*.json")} if self.DEMO.is_dir() else set()

    def candidates(self):
        root = self._root()
        test = self._test_ids(root)
        out = []
        for jp in sorted(root.rglob("*.json")):
            img = next((jp.with_suffix(s) for s in (".jpg", ".jpeg", ".png", ".JPG") if jp.with_suffix(s).is_file()), None)
            if img is None:
                continue
            try:
                d = json.loads(jp.read_text())
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if not isinstance(d, dict) or "labels" not in d:
                continue
            if test is not None and jp.stem not in test:
                continue
            species = [s for s in d.get("classes", []) if s != "Contamination"]
            out.append(Candidate(self.key, jp.stem, f"sample:{d.get('sample_id', jp.stem)}", self.stratum(species)[2:],
                                 self.stratum(species), "test" if test is not None else "no_split_defined",
                                 {"image": str(img), "json": str(jp)},
                                 {"background": d.get("background"), "species": species,
                                  "colonies_number": d.get("colonies_number"), "n_boxes": len(d["labels"]),
                                  "n_contamination": sum(l.get("class") == "Contamination" for l in d["labels"])}))
        return out

    # The §9.4 colony-type plates (two queries and the one-shot example), drawn from the demo's mixed plates
    # with seed 20265218 by illustrative.demo_mixed_plates (a test checks they still match).
    ILLUSTRATIVE_DEMO = ("11884", "11761", "11764")

    def excluded_units(self):
        """Full AGAR: every public demo plate (development and §9.4 material). Demo fallback (CHANGELOG 36,
        the full set unavailable at the freeze): the demo is the pool, minus the three §9.4 plates."""
        if self.use_demo:
            return {f"sample:{i}": "development (§9.4 illustrative colony-type plates)" for i in self.ILLUSTRATIVE_DEMO}
        out = {}
        for jp in self.DEMO.rglob("*.json"):
            d = json.loads(jp.read_text())
            out[f"sample:{d.get('sample_id', jp.stem)}"] = "public demo (development and illustrative use)"
        return out

    def boxes(self, d: dict) -> tuple[np.ndarray, list[str]]:
        labs = [l for l in d["labels"] if self.INCLUDE_CONTAMINATION or l.get("class") != "Contamination"]
        b = np.array([[l["x"], l["y"], l["width"], l["height"]] for l in labs], np.float64).reshape(-1, 4)
        return b, [l.get("class", "") for l in labs]

    def load(self, c):
        img = to_bgr8(cv2.imread(c.src["image"], cv2.IMREAD_COLOR))
        d = json.loads(Path(c.src["json"]).read_text())
        b, sp = self.boxes(d)
        return Sample(img, {"boxes": b, "species": sp}, {"type": "none"},
                      {"colonies_number": d.get("colonies_number"),
                       "n_non_contamination": sum(s != "Contamination" for s in sp) if self.INCLUDE_CONTAMINATION else len(sp)})

    def eligible(self, s):
        n_listed = s.meta["colonies_number"]
        n = len(s.ref["boxes"])
        if n_listed is None or n_listed < 0:
            return False, "uncountable plate"
        if s.meta["n_non_contamination"] != n_listed:
            return False, f"boxes incomplete ({s.meta['n_non_contamination']} boxes vs colonies_number {n_listed})"
        if not (self.MIN_COLONIES <= n <= self.MAX_COLONIES):
            return False, f"{n} colonies outside {self.MIN_COLONIES}-{self.MAX_COLONIES}"
        H, W = s.image.shape[:2]
        bx = s.ref["boxes"]
        if (bx[:, 0] < 0).any() or (bx[:, 1] < 0).any() or (bx[:, 0] + bx[:, 2] > W + 1).any() or (bx[:, 1] + bx[:, 3] > H + 1).any():
            return False, "box outside the image"
        return True, ""


# ====================================================================== 9 SCS
class Scs(StudyAdapter):
    key, task = "scs", "binary"
    palette = [("background", BLACK), ("soybean canopy", TARGET)]
    DIR = C.ROOT / "data/raw/new_sets/scs/SCS Dataset/Model Development Splits/test"
    PILOT = {"SCS_RS_249", "SCS_RS_360", "SCS_SHD_007", "SCS_SHD_061", "SCS_VS_011", "SCS_VS_288",
             "SCS_WI_047", "SCS_WI_141"}

    def candidates(self):
        out = []
        for p in sorted(self.DIR.glob("SCS_*.jpg")):
            if not p.with_suffix(".png").is_file():
                continue
            trial = p.stem.split("_")[1]
            out.append(Candidate(self.key, p.stem, p.stem, trial, trial, "test",
                                 {"image": str(p), "mask": str(p.with_suffix(".png"))}))
        return out

    def excluded_units(self):
        return {u: "pilot (10-lab examples; exploratory metrics)" for u in self.PILOT}

    def load(self, c):
        img = to_bgr8(cv2.imread(c.src["image"], cv2.IMREAD_COLOR))
        lab = (cv2.imread(c.src["mask"], cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        return Sample(img, {"labels": lab}, {"type": "none"})


# ====================================================================== 10 fungal plates (MV003)
class Fungal(StudyAdapter):
    key, task = "fungal", "binary"
    palette = [("background", BLACK), ("fungal colony", TARGET)]
    ZIP = Path(os.environ.get("MV003_ZIP", C.ROOT / "data/raw/new_sets/mv003/fungal_nitrogen_images_ORNL_2026.zip"))
    OFFSET = (1188, 684)               # gt masks (2656 x 3984) -> 1504 x 1504 transmission frame
    FRAME = 1504
    PILOT_PLATES = {"13", "16", "26"}
    # Sent to NB3/NB2 in exploratory multi-class, few-shot and figure work (Dec 2026, outside this
    # repository); excluded as development units (CHANGELOG 33).
    DEV_PLATES = {"1", "14", "15", "18"}

    def __init__(self):
        self.zip = ZipSource(self.key, str(self.ZIP))

    @staticmethod
    def parse(stem: str) -> dict:
        date, rest = stem.split("__")
        plate, strain, n, rep = rest.split("_")[:4]
        return {"date": date, "plate": plate, "strain": strain, "nitrogen": n, "rep": rep}

    def candidates(self):
        names = set(self.zip.names())
        out = []
        for n in sorted(names):
            if not (n.startswith("gt_masks/") and n.endswith(".png")):
                continue
            stem = n[len("gt_masks/"):-4]
            img = f"Originals/{stem}_raw.png"
            if img not in names:
                continue
            m = self.parse(stem)
            out.append(Candidate(self.key, stem, f"plate{m['plate']}", f"{m['strain']}_{m['nitrogen']}",
                                 f"{m['strain']}_{m['nitrogen']}", "all", {"image": img, "mask": n}, m))
        return out

    def excluded_units(self):
        out = {f"plate{p}": "pilot (new-set NB3 example)" for p in self.PILOT_PLATES}
        out.update({f"plate{p}": "development (exploratory multi-class and few-shot calls)" for p in self.DEV_PLATES})
        return out

    def load(self, c):
        img = to_bgr8(self.zip.image(c.src["image"], cv2.IMREAD_UNCHANGED))
        g = self.zip.image(c.src["mask"], cv2.IMREAD_UNCHANGED)
        x, y = self.OFFSET
        lab = (g[..., :3].max(-1) == 0)[y:y + self.FRAME, x:x + self.FRAME].astype(np.uint8)  # black = colony
        if lab.shape != img.shape[:2]:
            raise ValueError(f"mask crop {lab.shape} vs image {img.shape}")
        return Sample(img, {"labels": lab}, {"type": "none"})
