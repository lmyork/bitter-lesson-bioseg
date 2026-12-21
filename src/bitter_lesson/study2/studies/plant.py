"""Adapters for studies 1-7 (design §2). Unit tables come from audit/independence/units.py."""

from __future__ import annotations

import collections
import datetime as dt
import json
import re
from pathlib import Path

import cv2
import numpy as np

from .. import config as C
from .base import (Candidate, Sample, StudyAdapter, ZipSource, max_variance_window, pixel_hash,
                   prepared_records, read_units_csv, stable_seed, to_bgr8)

BLACK = (0, 0, 0)
from .base import BINARY_TARGET_RGB as TARGET  # noqa: E402


def cross_split_units(rows: list[dict]) -> set[str]:
    by = collections.defaultdict(set)
    for r in rows:
        by[r["unit"]].add(r["split"])
    return {u for u, s in by.items() if len(s) > 1}


# ====================================================================== 1 wheat
class Wheat(StudyAdapter):
    key, task, n_classes = "wheat", "semantic", 4
    palette = [("background", BLACK), ("wheat head (spike)", (255, 255, 0)), ("stem", (0, 0, 255)),
               ("leaf", (0, 255, 0))]
    URL = "https://huggingface.co/datasets/GlobalWheat/GWFSS_v1.0/resolve/main/GWFSS_v1.0_labelled.zip"
    RAW_BGR = np.array([[0, 0, 0], [132, 255, 50], [255, 132, 50], [50, 255, 214]], np.int32)
    NO_ID_INSTITUTIONS: set[str] | None = None

    def __init__(self):
        self.zip = ZipSource(self.key, self.URL)

    def candidates(self):
        rows = read_units_csv("wheat_gwfss")
        conf = collections.defaultdict(set)
        for r in rows:
            conf[r["cluster"]].add(r["confidence"])
        no_id = {k for k, v in conf.items() if v == {"none"}}
        out = []
        for r in rows:
            out.append(Candidate(self.key, r["image"], r["unit"], r["cluster"], r["cluster"], "labelled",
                                 {"image": f"GWFSS_v1.0_labelled/images/{r['image']}",
                                  "mask": f"GWFSS_v1.0_labelled/masks/{r['image']}"},
                                 {"unit_confidence": r["confidence"],
                                  "no_unit_id_institution": r["cluster"] if r["cluster"] in no_id else ""}))
        return out

    def excluded_pixel_hashes(self):
        out = {}
        for rec in prepared_records("wheat_gwfss"):
            p = C.ROOT / "data/prepared/wheat_gwfss" / rec["image_path"]
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is not None:
                out[pixel_hash(img)] = f"paper 1 ({rec['stem']}, {rec['role']})"
        return out

    THUMB_MATCH_MAX = 1.0  # mean |grey difference| on 64x64 thumbnails; matches are <= 0.11, non-matches >= 22

    def excluded_units(self):
        """Paper 1 picked its 12 wheat images by Hugging Face row offset through the datasets-server API, which
        re-encodes them, so pixel hashes do not match. They are mapped to file names once by 64x64 grey thumbnail
        distance over every labelled image; every image within THUMB_MATCH_MAX (including exact duplicates stored
        under another name) excludes its whole unit. Cached in audit/independence/wheat_gwfss_paper1_map.json."""
        p = C.AUDIT / "wheat_gwfss_paper1_map.json"
        if not p.is_file():
            th = lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 64),
                                       interpolation=cv2.INTER_AREA).astype(np.float32)
            cands = self.candidates()
            T = np.stack([th(to_bgr8(self.zip.image(c.src["image"], cv2.IMREAD_COLOR))) for c in cands])
            matches = []
            for rec in prepared_records("wheat_gwfss"):
                q = th(cv2.imread(str(C.ROOT / "data/prepared/wheat_gwfss" / rec["image_path"]), cv2.IMREAD_COLOR))
                d = np.abs(T - q).mean((1, 2))
                for i in np.flatnonzero(d <= self.THUMB_MATCH_MAX):
                    matches.append({"paper1": f"{rec['stem']} ({rec['role']})", "image": cands[i].image_id,
                                    "unit": cands[i].unit, "distance": round(float(d[i]), 3)})
            p.write_text(json.dumps({"rule": f"thumbnail distance <= {self.THUMB_MATCH_MAX}",
                                     "n_paper1": len(prepared_records("wheat_gwfss")), "matches": matches}, indent=1))
        return {m["unit"]: f"paper 1 ({m['paper1']})" for m in json.loads(p.read_text())["matches"]}

    def load(self, c):
        img = to_bgr8(self.zip.image(c.src["image"], cv2.IMREAD_COLOR))
        m = self.zip.image(c.src["mask"], cv2.IMREAD_COLOR).astype(np.int32)
        d = ((m[:, :, None, :] - self.RAW_BGR[None, None]) ** 2).sum(-1)
        lab = d.argmin(-1).astype(np.uint8)
        return Sample(img, {"labels": lab, "n_classes": 4}, {"type": "none"})

    def eligible(self, s):
        if (s.ref["labels"] == 1).sum() < 50:
            return False, "no wheat head in the reference (fewer than 50 px)"
        return True, ""


# ====================================================================== 2 rosettes
class Rosettes(StudyAdapter):
    key, task = "rosettes", "instance"
    palette = [("background", BLACK)]
    URL = "https://zenodo.org/api/records/168158/files/images_and_annotations.zip/content"
    # Tray032 (paper-1 test tray) and Tray031 (the other annotated tray; paper 1 used two of its plants only as
    # in-context exemplars). Both trays share the sowing date: paper 1 dates 2015-12-24 as day 31 on each.
    TRAYS = ("PSI_Tray031", "PSI_Tray032")
    SOWN = dt.date(2015, 11, 23)       # paper 1: 2015-12-14 = 21 days after sowing
    STAGE_EDGES = (28, 35)             # growth stage strata by days after sowing: <28, 28-34, >=35

    def __init__(self):
        self.zip = ZipSource(self.key, self.URL)
        self._grid = {}

    def _frames(self, tray: str):
        names = self.zip.names()
        return sorted(n for n in names if f"{tray}/tv/gt/" in n and n.endswith("_top_gt.png"))

    def grid(self, tray: str) -> dict:
        """Fixed pot grid of a tray: centres of the 20 pots and the pot square side, found once from the
        union of all annotated frames (tray geometry, identical for every image of that tray)."""
        if tray in self._grid:
            return self._grid[tray]
        p = C.CACHE / self.key / f"pot_grid_{tray}.json"
        old = C.CACHE / self.key / "pot_grid.json"  # earlier single-tray cache (Tray032)
        if not p.is_file() and tray == "PSI_Tray032" and old.is_file():
            p.write_text(old.read_text())
        if p.is_file():
            self._grid[tray] = json.loads(p.read_text())
            return self._grid[tray]
        pts = []
        for f in self._frames(tray):
            g = self.zip.image(f)
            fg = (g[..., :3].max(2) > 0).astype(np.uint8)
            n, _, st, cen = cv2.connectedComponentsWithStats(cv2.dilate(fg, np.ones((11, 11), np.uint8)))
            pts += [cen[i] for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 300]
        pts = np.float32(pts)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 0.01)
        cv2.setRNGSeed(C.SEED_BASE)
        _, _, centres = cv2.kmeans(pts, 20, None, crit, 20, cv2.KMEANS_PP_CENTERS)
        d = np.sqrt(((centres[:, None] - centres[None]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        side = int(np.median(d.min(1)))
        centres = centres[np.lexsort((centres[:, 0], np.round(centres[:, 1] / side)))]  # row-major pot order
        self._grid[tray] = {"centres": centres.round(1).tolist(), "side": side, "shape": list(g.shape[:2])}
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self._grid[tray]))
        return self._grid[tray]

    def pot_of(self, tray: str, x: float, y: float) -> int:
        c = np.array(self.grid(tray)["centres"])
        return int(((c - [x, y]) ** 2).sum(1).argmin())

    def candidates(self):
        out = []
        for tray in self.TRAYS:
            for f in self._frames(tray):
                stamp = f.split(f"{tray}_")[-1].replace("_top_gt.png", "")
                das = (dt.date.fromisoformat(stamp[:10]) - self.SOWN).days
                stage = "early" if das < self.STAGE_EDGES[0] else ("mid" if das < self.STAGE_EDGES[1] else "late")
                for pot in range(20):
                    out.append(Candidate(self.key, f"{tray}_{stamp}#pot{pot:02d}", f"{tray}_pot{pot:02d}", tray,
                                         stage, "test", {"gt": f, "image": f.replace("/gt/", "/").replace("_gt.png", ".png"),
                                                         "pot": pot, "tray": tray}, {"das": das, "tray": tray}))
        return out

    def excluded_units(self):
        out = {}
        for rec in prepared_records("arabidopsis_aled"):
            tray = rec.get("tray")
            if tray not in self.TRAYS:
                continue
            x0, y0, x1, y1 = rec["crop_box_xyxy"]
            # test plants and exemplar plants alike: the whole pot (plant) is excluded
            out[f"{tray}_pot{self.pot_of(tray, (x0 + x1) / 2, (y0 + y1) / 2):02d}"] = f"paper 1 ({rec['stem']}, {rec['role']})"
        return out

    def load(self, c):
        g = self.grid(c.src.get("tray", "PSI_Tray032"))
        cx, cy = g["centres"][c.src["pot"]]
        side = g["side"]
        img = to_bgr8(self.zip.image(c.src["image"], cv2.IMREAD_COLOR))
        gt = self.zip.image(c.src["gt"])[..., :3]
        H, W = img.shape[:2]
        x0 = int(round(min(max(0, cx - side / 2), W - side)))
        y0 = int(round(min(max(0, cy - side / 2), H - side)))
        sub = gt[y0:y0 + side, x0:x0 + side].astype(np.int32)
        packed = (sub[..., 0] << 16) | (sub[..., 1] << 8) | sub[..., 2]
        lab = np.zeros(packed.shape, np.int32)
        for k, v in enumerate([v for v in np.unique(packed) if v != 0], 1):
            lab[packed == v] = k
        # separability: plant components (dilated 11 px) overlapping the square
        fg_full = (gt.max(2) > 0).astype(np.uint8)
        n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(fg_full, np.ones((11, 11), np.uint8)))
        inside = [i for i in np.unique(cc[y0:y0 + side, x0:x0 + side]) if i > 0 and st[i, cv2.CC_STAT_AREA] >= 30]
        touching = 0
        for i in inside:
            x, y, w, h = st[i, :4]
            if x < x0 or y < y0 or x + w > x0 + side or y + h > y0 + side:
                touching += 1
        return Sample(img[y0:y0 + side, x0:x0 + side].copy(), {"labels": lab},
                      {"type": "pot_square", "x0": x0, "y0": y0, "side": side},
                      {"n_plants_in_square": len(inside), "n_crossing_square": touching})

    def eligible(self, s):
        if s.meta["n_plants_in_square"] != 1 or s.meta["n_crossing_square"] != 0:
            return False, "pot not separable (other plant in the square or plant crosses it)"
        if s.ref["labels"].max() < 1:
            return False, "no leaves"
        return True, ""


# ====================================================================== 3 cells
class Cells(StudyAdapter):
    key, task = "cells", "instance"
    palette = [("background", BLACK)]
    URL = "https://zenodo.org/api/records/18934358/files/Supplementary%20Dataset%20S2.zip/content"
    BASE = "Test_stomata_and_pavement_cells_segmentation_model/"
    WINDOW_FRACTION = 0.5             # crop side = half the shorter image side
    MIN_FRAGMENT_PX = 50              # cell fragments cut by the window smaller than this are dropped

    def __init__(self):
        self.zip = ZipSource(self.key, self.URL)

    def candidates(self):
        names = self.zip.names()
        imgs = {Path(n).stem: n for n in names if n.startswith(self.BASE + "imgs/") and not n.endswith("/")}
        labels = {Path(n).stem: n for n in names if n.startswith(self.BASE + "groundtruth_labels/") and n.endswith(".txt")}
        out = []
        for r in read_units_csv("plant_cells"):
            s = r["image"]
            if s in imgs and s in labels:
                out.append(Candidate(self.key, s, r["unit"], r["cluster"], r["cluster"], "test",
                                     {"image": imgs[s], "labels": labels[s]}, {"unit_confidence": r["confidence"]}))
        return out

    def excluded_units(self):
        units = {r["image"]: r["unit"] for r in read_units_csv("plant_cells")}
        return {units[r["orig_stem"]]: f"paper 1 ({r['stem']})" for r in prepared_records("plant_cells")
                if r.get("orig_stem") in units}

    def load(self, c):
        img = to_bgr8(self.zip.image(c.src["image"], cv2.IMREAD_UNCHANGED))
        H, W = img.shape[:2]
        side = int(round(self.WINDOW_FRACTION * min(H, W)))
        seed = stable_seed(C.SEED_BASE, c.image_id)
        x0, y0 = max_variance_window(img, side, seed=seed)
        full = np.zeros((H, W), np.int32)
        polys = []
        for line in self.zip.read(c.src["labels"]).decode("utf-8", "replace").splitlines():
            t = line.split()
            if len(t) >= 7:
                polys.append((int(float(t[0])), np.array([float(v) for v in t[1:]]).reshape(-1, 2)))
        # larger cells first so small ones (stomata) drawn later stay visible, as in paper 1
        for k, (_, pts) in enumerate(sorted(polys, key=lambda p: -abs(cv2.contourArea(np.float32(p[1] * [W, H])))), 1):
            cv2.fillPoly(full, [np.round(pts * [W, H]).astype(np.int32)], k)
        lab = full[y0:y0 + side, x0:x0 + side]
        u, n = np.unique(lab, return_counts=True)
        small = u[(u > 0) & (n < self.MIN_FRAGMENT_PX)]
        lab = np.where(np.isin(lab, small), 0, lab)
        from ..decode import relabel
        return Sample(img[y0:y0 + side, x0:x0 + side].copy(), {"labels": relabel(lab)},
                      {"type": "max_variance_window", "x0": x0, "y0": y0, "side": side})


# ====================================================================== 4 lesions
class Lesions(StudyAdapter):
    key, task = "lesions", "binary"
    palette = [("background", BLACK), ("disease lesion", TARGET)]
    URL = "https://zenodo.org/api/records/17719108/files/plantseg.zip/content"

    def __init__(self):
        self.zip = ZipSource(self.key, self.URL)

    def candidates(self):
        import csv
        rows = list(csv.DictReader(open(C.AUDIT / "plantseg_Metadata.csv", encoding="utf-8-sig")))
        units = read_units_csv("plantseg_disease")
        cross = cross_split_units(units)
        out = []
        for r in rows:
            if r["Split"].strip().lower() != "test":
                continue
            url = r["URL"].strip()
            out.append(Candidate(self.key, r["Name"], url, r["Disease"], r["Disease"], "test",
                                 {"image": f"plantseg/images/test/{r['Name']}",
                                  "mask": f"plantseg/annotations/test/{r['Label file']}"},
                                 {"plant": r["Plant"], "cross_split_unit": url in cross}))
        return out

    def excluded_units(self):
        name2url = {r["image"]: r["unit"] for r in read_units_csv("plantseg_disease")}
        out = {u: "unit on both sides of the source split" for u in cross_split_units(read_units_csv("plantseg_disease"))}
        for r in prepared_records("plantseg_disease"):
            if r.get("orig_name") in name2url:
                out[name2url[r["orig_name"]]] = f"paper 1 ({r['stem']})"
        return out

    def load(self, c):
        img = to_bgr8(self.zip.image(c.src["image"], cv2.IMREAD_COLOR))
        m = self.zip.image(c.src["mask"], cv2.IMREAD_UNCHANGED)
        m = m.max(2) if m.ndim == 3 else m
        lab = (m > 0).astype(np.uint8)
        if lab.shape != img.shape[:2]:
            lab = cv2.resize(lab, img.shape[1::-1], interpolation=cv2.INTER_NEAREST_EXACT)
        return Sample(img, {"labels": lab}, {"type": "none"})


# ====================================================================== 5 anatomy
class Anatomy(StudyAdapter):
    key, task, n_classes = "anatomy", "semantic", 9
    palette = [("background", BLACK), ("cortex", (0, 255, 0)), ("metaxylem", (255, 0, 0)),
               ("stele tissue", (0, 0, 255)), ("aerenchyma", (255, 255, 0)), ("vascular bundle", (0, 255, 255)),
               ("sclerenchyma", (255, 0, 255)), ("epidermis", (255, 255, 255)), ("endodermis", (255, 128, 0))]
    URL = "https://zenodo.org/api/records/17726414/files/plant_data.zip/content"
    MARGIN = 0.05

    def __init__(self):
        self.zip = ZipSource(self.key, self.URL)

    def candidates(self):
        rows = read_units_csv("root_anatomy")
        cross = cross_split_units(rows)
        return [Candidate(self.key, r["image"], r["unit"], r["cluster"], r["cluster"], r["split"],
                          {"image": f"plant_data/multiclass/images/{r['image']}",
                           "mask": f"plant_data/multiclass/masks/{Path(r['image']).stem}.npy"},
                          {"unit_confidence": r["confidence"], "cross_split_unit": r["unit"] in cross})
                for r in rows if r["split"] == "test"]

    def excluded_units(self):
        rows = read_units_csv("root_anatomy")
        unit = {r["image"]: r["unit"] for r in rows}
        out = {u: "unit on both sides of the source split" for u in cross_split_units(rows)}
        for r in prepared_records("root_anatomy"):
            k = f"{r['orig_id']}.png"
            if k in unit:
                out[unit[k]] = f"paper 1 ({r['stem']})"
        return out

    @staticmethod
    def section_box(img: np.ndarray, margin: float = 0.05) -> tuple[int, int, int, int]:
        """Image-only crop: Otsu threshold; the side touching the image border least is the section;
        largest component after opening; bounding box plus a margin of 5 % of its size."""
        g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        _, th = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        H, W = g.shape
        border = np.zeros((H, W), bool)
        border[[0, -1], :] = border[:, [0, -1]] = True
        cand = [th.astype(bool), ~th.astype(bool)]
        fg = min(cand, key=lambda m: (m & border).sum() / border.sum())
        fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(fg)
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 1 else None
        if i is None:
            return 0, 0, W, H
        x, y, w, h = st[i, :4]
        mx, my = int(round(margin * w)), int(round(margin * h))
        return max(0, x - mx), max(0, y - my), min(W, x + w + mx), min(H, y + h + my)

    def load(self, c):
        img = to_bgr8(self.zip.image(c.src["image"], cv2.IMREAD_COLOR))
        lab = self.zip.npy(c.src["mask"]).astype(np.uint8)
        if lab.shape != img.shape[:2]:
            raise ValueError(f"mask {lab.shape} vs image {img.shape}")
        x0, y0, x1, y1 = self.section_box(img, self.MARGIN)
        return Sample(img[y0:y1, x0:x1].copy(), {"labels": lab[y0:y1, x0:x1].copy(), "n_classes": 9},
                      {"type": "otsu_section_box", "box": [x0, y0, x1, y1]},
                      {"ref_px_outside_crop": int((lab > 0).sum() - (lab[y0:y1, x0:x1] > 0).sum())})


# ====================================================================== 6 PRMI
class Prmi(StudyAdapter):
    key, task = "prmi", "binary"
    palette = [("background", BLACK), ("root", TARGET)]
    URL = "https://zenodo.org/api/records/5974905/files/PRMI_official.zip/content"

    def __init__(self):
        self.zip = ZipSource(self.key, self.URL)

    def candidates(self):
        names = self.zip.names()
        units = {r["image"]: r for r in read_units_csv("roots_prmi")}
        cross = cross_split_units(list(units.values()))
        out = []
        for jn in sorted(n for n in names if n.startswith("PRMI_official/test/labels_image_gt/") and n.endswith(".json")):
            sub = Path(jn).stem[: -len("_test")]
            for r in json.loads(self.zip.read(jn)):
                if r.get("has_root") != 1 or r["image_name"] not in units:
                    continue
                u = units[r["image_name"]]
                out.append(Candidate(self.key, r["image_name"], u["unit"], u["cluster"], r["crop"], "test",
                                     {"image": f"PRMI_official/test/images/{sub}/{r['image_name']}",
                                      "mask": f"PRMI_official/test/masks_pixel_gt/{sub}/{r['binary_mask']}"},
                                     {"cross_split_unit": u["unit"] in cross, "date": r.get("date"), "depth": r.get("depth")}))
        return out

    def excluded_units(self):
        units = {r["image"]: r["unit"] for r in read_units_csv("roots_prmi")}
        out = {u: "unit on both sides of the source split" for u in cross_split_units(read_units_csv("roots_prmi"))}
        for r in prepared_records("roots_prmi"):
            n = Path(r.get("source_image", "")).name
            if n in units:
                out[units[n]] = f"paper 1 ({r['stem']})"
        return out

    def load(self, c):
        img = to_bgr8(self.zip.image(c.src["image"], cv2.IMREAD_COLOR))
        m = self.zip.image(c.src["mask"], cv2.IMREAD_UNCHANGED)
        m = m[:, :, :3].max(2) if m.ndim == 3 else m  # masks are RGBA: ignore alpha (always 255), as paper 1
        lab = (m > 128).astype(np.uint8)  # as paper 1
        if lab.shape != img.shape[:2]:
            lab = cv2.resize(lab, img.shape[1::-1], interpolation=cv2.INTER_NEAREST_EXACT)
        return Sample(img, {"labels": lab}, {"type": "none"})


# ====================================================================== 7 veins
class Veins(StudyAdapter):
    key, task = "veins", "thin"
    palette = [("background", BLACK), ("leaf vein", TARGET)]
    SITES = ("BEL", "BNTa", "BNTb", "BSO", "DAF2", "DAS1", "ESAa", "ESAb", "SER", "SLF")
    URL = "https://zenodo.org/api/records/4008614/files/{site}-downsampled_images.zip/content"
    # Leaves held out by the LeafVeinCNN authors (to confirm from the paper / authors before the freeze).
    # None = not yet confirmed: every leaf is eligible and the specialist comparison is flagged.
    CNN_TEST_LEAVES: set[str] | None = None
    PILOT_TREES = {"SLF-T111": "pilot (new-set NB3 example)", "SLF-T114": "pilot (new-set NB3 example)",
                   "SLF-T116": "pilot (new-set NB3 example)"}

    def __init__(self):
        self.zips = {s: ZipSource(self.key, self.URL.format(site=s), tag=s) for s in self.SITES}

    def candidates(self):
        out = []
        for site, z in self.zips.items():
            dirs = sorted({n.split("/")[0] for n in z.names() if n.endswith("_img.png")})
            for d in dirs:
                code = d.replace("-CLAHEm_ds", "")
                m = re.match(r"^([A-Za-z0-9]+)-T(\d+)", code)
                tree = f"{m.group(1)}-T{m.group(2)}" if m else code
                files = {k: f"{d}/{d}_{k}.png" for k in ("img", "roi", "seg", "mask", "cnn")}
                if self.CNN_TEST_LEAVES is not None and code not in self.CNN_TEST_LEAVES:
                    continue
                out.append(Candidate(self.key, code, tree, site, site, "cnn_test" if self.CNN_TEST_LEAVES else "unconfirmed",
                                     {"site": site, **files}, {"tree": tree}))
        return out

    def excluded_units(self):
        return dict(self.PILOT_TREES)

    def load(self, c):
        z = self.zips[c.src["site"]]
        img = to_bgr8(z.image(c.src["img"], cv2.IMREAD_COLOR))
        roi = z.image(c.src["roi"], cv2.IMREAD_GRAYSCALE) > 0
        seg = z.image(c.src["seg"], cv2.IMREAD_GRAYSCALE) > 0
        ys, xs = np.where(roi)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        return Sample(img[y0:y1, x0:x1].copy(),
                      {"labels": (seg & roi)[y0:y1, x0:x1].astype(np.uint8), "roi": roi[y0:y1, x0:x1].copy()},
                      {"type": "traced_region_box", "box": [int(x0), int(y0), int(x1), int(y1)]})
