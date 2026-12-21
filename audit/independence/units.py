"""Assign every annotated image in each candidate pool to an independence unit.

Reads the file listings and metadata fetched into this folder (central directories of the
Zenodo/HF archives, PlantSeg Metadata.csv, local DeepRootLab/PlantRootSeg copies) and writes
<dataset>_units.csv (image, split, unit, cluster, confidence) plus summary.csv.

unit     = finest grouping believed to be one biological individual or source
cluster  = coarser grouping (site, contributor, institution) for cluster-robust uncertainty
confidence = metadata (parsed from documented fields), filename (parsed from naming pattern,
             undocumented), none (no information: each file is its own unit pending visual checks)
"""

from __future__ import annotations

import csv
import collections
import re
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def lines(name):
    return [l.strip() for l in open(HERE / name, encoding="utf-8") if l.strip()]


def write(name, rows):
    with open(HERE / f"{name}_units.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "split", "unit", "cluster", "confidence"])
        w.writeheader()
        w.writerows(rows)
    return rows


def aled():
    # Leaf annotations exist for whole-tray frames of Tray031 (dataset training tray) and Tray032 (test tray).
    # Each tray holds 20 pots; a pot is one plant followed over time. Pot identity per crop is resolved by
    # crop position at sampling time, so the unit table lists pots x annotated frames.
    out = []
    for n in lines("arabidopsis_aled_files.txt"):
        if "/gt/" not in n:
            continue
        tray = re.search(r"(PSI_Tray\d+)", n).group(1)
        for pot in range(20):
            out.append(dict(image=f"{n.split('/')[-1]}#pot{pot:02d}", split="test" if tray == "PSI_Tray032" else "train",
                            unit=f"{tray}_pot{pot:02d}", cluster=tray, confidence="metadata"))
    return write("arabidopsis_aled", out)


def prmi():
    pat = re.compile(r"PRMI_official/(\w+)/images/([^/]+)/([A-Za-z]+)_T(\d+)_L(\d+)_(\d{4})\.\d\d\.\d\d_\d+_([A-Z]+)")
    names = lines("roots_prmi_files.txt")
    masks = {l.replace("masks_pixel_gt", "images").replace("/GT_", "/").rsplit(".", 1)[0] for l in names if "masks_pixel_gt" in l}
    out = []
    for l in names:
        m = pat.search(l)
        if not m or l.rsplit(".", 1)[0] not in masks:
            continue
        split, sub, sp, tube, loc, year, code = m.groups()
        # tube within species collection and season = one plant root system; code may be operator, so not used
        out.append(dict(image=l.split("/")[-1], split=split, unit=f"{sub}_{year}_T{int(tube)}", cluster=f"{sub}_{year}",
                        confidence="metadata"))
    return write("roots_prmi", out)


def plantseg():
    out = []
    for r in csv.DictReader(open(HERE / "plantseg_Metadata.csv", encoding="utf-8-sig")):
        url = r["URL"].strip()
        out.append(dict(image=r["Name"], split=r["Split"].lower(), unit=url, cluster=r["Disease"],
                        confidence="metadata"))
    return write("plantseg_disease", out)


def wheat():
    out = []
    for l in lines("wheat_gwfss_files.txt"):
        if "/images/" not in l:
            continue
        inst, fn = l.split("/")[2], l.split("/")[-1].rsplit(".", 1)[0]
        unit, conf = fn, "none"
        rules = [
            ("ETHZ", r"^(FPWW\d+|Plot\d+WW\d+)"), ("INRAE", r"(\w+?)_\d{4}-\d\d-\d\d_uplot_(.+?)_camera"),
            ("RRES", r"^(?:\d+_)?(\d+-\d+)-"), ("ULiege_CRA-W", r"^(\d{4})_"), ("NJAU", r"^(.*)-\d+$"),
            ("USASK", r"^(\d+)-compressed"), ("UTokyo", r"_(EOS\d+)_"),
        ]
        for i, rx in rules:
            if inst == i and (m := re.search(rx, fn)):
                unit, conf = "_".join(m.groups()), "filename"
        out.append(dict(image=l.split("/", 2)[2], split="labelled", unit=f"{inst}:{unit}", cluster=inst, confidence=conf))
    return write("wheat_gwfss", out)


def cells():
    out = []
    for l in lines("plant_cells_s2_files.txt"):
        if "Test_stomata_and_pavement_cells_segmentation_model/imgs/" not in l:
            continue
        fn = l.split("/")[-1].rsplit(".", 1)[0]
        rules = [
            (r"^(9\.\d\d)\.", "set9"), (r"^cby_Arabidopsis_(\w+Leaf)", "cby"), (r"^(gp1\d-\d{3})", "gp"),
            (r"^hlz_Arabidopsis_\w+_(\d)-", "hlz"), (r"^(wt.*?d\d) PI (\d)-", "wt"), (r"^wyy_Arabidopsis_\w+_(-\d)_", "wyy"),
            (r"^wzy_AT_top_(\d)-", "wzy"), (r"^(czq)_", "czq"), (r"^(fsq)_", "fsq"),
        ]
        unit, cl, conf = fn, "other", "none"
        for rx, c in rules:
            if m := re.search(rx, fn):
                cl, conf = c, "filename"
                unit = f"{c}:" + "_".join(m.groups()) if c not in ("czq", "fsq") else f"{c}:{fn}"
                if c in ("czq", "fsq"):
                    conf = "none"
                break
        out.append(dict(image=fn, split="test", unit=unit, cluster=cl, confidence=conf))
    return write("plant_cells", out)


def root_anatomy():
    out = []
    test = set(lines("root_anatomy_test_joint.txt")[0].split()) if False else set(open(HERE / "root_anatomy_test_joint.txt").read().split())
    # Near-identical re-crops of one section found by image similarity and confirmed by eye
    # (root_anatomy_thumbs/); 30/43 and 31/45 cross the source's train/test split.
    dup = {43: 30, 58: 29, 45: 31}
    for i in range(125):
        sp = "PearlMillet" if i <= 84 else "Sorghum"
        k = dup.get(i, i)
        is_dup = i in dup or i in dup.values()
        out.append(dict(image=f"{i}.png", split="test" if f"{i}.png" in test else "train",
                        unit=f"{sp}:dup{k}" if is_dup else f"{sp}:{i}", cluster=sp,
                        confidence="visual" if is_dup else "none"))
    return write("root_anatomy", out)


def populus():
    stems = ["C_1_14_18_bot", "C_1_8_1_bot", "C_1_21_27_bot", "C_1_29_24_bot", "C_1_4_19_bot", "C_1_7_2_bot", "C_1_8_12_bot", "C_2_26_51_bot"]
    return write("populus_veins", [dict(image=s, split="val" if s in ("C_1_14_18_bot", "C_1_8_1_bot") else "train",
                                        unit=s.rsplit("_", 1)[0], cluster=f"block{s.split('_')[1]}", confidence="metadata") for s in stems])


def deeprootlab():
    import pyarrow.parquet as pq
    t = pq.read_table(ROOT / "data/raw/followup/deeprootlab/data.parquet", columns=["split", "PipeID", "Position", "timestamp"]).to_pylist()
    return write("deeprootlab", [dict(image=f"{r['PipeID']}_{r['Position']}_{r['timestamp']}", split=r["split"],
                                      unit=f"pipe{r['PipeID']}", cluster=r["timestamp"][:4], confidence="metadata") for r in t])


def plantrootseg():
    z = zipfile.ZipFile(ROOT / "data/raw/followup/plantrootseg/dataset.zip")
    out = []
    for i in z.infolist():
        if "/Partial_Dataset/" in i.filename and ("/Images/" in i.filename) and not i.is_dir():
            fn = i.filename.rsplit("/", 1)[1]
            m = re.search(r"_T(\d+)_", fn)
            sp = "Peanut" if "PEANUT" in fn.upper() else "Switchgrass"
            out.append(dict(image=fn, split="partial", unit=f"{sp}_T{m.group(1)}" if m else fn, cluster=sp,
                            confidence="filename" if m else "none"))
    return write("plantrootseg", out)


if __name__ == "__main__":
    summary = []
    for name, fn in [("populus_veins", populus), ("wheat_gwfss", wheat), ("arabidopsis_aled", aled), ("plant_cells", cells),
                     ("plantseg_disease", plantseg), ("root_anatomy", root_anatomy), ("roots_prmi", prmi),
                     ("deeprootlab", deeprootlab), ("plantrootseg", plantrootseg)]:
        rows = fn()
        for split in sorted({r["split"] for r in rows}) + ["ALL"]:
            rs = rows if split == "ALL" else [r for r in rows if r["split"] == split]
            u = collections.Counter(r["unit"] for r in rs)
            summary.append(dict(dataset=name, split=split, images=len({r["image"].split("#")[0] for r in rs}),
                                units=len(u), clusters=len({r["cluster"] for r in rs}),
                                max_images_per_unit=max(u.values()),
                                confidence=",".join(sorted({r["confidence"] for r in rs}))))
    with open(HERE / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(f"{s['dataset']:18s} {s['split']:10s} images {s['images']:6d} units {s['units']:5d} clusters {s['clusters']:4d} max/unit {s['max_images_per_unit']:5d} {s['confidence']}")
