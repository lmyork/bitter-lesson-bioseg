"""Beyond the benchmark (design §9.4): finer label sets than the datasets annotate, with merge-back scoring.

Illustrative, not confirmatory. A general model can be asked for classes its source dataset never
annotated (awns apart from the spike, lateral apart from main roots, zones of a fungal colony, colony
types on a mixed plate). Those finer classes have no reference, but each variant's classes merge back
onto the dataset's own classes, so the merged map is scored against the existing reference exactly as
in the benchmark and compared with the standard prompt on the same image and model:

    merge-back gap = merged score (refined prompt) - score (standard prompt)

A gap near 0 means the finer split cost nothing at the level that can be checked. The finer classes are
shown beside the inputs and summarised by their area shares. Colony types are scored directly where
AGAR boxes carry the species (type agreement under the better of the two colour-to-species assignments).

Images (never benchmark images): for the plant and fungal variants, the study's development unit and its
first unused reserve from the frozen selection; for colony types, mixed-culture plates of the public
AGAR demo (development material, excluded from the benchmark pool), drawn with the seed. The one-shot
variant adds one further demo plate and its reference (filled ellipses in the two type colours) as an
example; it is the only prompt in the study with an example image.

Models: NB3 and the two non-Google T1 models with the highest stage-1 headline index (chosen after
Experiment 1; the section makes no comparative claim)."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config as C
from .decode import nearest_palette
from .prepare import Mapping, encode_png
from .prompts import COMMON
from .readout import labels_to_ref, points_to_ref, read_output
from .scoring import colony_scores, score
from .studies.base import BINARY_TARGET_RGB

BLACK = (0, 0, 0)
RED, BLUE, GREEN, YELLOW, CYAN = (255, 0, 0), (0, 0, 255), (0, 255, 0), (255, 255, 0), (0, 255, 255)
ORANGE = (255, 128, 0)
SEED_ILLUS = C.SEED_BASE + 4000
N_IMAGES = 2            # per variant
N_MODELS_EXTRA = 0      # NB3 only (CHANGELOG 43: budget; was 2 non-Google models)


@dataclass(frozen=True)
class Variant:
    key: str
    study: str                      # source study (reference, prepared inputs, base prompt)
    kind: str                       # "labels" (semantic/binary merge-back) | "colony_types"
    palette: tuple                  # ((name, rgb), ...); index 0 is background
    merge: tuple = ()               # refined class -> base class (labels variants)
    lead: str = ""                  # first prompt line(s)
    definitions: str = ""
    oneshot: bool = False
    notes: str = field(default="", compare=False)


def _classes(p) -> str:
    return "; ".join(f"{n}: RGB {c[0]}, {c[1]}, {c[2]}" for n, c in p[1:])


VARIANTS: dict[str, Variant] = {v.key: v for v in (
    Variant("wheat_awns", "wheat", "labels",
            (("background", BLACK), ("spike body (the grain-bearing head without its awns)", YELLOW),
             ("awns (the bristles on the head)", ORANGE), ("stem", BLUE), ("leaf", GREEN)),
            merge=(0, 1, 1, 2, 3),
            definitions="Stem means the culm and peduncle; leaf means leaf blades and sheaths. Everything else "
                        "(soil, sky, background, other objects) is background.",
            notes="GWFSS annotates awns as part of the head; spike body + awns merge to head."),
    Variant("prmi_root_orders", "prmi", "labels",
            (("background", BLACK), ("main roots (thicker primary, seminal or nodal axes)", GREEN),
             ("lateral roots (thinner branches, fine rootlets and root tips)", RED)),
            merge=(0, 1, 1),
            definitions="This is a minirhizotron image taken through a clear tube in soil. Soil, the tube surface "
                        "and anything else are background.",
            notes="PRMI annotates all roots as one class; main + lateral merge to root."),
    Variant("lesion_tissue", "lesions", "labels",
            (("background", BLACK), ("disease lesion", BINARY_TARGET_RGB), ("healthy plant tissue", GREEN)),
            merge=(0, 1, 0),
            definitions="A disease lesion is any visibly diseased tissue on the plant (spots, blight, rust pustules, "
                        "mildew, mosaic or necrotic areas). Healthy plant tissue is any plant tissue without visible "
                        "disease. Everything that is not plant is background.",
            notes="PlantSeg annotates lesions only; healthy tissue merges to background."),
    Variant("fungal_zones", "fungal", "labels",
            (("background outside the dish", BLACK), ("dish wall, rim and tape", BLUE),
             ("uncolonised agar", CYAN), ("sparse, translucent outer margin of the colony", GREEN),
             ("dense, opaque inner body of the colony", YELLOW), ("central inoculation plug", RED)),
            merge=(0, 0, 0, 1, 1, 1),
            definitions="This is a petri plate imaged by transmitted light. The colony is everything covered by the "
                        "fungus: its plug, its dense body and its thin margin.",
            notes="MV003 annotates the colony as one class; plug + body + margin merge to colony."),
    Variant("colony_types", "colonies", "colony_types",
            (("background", BLACK), ("colonies of one kind", RED), ("colonies of the other kind", BLUE)),
            lead="This is a photo of an agar plate with colonies of two different microorganisms. Paint every "
                 "individual colony as a separate filled blob matching its position and size: colonies of one kind "
                 "pure RGB 255, 0, 0 and colonies of the other kind pure RGB 0, 0, 255, telling the kinds apart by "
                 "their appearance (colour, size, texture, edge). Keep touching colonies apart with a thin black "
                 "gap. The plate, agar, rim, labels and everything else are background.",
            notes="AGAR boxes carry the species; scored by detection F1 (merged) and type agreement."),
    Variant("colony_types_oneshot", "colonies", "colony_types",
            (("background", BLACK), ("colonies of one kind", RED), ("colonies of the other kind", BLUE)),
            oneshot=True,
            lead="The first image is the plate to label. The second image is another plate of the same kind and the "
                 "third image is its correct label map, drawn with the rules below; follow it.\n"
                 "This is a photo of an agar plate with colonies of two different microorganisms. Paint every "
                 "individual colony as a separate filled blob matching its position and size: colonies of one kind "
                 "pure RGB 255, 0, 0 and colonies of the other kind pure RGB 0, 0, 255, telling the kinds apart by "
                 "their appearance (colour, size, texture, edge). Keep touching colonies apart with a thin black "
                 "gap. The plate, agar, rim, labels and everything else are background.",
            notes="Same plates and scoring as colony_types; the only prompt in the study with an example."),
)}


# Chosen examples (CHANGELOG 65). Not part of the registered set above: images picked by hand because they
# show the finer classes clearly. The tomato is the fixed set's own (its earlier outputs had been seen; the label set is
# new); the other three had not been given to any model. Same model; the first image returned is used. Kept apart from
# VARIANTS so that the registered prompts and the fixed-in-advance set stay as frozen.
CHOSEN_VARIANTS: dict[str, Variant] = {v.key: v for v in (
    Variant("organ_lesions", "lesions", "labels",
            (("background", BLACK), ("healthy fruit tissue", RED), ("diseased fruit tissue", (120, 50, 50)),
             ("healthy leaf and stem tissue", GREEN), ("diseased leaf and stem tissue", (110, 110, 30))),
            merge=(0, 0, 1, 0, 1),
            definitions="Diseased tissue is any visibly diseased tissue on the plant (spots, blight, rust pustules, "
                        "mildew, mosaic or necrotic areas). Healthy tissue is any plant tissue without visible "
                        "disease. Everything that is not plant is background.",
            notes="PlantSeg annotates lesions only; diseased fruit + leaf merge to lesion."),
)}
ALL_VARIANTS = {**VARIANTS, **CHOSEN_VARIANTS}
CHOSEN = (("organ_lesions", "tomato_late_blight_google_0221.jpg"),
          ("prmi_root_orders", "Peanut_T032_L104_2017.07.13_105501_EED_DPI120.jpg"),
          ("fungal_zones", "2024-12-28__23_FG_N-100_4_MV.003"),
          ("fungal_zones", "2024-12-30__30_LE_N-100_3_MV.003"))


# What each finer map lets a user measure that the dataset's own labels do not: (name, numerator classes,
# denominator classes), as palette indices. Descriptive: the finer boundaries have no reference.
MEASURES = {"wheat_awns": ("awns as a share of the head", (2,), (1, 2)),
            "prmi_root_orders": ("laterals as a share of root area", (2,), (1, 2)),
            "lesion_tissue": ("lesion as a share of plant area", (1,), (1, 2)),
            "fungal_zones": ("sparse margin as a share of the colony", (3,), (3, 4, 5)),
            "organ_lesions": (("diseased share of fruit", (2,), (1, 2)), ("diseased share of leaves and stems", (4,), (3, 4)))}
SHORT = {"wheat_awns": ("Wheat awns", ("spike", "awns", "stem", "leaf")),
         "prmi_root_orders": ("Root orders", ("main roots", "lateral roots")),
         "lesion_tissue": ("Lesion and healthy tissue", ("lesion", "healthy tissue")),
         "organ_lesions": ("Disease by organ", ("healthy fruit", "diseased fruit", "healthy leaf, stem", "diseased leaf, stem")),
         "fungal_zones": ("Fungal colony zones", ("rim", "bare agar", "sparse margin", "dense body", "plug")),
         "colony_types": ("Two colony types", ("one kind", "other kind")),
         "colony_types_oneshot": ("Two colony types, one example given", ("one kind", "other kind"))}


def _measures(key: str, row: dict) -> list[dict]:
    ms = MEASURES.get(key, ())
    ms = (ms,) if ms and isinstance(ms[0], str) else ms
    out = []
    for nm, num, den in ms:
        d = sum(row[f"share_c{i}"] for i in den)
        out.append({"name": nm, "value": sum(row[f"share_c{i}"] for i in num) / d if d else None})
    return out


def panels(which: str = "fixed") -> list[dict]:
    """The §9.4 outputs behind the paper's figures and the website's page, with the measures the finer labels
    allow. `which`: "fixed" (the set fixed in advance, every output) or "chosen" (the hand-picked examples).
    Paths are None where there is no output."""
    import pandas as pd
    f = C.OUT / "outputs.csv"
    s = C.OUT / "scores" / ("illustrative.csv" if which == "fixed" else "illustrative_chosen.csv")
    if not (f.is_file() and s.is_file()):
        return []
    o = pd.read_csv(f, dtype={"image_id": str}, low_memory=False)
    o = o[(o["model"] == "nb3") & (o["draw"] == 1) & (o["arm"].fillna("base") == "base")]
    sc = pd.read_csv(s, dtype={"image_id": str})
    sc = sc[(sc["model"] == "nb3") & (sc["variant"] != "standard")]
    path = lambda exp, st, i: next((C.ROOT / p for p in o.loc[  # noqa: E731
        (o["experiment"] == exp) & (o["study"] == st) & (o["image_id"] == i), "output_file"].dropna() if p), None)
    rank = {k: n for n, k in enumerate(VARIANTS)} if which == "fixed" else {k: n for n, k in enumerate(CHOSEN)}
    recs = sc.to_dict("records")
    recs.sort(key=lambda r: (rank[r["variant"]], r["image_id"]) if which == "fixed"
              else (rank[(r["variant"], r["image_id"])], ""))
    out = []
    for r in recs:
        key, iid = r["variant"], r["image_id"]
        st = ALL_VARIANTS[key].study
        out.append({"set": which, "variant": key, "study": st, "image_id": iid, "measures": _measures(key, r),
                    "gap": r.get("merge_back_gap"), "type_agreement": r.get("type_agreement"),
                    "n_typed_matches": r.get("n_typed_matches"),
                    "standard": path("illustrative/standard", st, iid) or path("preflight", st, iid),
                    "finer": path(f"illustrative/{key}", st, iid)})
    return out


def prompt(key: str) -> str:
    v = ALL_VARIANTS[key]
    if v.kind == "labels":
        lead = f"Segment the image into these classes, one flat colour each — {_classes(v.palette)}. " \
               f"Everything else is background."
        text = "\n".join(x for x in (lead, v.definitions, COMMON) if x)
    else:
        text = "\n".join((v.lead, COMMON))
    if v.oneshot:
        text += " This applies to the first image only; output one label map for it."
    return text


def all_prompts() -> dict:
    import hashlib
    return {k: {"study": v.study, "text": prompt(k), "sha256": hashlib.sha256(prompt(k).encode()).hexdigest()}
            for k, v in VARIANTS.items()}


# ------------------------------------------------------------------ images
def plant_images(sel: dict, study: str) -> list[str]:
    """Development unit, then the first reserve still unused in the frozen selection."""
    s = sel["studies"][study]
    ids = [r["image_id"] for r in s["dev"]] + [r["image_id"] for r in s["reserves"]]
    return ids[:N_IMAGES]


def demo_mixed_plates(n: int = N_IMAGES + 1) -> list:
    """Eligible mixed-culture demo plates (two named species), drawn with the seed. The last one is the
    one-shot example; the others are the query plates."""
    from .studies.microbe_uav import Colonies
    a = Colonies(root=Colonies.DEMO)
    cands = [c for c in a.candidates() if len(set(c.meta["species"])) == 2]
    ok = []
    for c in sorted(cands, key=lambda c: c.image_id):
        s = a.load(c)
        if a.eligible(s)[0]:
            ok.append((c, s))
    rng = random.Random(SEED_ILLUS)
    rng.shuffle(ok)
    return ok[:n]


def prepare_colony_plates(log=print) -> dict:
    """Prepare query plates and the example (input + its label map) under data/study2/prepared/colonies."""
    from .pool import item_dir, save_prepared
    plates = demo_mixed_plates()
    if len(plates) < N_IMAGES + 1:
        raise RuntimeError("not enough eligible mixed demo plates")
    out = {"queries": [], "example": None}
    for i, (c, s) in enumerate(plates):
        if not (item_dir("colonies", c.image_id) / "item.json").is_file():
            save_prepared("colonies", c, s, extra={"illustrative": True})
        if i < N_IMAGES:
            out["queries"].append(c.image_id)
        else:
            out["example"] = c.image_id
            write_example_map(c.image_id)
    log(f"colony plates: queries {out['queries']}, example {out['example']}")
    return out


def type_colour_of(species: list[str]) -> dict:
    """Example map colours: the alphabetically first named species red, the other blue. Contaminant boxes
    are left out of the example map."""
    sp = sorted(set(species) - {"Contamination"})
    return {sp[0]: RED, sp[1]: BLUE} if len(sp) == 2 else {}


def write_example_map(image_id: str) -> None:
    """The example's label map on its prepared canvas: a filled ellipse inscribed in each box, in its
    species colour, with a 1 px black gap; padding black."""
    from .pool import item_dir, load_prepared
    rec, ref, png = load_prepared("colonies", image_id)
    m = Mapping.from_dict(rec["mapping"])
    canvas = np.zeros((m.canvas_h, m.canvas_w, 3), np.uint8)
    col = type_colour_of(ref.get("species", []))
    sx, sy = (m.box[2] - m.box[0]) / m.ref_w, (m.box[3] - m.box[1]) / m.ref_h
    for (x, y, w, h), sp in zip(ref["boxes"], ref.get("species", [])):
        c = col.get(sp)
        if c is None:
            continue
        cx, cy = m.box[0] + (x + w / 2) * sx, m.box[1] + (y + h / 2) * sy
        ax, ay = max(1, int(round(w * sx / 2)) - 1), max(1, int(round(h * sy / 2)) - 1)
        cv2.ellipse(canvas, (int(round(cx)), int(round(cy))), (ax, ay), 0, 0, 360, c[::-1], -1)
        cv2.ellipse(canvas, (int(round(cx)), int(round(cy))), (ax, ay), 0, 0, 360, (0, 0, 0), 1)
    (item_dir("colonies", image_id) / "example_map.png").write_bytes(encode_png(canvas))


def example_pngs(example_id: str) -> tuple[bytes, bytes]:
    from .pool import item_dir, load_prepared
    _, _, png = load_prepared("colonies", example_id)
    return png, (item_dir("colonies", example_id) / "example_map.png").read_bytes()


# ------------------------------------------------------------------ models
def choose_models(exp1_rows: list[dict]) -> list[str]:
    """NB3 plus the two non-Google T1 models with the highest stage-1 headline index (equal-weight mean of
    study means of the primary score, first draws, invalid = 0)."""
    from .models import BY_TAG, T1
    by: dict = {}
    for r in exp1_rows:
        if int(r.get("draw", 1)) != 1:
            continue
        prim = C.STUDY[r["study"]].primary
        v = r.get(prim)
        if v in (None, ""):
            continue
        by.setdefault(r["model"], {}).setdefault(r["study"], []).append(float(v))
    idx = {m: float(np.mean([np.mean(v) for v in d.values()])) for m, d in by.items()}
    others = sorted((t for t in T1 if BY_TAG[t].lab != "Google" and t in idx), key=lambda t: (-idx[t], t))
    return ["nb3"] + others[:N_MODELS_EXTRA]


# ------------------------------------------------------------------ jobs
def jobs(sel: dict, models: list[str], colony: dict) -> list[dict]:
    """One job per variant x image x model, plus the standard prompt on the same images where it was not
    already run (the development unit is run with every model in the pre-flight)."""
    out = []
    for k, v in VARIANTS.items():
        ids = colony["queries"] if v.kind == "colony_types" else plant_images(sel, v.study)
        for iid in ids:
            for t in models:
                out.append({"variant": k, "study": v.study, "image_id": iid, "model": t})
    std = set()
    for k, v in VARIANTS.items():
        ids = colony["queries"] if v.kind == "colony_types" else plant_images(sel, v.study)
        for iid in ids:
            for t in models:
                std.add((v.study, iid, t))
    out += [{"variant": "standard", "study": s, "image_id": i, "model": t} for s, i, t in sorted(std)]
    return out


def chosen_jobs(models: list[str]) -> list[dict]:
    """The hand-picked examples: the finer prompt and the standard prompt on each image."""
    out = []
    for k, iid in CHOSEN:
        for t in models:
            out += [{"variant": v, "study": ALL_VARIANTS[k].study, "image_id": iid, "model": t} for v in (k, "standard")]
    return out


def _standard_prompt(study: str) -> str:
    from .prompts import build
    return build(study)[0]


def call(job: dict, client, colony: dict):
    from .pool import load_prepared
    rec, ref, png = load_prepared(job["study"], job["image_id"])
    v = ALL_VARIANTS.get(job["variant"])
    text = _standard_prompt(job["study"]) if v is None else prompt(job["variant"])
    extra = example_pngs(colony["example"]) if (v is not None and v.oneshot) else ()
    return client.call(job["model"], text, png, rec["mapping"]["aspect"], 1,
                       label=f"illustrative/{job['variant']}/{job['study']}/{job['image_id']}", extra_pngs=extra), rec, ref, png


# ------------------------------------------------------------------ scoring
def score_labels(v: Variant, data: bytes, m: Mapping, ref: dict) -> dict:
    """Decode with the refined palette, report refined area shares, merge back and score as the base study."""
    r = read_output(data, m)
    pal = np.array([c[::-1] for _, c in v.palette], np.int32)
    cls, dist = nearest_palette(r.content, pal)
    row = {"palette_fit_rgb60": float((dist < C.PALETTE_QC_RGB).mean())}
    for i, (name, _) in enumerate(v.palette):
        row[f"share_c{i}"] = float((cls == i).mean() * 100)
    lut = np.array(v.merge, np.uint8)
    merged = labels_to_ref(lut[cls], m)
    sd = C.STUDY[v.study]
    row.update({f"merged_{k}": x for k, x in score(v.study, sd.task, {"labels": merged}, ref, m).items()
                if isinstance(x, (int, float)) or x is None})
    if v.key == "organ_lesions":         # the reference of the chosen tomato marks the diseased fruit only
        fruit = labels_to_ref(np.array((0, 0, 1, 0, 0), np.uint8)[cls], m)
        row["fruit_only_iou"] = score(v.study, sd.task, {"labels": fruit}, ref, m)["iou"]
    return row


def score_colony_types(data: bytes, m: Mapping, ref: dict) -> dict:
    """Components per type colour (4-connectivity, the benchmark's minimum area), merged detection F1,
    and type agreement on matched colonies under the better of the two colour-to-species assignments."""
    from .scoring import match_colonies
    r = read_output(data, m)
    pal = np.array([c[::-1] for c in (BLACK, RED, BLUE)], np.int32)
    cls, _ = nearest_palette(r.content, pal)
    min_area = max(1, int(round(C.COLONY_MIN_AREA_OUT_PX * r.grid_scale ** 2)))
    xs, ys, boxes, kinds = [], [], [], []
    for k in (1, 2):
        n, lbl, st, cen = cv2.connectedComponentsWithStats((cls == k).astype(np.uint8), connectivity=4)
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < min_area:
                continue
            xs.append(cen[i, 0]); ys.append(cen[i, 1]); kinds.append(k)
            boxes.append([st[i, 0] / r.per_ref[0], st[i, 1] / r.per_ref[1], st[i, 2] / r.per_ref[0], st[i, 3] / r.per_ref[1]])
    px, py = points_to_ref(np.array(xs), np.array(ys), r)
    pb = np.array(boxes, float).reshape(-1, 4)
    row = {f"merged_{k}": v for k, v in colony_scores(px, py, pb, ref["boxes"]).items()}
    species = list(ref.get("species", []))
    named = sorted(set(species) - {"Contamination"})
    match = match_colonies(px, py, ref["boxes"])
    pairs = [(kinds[i], species[j]) for i, j in enumerate(match) if j >= 0 and species[j] in named]
    row["n_typed_matches"] = len(pairs)
    row["n_red"], row["n_blue"] = kinds.count(1), kinds.count(2)
    if len(named) == 2 and pairs:
        a = sum((k == 1) == (s == named[0]) for k, s in pairs) / len(pairs)
        row["type_agreement"] = max(a, 1 - a)
    else:
        row["type_agreement"] = None
    return row


def score_all(client, models: list[str], colony: dict, sel: dict, todo: list | None = None) -> list[dict]:
    """Score every illustrative job (or `todo`) from the call cache (no new calls) and add the merge-back gap."""
    from .evaluate import evaluate
    from .pool import item_dir
    from .providers import Client
    cached = Client(client.keys, client.ledger, client.out_root, client.drops, dry=True)
    rows = []
    for j in (jobs(sel, models, colony) if todo is None else todo):
        res, rec, ref, png = call(j, cached, colony)
        if not res.record.get("ok") and res.record.get("error") == "dry run":
            continue
        m = Mapping.from_dict(rec["mapping"])
        row = dict(j)
        if res.data is None:
            row["valid"] = False
        elif j["variant"] == "standard":
            base = json.loads((item_dir(j["study"], j["image_id"]) / "item.json").read_text())
            row.update(evaluate(j["study"], res.data, m, ref, png, tuple(base["native_hw"])))
        elif ALL_VARIANTS[j["variant"]].kind == "colony_types":
            row.update(score_colony_types(res.data, m, ref))
        else:
            row.update(score_labels(ALL_VARIANTS[j["variant"]], res.data, m, ref))
        rows.append(row)
    std = {(r["study"], r["image_id"], r["model"]): r for r in rows if r["variant"] == "standard"}
    for r in rows:
        if r["variant"] == "standard":
            continue
        prim = C.STUDY[r["study"]].primary
        s = std.get((r["study"], r["image_id"], r["model"]), {})
        if s.get(prim) is not None and r.get(f"merged_{prim}") is not None:
            r["merge_back_gap"] = float(r[f"merged_{prim}"]) - float(s[prim])
    return rows
