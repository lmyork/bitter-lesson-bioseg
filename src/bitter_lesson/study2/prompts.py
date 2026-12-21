"""Prompt templates (design §6.1): one per task type, written from the annotation rules, with no
model-specific wording. Study-specific text is limited to class names, colours and, where it matters,
the dataset's own definition of the target. One technical revision per template is allowed (§6.1);
revisions are added as new versions below and logged, never edited in place."""

from __future__ import annotations

import hashlib

from .studies import get

VERSION = {"binary": 1, "semantic": 1, "instance": 1, "thin": 1, "colony": 1}

COMMON = (
    "Output a label map of the input image, not a photo. Keep the exact framing and geometry of the input: "
    "same size and aspect ratio, no cropping, zooming, shifting, rotating or added content. "
    "Every pixel must be pure black or one of the flat, solid colours described above; no shading, texture, gradients, outlines, "
    "anti-aliasing, text or legend. Paint the background opaque pure black (RGB 0, 0, 0). "
    "Any uniform grey border around the picture is padding, not image: paint it black."
)

DEFINITIONS = {
    "wheat": "Wheat head means the spike including awns; stem means the culm and peduncle; leaf means leaf blades "
             "and sheaths. Everything else (soil, sky, background, other objects) is background.",
    "lesions": "A disease lesion is any visibly diseased tissue on the plant (spots, blight, rust pustules, mildew, "
               "mosaic or necrotic areas). Healthy tissue and the background are both background.",
    "anatomy": "This is a stained cross-section of a cereal root. Label each tissue: epidermis (outer cell layer), "
               "cortex, aerenchyma (air spaces in the cortex), endodermis (ring around the stele), stele tissue, "
               "metaxylem vessels (large xylem vessels), vascular bundles and sclerenchyma. Outside the section is background.",
    "prmi": "This is a minirhizotron image taken through a clear tube in soil. Label every visible root; soil, "
            "the tube surface and anything else are background.",
    "veins": "This is a chemically cleared leaf. Label every vein, from the midrib to the finest visible veinlets, "
             "as thin lines that follow the veins exactly; leaf tissue between veins is background.",
    "scs": "This is an overhead drone image of a soybean field plot. Canopy means all green soybean plant tissue "
           "(leaves and stems) seen from above; soil, residue and shadows on soil are background.",
    "fungal": "This is a petri plate imaged by transmitted light. The fungal colony is the whole area covered by the "
              "fungus, including thin margins; agar, the plate rim and anything outside the colony are background.",
}


def _rgb(c) -> str:
    return f"RGB {c[0]}, {c[1]}, {c[2]}"


def build(study: str) -> tuple[str, str, int]:
    """Prompt text for a study; returns (text, sha256, template version)."""
    a = get(study) if study != "colonies" else get(study, allow_demo=True)
    t = a.task
    lines = []
    if t in ("binary", "thin"):
        name, col = a.palette[1]
        lines.append(f"Segment the image into two classes. Paint every {name} pixel pure {_rgb(col)}; everything else "
                     f"is background.")
    elif t == "semantic":
        cls = "; ".join(f"{n}: {_rgb(c)}" for n, c in a.palette[1:])
        lines.append(f"Segment the image into these classes, one flat colour each — {cls}. Everything else is background.")
    elif t == "instance":
        thing = {"rosettes": "leaf of the plant", "cells": "epidermal cell (pavement cells and stomata alike)"}[study]
        lines.append(f"Paint each individual {thing} as a separate region in its own bright, saturated, flat colour, "
                     f"different from every touching region. Leave a thin black gap where two regions touch. "
                     f"Do not merge or split them. Everything else is background.")
    elif t == "colony":
        name, col = a.palette[1]
        lines.append(f"This is a photo of an agar plate. Paint every individual microbial colony as a separate filled "
                     f"blob in pure {_rgb(col)}, matching its position and size. Keep touching colonies apart with a "
                     f"thin black gap. Colonies of every kind are painted the same colour. The plate, agar, rim, labels "
                     f"and everything else are background.")
    if study in DEFINITIONS:
        lines.append(DEFINITIONS[study])
    lines.append(COMMON)
    text = "\n".join(lines)
    return text, hashlib.sha256(text.encode()).hexdigest(), VERSION[t]


def all_prompts() -> dict[str, dict]:
    from . import config as C
    out = {}
    for s in C.STUDIES:
        text, h, v = build(s.key)
        out[s.key] = {"task": s.task, "version": v, "sha256": h, "text": text}
    return out
