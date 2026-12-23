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


# Study texts that replaced a registered one after the freeze (CHANGELOG 72-73): (version, text). The registered
# anatomy text above never said that the reference colours only cell interiors and leaves the walls as background.
# The pilot (pre-flight, cross-provider check) ran with the registered text and keeps it.
REVISED = {
    "anatomy": (2, "\n".join((
        "This is a stained cross-section of a cereal root, showing individual cells and their walls. Label at"
        " the level of cells: fill only the inside (lumen) of each cell with the colour of its tissue, and "
        "leave every cell wall and every gap between cells black, so that neighbouring cells stay separate. "
        "The bright lines in the photo are cell walls and must be black in the map, at their full thickness: "
        "where walls are thick and bright, the coloured cell interiors are small dots with wide black between"
        " them.",
        "Some images are close-ups in which the outer edge of the root is not visible. Then the large bright "
        "ring is the edge of the stele, not the epidermis: everything inside it belongs to the stele, the "
        "cells outside it are cortex, and epidermis and sclerenchyma are not used unless they are really in "
        "view.",
        "Tissues, from the outside in:",
        "- epidermis: only the single outermost row of cells.",
        "- sclerenchyma: the few layers of small, thick-walled cells directly under the epidermis. This band "
        "is often the brightest part of the outer root. It is not epidermis.",
        "- cortex: all the larger, thin-walled cells between the sclerenchyma and the endodermis. Large, "
        "round, intact cells are cortex, however dark they look.",
        "- aerenchyma: only large, irregular holes in the cortex where several neighbouring cells have broken"
        " down. Many sections have none; if there are none, do not use this colour.",
        "- endodermis: the thin, dark layer lying directly against the outside of the bright stele edge, "
        "between that edge and the cortex. Paint it as one solid, unbroken line, one narrow cell wide, "
        "covering its walls too. It is the only tissue painted as a solid line.",
        "- metaxylem: only the largest round openings in the stele, arranged in one ring.",
        "- vascular bundle: the small, separate groups of openings in a ring between the metaxylem and the "
        "endodermis, much smaller than the metaxylem. Paint them as small separate spots, never as a "
        "continuous band.",
        "- stele tissue: every other cell inside the endodermis, both in the centre and in the bright, thick-"
        "walled tissue around and between the metaxylem vessels.",
        "Outside the section is background.",
    ))),
}


def _rgb(c) -> str:
    return f"RGB {c[0]}, {c[1]}, {c[2]}"


def build(study: str, registered: bool = False) -> tuple[str, str, int]:
    """Prompt text for a study; returns (text, sha256, version). registered=True gives the text frozen before the
    benchmark, where a study's text was revised later."""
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
    version = VERSION[t]
    if study in REVISED and not registered:
        version, text = REVISED[study]
        lines.append(text)
    elif study in DEFINITIONS:
        lines.append(DEFINITIONS[study])
    lines.append(COMMON)
    text = "\n".join(lines)
    return text, hashlib.sha256(text.encode()).hexdigest(), version


def all_prompts() -> dict[str, dict]:
    from . import config as C
    out = {}
    for s in C.STUDIES:
        text, h, v = build(s.key)
        out[s.key] = {"task": s.task, "version": v, "sha256": h, "text": text}
    return out
