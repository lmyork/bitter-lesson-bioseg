#!/usr/bin/env python3
"""Ask Nano Banana 3 for a transparent background, which forces a lossless PNG, on OpenRouter and fal.

Each zero-shot prompt is changed only where it names the background: the Pure Black background
class becomes "fully transparent", with one added rule stating which pixels are background. The
returned RGBA image is cut at alpha 128 (background painted black), then decoded and scored by the unchanged published
code, so results compare directly with the published JPEG runs. Outputs: output/transparent_bg/.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_s = importlib.util.spec_from_file_location("cm", ROOT / "scripts" / "15_compare_models.py")
cm = importlib.util.module_from_spec(_s)
_s.loader.exec_module(cm)

from bitter_lesson.datasets.base import load_manifest  # noqa: E402
from bitter_lesson.openrouter_client import OpenRouterImageClient  # noqa: E402
from bitter_lesson.registry import load_registry  # noqa: E402

OUT = ROOT / "output" / "transparent_bg"
T = "Fully TRANSPARENT (alpha 0, no colour at all)"
# (old text, new text) per dataset; every replacement must apply exactly once.
EDITS = {
    "populus_veins": [("- Pure Black (#000000): the white flatbed scanner background", f"- {T}: the white flatbed scanner background")],
    "wheat_gwfss": [("- Pure Black (#000000): soil,", f"- {T}: soil,")],
    "arabidopsis_aled": [("neighboring pots) Pure Black (#000000).", f"neighboring pots) {T}.")],
    "plant_cells": [("out-of-tissue holes Pure Black (#000000);", f"out-of-tissue holes {T};")],
    "plantseg_disease": [("- Pure Black (#000000): all healthy", f"- {T}: all healthy")],
    "root_anatomy": [("- Pure Black (#000000): slide background", f"- {T}: slide background")],
    "roots_prmi": [("- Pure Black (#000000): soil particles", f"- {T}: soil particles")],
}
BG_WORDS = {
    "populus_veins": "the scanner background outside the leaf",
    "wheat_gwfss": "soil, deep shadow, weeds and residue",
    "arabidopsis_aled": "everything that is not the central rosette",
    "plant_cells": "empty slide margins and out-of-tissue holes",
    "plantseg_disease": "everything that is not a diseased lesion, including healthy plant tissue",
    "root_anatomy": "the slide outside the root",
    "roots_prmi": "everything that is not a living root",
}
HARD = False
SEPARATORS = {"arabidopsis_aled": "leaves", "plant_cells": "cells"}


def transparent_prompt(did: str, prompt: str) -> str:
    for old, new in EDITS[did]:
        assert prompt.count(old) == 1, (did, old)
        prompt = prompt.replace(old, new)
    rule = (f"\n- Output a PNG with an alpha channel. Background ({BG_WORDS[did]}) must be fully transparent (alpha 0); "
            "every other pixel must be fully opaque (alpha 255) in its exact flat colour. Never paint background black or white.")
    if HARD:
        rule += (" Use hard binary edges with NO anti-aliasing anywhere: every pixel's alpha must be exactly 0 or exactly 255 "
                 "(never semi-transparent), and every opaque pixel must be exactly one palette colour, never a blend of two.")
    if did in SEPARATORS:
        rule += f" The Pure Black boundary lines between {SEPARATORS[did]} stay opaque black; they are not background."
    return prompt + rule


class TransparentClient:
    """Wraps a client: requests a transparent background, returns the RGBA output composited on black."""

    def __init__(self, inner, route: str):
        self.inner, self.route = inner, route

    def generate_segmentation_image(self, content_parts, cache_path: Path, **kw):
        cache_path = cache_path.with_suffix(".png")
        _, telem = self.inner.generate_segmentation_image(content_parts, cache_path=cache_path, **kw)
        rgba = cv2.imread(str(cache_path), cv2.IMREAD_UNCHANGED)
        if rgba.ndim == 3 and rgba.shape[2] == 4:
            al = rgba[..., 3]
            # alpha cut at 128: below is background (painted black for the unchanged decoders), above keeps its colour
            bgr = np.where((al >= 128)[..., None], rgba[..., :3], 0).astype(np.uint8)
            telem["alpha"] = {"has_alpha": True, "pct_transparent": round(float((al == 0).mean() * 100), 2),
                              "pct_opaque": round(float((al == 255).mean() * 100), 2)}
        else:
            bgr = rgba if rgba.ndim == 3 else cv2.cvtColor(rgba, cv2.COLOR_GRAY2BGR)
            telem["alpha"] = {"has_alpha": False}
        with open(cache_path, "rb") as f:
            head = f.read(8)
        telem["file_format"] = "png" if head.startswith(b"\x89PNG") else ("jpeg" if head[:2] == b"\xff\xd8" else "other")
        return bgr, telem


class OpenRouterTransparent(OpenRouterImageClient):
    def request_json(self, method, path, payload=None, timeout=60):
        if payload and "image_config" in payload:
            payload["image_config"]["background"] = "transparent"
        return super().request_json(method, path, payload=payload, timeout=timeout)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--env-file", type=Path, default=None)
    ap.add_argument("--routes", default="openrouter,fal")
    ap.add_argument("--dataset", default="all")
    ap.add_argument("--hard-edges", action="store_true", help="Add the no-semi-transparency / no-anti-aliasing rule")
    args = ap.parse_args()
    global HARD
    HARD = args.hard_edges
    keys = cm.load_keys(args.env_file)
    reg = load_registry()
    cm.OUT = OUT
    cm.FAL_MODELS["nb3fal_t"] = "google/nano-banana-3/edit"
    base_args = cm.FalImageClient._args

    def fal_args(self, prompt, uris, ar, size):
        a = base_args(self, prompt, uris, ar, size) if self.tag != "nb3fal_t" else {
            "prompt": prompt, "image_urls": uris, "resolution": size.upper(), "aspect_ratio": ar,
            "output_format": "png", "num_images": 1, "background": "transparent"}
        return a
    cm.FalImageClient._args = fal_args

    clients = {
        "openrouter": TransparentClient(OpenRouterTransparent(api_key=keys["OPENROUTER_API_KEY"]), "openrouter"),
        "fal": TransparentClient(cm.FalImageClient(keys["FAL_KEY"], "nb3fal_t"), "fal"),
    }
    targets = list(cm.CASES) if args.dataset == "all" else args.dataset.split(",")
    res_p = OUT / ("results_hard.json" if HARD else "results.json")
    results = json.loads(res_p.read_text()) if res_p.is_file() else {}
    for did in targets:
        stem, prim = cm.CASES[did]
        spec = reg.by_id[did]
        tspec = dataclasses.replace(spec, prompts={**spec.prompts, "zero_shot": transparent_prompt(did, spec.prompts["zero_shot"])})
        rec = {r["stem"]: r for r in load_manifest(ROOT / "data" / "prepared" / did)["records"]}[stem]
        entry = results.setdefault(did, {"stem": stem, "primary": prim})
        for route in args.routes.split(","):
            try:
                met, tel = cm.run_case(did, tspec, rec, clients[route], keys["FAL_KEY"], f"nb3_{route}" + ("_hard" if HARD else ""))
                entry[route] = {"metrics": met, "cost_usd": tel.get("cost_usd"), "alpha": tel.get("alpha"),
                                "file_format": tel.get("file_format"), "mime_type": tel.get("mime_type")}
                print(f"{did:18s} {route:10s} {prim}={met.get(prim):.3f} format={tel.get('file_format')} alpha={tel.get('alpha')}", flush=True)
            except Exception as e:
                entry[route] = {"error": f"{type(e).__name__}: {e}"[:500]}
                print(f"{did:18s} {route:10s} ERROR {entry[route]['error']}", flush=True)
            OUT.mkdir(parents=True, exist_ok=True)
            res_p.write_text(json.dumps(results, indent=1, default=float))


if __name__ == "__main__":
    main()
