"""Model manifest (design §4). Request bodies are built here and nowhere else, so the settings sent are
exactly the registered ones. Settings a model rejects are dropped for that model only and logged."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Model:
    tag: str
    lab: str
    name: str
    gen: str                 # "T1" current, "T0" earliest available, "R" open-weight reference, "X" cross-provider
    provider: str            # "fal" | "openrouter"
    endpoint: str            # fal model path or OpenRouter model id
    price: float             # USD per call (pilot mean; the ledger uses the provider's reported cost when given)
    seed: bool               # draw-specific seeds sent
    style: str               # request-body family (see body())
    release: str = ""
    drop: frozenset = field(default_factory=frozenset)   # settings known to be rejected
    notes: str = ""
    weights: str = ""        # Hugging Face repo of the open weights, if any (design §7.5)


MODELS: tuple[Model, ...] = (
    # ---------------- T1 (current generation, 10 labs)
    Model("nb3", "Google", "Nano Banana 3", "T1", "fal", "google/nano-banana-3/edit", 0.064, False, "fal_nb",
          release="2026"),
    Model("gpt26s", "OpenAI", "GPT Image 2.6 Sunburst", "T1", "openrouter", "openai/gpt-image-2.6-sunburst", 0.062, False,
          "or", release="2026", drop=frozenset({"resolution"}),
          notes="route rule §4.3: same PNG/quality/no-seed on both routes, tie goes to OpenRouter"),
    Model("seedream55", "ByteDance", "Seedream 5.5", "T1", "fal", "bytedance/seedream/v5.5/edit", 0.03, True,
          "fal_size", release="2026"),
    Model("flux31", "Black Forest Labs", "FLUX 3.1", "T1", "fal", "blackforestlabs/flux-3.1/edit-image", 0.03, True,
          "fal_flux", release="2026", notes="seed sent; dropped if rejected in pre-flight"),
    Model("qwen3", "Alibaba", "Qwen Image 3", "T1", "fal", "alibaba/qwen-image-3/edit", 0.03, True, "fal_qwen",
          release="2026"),
    Model("mai27", "Microsoft", "MAI Image 2.7", "T1", "openrouter", "microsoft/mai-image-2.7", 0.041, True, "or",
          release="2026"),
    Model("grok2", "xAI", "Grok Imagine Image 2.0", "T1", "openrouter", "x-ai/grok-imagine-image-2.0", 0.071, True, "or",
          release="2026", drop=frozenset({"quality"}), notes="returns JPEG despite the PNG request"),
    Model("muse2", "Meta", "Muse Image 2", "T1", "openrouter", "meta/muse-image-2", 0.010, True, "or", release="2026"),
    Model("minimax3", "MiniMax", "MiniMax H3", "T1", "openrouter", "minimax/minimax-h3-image", 0.028, True, "or",
          release="2026"),
    Model("hy35", "Tencent", "HY-Image 3.5 (preview)", "T1", "openrouter", "tencent/hy-image-v3.5-preview", 0.024, True,
          "or", release="2026", notes="preview: version string logged on every call"),
    # ---------------- T0 (earliest available per lab)
    Model("nb1", "Google", "Nano Banana 1", "T0", "fal", "fal-ai/nano-banana/edit", 0.039, False, "fal_nb1",
          release="2025-08"),
    Model("gpt2", "OpenAI", "GPT Image 2", "T0", "openrouter", "openai/gpt-image-2", 0.19, False, "or",
          release="2026-04", drop=frozenset({"resolution"}),
          notes="earlier OpenAI image models are shut down; route rule §4.3: tie goes to OpenRouter"),
    Model("seedream4", "ByteDance", "Seedream 4", "T0", "fal", "fal-ai/bytedance/seedream/v4/edit", 0.03, True,
          "fal_seedream4", release="2025-09", notes="JPEG only; prompt expansion cannot be disabled"),
    Model("kontext", "Black Forest Labs", "FLUX.1 Kontext Pro", "T0", "fal", "fal-ai/flux-pro/kontext", 0.04, True,
          "fal_kontext", release="2025-05"),
    Model("qwen1", "Alibaba", "Qwen-Image-Edit", "T0", "fal", "fal-ai/qwen-image-edit", 0.03, True, "fal_qwen1",
          release="2025-08", weights="Qwen/Qwen-Image-Edit"),
    # ---------------- open-weight references (design §7.5): hosted now, weights archived so they stay re-runnable
    Model("klein", "Black Forest Labs", "FLUX 3 Image Klein", "R", "fal", "blackforestlabs/flux-3/klein/edit-image",
          0.009, True, "fal_qwen", release="2026-10", weights="black-forest-labs/flux-3-image-klein",
          notes="5.6B; open weights, BFL non-commercial licence"),
    Model("kontext_dev", "Black Forest Labs", "FLUX.1 Kontext [dev]", "R", "fal", "fal-ai/flux-kontext/dev", 0.025,
          True, "fal_kontext_dev", release="2025-06", weights="black-forest-labs/FLUX.1-Kontext-dev",
          notes="12B; open sibling of the T0 Kontext Pro, which stays the T0 model"),
    # ---------------- route twins (§4.3): the same model on the other provider, for the route and cross-provider
    # checks. ROUTE_TWIN maps each benchmark tag to its twin; the pre-flight swaps them if the chosen route fails.
    Model("nb3_or", "Google", "Nano Banana 3 via OpenRouter", "X", "openrouter", "google/gemini-nano-banana-3", 0.064,
          False, "or", drop=frozenset({"output_format", "quality"}),
          notes="no output_format on OpenRouter; returned JPEG in pilots"),
    Model("gpt26s_fal", "OpenAI", "GPT Image 2.6 Sunburst via fal", "X", "fal", "openai/gpt-image-2.6/sunburst/edit",
          0.062, False, "fal_gpt"),
    Model("seedream55_or", "ByteDance", "Seedream 5.5 via OpenRouter", "X", "openrouter", "bytedance-seed/seedream-5-5",
          0.03, False, "or", drop=frozenset({"quality"}), notes="no seed on OpenRouter"),
    Model("flux31_or", "Black Forest Labs", "FLUX 3.1 via OpenRouter", "X", "openrouter",
          "black-forest-labs/flux-3-1-image", 0.03, False, "or", drop=frozenset({"background"}),
          notes="no seed and no prompt-expansion switch on OpenRouter"),
    Model("qwen3_or", "Alibaba", "Qwen Image 3 via OpenRouter", "X", "openrouter", "qwen/qwen-image-3", 0.03, True, "or",
          drop=frozenset({"quality", "background", "output_format"}), notes="no output_format on OpenRouter"),
    Model("nb1_or", "Google", "Nano Banana 1 via OpenRouter", "X", "openrouter", "google/gemini-2.5-flash-image", 0.039,
          False, "or", drop=frozenset({"quality", "background", "output_format", "resolution"}),
          notes="no output_format on OpenRouter"),
    Model("gpt2_fal", "OpenAI", "GPT Image 2 via fal", "X", "fal", "openai/gpt-image-2/edit", 0.19, False, "fal_gpt"),
    Model("klein_or", "Black Forest Labs", "FLUX 3 Image Klein via OpenRouter", "X", "openrouter",
          "black-forest-labs/flux-3-image-klein", 0.009, True, "or", drop=frozenset({"quality", "background"}),
          notes="no prompt-expansion switch on OpenRouter"),
)
BY_TAG = {m.tag: m for m in MODELS}
ORIGINAL = dict(BY_TAG)  # as registered, before pilot files: pre-flight and route-check calls are keyed on these
T1 = [m.tag for m in MODELS if m.gen == "T1"]
T0 = [m.tag for m in MODELS if m.gen == "T0"]
REFS = [m.tag for m in MODELS if m.gen == "R"]
T1_NO_GROK = [t for t in T1 if t != "grok2"]
PAIRS_T0_T1 = {"Google": ("nb1", "nb3"), "OpenAI": ("gpt2", "gpt26s"), "ByteDance": ("seedream4", "seedream55"),
               "Black Forest Labs": ("kontext", "flux31"), "Alibaba": ("qwen1", "qwen3")}
ANCHOR = "nb3"
ROUTE_TWIN = {"nb3": "nb3_or", "gpt26s": "gpt26s_fal", "seedream55": "seedream55_or", "flux31": "flux31_or",
              "qwen3": "qwen3_or", "nb1": "nb1_or", "gpt2": "gpt2_fal", "klein": "klein_or"}


def _apply_pilot_files() -> None:
    """Registered pilot results (calibration.py): a route swap keeps the benchmark tag, name and generation and
    takes the twin's provider, endpoint, request style and seed setting; pilot means replace list prices."""
    import json
    from dataclasses import replace
    from . import config as C
    pre = C.ROOT / "prereg"
    prices = json.loads((pre / "pilot_prices.json").read_text()) if (pre / "pilot_prices.json").is_file() else {}
    swapped = {}
    routes = pre / "routes.json"
    if routes.is_file():
        swapped = {tag: r["chosen"] for tag, r in json.loads(routes.read_text()).items() if r.get("swap")}
    for tag in list(BY_TAG):
        src = swapped.get(tag, tag)  # the route actually used: its own pilot mean prices the benchmark calls
        p = prices.get(src, {})
        if p.get("n", 0) >= 3:
            BY_TAG[tag] = replace(BY_TAG[tag], price=float(p["mean"]))
    for tag, chosen in swapped.items():
        if tag in BY_TAG:
            t = ORIGINAL[chosen]
            BY_TAG[tag] = replace(BY_TAG[tag], provider=t.provider, endpoint=t.endpoint, style=t.style,
                                  seed=t.seed, drop=t.drop, price=BY_TAG[chosen].price,
                                  notes=(BY_TAG[tag].notes + "; route swapped at pre-flight").lstrip("; "))


FULL_CHECK_TWINS = ("nb3_or", "gpt26s_fal")  # cross-provider check on all 11 development units; others on 3


def route_rank(caps: dict) -> tuple:
    """Route rule (§4.3), applied to what each route can be asked for: PNG output, prompt rewriting off (where
    the model rewrites), a settable seed; a tie goes to OpenRouter. Larger tuples are preferred."""
    return (bool(caps.get("png")), bool(caps.get("no_rewrite", True)), bool(caps.get("seed")),
            caps.get("provider") == "openrouter")


def wh_for(aspect: str, tier: str = "1K") -> dict:
    aw, ah = (int(x) for x in aspect.split(":"))
    area = (2048 * 2048) if tier.upper() == "2K" else (1024 * 1024)
    w = (area * aw / ah) ** 0.5
    return {"width": int(round(w / 16) * 16), "height": int(round(w * ah / aw / 16) * 16)}


def body(m: Model, prompt: str, image_uri: str, aspect: str, seed: int | None, extra_uris: tuple = ()) -> dict:
    """The exact request body for one call (image passed as a PNG data URI). extra_uris (one-shot examples,
    design §9.4 only) follow the image to label; single-image endpoints cannot take them."""
    s = m.style
    if extra_uris and s in ("fal_kontext", "fal_kontext_dev", "fal_qwen1"):
        raise ValueError(f"{m.tag} takes a single input image")
    if s == "or":
        b = {"model": m.endpoint, "prompt": prompt,
             "input_references": [{"type": "image_url", "image_url": {"url": u}} for u in (image_uri, *extra_uris)],
             "aspect_ratio": aspect, "resolution": "1K", "output_format": "png", "background": "opaque",
             "quality": "high", "n": 1, "response_format": "b64_json"}
    elif s in ("fal_kontext", "fal_kontext_dev", "fal_qwen1"):
        b = {"prompt": prompt, "image_url": image_uri}
    else:
        b = {"prompt": prompt, "image_urls": [image_uri, *extra_uris]}
    if s == "fal_nb":
        b.update(resolution="1K", aspect_ratio=aspect, output_format="png", num_images=1)
    elif s == "fal_nb1":
        b.update(aspect_ratio=aspect, output_format="png", num_images=1)
    elif s == "fal_gpt":
        b.update(image_size=wh_for(aspect), quality="high", output_format="png", num_images=1)
    elif s == "fal_size":
        b.update(image_size=wh_for(aspect), output_format="png", num_images=1)
    elif s == "fal_flux":
        b.update(aspect_ratio=aspect, resolution="1k", output_format="png", enable_prompt_expansion=False)
    elif s == "fal_qwen":
        b.update(image_size=wh_for(aspect), output_format="png", num_images=1, enable_prompt_expansion=False)
    elif s == "fal_seedream4":
        b.update(image_size=wh_for(aspect), num_images=1)
    elif s == "fal_kontext":
        b.update(aspect_ratio=aspect, output_format="png", num_images=1, enhance_prompt=False)
    elif s == "fal_kontext_dev":  # every frozen aspect is one of its resolution modes; steps and guidance left default
        b.update(resolution_mode=aspect, output_format="png", num_images=1)
    elif s == "fal_qwen1":
        b.update(image_size=wh_for(aspect), output_format="png", num_images=1)
    if m.seed and seed is not None:
        b["seed"] = int(seed)
    for k in m.drop:
        b.pop(k, None)
    return b


_apply_pilot_files()


# Release months of the current models (public announcements, checked 2026-12-21 and 2026-12-22; CHANGELOG 67, 74).
# MAI Image 2.7 and HY-Image 3.5 are dated by their public preview. Other models carry their month in `Model.release`.
RELEASED = {"nb3": "2026-12", "gpt26s": "2026-11", "seedream55": "2026-11", "flux31": "2026-12", "qwen3": "2026-07",
            "grok2": "2026-08", "hy35": "2026-09", "mai27": "2026-10", "minimax3": "2026-11", "muse2": "2026-12"}


def release_month(tag: str) -> str | None:
    """YYYY-MM of a model's release, or None where only the year is known."""
    r = RELEASED.get(tag) or BY_TAG[tag].release
    return r if r and len(r) == 7 else None
