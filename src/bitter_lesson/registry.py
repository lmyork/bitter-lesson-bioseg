"""XML dataset registry parser and validation for bitter-lesson-plant-seg."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ClassSpec:
    id: int
    name: str
    hex_color: str
    rgb: tuple[int, int, int]
    bgr: tuple[int, int, int]


@dataclass(frozen=True)
class BaselineSpec:
    id: str
    label: str
    metrics: dict[str, Any]


@dataclass(frozen=True)
class DatasetSpec:
    id: str
    order: int
    title: str
    short_name: str
    biological_scale: str
    task_type: str
    n_test: int
    n_exemplars: int
    citation: dict[str, str]
    source_type: str
    source_urls: dict[str, str]
    source_meta: dict[str, str]
    sampling: dict[str, str]
    aspect_ratio: str
    image_size: str
    tiled_aspect_ratio: str | None
    tiled_image_size: str | None
    palette: list[ClassSpec]
    published_baselines: list[BaselineSpec]
    prompts: dict[str, str]


@dataclass(frozen=True)
class BenchmarkRegistry:
    name: str
    default_model: str
    description: str
    xml_path: Path
    datasets: list[DatasetSpec]
    by_id: dict[str, DatasetSpec] = field(default_factory=dict)


def resolve_repo_root(start: Path | None = None) -> Path:
    """Locate repository root containing datasets.xml without hardcoded paths."""
    cur = (start or Path(__file__)).resolve()
    if cur.is_file():
        cur = cur.parent
    for cand in (cur, *cur.parents):
        if (cand / "datasets.xml").is_file() and (cand / "src" / "bitter_lesson").is_dir():
            return cand
    return Path.cwd().resolve()


def _parse_triplet(text: str) -> tuple[int, int, int]:
    parts = [int(x.strip()) for x in text.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3-element color triplet, got {text!r}")
    return (parts[0], parts[1], parts[2])


def _maybe_num(val: str) -> Any:
    try:
        return int(val)
    except ValueError:
        try:
            return float(val)
        except ValueError:
            return val


def load_registry(xml_path: Path | None = None) -> BenchmarkRegistry:
    """Parse and validate datasets.xml into typed BenchmarkRegistry."""
    path = (xml_path or (resolve_repo_root() / "datasets.xml")).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Dataset registry XML not found at {path}")

    root = ET.parse(path).getroot()
    datasets: list[DatasetSpec] = []

    for ds_el in root.findall("dataset"):
        ds_id = ds_el.attrib["id"].strip()
        order = int(ds_el.attrib.get("order", "0"))
        title = (ds_el.findtext("title") or "").strip()
        short_name = (ds_el.findtext("short_name") or ds_id).strip()
        scale = (ds_el.findtext("biological_scale") or "").strip()
        task_type = (ds_el.findtext("task_type") or "").strip()
        n_test = int((ds_el.findtext("n_test") or "0").strip())
        n_exemplars = int((ds_el.findtext("n_exemplars") or "0").strip())

        cit_el = ds_el.find("citation")
        citation = {
            ch.tag: (ch.text or "").strip()
            for ch in (cit_el if cit_el is not None else [])
        }

        src_el = ds_el.find("source")
        source_type = src_el.attrib.get("type", "") if src_el is not None else ""
        source_urls: dict[str, str] = {}
        source_meta: dict[str, str] = {}
        if src_el is not None:
            for ch in src_el:
                if ch.tag == "url":
                    uid = ch.attrib.get("id", "primary")
                    source_urls[uid] = (ch.text or "").strip()
                else:
                    source_meta[ch.tag] = (ch.text or "").strip()

        samp_el = ds_el.find("sampling")
        sampling = {
            ch.tag: (ch.text or "").strip()
            for ch in (samp_el if samp_el is not None else [])
        }

        inf_el = ds_el.find("inference")
        aspect_ratio = inf_el.attrib.get("aspect_ratio", "1:1") if inf_el is not None else "1:1"
        image_size = inf_el.attrib.get("image_size", "1K") if inf_el is not None else "1K"
        tiled_ar = inf_el.attrib.get("tiled_aspect_ratio") if inf_el is not None else None
        tiled_sz = inf_el.attrib.get("tiled_image_size") if inf_el is not None else None

        palette: list[ClassSpec] = []
        pal_el = ds_el.find("palette")
        if pal_el is not None:
            for c_el in pal_el.findall("class"):
                palette.append(
                    ClassSpec(
                        id=int(c_el.attrib["id"]),
                        name=c_el.attrib["name"].strip(),
                        hex_color=c_el.attrib["hex"].strip(),
                        rgb=_parse_triplet(c_el.attrib["rgb"]),
                        bgr=_parse_triplet(c_el.attrib["bgr"]),
                    )
                )

        baselines: list[BaselineSpec] = []
        bl_el = ds_el.find("published_baselines")
        if bl_el is not None:
            for b_el in bl_el.findall("baseline"):
                attrs = dict(b_el.attrib)
                bid = attrs.pop("id")
                blabel = attrs.pop("label", bid)
                baselines.append(
                    BaselineSpec(
                        id=bid,
                        label=blabel,
                        metrics={k: _maybe_num(v) for k, v in attrs.items()},
                    )
                )

        pr_el = ds_el.find("prompts")
        prompts = {
            ch.tag: (ch.text or "").strip()
            for ch in (pr_el if pr_el is not None else [])
        }

        if not title or "zero_shot" not in prompts:
            raise ValueError(f"Dataset {ds_id!r} missing required title or zero_shot prompt in {path}")

        datasets.append(
            DatasetSpec(
                id=ds_id,
                order=order,
                title=title,
                short_name=short_name,
                biological_scale=scale,
                task_type=task_type,
                n_test=n_test,
                n_exemplars=n_exemplars,
                citation=citation,
                source_type=source_type,
                source_urls=source_urls,
                source_meta=source_meta,
                sampling=sampling,
                aspect_ratio=aspect_ratio,
                image_size=image_size,
                tiled_aspect_ratio=tiled_ar,
                tiled_image_size=tiled_sz,
                palette=palette,
                published_baselines=baselines,
                prompts=prompts,
            )
        )

    datasets.sort(key=lambda d: d.order)
    return BenchmarkRegistry(
        name=root.attrib.get("name", "bitter-lesson-plant-seg"),
        default_model=root.attrib.get("default_model", "google/gemini-nano-banana-3"),
        description=(root.findtext("description") or "").strip(),
        xml_path=path,
        datasets=datasets,
        by_id={d.id: d for d in datasets},
    )
