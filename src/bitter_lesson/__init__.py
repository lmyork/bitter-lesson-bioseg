"""bitter-lesson-plant-seg: Reproducible 7-domain plant image segmentation benchmark."""

from .openrouter_client import OpenRouterImageClient
from .registry import BenchmarkRegistry, DatasetSpec, load_registry, resolve_repo_root

__all__ = [
    "BenchmarkRegistry",
    "DatasetSpec",
    "OpenRouterImageClient",
    "load_registry",
    "resolve_repo_root",
]
