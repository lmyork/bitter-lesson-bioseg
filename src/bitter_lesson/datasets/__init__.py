"""Dataset adapter registry mapping datasets.xml IDs to concrete implementations."""

from __future__ import annotations

from .arabidopsis_aled import ArabidopsisAledAdapter
from .base import DatasetAdapter
from .plant_cells import PlantCellsAdapter
from .plantseg_disease import PlantSegDiseaseAdapter
from .populus_veins import PopulusVeinsAdapter
from .root_anatomy import RootAnatomyAdapter
from .roots_prmi import RootsPrmiAdapter
from .wheat_gwfss import WheatGwfssAdapter

ADAPTERS: dict[str, DatasetAdapter] = {
    "populus_veins": PopulusVeinsAdapter(),
    "wheat_gwfss": WheatGwfssAdapter(),
    "arabidopsis_aled": ArabidopsisAledAdapter(),
    "plant_cells": PlantCellsAdapter(),
    "plantseg_disease": PlantSegDiseaseAdapter(),
    "root_anatomy": RootAnatomyAdapter(),
    "roots_prmi": RootsPrmiAdapter(),
}


def get_adapter(dataset_id: str) -> DatasetAdapter:
    if dataset_id not in ADAPTERS:
        raise KeyError(f"Unknown dataset_id {dataset_id!r}. Valid options: {sorted(ADAPTERS)}")
    return ADAPTERS[dataset_id]
