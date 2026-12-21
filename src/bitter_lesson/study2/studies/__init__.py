"""Study adapters, keyed as in config.STUDIES."""

from __future__ import annotations

from .base import Candidate, Sample, StudyAdapter
from .microbe_uav import Colonies, Fungal, Scs
from .plant import Anatomy, Cells, Lesions, Prmi, Rosettes, Veins, Wheat

ADAPTERS = {"wheat": Wheat, "rosettes": Rosettes, "cells": Cells, "lesions": Lesions, "anatomy": Anatomy,
            "prmi": Prmi, "veins": Veins, "colonies": Colonies, "scs": Scs, "fungal": Fungal}


def get(key: str, **kw) -> StudyAdapter:
    return ADAPTERS[key](**kw)


__all__ = ["ADAPTERS", "Candidate", "Sample", "StudyAdapter", "get"]
