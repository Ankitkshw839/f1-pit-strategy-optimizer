"""Reproducibility utilities for deterministic seeds across Python, NumPy, and ML models."""
from __future__ import annotations

import os
import random
import numpy as np


def set_global_seed(seed: int = 42) -> int:
    """Pin random seeds for Python stdlib, NumPy, and hash seed."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    return seed
