"""Seeding and RNG-state capture across Python, NumPy and PyTorch."""

from __future__ import annotations

import os
import random
from typing import Any


def seed_everything(seed: int, deterministic: bool = False) -> dict:
    """Seed every RNG we know of and return what was done (stored in the manifest)."""
    random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    done: dict[str, Any] = {"seed": seed, "python": True, "deterministic": deterministic}
    try:
        import numpy as np

        np.random.seed(seed % 2**32)
        done["numpy"] = True
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True, warn_only=True)
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
        done["torch"] = True
    except ImportError:
        pass
    return done


def worker_init_fn(worker_id: int) -> None:
    """Pass to ``DataLoader(worker_init_fn=sx.worker_init_fn)`` for reproducible workers."""
    import numpy as np

    try:
        import torch

        base = torch.initial_seed()
    except ImportError:  # pragma: no cover
        base = 0
    s = (base + worker_id) % 2**32
    random.seed(s)
    np.random.seed(s)


def generator(seed: int):
    """A seeded ``torch.Generator`` for DataLoader shuffling."""
    import torch

    g = torch.Generator()
    g.manual_seed(seed)
    return g


def get_rng_state() -> dict:
    state: dict[str, Any] = {"python": random.getstate()}
    try:
        import numpy as np

        state["numpy"] = np.random.get_state()
    except ImportError:
        pass
    try:
        import torch

        state["torch"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
    except ImportError:
        pass
    return state


def set_rng_state(state: dict) -> None:
    if "python" in state:
        random.setstate(_tuplify(state["python"]))
    if "numpy" in state:
        import numpy as np

        np.random.set_state(state["numpy"])
    if "torch" in state:
        import torch

        torch.set_rng_state(state["torch"])
        if "cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])


def _tuplify(x: Any) -> Any:
    if isinstance(x, list):
        return tuple(_tuplify(i) for i in x)
    return x
