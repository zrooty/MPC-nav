"""Output directory helpers (lazy creation — no side-effects on import)."""
from __future__ import annotations
import os
from datetime import datetime
import matplotlib.pyplot as plt

_run_tag: str | None = None


def init_run_dir(tag: str | None = None) -> str:
    """Create and select a fresh output directory for a simulation run."""
    global _run_tag
    _run_tag = tag or datetime.now().strftime("logs/run_%Y%m%d-%H%M%S")
    os.makedirs(_run_tag, exist_ok=True)
    return _run_tag


def get_run_dir() -> str:
    """Return the active run directory, creating one lazily on first use."""
    if _run_tag is None:
        return init_run_dir()
    os.makedirs(_run_tag, exist_ok=True)
    return _run_tag


def savepath(name: str) -> str:
    return os.path.join(get_run_dir(), name)


def savefig_here(name: str) -> None:
    plt.tight_layout()
    plt.savefig(savepath(name), dpi=160)
    plt.close()


def __getattr__(name: str) -> str:
    # Backwards-compatible lazy access to `io_utils.run_tag`
    if name == "run_tag":
        return get_run_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
