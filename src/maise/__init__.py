"""MAISE: spatial transcriptomics alignment and effect inference."""
from importlib import import_module

__version__ = "0.1.0"
__all__ = ["map", "infer", "io", "pl", "datasets", "__version__"]


def __getattr__(name):
    if name in {"map", "infer", "io", "pl", "datasets"}:
        module = import_module(f"maise.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module 'maise' has no attribute {name!r}")
