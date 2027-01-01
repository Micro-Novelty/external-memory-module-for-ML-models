"""AbstractIntegratedModule: PipelineAssembly is always available, everything else loads on first use."""
import importlib

from .pipeline_assembly import PipelineAssembly, ModelSpec, MetricAdvice, PredictionHelper

_EXTRAS = {"aiohttp", "aiofiles", "cryptography", "psutil"}


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    try:
        # not "from . import integrated": inside __getattr__ that recurses
        integrated = importlib.import_module(".integrated", __name__)
    except ModuleNotFoundError as e:
        if e.name and e.name.split(".")[0] in _EXTRAS:
            raise ImportError(f"{name!r} needs the optional dependencies: "
                              'pip install "AbstractIntegratedModule[full]"') from e
        raise
    if name == "integrated":
        return integrated
    return getattr(integrated, name)
