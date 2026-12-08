"""SDK Python unificado de la Arquitectura Engramática (`engrama_core v0.7.1` + `engrama_cortex v0.2.1`)."""

from .core import MotorMultifaceta, ResultadoInferenciaMF, ResumenConsolidacion
from .cortex import EngramaCortexV2, ResultadoBucle, ResultadoCortex
from .llm_bridge import MemoriaContinuaLLM

__version__ = "0.7.1"

__all__ = [
    "MotorMultifaceta",
    "ResultadoInferenciaMF",
    "ResumenConsolidacion",
    "EngramaCortexV2",
    "ResultadoCortex",
    "ResultadoBucle",
    "MemoriaContinuaLLM",
]
