"""SDK Python unificado de la Arquitectura Engramática (`engrama_core v0.8.0` + `engrama_cortex v0.3.0`)."""

from .core import MotorMultifaceta, ResultadoInferenciaMF, ResumenConsolidacion
from .cortex import EngramaCortexV2, ResultadoBucle, ResultadoCortex
from .llm_bridge import MemoriaContinuaLLM

__version__ = "0.8.0"

__all__ = [
    "MotorMultifaceta",
    "ResultadoInferenciaMF",
    "ResumenConsolidacion",
    "EngramaCortexV2",
    "ResultadoCortex",
    "ResultadoBucle",
    "MemoriaContinuaLLM",
]
