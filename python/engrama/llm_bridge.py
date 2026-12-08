"""Conector de Memoria Continua y Filtro OOD para LLMs (`MemoriaContinuaLLM`).

Recibe embeddings congelados (`float32`, ej. BGE-small, CLIP, Nomic) vía FFI zero-copy
sin fine-tuning, aprende hechos locales en < 1 ms y filtra alucinaciones / consultas OOD
exponiendo siempre la traza causal `.explicar()`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from .core import MotorMultifaceta, ResumenConsolidacion


class MemoriaContinuaLLM:
    """Memoria episódica/semántica determinista sobre embeddings congelados con filtro OOD."""

    MODALIDAD_EMBEDDING = 2

    def __init__(
        self,
        lambda_reg: float = 0.05,
        umbral_ood: float = 0.45,
        usar_ivf: bool = True,
    ) -> None:
        # umbral_cholesky=128 garantiza modo Diagonal O(D) para embeddings LLM (D >= 256)
        self._motor = MotorMultifaceta(
            lambda_reg=lambda_reg,
            umbral_cholesky=128,
            eps_sensor=1e-6,
            umbral_ood=umbral_ood,
            usar_ivf=usar_ivf,
        )
        self._etiqueta_a_id: Dict[str, int] = {}
        self._id_a_etiqueta: Dict[int, str] = {}
        self._metadatos_por_engrama: Dict[int, Dict[str, Any]] = {}
        self._metadatos_por_clase: Dict[int, Dict[str, Any]] = {}

    @staticmethod
    def _normalizar_embedding(embedding: np.ndarray) -> np.ndarray:
        v = np.ascontiguousarray(embedding, dtype=np.float32).ravel()
        norm = float(np.linalg.norm(v))
        if norm > 1e-8:
            v = v / norm
        return v

    def aprender_hecho(
        self,
        embedding: np.ndarray,
        etiqueta: str,
        metadatos: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Inserta un hecho en memoria local en < 1 ms sin fine-tuning ni gradientes."""
        if etiqueta not in self._etiqueta_a_id:
            cid = len(self._etiqueta_a_id)
            self._etiqueta_a_id[etiqueta] = cid
            self._id_a_etiqueta[cid] = etiqueta
        cid = self._etiqueta_a_id[etiqueta]

        vec = self._normalizar_embedding(embedding)
        engrama_id = self._motor.aprender(cid, [(self.MODALIDAD_EMBEDDING, vec)])
        meta = dict(metadatos) if metadatos is not None else {}
        self._metadatos_por_engrama[engrama_id] = meta
        self._metadatos_por_clase[cid] = meta
        return engrama_id

    def verificar_y_recuperar(
        self,
        embedding: np.ndarray,
    ) -> Tuple[Optional[str], float, bool, Dict[str, Any], str]:
        """Verifica si el embedding pertenece al dominio conocido y recupera decisión + traza.

        Retorna `(decision, confianza, es_ood, metadatos, traza_explicacion)`.
        Si `es_ood` es `True`, `decision` se bloquea (`None`) para prevenir alucinaciones.
        """
        vec = self._normalizar_embedding(embedding)
        res = self._motor.inferir([(self.MODALIDAD_EMBEDDING, vec)])
        traza = self._motor.explicar()

        if res.es_ood or res.clase_id is None:
            return None, res.confianza, True, {}, traza

        etiqueta = self._id_a_etiqueta.get(res.clase_id)
        meta = {}
        if res.engrama_id is not None and res.engrama_id in self._metadatos_por_engrama:
            meta = self._metadatos_por_engrama[res.engrama_id]
        elif res.clase_id in self._metadatos_por_clase:
            meta = self._metadatos_por_clase[res.clase_id]
        return etiqueta, res.confianza, False, meta, traza

    def verificar_y_recuperar_modulado(
        self,
        embedding: np.ndarray,
        contexto_id: int = 0,
        priming_etiquetas: Optional[Dict[str, float]] = None,
        temperatura_rbf: float = 1.0,
    ) -> Tuple[Optional[str], float, bool, Dict[str, Any], str]:
        """Recuperación modulada por contexto (`SenalModulatoria`) sin duplicar hechos."""
        vec = self._normalizar_embedding(embedding)
        prim_ids: Optional[Dict[int, float]] = None
        if priming_etiquetas:
            prim_ids = {
                self._etiqueta_a_id[k]: float(v)
                for k, v in priming_etiquetas.items()
                if k in self._etiqueta_a_id
            }
        res = self._motor.inferir_modulado(
            [(self.MODALIDAD_EMBEDDING, vec)],
            contexto_id=contexto_id,
            temperatura_rbf=temperatura_rbf,
            priming_clases=prim_ids,
        )
        traza = self._motor.explicar()
        if res.es_ood or res.clase_id is None:
            return None, res.confianza, True, {}, traza
        etiqueta = self._id_a_etiqueta.get(res.clase_id)
        meta = {}
        if res.engrama_id is not None and res.engrama_id in self._metadatos_por_engrama:
            meta = self._metadatos_por_engrama[res.engrama_id]
        elif res.clase_id in self._metadatos_por_clase:
            meta = self._metadatos_por_clase[res.clase_id]
        return etiqueta, res.confianza, False, meta, traza

    def consolidar(self, umbral_similitud: float = 1.5, min_soporte: int = 2) -> ResumenConsolidacion:
        return self._motor.consolidar_memoria(umbral_similitud=umbral_similitud, min_soporte=min_soporte)

    def guardar_v3(self, ruta: Union[str, Path]) -> None:
        self._motor.guardar_v3(ruta)

    @property
    def num_hechos(self) -> int:
        return self._motor.num_engramas

