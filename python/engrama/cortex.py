"""Wrapper Python zero-copy para `engrama_cortex v0.2.0` (V1 + CapaV2Dispersa + Enrutamiento)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .core import MotorMultifaceta, cargar_lib_ffi


@dataclass
class ResultadoCortex:
    acc_estandar: float
    acc_tta: float
    dim_feat: int


@dataclass
class ResultadoBucle:
    clase_id: Optional[int]
    confianza: float
    delta_confianza: float
    hubo_refinamiento: bool
    es_ood: bool

    @property
    def refinado(self) -> bool:
        return self.hubo_refinamiento


class EngramaCortexV2:
    """Jerarquía visual `V1 -> CapaV2Dispersa (k-WTA) -> Enrutamiento -> CabezaResidual`."""

    def __init__(
        self,
        alto: int = 32,
        ancho: int = 32,
        canales: int = 3,
        n_filtros_v1: int = 256,
        usar_v2: bool = True,
        k_wta: int = 24,
        n_centroides_v2: int = 256,
        dilatacion_v2: int = 1,
        lambda_ridge: float = 350.0,
        usar_enrutamiento: bool = True,
    ) -> None:
        self._lib = cargar_lib_ffi()
        self.alto = alto
        self.ancho = ancho
        self.canales = canales
        self.dim_feat = 0
        self._ptr = self._lib.engrama_cortex_crear(
            int(alto),
            int(ancho),
            int(canales),
            int(n_filtros_v1),
            1 if usar_v2 else 0,
            int(k_wta),
            int(n_centroides_v2),
            int(dilatacion_v2),
            float(lambda_ridge),
            1 if usar_enrutamiento else 0,
        )
        if not self._ptr:
            raise RuntimeError("Error al inicializar EngramaCortexV2 en Rust")

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._lib.engrama_cortex_destruir(ptr)
            self._ptr = None

    def entrenar(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        num_clases: int = 10,
        flip_aug: bool = True,
        hilos: int = 0,
    ) -> int:
        x_c = np.ascontiguousarray(x_train, dtype=np.float32)
        y_c = np.ascontiguousarray(y_train, dtype=np.uint8)
        n = int(y_c.shape[0])
        out_dim = ctypes.c_size_t(0)
        rc = self._lib.engrama_cortex_entrenar(
            self._ptr,
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n,
            int(num_clases),
            1 if flip_aug else 0,
            int(hilos),
            ctypes.byref(out_dim),
        )
        if rc != 0:
            raise RuntimeError("Error durante el entrenamiento de EngramaCortexV2")
        self.dim_feat = int(out_dim.value)
        return self.dim_feat

    def evaluar(
        self,
        x_test: np.ndarray,
        y_test: np.ndarray,
        flip_tta: bool = True,
        hilos: int = 0,
    ) -> ResultadoCortex:
        x_c = np.ascontiguousarray(x_test, dtype=np.float32)
        y_c = np.ascontiguousarray(y_test, dtype=np.uint8)
        n = int(y_c.shape[0])
        acc_std = ctypes.c_float(0.0)
        acc_tta = ctypes.c_float(0.0)
        rc = self._lib.engrama_cortex_evaluar(
            self._ptr,
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n,
            1 if flip_tta else 0,
            int(hilos),
            ctypes.byref(acc_std),
            ctypes.byref(acc_tta),
        )
        if rc != 0:
            raise RuntimeError("Error al evaluar EngramaCortexV2")
        return ResultadoCortex(
            acc_estandar=float(acc_std.value),
            acc_tta=float(acc_tta.value),
            dim_feat=self.dim_feat,
        )

    def extraer_features(self, x_imgs: np.ndarray, hilos: int = 0) -> np.ndarray:
        if self.dim_feat <= 0:
            raise RuntimeError("Debes entrenar el modelo antes de extraer features")
        x_c = np.ascontiguousarray(x_imgs, dtype=np.float32)
        n = int(x_c.shape[0])
        out = np.empty((n, self.dim_feat), dtype=np.float32)
        d = self._lib.engrama_cortex_extraer_features(
            self._ptr,
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
            int(hilos),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if d == 0:
            raise RuntimeError("Error al extraer features de EngramaCortexV2")
        return out

    def inferir_bucle(
        self,
        img: np.ndarray,
        motor: MotorMultifaceta,
        umbral_refinamiento: float = 0.65,
        piso_priming: float = 0.25,
    ) -> ResultadoBucle:
        x_c = np.ascontiguousarray(img, dtype=np.float32).ravel()
        out_clase = ctypes.c_int64(-1)
        out_conf = ctypes.c_float(0.0)
        out_delta = ctypes.c_float(0.0)
        out_ref = ctypes.c_uint8(0)
        out_ood = ctypes.c_uint8(1)
        ok = self._lib.engrama_cortex_inferir_bucle(
            self._ptr,
            motor._ptr,
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            float(umbral_refinamiento),
            float(piso_priming),
            ctypes.byref(out_clase),
            ctypes.byref(out_conf),
            ctypes.byref(out_delta),
            ctypes.byref(out_ref),
            ctypes.byref(out_ood),
        )
        return ResultadoBucle(
            clase_id=int(out_clase.value) if ok and out_clase.value >= 0 else None,
            confianza=float(out_conf.value),
            delta_confianza=float(out_delta.value),
            hubo_refinamiento=bool(out_ref.value),
            es_ood=bool(out_ood.value),
        )

