"""Bindings Python zero-copy para `engrama_core` v6 (Rust `cdylib` + NumPy).

Sin dependencias externas de compilación (`ctypes` stdlib + `numpy`).
Expone API ergonómica estilo scikit-learn:
- `EngramaClassifier`: clasificación continua sin replay, Mahalanobis, IVF, OOD y confianza.
- `EngramaRegressor`: regresión *Residual Engrama* (Ridge base + RBF no lineal + Mahalanobis + compuerta OOD suave).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

# Códigos de estado devueltos por la ABI de Rust (`engrama_core/src/ffi.rs`)
ESTADO_ABSTENCION = 0
ESTADO_RESONANCIA_HEBBIANA = 1
ESTADO_RESONANCIA_RBF = 2
ESTADO_VETO_ONTOLOGICO = 3
ESTADO_CONSENSO_HIJOS = 4

_LIB_CACHE: Optional[ctypes.CDLL] = None


def _buscar_lib() -> Path:
    env_path = os.environ.get("ENGRAMA_V6_LIB")
    if env_path:
        p = Path(env_path)
        if p.exists():
            return p

    base = Path(__file__).resolve().parents[2]  # .../crates/engrama_core
    candidates = (base, base.parent, base.parent.parent)
    for root in candidates:
        for subdir in ("target/release", "target/debug"):
            for fname in ("libengrama_core.so", "libengrama_core.dylib", "engrama_core.dll"):
                cand = root / subdir / fname
                if cand.exists():
                    return cand

    raise FileNotFoundError(
        "No se encontró libengrama_core.so/.dylib/.dll. "
        "Compila primero con: cd engrama_core && cargo build --release --lib"
    )


def _cargar_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    lib = ctypes.CDLL(str(_buscar_lib()))
    c_void_p = ctypes.c_void_p
    c_double = ctypes.c_double
    c_size_t = ctypes.c_size_t
    c_uint8 = ctypes.c_uint8
    c_int32 = ctypes.c_int32
    c_int64 = ctypes.c_int64
    p_f64 = ctypes.POINTER(c_double)
    p_i64 = ctypes.POINTER(c_int64)
    p_u8 = ctypes.POINTER(c_uint8)

    lib.engrama_crear.argtypes = [
        c_double, c_uint8, c_size_t, c_uint8, c_uint8, c_double,
        c_uint8, c_uint8, c_uint8, c_uint8, c_size_t,
    ]
    lib.engrama_crear.restype = c_void_p

    lib.engrama_destruir.argtypes = [c_void_p]
    lib.engrama_destruir.restype = None

    lib.engrama_set_radio.argtypes = [c_void_p, c_double]
    lib.engrama_set_radio.restype = None

    lib.engrama_set_tasa_hebb.argtypes = [c_void_p, c_double]
    lib.engrama_set_tasa_hebb.restype = None

    lib.engrama_set_ivf_n_probe.argtypes = [c_void_p, c_size_t]
    lib.engrama_set_ivf_n_probe.restype = None

    lib.engrama_reconstruir_indices.argtypes = [c_void_p]
    lib.engrama_reconstruir_indices.restype = None

    lib.engrama_total_trazos.argtypes = [c_void_p]
    lib.engrama_total_trazos.restype = c_size_t

    lib.engrama_num_clusters_ivf.argtypes = [c_void_p]
    lib.engrama_num_clusters_ivf.restype = c_size_t

    lib.engrama_ajustar_mahalanobis_cls.argtypes = [
        c_void_p, p_f64, p_i64, c_size_t, c_size_t, c_double, c_double,
    ]
    lib.engrama_ajustar_mahalanobis_cls.restype = c_int32

    lib.engrama_ajustar_mahalanobis_reg.argtypes = [
        c_void_p, p_f64, p_f64, c_size_t, c_size_t, c_double, c_double,
    ]
    lib.engrama_ajustar_mahalanobis_reg.restype = c_int32

    lib.engrama_ajustar_base_lineal.argtypes = [
        c_void_p, p_f64, p_f64, c_size_t, c_size_t, c_double,
    ]
    lib.engrama_ajustar_base_lineal.restype = c_int32

    lib.engrama_aprender_lote_cls.argtypes = [c_void_p, p_f64, p_i64, c_size_t, c_size_t]
    lib.engrama_aprender_lote_cls.restype = c_int32

    lib.engrama_aprender_lote_reg.argtypes = [c_void_p, p_f64, p_f64, c_size_t, c_size_t]
    lib.engrama_aprender_lote_reg.restype = c_int32

    lib.engrama_inferir_lote_cls.argtypes = [
        c_void_p, p_f64, c_size_t, c_size_t, c_size_t, p_i64, p_f64, p_u8,
    ]
    lib.engrama_inferir_lote_cls.restype = c_int32

    lib.engrama_inferir_lote_reg.argtypes = [
        c_void_p, p_f64, c_size_t, c_size_t, c_size_t, p_f64, p_f64, p_u8,
    ]
    lib.engrama_inferir_lote_reg.restype = c_int32

    lib.engrama_guardar.argtypes = [c_void_p, ctypes.c_char_p, c_size_t]
    lib.engrama_guardar.restype = c_int32

    lib.engrama_cargar.argtypes = [ctypes.c_char_p, c_size_t]
    lib.engrama_cargar.restype = c_void_p

    _LIB_CACHE = lib
    return lib


def _prep_x(X: np.ndarray) -> Tuple[np.ndarray, int, int]:
    arr = np.ascontiguousarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"X debe ser 2D (n, dim), recibido shape={arr.shape}")
    return arr, int(arr.shape[0]), int(arr.shape[1])


class _EngramaBase:
    def __init__(self, ptr: int):
        self._lib = _cargar_lib()
        self._ptr = ptr

    def __del__(self):
        if getattr(self, "_ptr", None):
            self._lib.engrama_destruir(self._ptr)
            self._ptr = None

    @property
    def num_traces(self) -> int:
        return int(self._lib.engrama_total_trazos(self._ptr))

    @property
    def num_clusters_ivf(self) -> int:
        return int(self._lib.engrama_num_clusters_ivf(self._ptr))

    def set_radio(self, radio: float) -> None:
        self._lib.engrama_set_radio(self._ptr, float(radio))

    def set_ivf_n_probe(self, n_probe: Optional[int]) -> None:
        self._lib.engrama_set_ivf_n_probe(self._ptr, int(n_probe or 0))

    def rebuild_index(self) -> None:
        self._lib.engrama_reconstruir_indices(self._ptr)

    def save(self, path: str | Path) -> None:
        b = str(path).encode("utf-8")
        rc = self._lib.engrama_guardar(self._ptr, b, len(b))
        if rc != 0:
            raise RuntimeError(f"Error guardando engrama en {path} (code={rc})")


class EngramaClassifier(_EngramaBase):
    """Clasificador engramático v6 (0 replay, RBF top-k, homeostasis, Mahalanobis e IVF)."""

    def __init__(
        self,
        radio_train: float = 1.5,
        radio_infer: Optional[float] = None,
        modo_rbf: bool = True,
        top_k: Optional[int] = 7,
        homeostasis: bool = True,
        consolidar: bool = True,
        metrica: str = "euclidiana",
        usar_mahalanobis: bool = False,
        lambda_cov: float = 0.05,
        piso_isotropico: float = 0.20,
        usar_ivf: bool = True,
        ivf_n_probe: Optional[int] = None,
        n_jobs: int = 1,
    ):
        lib = _cargar_lib()
        ptr = lib.engrama_crear(
            float(radio_train),
            1 if modo_rbf else 0,
            int(top_k or 0),
            0,  # salida_continua = false
            0,  # modo_residual = false
            0.5,
            1 if homeostasis else 0,
            1 if consolidar else 0,
            1 if metrica.lower() == "coseno" else 0,
            1 if usar_ivf else 0,
            int(ivf_n_probe or 0),
        )
        if not ptr:
            raise ValueError("Configuración inválida al crear EngramaClassifier")
        super().__init__(ptr)
        self.radio_train = float(radio_train)
        self.radio_infer = float(radio_infer if radio_infer is not None else radio_train * 2.0)
        self.usar_mahalanobis = usar_mahalanobis
        self.lambda_cov = float(lambda_cov)
        self.piso_isotropico = float(piso_isotropico)
        self.n_jobs = max(1, int(n_jobs))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EngramaClassifier":
        x_arr, n, dim = _prep_x(X)
        y_arr = np.ascontiguousarray(y, dtype=np.int64).reshape(-1)
        if len(y_arr) != n:
            raise ValueError("X e y deben tener el mismo número de filas")

        if self.usar_mahalanobis:
            rc = self._lib.engrama_ajustar_mahalanobis_cls(
                self._ptr,
                x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                n,
                dim,
                self.lambda_cov,
                self.piso_isotropico,
            )
            if rc != 0:
                raise RuntimeError(f"Error ajustando ProyectorMahalanobis (code={rc})")

        return self.partial_fit(x_arr, y_arr)

    def partial_fit(self, X: np.ndarray, y: np.ndarray) -> "EngramaClassifier":
        """Aprendizaje incremental / continuo sin replay ni olvido catastrófico."""
        x_arr, n, dim = _prep_x(X)
        y_arr = np.ascontiguousarray(y, dtype=np.int64).reshape(-1)
        if len(y_arr) != n:
            raise ValueError("X e y deben tener el mismo número de filas")

        self.set_radio(self.radio_train)
        rc = self._lib.engrama_aprender_lote_cls(
            self._ptr,
            x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            n,
            dim,
        )
        if rc != 0:
            raise RuntimeError(f"Error en partial_fit (code={rc})")
        self.set_radio(self.radio_infer)
        return self

    def predict_with_confidence(
        self, X: np.ndarray, n_jobs: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Devuelve `(preds_int64, confianza_f64, estado_u8)` en 3 estados (OOD: pred=-1, estado=0)."""
        x_arr, n, dim = _prep_x(X)
        preds = np.empty(n, dtype=np.int64)
        confs = np.empty(n, dtype=np.float64)
        estados = np.empty(n, dtype=np.uint8)
        hilos = max(1, int(n_jobs if n_jobs is not None else self.n_jobs))

        self.set_radio(self.radio_infer)
        rc = self._lib.engrama_inferir_lote_cls(
            self._ptr,
            x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n,
            dim,
            hilos,
            preds.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            confs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            estados.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise RuntimeError(f"Error en inferencia de clasificación (code={rc})")
        return preds, confs, estados

    def predict(self, X: np.ndarray, n_jobs: Optional[int] = None) -> np.ndarray:
        preds, _, _ = self.predict_with_confidence(X, n_jobs=n_jobs)
        return preds


class EngramaRegressor(_EngramaBase):
    """Regresor *Residual Engrama* v6 (Mahalanobis + Ridge base + RBF no lineal + compuerta OOD)."""

    def __init__(
        self,
        radio_train: float = 1.0,
        radio_infer: Optional[float] = None,
        top_k: Optional[int] = 15,
        modo_residual: bool = True,
        escala_ood: float = 0.5,
        homeostasis: bool = True,
        consolidar: bool = False,
        usar_mahalanobis: bool = True,
        lambda_cov: float = 0.05,
        piso_isotropico: float = 0.15,
        lambda_ridge: float = 10.0,
        usar_ivf: bool = True,
        ivf_n_probe: Optional[int] = None,
        n_jobs: int = 1,
    ):
        lib = _cargar_lib()
        ptr = lib.engrama_crear(
            float(radio_train),
            1,  # modo_rbf = true
            int(top_k or 0),
            1,  # salida_continua = true
            1 if modo_residual else 0,
            float(escala_ood),
            1 if homeostasis else 0,
            1 if consolidar else 0,
            0,  # euclidiana (Mahalanobis proyecta a Euclidiana)
            1 if usar_ivf else 0,
            int(ivf_n_probe or 0),
        )
        if not ptr:
            raise ValueError("Configuración inválida al crear EngramaRegressor")
        super().__init__(ptr)
        self.radio_train = float(radio_train)
        self.radio_infer = float(radio_infer if radio_infer is not None else radio_train * 4.0)
        self.modo_residual = modo_residual
        self.usar_mahalanobis = usar_mahalanobis
        self.lambda_cov = float(lambda_cov)
        self.piso_isotropico = float(piso_isotropico)
        self.lambda_ridge = float(lambda_ridge)
        self.n_jobs = max(1, int(n_jobs))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EngramaRegressor":
        x_arr, n, dim = _prep_x(X)
        y_arr = np.ascontiguousarray(y, dtype=np.float64).reshape(-1)
        if len(y_arr) != n:
            raise ValueError("X e y deben tener el mismo número de filas")

        if self.usar_mahalanobis:
            rc = self._lib.engrama_ajustar_mahalanobis_reg(
                self._ptr,
                x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                n,
                dim,
                self.lambda_cov,
                self.piso_isotropico,
            )
            if rc != 0:
                raise RuntimeError(f"Error ajustando ProyectorMahalanobis (code={rc})")

        if self.modo_residual:
            rc = self._lib.engrama_ajustar_base_lineal(
                self._ptr,
                x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                n,
                dim,
                self.lambda_ridge,
            )
            if rc != 0:
                raise RuntimeError(f"Error ajustando ModeloBaseLineal (code={rc})")

        self.set_radio(self.radio_train)
        rc = self._lib.engrama_aprender_lote_reg(
            self._ptr,
            x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n,
            dim,
        )
        if rc != 0:
            raise RuntimeError(f"Error entrenando EngramaRegressor (code={rc})")
        self.set_radio(self.radio_infer)
        return self

    def predict_with_confidence(
        self, X: np.ndarray, n_jobs: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Devuelve `(preds_f64, gamma_ood_f64, estado_u8)`."""
        x_arr, n, dim = _prep_x(X)
        preds = np.empty(n, dtype=np.float64)
        confs = np.empty(n, dtype=np.float64)
        estados = np.empty(n, dtype=np.uint8)
        hilos = max(1, int(n_jobs if n_jobs is not None else self.n_jobs))

        self.set_radio(self.radio_infer)
        rc = self._lib.engrama_inferir_lote_reg(
            self._ptr,
            x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n,
            dim,
            hilos,
            preds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            confs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            estados.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise RuntimeError(f"Error en inferencia de regresión (code={rc})")
        return preds, confs, estados

    def predict(self, X: np.ndarray, n_jobs: Optional[int] = None) -> np.ndarray:
        preds, _, _ = self.predict_with_confidence(X, n_jobs=n_jobs)
        return preds


__all__ = [
    "EngramaClassifier",
    "EngramaRegressor",
    "ESTADO_ABSTENCION",
    "ESTADO_RESONANCIA_HEBBIANA",
    "ESTADO_RESONANCIA_RBF",
    "ESTADO_VETO_ONTOLOGICO",
    "ESTADO_CONSENSO_HIJOS",
]

