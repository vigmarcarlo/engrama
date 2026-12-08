"""Wrapper Python zero-copy (`ctypes` + NumPy) para `engrama_core v0.7.0` (`MotorMultifaceta`)."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

_LIB_CACHE: Optional[ctypes.CDLL] = None


def buscar_lib_ffi() -> Path:
    env_path = os.environ.get("ENGRAMA_FFI_LIB")
    if env_path:
        p = Path(env_path)
        if p.exists():
            return p

    fnames = ("libengrama_ffi.so", "libengrama_ffi.dylib", "engrama_ffi.dll")
    # 1. Librería empaquetada dentro del paquete instalado (`engrama/_lib/`)
    pkg_lib_dir = Path(__file__).resolve().parent / "_lib"
    for fname in fnames:
        cand = pkg_lib_dir / fname
        if cand.exists():
            return cand

    # 2. Fallback de desarrollo en el workspace (`target/release/` o `target/debug/`)
    root = Path(__file__).resolve().parents[2]
    for subdir in ("target/release", "target/debug"):
        for fname in fnames:
            cand = root / subdir / fname
            if cand.exists():
                return cand

    raise FileNotFoundError(
        "No se encontró libengrama_ffi.so/.dylib/.dll en `engrama/_lib/` ni en `target/`. "
        "Compila primero con: cargo build --release -p engrama_ffi (o python3 scripts/build_dist.py)"
    )


def cargar_lib_ffi() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    lib = ctypes.CDLL(str(buscar_lib_ffi()))

    # --- Core Multifaceta ---
    lib.engrama_mf_crear.argtypes = [
        ctypes.c_float,   # lambda_reg
        ctypes.c_uint32,  # umbral_cholesky
        ctypes.c_float,   # eps_sensor
        ctypes.c_float,   # umbral_ood
        ctypes.c_float,   # radio_fusion_online
        ctypes.c_uint8,   # usar_ivf
        ctypes.c_uint32,  # ivf_n_probe
        ctypes.c_uint32,  # ivf_max_celdas
    ]
    lib.engrama_mf_crear.restype = ctypes.c_void_p

    lib.engrama_mf_destruir.argtypes = [ctypes.c_void_p]
    lib.engrama_mf_destruir.restype = None

    lib.engrama_mf_aprender.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.engrama_mf_aprender.restype = ctypes.c_uint64

    lib.engrama_mf_inferir.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.engrama_mf_inferir.restype = ctypes.c_uint8

    lib.engrama_mf_inferir_lote.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.engrama_mf_inferir_lote.restype = ctypes.c_size_t

    lib.engrama_mf_consolidar.argtypes = [
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.engrama_mf_consolidar.restype = ctypes.c_float

    lib.engrama_mf_num_engramas.argtypes = [ctypes.c_void_p]
    lib.engrama_mf_num_engramas.restype = ctypes.c_size_t

    lib.engrama_mf_num_consolidados.argtypes = [ctypes.c_void_p]
    lib.engrama_mf_num_consolidados.restype = ctypes.c_size_t

    lib.engrama_mf_guardar_v3.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.engrama_mf_guardar_v3.restype = ctypes.c_int32

    lib.engrama_mf_cargar.argtypes = [ctypes.c_char_p]
    lib.engrama_mf_cargar.restype = ctypes.c_void_p

    lib.engrama_mf_explicar.argtypes = [ctypes.c_void_p]
    lib.engrama_mf_explicar.restype = ctypes.c_void_p

    lib.engrama_mf_liberar_str.argtypes = [ctypes.c_void_p]
    lib.engrama_mf_liberar_str.restype = None

    lib.engrama_mf_registrar_banco_precision.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_uint8,
    ]
    lib.engrama_mf_registrar_banco_precision.restype = ctypes.c_int32

    lib.engrama_mf_aprender_con_banco.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.engrama_mf_aprender_con_banco.restype = ctypes.c_uint64

    lib.engrama_mf_memoria_precision_bytes.argtypes = [ctypes.c_void_p]
    lib.engrama_mf_memoria_precision_bytes.restype = ctypes.c_size_t

    lib.engrama_mf_conectar_grafo.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint8,
        ctypes.c_float,
    ]
    lib.engrama_mf_conectar_grafo.restype = None

    lib.engrama_mf_agregar_invariante_umbral.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_double,
    ]
    lib.engrama_mf_agregar_invariante_umbral.restype = ctypes.c_int32

    lib.engrama_mf_inferir_modulado.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.engrama_mf_inferir_modulado.restype = ctypes.c_uint8

    # --- Cortex v0.2.0 ---
    lib.engrama_cortex_crear.argtypes = [
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_uint8,
    ]
    lib.engrama_cortex_crear.restype = ctypes.c_void_p

    lib.engrama_cortex_destruir.argtypes = [ctypes.c_void_p]
    lib.engrama_cortex_destruir.restype = None

    lib.engrama_cortex_entrenar.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.engrama_cortex_entrenar.restype = ctypes.c_int32

    lib.engrama_cortex_evaluar.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.engrama_cortex_evaluar.restype = ctypes.c_int32

    lib.engrama_cortex_extraer_features.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.engrama_cortex_extraer_features.restype = ctypes.c_size_t

    lib.engrama_cortex_inferir_bucle.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.engrama_cortex_inferir_bucle.restype = ctypes.c_uint8

    _LIB_CACHE = lib
    return lib


@dataclass
class ResultadoInferenciaMF:
    clase_id: Optional[int]
    confianza: float
    es_ood: bool
    engrama_id: Optional[int]


@dataclass
class ResumenConsolidacion:
    engramas_antes: int
    engramas_despues: int
    esquemas_creados: int
    tasa_compresion: float


def _empaquetar_modalidades(
    modalidades: Union[Dict[int, np.ndarray], Sequence[Tuple[int, np.ndarray]]]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    items = list(modalidades.items()) if isinstance(modalidades, dict) else list(modalidades)
    if not items:
        raise ValueError("Se requiere al menos una modalidad")
    mod_ids = np.array([int(m) for m, _ in items], dtype=np.uint8)
    vecs = [np.ascontiguousarray(v, dtype=np.float32).ravel() for _, v in items]
    dims = np.array([v.size for v in vecs], dtype=np.uint32)
    flat = vecs[0] if len(vecs) == 1 else np.ascontiguousarray(np.concatenate(vecs), dtype=np.float32)
    return mod_ids, dims, flat


class MotorMultifaceta:
    """Interfaz Python zero-copy para `engrama_core::MotorMultifaceta` (`v0.7.0`)."""

    def __init__(
        self,
        lambda_reg: float = 0.25,
        umbral_cholesky: int = 128,
        eps_sensor: float = 1e-6,
        umbral_ood: float = 0.15,
        radio_fusion_online: float = 0.0,
        usar_ivf: bool = True,
        ivf_n_probe: int = 8,
        ivf_max_celdas: int = 64,
        _ptr: Optional[int] = None,
    ) -> None:
        self._lib = cargar_lib_ffi()
        if _ptr is not None:
            self._ptr = _ptr
        else:
            self._ptr = self._lib.engrama_mf_crear(
                float(lambda_reg),
                int(umbral_cholesky),
                float(eps_sensor),
                float(umbral_ood),
                float(radio_fusion_online),
                1 if usar_ivf else 0,
                int(ivf_n_probe),
                int(ivf_max_celdas),
            )
            if not self._ptr:
                raise RuntimeError("Error al crear MotorMultifaceta en Rust")

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._lib.engrama_mf_destruir(ptr)
            self._ptr = None

    @property
    def num_engramas(self) -> int:
        return int(self._lib.engrama_mf_num_engramas(self._ptr))

    @property
    def num_consolidados(self) -> int:
        return int(self._lib.engrama_mf_num_consolidados(self._ptr))

    def aprender(
        self,
        clase_id: int,
        modalidades: Union[Dict[int, np.ndarray], Sequence[Tuple[int, np.ndarray]]],
        pesos: Optional[Sequence[float]] = None,
    ) -> int:
        mod_ids, dims, flat = _empaquetar_modalidades(modalidades)
        pesos_ptr = None
        if pesos is not None:
            p_arr = np.ascontiguousarray(pesos, dtype=np.float32)
            pesos_ptr = p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        eid = self._lib.engrama_mf_aprender(
            self._ptr,
            int(clase_id),
            mod_ids.size,
            mod_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            dims.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            pesos_ptr,
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if eid == 0:
            raise ValueError("Error al aprender ejemplo multimodal (revisar finitud/dimensiones)")
        return int(eid)

    def inferir(
        self,
        modalidades: Union[Dict[int, np.ndarray], Sequence[Tuple[int, np.ndarray]]],
    ) -> ResultadoInferenciaMF:
        mod_ids, dims, flat = _empaquetar_modalidades(modalidades)
        out_clase = ctypes.c_int64(-1)
        out_conf = ctypes.c_float(0.0)
        out_ood = ctypes.c_uint8(1)
        out_eid = ctypes.c_uint64(0)
        ok = self._lib.engrama_mf_inferir(
            self._ptr,
            mod_ids.size,
            mod_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            dims.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(out_clase),
            ctypes.byref(out_conf),
            ctypes.byref(out_ood),
            ctypes.byref(out_eid),
        )
        return ResultadoInferenciaMF(
            clase_id=int(out_clase.value) if ok and out_clase.value >= 0 else None,
            confianza=float(out_conf.value),
            es_ood=bool(out_ood.value),
            engrama_id=int(out_eid.value) if out_eid.value > 0 else None,
        )

    def inferir_lote(
        self,
        mod_ids: Sequence[int],
        bloques: Sequence[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Inferencia zero-copy sobre un lote de `N` muestras multimodales."""
        arrs = [np.ascontiguousarray(b, dtype=np.float32) for b in bloques]
        n = arrs[0].shape[0]
        dims = np.array([a.shape[1] for a in arrs], dtype=np.uint32)
        mids = np.array([int(m) for m in mod_ids], dtype=np.uint8)
        flat = arrs[0] if len(arrs) == 1 else np.ascontiguousarray(np.hstack(arrs), dtype=np.float32)

        out_clases = np.empty(n, dtype=np.int64)
        out_confs = np.empty(n, dtype=np.float32)
        out_ood = np.empty(n, dtype=np.uint8)

        self._lib.engrama_mf_inferir_lote(
            self._ptr,
            n,
            mids.size,
            mids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            dims.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_clases.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_confs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_ood.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return out_clases, out_confs, out_ood.astype(bool)

    def consolidar_memoria(
        self, umbral_similitud: float = 1.5, min_soporte: int = 2
    ) -> ResumenConsolidacion:
        antes = ctypes.c_size_t(0)
        despues = ctypes.c_size_t(0)
        esquemas = ctypes.c_size_t(0)
        tasa = self._lib.engrama_mf_consolidar(
            self._ptr,
            float(umbral_similitud),
            int(min_soporte),
            ctypes.byref(antes),
            ctypes.byref(despues),
            ctypes.byref(esquemas),
        )
        return ResumenConsolidacion(
            engramas_antes=int(antes.value),
            engramas_despues=int(despues.value),
            esquemas_creados=int(esquemas.value),
            tasa_compresion=float(tasa),
        )

    def explicar(self) -> str:
        raw_ptr = self._lib.engrama_mf_explicar(self._ptr)
        if not raw_ptr:
            return ""
        try:
            return ctypes.string_at(raw_ptr).decode("utf-8", errors="replace")
        finally:
            self._lib.engrama_mf_liberar_str(raw_ptr)

    def guardar_v3(self, ruta: Union[str, Path]) -> None:
        rc = self._lib.engrama_mf_guardar_v3(self._ptr, str(ruta).encode("utf-8"))
        if rc != 0:
            raise IOError(f"No se pudo guardar archivo .eng v3 en '{ruta}'")

    @classmethod
    def cargar(cls, ruta: Union[str, Path]) -> "MotorMultifaceta":
        lib = cargar_lib_ffi()
        ptr = lib.engrama_mf_cargar(str(ruta).encode("utf-8"))
        if not ptr:
            raise ValueError(f"No se pudo cargar archivo .eng (formato o CRC32 inválido): '{ruta}'")
        return cls(_ptr=ptr)

    def registrar_banco_precision(
        self, dim: int, lambda_reg: float = 0.25, es_cholesky: bool = True
    ) -> int:
        bid = self._lib.engrama_mf_registrar_banco_precision(
            self._ptr, int(dim), float(lambda_reg), 1 if es_cholesky else 0
        )
        if bid < 0:
            raise RuntimeError("Error al registrar banco de precisión")
        return int(bid)

    def aprender_con_banco(
        self,
        clase_id: int,
        modalidades: Union[Dict[int, np.ndarray], Sequence[Tuple[int, np.ndarray]]],
        bancos: Sequence[int],
        escalas: Optional[Sequence[float]] = None,
    ) -> int:
        mod_ids, dims, flat = _empaquetar_modalidades(modalidades)
        b_arr = np.ascontiguousarray(bancos, dtype=np.int32)
        e_arr = np.ascontiguousarray(
            escalas if escalas is not None else [1.0] * mod_ids.size, dtype=np.float32
        )
        eid = self._lib.engrama_mf_aprender_con_banco(
            self._ptr,
            int(clase_id),
            mod_ids.size,
            mod_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            dims.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            e_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if eid == 0:
            raise ValueError("Error en aprender_con_banco")
        return int(eid)

    @property
    def memoria_precision_bytes(self) -> int:
        return int(self._lib.engrama_mf_memoria_precision_bytes(self._ptr))

    def conectar_grafo(
        self, origen_id: int, destino_id: int, tipo_relacion: int = 1, fuerza: float = 1.0
    ) -> None:
        self._lib.engrama_mf_conectar_grafo(
            self._ptr, int(origen_id), int(destino_id), int(tipo_relacion), float(fuerza)
        )

    def agregar_invariante_umbral(
        self, nombre: str, feature_idx: int, max_val: float
    ) -> None:
        rc = self._lib.engrama_mf_agregar_invariante_umbral(
            self._ptr, nombre.encode("utf-8"), int(feature_idx), float(max_val)
        )
        if rc != 0:
            raise ValueError(f"No se pudo registrar invariante '{nombre}'")

    def inferir_modulado(
        self,
        modalidades: Union[Dict[int, np.ndarray], Sequence[Tuple[int, np.ndarray]]],
        contexto_id: int = 0,
        ganancia_modal: Optional[Dict[int, float]] = None,
        temperatura_rbf: float = 1.0,
        priming_clases: Optional[Dict[int, float]] = None,
    ) -> ResultadoInferenciaMF:
        mod_ids, dims, flat = _empaquetar_modalidades(modalidades)
        g_ids = (
            np.array(list(ganancia_modal.keys()), dtype=np.uint8)
            if ganancia_modal
            else np.empty(0, dtype=np.uint8)
        )
        g_vals = (
            np.array(list(ganancia_modal.values()), dtype=np.float32)
            if ganancia_modal
            else np.empty(0, dtype=np.float32)
        )
        p_cls = (
            np.array(list(priming_clases.keys()), dtype=np.uint32)
            if priming_clases
            else np.empty(0, dtype=np.uint32)
        )
        p_vals = (
            np.array(list(priming_clases.values()), dtype=np.float32)
            if priming_clases
            else np.empty(0, dtype=np.float32)
        )
        out_clase = ctypes.c_int64(-1)
        out_conf = ctypes.c_float(0.0)
        out_ood = ctypes.c_uint8(1)
        out_eid = ctypes.c_uint64(0)
        ok = self._lib.engrama_mf_inferir_modulado(
            self._ptr,
            mod_ids.size,
            mod_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            dims.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(contexto_id),
            g_ids.size,
            g_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if g_ids.size else None,
            g_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if g_vals.size else None,
            float(temperatura_rbf),
            p_cls.size,
            p_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if p_cls.size else None,
            p_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if p_vals.size else None,
            ctypes.byref(out_clase),
            ctypes.byref(out_conf),
            ctypes.byref(out_ood),
            ctypes.byref(out_eid),
        )
        return ResultadoInferenciaMF(
            clase_id=int(out_clase.value) if ok and out_clase.value >= 0 else None,
            confianza=float(out_conf.value),
            es_ood=bool(out_ood.value),
            engrama_id=int(out_eid.value) if out_eid.value > 0 else None,
        )

