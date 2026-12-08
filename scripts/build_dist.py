"""Automatiza la compilación release de `engrama_ffi`, verificación de símbolos C-ABI y generación de `.whl`."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SIMBOLOS_OBLIGATORIOS = [
    "engrama_mf_crear",
    "engrama_mf_destruir",
    "engrama_mf_aprender",
    "engrama_mf_aprender_con_banco",
    "engrama_mf_registrar_banco_precision",
    "engrama_mf_memoria_precision_bytes",
    "engrama_mf_conectar_grafo",
    "engrama_mf_agregar_invariante_umbral",
    "engrama_mf_inferir",
    "engrama_mf_inferir_modulado",
    "engrama_mf_inferir_lote",
    "engrama_mf_consolidar",
    "engrama_mf_guardar_v3",
    "engrama_mf_cargar",
    "engrama_mf_explicar",
    "engrama_mf_liberar_str",
    "engrama_cortex_crear",
    "engrama_cortex_entrenar",
    "engrama_cortex_evaluar",
    "engrama_cortex_extraer_features",
    "engrama_cortex_inferir_bucle",
    "engrama_cortex_destruir",
]


def _lib_name() -> str:
    s = platform.system()
    if s == "Darwin":
        return "libengrama_ffi.dylib"
    if s == "Windows":
        return "engrama_ffi.dll"
    return "libengrama_ffi.so"


def main() -> None:
    print("[1/4] Compilando `engrama_ffi` en modo release (Rust std puro)...")
    env = os.environ.copy()
    if platform.machine() in ("x86_64", "AMD64") and "RUSTFLAGS" not in env:
        env["RUSTFLAGS"] = "-C target-cpu=native"
    subprocess.run(
        ["cargo", "build", "--release", "-p", "engrama_ffi"],
        cwd=str(ROOT),
        env=env,
        check=True,
    )

    lib_name = _lib_name()
    src = ROOT / "target" / "release" / lib_name
    dst_dir = ROOT / "python" / "engrama" / "_lib"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / lib_name
    shutil.copy2(src, dst)
    print(f"[2/4] Librería nativa copiada a {dst.relative_to(ROOT)} ({dst.stat().st_size / 1024:.1f} KB)")

    print("[3/4] Verificando símbolos C-ABI exportados...")
    cdll = ctypes.CDLL(str(dst))
    faltantes = [sym for sym in SIMBOLOS_OBLIGATORIOS if not hasattr(cdll, sym)]
    if faltantes:
        raise RuntimeError(f"Símbolos C-ABI faltantes en {lib_name}: {faltantes}")
    print(f"      {len(SIMBOLOS_OBLIGATORIOS)}/{len(SIMBOLOS_OBLIGATORIOS)} símbolos C-ABI verificados.")

    print("[4/4] Generando wheel de distribución en `dist/`...")
    dist_dir = ROOT / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    env_whl = os.environ.copy()
    env_whl["ENGRAMA_SKIP_CARGO_BUILD"] = "1"
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "--no-build-isolation", "-w", "dist"],
        cwd=str(ROOT),
        env=env_whl,
        check=True,
    )
    wheels = sorted(dist_dir.glob("engrama-*.whl"))
    print(f"[OK] Distribución generada: {[w.name for w in wheels]}")


if __name__ == "__main__":
    main()

