"""Script de construcción para `engrama` usando C-ABI `cdylib` pura (sin PyO3/Maturin)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py
from setuptools.dist import Distribution

ROOT = Path(__file__).resolve().parent


def _nombre_libreria_nativa() -> str:
    sys_name = platform.system()
    if sys_name == "Darwin":
        return "libengrama_ffi.dylib"
    if sys_name == "Windows":
        return "engrama_ffi.dll"
    return "libengrama_ffi.so"


def compilar_y_copiar_ffi() -> Path:
    lib_name = _nombre_libreria_nativa()
    src = ROOT / "target" / "release" / lib_name
    dst_dir = ROOT / "python" / "engrama" / "_lib"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / lib_name

    if os.environ.get("ENGRAMA_SKIP_CARGO_BUILD") != "1":
        env = os.environ.copy()
        subprocess.run(
            ["cargo", "build", "--release", "-p", "engrama_ffi"],
            cwd=str(ROOT),
            env=env,
            check=True,
        )

    if os.environ.get("ENGRAMA_SKIP_CARGO_BUILD") == "1" and dst.exists():
        return dst

    if not src.exists():
        raise FileNotFoundError(
            f"No se encontró la librería nativa compilada en '{src}'. "
            "Verifica que Rust/Cargo esté instalado en el entorno."
        )
    shutil.copy2(src, dst)
    return dst


class BuildEngramaPy(_build_py):
    def run(self) -> None:
        compilar_y_copiar_ffi()
        super().run()


class BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True


if __name__ == "__main__":
    setup(
        cmdclass={"build_py": BuildEngramaPy},
        distclass=BinaryDistribution,
    )
