"""Benchmark CA-2: Ablación `V1` vs `V1 + CapaV2Dispersa (k-WTA) + Enrutamiento` en `CIFAR-10`.

Baseline oficial `engrama_cortex v0.2.1` (escala única `V1(512f, paso=1, L2-ZCA)` + `CapaV2Dispersa(256c)`
+ `EnrutamientoGeometrico::modular_logits` + `Hellinger` + `CG-Ridge` matricial-libre, `50k×1` train / `10k` test):
  - Resultado verificado: `74.32%` estándar / `75.31%` Flip TTA (`ridge = 15.64 s`, `Train = 156.9 s`, `RAM = 3.20 GB`, `0` GPU).

Variables opcionales de entorno:
  - `CORTEX_N_TRAIN`  (defecto: 50000)
  - `CORTEX_N_TEST`   (defecto: 10000)
  - `CORTEX_V1`       (defecto: 512)
  - `CORTEX_V2`       (defecto: 256)
  - `CORTEX_FLIP_AUG` (defecto: 0 -> 50k×1 vistas)
  - `CORTEX_SOLO_V2`  (defecto: 1 -> corre configuración oficial V1+V2)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from engrama import EngramaCortexV2  # noqa: E402


def pico_ram_gb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                kb = float(line.split()[1])
                return kb / (1024.0 * 1024.0)
    except OSError:
        pass
    return 0.0


def cargar_cifar10(n_train: int, n_test: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data_dir = ROOT / "benchmarks" / "publicos" / "data"
    x_tr = np.fromfile(data_dir / "cifar10_x_tr_32.bin", dtype=np.float32).reshape(-1, 32, 32, 3)
    y_tr = np.fromfile(data_dir / "cifar10_y_tr.bin", dtype=np.uint8)
    x_te = np.fromfile(data_dir / "cifar10_x_te_32.bin", dtype=np.float32).reshape(-1, 32, 32, 3)
    y_te = np.fromfile(data_dir / "cifar10_y_te.bin", dtype=np.uint8)
    return (
        np.ascontiguousarray(x_tr[:n_train]),
        np.ascontiguousarray(y_tr[:n_train]),
        np.ascontiguousarray(x_te[:n_test]),
        np.ascontiguousarray(y_te[:n_test]),
    )


def correr_config(
    nombre: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    n_v1: int,
    usar_v2: bool,
    n_v2: int,
    lambda_ridge: float,
    flip_aug: bool = True,
) -> tuple[float, float, float]:
    cortex = EngramaCortexV2(
        alto=32,
        ancho=32,
        canales=3,
        n_filtros_v1=n_v1,
        usar_v2=usar_v2,
        k_wta=24,
        n_centroides_v2=n_v2,
        dilatacion_v2=1,
        lambda_ridge=lambda_ridge,
        usar_enrutamiento=usar_v2,
    )
    t0 = time.perf_counter()
    dim = cortex.entrenar(x_tr, y_tr, num_clases=10, flip_aug=flip_aug, hilos=0)
    t_train = time.perf_counter() - t0
    res = cortex.evaluar(x_te, y_te, flip_tta=True, hilos=0)
    ram = pico_ram_gb()
    print(
        f"  [{nombre:28s}] dim={dim:5d} | Acc={res.acc_estandar*100:5.2f}% "
        f"| TTA={res.acc_tta*100:5.2f}% | Train={t_train:5.1f}s | RAM={ram:.2f} GB"
    )
    return res.acc_estandar, res.acc_tta, t_train


def main() -> None:
    n_train = int(os.environ.get("CORTEX_N_TRAIN", "50000"))
    n_test = int(os.environ.get("CORTEX_N_TEST", "10000"))
    n_v1 = int(os.environ.get("CORTEX_V1", "512"))
    n_v2 = int(os.environ.get("CORTEX_V2", "256"))
    solo_v2 = os.environ.get("CORTEX_SOLO_V2", "1") == "1"
    flip_aug = os.environ.get("CORTEX_FLIP_AUG", "0") == "1"

    x_tr, y_tr, x_te, y_te = cargar_cifar10(n_train, n_test)
    mult_str = "×2" if flip_aug else "×1"
    print("=" * 92)
    print(f"  CA-2: Ablación CIFAR-10 ({n_train}{mult_str} train / {n_test} test, CPU pura, 0 GPU, 0 backprop)")
    print("=" * 92)

    if not solo_v2:
        correr_config(
            f"Solo V1 ({min(n_v1, 256)}f)",
            x_tr,
            y_tr,
            x_te,
            y_te,
            n_v1=min(n_v1, 256),
            usar_v2=False,
            n_v2=0,
            lambda_ridge=250.0,
            flip_aug=flip_aug,
        )

    acc_std, acc_tta, t_train = correr_config(
        f"V1({n_v1}f)+V2({n_v2}c)+Enrut",
        x_tr,
        y_tr,
        x_te,
        y_te,
        n_v1=n_v1,
        usar_v2=True,
        n_v2=n_v2,
        lambda_ridge=450.0,
        flip_aug=flip_aug,
    )
    ram = pico_ram_gb()
    print("=" * 92)
    print(f"  Resumen V1+V2 -> Estándar: {acc_std*100:.2f}% | Flip TTA: {acc_tta*100:.2f}% | Train: {t_train:.1f}s | RAM pico: {ram:.2f} GB")
    print("=" * 92)


if __name__ == "__main__":
    main()

