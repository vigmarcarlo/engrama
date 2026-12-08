"""Benchmark CA-3: Consolidación Nocturna en Aprendizaje Continuo (`Split-CIFAR100`, 20 tareas, 0 replay).

Protocolo:
  - 100 clases repartidas en 20 tareas incrementales de 5 clases cada una (`0` replay).
  - Si existe `benchmarks/publicos/data/cifar100_embeddings.npz` (o `cifar100_x_tr_32.bin`),
    usa los datos reales de CIFAR-100; en caso contrario genera un benchmark determinista
    de 100 clases / 20 tareas con estructura intra-clase realista (embeddings 64D).
  - Mide precisión final sobre las 100 clases antes y después de `.consolidar_memoria()`.

Criterio CA-3 obligatorio:
  - Reducción >= 60.0% en el número de prototipos.
  - Pérdida de precisión < 1.0% respecto a la memoria episódica sin consolidar.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from engrama import MotorMultifaceta  # noqa: E402


def cargar_split_cifar100() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    npz = ROOT / "benchmarks" / "publicos" / "data" / "cifar100_embeddings.npz"
    if npz.exists():
        d = np.load(npz)
        return (
            d["x_train"].astype(np.float32),
            d["y_train"].astype(np.int64),
            d["x_test"].astype(np.float32),
            d["y_test"].astype(np.int64),
            "CIFAR-100 embeddings reales",
        )

    # Benchmark determinista 100 clases (20 tareas x 5 clases), 64D normalizados
    rng = np.random.default_rng(100)
    n_clases, dim = 100, 64
    n_tr_c, n_te_c = 50, 20  # 5,000 train / 2,000 test
    centros = rng.normal(0.0, 1.0, size=(n_clases, dim)).astype(np.float32)
    centros /= np.linalg.norm(centros, axis=1, keepdims=True) + 1e-8

    x_tr, y_tr, x_te, y_te = [], [], [], []
    for c in range(n_clases):
        # 2 sub-modos por clase para simular variabilidad visual intra-clase
        sub1 = centros[c] + rng.normal(0.0, 0.08, size=dim).astype(np.float32)
        sub2 = centros[c] + rng.normal(0.0, 0.08, size=dim).astype(np.float32)
        tr_1 = sub1 + rng.normal(0.0, 0.14, size=(n_tr_c // 2, dim)).astype(np.float32)
        tr_2 = sub2 + rng.normal(0.0, 0.14, size=(n_tr_c - n_tr_c // 2, dim)).astype(np.float32)
        te_1 = sub1 + rng.normal(0.0, 0.14, size=(n_te_c // 2, dim)).astype(np.float32)
        te_2 = sub2 + rng.normal(0.0, 0.14, size=(n_te_c - n_te_c // 2, dim)).astype(np.float32)
        x_tr.append(np.vstack([tr_1, tr_2]))
        y_tr.append(np.full(n_tr_c, c, dtype=np.int64))
        x_te.append(np.vstack([te_1, te_2]))
        y_te.append(np.full(n_te_c, c, dtype=np.int64))

    return (
        np.ascontiguousarray(np.vstack(x_tr), dtype=np.float32),
        np.concatenate(y_tr),
        np.ascontiguousarray(np.vstack(x_te), dtype=np.float32),
        np.concatenate(y_te),
        "Split-CIFAR100 sintético (100 clases, 20 tareas, 64D)",
    )


def main() -> None:
    x_tr, y_tr, x_te, y_te, fuente = cargar_split_cifar100()
    motor = MotorMultifaceta(
        lambda_reg=0.05,
        umbral_cholesky=16,  # Diagonal O(D) para consolidación rápida en 100 clases
        umbral_ood=0.0,
        usar_ivf=True,
        ivf_n_probe=16,
        ivf_max_celdas=32,
    )

    t0 = time.perf_counter()
    # Aprendizaje incremental en 20 tareas (5 clases por tarea, 0 replay)
    for tarea in range(20):
        c_ini, c_fin = tarea * 5, (tarea + 1) * 5
        mask = (y_tr >= c_ini) & (y_tr < c_fin)
        idx = np.where(mask)[0]
        for i in idx:
            motor.aprender(int(y_tr[i]), [(0, x_tr[i])])
    t_cil = time.perf_counter() - t0

    # Evaluar ANTES de consolidar
    n_antes = motor.num_engramas
    pred_antes, _, _ = motor.inferir_lote([0], [x_te])
    acc_antes = float(np.mean(pred_antes == y_te))

    # Consolidación nocturna Welford + poda IVF
    t_c0 = time.perf_counter()
    res = motor.consolidar_memoria(umbral_similitud=1.6, min_soporte=2)
    t_cons = time.perf_counter() - t_c0

    # Evaluar DESPUÉS de consolidar
    pred_despues, _, _ = motor.inferir_lote([0], [x_te])
    acc_despues = float(np.mean(pred_despues == y_te))
    perdida_pts = (acc_antes - acc_despues) * 100.0

    print("=" * 80)
    print(f"  CA-3: Consolidación Nocturna CIL — {fuente}")
    print("=" * 80)
    print(f"  20 tareas (0 replay)  : {t_cil:.2f} s | Prototipos antes: {n_antes}")
    print(f"  Consolidación Welford : {t_cons:.3f} s | Prototipos después: {res.engramas_despues}")
    print(f"  Compresión lograda    : {res.tasa_compresion * 100:.2f}% ({res.esquemas_creados} esquemas)")
    print(f"  Acc 100 clases ANTES  : {acc_antes * 100:.2f}%")
    print(f"  Acc 100 clases DESPUÉS: {acc_despues * 100:.2f}% (delta: {acc_despues*100 - acc_antes*100:+.2f} pts)")
    print("=" * 80)

    assert res.tasa_compresion >= 0.60, f"CA-3 FALLÓ compresión: {res.tasa_compresion*100:.2f}% (< 60%)"
    assert perdida_pts < 1.0, f"CA-3 FALLÓ pérdida precisión: {perdida_pts:.2f} pts (>= 1.0%)"
    print("  [PASS] CA-3 CUMPLIDO (>= 60% compresión con pérdida < 1.0%)")


if __name__ == "__main__":
    main()

