"""Prepara embeddings congelados 64D reales de CIFAR-100 (50k train / 10k test) en CPU pura.

Extrae representaciones locales no supervisadas V1(256f) + V2(128c) con `EngramaCortexV2`
(100% Rust puro, 0 GPU, 0 pesos preentrenados externos) y proyecta a 64D mediante PCA
ajustado estrictamente sobre `train` (normalizados L2) en:
    benchmarks/publicos/data/cifar100_embeddings.npz
"""

from __future__ import annotations

from pathlib import Path
import pickle
import sys
import tarfile
import time

import numpy as np
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from engrama import EngramaCortexV2  # noqa: E402


def cargar_cifar100_raw(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tgz = data_dir / "cifar-100-python.tar.gz"
    extracted = data_dir / "cifar-100-python"
    if not (extracted / "train").exists():
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(path=data_dir)

    with open(extracted / "train", "rb") as f:
        d_tr = pickle.load(f, encoding="bytes")
    with open(extracted / "test", "rb") as f:
        d_te = pickle.load(f, encoding="bytes")

    # CIFAR-100 viene como (N, 3072) en orden CHW -> convertir a HWC float32 [0, 1]
    x_tr = d_tr[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.float32) / 255.0
    y_tr = np.array(d_tr[b"fine_labels"], dtype=np.uint8)
    y_coarse = np.array(d_tr[b"coarse_labels"], dtype=np.uint8)
    x_te = d_te[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.float32) / 255.0
    y_te = np.array(d_te[b"fine_labels"], dtype=np.uint8)
    return np.ascontiguousarray(x_tr), y_tr, y_coarse, np.ascontiguousarray(x_te), y_te


def main() -> None:
    t0 = time.perf_counter()
    data_dir = ROOT / "benchmarks" / "publicos" / "data"
    x_tr, y_tr, y_coarse, x_te, y_te = cargar_cifar100_raw(data_dir)
    print(f"CIFAR-100 real cargado: train={x_tr.shape}, test={x_te.shape}, clases={len(np.unique(y_tr))}", flush=True)

    # Entrenar diccionarios locales V1+V2 (0 backprop, 0 GPU) solo sobre una muestra no supervisada de train
    # Nota: EngramaCortexV2 aprende V1 (ZCA+KMeans) y V2 (k-WTA+KMeans) de forma no supervisada
    cortex = EngramaCortexV2(
        alto=32,
        ancho=32,
        canales=3,
        n_filtros_v1=256,
        usar_v2=True,
        k_wta=24,
        n_centroides_v2=128,
        dilatacion_v2=1,
        lambda_ridge=350.0,
        usar_enrutamiento=False,
    )
    # Entrenar diccionarios V1/V2 (no supervisados) pasando las 20 superclases a CabezaResidual
    t1 = time.perf_counter()
    dim_raw = cortex.entrenar(x_tr[:10000], y_coarse[:10000], num_clases=20, flip_aug=False, hilos=0)
    print(f"Cortex V1+V2 entrenado en {time.perf_counter()-t1:.1f}s (dim_raw={dim_raw})", flush=True)

    t2 = time.perf_counter()
    f_tr = cortex.extraer_features(x_tr, hilos=0)
    f_te = cortex.extraer_features(x_te, hilos=0)
    print(f"Features extraídas (50k+10k) en {time.perf_counter()-t2:.1f}s: {f_tr.shape}", flush=True)

    # PCA 64D ajustado estrictamente en train + normalización L2
    t3 = time.perf_counter()
    pca = PCA(n_components=64, random_state=42)
    e_tr = pca.fit_transform(f_tr).astype(np.float32)
    e_te = pca.transform(f_te).astype(np.float32)
    e_tr /= np.linalg.norm(e_tr, axis=1, keepdims=True) + 1e-8
    e_te /= np.linalg.norm(e_te, axis=1, keepdims=True) + 1e-8
    print(f"PCA 64D (var explicada={pca.explained_variance_ratio_.sum()*100:.1f}%) en {time.perf_counter()-t3:.1f}s", flush=True)

    out_path = data_dir / "cifar100_embeddings.npz"
    np.savez_compressed(
        out_path,
        x_train=e_tr,
        y_train=y_tr.astype(np.int64),
        x_test=e_te,
        y_test=y_te.astype(np.int64),
    )
    print(f"[OK] Guardado {out_path} ({e_tr.shape} / {e_te.shape}) en {time.perf_counter()-t0:.1f}s totales", flush=True)


if __name__ == "__main__":
    main()

