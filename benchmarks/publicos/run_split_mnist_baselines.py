"""Fase B2: Baselines de Split-MNIST (5 tareas secuenciales {0,1} -> ... -> {8,9}).

Evalúa sobre el mismo split oficial (60,000 train / 10,000 test, 14×14=196D):
1. MLPClassifier (128,) sin replay (partial_fit secuencial).
2. MLPClassifier (128,) + Experience Replay (buffer 500 imágenes).
3. MLPClassifier (128,) + Experience Replay (buffer 2,000 imágenes).
4. MLPClassifier (128,) Estático (Upper Bound con las 10 clases juntas).
"""

from pathlib import Path
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)

DATA_PATH = Path(__file__).resolve().parent / "data" / "mnist_splits.npz"
TAREAS = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9))


def _evaluar_split_mnist_mlp(buffer_size: int, nombre: str, x_tr, y_tr, x_te, y_te) -> None:
    rng = np.random.default_rng(42)
    mlp = MLPClassifier(hidden_layer_sizes=(128,), learning_rate_init=0.003, random_state=42)
    clases = np.arange(10)

    buf_x = np.empty((0, x_tr.shape[1]), dtype=np.float64)
    buf_y = np.empty((0,), dtype=np.uint8)

    matriz_r = np.zeros((5, 5), dtype=float)
    t0 = time.perf_counter()

    for t_idx, (c0, c1) in enumerate(TAREAS):
        mask = (y_tr == c0) | (y_tr == c1)
        xt_curr = x_tr[mask]
        yt_curr = y_tr[mask]

        if buffer_size > 0 and len(buf_y) > 0:
            xt = np.vstack([xt_curr, buf_x])
            yt = np.concatenate([yt_curr, buf_y])
        else:
            xt, yt = xt_curr, yt_curr

        # 3 épocas en minibatches de 256 sobre la tarea actual (+ buffer si aplica)
        for _ in range(3):
            perm = rng.permutation(len(yt))
            for start in range(0, len(yt), 256):
                sl = perm[start : start + 256]
                mlp.partial_fit(xt[sl], yt[sl], classes=clases)

        # Actualizar buffer de replay balanceado por tarea
        if buffer_size > 0:
            por_tarea = max(1, buffer_size // (t_idx + 1))
            # Reducir muestras previas y agregar muestras de la tarea actual
            if len(buf_y) > 0:
                keep = rng.choice(len(buf_y), size=min(len(buf_y), buffer_size - por_tarea), replace=False)
                buf_x, buf_y = buf_x[keep], buf_y[keep]
            add = rng.choice(len(yt_curr), size=min(len(yt_curr), por_tarea), replace=False)
            buf_x = np.vstack([buf_x, xt_curr[add]])
            buf_y = np.concatenate([buf_y, yt_curr[add]])

        # Evaluar sobre todas las tareas vistas j <= t_idx
        for j in range(t_idx + 1):
            cj0, cj1 = TAREAS[j]
            mj = (y_te == cj0) | (y_te == cj1)
            matriz_r[t_idx, j] = float(np.mean(mlp.predict(x_te[mj]) == y_te[mj]))

    train_s = time.perf_counter() - t0
    t_inf0 = time.perf_counter()
    acc_global = float(np.mean(mlp.predict(x_te) == y_te))
    infer_ms = (time.perf_counter() - t_inf0) * 1000.0

    # Average Forgetting F_5 (caída media desde el máximo histórico en T1..T4)
    olvidos = [float(np.max(matriz_r[:5, j]) - matriz_r[4, j]) for j in range(4)]
    avg_forgetting = float(np.mean(olvidos))

    print(
        f"| {nombre:<34} | {acc_global*100:5.2f}% | {avg_forgetting*100:5.2f}% | "
        f"{train_s:6.2f} s | {infer_ms:7.2f} ms |"
    )


def main() -> None:
    d = np.load(DATA_PATH)
    x_tr, y_tr = d["x_tr_14"], d["y_tr"]
    x_te, y_te = d["x_te_14"], d["y_te"]

    print("\n=== Fase B2: Baselines Split-MNIST (60k train / 10k test, 14×14=196D) ===")
    print("| Modelo | Acc Final (A₅) | Olvido (F₅) | Train (s) | Infer 10k (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: |")

    _evaluar_split_mnist_mlp(0, "MLP (128,) sin replay", x_tr, y_tr, x_te, y_te)
    _evaluar_split_mnist_mlp(500, "MLP (128,) + Replay (500)", x_tr, y_tr, x_te, y_te)
    _evaluar_split_mnist_mlp(2000, "MLP (128,) + Replay (2,000)", x_tr, y_tr, x_te, y_te)

    # Upper Bound estático (todas las 10 clases juntas)
    t0 = time.perf_counter()
    mlp_ub = MLPClassifier(hidden_layer_sizes=(128,), max_iter=30, random_state=42).fit(x_tr, y_tr)
    tr_ub = time.perf_counter() - t0
    t1 = time.perf_counter()
    acc_ub = float(np.mean(mlp_ub.predict(x_te) == y_te))
    inf_ub = (time.perf_counter() - t1) * 1000.0
    print(
        f"| {'MLP (128,) Estático (Upper Bound)':<34} | {acc_ub*100:5.2f}% | {'N/A':>6} | "
        f"{tr_ub:6.2f} s | {inf_ub:7.2f} ms |"
    )


if __name__ == "__main__":
    main()

