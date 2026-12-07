"""Fase B1: Descarga oficial de MNIST (70k) y AI4I 2020 (10k) y exportación de splits compartidos.

Genera archivos binarios (`float64` / `uint8`) en `benchmarks_publicos/data/` para que
tanto los baselines en Python (`scikit-learn`) como `engrama_core` en Rust (`v4`)
operen sobre exactamente los mismos splits sin fuga de datos.
"""

import csv
from pathlib import Path
import urllib.request

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


DATA_DIR = Path(__file__).resolve().parent / "data"
AI4I_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
)


def preparar_mnist() -> None:
    print("Descargando/cargando MNIST (mnist_784, OpenML)...")
    mnist = fetch_openml(
        "mnist_784",
        version=1,
        as_frame=False,
        parser="liac-arff",
        data_home=str(DATA_DIR / "openml_cache"),
    )
    x = mnist.data.astype(np.float64) / 255.0
    y = mnist.target.astype(np.uint8)

    # Split oficial estándar de MNIST: 60,000 train / 10,000 test
    x_tr, x_te = x[:60000], x[60000:]
    y_tr, y_te = y[:60000], y[60000:]

    # Versión 14x14 (196D) por average pooling 2x2 para máxima velocidad en CPU
    x_tr_14 = x_tr.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4)).reshape(-1, 196)
    x_te_14 = x_te.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4)).reshape(-1, 196)

    # Exportar para Python (.npz) y Rust (.bin little-endian)
    np.savez_compressed(
        DATA_DIR / "mnist_splits.npz",
        x_tr=x_tr.astype(np.float32),
        y_tr=y_tr,
        x_te=x_te.astype(np.float32),
        y_te=y_te,
        x_tr_14=x_tr_14.astype(np.float64),
        x_te_14=x_te_14.astype(np.float64),
    )
    x_tr_14.astype("<f8").tofile(DATA_DIR / "mnist_x_tr_14.bin")
    x_te_14.astype("<f8").tofile(DATA_DIR / "mnist_x_te_14.bin")
    y_tr.astype(np.uint8).tofile(DATA_DIR / "mnist_y_tr.bin")
    y_te.astype(np.uint8).tofile(DATA_DIR / "mnist_y_te.bin")
    print(
        f"MNIST listo: train={x_tr.shape} (14x14={x_tr_14.shape}), "
        f"test={x_te.shape}, clases={np.unique(y_tr).tolist()}"
    )


def preparar_ai4i() -> None:
    csv_path = DATA_DIR / "ai4i2020.csv"
    if not csv_path.exists():
        print("Descargando AI4I 2020 Predictive Maintenance (UCI)...")
        urllib.request.urlretrieve(AI4I_URL, csv_path)

    mapa_tipo = {"L": 0.0, "M": 1.0, "H": 2.0}
    xs = []
    y_bin = []
    y_modo = []

    with csv_path.open("r", encoding="utf-8") as f:
        lector = csv.DictReader(f)
        for fila in lector:
            xs.append(
                [
                    mapa_tipo[fila["Type"]],
                    float(fila["Air temperature [K]"]),
                    float(fila["Process temperature [K]"]),
                    float(fila["Rotational speed [rpm]"]),
                    float(fila["Torque [Nm]"]),
                    float(fila["Tool wear [min]"]),
                ]
            )
            fail = int(fila["Machine failure"])
            y_bin.append(fail)
            # Modo de fallo: 0=Normal, 1=TWF, 2=HDF, 3=PWF, 4=OSF, 5=RNF
            if fail == 0:
                modo = 0
            elif int(fila["HDF"]) == 1:
                modo = 2
            elif int(fila["PWF"]) == 1:
                modo = 3
            elif int(fila["OSF"]) == 1:
                modo = 4
            elif int(fila["TWF"]) == 1:
                modo = 1
            else:
                modo = 5
            y_modo.append(modo)

    x_raw = np.asarray(xs, dtype=np.float64)
    y_bin_arr = np.asarray(y_bin, dtype=np.uint8)
    y_modo_arr = np.asarray(y_modo, dtype=np.uint8)

    indices = np.arange(len(y_bin_arr))
    i_tr, i_te = train_test_split(
        indices, test_size=0.30, stratify=y_modo_arr, random_state=42
    )
    assert len(set(i_tr.tolist()).intersection(set(i_te.tolist()))) == 0

    scaler = StandardScaler().fit(x_raw[i_tr])
    x_tr_std = scaler.transform(x_raw[i_tr])
    x_te_std = scaler.transform(x_raw[i_te])

    np.savez_compressed(
        DATA_DIR / "ai4i_splits.npz",
        x_tr_raw=x_raw[i_tr],
        x_te_raw=x_raw[i_te],
        x_tr_std=x_tr_std,
        x_te_std=x_te_std,
        y_tr_bin=y_bin_arr[i_tr],
        y_te_bin=y_bin_arr[i_te],
        y_tr_modo=y_modo_arr[i_tr],
        y_te_modo=y_modo_arr[i_te],
    )

    # Exportar binarios exactos para Rust v4
    x_tr_raw = x_raw[i_tr]
    x_te_raw = x_raw[i_te]
    x_tr_raw.astype("<f8").tofile(DATA_DIR / "ai4i_x_tr_raw.bin")
    x_te_raw.astype("<f8").tofile(DATA_DIR / "ai4i_x_te_raw.bin")
    x_tr_std.astype("<f8").tofile(DATA_DIR / "ai4i_x_tr_std.bin")
    x_te_std.astype("<f8").tofile(DATA_DIR / "ai4i_x_te_std.bin")
    y_bin_arr[i_tr].tofile(DATA_DIR / "ai4i_y_tr_bin.bin")
    y_bin_arr[i_te].tofile(DATA_DIR / "ai4i_y_te_bin.bin")
    y_modo_arr[i_tr].tofile(DATA_DIR / "ai4i_y_tr_modo.bin")
    y_modo_arr[i_te].tofile(DATA_DIR / "ai4i_y_te_modo.bin")

    conteos = {int(c): int(np.sum(y_modo_arr == c)) for c in np.unique(y_modo_arr)}
    print(
        f"AI4I 2020 listo: train={x_tr_std.shape}, test={x_te_std.shape}, "
        f"fallos={int(np.sum(y_bin_arr))}/{len(y_bin_arr)} ({np.mean(y_bin_arr)*100:.2f}%), "
        f"modos={conteos}"
    )


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    preparar_mnist()
    preparar_ai4i()
    print("Fase B1 completada con verificación de cero fuga de datos.")


if __name__ == "__main__":
    main()
