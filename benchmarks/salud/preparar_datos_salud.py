"""Fase S1: Descarga oficial de ECG5000 (OpenML) y UCI Heart Disease (Cleveland).

Exporta splits limpios sin fuga (train ∩ test = ∅) en formato binario para Rust v4
y `.npz` para los baselines de scikit-learn.
"""

from pathlib import Path
import urllib.request

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


DATA_DIR = Path(__file__).resolve().parent / "data"
ECG5000_URL = "http://storage.googleapis.com/download.tensorflow.org/data/ecg.csv"
CLEVELAND_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
)
SEEDS = (0, 7, 21, 42, 99)


def preparar_ecg5000() -> None:
    csv_path = DATA_DIR / "ecg5000.csv"
    if not csv_path.exists():
        print("Descargando ECG5000 oficial (TensorFlow / BIDMC mirror)...")
        urllib.request.urlretrieve(ECG5000_URL, csv_path)

    raw = np.loadtxt(csv_path, delimiter=",", dtype=np.float64)
    x = raw[:, :140]
    # En ecg.csv: 1.0 = Normal, 0.0 = Arritmia -> invertimos a 0 = Normal, 1 = Arritmia
    y = (raw[:, 140] < 0.5).astype(np.uint8)

    indices = np.arange(len(y))
    i_tr, i_te = train_test_split(
        indices, test_size=0.30, stratify=y, random_state=42
    )
    assert len(set(i_tr.tolist()).intersection(set(i_te.tolist()))) == 0

    x_tr, y_tr = x[i_tr], y[i_tr]
    x_te, y_te = x[i_te], y[i_te]

    np.savez_compressed(
        DATA_DIR / "ecg5000_splits.npz",
        x_tr=x_tr,
        y_tr=y_tr,
        x_te=x_te,
        y_te=y_te,
    )
    x_tr.astype("<f8").tofile(DATA_DIR / "ecg_x_tr.bin")
    x_te.astype("<f8").tofile(DATA_DIR / "ecg_x_te.bin")
    y_tr.astype(np.uint8).tofile(DATA_DIR / "ecg_y_tr.bin")
    y_te.astype(np.uint8).tofile(DATA_DIR / "ecg_y_te.bin")

    conteos = {int(c): int(np.sum(y == c)) for c in np.unique(y)}
    print(
        f"ECG5000 listo: train={x_tr.shape}, test={x_te.shape}, clases(0=Normal, 1=Arritmia)={conteos}"
    )


def preparar_cleveland() -> None:
    csv_path = DATA_DIR / "processed.cleveland.data"
    if not csv_path.exists():
        print("Descargando UCI Heart Disease (Cleveland)...")
        urllib.request.urlretrieve(CLEVELAND_URL, csv_path)

    xs = []
    ys = []
    with csv_path.open("r", encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if not linea or "?" in linea:
                continue  # Excluir filas con valores faltantes ('?') limpiamente
            partes = linea.split(",")
            if len(partes) != 14:
                continue
            xs.append([float(v) for v in partes[:13]])
            # 0 = sano, 1..4 = enfermedad cardíaca presente -> binario 0/1
            ys.append(1 if int(float(partes[13])) > 0 else 0)

    x_raw = np.asarray(xs, dtype=np.float64)
    y_bin = np.asarray(ys, dtype=np.uint8)
    indices = np.arange(len(y_bin))

    # Guardar 5 splits deterministas (0, 7, 21, 42, 99) para auditoría multi-semilla
    paquete = {"x_raw": x_raw, "y_bin": y_bin}
    for s in SEEDS:
        i_tr, i_te = train_test_split(
            indices, test_size=0.30, stratify=y_bin, random_state=s
        )
        assert len(set(i_tr.tolist()).intersection(set(i_te.tolist()))) == 0
        scaler = StandardScaler().fit(x_raw[i_tr])
        x_tr_std = scaler.transform(x_raw[i_tr])
        x_te_std = scaler.transform(x_raw[i_te])

        paquete[f"x_tr_std_{s}"] = x_tr_std
        paquete[f"x_te_std_{s}"] = x_te_std
        paquete[f"x_te_raw_{s}"] = x_raw[i_te]
        paquete[f"y_tr_{s}"] = y_bin[i_tr]
        paquete[f"y_te_{s}"] = y_bin[i_te]

        # Exportar binarios por semilla para Rust v4
        x_tr_std.astype("<f8").tofile(DATA_DIR / f"cardio_x_tr_std_{s}.bin")
        x_te_std.astype("<f8").tofile(DATA_DIR / f"cardio_x_te_std_{s}.bin")
        x_raw[i_te].astype("<f8").tofile(DATA_DIR / f"cardio_x_te_raw_{s}.bin")
        y_bin[i_tr].astype(np.uint8).tofile(DATA_DIR / f"cardio_y_tr_{s}.bin")
        y_bin[i_te].astype(np.uint8).tofile(DATA_DIR / f"cardio_y_te_{s}.bin")

    np.savez_compressed(DATA_DIR / "cardio_splits.npz", **paquete)
    print(
        f"UCI Heart Disease (Cleveland) listo: total={x_raw.shape} "
        f"(positivos={int(np.sum(y_bin))}/{len(y_bin)} = {np.mean(y_bin)*100:.1f}%), 5 semillas exportadas."
    )


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    preparar_ecg5000()
    preparar_cleveland()
    print("Fase S1 completada sin fuga de datos.")


if __name__ == "__main__":
    main()
