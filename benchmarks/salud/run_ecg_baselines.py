"""Fase S2: Baselines de Arritmias Cardíacas en ECG5000 (OpenML, 5,000 latidos reales, 140 pts, 5 clases).

Evalúa RandomForest, HistGradientBoosting y MLPClassifier en:
1. Clasificación de 5 clases (0=Normal, 1..4=Arritmias): Acc, Recall Arritmias, F1-macro, Train/Infer.
2. Arritmia Zero-Day (ocultando clase 2 en entrenamiento): qué porcentaje clasifican peligrosamente
   como 'Normal (0)' frente a detectarla como patológica.
"""

from pathlib import Path
import time
import warnings

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)

DATA_PATH = Path(__file__).resolve().parent / "data" / "ecg5000_splits.npz"


def main() -> None:
    d = np.load(DATA_PATH)
    x_tr, y_tr = d["x_tr"], d["y_tr"]
    x_te, y_te = d["x_te"], d["y_te"]

    print("\n=== Fase S2 (Parte 1): Baselines ECG5000 (3,500 train / 1,500 test, 140D, 5 clases) ===")
    print("| Modelo | Acc (5C) | F1-macro | Recall Arritmia (y>0) | Train (ms) | Infer 1.5k (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")

    modelos = [
        ("RandomForest (100 árboles)", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)),
        ("HistGradientBoosting", HistGradientBoostingClassifier(random_state=42)),
        ("MLPClassifier (64, 32)", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)),
    ]

    for nombre, clf in modelos:
        t0 = time.perf_counter()
        clf.fit(x_tr, y_tr)
        tr_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        preds = clf.predict(x_te)
        inf_ms = (time.perf_counter() - t1) * 1000.0

        acc = float(np.mean(preds == y_te))
        f1m = float(f1_score(y_te, preds, average="macro", zero_division=0))
        mask_arr = y_te > 0
        rec_arr = float(np.mean(preds[mask_arr] > 0))
        print(
            f"| {nombre:<28} | {acc*100:5.2f}% | {f1m*100:6.2f}% | {rec_arr*100:6.2f}% | "
            f"{tr_ms:8.2f} | {inf_ms:8.2f} |"
        )

    # Sub-prueba Zero-Day (One-Class): entrenar SOLO con latidos Normales (0 ejemplos de arritmia!)
    print("\n=== Fase S2 (Parte 2): Detección Zero-Day de Arritmias (entrenado SOLO con latidos Normales) ===")
    x_tr_norm = x_tr[y_tr == 0]
    iso = IsolationForest(contamination=0.05, random_state=42).fit(x_tr_norm)
    p_iso = (iso.predict(x_te) == -1).astype(int)
    rec_arr_iso = float(np.mean(p_iso[y_te == 1] == 1))
    fp_norm_iso = float(np.mean(p_iso[y_te == 0] == 1))
    acc_iso = float(np.mean(p_iso == y_te))
    print(
        f"  - IsolationForest (0 arritmias en train): Acc={acc_iso*100:5.2f}% | "
        f"Recall Arritmias Zero-Day={rec_arr_iso*100:5.2f}% | Falsas alarmas en Normal={fp_norm_iso*100:5.2f}%"
    )
    print(
        "  - Nota: RandomForest/HistGB/MLP supervisados no pueden detectar arritmias si solo existen latidos Normales en train (0% recall)."
    )


if __name__ == "__main__":
    main()
