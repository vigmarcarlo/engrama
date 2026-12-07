"""Fase B3: Baselines de AI4I 2020 Predictive Maintenance (10,000 lecturas reales UCI).

Compara RandomForest, HistGradientBoosting y MLPClassifier en:
1. Detección binaria de fallos (desbalanceada: 3.39% fallos) -> Acc, F1-fallo, Recall-fallo, Train, Infer.
2. Escenario Zero-Day (ocultando modo de fallo PWF=3 en train) -> detección en test de PWF nunca visto.
"""

from pathlib import Path
import time
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score, recall_score
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)

DATA_PATH = Path(__file__).resolve().parent / "data" / "ai4i_splits.npz"


def main() -> None:
    d = np.load(DATA_PATH)
    x_tr, x_te = d["x_tr_std"], d["x_te_std"]
    y_tr_bin, y_te_bin = d["y_tr_bin"], d["y_te_bin"]
    y_tr_modo, y_te_modo = d["y_tr_modo"], d["y_te_modo"]

    print("\n=== Fase B3 (Parte 1): Baselines AI4I 2020 — Detección de Fallos (7k train / 3k test) ===")
    print("| Modelo | Acc | Recall Fallo | F1 Fallo | Train (ms) | Infer 3k (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")

    modelos = [
        ("RandomForest (100 árboles)", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)),
        ("HistGradientBoosting", HistGradientBoostingClassifier(random_state=42)),
        ("MLPClassifier (64, 32)", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)),
    ]

    for nombre, clf in modelos:
        t0 = time.perf_counter()
        clf.fit(x_tr, y_tr_bin)
        tr_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        preds = clf.predict(x_te)
        inf_ms = (time.perf_counter() - t1) * 1000.0

        acc = float(np.mean(preds == y_te_bin))
        rec = float(recall_score(y_te_bin, preds))
        f1 = float(f1_score(y_te_bin, preds))
        print(
            f"| {nombre:<28} | {acc*100:5.2f}% | {rec*100:6.2f}% | {f1*100:6.2f}% | "
            f"{tr_ms:8.2f} | {inf_ms:8.2f} |"
        )

    # Sub-prueba Zero-Day: ocultar completamente el modo PWF (modo=3) en train
    print("\n=== Fase B3 (Parte 2): Fallo Zero-Day (PWF=3 oculto en train) — Recall sobre PWF en test ===")
    mask_tr_sin_pwf = y_tr_modo != 3
    mask_te_pwf = y_te_modo == 3
    x_tr_no_pwf = x_tr[mask_tr_sin_pwf]
    y_tr_no_pwf = y_tr_bin[mask_tr_sin_pwf]
    x_te_pwf = x_te[mask_te_pwf]

    for nombre, clf in (
        ("RandomForest (sin PWF)", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)),
        ("HistGradientBoosting (sin PWF)", HistGradientBoostingClassifier(random_state=42)),
        ("MLPClassifier (sin PWF)", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)),
    ):
        clf.fit(x_tr_no_pwf, y_tr_no_pwf)
        p_pwf = clf.predict(x_te_pwf)
        rec_pwf = float(np.mean(p_pwf == 1))
        print(f"  - {nombre:<32}: detecta {rec_pwf*100:5.1f}% de los fallos Zero-Day PWF ({int(np.sum(p_pwf))}/{len(p_pwf)})")


if __name__ == "__main__":
    main()

