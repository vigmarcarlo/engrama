"""Fase S3: Baselines multi-semilla (5 semillas) en UCI Heart Disease (Cleveland, 297 pacientes)."""

from pathlib import Path
import time
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score, recall_score
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)

DATA_PATH = Path(__file__).resolve().parent / "data" / "cardio_splits.npz"
SEEDS = (0, 7, 21, 42, 99)


def _fmt(vals) -> str:
    arr = np.asarray(vals, dtype=float) * 100.0
    return f"{np.mean(arr):5.1f}% ± {np.std(arr):4.1f}%"


def main() -> None:
    d = np.load(DATA_PATH)
    print("\n=== Fase S3 (Parte 1): Baselines UCI Heart Disease (Cleveland, 5 semillas, 13 variables) ===")
    print("| Modelo | Acc | Recall Riesgo | F1 Riesgo | Train media (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: |")

    specs = [
        ("RandomForest (100 árboles)", lambda s: RandomForestClassifier(n_estimators=100, random_state=s, n_jobs=1)),
        ("HistGradientBoosting", lambda s: HistGradientBoostingClassifier(random_state=s)),
        ("MLPClassifier (32,)", lambda s: MLPClassifier(hidden_layer_sizes=(32,), max_iter=400, random_state=s)),
    ]

    for nombre, factory in specs:
        accs, recs, f1s, trs = [], [], [], []
        for s in SEEDS:
            x_tr, y_tr = d[f"x_tr_std_{s}"], d[f"y_tr_{s}"]
            x_te, y_te = d[f"x_te_std_{s}"], d[f"y_te_{s}"]
            clf = factory(s)
            t0 = time.perf_counter()
            clf.fit(x_tr, y_tr)
            trs.append((time.perf_counter() - t0) * 1000.0)
            p = clf.predict(x_te)
            accs.append(float(np.mean(p == y_te)))
            recs.append(float(recall_score(y_te, p)))
            f1s.append(float(f1_score(y_te, p)))

        print(
            f"| {nombre:<28} | {_fmt(accs)} | {_fmt(recs)} | {_fmt(f1s)} | {np.mean(trs):8.2f} ms |"
        )


if __name__ == "__main__":
    main()

