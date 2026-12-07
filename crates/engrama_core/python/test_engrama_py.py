"""Suite de verificación y benchmark de `engrama_v6` desde Python (zero-copy NumPy -> Rust cdylib)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits, make_regression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engrama_v6 import (  # noqa: E402
    ESTADO_ABSTENCION,
    EngramaClassifier,
    EngramaRegressor,
)


def test_clasificacion_continua_digits():
    digits = load_digits()
    X_tr, X_te, y_tr, y_te = train_test_split(
        digits.data, digits.target, test_size=0.3, random_state=42, stratify=digits.target
    )
    sc = StandardScaler().fit(X_tr)
    X_tr = sc.transform(X_tr)
    X_te = sc.transform(X_te)

    # Class-Incremental: {0..4} -> {5..9} sin replay
    m1 = y_tr < 5
    m2 = y_tr >= 5

    clf = EngramaClassifier(
        radio_train=4.5,
        radio_infer=12.0,
        top_k=7,
        homeostasis=True,
        consolidar=True,
        usar_ivf=True,
        n_jobs=8,
    )
    t0 = time.perf_counter()
    clf.partial_fit(X_tr[m1], y_tr[m1])
    acc_t1_antes = accuracy_score(y_te[y_te < 5], clf.predict(X_te[y_te < 5]))

    clf.partial_fit(X_tr[m2], y_tr[m2])
    tr_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    preds, confs, estados = clf.predict_with_confidence(X_te, n_jobs=8)
    inf_ms = (time.perf_counter() - t1) * 1000.0

    acc_total = accuracy_score(y_te, preds)
    acc_t1_despues = accuracy_score(y_te[y_te < 5], preds[y_te < 5])
    olvido = max(0.0, acc_t1_antes - acc_t1_despues)

    # Verificar detección OOD en muestra extrema
    ood_x = np.full((3, X_te.shape[1]), 50.0, dtype=np.float64)
    p_ood, c_ood, e_ood = clf.predict_with_confidence(ood_x)
    assert np.all(e_ood == ESTADO_ABSTENCION)
    assert np.all(p_ood == -1)
    assert np.all(c_ood == 0.0)
    assert acc_total > 0.92, f"Acc Digits inesperadamente baja: {acc_total:.4f}"

    print(
        f"[OK] Digits Class-Incremental (0 replay): Acc={acc_total*100:.2f}% | "
        f"Olvido={olvido*100:.2f}% | Trazos={clf.num_traces} | "
        f"Train={tr_ms:.2f}ms | Infer={inf_ms:.2f}ms | Conf media={confs.mean():.3f}"
    )


def test_regresion_residual_mahalanobis_vs_ridge():
    rng = np.random.default_rng(42)
    n = 600
    # 5 columnas colineales + 2 ortogonales + 3 ruido, con tendencia lineal + interacción no lineal
    x0 = rng.normal(0, 1.2, size=n)
    x1 = rng.normal(0, 1.2, size=n)
    x2 = rng.normal(0, 1.2, size=n)
    cols = [x0 + rng.normal(0, 0.05, size=n) for _ in range(5)]
    cols += [x1, x2] + [rng.normal(0, 1.0, size=n) for _ in range(3)]
    X = np.column_stack(cols)
    y = 100.0 + 12.0 * x0 + 10.0 * x1 - 6.0 * x2 + 7.5 * (x0 * x1) + rng.normal(0, 2.5, size=n)

    rkf = RepeatedKFold(n_splits=5, n_repeats=2, random_state=42)
    r2_ridge, r2_v5_plano, r2_v6_res, r2_hgb = [], [], [], []
    t_v6_total = 0.0

    for tr_idx, te_idx in rkf.split(X):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        # 1) Ridge
        ridge = Ridge(alpha=10.0).fit(X_tr, y_tr)
        r2_ridge.append(r2_score(y_te, ridge.predict(X_te)))

        # 2) Engrama RBF plano (sin Mahalanobis ni Residual)
        e_plano = EngramaRegressor(
            radio_train=0.5,
            radio_infer=12.0,
            top_k=15,
            modo_residual=False,
            usar_mahalanobis=False,
            consolidar=False,
        ).fit(X_tr, y_tr)
        p_pl = e_plano.predict(X_te)
        p_pl = np.where(np.isnan(p_pl), y_tr.mean(), p_pl)
        r2_v5_plano.append(r2_score(y_te, p_pl))

        # 3) Engrama v6 Residual + Mahalanobis + Compuerta OOD
        t0 = time.perf_counter()
        e_v6 = EngramaRegressor(
            radio_train=0.5,
            radio_infer=8.0,
            top_k=15,
            modo_residual=True,
            escala_ood=0.6,
            usar_mahalanobis=True,
            lambda_cov=0.05,
            piso_isotropico=0.15,
            lambda_ridge=10.0,
            consolidar=False,
            n_jobs=8,
        ).fit(X_tr, y_tr)
        p_v6 = e_v6.predict(X_te)
        t_v6_total += (time.perf_counter() - t0) * 1000.0
        r2_v6_res.append(r2_score(y_te, p_v6))

        # 4) HistGradientBoostingRegressor
        hgb = HistGradientBoostingRegressor(random_state=42).fit(X_tr, y_tr)
        r2_hgb.append(r2_score(y_te, hgb.predict(X_te)))

    m_ridge = float(np.mean(r2_ridge))
    m_plano = float(np.mean(r2_v5_plano))
    m_v6 = float(np.mean(r2_v6_res))
    m_hgb = float(np.mean(r2_hgb))

    print(
        f"[OK] Regresión Colineal+NoLineal (RepeatedKFold 5×2):\n"
        f"     Ridge={m_ridge:.4f} | Engrama RBF plano={m_plano:.4f} | "
        f"HistGB={m_hgb:.4f} | Engrama v6 Residual+Mahalanobis={m_v6:.4f} "
        f"({t_v6_total/10.0:.2f} ms/fold)"
    )
    assert m_v6 > m_ridge + 0.10, f"v6 debe superar a Ridge: {m_v6:.4f} vs {m_ridge:.4f}"
    assert m_v6 > m_plano + 0.10, f"v6 debe superar a RBF plano: {m_v6:.4f} vs {m_plano:.4f}"


if __name__ == "__main__":
    test_clasificacion_continua_digits()
    test_regresion_residual_mahalanobis_vs_ridge()
    print("Todos los tests de engrama_v6 (Python -> Rust cdylib) pasaron correctamente.")

