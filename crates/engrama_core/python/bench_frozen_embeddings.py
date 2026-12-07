"""Benchmark Publicable: Backbone Perceptual Congelado + Engrama v6 (0 Replay, Class-IL + OOD).

Protocolo científico (100% reproducible, sin fuga de etiquetas):
  1. Entrena un Autoencoder Convolucional (PyTorch, 100% no supervisado — 0 etiquetas)
     sobre Fashion-MNIST (60k imágenes 28x28) para obtener un codificador visual congelado (64D).
  2. Extrae embeddings congelados L2-normalizados para:
       - Fashion-MNIST train (60k x 64) y test (10k x 64)
       - MNIST test (10k x 64) como prueba OOD cross-dataset
  3. Evalúa Split-Fashion-MNIST (5 tareas secuenciales {0,1} -> ... -> {8,9}, 0 replay):
       - Linear Probe (0 replay)
       - MLP (128,) (0 replay)
       - MLP (128,) + Experience Replay (500 y 2,000 embeddings)
       - Nearest Class Mean (NCM — baseline clásico de embeddings congelados, 0 replay)
       - Engrama v6 (Coseno + RBF top_k=7 + homeostasis + IVF, 0 replay)
       - MLP (128,) Estático (Upper Bound)
  4. Evalúa detección OOD cross-dataset (Fashion-MNIST ID vs. MNIST OOD):
       - AUROC de detección OOD y rechazo OOD al 95% de cobertura ID.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "benchmarks" / "publicos" / "data"
CACHE_EMB = DATA_DIR / "fashion_conv_ae64_embeddings.npz"
sys.path.insert(0, str(ROOT / "engrama_core" / "python"))

from engrama_v6 import EngramaClassifier  # noqa: E402

TAREAS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]


class ConvAutoencoder(nn.Module):
    def __init__(self, emb_dim: int = 64):
        super().__init__()
        self.enc_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),  # 14x14
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 7x7
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, emb_dim),
            nn.LayerNorm(emb_dim),
        )
        self.dec_fc = nn.Sequential(
            nn.Linear(emb_dim, 32 * 7 * 7),
            nn.ReLU(inplace=True),
        )
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc_conv(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        h = self.dec_fc(z).view(-1, 32, 7, 7)
        return self.dec_conv(h)


def load_or_extract_embeddings():
    if CACHE_EMB.exists():
        print(f"Cargando embeddings congelados en caché: {CACHE_EMB.name}")
        d = np.load(CACHE_EMB)
        return d["z_tr"], d["y_tr"], d["z_te"], d["y_te"], d["z_ood"]

    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(8)

    x_tr = np.fromfile(DATA_DIR / "fashion_x_tr_28.bin", dtype=np.float32).reshape(-1, 1, 28, 28)
    y_tr = np.fromfile(DATA_DIR / "fashion_y_tr.bin", dtype=np.uint8).astype(np.int64)
    x_te = np.fromfile(DATA_DIR / "fashion_x_te_28.bin", dtype=np.float32).reshape(-1, 1, 28, 28)
    y_te = np.fromfile(DATA_DIR / "fashion_y_te.bin", dtype=np.uint8).astype(np.int64)
    x_ood = np.fromfile(DATA_DIR / "mnist_x_te_28.bin", dtype=np.float32).reshape(-1, 1, 28, 28)

    if x_tr.max() > 1.5:
        x_tr = x_tr / 255.0
        x_te = x_te / 255.0
        x_ood = x_ood / 255.0

    print("Entrenando backbone Conv-Autoencoder (64D, 100% no supervisado, 6 épocas en CPU)...")
    model = ConvAutoencoder(emb_dim=64)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.MSELoss()

    t0 = time.perf_counter()
    bs = 256
    n = len(x_tr)
    model.train()
    for ep in range(6):
        perm = np.random.permutation(n)
        tot_loss = 0.0
        steps = 0
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            xb = torch.from_numpy(x_tr[idx])
            opt.zero_grad()
            recon = model(xb)
            loss = loss_fn(recon, xb)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            steps += 1
        print(f"  Época {ep+1}/6 | MSE recon = {tot_loss/steps:.5f}")
    print(f"Backbone congelado entrenado en {time.perf_counter() - t0:.2f}s (0 etiquetas usadas).")

    model.eval()

    def extract(arr: np.ndarray) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for i in range(0, len(arr), 1024):
                z = model.encode(torch.from_numpy(arr[i : i + 1024])).numpy().astype(np.float64)
                norms = np.linalg.norm(z, axis=1, keepdims=True)
                z = z / np.maximum(norms, 1e-12)
                outs.append(z)
        return np.vstack(outs)

    z_tr = extract(x_tr)
    z_te = extract(x_te)
    z_ood = extract(x_ood)
    np.savez_compressed(CACHE_EMB, z_tr=z_tr, y_tr=y_tr, z_te=z_te, y_te=y_te, z_ood=z_ood)
    return z_tr, y_tr, z_te, y_te, z_ood


def calc_forgetting(R: np.ndarray) -> float:
    f_vals = []
    for j in range(4):
        max_j = float(np.max(R[j:, j]))
        f_vals.append(max(0.0, max_j - float(R[4, j])))
    return float(np.mean(f_vals))


def eval_task_matrix_row(preds: np.ndarray, y_te: np.ndarray, t_idx: int, R: np.ndarray):
    for j in range(t_idx + 1):
        c0, c1 = TAREAS[j]
        mask = (y_te == c0) | (y_te == c1)
        R[t_idx, j] = accuracy_score(y_te[mask], preds[mask])


def run_split_baselines(z_tr, y_tr, z_te, y_te):
    clases_all = np.arange(10, dtype=np.int64)
    results = []

    # 1) Linear Probe (SGD, 0 replay)
    clf_lin = SGDClassifier(loss="log_loss", alpha=1e-4, random_state=42)
    R = np.zeros((5, 5))
    t0 = time.perf_counter()
    for t_idx, (c0, c1) in enumerate(TAREAS):
        m = (y_tr == c0) | (y_tr == c1)
        clf_lin.partial_fit(z_tr[m], y_tr[m], classes=clases_all)
        eval_task_matrix_row(clf_lin.predict(z_te), y_te, t_idx, R)
    tr_s = time.perf_counter() - t0
    t_inf = time.perf_counter()
    preds = clf_lin.predict(z_te)
    inf_ms = (time.perf_counter() - t_inf) * 1000.0
    results.append(("Linear Probe (SGD, 0 replay)", 0, accuracy_score(y_te, preds), calc_forgetting(R), tr_s, inf_ms, "640 params"))

    # 2) MLP (128,) sin replay y con replay (500, 2000)
    rng = np.random.default_rng(42)
    for replay_cap in (0, 500, 2000):
        mlp = MLPClassifier(hidden_layer_sizes=(128,), max_iter=1, warm_start=False, random_state=42)
        R = np.zeros((5, 5))
        buf_x, buf_y = [], []
        t0 = time.perf_counter()
        for t_idx, (c0, c1) in enumerate(TAREAS):
            m = (y_tr == c0) | (y_tr == c1)
            xt, yt = z_tr[m], y_tr[m]
            if replay_cap > 0 and buf_x:
                bx = np.vstack(buf_x)
                by = np.concatenate(buf_y)
                x_fit = np.vstack([xt, bx])
                y_fit = np.concatenate([yt, by])
            else:
                x_fit, y_fit = xt, yt
            for _ in range(3):
                perm = rng.permutation(len(y_fit))
                mlp.partial_fit(x_fit[perm], y_fit[perm], classes=clases_all)
            if replay_cap > 0:
                per_task = max(1, replay_cap // 5)
                sel = rng.choice(len(yt), size=min(per_task, len(yt)), replace=False)
                buf_x.append(xt[sel])
                buf_y.append(yt[sel])
            eval_task_matrix_row(mlp.predict(z_te), y_te, t_idx, R)
        tr_s = time.perf_counter() - t0
        t_inf = time.perf_counter()
        preds = mlp.predict(z_te)
        inf_ms = (time.perf_counter() - t_inf) * 1000.0
        name = f"MLP (128,) + Replay ({replay_cap})" if replay_cap > 0 else "MLP (128,) sin replay"
        mem = f"{replay_cap} embs" if replay_cap > 0 else "—"
        results.append((name, replay_cap, accuracy_score(y_te, preds), calc_forgetting(R), tr_s, inf_ms, mem))

    # 3) Nearest Class Mean (NCM — baseline estándar en embeddings congelados, 0 replay)
    means = np.zeros((10, z_tr.shape[1]), dtype=np.float64)
    seen = np.zeros(10, dtype=bool)
    R = np.zeros((5, 5))
    t0 = time.perf_counter()
    for t_idx, (c0, c1) in enumerate(TAREAS):
        for c in (c0, c1):
            mc = z_tr[y_tr == c].mean(axis=0)
            means[c] = mc / max(np.linalg.norm(mc), 1e-12)
            seen[c] = True
        sims = z_te @ means[seen].T
        seen_ids = np.where(seen)[0]
        eval_task_matrix_row(seen_ids[np.argmax(sims, axis=1)], y_te, t_idx, R)
    tr_s = time.perf_counter() - t0
    t_inf = time.perf_counter()
    sims = z_te @ means.T
    preds_ncm = np.argmax(sims, axis=1)
    inf_ms = (time.perf_counter() - t_inf) * 1000.0
    results.append(("Nearest Class Mean (NCM, 0 replay)", 0, accuracy_score(y_te, preds_ncm), calc_forgetting(R), tr_s, inf_ms, "10 centroides"))

    # 4) Engrama v6 (Coseno + RBF top_k=7 + homeostasis + IVF, 0 replay)
    for label, r_tr, r_inf, n_probe in [
        ("Engrama v6 Compacto (Coseno, IVF p=10)", 0.14, 0.45, 10),
        ("Engrama v6 Fino (Coseno, IVF p=10)", 0.09, 0.40, 10),
    ]:
        eng = EngramaClassifier(
            radio_train=r_tr,
            radio_infer=r_inf,
            modo_rbf=True,
            top_k=7,
            homeostasis=True,
            consolidar=True,
            metrica="coseno",
            usar_ivf=True,
            ivf_n_probe=n_probe,
            n_jobs=12,
        )
        R = np.zeros((5, 5))
        t0 = time.perf_counter()
        for t_idx, (c0, c1) in enumerate(TAREAS):
            m = (y_tr == c0) | (y_tr == c1)
            eng.partial_fit(z_tr[m], y_tr[m])
            eng.rebuild_index()
            eval_task_matrix_row(eng.predict(z_te), y_te, t_idx, R)
        tr_s = time.perf_counter() - t0
        t_inf = time.perf_counter()
        preds_eng, confs_eng, est_eng = eng.predict_with_confidence(z_te)
        inf_ms = (time.perf_counter() - t_inf) * 1000.0
        comp = len(y_tr) / max(eng.num_traces, 1)
        results.append(
            (
                label,
                0,
                accuracy_score(y_te, preds_eng),
                calc_forgetting(R),
                tr_s,
                inf_ms,
                f"{eng.num_traces} tr ({comp:.1f}x comp.)",
            )
        )
        if "Fino" in label:
            eng_best = eng

    # 5) MLP Estático (Upper Bound sobre embeddings congelados)
    t0 = time.perf_counter()
    mlp_static = MLPClassifier(hidden_layer_sizes=(128,), max_iter=30, random_state=42).fit(z_tr, y_tr)
    tr_s = time.perf_counter() - t0
    t_inf = time.perf_counter()
    preds_st = mlp_static.predict(z_te)
    inf_ms = (time.perf_counter() - t_inf) * 1000.0
    results.append(("MLP (128,) Estático (Upper Bound)", -1, accuracy_score(y_te, preds_st), float("nan"), tr_s, inf_ms, "Todo junto"))

    return results, eng_best, mlp_static, means


def eval_ood_cross_dataset(eng: EngramaClassifier, mlp_static: MLPClassifier, means: np.ndarray, z_te, z_ood):
    # Evaluar rechazo OOD calibrando el radio de resonancia de Engrama para ~95% cobertura ID
    y_ood_true = np.concatenate([np.zeros(len(z_te)), np.ones(len(z_ood))])  # 1 = OOD (MNIST)

    # 1) MLP max-softmax score (incertidumbre = 1 - max_prob)
    p_id = mlp_static.predict_proba(z_te).max(axis=1)
    p_ood = mlp_static.predict_proba(z_ood).max(axis=1)
    mlp_scores = np.concatenate([1.0 - p_id, 1.0 - p_ood])
    auroc_mlp = roc_auc_score(y_ood_true, mlp_scores)
    thr_mlp = np.quantile(1.0 - p_id, 0.95)
    rej_mlp = float(np.mean((1.0 - p_ood) > thr_mlp))

    # 2) NCM max-cosine score
    s_id = (z_te @ means.T).max(axis=1)
    s_ood = (z_ood @ means.T).max(axis=1)
    ncm_scores = np.concatenate([1.0 - s_id, 1.0 - s_ood])
    auroc_ncm = roc_auc_score(y_ood_true, ncm_scores)
    thr_ncm = np.quantile(1.0 - s_id, 0.95)
    rej_ncm = float(np.mean((1.0 - s_ood) > thr_ncm))

    # 3) Engrama v6: abstención nativa por radio (calibrando radio para ~95% cobertura ID)
    best_r = 0.25
    best_diff = 1e9
    for r in np.linspace(0.10, 0.35, 11):
        eng.radio_infer = float(r)
        _, _, est_id = eng.predict_with_confidence(z_te[:2000])
        cov = float(np.mean(est_id != 0))
        if abs(cov - 0.95) < best_diff:
            best_diff = abs(cov - 0.95)
            best_r = float(r)

    eng.radio_infer = best_r
    _, conf_id, est_id = eng.predict_with_confidence(z_te)
    _, conf_ood, est_ood = eng.predict_with_confidence(z_ood)
    cov_id = float(np.mean(est_id != 0))
    rej_eng = float(np.mean(est_ood == 0))
    # Score continuo de Engrama: 1 - conf (con 1.0 si abstiene)
    sc_id = np.where(est_id == 0, 1.0, 1.0 - conf_id)
    sc_ood = np.where(est_ood == 0, 1.0, 1.0 - conf_ood)
    auroc_eng = roc_auc_score(y_ood_true, np.concatenate([sc_id, sc_ood]))

    print("\n=== Parte 2: Detección OOD Cross-Dataset (Fashion-MNIST ID vs. MNIST OOD sobre Embeddings 64D) ===")
    print("| Modelo sobre Embeddings 64D | AUROC OOD | Rechazo MNIST OOD (a ~95% cob. ID) | Notas |")
    print("| :--- | :---: | :---: | :--- |")
    print(f"| MLP (128,) Estático (max-softmax) | {auroc_mlp:.4f} | {rej_mlp*100:5.2f}% | Requiere umbral externo |")
    print(f"| Nearest Class Mean (NCM)          | {auroc_ncm:.4f} | {rej_ncm*100:5.2f}% | Solo 1 centroide/clase |")
    print(
        f"| **Engrama v6 (Abstención nativa)**| **{auroc_eng:.4f}** | **{rej_eng*100:5.2f}%** | "
        f"Cob. ID={cov_id*100:.1f}% con radio={best_r:.3f} |"
    )


def main():
    z_tr, y_tr, z_te, y_te, z_ood = load_or_extract_embeddings()
    print(f"\n=== Parte 1: Split-Fashion-MNIST sobre Embeddings Congelados 64D (Conv-AE sin etiquetas) ===")
    results, eng_best, mlp_static, means = run_split_baselines(z_tr, y_tr, z_te, y_te)
    print("| Modelo sobre Embeddings 64D | Replay | Acc Final (A₅) | Olvido (F₅) | Train (s) | Infer 10k (ms) | Memoria |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
    for name, rep, acc, forg, tr_s, inf_ms, mem in results:
        rep_s = "Todo" if rep < 0 else str(rep)
        forg_s = "N/A" if np.isnan(forg) else f"{forg*100:5.2f}%"
        print(f"| {name:<38} | {rep_s:^6} | {acc*100:6.2f}% | {forg_s:^7} | {tr_s:6.2f} s | {inf_ms:7.2f} ms | {mem} |")

    eval_ood_cross_dataset(eng_best, mlp_static, means, z_te, z_ood)


if __name__ == "__main__":
    main()

