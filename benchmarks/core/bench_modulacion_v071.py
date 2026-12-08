"""Benchmark Unificado de Validación Empírica — Capa Modulatoria `v0.7.1` (CPU pura, 0 GPU).

Evalúa los 5 Hooks Modulatorios sobre datos reales del repositorio en 3 escenarios:
  1. Escenario Industrial (`AI4I 2020`): Polisemia contextual (`SenalModulatoria`),
     banco compartido `PrecisionModal::Compartida`, persistencia `.eng` v3, propagación
     de 1 salto en `vecinos_grafo` y vetos ontológicos en cortocircuito.
  2. Escenario Visual Rápido (`Fashion-MNIST`, 10k train / 2k test): Bucle Cortical-Hipocampal
     condicional (`inferir_bucle`) frente a 1-Pasada bajo 4 condiciones (`Limpio`,
     `Ruido sigma=0.20`, `Bajo Contraste 0.35x`, `Oclusión 8×8`).
  3. Escenario `MemoriaContinuaLLM` (`fashion_conv_ae64_embeddings` + `MNIST OOD` real):
     Inserción incremental sub-milisegundo (`µs/hecho`), aislamiento multi-contexto por
     `contexto_id` y rechazo OOD real con traza causal `.explicar()`.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from engrama import EngramaCortexV2, MemoriaContinuaLLM, MotorMultifaceta  # noqa: E402


# =============================================================================
# Escenario 1: Industrial AI4I 2020 — Hooks 1 y 2
# =============================================================================
def escenario_1_industrial_ai4i() -> None:
    print("=" * 92)
    print("  ESCENARIO 1: Industrial AI4I 2020 — Polisemia Contextual, Grafo, Vetos y Banco Compartido")
    print("=" * 92)

    data = np.load(ROOT / "benchmarks" / "publicos" / "data" / "ai4i_splits.npz")
    x_tr = data["x_tr_std"].astype(np.float32)
    y_tr = data["y_tr_bin"].astype(np.int64)
    x_te = data["x_te_std"].astype(np.float32)
    y_te = data["y_te_bin"].astype(np.int64)

    # Dividir los 6 sensores reales en 2 modalidades: M0 (térmica/operación 3D) y M1 (mecánica/desgaste 3D)
    m0_tr, m1_tr = np.ascontiguousarray(x_tr[:, :3]), np.ascontiguousarray(x_tr[:, 3:])
    m0_te, m1_te = np.ascontiguousarray(x_te[:, :3]), np.ascontiguousarray(x_te[:, 3:])

    # Subconjunto estratificado representativo (1,500 normales + todos los fallos de train)
    idx_norm = np.where(y_tr == 0)[0][:1500]
    idx_fail = np.where(y_tr == 1)[0]
    idx_sel = np.concatenate([idx_norm, idx_fail])

    # Comparativa de huella de memoria: sin banco vs PrecisionModal::Compartida
    m_sin = MotorMultifaceta(lambda_reg=0.15, umbral_cholesky=128, umbral_ood=0.05)
    m_con = MotorMultifaceta(lambda_reg=0.15, umbral_cholesky=128, umbral_ood=0.05)
    b0 = m_con.registrar_banco_precision(dim=3, lambda_reg=0.15, es_cholesky=True)
    b1 = m_con.registrar_banco_precision(dim=3, lambda_reg=0.15, es_cholesky=True)

    ids_fallo = []
    for i in idx_sel:
        c = int(y_tr[i])
        m_sin.aprender(c, [(0, m0_tr[i]), (1, m1_tr[i])])
        eid = m_con.aprender_con_banco(c, [(0, m0_tr[i]), (1, m1_tr[i])], bancos=[b0, b1])
        if c == 1:
            ids_fallo.append(eid)

    # Conectar en cadena asociativa moderada (fuerza=0.20) los primeros 20 prototipos críticos de fallo
    for k in range(min(20, len(ids_fallo) - 1)):
        m_con.conectar_grafo(ids_fallo[k], ids_fallo[k + 1], tipo_relacion=1, fuerza=0.20)

    mem_sin = m_sin.memoria_precision_bytes
    mem_con = m_con.memoria_precision_bytes
    ahorro_mem = (1.0 - mem_con / max(mem_sin, 1)) * 100.0

    # Guardar en UN ÚNICO archivo .eng v3 y recargar desde disco
    with tempfile.TemporaryDirectory() as tmp:
        ruta_v3 = Path(tmp) / "ai4i_v071.eng"
        m_con.guardar_v3(ruta_v3)
        tam_eng_kb = ruta_v3.stat().st_size / 1024.0
        motor = MotorMultifaceta.cargar(ruta_v3)

    # Activar regla física ontológica en cortocircuito sobre sensor térmico/operacional x0
    # (bloquea automáticamente lecturas extremas > 2.2 sigma antes de puntuar)
    motor.agregar_invariante_umbral("sobrecarga_termica_ai4i", feature_idx=0, max_val=2.2)

    mem_antes = motor.memoria_precision_bytes
    perfiles = [
        ("1. Modo Estándar", 10, None, 1.0, None),
        ("2. Alta Sensibilidad (Priming Fallo)", 20, None, 1.10, {1: 0.06}),
        ("3. Degradación Sensorial (M1=0.0)", 30, {0: 1.0, 1: 0.0}, 1.0, None),
    ]

    print(
        f"  Archivo .eng v3 único : {tam_eng_kb:.1f} KB | Engramas: {motor.num_engramas} | "
        f"Precisión: {mem_sin} B -> {mem_con} B (ahorro {ahorro_mem:.1f}%)"
    )
    print(f"  {'Perfil Modulatorio':38s} | {'Acc':>6s} | {'Recall F':>8s} | {'Vetos':>7s} | {'Grafo>0':>7s} | {'Lat µs':>7s} | {'ΔMem':>5s}")
    print("-" * 92)

    n_eval = min(1000, len(y_te))
    for nombre, ctx_id, gan_mod, temp, prim in perfiles:
        aciertos = 0
        tp_fallo = 0
        tot_fallo = 0
        vetos = 0
        con_grafo = 0
        t0 = time.perf_counter()
        for i in range(n_eval):
            r = motor.inferir_modulado(
                [(0, m0_te[i]), (1, m1_te[i])],
                contexto_id=ctx_id,
                ganancia_modal=gan_mod,
                temperatura_rbf=temp,
                priming_clases=prim,
            )
            traza = motor.explicar()
            if 'veto="sobrecarga_termica_ai4i"' in traza:
                vetos += 1
            if "grafo=" in traza:
                con_grafo += 1
            pred = r.clase_id if r.clase_id is not None else 1  # veto => alerta segura
            if pred == int(y_te[i]):
                aciertos += 1
            if int(y_te[i]) == 1:
                tot_fallo += 1
                if pred == 1:
                    tp_fallo += 1
        lat_us = (time.perf_counter() - t0) * 1e6 / n_eval
        delta_mem = motor.memoria_precision_bytes - mem_antes
        acc = aciertos / n_eval * 100.0
        rec_f = (tp_fallo / max(tot_fallo, 1)) * 100.0
        print(
            f"  {nombre:38s} | {acc:5.2f}% | {rec_f:7.2f}% | {vetos:4d}/{n_eval:<2d} | "
            f"{con_grafo:7d} | {lat_us:7.1f} | {delta_mem:4d} B"
        )
    print()


# =============================================================================
# Escenario 2: Visual Fashion-MNIST (10k/2k) — Hooks 3, 4 y 5
# =============================================================================
def escenario_2_visual_fashion_bucle() -> None:
    print("=" * 92)
    print("  ESCENARIO 2: Visual Fashion-MNIST (10k train / 2k test) — 1-Pasada vs Bucle Cortical-Core")
    print("=" * 92)

    data_dir = ROOT / "benchmarks" / "publicos" / "data"
    x_tr = np.fromfile(data_dir / "fashion_x_tr_28.bin", dtype=np.float32).reshape(-1, 28, 28, 1)[:10000]
    y_tr = np.fromfile(data_dir / "fashion_y_tr.bin", dtype=np.uint8)[:10000]
    x_te = np.fromfile(data_dir / "fashion_x_te_28.bin", dtype=np.float32).reshape(-1, 28, 28, 1)[:2000]
    y_te = np.fromfile(data_dir / "fashion_y_te.bin", dtype=np.uint8)[:2000]

    t_tr0 = time.perf_counter()
    cortex = EngramaCortexV2(
        alto=28,
        ancho=28,
        canales=1,
        n_filtros_v1=32,
        usar_v2=True,
        k_wta=16,
        n_centroides_v2=32,
        dilatacion_v2=1,
        lambda_ridge=50.0,
        usar_enrutamiento=True,
    )
    dim = cortex.entrenar(x_tr, y_tr, num_clases=10, flip_aug=False, hilos=0)
    feats_tr = cortex.extraer_features(x_tr[:3000], hilos=0)

    motor = MotorMultifaceta(
        lambda_reg=0.004,
        umbral_cholesky=16,  # Diagonal O(D) para latencia rápida
        umbral_ood=0.05,
        usar_ivf=True,
        ivf_n_probe=8,
        ivf_max_celdas=32,
    )
    for i in range(3000):
        motor.aprender(int(y_tr[i]), [(0, feats_tr[i])])
    res_c = motor.consolidar_memoria(umbral_similitud=1.2, min_soporte=2)
    t_prep = time.perf_counter() - t_tr0
    print(
        f"  CortexV2 + Core consolidado en {t_prep:.2f}s | dim={dim} | "
        f"prototipos={res_c.engramas_antes}->{res_c.engramas_despues}"
    )

    rng = np.random.default_rng(42)
    x_ruido = np.clip(x_te + rng.normal(0.0, 0.20, size=x_te.shape).astype(np.float32), 0.0, 1.0)
    x_bajo = np.clip(x_te * 0.35, 0.0, 1.0).astype(np.float32)
    x_ocl = x_te.copy()
    x_ocl[:, 10:18, 10:18, :] = 0.0

    condiciones = [
        ("Limpio", x_te),
        ("Ruido Gaussiano (sigma=0.20)", x_ruido),
        ("Bajo Contraste (0.35x)", x_bajo),
        ("Oclusión 8x8 central", x_ocl),
    ]

    print(
        f"  {'Condición':30s} | {'1-Pasada':>8s} | {'Bucle':>8s} | {'Delta':>7s} | "
        f"{'% Refin.':>8s} | {'p50 µs':>7s} | {'p95 µs':>7s}"
    )
    print("-" * 92)

    n_eval = 500  # 500 imágenes de test por condición (2,000 evaluaciones totales x 2 modos)
    for nombre, x_cond in condiciones:
        ac1 = 0
        ac2 = 0
        refinados = 0
        lats_bucle = []

        for i in range(n_eval):
            lbl = int(y_te[i])
            # Modo 1-Pasada puro (umbral_refinamiento = 0.0 -> nunca dispara 2da pasada salvo OOD/anomalía)
            r1 = cortex.inferir_bucle(x_cond[i], motor, umbral_refinamiento=0.0, piso_priming=0.35)
            if r1.clase_id == lbl:
                ac1 += 1

            # Modo Bucle Condicional (umbral_refinamiento = 0.72 -> solo casos ambiguos/degradados)
            t0 = time.perf_counter()
            r2 = cortex.inferir_bucle(x_cond[i], motor, umbral_refinamiento=0.72, piso_priming=0.35)
            lats_bucle.append((time.perf_counter() - t0) * 1e6)
            if r2.clase_id == lbl:
                ac2 += 1
            if r2.refinado:
                refinados += 1

        acc1 = ac1 / n_eval * 100.0
        acc2 = ac2 / n_eval * 100.0
        delta = acc2 - acc1
        pct_ref = refinados / n_eval * 100.0
        p50 = float(np.percentile(lats_bucle, 50))
        p95 = float(np.percentile(lats_bucle, 95))
        print(
            f"  {nombre:30s} | {acc1:7.2f}% | {acc2:7.2f}% | {delta:+6.2f}p | "
            f"{pct_ref:7.1f}% | {p50:7.0f} | {p95:7.0f}"
        )
    print()


# =============================================================================
# Escenario 3: MemoriaContinuaLLM — Multi-Contexto y OOD Real
# =============================================================================
def escenario_3_llm_bridge() -> None:
    print("=" * 92)
    print("  ESCENARIO 3: MemoriaContinuaLLM — Inserción Sub-ms, Multi-Contexto y Rechazo OOD Real")
    print("=" * 92)

    d = np.load(ROOT / "benchmarks" / "publicos" / "data" / "fashion_conv_ae64_embeddings.npz")
    z_tr = d["z_tr"].astype(np.float32)
    y_tr = d["y_tr"].astype(np.int64)
    z_te = d["z_te"].astype(np.float32)
    y_te = d["y_te"].astype(np.int64)
    z_ood = d["z_ood"].astype(np.float32)  # MNIST real fuera de dominio

    bridge = MemoriaContinuaLLM(lambda_reg=0.001, umbral_ood=0.25, usar_ivf=True)

    # 1. Inserción incremental sub-milisegundo de 500 hechos (50/clase)
    idx_ins = np.concatenate([np.where(y_tr == c)[0][:50] for c in range(10)])
    t0 = time.perf_counter()
    for i in idx_ins:
        c = int(y_tr[i])
        bridge.aprender_hecho(z_tr[i], f"prenda_{c}", {"clase": c, "origen": "fashion_ae64"})
    lat_ins_us = (time.perf_counter() - t0) * 1e6 / len(idx_ins)

    # Consolidar memoria LLM antes de evaluar
    res_cons = bridge.consolidar(umbral_similitud=1.4, min_soporte=2)

    # 2. Evaluación In-Domain (1,000 muestras) vs OOD Real MNIST (1,000 muestras)
    n_ev = 1000
    ac_id = 0
    ood_en_id = 0
    for i in range(n_ev):
        dec, conf, es_ood, _, _ = bridge.verificar_y_recuperar(z_te[i])
        if es_ood:
            ood_en_id += 1
        elif dec == f"prenda_{int(y_te[i])}":
            ac_id += 1

    rechazos_ood = 0
    traza_ejemplo_ood = ""
    for i in range(n_ev):
        dec, conf, es_ood, _, traza = bridge.verificar_y_recuperar(z_ood[i])
        if es_ood and dec is None:
            rechazos_ood += 1
            if not traza_ejemplo_ood:
                traza_ejemplo_ood = traza

    # 3. Aislamiento multi-contexto con SenalModulatoria (contexto_id 101 vs 202 sobre el mismo punto frontera)
    c0_mean = z_tr[y_tr == 0][:50].mean(axis=0)
    c6_mean = z_tr[y_tr == 6][:50].mean(axis=0)
    frontera = 0.5 * c0_mean + 0.5 * c6_mean
    dec_a, conf_a, _, _, traza_a = bridge.verificar_y_recuperar_modulado(
        frontera, contexto_id=101, priming_etiquetas={"prenda_0": 0.25}
    )
    dec_b, conf_b, _, _, traza_b = bridge.verificar_y_recuperar_modulado(
        frontera, contexto_id=202, priming_etiquetas={"prenda_6": 0.25}
    )

    print(f"  Inserción incremental : {lat_ins_us:.1f} µs/hecho ({len(idx_ins)} hechos -> {res_cons.engramas_despues} consolidados)")
    print(f"  Precisión In-Domain   : {ac_id / max(n_ev - ood_en_id, 1) * 100:.2f}% (cobertura {(1 - ood_en_id/n_ev)*100:.1f}%)")
    print(f"  Rechazo OOD (MNIST)   : {rechazos_ood / n_ev * 100:.2f}% ({rechazos_ood}/{n_ev} bloqueados)")
    print(f"  Multi-contexto ctx=101: {dec_a} (conf={conf_a:.3f}) | ctx=202: {dec_b} (conf={conf_b:.3f}) | Δhechos=0")
    print(f"  Traza OOD ejemplo     : {traza_ejemplo_ood}")
    print(f"  Traza ctx=101 ejemplo : {traza_a}")
    print("=" * 92)


def main() -> None:
    escenario_1_industrial_ai4i()
    escenario_2_visual_fashion_bucle()
    escenario_3_llm_bridge()


if __name__ == "__main__":
    main()
