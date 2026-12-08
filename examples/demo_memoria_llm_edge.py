"""Demostrador Autocontenido de Inicio Rápido — Arquitectura Engramática (`v0.7.1`).

Ejecuta en < 3 s en CPU pura (0 GPU, 0 descargas) demostrando:
  1. Registro de banco de precisión compartido (`PrecisionModal::Compartida`) y ahorro de RAM.
  2. Aprendizaje *one-shot* de reglas de negocio y hechos en `MemoriaContinuaLLM` (µs/hecho).
  3. Cambio de criterio sobre un mismo caso frontera con `SenalModulatoria` (`0 B` de crecimiento).
  4. Veto ontológico en cortocircuito y rechazo OOD con traza causal legible `.explicar()`.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

# Permitir ejecución tanto con el paquete instalado (`pip install .`) como desde el repo
try:
    from engrama import MemoriaContinuaLLM, MotorMultifaceta
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
    from engrama import MemoriaContinuaLLM, MotorMultifaceta


def main() -> None:
    t_inicio = time.perf_counter()
    print("=" * 84)
    print("  ENGRAMA v0.7.1 — Demo Edge: Banco Compartido + MemoriaContinuaLLM + Modulación")
    print("=" * 84)

    # -------------------------------------------------------------------------
    # 1. Banco de precisión compartido (`PrecisionModal::Compartida`)
    # -------------------------------------------------------------------------
    dim_sensor = 64
    m_sin = MotorMultifaceta(lambda_reg=0.25, umbral_cholesky=128)
    m_con = MotorMultifaceta(lambda_reg=0.25, umbral_cholesky=128)
    banco_id = m_con.registrar_banco_precision(dim=dim_sensor, lambda_reg=0.25, es_cholesky=True)

    for i in range(50):
        v = np.zeros(dim_sensor, dtype=np.float32)
        v[i % dim_sensor] = 1.0
        m_sin.aprender(i % 5, [(0, v)])
        m_con.aprender_con_banco(i % 5, [(0, v)], bancos=[banco_id], escalas=[1.0])

    ahorro_pct = (1.0 - m_con.memoria_precision_bytes / m_sin.memoria_precision_bytes) * 100.0
    print("\n[1] Banco Compartido de Precisión (50 engramas Cholesky 64D):")
    print(
        f"    Sin banco: {m_sin.memoria_precision_bytes / 1024:.1f} KB  ->  "
        f"Con banco: {m_con.memoria_precision_bytes / 1024:.1f} KB  (ahorro {ahorro_pct:.1f}%)"
    )

    # -------------------------------------------------------------------------
    # 2. Aprendizaje one-shot de hechos y reglas en MemoriaContinuaLLM
    # -------------------------------------------------------------------------
    dim_emb = 384  # Tamaño típico de embeddings congelados (ej. BGE-small / MiniLM)
    bridge = MemoriaContinuaLLM(lambda_reg=0.002, umbral_ood=0.40)

    emb_aprobar = np.zeros(dim_emb, dtype=np.float32)
    emb_aprobar[0:32] = 1.0
    emb_revisar = np.zeros(dim_emb, dtype=np.float32)
    emb_revisar[32:64] = 1.0
    emb_rechazar = np.zeros(dim_emb, dtype=np.float32)
    emb_rechazar[64:96] = 1.0

    t0 = time.perf_counter()
    bridge.aprender_hecho(emb_aprobar, "aprobar_credito", {"politica": "riesgo_bajo_v1"})
    bridge.aprender_hecho(emb_revisar, "revision_manual", {"politica": "comite_riesgo_v1"})
    bridge.aprender_hecho(emb_rechazar, "rechazar_solicitud", {"politica": "fraude_alto_v1"})
    lat_us = (time.perf_counter() - t0) * 1e6 / 3.0

    print(f"\n[2] Aprendizaje one-shot en MemoriaContinuaLLM (384D): {lat_us:.1f} µs/hecho")
    print(f"    Hechos almacenados: {bridge.num_hechos}")

    # -------------------------------------------------------------------------
    # 3. Cambio de criterio sobre un caso frontera con SenalModulatoria (0 B extra)
    # -------------------------------------------------------------------------
    caso_frontera = 0.5 * emb_aprobar + 0.5 * emb_revisar
    mem_antes = bridge._motor.memoria_precision_bytes

    dec_crec, conf_crec, _, meta_crec, traza_crec = bridge.verificar_y_recuperar_modulado(
        caso_frontera,
        contexto_id=101,  # Modo Crecimiento
        priming_etiquetas={"aprobar_credito": 0.25},
    )
    dec_aud, conf_aud, _, meta_aud, traza_aud = bridge.verificar_y_recuperar_modulado(
        caso_frontera,
        contexto_id=202,  # Modo Auditoría Conservadora
        priming_etiquetas={"revision_manual": 0.25},
    )
    delta_mem = bridge._motor.memoria_precision_bytes - mem_antes

    print(f"\n[3] Polisemia Contextual sobre el mismo caso frontera (ΔMemoria = {delta_mem} B):")
    print(f"    ctx=101 (Crecimiento) -> {dec_crec} (conf={conf_crec:.3f}, {meta_crec['politica']})")
    print(f"       traza: {traza_crec}")
    print(f"    ctx=202 (Auditoría)   -> {dec_aud} (conf={conf_aud:.3f}, {meta_aud['politica']})")
    print(f"       traza: {traza_aud}")

    # -------------------------------------------------------------------------
    # 4. Veto ontológico en cortocircuito y rechazo OOD
    # -------------------------------------------------------------------------
    # 4a. Rechazo OOD en MemoriaContinuaLLM (embedding fuera de dominio)
    emb_ood = np.zeros(dim_emb, dtype=np.float32)
    emb_ood[300:350] = 1.0
    dec_ood, conf_ood, es_ood, _, traza_ood = bridge.verificar_y_recuperar(emb_ood)

    # 4b. Veto ontológico en cortocircuito en MotorMultifaceta (regla dura de monto/riesgo)
    motor_veto = MotorMultifaceta(lambda_reg=0.25)
    motor_veto.aprender(0, [(0, np.array([10.0, 0.2, 0.1], dtype=np.float32))])
    motor_veto.agregar_invariante_umbral("tope_monto_sin_garantia", feature_idx=0, max_val=50.0)
    r_veto = motor_veto.inferir_modulado(
        [(0, np.array([120.0, 0.2, 0.1], dtype=np.float32))], contexto_id=999
    )
    traza_veto = motor_veto.explicar()

    print("\n[4] Seguridad Determinista (OOD + Veto Ontológico en Cortocircuito):")
    print(f"    Consulta OOD  -> decision={dec_ood}, es_ood={es_ood}, conf={conf_ood:.4f}")
    print(f"       traza: {traza_ood}")
    print(f"    Veto físico   -> clase={r_veto.clase_id}, es_ood={r_veto.es_ood}")
    print(f"       traza: {traza_veto}")

    assert ahorro_pct > 95.0
    assert dec_crec == "aprobar_credito" and dec_aud == "revision_manual" and delta_mem == 0
    assert dec_ood is None and es_ood
    assert r_veto.clase_id is None and 'veto="tope_monto_sin_garantia"' in traza_veto

    print(f"\n[OK] Demo completada en {time.perf_counter() - t_inicio:.3f} s (CPU pura, 0 GPU).")
    print("=" * 84)


if __name__ == "__main__":
    main()

