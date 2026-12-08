"""Suite de integración Python + Rust para `engrama_core v0.7.0` + `engrama_cortex v0.2.0`."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from engrama import EngramaCortexV2, MemoriaContinuaLLM, MotorMultifaceta  # noqa: E402


def test_multifaceta_caida_modal_y_explicar() -> None:
    motor = MotorMultifaceta(lambda_reg=0.25, umbral_ood=0.15)
    motor.aprender(0, {0: np.array([1.0, 0.0, 0.0, 0.0]), 1: np.array([5.0, 0.0])})
    motor.aprender(1, {0: np.array([0.0, 1.0, 0.0, 0.0]), 1: np.array([0.0, 5.0])})

    # Completo
    r = motor.inferir({0: np.array([0.95, 0.05, 0.0, 0.0]), 1: np.array([4.9, 0.1])})
    assert r.clase_id == 0 and not r.es_ood

    # Caída total de modalidad 0 (zeros) -> debe recuperar clase 1 por modalidad 1
    r_drop = motor.inferir({0: np.zeros(4, dtype=np.float32), 1: np.array([0.1, 4.9])})
    assert r_drop.clase_id == 1 and not r_drop.es_ood
    traza = motor.explicar()
    assert "ausentes=[0]" in traza, f"Traza inesperada: {traza}"
    print("[OK] test_multifaceta_caida_modal_y_explicar")


def test_consolidacion_y_persistencia_v3_crc32() -> None:
    rng = np.random.default_rng(42)
    motor = MotorMultifaceta(lambda_reg=0.5, usar_ivf=True, ivf_max_celdas=8)
    for c in range(3):
        centro = np.zeros(8, dtype=np.float32)
        centro[c] = 3.0
        for _ in range(25):
            v = centro + rng.normal(0.0, 0.08, size=8).astype(np.float32)
            motor.aprender(c, [(0, v)])

    assert motor.num_engramas == 75
    res = motor.consolidar_memoria(umbral_similitud=1.8, min_soporte=2)
    assert res.tasa_compresion >= 0.60, f"Compresión insuficiente: {res}"
    assert motor.num_consolidados > 0

    with tempfile.TemporaryDirectory() as tmp:
        ruta = Path(tmp) / "modelo_v3.eng"
        motor.guardar_v3(ruta)
        cargado = MotorMultifaceta.cargar(ruta)
        assert cargado.num_engramas == motor.num_engramas

        # Simular corrupción de 1 bit en payload -> debe fallar por CRC32
        raw = bytearray(ruta.read_bytes())
        raw[36] ^= 0x01
        ruta_corrupta = Path(tmp) / "corrupto.eng"
        ruta_corrupta.write_bytes(bytes(raw))
        fallo_detectado = False
        try:
            MotorMultifaceta.cargar(ruta_corrupta)
        except ValueError:
            fallo_detectado = True
        assert fallo_detectado, "CRC32 no detectó corrupción de 1 bit"

    print(
        f"[OK] test_consolidacion_y_persistencia_v3_crc32 "
        f"(compresión={res.tasa_compresion*100:.1f}%, {res.engramas_antes}->{res.engramas_despues})"
    )


def test_llm_bridge_latencia_y_filtro_ood() -> None:
    rng = np.random.default_rng(7)
    dim = 384  # Ej. BGE-small
    bridge = MemoriaContinuaLLM(lambda_reg=0.002, umbral_ood=0.45)

    # Generar 20 hechos ortogonales y medir latencia de aprendizaje (< 1 ms)
    emb_base = []
    t0 = time.perf_counter()
    for i in range(20):
        v = np.zeros(dim, dtype=np.float32)
        v[i * 16 : (i + 1) * 16] = 1.0
        emb_base.append(v)
        bridge.aprender_hecho(v, f"politica_{i}", {"fuente": f"doc_{i}.pdf"})
    t_aprender_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    assert t_aprender_ms < 1.0, f"Latencia aprender_hecho demasiado alta: {t_aprender_ms:.3f} ms"

    # Recuperación in-domain
    q_in = emb_base[3] + rng.normal(0.0, 0.02, size=dim).astype(np.float32)
    dec, conf, es_ood, meta, traza = bridge.verificar_y_recuperar(q_in)
    assert dec == "politica_3" and not es_ood and meta["fuente"] == "doc_3.pdf"
    assert "ood=false" in traza

    # Consulta fuera de dominio (OOD) -> bloqueada
    q_ood = np.zeros(dim, dtype=np.float32)
    q_ood[350:] = 1.0
    dec_ood, conf_ood, es_ood_flag, _, _ = bridge.verificar_y_recuperar(q_ood)
    assert dec_ood is None and es_ood_flag, f"OOD no bloqueado: dec={dec_ood}, conf={conf_ood}"
    print(f"[OK] test_llm_bridge_latencia_y_filtro_ood (aprender={t_aprender_ms:.3f} ms/hecho)")


def test_cortex_v2_pipeline_sintetico() -> None:
    rng = np.random.default_rng(123)
    n_tr, n_te = 40, 20
    # 2 clases visuales sintéticas 16x16x3 claramente separables
    x_tr = rng.uniform(0.0, 0.2, size=(n_tr, 16, 16, 3)).astype(np.float32)
    y_tr = np.zeros(n_tr, dtype=np.uint8)
    for i in range(n_tr):
        if i % 2 == 0:
            x_tr[i, 2:14, 2:6, 0] = 1.0  # barra vertical roja
            y_tr[i] = 0
        else:
            x_tr[i, 2:6, 2:14, 2] = 1.0  # barra horizontal azul
            y_tr[i] = 1

    x_te = rng.uniform(0.0, 0.2, size=(n_te, 16, 16, 3)).astype(np.float32)
    y_te = np.zeros(n_te, dtype=np.uint8)
    for i in range(n_te):
        if i % 2 == 0:
            x_te[i, 2:14, 2:6, 0] = 1.0
            y_te[i] = 0
        else:
            x_te[i, 2:6, 2:14, 2] = 1.0
            y_te[i] = 1

    cortex = EngramaCortexV2(
        alto=16,
        ancho=16,
        canales=3,
        n_filtros_v1=32,
        usar_v2=True,
        k_wta=12,
        n_centroides_v2=16,
        dilatacion_v2=1,
        lambda_ridge=10.0,
        usar_enrutamiento=True,
    )
    dim_feat = cortex.entrenar(x_tr, y_tr, num_clases=2, flip_aug=False, hilos=2)
    assert dim_feat > 0
    res = cortex.evaluar(x_te, y_te, flip_tta=True, hilos=2)
    assert res.acc_estandar >= 0.90, f"Acc CortexV2 sintético baja: {res}"
    feats = cortex.extraer_features(x_te, hilos=2)
    assert feats.shape == (n_te, dim_feat)

    # Hook 5 FFI: bucle cortical-hipocampal condicional (1 pasada en caso claro, 2 en ambiguo)
    motor = MotorMultifaceta(lambda_reg=0.05, umbral_ood=0.1)
    feats_tr = cortex.extraer_features(x_tr[:6], hilos=2)
    for i in range(6):
        motor.aprender(int(y_tr[i]), [(0, feats_tr[i])])
    rb_claro = cortex.inferir_bucle(x_tr[0], motor, umbral_refinamiento=0.5, piso_priming=0.25)
    assert rb_claro.clase_id == int(y_tr[0]) and not rb_claro.hubo_refinamiento
    x_ruido = np.clip(x_te[0] * 0.25 + rng.uniform(0.0, 0.8, size=x_te[0].shape).astype(np.float32), 0.0, 1.0)
    rb_ref = cortex.inferir_bucle(x_ruido, motor, umbral_refinamiento=0.9999, piso_priming=0.25)
    assert rb_ref.hubo_refinamiento
    print(f"[OK] test_cortex_v2_pipeline_sintetico (acc={res.acc_estandar*100:.1f}%, dim={dim_feat}, bucle=OK)")


def test_hooks_modulacion_y_banco_compartido_ffi() -> None:
    # Hook 1 FFI: inferir_modulado con ganancia_modal cambiando perspectiva sin duplicar trazos
    m = MotorMultifaceta(lambda_reg=0.25, umbral_ood=0.1)
    m.aprender(0, {0: np.array([1.0, 0.0]), 1: np.array([0.0, 1.0])})
    m.aprender(1, {0: np.array([0.0, 1.0]), 1: np.array([1.0, 0.0])})
    q = {0: np.array([1.0, 0.0]), 1: np.array([1.0, 0.0])}
    r0 = m.inferir_modulado(q, contexto_id=10, ganancia_modal={0: 1.0, 1: 0.0})
    r1 = m.inferir_modulado(q, contexto_id=20, ganancia_modal={0: 0.0, 1: 1.0})
    assert r0.clase_id == 0 and r1.clase_id == 1 and m.num_engramas == 2
    assert "ctx=20" in m.explicar()

    # Hook 2 FFI: banco compartido de precisión ahorrando >95% de memoria Cholesky
    m_sin = MotorMultifaceta(umbral_cholesky=128)
    m_con = MotorMultifaceta(umbral_cholesky=128)
    bid = m_con.registrar_banco_precision(dim=64, lambda_reg=0.25, es_cholesky=True)
    for i in range(40):
        v = np.zeros(64, dtype=np.float32)
        v[i % 64] = 1.0
        m_sin.aprender(i % 4, [(0, v)])
        m_con.aprender_con_banco(i % 4, [(0, v)], bancos=[bid], escalas=[1.0])
    ahorro = 1.0 - (m_con.memoria_precision_bytes / m_sin.memoria_precision_bytes)
    assert ahorro > 0.95, f"Ahorro insuficiente: {ahorro*100:.2f}%"
    print(f"[OK] test_hooks_modulacion_y_banco_compartido_ffi (ahorro_mem={ahorro*100:.1f}%)")


if __name__ == "__main__":
    test_multifaceta_caida_modal_y_explicar()
    test_consolidacion_y_persistencia_v3_crc32()
    test_llm_bridge_latencia_y_filtro_ood()
    test_cortex_v2_pipeline_sintetico()
    test_hooks_modulacion_y_banco_compartido_ffi()
    print("\nTodos los tests de integración Python + Rust (v0.7.1/v0.2.1) pasaron al 100%.")

