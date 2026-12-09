# Arquitectura Engramática (`engrama_core v0.8.0` + `engrama_cortex v0.3.0`)

Motor cognitivo-relacional determinista **100% Rust puro** (`faer` + `matrixmultiply` + `rayon`, sin enlaces C/Fortran del SO, **`0` GPU / `0` VRAM**, **`0` *backpropagation* global**) con puente C-ABI *zero-copy* y SDK Python (`numpy` como única dependencia de runtime).

Diseñado para **aprendizaje continuo sin *replay***, **fusión multimodal robusta ante caída sensorial**, **detección OOD / *Zero-Day***, **modulación contextual en inferencia sin mutar la memoria base** y **trazabilidad causal completa (`.explicar()`)**.

---

## Arquitectura del Workspace

```text
Engrama/
├── Cargo.toml                  # Workspace Rust unificado (100% Rust puro)
├── pyproject.toml / setup.py   # Empaquetado Python (C-ABI cdylib pura, solo numpy)
├── crates/
│   ├── engrama_core/           # v0.8.0: MotorMultifaceta, faer Cholesky, Welford+rayon, .eng v3 + CRC32, 5 Hooks
│   ├── engrama_cortex/         # v0.3.0: CapaV1 SGEMM, CapaV2Dispersa (k-WTA), Enrutamiento, CG-Ridge SGEMM
│   └── engrama_ffi/            # v0.8.0: Interfaz C-ABI zero-copy unificada (cdylib + rayon)
├── python/engrama/             # SDK Python (core.py, cortex.py, llm_bridge.py)
├── examples/                   # Demostrador autocontenido (< 3 s en CPU)
├── benchmarks/                 # Benchmarks reproducibles (core/, cortex/, publicos/, salud/)
├── scripts/build_dist.py       # Compilación release + verificación C-ABI + wheel (.whl)
├── tests/test_v07_v02.py       # Suite de integración Python + Rust
└── docs/                       # api_referencia.md, specs/, reportes/, paper/
```

---

## Instalación Rápida

### Opción A — Paquete Python instalable (`pip`)
```bash
# Compila automáticamente engrama_ffi en release e instala el paquete `engrama`
pip install . --no-build-isolation

# O generar wheel redistribuible en dist/ con verificación de símbolos C-ABI
python3 scripts/build_dist.py
```

### Opción B — Desarrollo directo en Rust + Python
```bash
# 1. Compilar librería nativa (con instrucciones nativas AVX2/FMA en x86_64)
RUSTFLAGS="-C target-cpu=native" cargo build --release -p engrama_ffi

# 2. Verificar suite completa (35 tests Rust + 5 tests Python-FFI)
cargo test --workspace
python3 tests/test_v07_v02.py

# 3. Ejecutar demo de inicio rápido (< 3 s en CPU)
python3 examples/demo_memoria_llm_edge.py
```

---

## Ejemplos Mínimos de Uso

### 1. `MotorMultifaceta`: Banco Compartido, `SenalModulatoria`, Vetos y `.eng` v3
```python
import numpy as np
from engrama import MotorMultifaceta

motor = MotorMultifaceta(lambda_reg=0.25, umbral_cholesky=128)
banco_m0 = motor.registrar_banco_precision(dim=4, lambda_reg=0.25, es_cholesky=True)
banco_m1 = motor.registrar_banco_precision(dim=2, lambda_reg=0.25, es_cholesky=True)

id0 = motor.aprender_con_banco(0, {0: np.array([1, 0, 0, 0]), 1: np.array([0, 1])}, bancos=[banco_m0, banco_m1])
id1 = motor.aprender_con_banco(1, {0: np.array([0, 1, 0, 0]), 1: np.array([1, 0])}, bancos=[banco_m0, banco_m1])
motor.conectar_grafo(id0, id1, tipo_relacion=1, fuerza=0.5)
motor.agregar_invariante_umbral("limite_sensor_x0", feature_idx=0, max_val=2.0)

# Cambio de perspectiva contextual con 0 bytes adicionales
q = {0: np.array([1, 0, 0, 0]), 1: np.array([1, 0])}
r_ctx1 = motor.inferir_modulado(q, contexto_id=10, ganancia_modal={0: 1.0, 1: 0.0})
r_ctx2 = motor.inferir_modulado(q, contexto_id=20, ganancia_modal={0: 0.0, 1: 1.0})
print(r_ctx1.clase_id, r_ctx2.clase_id, "|", motor.explicar())

motor.guardar_v3("modelo.eng")
motor_recargado = MotorMultifaceta.cargar("modelo.eng")  # verifica CRC32
```

### 2. `MemoriaContinuaLLM`: Aprendizaje Sub-Milisegundo + Filtro OOD Auditable
```python
import numpy as np
from engrama import MemoriaContinuaLLM

bridge = MemoriaContinuaLLM(lambda_reg=0.002, umbral_ood=0.45)
emb = np.zeros(384, dtype=np.float32); emb[:16] = 1.0
bridge.aprender_hecho(emb, "politica_reembolso", {"doc": "manual_v2.pdf"})  # ~21-40 µs

decision, conf, es_ood, meta, traza = bridge.verificar_y_recuperar(emb)
print(decision, conf, es_ood, meta, traza)
```

### 3. `EngramaCortexV2`: Bucle Cortical-Hipocampal Condicional (`inferir_bucle`)
```python
import numpy as np
from engrama import EngramaCortexV2, MotorMultifaceta

cortex = EngramaCortexV2(alto=28, ancho=28, canales=1, n_filtros_v1=32, usar_v2=True, n_centroides_v2=32)
cortex.entrenar(x_train, y_train, num_clases=10, flip_aug=False)
feats = cortex.extraer_features(x_train[:1000])

motor = MotorMultifaceta(lambda_reg=0.004, umbral_cholesky=16)
for i in range(len(feats)):
    motor.aprender(int(y_train[i]), [(0, feats[i])])
motor.consolidar_memoria(umbral_similitud=1.2, min_soporte=2)

# 1 pasada rápida en casos claros; 2da pasada focalizada ante ruido/oclusión
res = cortex.inferir_bucle(x_test[0], motor, umbral_refinamiento=0.72, piso_priming=0.35)
print(res.clase_id, res.confianza, res.refinado, res.delta_confianza)
```

---

## Benchmarks Reales Verificados (`0` GPU, CPU pura)

| Benchmark / Escenario | Resultado Principal | Eficiencia / Memoria | Comando de Reproducción |
| :--- | :--- | :--- | :--- |
| **Split-MNIST (CIL, 0 replay)** | **`96.06%`** (`2.68%` olvido) | `445.8 ms` con IVF | `cargo run --release -p engrama_core --example bench_split_mnist` |
| **AI4I 2020 (Industrial + Zero-Day)** | **`79.26%` F1** · **`100%`** Zero-Day | `9.89 µs/lectura` | `cargo run --release -p engrama_core --example bench_ai4i` |
| **ECG5000 (140D, Coseno, 1 hilo)** | **`99.19%`** selectiva (`99.04%` F1) | `43.39 µs/latido` | `cargo run --release -p engrama_core --example bench_ecg_arritmias` |
| **CA-3: Split-CIFAR100 real (20 tareas, 100 clases, 64D Cortex)** | **`27.12%` → `23.61%`** (`+7.14 pts` vs NCM `16.47%`) · **`70.90%` compresión** | `0.74 s` train · `36.5 ms` Welford | `python3 benchmarks/core/bench_consolidacion_cil.py` |
| **CA-4: Caída Sensorial Modal (`zeros`)** | **`95.45%` / `98.22%`** retención | **`21.6 µs/muestra`** · `99.5%` ahorro Cholesky | `python3 benchmarks/core/bench_multimodal_drop.py` |
| **Modulación `v0.7.1` (AI4I + Fashion + LLM OOD)** | **`100%`** rechazo MNIST OOD · **`+70 pts`** Recall priming | **`21.2 µs/hecho`** · `99.9%` ahorro Cholesky · `0 B` cambio ctx | `python3 benchmarks/core/bench_modulacion_v071.py` |
| **CIFAR-10 RGB (`50k×1 / 10k`, `v0.3.0` SGEMM)** | **`74.54%`** est. · **`75.49%`** TTA (`6,144D`) / **`76.36%`** TTA (`8,192D`) | `99.6 s` (`3.24 GB`) / `147.8 s` (`4.57 GB`) | `python3 benchmarks/cortex/bench_cifar10_v2.py` |

---

## Documentación y Artículos Científicos
* **Referencia de API y formato `.eng` v3:** [docs/api_referencia.md](docs/api_referencia.md)
* **Reporte Capa Modulatoria `v0.7.1`:** [docs/reportes/reporte_modulacion_v071.md](docs/reportes/reporte_modulacion_v071.md)
* **Reporte `Engrama Cortex` (`v0.1.0 → v0.2.1`):** [docs/reportes/reporte_engrama_cortex_carril_b.md](docs/reportes/reporte_engrama_cortex_carril_b.md)
* **Artículo 1 — Engrama Core:**
  * *English:* [docs/paper/engrama_core_en.pdf](docs/paper/engrama_core_en.pdf) · [LaTeX](docs/paper/engrama_core_en.tex)
  * *Castellano:* [docs/paper/engrama_core_es.pdf](docs/paper/engrama_core_es.pdf) · [LaTeX](docs/paper/engrama_core_es.tex)
* **Artículo 2 — Engrama Cortex:**
  * *English:* [docs/paper/engrama_cortex_en.pdf](docs/paper/engrama_cortex_en.pdf) · [LaTeX](docs/paper/engrama_cortex_en.tex)
  * *Castellano:* [docs/paper/engrama_cortex_es.pdf](docs/paper/engrama_cortex_es.pdf) · [LaTeX](docs/paper/engrama_cortex_es.tex)
* **Metadatos de envío arXiv / Zenodo:** [docs/paper/METADATOS_ENVIO.md](docs/paper/METADATOS_ENVIO.md)

## Cita (BibTeX)

```bibtex
@misc{carlomorales2026engramacore,
  author       = {Carlo Morales, Vigmar Jos{\'e}},
  title        = {Engrama Core: A Modulated Relational Memory Architecture for Replay-Free Continual Learning, Multimodal Robustness, and Deterministic OOD Detection},
  year         = {2026},
  howpublished = {arXiv preprint (Engrama Project v0.8.0)},
  note         = {Software archived at Zenodo DOI: 10.5281/zenodo.24980564}
}

@misc{carlomorales2026engramacortex,
  author       = {Carlo Morales, Vigmar Jos{\'e}},
  title        = {Engrama Cortex: Backpropagation-Free Visual Perception with Sparse k-WTA Co-Occurrence, Geometric Routing, and Matrix-Free Residual Inference},
  year         = {2026},
  howpublished = {arXiv preprint (Engrama Project v0.3.0)},
  note         = {Software archived at Zenodo DOI: 10.5281/zenodo.24980564}
}
```

## Licencia
Distribuido bajo licencia **Apache-2.0** — ver [LICENSE](LICENSE).
