# Plan de Validación Pública: Split-MNIST + AI4I 2020 (`Engrama v4` Rust vs. Baselines Estándar)

**Objetivo:** Generar evidencia empírica pública, reproducible y comparable con la literatura de ML/DL sobre dos datasets reales reconocidos mundialmente, ejecutados al 100% en CPU local (`AMD Ryzen 5 5600G`, 30 GB RAM, sin GPU).

---

## Estructura de Trabajo

```text
benchmarks_publicos/
├── plan_validacion_publica.md        # Este plan
├── data/                             # Datasets cacheados y splits binarios/CSV compartidos
├── preparar_datos.py                 # Descarga oficial (OpenML/UCI) + splits sin fuga (seed=42)
├── run_split_mnist_baselines.py      # Baselines Python (MLP sin replay, MLP+Replay, Upper Bound)
├── run_ai4i_baselines.py             # Baselines Python (RandomForest, HistGB, MLPClassifier)
└── reporte_validacion_publica.md     # Reporte consolidado listo para publicación

v4/examples/
├── bench_split_mnist.rs              # Ejecución exacta de Split-MNIST en Engrama v4 (Rust --release)
└── bench_ai4i.rs                     # Ejecución exacta de AI4I 2020 en Engrama v4 (Rust --release)
```

---

## Fases Secuenciales de Ejecución

### Fase B1 — Descarga Oficial y Splits Compartidos (`preparar_datos.py`)
* **Dataset 1 — MNIST (`70,000 × 784`):** descarga oficial vía `fetch_openml("mnist_784")`. Split estándar oficial (`60,000` train / `10,000` test), normalizado a `[0.0, 1.0]`, exportado en formato binario crudo (`f64` / `u8`) para que Rust `v4` y Python lean exactamente los mismos datos.
* **Dataset 2 — AI4I 2020 Predictive Maintenance (`10,000` lecturas industriales):** descarga oficial (UCI/OpenML), con variables de sensores reales (`Air temp`, `Process temp`, `RPM`, `Torque`, `Tool wear`, `Type`) y los 5 modos de fallo (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`). Split estratificado `70/30` (`seed=42`) con `StandardScaler` ajustado **solo en train** y verificación `train ∩ test = ∅`.

### Fase B2 — Benchmark #1: *Split-MNIST* (Protocolo Universal de *Continual Learning*)
* **Protocolo:** 5 tareas secuenciales de 2 dígitos sin *replay*:
  `T1: {0,1} -> T2: {2,3} -> T3: {4,5} -> T4: {6,7} -> T5: {8,9}`
* **Métricas estándar de literatura:**
  * **Average Accuracy ($A_5$):** precisión global sobre las `10,000` imágenes de test al terminar `T5`.
  * **Average Forgetting ($F_5$):** caída promedio en tareas previas `T1..T4` tras aprender `T5`.
  * **Tiempo total de entrenamiento e inferencia** en CPU y **presupuesto de memoria** (trazos).
* **Comparativa:**
  1. **Engrama `v4` (Rust `--release`, 0 *replay*):** evaluando memoria consolidada acotada (ej. `max_trazos = 5,000`) y sin límite.
  2. **`MLPClassifier` sin *replay* (`partial_fit`)** — referencia clásica de olvido catastrófico (~19–20%).
  3. **`MLPClassifier` + *Experience Replay*** (buffer de `500` y `2,000` imágenes).
  4. **Cota superior estática (*Upper Bound*):** `MLPClassifier` entrenado con las 10 clases juntas.

### Fase B3 — Benchmark #2: *AI4I 2020 Predictive Maintenance* (Industria, Seguridad y OOD)
* **Sub-prueba 1 (Clasificación real desbalanceada):** Precisión, **F1-macro / Recall de fallos**, tiempo de entrenamiento y latencia (`µs`/lectura) de **Engrama `v4` (Rust)** vs. `RandomForest`, `HistGradientBoosting` y `MLPClassifier`.
* **Sub-prueba 2 (Invariantes físicas con 0 ejemplos negativos):** incorporar las restricciones físicas de sobrecalentamiento/sobretorque como invariantes ontológicas en Engrama y medir detección inmediata + trazabilidad `.explicar()`.
* **Sub-prueba 3 (Fallo *Zero-Day* / OOD + Aprendizaje *One-Shot*):** ocultar un modo de fallo entero durante el entrenamiento, medir alerta por abstención OOD y luego enseñarlo en **1 pasada** sin olvidar los otros modos de fallo.

### Fase B4 — Reporte Consolidado Publicable
* Consolidar resultados, tablas comparativas, referencia contra literatura de *Split-MNIST* y comandos exactos de reproducción en `benchmarks_publicos/reporte_validacion_publica.md`.

