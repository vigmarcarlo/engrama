# Plan de Validación Médica / Salud (`benchmarks_salud/` — `Engrama v4` Rust vs. Baselines)

**Objetivo:** Evaluar el comportamiento de **Engrama `v4` (Rust puro, CPU sin GPU)** en dos problemas clínicos reales donde la explicabilidad, la abstención segura (OOD), las invariantes de seguridad y la latencia *edge* son críticas.

> **Alcance ético y técnico:** Todos los experimentos evalúan capacidades de **apoyo a la decisión clínica (CDSS)** en investigación aplicada; no constituyen un dispositivo médico ni sustituyen el diagnóstico profesional.

---

## Estructura de Archivos

```text
benchmarks_salud/
├── plan_validacion_salud.md          # Este plan
├── data/                             # Datasets oficiales cacheados y splits binarios compartidos
├── preparar_datos_salud.py           # Descarga oficial (OpenML/UCI) + verificación train ∩ test = ∅
├── run_ecg_baselines.py              # Baselines Python en ECG (RF, HistGB, MLPClassifier)
├── run_cardio_baselines.py           # Baselines Python en UCI Heart Disease (5 semillas)
└── reporte_validacion_salud.md       # Reporte consolidado de ambos casos clínicos

v4/examples/
├── bench_ecg_arritmias.rs            # Caso 1: ECG en Engrama v4 (Rust --release)
└── bench_triaje_clinico.rs           # Caso 2: UCI Heart Disease + Invariantes clínicas (Rust --release)
```

---

## Fases Secuenciales de Ejecución

### Fase S1 — Descarga Oficial y Splits Sin Fuga (`preparar_datos_salud.py`)
* **Caso 1 — ECG Cardíaco Real (`ECG5000` vía OpenML):** `5,000` latidos reales de electrocardiograma (`140` muestras temporales por latido, 5 clases: Normal + 4 tipos de arritmia patológica). Split estratificado `70/30` (`seed=42`) exportado en binario `f64`/`u8` para Rust `v4` y `.npz` para Python.
* **Caso 2 — UCI Heart Disease (Cleveland):** `303` pacientes reales (`13` variables clínicas: presión arterial, colesterol, ECG en reposo, frecuencia cardíaca máx., angina, depresión ST, etc.). Exportado en crudo (para invariantes clínicas reales) y estandarizado por split (5 semillas) para auditoría sin fuga.

### Fase S2 — Caso Médico #1: Arritmias Cardíacas en ECG (`bench_ecg_arritmias.rs` vs. `run_ecg_baselines.py`)
1. **Clasificación de arritmias + latencia *edge* (`µs`/latido):** precisión, Recall de arritmias, F1-macro y latencia real en CPU (`Engrama v4` vs. `RandomForest`, `HistGradientBoosting`, `MLPClassifier`).
2. **Detección *Zero-Day* de Arritmia Rara (OOD):** ocultar completamente una clase de arritmia en el entrenamiento y medir qué porcentaje detecta **Engrama `v4`** por **abstención OOD ("derivar a cardiólogo")** frente a los modelos clásicos que la clasifican erróneamente como `"Normal"`.
3. **Aprendizaje *One-Shot* + Borrado por Privacidad:** enseñar la arritmia nueva en 1 pasada sin olvidar las previas y verificar el borrado quirúrgico de trazos.

### Fase S3 — Caso Médico #2: Triaje Cardíaco + Invariantes Clínicas (`bench_triaje_clinico.rs` vs. `run_cardio_baselines.py`)
1. **Evaluación multi-semilla (5 semillas) en UCI Heart Disease:** precisión, Recall de riesgo cardíaco y F1 frente a `RandomForest`, `HistGradientBoosting` y `MLPClassifier`.
2. **Arquitectura Clínica de 3 Salidas (`0 = Bajo Riesgo`, `1 = Alto Riesgo`, `None = Abstención OOD / Derivar`):** medir la precisión selectiva en los casos decididos vs. la tasa de derivación en casos ambiguos (resolviendo el *trade-off* de falsos positivos detectado en `AI4I`).
3. **Invariantes Clínicas Deterministas (`0` ejemplos negativos):** reglas médicas duras (crisis hipertensiva `TA >= 180`, isquemia severa `ST >= 3.5 + angina`, más módulo `qSOFA`/hipoxia $SpO_2 < 90\%$) con veto inmediato y traza clínica `.explicar()`.

### Fase S4 — Reporte Consolidado de Salud
* Documentar hallazgos, métricas reales, fortalezas y límites en `benchmarks_salud/reporte_validacion_salud.md`.

