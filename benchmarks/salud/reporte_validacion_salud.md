# Reporte de Validación en Salud: `engrama_core` v4 (Rust) en ECG5000 y Triaje Cardíaco

**Fecha:** 2026-12-06  
**Hardware:** AMD Ryzen 5 5600G (12 hilos), 30 GB RAM, **sin GPU dedicada**  
**Nota ética:** Investigación aplicada para sistemas de **apoyo a la decisión clínica (CDSS)** bajo supervisión médica; no constituye un dispositivo médico certificado.

---

## 1. Caso Médico #1 — Arritmias Cardíacas en ECG5000 (`4,998` latidos reales, `140` muestras/latido)

### Parte A — Clasificación Supervisada Completa (`3,498` train / `1,500` test)
| Modelo | Acc | Acc Selectiva (Abst) | F1-macro | Recall Arritmia | Train (ms) | Latencia *Edge* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `RandomForest` (100 árboles) | **99.20%** | — | 99.18% | 98.56% | 1,773.47 | `6.05 µs` |
| `HistGradientBoosting` | 99.07% | — | 99.04% | 98.56% | 448.73 | `2.35 µs` |
| `MLPClassifier (64, 32)` | 99.07% | — | 99.04% | 98.24% | 1,174.61 | `0.57 µs` |
| **`Engrama v4` (`704` trazos — 5x compresión)** | 97.67% | **99.12% (`1.5%` abst)** | **98.63%** | **97.92%** | **279.55** | **`103.5 µs`/latido** |

### Parte B — Detección *Zero-Day* de Arritmias (Entrenado SOLO con latidos Normales — `0` arritmias en train)
| Modelo (0 ejemplos de arritmia en entrenamiento) | Acc Global | Recall Arritmias *Zero-Day* | Falsas Alarmas en Normal |
| :--- | :---: | :---: | :---: |
| `RF` / `HistGB` / `MLP` supervisados | — | `0.0%` (requieren ambas clases) | — |
| `IsolationForest` (`scikit-learn`) | 70.47% | 36.38% | 5.25% |
| **`Engrama v4` Solo Normales (`389` trazos)** | **88.40%** | **73.40%** | **0.91%** |
| **`Engrama v4` tras enseñar solo `10` arritmias (`0.73 ms`, `0` replay)** | **95.93%** | — | — |

### Hallazgo clínico clave en `ECG5000`
* **En modo *Zero-Day* (solo latidos normales del paciente):** **Engrama `v4`** duplicó la detección de arritmias respecto a `IsolationForest` (**`73.40%` vs. `36.38%`**) reduciendo a la vez las falsas alarmas casi **6x** (**`0.91%` vs. `5.25%`**).
* **Adaptación *Few-Shot* en vivo:** al recibir apenas **10 latidos de arritmia** (`0.73 ms`, **0 *replay***), la precisión global saltó al **`95.93%`**.
* **Viabilidad *edge*:** `103.5 µs`/latido equivale a **~9,600 latidos/segundo** en 1 hilo de CPU (factible en monitores Holter o *wearables* sin nube ni GPU).

---

## 2. Caso Médico #2 — Triaje Cardíaco (UCI Heart Disease, 5 semillas) + Invariantes `qSOFA`

### Parte A — Auditoría Multi-Semilla (`297` pacientes reales, `13` variables clínicas, 5 semillas)
| Modelo | Precisión (Media ± Std) | Cobertura | Recall Riesgo | F1 Riesgo | Train media |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `RandomForest` (100 árboles) | `79.6% ± 4.2%` | 100% | `75.7% ± 5.3%` | `77.5% ± 4.6%` | `94.37 ms` |
| `HistGradientBoosting` | `81.6% ± 2.9%` | 100% | `77.1% ± 5.6%` | `79.5% ± 3.5%` | `77.25 ms` |
| `MLPClassifier (32,)` | `80.2% ± 3.4%` | 100% | `78.1% ± 3.2%` | `78.7% ± 3.2%` | `156.43 ms` |
| **`Engrama v4` 3-Salidas (`ε=3.4`)** | **`78.9% ± 2.0%`** *(selectiva)* | **`90.2% ± 2.7%`** *(9.8% deriva)* | `71.7% ± 4.8%` | `75.0% ± 3.2%` | **`0.77 ms`** (`7.04 µs`/pac) |

### Parte B — Invariantes Clínicas Deterministas (`0` ejemplos de emergencias en entrenamiento)
Entrenando solo con 1 perfil estable, las invariantes dispararon alerta inmediata y auditable (`.explicar()`) en el **100%** de las emergencias críticas:
* **Sepsis (`TAS=92, FR=26, SpO2=95`):** `vetado=true` $\to$ `alerta_sepsis_qSOFA` (*hipotensión + taquipnea*).
* **Hipoxia (`TAS=118, FR=20, SpO2=86`):** `vetado=true` $\to$ `hipoxia_critica_SpO2` (*$SpO_2 < 90\%$*).
* **Crisis Hipertensiva (`TAS=195, FR=18, SpO2=97`):** `vetado=true` $\to$ `crisis_hipertensiva` (*$TAS \ge 180$ mmHg*).

---

## 3. Comandos de Reproducción
```bash
python3 benchmarks_salud/preparar_datos_salud.py
python3 benchmarks_salud/run_ecg_baselines.py
cd v4 && cargo run --release --example bench_ecg_arritmias
cd .. && python3 benchmarks_salud/run_cardio_baselines.py
cd v4 && cargo run --release --example bench_triaje_clinico
```

