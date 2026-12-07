# Reporte de Validación Pública: `engrama_core` v4 (Rust) en Split-MNIST y AI4I 2020

**Fecha:** 2026-12-06  
**Hardware:** AMD Ryzen 5 5600G (12 hilos), 30 GB RAM, **sin GPU dedicada**  
**Stack:** Rust `1.84.1` (`--release`, `0` dependencias externas en `v4/`) · Python `3.10.12` · `scikit-learn 1.7.2`  
**Integridad:** splits oficiales/estratificados con verificación programática `train ∩ test = ∅` y `StandardScaler` ajustado estrictamente en train.

---

## 1. Benchmark #1 — *Split-MNIST* (Protocolo Universal de *Continual Learning*)

* **Dataset:** `MNIST` oficial (`60,000` train / `10,000` test, `14×14 = 196D`).
* **Protocolo:** 5 tareas secuenciales de 2 dígitos: `{0,1} → {2,3} → {4,5} → {6,7} → {8,9}`.

| Modelo | Replay | Acc Final ($A_5$) | Olvido Medio ($F_5$) | Train (s) | Infer 10k (ms) | Notas |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `MLP (128,)` sin replay | `0` | 19.44% | 99.43% | 2.16 s | 9.77 ms | Colapso total en T1–T4 |
| `MLP (128,)` + Replay (500) | `500` | 61.47% | 48.13% | 2.37 s | 9.61 ms | Aún pierde casi la mitad |
| **`Engrama v4` Compacto (`ε_tr=3.2`)** | **`0`** | **67.91%** | **2.00%** | 25.46 s* | 6,772 ms | **2,201 trazos (compresión 27x)** |
| **`Engrama v4` Fino (`ε_tr=2.4`)** | **`0`** | **69.61%** | **3.62%** | 69.93 s* | 15,384 ms | **7,386 trazos (compresión 8x)** |
| `MLP (128,)` + Replay (2,000) | `2,000` | 83.39% | 19.59% | 2.47 s | 11.11 ms | Requiere almacenar 2k imgs |
| `MLP (128,)` Estático (*Upper Bound*) | Todo | 97.98% | N/A | 71.92 s | 97.64 ms | Cota superior no continua |

*\*Incluye las 15 evaluaciones intermedias de la matriz $R_{t,j}$ sobre el test set.*

### Lectura técnica de *Split-MNIST*
* Con **0 *replay***, **Engrama `v4`** supera por **`+50.2 puntos`** al `MLP sin replay` (`69.61%` vs. `19.44%`) y supera incluso al `MLP + Replay (500)` (`61.47%`), reduciendo el olvido catastrófico de **`99.43%`** a **`2.00%–3.62%`** mientras comprime `60,000` imágenes en solo `2,201` prototipos.
* *Trade-off honesto:* un `MLP + Replay (2,000)` logra mayor precisión final (`83.39%`) e inferencia matricial más rápida sobre `10,000 × 196` en BLAS, a costa de guardar y reentrenar un buffer de imágenes previas y sufrir `19.59%` de olvido.

---

## 2. Benchmark #2 — *AI4I 2020 Predictive Maintenance* (Sensores Industriales UCI)

* **Dataset:** `10,000` lecturas reales de maquinaria industrial (`7,000` train / `3,000` test, `6` variables físicas, `3.39%` fallos).

### Parte 1 — Detección de Fallos Estándar (Clases Desbalanceadas)
| Modelo | Acc | Recall Fallo | F1 Fallo | Train (ms) | Infer 3k (ms) | Latencia / lectura |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `RandomForest` (100 árboles) | 98.50% | 64.71% | 74.58% | 596.20 | 13.64 | `4.55 µs` |
| `HistGradientBoosting` | **98.50%** | 66.67% | **75.14%** | 277.45 | **5.65** | `1.88 µs` |
| `MLPClassifier (64, 32)` | 97.60% | 50.98% | 59.09% | 2,698.43 | 7.85 | `2.62 µs` |
| **`Engrama v4` Estadístico (`1,170` trazos)** | 93.03% | 64.71% | 38.71% | **30.44** | 23.40 | **`7.80 µs`** |
| **`Engrama v4` + Invariantes Físicas** | 93.70% | **84.31%** | 47.65% | **30.44** | 23.34 | **`7.78 µs`** |

### Parte 2 — Fallo *Zero-Day* (`PWF` completamente oculto en entrenamiento · 28 casos en test)
| Modelo (entrenado **sin ningún ejemplo** de `PWF`) | Detección de `PWF` *Zero-Day* en test |
| :--- | :---: |
| `HistGradientBoosting` (sin `PWF`) | 7.1% (`2 / 28`) |
| `RandomForest` (sin `PWF`) | 10.7% (`3 / 28`) |
| `MLPClassifier (64, 32)` (sin `PWF`) | 10.7% (`3 / 28`) |
| **`Engrama v4` (sin `PWF`, solo OOD/memoria)** | **82.1% (`23 / 28`)** |
| **`Engrama v4` + Invariante Física (`0` ejemplos `PWF`)** | **100.0% (`28 / 28`)** |

### Lectura técnica de *AI4I 2020*
* **Fallo *Zero-Day* (el hallazgo más contundente):** Cuando aparece un modo de fallo que nunca estuvo en el dataset de entrenamiento (`PWF`), los 3 algoritmos clásicos más usados en la industria (`HistGradientBoosting`, `RandomForest` y `MLPClassifier`) **dejan pasar ~90% de los fallos** (`7.1%–10.7%` de detección). **Engrama `v4` detecta el `82.1%` solo por abstención OOD** (sin ninguna regla escrita!) y el **`100.0%`** cuando se incorporan las leyes físicas como invariantes ontológicas, corriendo a **`7.78 µs` por lectura** y entrenando **89x más rápido que el MLP** (`30.4 ms` vs. `2,698 ms`).
* *Trade-off honesto:* en clasificación estática cerrada de fallos ya conocidos, `HistGradientBoosting` logra mayor precisión/F1 (`75.14%`) porque Engrama trata cada abstención OOD como alerta preventiva (maximizando el **Recall al `84.31%`** a costa de más falsas alarmas en lecturas normales inusuales).

---

## 3. Comandos de Reproducción
```bash
python3 benchmarks_publicos/preparar_datos.py
python3 benchmarks_publicos/run_split_mnist_baselines.py
cd v4 && cargo run --release --example bench_split_mnist
cd .. && python3 benchmarks_publicos/run_ai4i_baselines.py
cd v4 && cargo run --release --example bench_ai4i
```

