# Comparativa de `engrama_core` v4 frente a la Literatura y la Comunidad

Comparación directa y honesta de los resultados obtenidos por **Engrama `v4` (Rust, CPU local)** frente a los valores publicados en papers de referencia y plataformas (OpenML / TensorFlow / UCI / Kaggle).

---

## 1. *Split-MNIST* (Class-Incremental Learning — 5 tareas secuenciales)
**Referencia de literatura:** van de Ven & Tolias (*Three scenarios for continual learning*, arXiv:1904.07734 / *Nature Machine Intelligence* 2022).

| Método | Requiere *Replay*? | Acc Final ($A_5$) | Posición de Engrama `v4` |
| :--- | :---: | :---: | :--- |
| Fine-tuning estándar (None) *(van de Ven 2019)* | No | `19.90%` | **Engrama +49.7 pts** |
| **EWC** (*Elastic Weight Consolidation*) *(van de Ven 2019)* | No | `20.01%` | **Engrama +49.6 pts** |
| **Online EWC** *(van de Ven 2019)* | No | `19.96%` | **Engrama +49.6 pts** |
| **SI** (*Synaptic Intelligence*) *(van de Ven 2019)* | No | `19.99%` | **Engrama +49.6 pts** |
| **LwF** (*Learning without Forgetting*) *(van de Ven 2019)* | No | `23.85%` | **Engrama +45.8 pts** |
| **`Engrama v4` Compacto / Fino (Rust, 0 replay)** | **No** | **`67.91% – 69.61%`** | **Líder claro sin *replay* (`2.0–3.6%` olvido)** |
| Métodos con *Experience / Generative Replay* *(comunidad)* | **Sí** | `80% – 95%` | *Replay* neuronal supera en Acc a costa de reentrenar con historial |

---

## 2. `ECG5000` (Detección de Arritmias en Señal Cardíaca Real)
**Referencia de plataforma:** Tutorial oficial de **TensorFlow / Keras** (*Autoencoder Anomaly Detection* sobre el mismo `ecg.csv`, entrenado exclusivamente con latidos normales).

| Enfoque | Régimen | Acc | Recall Arritmia | Falsas Alarmas / Precisión |
| :--- | :---: | :---: | :---: | :---: |
| `IsolationForest` (`scikit-learn`) | 0 arritmias (One-Class) | `70.47%` | `36.38%` | `5.25%` FP |
| **`Engrama v4` (Rust, 1 época, `389` trazos)** | **0 arritmias (One-Class)** | **`88.40%`** | **`73.40%`** | **`0.91%` FP** (~98.3% prec.) |
| **Autoencoder oficial TensorFlow/Keras** | 0 arritmias (20+ épocas backprop) | **`~94.2%`** | **`~90.4%`** | `~99.2%` prec. |
| **`Engrama v4` + solo `10` arritmias (`0.73 ms`, 0 replay)** | **Few-Shot (10 ejemplos)** | **`95.93%`** | — | **Supera al Autoencoder TF** |
| **`Engrama v4` supervisado (`704` trazos)** | Supervisado completo | **`97.67%`** (**`99.12%` selectiva**) | **`97.92%`** | `1.5%` abstención · `103 µs`/latido |

---

## 3. `AI4I 2020 Predictive Maintenance` (UCI / Kaggle)
**Referencia de literatura:** Matzka (2020, *AI4I*) y comunidad Kaggle (XGBoost/LightGBM + SMOTE).

| Enfoque | Escenario | Métrica | Lectura |
| :--- | :---: | :---: | :--- |
| Matzka (2020) — Decision Tree / Random Forest | Estático cerrado | `F1 = 0.854 – 0.882` | Árboles lideran en F1 cerrado |
| Comunidad Kaggle (XGBoost / LightGBM + SMOTE) | Estático cerrado | `F1 ≈ 0.901` | Techo comunitario en fallos conocidos |
| **`Engrama v4` + Invariantes Físicas (Rust)** | Estático cerrado | `Recall = 84.3%` · `F1 = 0.476` | Menor F1 por falsas alarmas OOD (requiere cola 3-salidas) |
| **`Engrama v4` vs. RF/HistGB/MLP** | **Fallo *Zero-Day* (`PWF` oculto)** | **`82.1% – 100.0%`** vs. `7.1% – 10.7%` | **Dominio absoluto ante fallos nunca vistos** |

---

## 4. `UCI Heart Disease — Cleveland` (`297–303` pacientes)
**Referencia de comunidad (UCI / Kaggle / literatura clínica tabular):**
* **Rango estándar comunitario** (CV 5/10-fold con RF, SVM, Regresión Logística, XGBoost): **`80% – 85%`** Accuracy (`F1: 0.81 – 0.85`).
* **`Engrama v4` (5 semillas, 1 época, `0.77 ms` train, `7.0 µs`/paciente):** **`78.9% ± 2.0%`** de precisión selectiva (derivando el `9.8%` más ambiguo al especialista), en la banda competitiva base y añadiendo **vetos clínicos `qSOFA`/hipoxia al 100%** con `0` ejemplos negativos.

---

## Síntesis Honesta frente a la Comunidad
1. **Donde Engrama `v4` supera a métodos famosos de la literatura:** en **Split-MNIST Class-IL sin *replay*** (**`69.6%`** frente a **`20%–24%`** de EWC, SI y LwF) y en **detección *Zero-Day*** (`82%–100%` en AI4I; doble recall que `IsolationForest` en ECG5000).
2. **Donde queda a la par o muy cerca:** en **ECG5000 supervisado (`99.1%` selectiva)**, **ECG5000 10-shot (`95.9%` vs `94.2%` del Autoencoder de TensorFlow)** y **UCI Heart Disease (`78.9%` selectiva vs `80–85%` estándar)**.
3. **Donde la comunidad clásica sigue arriba:** en **tabular estático cerrado con clases conocidas** (XGBoost/LightGBM en `AI4I 2020`) y en **Split-MNIST cuando se permite *Experience Replay*** (`80–95%`).

---

## Oportunidades Concretas de Optimización (v4.1 / v5)
1. **Resonancia RBF `top_k` + homeostasis sináptica (`ln(1 + w)`):** evita que prototipos lejanos o clases mayoritarias con peso acumulado muy alto aplasten fronteras finas (alto impacto esperado en `Split-MNIST`, `AI4I 2020` y `UCI Heart Disease`).
2. **Métrica ponderada por $\eta_k^2$ y distancia coseno:** reduce la distorsión de variables irrelevantes en tablas y de amplitud en señales fisiológicas (`ECG5000`).
3. **Inferencia paralela multi-hilo en Rust (`rayon` / `std::thread`):** aprovecha los 12 hilos del CPU para acelerar 8x–10x lotes grandes como `Split-MNIST` (`10k × 196D`).

