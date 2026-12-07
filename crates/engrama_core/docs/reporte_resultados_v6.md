# Reporte Consolidado de Resultados — Versión 6 (`engrama_core` v0.6.0 — Carril A Publicable)

**Fecha:** 2026-12-07  
**Hardware:** AMD Ryzen 5 5600G (12 hilos), 30 GB RAM, **sin GPU dedicada**  
**Crate:** Rust `1.84.1` (`--release`, LTO, **`0` dependencias externas**, `19/19` tests pasando, `0` warnings)  
**Bindings Python:** `engrama_core/target/release/libengrama_core.so` (`cdylib` C-ABI) + [engrama_core/python/engrama_v6/__init__.py](../python/engrama_v6/__init__.py) (NumPy zero-copy, `0` dependencias de compilación)

---

## 1. Evolución Arquitectónica de la Unidad Básica (`v5` $\to$ `v6`)

| Fase | Capacidad Incorporada | Archivo Clave |
| :---: | :--- | :--- |
| **A1** | Perfiles limpios (`simbolico_relacional`, `prototipico_rbf`, `edge_one_class`, `regresion_residual`), bloques `ConfigGeometria` / `ConfigPlasticidad` / `ConfigEjecucion`, `ResultadoInferencia` formal en 3 estados con `confianza` y *fast-path* sin asignaciones de `String` + `l2_dist_sq` 4-way SIMD. | [engrama_core/src/tipos.rs](../src/tipos.rs), [engrama_core/src/engrama.rs](../src/engrama.rs) |
| **A2** | **`IndiceIVF` online en 2 niveles** (Rust `std`) con poda exacta por desigualdad triangular (`Euclidiana` y `Coseno` vía distancia de cuerda exacta) + `ivf_n_probe: Option<usize>` configurable preservando garantía OOD `d <= r`. | [engrama_core/src/indice.rs](../src/indice.rs) |
| **A3** | **`ProyectorMahalanobis`** (Cholesky de $\Sigma + \lambda I$ + efectos parciales en espacio blanqueado), **`ModeloBaseLineal`** (Ridge en Rust `std`), modo ***Residual Engrama*** y **compuerta OOD suave** $\gamma_{\text{ood}}(x)$ para extrapolación limpia en colas. | [engrama_core/src/metrica.rs](../src/metrica.rs) |
| **A4** | **Interfaz C-ABI (`cdylib`)** + wrapper Python zero-copy estilo scikit-learn (`EngramaClassifier`, `EngramaRegressor`) con inferencia paralela lock-free (`std::thread::scope`). | [engrama_core/src/ffi.rs](../src/ffi.rs), [engrama_core/python/engrama_v6/__init__.py](../python/engrama_v6/__init__.py) |

---

## 2. Resultados Reproducibles (`v5` vs. `v6` vs. Modelos Clásicos)

### A. *AI4I 2020 Predictive Maintenance* (`7k` train / `3k` test, `--release`)
| Modelo | Acc | Recall Fallo | **F1 Fallo** | Train (ms) | Latencia | Zero-Day `PWF` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MLPClassifier (64, 32)` | `97.60%` | `50.98%` | `59.09%` | `2,698.4` | `2.62 µs` | `10.7%` |
| `RandomForest` (100 árboles) | `98.50%` | `64.71%` | `74.58%` | `596.2` | `4.55 µs` | `10.7%` |
| `HistGradientBoosting` | `98.50%` | `66.67%` | `75.14%` | `277.5` | `1.88 µs` | `7.1%` |
| `Engrama v5` + Invariantes Fís. | `93.97%` | `84.31%` | `48.73%` | `34.2` | `10.03 µs` | `82.1% – 100.0%` |
| **`Engrama v6` Mahalanobis + Fís.** | **`98.50%`** | **`84.31%`** | **`79.26%` (`+30.5 pts`)** | **`27.28`** | **`9.89 µs`** | **`82.1% – 100.0%`** |

### B. *Split-MNIST* (Class-Incremental, `60k` train / `10k` test, `196D`, `0` replay, 12 hilos)
| Configuración | Acc Final ($A_5$) | Olvido ($F_5$) | Infer `10k` (ms) | Aceleración vs. `v5` | Memoria |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v5` Compacto ($\epsilon=3.2$) | `94.64%` | `4.30%` | `448.9 ms` | `1.0x` | `2,201` trazos |
| **`v6` Compacto `[IVF p=12]`** | **`94.51%`** | **`4.30%`** | **`251.9 ms`** | **`1.8x`** | `2,201` tr (`47` cl) |
| **`v6` Compacto `[IVF p=8]`** | **`94.31%`** | **`4.30%`** | **`188.4 ms`** | **`2.4x`** | `2,201` tr (`47` cl) |
| `v5` Fino ($\epsilon=2.4$) | `96.06%` | `2.68%` | `1,181.0 ms` | `1.0x` | `7,386` trazos |
| **`v6` Fino `[IVF p=8]`** | **`95.88%`** | **`2.68%`** | **`445.8 ms`** | **`2.65x`** | `7,386` tr (`86` cl) |

### C. *ECG5000* (`3.5k` train / `1.5k` test, `140D`, `Coseno`, 1 hilo, IVF 100% exacto)
* **`v5` $\to$ `v6`:** paridad bit-a-bit (**`98.47%`** Acc · **`99.19%`** selectiva · **`99.04%`** F1-macro · `486` trazos) reduciendo latencia *edge* de **`90.5 µs` $\to$ `43.39 µs`/latido (`2.09x`)**.

### D. Validación desde Python (`engrama_v6` -> `libengrama_core.so`)
1. **`Digits` Class-Incremental (`{0..4} -> {5..9}`, `0` replay, 8 hilos):** **`94.81%`** Acc · **`0.74%`** olvido · `522` trazos · `Train = 41.4 ms` · `Infer = 26.0 ms` · `100%` OOD detectado.
2. **Regresión Colineal + Interacción No-Lineal (`RepeatedKFold 5×2`, 5 duplicadas + 2 ortogonales + 3 ruido):**
   * `Ridge`: `0.7141` · `Engrama RBF` plano: `0.7768` · `HistGB`: `0.9070` · **`Engrama v6` (`Res+Mah+OOD`): `0.9126`** (`12.0 ms`/fold).
3. **Competencia Real `[C3] Where the Wild Features Are` (`541` estudiantes, `RepeatedKFold 5×5` y `GroupKFold 5`, 0 fugas):**

| Conjunto de Facetas (`c3`) | `RidgeCV` | `EngramaRBF` antiguo | **`Engrama v6` (`Res+Mah+OOD`)** | Ganancia vs. `RidgeCV` | Tiempo/fold |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tabular puro (`62D`, RKF 5×5)** | `0.1971` | `0.1987` | **`0.2055`** | **`+0.0084`** | `25.0 ms` |
| **Tabular + Praat (`81D`, RKF 5×5)** | `0.1920` | `0.1916` | **`0.2033`** | **`+0.0113`** | `33.2 ms` |
| **Tabular + Praat + Whisper (`94D`, RKF 5×5)** | `0.1874` | `0.1855` | **`0.1986`** | **`+0.0112`** | `37.8 ms` |
| **Tabular + Praat + Whisper (`94D`, GKF 5)** | `0.1534` | `0.1612` | **`0.1585`** | **`+0.0051`** | `37.5 ms` |

### E. *Backbone* Perceptual Congelado + `Engrama v6` (`Split-Fashion-MNIST` + OOD Cross-Dataset)
*Protocolo reproducible ([bench_frozen_embeddings.py](../python/bench_frozen_embeddings.py)):* Autoencoder Convolucional (`64D`, PyTorch) entrenado **100% sin etiquetas** sobre `Fashion-MNIST` (`28.9 s` en CPU) y congelado; luego `5` tareas secuenciales `{0,1} -> … -> {8,9}` (`60k` train / `10k` test, `0` replay) y prueba OOD con `10,000` dígitos `MNIST` pasando por el mismo codificador.

| Modelo sobre Embeddings 64D | Replay | **Acc Final ($A_5$)** | **Olvido ($F_5$)** | Train (s) | Infer `10k` (ms) | Memoria |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Linear Probe (SGD, 0 replay)` | `0` | `19.94%` | `98.80%` | `0.34 s` | `1.43 ms` | `640 params` |
| `MLP (128,)` sin replay | `0` | `21.33%` | `96.75%` | `0.66 s` | `10.81 ms` | — |
| `MLP (128,)` + Replay (`500`) | `500` | `30.87%` | `84.71%` | `0.68 s` | `7.13 ms` | `500 embs` |
| `MLP (128,)` + Replay (`2,000`) | `2,000` | `54.47%` | `55.18%` | `0.67 s` | `7.98 ms` | `2,000 embs` |
| `Nearest Class Mean (NCM, 0 replay)` | `0` | `72.03%` | `14.51%` | `0.02 s` | `1.32 ms` | `10 centroides` |
| **`Engrama v6` Compacto (`Coseno, IVF p=10`)** | **`0`** | **`82.56%`** | **`14.86%`** | **`1.92 s`** | **`82.37 ms`** | `7,152 tr (8.4x comp.)` |
| **`Engrama v6` Fino (`Coseno, IVF p=10`)** | **`0`** | **`84.40%`** | **`12.19%`** | **`2.63 s`** | **`105.19 ms`** | `12,043 tr (5.0x comp.)` |
| `MLP (128,)` Estático (*Upper Bound*) | Todo | `88.18%` | N/A | `4.94 s` | `14.19 ms` | Todo junto |

* **Detección OOD Cross-Dataset (`Fashion-MNIST` ID vs. `10,000` dígitos `MNIST` OOD sobre el mismo encoder 64D):**
  * `MLP (128,)` Estático (`max-softmax`): `AUROC = 0.6647` · Rechazo OOD = **`14.00%`** (alucina ropa en el `86%` de los dígitos).
  * `Nearest Class Mean (NCM)`: `AUROC = 0.9790` · Rechazo OOD = **`90.58%`**.
  * **`Engrama v6` (Abstención nativa, `radio=0.100`, `95.6%` cobertura ID):** `AUROC = 0.9782` · **Rechazo OOD = `100.00%` (`10,000 / 10,000` dígitos rechazados)**.

---

## 3. Veredicto de `v6` (Carril A Cerrado)
`Engrama v6` cierra las 4 brechas críticas detectadas tras `v5` y la competencia `c3`:
1. **Velocidad de inferencia:** `2.1x–2.65x` más rápido en `ECG5000` y `Split-MNIST` preservando `0` dependencias externas.
2. **Colinealidad y desbalanceo tabular:** `ProyectorMahalanobis` dispara `AI4I 2020` de `48.7%` a **`79.26%` F1**, superando a `HistGradientBoosting`, `RandomForest` y `MLP`.
3. **Extrapolación en colas + OOD suave:** `EngramaRegressor` (Residual + Mahalanobis + $\gamma_{\text{ood}}$) supera consistentemente a `RidgeCV` y al antiguo `EngramaRBF` en todos los bloques `RepeatedKFold` de `c3_wild_features`.
4. **Listo para ecosistema Python / *Embeddings*:** consumible directamente desde Python/NumPy con `0` copias vía `libengrama_core.so`.
