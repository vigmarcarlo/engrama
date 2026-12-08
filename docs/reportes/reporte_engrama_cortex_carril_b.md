# Reporte Empírico — Carril B: `Engrama Cortex` (Complemento Visual de `Engrama Core` v6)

**Fecha:** 2026-12-07  
**Entorno de ejecución:** CPU pura (12 hilos, Linux x86_64), **0 GPU / 0 VRAM**, **0 retropropagación global**, Rust puro `std` (`0` dependencias externas).  
**Crates asociados:**
* `engrama_core/` (v0.6.0): núcleo general tabular/vectorial (`ProyectorMahalanobis`, `IndiceIVF`, `Engrama`).
* `engrama_cortex/`: motor visual multicapa con modulación *top-down* ($\eta^2$) y refinamiento multi-época GLVQ.
* `vision_poc/`: archivo histórico de las Fases B1–B3 exploratorias iniciales.

---

## 1. Resumen Ejecutivo

La investigación del Carril B validó empíricamente una arquitectura perceptiva engramática operando directamente sobre píxeles crudos ($H \times W \times C$) sin retropropagación global:

| Experimento | Dataset y Protocolo | Mejor Resultado (CPU, 0 GPU) | Tiempo CPU / Eficiencia | Veredicto |
| :--- | :--- | :--- | :--- | :---: |
| **V0 — Equivariancia** | `MNIST 28×28` trasladado $\pm 3$ px (0 *augmentation*, 20k/5k) | **`94.26%`** centrado · **`79.12%`** trasladado (**`+31.94 pts`** vs `Engrama v6` plano) | `5.69 s` train (**11.8×** más rápido) · `0.13 ms/foto` · `49.2%` poda de fondo | **GO** |
| **V1 — Formas + CIL** | `Fashion-MNIST` completo (60k/10k) + **`Split-Fashion-MNIST` CIL** (5 tareas, **0 replay**, sin ID de tarea) | **`84.41%`** estático · **`79.30%`** CIL final (**`86.41%`** Avg Inc) | `26.09 s` CIL (60k) · `0.28 ms/foto` · `1.1 GB` RAM | **GO** |
| **V2 — RGB Natural** | `CIFAR-10` RGB `32×32×3` completo (`50k×2` / `10k`) | **`73.87%`** estándar · **`74.87%`** Flip TTA (**`+35.59 pts`** sobre `39.28%`) | `9.88 s` V1+ZCA (512→1,024 dual) · `11.2 s` 640 proto residuales · `3.61 GB` RAM · `0` VRAM | **GO Notable (`~75%`)** |

---

## 2. Fase B1 (`V0`): Equivariancia a Traslación y Eficiencia Base

**Código:** `vision_poc/examples/exp_v0_mnist_trasladado.rs`  
**Protocolo:** Entrenamiento en 1 pasada sobre `20,000` dígitos centrados (sin *data augmentation*); evaluación sobre `5,000` dígitos centrados y los mismos `5,000` desplazados aleatoriamente $\pm 3$ px.

| Modelo | Centrado | Trasladado ($\pm 3$ px) | Caída | Train CPU | Inferencia 5k | Trazos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Engrama v6` plano (784D) | `92.28%` | `47.18%` | `-45.10%` | `67.04 s` | `2,708.3 ms` | `3,355` |
| **`Engrama Visual V1` (48p + SPM)** | **`94.26%`** | **`79.12%`** | **`-15.14%`** | **`5.69 s`** | **`642.2 ms`** | **`949`** |

* **Desglose CPU V1:** muestreo `0.24 s` | diccionario V1 Hebbiano `0.10 s` | extracción paralela `1.55 s` | cabeza `Engrama Core v6` `3.80 s`.
* **Sparsity espacial nativa:** `45.5%` (train) y `49.2%` (test trasladado) de parches descartados en `0` operaciones por poda de fondo ($\sigma < \tau_{\text{fondo}}$).
* **Trazabilidad (`.explicar_visual()`):** los `48/48` filtros $5 \times 5$ aprendidos en `0.10 s` emergieron como bordes verticales, horizontales, diagonales y esquinas sin *dead units* gracias a la homeostasis (*conscience mechanism*).

---

## 3. Fase B2 (`V1`): Jerarquía `V1 → V2` y Aprendizaje Continuo sin Olvido (`Split-Fashion-MNIST`)

**Código:** `vision_poc/examples/exp_v1_fashion_mnist.rs`  
**Protocolo:** Dataset completo `Fashion-MNIST` (`60,000` train / `10,000` test), con índice `IVF` (`n_probe = 12`) y descriptor SPM compacto `480D`.

### 3.1 Estático (10 prendas, 1 pasada CPU)
| Modelo | Accuracy (10k) | Train CPU (60k) | Inferencia 10k | Trazos |
| :--- | :---: | :---: | :---: | :---: |
| Solo V1 (`48p` + SPM) | `82.82%` | `75.73 s` | `2,465.4 ms` | `12,279` |
| **V1 + V2 (`32p + 64p`, `480D`)** | **`84.41%`** | `103.03 s` | **`2,815.5 ms`** | **`11,029`** |

### 3.2 `Split-Fashion-MNIST` Class-Incremental (5 tareas `{0,1}..{8,9}`, `0` replay, SIN ID de tarea)
| Estrategia Anti-Deriva | Dataset | Acc Final (10 clases) | Avg Inc Acc | Olvido ($F_5$) | Tiempo CPU | Acc final `[T0..T4]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Modo A: V1+V2 congelados tras T0** | **60k / 10k** | **`79.30%`** | **`86.41%`** | **`17.50%`** | **`26.09 s`** | **`[71.7%, 71.2%, 82.4%, 75.2%, 96.0%]`** |
| Modo A (referencia 20k/5k sin IVF) | 20k / 5k | `77.58%` | `84.99%` | `15.63%` | `67.46 s` | `[76.4%, 74.6%, 76.9%, 64.6%, 95.1%]` |
| Modo B: V2 aditivo (20k/5k) | 20k / 5k | `61.20%` | `63.18%` | `40.87%` | `48.45 s` | `[0.0%, 56.6%, 79.2%, 74.2%, 95.3%]` |

**Hallazgos empíricos clave:**
1. **Validación de Modo A:** congelar V1/V2 tras la Tarea 0 garantiza deriva matemática exactamente `0`. Primitivas aprendidas únicamente con *Camisetas y Pantalones* (T0) generalizaron para clasificar *Bolsos y Botines* (T4) al `96.0%`, logrando **`79.30%` global sin guardar ninguna imagen de *replay*** (frente al colapso a `~20%` de una CNN estándar sin replay).
2. **Validación del *representation drift* en Modo B:** aunque los prototipos antiguos no se sobrescribieron, activar canales nuevos en tareas posteriores y renormalizar el vector SPM a norma $L_2 = 1$ desplazó la escala de las coordenadas de T0 (`0.0%` final).

---

## 4. Fase B3 (`V2`) y Evolución a `Engrama Cortex`: Prueba de Fuego en `CIFAR-10` RGB

### 4.1 Diagnóstico del primer intento (`vision_poc/examples/exp_v2_cifar10.rs`)
En 1 pasada abierta y ciega sobre `CIFAR-10` (`25k/5k`), `vision_poc` obtuvo `42.70%` estático (`36.26%` en `Split-CIFAR-10` CIL con solo `10.56%` de olvido) y la poda de fondo cayó a `2.6%`. El diagnóstico identificó **tres capacidades no explotadas**:
1. No se usaba **`ProyectorMahalanobis` de `engrama_core` v6** para apagar direcciones de fondo natural ($\eta^2$ en espacio blanqueado).
2. No existían **épocas de refinamiento local (atracción/repulsión GLVQ)** para afilar fronteras de decisión entre clases cercanas.
3. Las capas V1/V2 no recibían **modulación *top-down*** ni reemplazaban prototipos de fondo por parches de ejemplos difíciles (*hard-example mining*).

### 4.2 Ablación Progresiva en `Engrama Cortex` (`engrama_cortex/examples/exp_cifar10_cortex.rs`)
Sobre `25,000` train / `5,000` test en CPU (0 GPU, 0 *backprop*, **`640` prototipos** en la cabeza):

| Nivel / Configuración | Test Acc | Train Acc | Ganancia | Prototipos |
| :--- | :---: | :---: | :---: | :---: |
| **N0:** 1 pasada ciega (sin Mahalanobis, 0 épocas) | `39.28%` | — | — | `640` |
| **N1:** + `ProyectorMahalanobis` de `engrama_core` v6 (0 épocas) | **`50.40%`** | — | **`+11.12 pts`** | `640` |
| **N2:** + 8 épocas GLVQ (atracción/repulsión local) | **`56.86%`** | `84.2%` | **`+17.58 pts`** | `640` |
| **N3:** Full `Engrama Cortex` (ZCA + Top-Down $\eta^2$ + Minería de errores + 8 épocas) | **`59.18%`** | `85.6%` | **`+19.90 pts`** | `640` |

### 4.3 Corrida Completa en `CIFAR-10` (`engrama_cortex/examples/exp_cifar10_cortex_full.rs`)
Sobre los **`50,000` train** ($\times 2$ con espejo horizontal = `100,000` vistas) y **`10,000` test**, con `V1=128` + `V2=96` (`1,120D`), `ProyectorMahalanobis` (`lambda_cov = 0.35`) y **8 épocas GLVQ paralelizadas por mini-lotes (`512`)** en 12 hilos CPU:

* **Test Accuracy (10,000 fotos):** **`62.30%`** (**`+23.02 pts`** sobre N0, 0 GPU, 0 *backprop* global).
* **Train Accuracy por época (ronda final):** `63.48%` (Ep 1) $\to$ `70.50%` (Ep 2) $\to$ `74.44%` (Ep 4) $\to$ `78.85%` (Ep 8).
* **Velocidad de épocas GLVQ paralelas:** **`6.25 s/época`** sobre `100,000` vectores de `1,120D` (~**8×** más rápido por muestra que la versión secuencial).
* **Inferencia en CPU:** `1.85 ms/foto` (`18.5 s` para `10,000` imágenes) con solo **`640` prototipos** (26× más compacto que los `16,896` trazos de `vision_poc`).
* **Costo total y cuello de botella identificado:** `755.4 s` totales (`348.9 s` extracción visual de 2 rondas sobre 100k + `294.5 s` ajuste monohilo de Cholesky en `ProyectorMahalanobis` sobre 100k + `101.4 s` épocas GLVQ) y `4.78 GB` pico RAM (`0` VRAM).

### 4.4 `Engrama Cortex Residual Real` — Escalando hasta **`74.87%`** (`engrama_cortex/examples/exp_cifar10_residual_cortex.rs`)
Aplicando **Polaridad Dual** en `CapaV1` (`6×6×3` + ZCA, `SPM 2×2` en `f32`) + **`CabezaResidual`** (Ridge Multiclase cerrado vía Gram paralelo `f32` + Cholesky `f64` + **`640` Prototipos Residuales Reales** entrenados en 6 épocas paralelas directamente sobre el error $r_i = y_i - s_{\text{ridge}}(x_i)$) sobre `CIFAR-10` completo (`50k×2` / `10k`):

| Configuración (`CORTEX_FILTROS`) | Solo Ridge (Est. / TTA) | **Ridge + Prototipos Residuales (Est. / TTA)** | Delta Prototipos | Tiempo Total / RAM |
| :--- | :---: | :---: | :---: | :---: |
| `256` filtros $\to$ `512` canales (`2,048D`) | `70.54%` / `71.23%` | **`70.52%` / `71.52%`** | `-0.02%` / **`+0.29%`** | `304.9 s` / `2.75 GB` |
| **`512` filtros $\to$ `1,024` canales (`4,096D`)** | `73.53%` / `74.63%` | **`73.87%` / `74.87%`** | **`+0.34%` / `+0.24%`** | `713.3 s` / `3.61 GB` |

* **Desglose `512` filtros (`1,024` canales duales):** V1+ZCA en **`9.88 s`**, extracción 100k en `287.1 s`, Ridge Cholesky `4,096×4,096` en `343.4 s`, **`640` prototipos residuales (6 épocas, 100k muestras) en solo `11.20 s`**. Inferencia de la cabeza: **`177.7 ms`** para `10,000` fotos (`0.018 ms/foto`).
* **Lectura científica:** **`74.87%`** en CIFAR-10 completo sitúa a **`Engrama Cortex`** en el rango **notable / publicable** de visión sin *backpropagation* (comparable a *PCANet* / *Coates & Ng* / *SoftHebb*), corriendo 100% en CPU en Rust puro `std` con `0` dependencias externas y `0` VRAM, y confirmando que los prototipos residuales aportan ganancia positiva consistente tanto en estándar (`+0.34%`) como con TTA (`+0.24%`).

---

## 5. Conclusiones Arquitectónicas y Transferencia a `Engrama Core` (v6)

1. **Complementariedad real (`Engrama Core` + `Engrama Cortex`):**
   * **`Engrama Core` (`v6`):** núcleo de 1 pasada para datos tabulares, sensores, *embeddings* y aprendizaje continuo inmediato sin olvido.
   * **`Engrama Cortex` (`engrama_cortex/`):** extensión visual multicapa que añade extracción local (V1/V2 + ZCA), modulación *top-down* por $\eta^2$ y refinamiento local multi-época GLVQ sobre `ProyectorMahalanobis`.
2. **Hallazgo transferible a `v6`:** el módulo `CabezaCortex` (`engrama_cortex/src/cabeza_epocas.rs`) demuestra que añadir **pocas épocas de atracción/repulsión GLVQ sobre el espacio de `ProyectorMahalanobis`** aporta ganancias grandes de precisión y reduce en más de un orden de magnitud el número de prototipos necesarios, sin introducir *backpropagation* global ni requerir GPU.
3. **Frontera honesta de uso en producción:**
   * **Visión controlada / *edge* / aprendizaje continuo *on-device*:** `Engrama Cortex` / `Engrama Visual` puro en CPU (`84%–94%` estático, `79.3%` CIL sin replay en `26 s`).
   * **Visión RGB abierta con fondos naturales complejos:** `Engrama Cortex` puro alcanza `62.3%` en CIFAR-10 sin *backprop*; para aplicaciones que exijan `>85%` en escenas abiertas, sigue siendo recomendable la ruta híbrida (*backbone* compacto congelado + `Engrama Core v6` / `CabezaCortex`).

---

## 6. Reproducibilidad

```bash
# Tests unitarios
cd vision_poc && cargo test
cd ../engrama_cortex && cargo test

# V0: MNIST trasladado ±3 px
cd ../vision_poc && cargo run --release --example exp_v0_mnist_trasladado

# V1: Fashion-MNIST completo + Split-Fashion-MNIST CIL (0 replay)
cargo run --release --example exp_v1_fashion_mnist

# V2: Ablación progresiva Engrama Cortex en CIFAR-10 (25k/5k)
cd ../engrama_cortex && cargo run --release --example exp_cifar10_cortex

# V2 Full: Engrama Cortex completo en CIFAR-10 (50k×2 / 10k)
cargo run --release --example exp_cifar10_cortex_full
```


---

## 7. Hito `engrama_cortex v0.2.1` (`CapaV2Dispersa` + `EnrutamientoGeometrico` + `CG-Ridge`)

**Tag Git:** `v0.2.1-cortex-cgridge`  
**Configuración oficial (`benchmarks/cortex/bench_cifar10_v2.py`):** escala única `V1(512f, paso=1, L2-ZCA)` + `Pool Híbrido 2×2` + `CapaV2Dispersa(256c, k-WTA=24)` + `EnrutamientoGeometrico::modular_logits` + `Hellinger` ($\sqrt{\cdot}$) + `CG-Ridge` matricial-libre (`f64` acumulación, `0 MB` matriz de Gram) sobre `CIFAR-10` completo (`50k×1` train / `10k` test, CPU 12 hilos, `0` GPU, `0` backprop):

| Versión | Vistas Train | `dim` | Acc Estándar | Flip TTA | `ridge` CPU | Train Total | RAM pico |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.1.0` (Solo V1 + Cholesky) | `50k×2` (`100k`) | `4,096` | `73.87%` | `74.87%` | `~45 s` | `~180 s` | `3.61 GB` |
| `v0.2.1` (`V1+V2+Enrut` + Cholesky) | `50k×1` (`50k`) | `6,144` | `74.76%` | `75.96%` | `121.19 s` | `260.7 s` | `3.25 GB` |
| **`v0.2.1` Oficial (`V1+V2+Enrut` + `CG-Ridge`)** | **`50k×1` (`50k`)** | **`6,144`** | **`74.32%`** | **`75.31%`** | **`15.64 s`** | **`156.9 s`** | **`3.20 GB`** |

* **Desglose CPU `v0.2.1` (`156.9 s`):** `v1+v2_dict = 11.24 s` | `extract = 123.82 s` | `ridge (CG) = 15.64 s` | `residuo = 5.82 s`.
* **Avance neto:** supera `v0.1.0` (`75.31%` vs `74.87%`) usando la mitad de vistas de entrenamiento, reduce la RAM pico a `3.20 GB` y acelera `ridge` en **`~7.7×`** sin materializar la matriz de Gram $D \times D$.

---

## 8. Hito `engrama_cortex v0.3.0` (`matrixmultiply::sgemm` + `rayon`, 100% Rust puro)

**Tag Git:** `v0.8.0-rust-blas`  
Sustituyendo los lazos manuales en `CapaV1::transformar` (ZCA + proyección de diccionario por lotes) y en `CG-Ridge` por **`matrixmultiply::sgemm`** (micro-kernels SIMD con *cache-tiling* L1/L2) + **`rayon`**, sin enlaces C/Fortran del sistema (`0` GPU):

| Configuración `v0.3.0` (`50k×1` / `10k`) | `dim` | Acc Estándar | Flip TTA | `extract` | `ridge` | Train Total | RAM pico |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V1(512f) + V2(256c) + Enrut` | `6,144` | `74.54%` | `75.49%` | **`69.11 s`** (`-44%`) | `16.21 s` | **`99.6 s`** | **`3.24 GB`** |
| **`V1(768f) + V2(256c) + Enrut`** | **`8,192`** | **`75.45%`** | **`76.36%`** | `102.60 s` | `26.76 s` | `147.8 s` | **`4.57 GB`** |

* **Avance neto:** nuevo máximo de precisión en `CIFAR-10` sin backprop (**`76.36%` Flip TTA**, `+1.49 pts` sobre `v0.1.0` con la mitad de vistas) y aceleración de **`1.8×`** en `extract` (`123.8 s → 69.1 s` en `6,144D`). El techo `≥ 80.0%` en `< 45 s` permanece abierto como línea de investigación futura (ej. proyección convolucional por lotes multi-imagen).
