# `Engrama Cortex`: Percepción Visual Multicapa sin Retropropagación Global en CPU y Rust Puro (`74.87%` en CIFAR-10 y `79.30%` en Aprendizaje Continuo sin *Replay*)

**Autor:** Vigmar José Carlo Morales  
**Afiliación:** Investigador Independiente — Proyecto Engrama  
**Contacto:** vigmarcarlo@gmail.com  
**Código y reproducibilidad:** `engrama_cortex` v0.1.0 sobre `engrama_core` v0.6.0 (Rust `std` puro, `0` dependencias externas, `0` GPU / `0` VRAM)  
**Fecha:** Diciembre 2026  

---

## Resumen

El entrenamiento de redes convolucionales mediante retropropagación global (*backpropagation*) ha dominado la visión por computador, pero exige GPUs, actualizaciones globales no biológicas y sufre olvido catastrófico al aprender categorías de forma secuencial. Como complemento perceptual de **`engrama_core` v6**, presentamos **`Engrama Cortex`**, una arquitectura visual multicapa implementada íntegramente en Rust `std` (`0` dependencias externas, `0` VRAM) que opera directamente sobre píxeles crudos ($H \times W \times C$) sin retropropagación global.

El diseño combina cinco mecanismos locales y didácticamente auditables: (1) extracción de parches con normalización local de contraste (LCN), blanqueo ZCA y poda de fondo (*sparsity* espacial nativa que descarta hasta `49.2%` de parches en `0` operaciones); (2) capa convolucional compartida (`CapaV1`) con aprendizaje hebbiano competitivo, homeostasis (*conscience mechanism*) y **polaridad dual** (canales positivos y negativos por filtro); (3) agregación jerárquica `V1 → V2` y Pirámide Espacial (`SPM`) con congelación de representaciones tras la Tarea 0 para eliminar la deriva de representación (*representation drift*) en aprendizaje continuo; (4) proyección de Mahalanobis regularizada (`engrama_core`) + modulación *top-down* por $\eta^2$ y refinamiento local multi-época GLVQ; y (5) **`CabezaResidual`**, que combina una base lineal multiclase (Ridge cerrado vía matriz de Gram paralela + Cholesky) con **`640` prototipos residuales** entrenados localmente sobre el error $r_i = y_i - s_{\text{ridge}}(x_i)$.

Evaluado exclusivamente en CPU (12 hilos, `0` GPU) sobre una escalera progresiva de tres benchmarks públicos:
1. **`V0` (Equivariancia — `MNIST` trasladado $\pm 3$ px sin *data augmentation*):** `94.26%` centrado y **`79.12%`** trasladado (**`+31.94` puntos** sobre `engrama_core` plano, entrenando **`11.8×` más rápido** en `5.69 s`, `0.13 ms`/imagen).
2. **`V1` (Formas y Aprendizaje Continuo — `Fashion-MNIST` `60k/10k`):** **`84.41%`** estático y **`79.30%`** final (**`86.41%`** *Average Incremental Accuracy*) en **`Split-Fashion-MNIST` CIL** (5 tareas, **`0` *replay***, sin ID de tarea) en `26.09 s` de CPU, demostrando además empíricamente por qué expandir canales dinámicamente induce *representation drift* (`61.20%`, `0.0%` en T0).
3. **`V2` (Escenas RGB naturales — `CIFAR-10` completo `50k×2 / 10k`):** ablación controlada desde **`39.28%`** (1 pasada ciega) $\to$ **`50.40%`** (+Mahalanobis) $\to$ **`59.18%`** (+ZCA + *top-down* + GLVQ) $\to$ **`62.30%`** (corrida completa) $\to$ **`73.87%`** estándar y **`74.87%`** con *Flip TTA* (`512 → 1,024` canales duales + `640` prototipos residuales entrenados en `11.2 s`, inferencia de cabeza en `0.018 ms`/imagen, `3.61 GB` RAM, `0` VRAM). Estos resultados sitúan a `Engrama Cortex` en el rango publicable de visión sin *backprop* (comparable a *Coates & Ng*, *PCANet* y *SoftHebb*).

**Palabras clave:** Visión sin *backpropagation*, aprendizaje hebbiano convolucional, blanqueo ZCA, aprendizaje continuo visual sin *replay*, prototipos residuales, GLVQ, Rust `std` en CPU.

---

## Abstract

Training convolutional neural networks via global backpropagation dominates computer vision, yet demands GPUs, biologically implausible global weight transport, and suffers catastrophic forgetting under sequential class learning. As the perceptual counterpart to **`engrama_core` v6**, we introduce **`Engrama Cortex`**, a multilayer visual architecture implemented in pure Rust `std` (`0` external dependencies, `0` VRAM) that operates directly on raw pixels ($H \times W \times C$) without global backpropagation.

The architecture integrates five local, auditable mechanisms: (1) patch extraction with local contrast normalization (LCN), ZCA whitening, and native background pruning (skipping up to `49.2%` of flat patches in `0` operations); (2) a spatially shared convolutional engram layer (`CapaV1`) trained via competitive Hebbian learning with conscience homeostasis and **dual-polarity** channels; (3) hierarchical `V1 → V2` Spatial Pyramid pooling (`SPM`) with representation freezing after Task 0 to eliminate representation drift in continual learning; (4) regularized Mahalanobis projection (`engrama_core`), top-down $\eta^2$ modulation, and local multi-epoch GLVQ refinement; and (5) **`CabezaResidual`**, pairing a closed-form multiclass Ridge base (parallel Gram + Cholesky) with **`640` residual prototypes** trained locally on $r_i = y_i - s_{\text{ridge}}(x_i)$.

Evaluated strictly on CPU (12 threads, `0` GPU) across a progressive three-stage benchmark ladder: (1) on **shifted MNIST ($\pm 3$ px, 0 augmentation)**, it reaches `94.26%` centered and **`79.12%`** shifted (**`+31.94` pts** over flat `engrama_core`, `11.8×` faster training at `5.69 s`); (2) on **Fashion-MNIST (`60k/10k`)**, it achieves **`84.41%`** static and **`79.30%`** final (**`86.41%`** average incremental accuracy) on **replay-free Split-Fashion-MNIST CIL** (`26.09 s` CPU), while empirically isolating representation drift under additive channel growth (`61.20%`); and (3) on **full RGB CIFAR-10 (`50k×2 / 10k`)**, progressive ablation advances from **`39.28%`** (blind single pass) to **`50.40%`** (+Mahalanobis), **`59.18%`** (+ZCA + top-down + GLVQ), **`62.30%`** (full GLVQ), and **`73.87%`** standard / **`74.87%`** Flip TTA with dual-polarity ZCA + `CabezaResidual` (`640` residual prototypes trained in `11.2 s`, `0.018 ms`/image head inference, `3.61 GB` RAM, `0` VRAM), placing `Engrama Cortex` squarely in the publishable backpropagation-free vision range alongside Coates & Ng, PCANet, and SoftHebb.

**Keywords:** Backpropagation-free vision, convolutional Hebbian learning, ZCA whitening, replay-free visual continual learning, residual prototypes, GLVQ, pure Rust CPU inference.

---

## 1. Introducción

En el trabajo compañero sobre **`engrama_core` v6** (Carlo Morales, 2026), demostramos que una unidad computacional relacional sin retropropagación global supera a los métodos clásicos en aprendizaje continuo sin *replay* (`96.06%` en `Split-MNIST`), detección *Zero-Day* (`100%` en `AI4I 2020`) y memoria sobre *embeddings* congelados (`84.40%` en `Split-Fashion-MNIST` + `100%` rechazo OOD). Sin embargo, también señalamos con honestidad una frontera abierta: cuando una unidad prototípica plana recibe **píxeles crudos** de imágenes desplazadas o escenas RGB naturales con fondos complejos, la distancia Euclidiana/Coseno se degrada rápidamente.

Este artículo aborda directamente esa frontera mediante **`Engrama Cortex`**: una corteza visual multicapa construida sobre `engrama_core` que responde a una pregunta científica concreta:
> *¿Hasta dónde puede llegar una arquitectura visual engramática sobre píxeles crudos —en equivariancia a traslación, aprendizaje continuo visual sin replay y escenas RGB naturales (`CIFAR-10`)— operando 100% en CPU, sin retropropagación global y sin dependencias externas?*

---

## 2. Intuición Didáctica: Por qué Falla un Engrama Plano en Píxeles Crudos y Cómo lo Resuelve `Engrama Cortex`

Para entender `Engrama Cortex` sin perderse en detalles de implementación, basta visualizar **cuatro obstáculos físicos** de los píxeles crudos y la solución local que introduce cada bloque:

1. **Obstáculo 1 — Un borde desplazado 2 píxeles parece otro objeto:** si comparamos dos imágenes píxel a píxel, mover un dígito 3 píxeles a la derecha dispara la distancia $L_2$.
   * *Solución (`CapaV1` compartida + `SPM`):* en lugar de un prototipo por imagen completa, un **único diccionario pequeño de prototipos locales** ($5 \times 5$ o $6 \times 6$) se desliza por toda la imagen (*weight/prototype sharing*), seguido de agrupación en Pirámide Espacial (`SPM 2×2`), logrando **equivarianza a traslación** nativa.
2. **Obstáculo 2 — Iluminación y fondo plano desperdician cómputo:** en dígitos o inspecciones visuales, casi la mitad de la imagen es fondo uniforme.
   * *Solución (`LCN` + `ZCA` + poda de fondo):* cada parche se normaliza localmente (invarianza a brillo/contraste), los parches planos ($\sigma < \tau_{\text{fondo}}$) se descartan con **`0` operaciones**, y en escenas RGB naturales el blanqueo **ZCA** elimina la correlación entre píxeles vecinos para que emerjan bordes y contrastes de color nítidos.
3. **Obstáculo 3 — Deriva de representación (*representation drift*) en aprendizaje continuo:** si una capa visual sigue añadiendo canales nuevos al cambiar de tarea y renormaliza el descriptor global, las coordenadas de las tareas antiguas se desplazan y su precisión colapsa.
   * *Solución (`Modo A` congelado tras T0):* congelar el vocabulario visual V1/V2 tras la primera tarea garantiza **deriva matemática exactamente `0`**; las primitivas de bordes y curvas aprendidas con dos prendas iniciales generalizan al resto del dataset sin guardar ninguna imagen de *replay*.
4. **Obstáculo 4 — Fondos naturales RGB ahogan la memoria de 1 pasada:** en `CIFAR-10`, los cielos, pasto y sombras dominan la varianza de la distancia Euclidiana.
   * *Solución (`ProyectorMahalanobis` + `GLVQ` + `CabezaResidual`):* primero descorrelacionamos y apagamos direcciones irrelevantes con `ProyectorMahalanobis` (`+11.1 pts` inmediatos sin épocas); luego usamos **polaridad dual** (activación positiva y negativa por filtro), una base lineal Ridge multiclase y **`640` prototipos residuales** entrenados localmente sobre el error de la base lineal.

```mermaid
flowchart LR
    I["Imagen cruda H×W×C"] --> P["Parches k×k + LCN / ZCA\n(Poda de fondo σ < τ)"]
    P --> V1["CapaV1 Compartida\n(Hebb + Homeostasis + Polaridad Dual)"]
    V1 --> SPM["Pooling + Pirámide Espacial\n(SPM 2×2 → Invarianza a traslación)"]
    SPM --> M["ProyectorMahalanobis / Gram f32\n(Descorrelación de fondo RGB)"]
    M --> C["CabezaResidual / GLVQ\n(Ridge Multiclase + 640 Prototipos Residuales)"]
    C --> Y["Predicción + Trazabilidad Visual"]
```

---

## 3. Trabajo Relacionado

`Engrama Cortex` se inscribe en la literatura de **aprendizaje visual biológicamente plausible y sin retropropagación global**:
* **Aprendizaje de diccionarios locales + ZCA (Coates & Ng, 2011):** demostró que una sola capa de parches blanqueados con ZCA + k-means + pooling espacial y clasificador lineal alcanza `~70%–79%` en `CIFAR-10` sin *backprop*. `Engrama Cortex` adopta ZCA y polaridad dual en Rust `std` sin dependencias, añadiendo poda de fondo nativa, aprendizaje continuo visual sin *replay* (`Split-Fashion-MNIST`) y **prototipos residuales** entrenados localmente sobre el error lineal.
* ***PCANet* (Chan et al., 2015) y *Scattering Networks* (Bruna & Mallat, 2013):** construyen jerarquías de filtros sin gradientes globales (`~77%–78%` en `CIFAR-10` con múltiples etapas y SVM); `Engrama Cortex` mantiene plasticidad hebbiana local, trazabilidad de filtros y compatibilidad directa con la memoria episódica de `engrama_core`.
* ***SoftHebb* (Journé et al., 2023) y *Forward-Forward* (Hinton, 2022):** muestran que reglas estrictamente locales alcanzan `~75%–80%` en `CIFAR-10` en GPU; `Engrama Cortex` logra **`74.87%`** en **100% CPU (`0` VRAM, `0` dependencias externas)** con solo `640` prototipos en la cabeza.
* ***GLVQ* (Sato & Yamada, 1995):** la atracción del prototipo correcto y repulsión del prototipo rival más cercano permite refinar fronteras localmente sin retropropagación a través de capas previas.

---

## 4. Arquitectura de `Engrama Cortex`

### 4.1 `CapaV1`: Parches, Normalización, ZCA y Polaridad Dual
Dada una imagen $I \in \mathbb{R}^{H \times W \times C}$, se extraen parches $P_{i,j} \in \mathbb{R}^{k \times k \times C}$ con normalización local de contraste:
$$\tilde{P}_{i,j} = \frac{P_{i,j} - \mu_{i,j}}{\sqrt{\sigma_{i,j}^2 + \epsilon_0}}$$
Si $\sigma_{i,j} < \tau_{\text{fondo}}$, el parche se poda en `0` operaciones. En imágenes RGB naturales (`CIFAR-10`), se aplica blanqueo **ZCA** ($P_{\text{zca}} = U \operatorname{diag}((\Lambda + \epsilon_{\text{zca}})^{-1/2}) U^T \tilde{P}$) sobre el muestreo de parches. Un banco de $M$ prototipos visuales $d_1, \dots, d_M$ se aprende de forma competitiva Hebbiana con homeostasis (*conscience mechanism*) para evitar unidades muertas. Con **polaridad dual**, cada filtro $d_m$ produce dos canales no negativos:
$$a^+_m(p) = \max(0, \; \langle p, d_m \rangle - \theta), \qquad a^-_m(p) = \max(0, \; -\langle p, d_m \rangle - \theta)$$
duplicando la expresividad ($512 \to 1{,}024$ canales) sin duplicar el costo de aprendizaje del diccionario.

### 4.2 Agregación Espacial (`SPM`) y Estabilidad en Aprendizaje Continuo
Los mapas de activación se resumen mediante **Pirámide Espacial (`SPM 2×2`)** (cuatro cuadrantes con pooling espacial), produciendo un descriptor de dimensión $4 \times 2M$ (ej. `4,096D` para `512` filtros duales) invariante a pequeños desplazamientos. En aprendizaje continuo visual (*Class-Incremental Learning*), congelar `V1`/`V2` tras la Tarea 0 (`Modo A`) mantiene fijo el espacio de coordenadas para todos los prototipos posteriores en `engrama_core`.

### 4.3 Refinamiento Local `GLVQ` y `CabezaResidual`
Exploramos dos cabezas locales sin *backpropagation* global:
1. **`CabezaCortex` (Mahalanobis + GLVQ paralelo):** proyecta el descriptor mediante `ProyectorMahalanobis` de `engrama_core`, inicializa $P = 640$ prototipos por clase y aplica $E = 8$ épocas paralelas por mini-lotes (`512`) de atracción al prototipo aliado más cercano $p^+$ y repulsión al rival más cercano $p^-$.
2. **`CabezaResidual` (Ridge Multiclase + Prototipos Residuales Reales):** resuelve en forma cerrada una base lineal multiclase $S_{\text{ridge}}(x) = x W_{\text{ridge}} + b$ mediante matriz de Gram paralela en `f32` + Cholesky en `f64`, y entrena **`640` prototipos residuales** en 6 épocas paralelas directamente sobre el vector de error multiclase:
   $$r_i = y_i - S_{\text{ridge}}(x_i), \qquad \hat{s}(x) = S_{\text{ridge}}(x) + \gamma \, \hat{r}_{\text{proto}}(x)$$
   combinando la precisión global del plano lineal con correcciones no lineales locales en solo `11.2 s` sobre `100,000` vistas.

---

## 5. Escalera Experimental (Criterios Go / No-Go en CPU Pura)

Todos los experimentos se ejecutaron en **CPU pura** (`AMD Ryzen 5 5600G`, 12 hilos, Linux x86\_64, **`0` GPU / `0` VRAM**, Rust `--release` `std` puro, `0` dependencias externas).

### 5.1 Etapa `V0` — Equivariancia a Traslación (`MNIST` $\pm 3$ px, `0` *augmentation*)
Entrenado en 1 pasada sobre `20,000` dígitos centrados; evaluado en `5,000` centrados y los mismos `5,000` desplazados aleatoriamente $\pm 3$ px:

| Modelo | Centrado | Trasladado ($\pm 3$ px) | Caída | Train CPU | Inferencia 5k | Trazos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `engrama_core` plano (`784D`) | `92.28%` | `47.18%` | `-45.10%` | `67.04 s` | `2,708.3 ms` | `3,355` |
| **`Engrama Visual V1` (`48p` + `SPM`)** | **`94.26%`** | **`79.12%`** | **`-15.14%`** | **`5.69 s`** | **`642.2 ms`** | **`949`** |

`CapaV1` mejora **`+31.94` puntos** bajo traslación, entrena **`11.8×` más rápido** (`0.13 ms`/imagen), poda **`49.2%`** de parches de fondo en `0` operaciones y aprende `48/48` filtros limpios de bordes y esquinas sin *dead units* en `0.10 s`.

### 5.2 Etapa `V1` — Formas y Aprendizaje Continuo sin *Replay* (`Fashion-MNIST` `60k/10k`)
Sobre el dataset completo (`60,000` train / `10,000` test, píxeles crudos `28×28`):
* **Estático (1 pasada CPU):** Solo V1 (`48p`): `82.82%` (`75.7 s`) $\to$ **V1 + V2 (`32p + 64p`, `480D`): `84.41%`** (`11,029` trazos, `0.28 ms`/imagen).
* **`Split-Fashion-MNIST` CIL (5 tareas `{0,1}…{8,9}`, `0` *replay*, SIN ID de tarea):**

| Estrategia Anti-Deriva | Dataset | Acc Final (10C) | Avg Inc Acc | Olvido ($F_5$) | Tiempo CPU | Acc final `[T0..T4]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Modo A: V1+V2 congelados tras T0** | **60k / 10k** | **`79.30%`** | **`86.41%`** | **`17.50%`** | **`26.09 s`** | **`[71.7%, 71.2%, 82.4%, 75.2%, 96.0%]`** |
| Modo A (referencia 20k/5k) | 20k / 5k | `77.58%` | `84.99%` | `15.63%` | `67.46 s` | `[76.4%, 74.6%, 76.9%, 64.6%, 95.1%]` |
| Modo B: V2 aditivo (20k/5k) | 20k / 5k | `61.20%` | `63.18%` | `40.87%` | `48.45 s` | `[0.0%, 56.6%, 79.2%, 74.2%, 95.3%]` |

**Hallazgo clave:** congelar V1/V2 tras T0 permite que primitivas aprendidas únicamente con *Camisetas y Pantalones* generalicen para clasificar *Bolsos y Botines* (T4) al `96.0%`, logrando **`79.30%` global con `0` *replay*** en `26.09 s` (`1.1 GB` RAM), mientras el Modo B demuestra experimentalmente el colapso por *representation drift* (`0.0%` en T0).

### 5.3 Etapa `V2` — Prueba de Fuego en Escenas RGB Naturales (`CIFAR-10`)

#### A. Ablación Progresiva (`25k` train / `5k` test, `640` prototipos, CPU)
| Nivel / Configuración | Test Acc | Train Acc | Ganancia | Prototipos |
| :--- | :---: | :---: | :---: | :---: |
| **N0:** 1 pasada ciega (sin Mahalanobis, 0 épocas) | `39.28%` | — | — | `640` |
| **N1:** + `ProyectorMahalanobis` (`engrama_core`) | **`50.40%`** | — | **`+11.12 pts`** | `640` |
| **N2:** + 8 épocas GLVQ (atracción/repulsión local) | **`56.86%`** | `84.2%` | **`+17.58 pts`** | `640` |
| **N3:** Full `Engrama Cortex` (ZCA + *Top-Down* $\eta^2$ + Minería + 8 ép.) | **`59.18%`** | `85.6%` | **`+19.90 pts`** | `640` |

En la corrida completa con GLVQ (`50k×2` / `10k`, `V1=128 + V2=96`, `1,120D`, `640` prototipos), `Engrama Cortex` alcanzó **`62.30%`** (`6.25 s`/época en 12 hilos, `1.85 ms`/foto).

#### B. `Engrama Cortex Residual` Completo (`50k×2` / `10k`, Polaridad Dual + ZCA + `CabezaResidual`)
| Configuración (`CORTEX_FILTROS`) | Solo Ridge (Est. / TTA) | **Ridge + Prototipos Residuales (Est. / TTA)** | Delta Prototipos | Tiempo Total / RAM |
| :--- | :---: | :---: | :---: | :---: |
| `256` filtros $\to$ `512` canales (`2,048D`) | `70.54%` / `71.23%` | **`70.52%` / `71.52%`** | `-0.02%` / **`+0.29%`** | `304.9 s` / `2.75 GB` |
| **`512` filtros $\to$ `1,024` canales (`4,096D`)** | `73.53%` / `74.63%` | **`73.87%` / `74.87%`** | **`+0.34%` / `+0.24%`** | `713.3 s` / `3.61 GB` |

* **Desglose `512` filtros (`1,024` canales duales):** diccionario V1+ZCA en **`9.88 s`**, extracción de `100,000` vistas en `287.1 s`, Ridge Cholesky `4,096×4,096` en `343.4 s` y **`640` prototipos residuales (6 épocas sobre `100k` muestras) en solo `11.20 s`**. La inferencia de la cabeza toma **`177.7 ms`** para las `10,000` imágenes (**`0.018 ms`/imagen**).
* **Consistencia del residuo:** los `640` prototipos residuales aportan ganancia positiva tanto en evaluación estándar (**`+0.34%`**) como con *Flip TTA* (**`+0.24%`**), alcanzando **`74.87%`** en CIFAR-10 completo con `0` retropropagación global, `0` VRAM y `0` dependencias externas.

---

## 6. Discusión, Límites Honestos y Conclusiones

`Engrama Cortex` cierra el ciclo conceptual de la Arquitectura Engramática demostrando que sus principios locales también escalan a **píxeles crudos** en CPU pura:
* **Donde es directamente aplicable hoy:** visión controlada, inspección industrial *edge* y aprendizaje continuo visual *on-device* sin nube ni GPU (`84%–94%` estático, `79.3%` CIL sin *replay* en `26 s`).
* **Frontera honesta en visión natural abierta:** aunque **`74.87%`** en `CIFAR-10` es un resultado sólido y competitivo dentro de la literatura sin *backpropagation* (*Coates & Ng*, *PCANet*, *SoftHebb*), las redes profundas entrenadas con gradientes en GPU siguen superando el `90%–95%` en escenas abiertas complejas. Por ello, para aplicaciones industriales que exijan `>85%` en escenas abiertas con presupuesto de GPU previo, la ruta óptima sigue siendo el enfoque híbrido (*backbone* congelado + `engrama_core`, demostrado en el Artículo 1); mientras que para entornos sin *backprop*, sin GPU o con aprendizaje continuo visual puro, **`Engrama Cortex`** establece una base reproducible, transparente y de cero dependencias en Rust.

---

## Referencias

1. Bruna, J., & Mallat, S. (2013). Invariant scattering convolution networks. *IEEE TPAMI*, 35(8), 1872–1886.
2. Carlo Morales, V. J. (2026). *Arquitectura Engramática (`engrama_core` v6): Una Unidad Computacional Relacional sin Dependencias para Aprendizaje Continuo sin Replay, Detección Zero-Day e Inferencia Edge Auditable*. Proyecto Engrama.
3. Chan, T. H., Jia, K., Gao, S., Lu, J., Zeng, Z., & Ma, Y. (2015). PCANet: A simple deep learning baseline for image classification? *IEEE TIP*, 24(12), 5017–5032.
4. Coates, A., Ng, A. Y., & Lee, H. (2011). An analysis of single-layer networks in unsupervised feature learning. *AISTATS*, 215–223.
5. Hinton, G. (2022). The Forward-Forward algorithm: Some preliminary investigations. *arXiv:2212.13345*.
6. Journé, A., Rodriguez, H. G., Guo, Q., & Moraitis, T. (2023). Hebbian deep learning without feedback. *ICLR 2023* (*SoftHebb*).
7. Lazebnik, S., Schmid, C., & Ponce, J. (2006). Beyond bags of features: Spatial pyramid matching for recognizing natural scene categories. *CVPR*, 2169–2178.
8. Sato, A., & Yamada, K. (1995). Generalized learning vector quantization. *NeurIPS*, 8, 423–429.


---

## Extensión `engrama_cortex v0.2.1`: `CapaV2Dispersa`, `CG-Ridge` y Bucle Cortical-Hipocampal

En `v0.2.1`, `CapaV2Dispersa` introduce inhibición lateral `k-WTA` en formato CSR (`>96%` ceros reales), pooling híbrido `Max + L2`, consenso geométrico (`EnrutamientoGeometrico::modular_logits`) y transformación de Hellinger ($\sqrt{\cdot}$). Al reemplazar Gram+Cholesky por **Gradiente Conjugado matricial-libre (`CG-Ridge`)** con acumulación `f64` (`0 MB` de matriz de Gram), `ridge` sobre `6,144D` baja de `121.2 s` a **`15.64 s`**, alcanzando **`75.31%` Flip TTA** (`74.32%` estándar) en `CIFAR-10` con `50k×1` vistas en **`156.9 s`** y **`3.20 GB`** de RAM pico. El bucle condicional `inferir_con_bucle_core` (acoplado a `engrama_core v0.7.1`) dispara la 2da pasada focalizada solo en `3.8%` de imágenes limpias (`80.20%`, `p50 = 636 µs`), escalando a `22.0%` bajo ruido ($\sigma=0.20$) y `38.6%` bajo oclusión `8×8` (`+0.40 pts`, `p50 = 697 µs`).
