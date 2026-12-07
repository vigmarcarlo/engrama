# Especificación Técnica — Carril B: `Engrama Visual` (Percepción en Píxeles Crudos sin Retropropagación Global)

**Estado:** Ejecutada y evolucionada a **`Engrama Cortex`** (`engrama_cortex/`, archivo histórico en `vision_poc/`) — ver resultados empíricos completos en `docs/reporte_engrama_cortex_carril_b.md`.
**Premisa:** Diseñar una capa perceptiva engramática capaz de operar directamente sobre imágenes en píxeles crudos ($H \times W \times C$) sin retropropagación global, optimizada para **entrenamiento en CPU común con consumo mínimo de memoria**, logrando **equivarianza a traslación**, **aprendizaje continuo sin olvido** y **trazabilidad visual por parches**.

> **Delimitación científica honesta:** Este carril es investigación de frontera (comparable a *Forward-Forward*, *Predictive Coding*, *Coates & Ng K-Means*, *PCANet/ScatNet* y *Capsule Networks*). Su objetivo **no** es reemplazar a modelos fundacionales masivos (ResNet-152, ViT-Large, CLIP) en visión abierta tipo ImageNet, sino demostrar que para **visión *edge*, inspección industrial, dispositivos embebidos y aprendizaje continuo *on-device*** es posible entrenar y adaptar modelos visuales directamente en CPU —sin GPU, sin reentrenamiento en la nube y sin *replay*— a una fracción del costo computacional del Deep Learning clásico.

---

## 1. Tesis de Eficiencia de Recursos ("Menos Fierro")

El entrenamiento tradicional con *backpropagation* exige hardware pesado (GPUs con abundante VRAM y horas de cómputo) por tres cuellos de botella estructurales que `Engrama Visual` ataca directamente:

| Cuello de botella en Deep Learning | Cómo cambia en `Engrama Visual` | Impacto en hardware |
| :--- | :--- | :--- |
| **Memoria de grafo y optimizador:** requiere guardar activaciones de todas las capas + estados de Adam ($4\times\text{–}10\times$ el tamaño del modelo). | **Plasticidad local por capa:** se entrena de abajo hacia arriba sin grafo de gradientes ni estados de optimizador. | Memoria de entrenamiento $\approx$ memoria de inferencia (decenas de MB en RAM, **0 VRAM**). |
| **Múltiples épocas (50–200 pasadas):** necesita iterar cientos de veces sobre todo el dataset para converger. | **1 pasada con muestreo de parches (*subsampling*):** V1/V2 aprenden su diccionario con una fracción aleatoria de parches; la cabeza supervisada aprende en 1 época. | Entrenamiento en **segundos en CPU** en lugar de minutos/horas en GPU. |
| **Cómputo denso uniforme y reentrenamiento global:** procesa igual el fondo vacío que los bordes; añadir una clase nueva obliga a reentrenar o mantener *replay buffers*. | **Dispersión nativa + aprendizaje continuo sin *replay*:** poda de parches vacíos ($\sigma < \tau_{\text{fondo}}$), activación `top_k` y expansión aditiva de prototipos. | Permite **adaptación *on-device*** (laptop, SBC, edge industrial) sin servidor de entrenamiento. |

> **Frontera honesta de eficiencia:** La inferencia por parche contra $M_1$ prototipos tiene costo base similar a una convolución de $M_1$ filtros; el ahorro real en inferencia proviene de la **poda de fondo**, la **poca profundidad (2 capas perceptivas vs. 18–50)** y el código nativo en Rust (layout contiguo + SIMD/paralelismo por imagen).

---

## 2. Diagnóstico: Por qué `Engrama v5` Falla en Píxeles Crudos

En `v3/experiments/exp04_prueba_fuego_digits_8x8.py`, la jerarquía piramidal (`V2 -> IT`) obtuvo `73.1%` frente al `86.7%` del engrama plano 64D, y ambos pierden precisión si la imagen se desplaza unos pocos píxeles. Existen **4 causas estructurales**:

1. **Ausencia de compartición espacial (*prototype sharing*):** cada parche tenía su propio engrama independiente; una curva aprendida en la esquina superior izquierda no se reconocía en la inferior derecha.
2. **Fragilidad ante traslación y brillo:** la distancia $L_2$/Coseno sobre píxeles crudos se dispara ante desplazamientos de 1–2 píxeles o cambios de iluminación.
3. **Falta de plasticidad no supervisada en capas tempranas (V1/V2):** los parches locales no tienen etiquetas individuales; el sistema debe descubrir su propio vocabulario de primitivas visuales (bordes, esquinas, texturas).
4. **Falta de mezcla relacional de largo alcance:** las CNNs resuelven contexto global apilando profundidad y los Transformers usando *Self-Attention* ($QK^T V$). Un engrama visual necesita un mecanismo engramático equivalente, disperso y acotado en dimensión.

---

## 3. Arquitectura Propuesta: Jerarquía `V1 -> Pool -> V2/V4 -> Atención -> Decisión`

Toda la tubería usa **plasticidad local** (entrenamiento por etapas de abajo hacia arriba, sin backprop global) y mantiene trazabilidad visual desde la primera fase.

### 3.1 Capa V1 — `EngramaConv2D` (Prototipos Visuales Compartidos)
Un **único** engrama visual con un banco de $M_1$ prototipos locales de tamaño $k \times k \times C$ (inicio sugerido: $k=5$, $M_1 \in \{32, 64\}$) se desliza sobre toda la imagen:

1. **Extracción, Normalización Local de Contraste (LCN) y Blanqueamiento (RGB):**
   Para cada parche $P_{i,j} \in \mathbb{R}^{k \times k \times C}$:
   $$\tilde{P}_{i,j} = \frac{P_{i,j} - \mu_{i,j}}{\sqrt{\sigma_{i,j}^2 + \epsilon_0}}$$
   * En escala de grises ($C=1$), $\mu_{i,j}, \sigma_{i,j}$ se calculan sobre todo el parche. En RGB ($C=3$), se evalúa normalización global al parche vs. por canal y se incorpora **ZCA Whitening local** (estimado una sola vez sobre la muestra de parches de entrenamiento) para evitar que los prototipos colapsen en gradientes suaves de color en `CIFAR-10`.
   * **Poda de fondo (*Sparsity* espacial nativa):** si $\sigma_{i,j} < \tau_{\text{fondo}}$ (parche uniforme sin textura ni borde), el parche se marca inactivo y consume **0 operaciones** en la búsqueda de prototipos.

2. **Aprendizaje Competitivo Hebbiano con Muestreo (*Subsampling*):**
   * **Eficiencia de diccionario:** en lugar de iterar sobre los millones de parches de todo el dataset, V1 se entrena sobre una muestra aleatoria de $N_{\text{muestra}}$ parches activos (p. ej., $100\text{k}\text{–}300\text{k}$ parches, suficiente para converger $M_1 \le 128$ prototipos en segundos en CPU).
   * **Selección con homeostasis (*conscience mechanism*):** para evitar que pocos prototipos acaparen todos los parches (*dead units*), el ganador $m^*$ minimiza la distancia efectiva:
     $$d_{\text{eff}}(m) = d_{\cos}(\tilde{P}_{i,j}, p_m) + \lambda_h \left(f_m - \frac{1}{M_1}\right)$$
     donde $f_m$ es la frecuencia móvil exponencial de disparo del prototipo $m$ y $\lambda_h \ge 0$ es la fuerza homeostática.
   * **Consolidación:** si $d_{\cos}(\tilde{P}_{i,j}, p_{m^*}) \le \epsilon_{\text{vis}}$, se actualiza el prototipo ganador y su dispersión interna $\sigma_{m^*}$:
     $$p_{m^*} \leftarrow \text{normalizar}\!\left(\frac{w_{m^*} p_{m^*} + \eta\,\tilde{P}_{i,j}}{w_{m^*} + \eta}\right), \qquad w_{m^*} \leftarrow w_{m^*} + \eta$$
     $$\sigma_{m^*}^2 \leftarrow (1 - \beta)\,\sigma_{m^*}^2 + \beta\,d_{\cos}(\tilde{P}_{i,j}, p_{m^*})^2 \quad (\text{acotado por } \sigma_{\min})$$
   * **Creación:** si $d_{\cos} > \epsilon_{\text{vis}}$ y el banco tiene espacio ($< M_1$), se inserta $\tilde{P}_{i,j}$ como nuevo prototipo con $w = 1$ y $\sigma_m = \sigma_{\text{init}}$.

3. **Inferencia (Mapa de Resonancia Disperso):**
   * Para cada posición activa $(i, j)$, emite un vector disperso $R_{i,j} \in \mathbb{R}^{M_1}$ usando solo los `top_k` prototipos más resonantes ($k \in \{3, 5, 8\}$; se evaluará también *soft-thresholding* $\max(0, \cos - \tau)$ estilo Coates & Ng para evitar fragmentación en V2):
     $$R_{i,j}[m] = \exp\!\left(-\frac{d_{\cos}(\tilde{P}_{i,j}, p_m)^2}{2\sigma_m^2}\right) \quad \text{si } m \in \text{top\_k}, \quad 0 \text{ en otro caso.}$$

### 3.2 Política Anti-Deriva para Aprendizaje Continuo (*Anti-Representation Drift*)
> **Regla crítica de diseño:** Si V1 o V2 reemplazan o desplazan prototipos cuando llegan tareas nuevas en `Split-Fashion-MNIST` o `Split-CIFAR-10`, los vectores de resonancia cambian de coordenadas y provocan **olvido catastrófico indirecto** en la cabeza supervisada `Engrama Core`.

Por ello, en escenarios de aprendizaje continuo se aplican dos modos explícitos (y se comparan en `V1`):
* **Modo A (Diccionario Congelado tras Tarea 1 / Pre-entrenamiento no supervisado):** V1/V2 actúan como extractor fijo y solo la cabeza `Engrama Core` crece ante nuevas clases. Garantiza **deriva exactamente cero**.
* **Modo B (Crecimiento Aditivo sin Destrucción):** se prohíbe reemplazar prototipos existentes y los prototipos consolidados ($w_m > w_{\text{ancla}}$) bloquean su actualización; las novedades visuales solo pueden ocupar ranuras libres reservadas en el banco ($M_{\text{actual}} < M_{\max}$).

### 3.3 Pooling de Invarianza Local (`PoolResonancia`)
* Aplica **Max-Pooling** o **L2-Pooling** espacial sobre ventanas $2 \times 2$ (paso 2) en cada canal de prototipo $m \in \{1, \dots, M_1\}$.
* Absorbe desplazamientos locales de 1–2 píxeles preservando qué primitivas se activaron en cada vecindario y reduciendo la resolución espacial a la mitad.

### 3.4 Capa V2/V4 — `EngramaRelacional2D` (Constelaciones y Geometría)
* Un segundo `EngramaConv2D` opera sobre el mapa de resonancia reducido ($H/2 \times W/2 \times M_1$) con ventanas $3 \times 3$ (dimensión de parche $9 \cdot M_1$; manteniendo $M_1 \in \{32, 64\}$ para evitar explosión dimensional y sparsity extrema).
* Descubre **co-ocurrencias espaciales de primitivas** (ej. dos bordes ortogonales $\to$ esquina; arco + cierre $\to$ bucle).
* **Firma direccional ligera (sin parámetros entrenables):** para cada ventana $3 \times 3$ de V2, se calcula un resumen normalizado de energía y asimetría espacial:
  * $\mu$: energía media de la ventana;
  * $\delta$: desviación/contraste interno (medida de saliencia/disonancia espacial);
  * $\psi_x = \frac{E_{\text{der}} - E_{\text{izq}}}{E_{\text{total}} + \epsilon}$ y $\psi_y = \frac{E_{\text{inf}} - E_{\text{sup}}}{E_{\text{total}} + \epsilon}$ (gradientes de centro de masa horizontal y vertical en $[-1, 1]$).
  * Esta firma se pondera por un factor $\gamma$ (normalizado en norma $L_2$) antes de concatenarse o usarse para modular la resonancia, evitando que las escalas se desbalanceen frente a los $9 \cdot M_1$ canales.

### 3.5 `AtencionEngramatica` (Alternativa Dispersa y Acotada a *Self-Attention*)
En lugar de atención densa $O(N^2)$ entrenada por gradientes (activada en **Fase B3**):
1. **Selección de *Tokens* Salientes:** de las $N$ posiciones espaciales de V2/V4, se seleccionan solo los $T$ tokens con mayor saliencia $\delta$ (típicamente $20\%\text{–}35\%$ de la imagen, ignorando fondo).
2. **Resumen Relacional de Dimensión Fija (sin explosión combinatoria):** para cada par $(u, v)$ de tokens salientes con prototipos ganadores $(m_u, m_v)$ y desplazamiento discreto cuantizado $(\Delta x, \Delta y)$ en $B$ cuadrantes/radios, se proyecta la tupla `(m_u, m_v, Δx, Δy)` mediante *feature hashing* con signo (*Count-Sketch*) hacia un vector compacto de dimensión fija $D_{\text{att}}$ (ej. $D_{\text{att}} \in \{128, 256\}$), ponderado por la energía conjunta $e_u \cdot e_v$.
3. **Modulación Contextual ($\alpha(c)$):** si existe un contexto de tarea, un vector de pesos por canal modula qué prototipos participan en el resumen final.

### 3.6 Cabeza de Decisión (`Engrama Core` v6) y Trazabilidad Visual
* Agrega el mapa final mediante **Pirámide Espacial (SPM `1×1 + 2×2` = 5 regiones $\times M_{\text{última}}$)** (+ vector $D_{\text{att}}$ en Fase B3).
* Alimenta un **`Engrama` supervisado de Carril A (`v6`)** (1 época, RBF `top_k`, homeostasis, abstención OOD, `0` olvido catastrófico).
* **Trazabilidad visual (`.explicar_visual()` desde Fase B1):** proyecta hacia atrás qué regiones $(i, j)$ y qué prototipos V1/V2 activaron la predicción (mapa de calor de contribución + visualización de los filtros/prototipos aprendidos en V1 para verificar empíricamente que captura bordes/trazos reales y no ruido).

---

## 4. Escalera Experimental, Métricas de Recursos y Criterios Go / No-Go

Cada etapa evalúa **dos ejes simultáneos**: (1) precisión y retención continua, y (2) **costo de hardware real** (tiempo total en CPU, pico de RAM en entrenamiento, pasadas sobre el dataset y tasa de parches podados).

| Etapa | Dataset / Prueba | Baseline de comparación | Criterio de Éxito (**Go**) | Qué demuestra |
| :--- | :--- | :--- | :--- | :--- |
| **V0 — Equivariancia y Eficiencia Base** | `MNIST` ($28\times 28$) con **traslaciones aleatorias ($\pm 3$ px)** *(o `Digits 8×8` con $\pm 1$ px)* | `Engrama v6` plano vs. `CNN` ligera (2 capas Conv en CPU) | Superar a `Engrama` plano por **`+15–25 pts`**, acercarse a la CNN en **1 pasada** con **menor tiempo CPU y RAM**, y mostrar filtros V1 interpretables | Que `EngramaConv2D` + `PoolResonancia` + poda de fondo resuelven traslación con mínimo costo |
| **V1 — Formas y Continual Learning (CIL)** | `Fashion-MNIST` (estático + **Split-Fashion-MNIST** 5 tareas, **Class-Incremental** sin ID de tarea y `0` replay) | `CNN` ligera (estática y CIL sin replay en CPU) | **`≥ 85%`** estático y **`≥ 70–75%`** en Split-Fashion-MNIST CIL sin replay (donde una CNN sin replay cae cerca de `~20%`) | Que V1/V2 generalizan, no sufren *representation drift* y dominan en aprendizaje continuo *on-device* |
| **V2 — Prueba de Fuego RGB** | `CIFAR-10` ($32\times 32\times 3$, fondos naturales) + **Split-CIFAR-10** (CIL, `0` replay) | `PCANet`/`K-Means` (literatura sin backprop: `~70–79%`) y `CNN` ligera | **`≥ 68–72%`** estático sin backprop global (con ZCA) + liderazgo claro en `Split-CIFAR-10` CIL con `0` replay y entrenamiento en CPU | Viabilidad real en píxeles RGB naturales sin GPU |

### Métricas Obligatorias a Reportar en Cada Experimento
1. **Exactitud (*Accuracy*):** estática y promedio tras todas las tareas en CIL (*Average Incremental Accuracy* y tasa de olvido).
2. **Tiempo de entrenamiento en CPU** (wall-clock, especificando núcleos usados) vs. baseline CNN.
3. **Pico de memoria RAM (RSS)** durante el entrenamiento.
4. **Sparsity efectiva:** porcentaje de parches descartados por la poda de fondo ($\sigma < \tau_{\text{fondo}}$).

### Regla de Parada Honesta (**No-Go**)
Si tras implementar **V0 y V1** (y probar ZCA en V2), el costo computacional en CPU o la brecha de precisión frente a un *backbone* compacto congelado + `Engrama Core` resulta desproporcionado en `CIFAR-10`, se documenta el límite empírico en el reporte y se adopta oficialmente la arquitectura híbrida (*Backbone perceptivo congelado + Engrama Core*) para visión RGB abierta, conservando `Engrama Visual` puro para **visión *edge* controlada, sensores monocromáticos/industriales y dispositivos sin GPU**.

---

## 5. Estructura Propuesta de Código (Aislada de `v6/`)

```text
vision_poc/
├── Cargo.toml                 # Depende de engrama (path = "../v6") + rayon (paralelismo CPU)
├── src/
│   ├── lib.rs
│   ├── parche.rs              # Extracción de parches 2D + LCN + ZCA opcional + poda de fondo + subsampling
│   ├── engrama_conv2d.rs      # EngramaConv2D compartido + Hebbiano con homeostasis + σ_m + anti-drift
│   ├── pooling.rs             # Max/L2 pooling + Pirámide Espacial (SPM)
│   ├── explicabilidad.rs      # .explicar_visual(): mapas de calor y exportación de prototipos V1 (PGM/ASCII)
│   ├── atencion.rs            # AtencionEngramatica dispersa (Count-Sketch de dimensión fija, Fase B3)
│   └── pipeline_visual.rs     # Composición V1 -> Pool -> V2 -> Cabeza Engrama Core v6
└── examples/
    ├── exp_v0_mnist_trasladado.rs
    ├── exp_v1_fashion_mnist.rs
    └── exp_v2_cifar10.rs
```

---

## 6. Hoja de Ruta de Implementación (Carril B)

1. **Fase B1 (Mínimo Viable V0 + Trazabilidad):** implementar `parche.rs` (LCN + poda de fondo + *subsampling*), `engrama_conv2d.rs` (V1 con homeostasis y $\sigma_m$), `pooling.rs` (MaxPool + SPM) y `explicabilidad.rs` en Rust puro; correr `exp_v0_mnist_trasladado.rs` midiendo precisión, tiempo CPU y pico de RAM contra `Engrama v6` plano y una CNN baseline.
2. **Fase B2 (Jerarquía V1 $\to$ V2 + Continual Learning CIL):** añadir segunda capa `EngramaRelacional2D` (con firma direccional), implementar los Modos A y B anti-deriva y evaluar en `Fashion-MNIST` + `Split-Fashion-MNIST` (CIL, 0 replay).
3. **Fase B3 (RGB + ZCA + Atención Engramática):** incorporar ZCA local, canales RGB y `atencion.rs` (proyección acotada *Count-Sketch*) para la prueba de fuego en `CIFAR-10` / `Split-CIFAR-10`.
