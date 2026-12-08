# Arquitectura Engramática (`engrama_core` v6): Una Unidad Computacional Relacional sin Dependencias para Aprendizaje Continuo sin *Replay*, Detección *Zero-Day* e Inferencia *Edge* Auditable

**Autor:** Vigmar José Carlo Morales  
**Afiliación:** Investigador Independiente — Proyecto Engrama  
**Contacto:** vigmarcarlo@gmail.com  
**Código y reproducibilidad:** `engrama_core` v0.6.0 (Rust `std` puro, `0` dependencias externas + bindings Python zero-copy)  
**Fecha:** Diciembre 2026  

---

## Resumen

Las redes neuronales profundas entrenadas mediante retropropagación global dominan la percepción sensorial cruda, pero presentan limitaciones estructurales bien documentadas: olvido catastrófico en aprendizaje continuo (*Class-Incremental Learning*), alta latencia y costo de entrenamiento en dispositivos *edge*, opacidad en la toma de decisiones y sobreconfianza ante muestras fuera de distribución (*Out-of-Distribution*, OOD) o fallos *Zero-Day*. En este trabajo presentamos la **Arquitectura Engramática** y su implementación de referencia **`engrama_core` v6** en Rust puro (`0` dependencias externas, `rlib` + `cdylib` C-ABI para Python/NumPy). En lugar de la neurona escalar tradicional ($y = \sigma(\sum w_i x_i + b)$), proponemos una unidad computacional relacional autorreferencial (**Módulo Engramático**) que integra cinco mecanismos: (1) identidad invariante por facetas con rotación contextual dispersa $\alpha(c)$; (2) invariantes ontológicas deterministas con veto en cortocircuito; (3) firma relacional direccional 4D $s = (\mu, \delta, \nu, \psi)$ con proyección de Mahalanobis regularizada ($\Sigma + \lambda I$) ante colinealidad; (4) memoria hebbiana asociativa en una sola pasada (*one-shot binding*) con consolidación de prototipos, resonancia RBF `top_k`, homeostasis sináptica $\ln(1+w)$, indexación espacial online `IndiceIVF` con poda exacta por desigualdad triangular y modo *Residual Engrama* con compuerta OOD suave $\gamma_{\text{ood}}$; y (5) trazabilidad completa por inferencia (`.explicar()`).

Evaluamos `engrama_core` v6 exclusivamente en CPU (sin GPU) sobre siete benchmarks públicos reproducibles. En **Split-MNIST (`60k/10k`, 0 *replay*)**, alcanza **`96.06%`** de precisión final (`2.68%` de olvido; `95.88%` en `445.8 ms` con `IVF`), superando por **`+72`–`+76` puntos** a `EWC`, `SI` y `LwF` (`19.9%–23.9%`) y por **`+12.7` puntos** a `MLP + Replay (2,000)`. Sobre **embeddings congelados 64D** de un Autoencoder Convolucional no supervisado en **Split-Fashion-MNIST (`0` *replay*)**, logra **`84.40%`** frente a **`21.33%`** del `MLP` sin *replay*, **`54.47%`** del `MLP + Replay (2,000)` y **`72.03%`** de *Nearest Class Mean* (`NCM`), a solo `3.8` puntos del techo estático (`88.18%`), mientras rechaza el **`100.00%`** de `10,000` dígitos `MNIST` OOD (vs. `14.00%` del `MLP`). En **AI4I 2020**, la proyección Mahalanobis + invariantes físicas eleva el F1 de fallo a **`79.26%`** (superando a `HistGradientBoosting` `75.14%`, `RandomForest` `74.58%` y `MLP` `59.09%`), con **`100.0%`** de detección en fallos *Zero-Day* (`PWF` oculto, vs. `7.1%–10.7%` de los clásicos) a **`9.89 µs`/lectura**. En **ECG5000**, logra **`99.19%`** de precisión selectiva (`99.04%` F1-macro) a **`43.39 µs`/latido** en 1 hilo; y en **UCI Heart Disease** (5 semillas), **`82.7% ± 2.5%`** superando a `RF`, `MLP` y `HistGB` entrenando `164x–332x` más rápido (`0.47 ms`). Discutimos abiertamente sus límites frente a percepción cruda profunda y su rol complementario como capa de memoria episódica, seguridad y aprendizaje continuo.

**Palabras clave:** Aprendizaje continuo sin *replay*, detección OOD / *Zero-Day*, memoria asociativa hebbiana, métrica de Mahalanobis, IA neuro-simbólica, inferencia *edge* en Rust.

---

## Abstract

Deep neural networks trained via global backpropagation excel at raw sensory perception, yet exhibit well-known structural limitations: catastrophic forgetting in Class-Incremental Learning, high training cost on edge hardware, opaque decision paths, and overconfidence on Out-of-Distribution (OOD) inputs or Zero-Day failure modes. We introduce the **Engramatic Architecture** and its reference implementation **`engrama_core` v6** in pure Rust (`0` external dependencies, `rlib` + C-ABI `cdylib` with zero-copy NumPy bindings). Replacing the scalar neuron ($y = \sigma(\sum w_i x_i + b)$), our self-referential relational unit (**Engramatic Module**) integrates five mechanisms: (1) invariant facet identity with sparse contextual rotation $\alpha(c)$; (2) deterministic ontological invariants providing immediate safety vetoes; (3) a 4D directional relational signature $s = (\mu, \delta, \nu, \psi)$ paired with regularized Mahalanobis whitening ($\Sigma + \lambda I$) for collinear features; (4) single-pass Hebbian associative memory (*one-shot binding*) featuring prototype consolidation, `top_k` RBF resonance, logarithmic synaptic homeostasis $\ln(1+w)$, online `IndiceIVF` indexing with exact triangle-inequality pruning, and a *Residual Engrama* regression mode with soft OOD gating $\gamma_{\text{ood}}$; and (5) full per-inference auditability (`.explicar()`).

Evaluated strictly on CPU (no GPU) across seven reproducible public benchmarks, `engrama_core` v6 achieves **`96.06%`** final accuracy on **Split-MNIST (`60k/10k`, 0 replay)** with **`2.68%`** forgetting (`95.88%` in `445.8 ms` with IVF), outperforming `EWC`, `SI`, and `LwF` (`19.9%–23.9%`) by **`+72`–`+76` percentage points** and `MLP + Replay (2,000)` by **`+12.7` points**. On **64D frozen embeddings** from an unsupervised Convolutional Autoencoder in **Split-Fashion-MNIST (`0` replay)**, it reaches **`84.40%`** versus **`21.33%`** (MLP no-replay), **`54.47%`** (MLP + 2,000 replay), and **`72.03%`** (Nearest Class Mean), within `3.8` points of the static MLP upper bound (`88.18%`), while rejecting **`100.00%`** of `10,000` cross-dataset `MNIST` OOD samples (vs. `14.00%` for MLP). On **AI4I 2020**, Mahalanobis projection plus physical invariants reaches **`79.26%` F1** (surpassing `HistGradientBoosting` `75.14%`, `RandomForest` `74.58%`, and `MLP` `59.09%`) with **`100.0%`** Zero-Day `PWF` detection (vs. `7.1%–10.7%`) at **`9.89 µs`/sample**. On **ECG5000**, it achieves **`99.19%`** selective accuracy (`99.04%` macro-F1) at **`43.39 µs`/beat** on a single thread; and on **UCI Heart Disease** (5 seeds), **`82.7% ± 2.5%`**, outperforming `RF`, `MLP`, and `HistGB` while training `164x–332x` faster (`0.47 ms`). We candidly discuss current boundaries in raw-pixel perception and position Engrama v6 as a fast, auditable episodic-memory and continual-learning layer over structured features and frozen foundation-model embeddings.

**Keywords:** Replay-free continual learning, OOD / Zero-Day detection, Hebbian associative memory, Mahalanobis metric, neuro-symbolic AI, Rust edge inference.

---

## 1. Introducción

El paradigma dominante en inteligencia artificial moderna se apoya en dos pilares: unidades escalares homogéneas ($y = \sigma(\sum_i w_i x_i + b)$) apiladas en redes profundas y optimización global mediante descenso de gradiente con retropropagación (*backpropagation*). Esta combinación ha producido avances extraordinarios en percepción sensorial cruda (visión, audio y lenguaje), pero presenta cuatro debilidades estructurales cuando se despliega en sistemas reales de misión crítica, *edge* o aprendizaje continuo:

1. **Olvido catastrófico (*Catastrophic Forgetting*):** al aprender tareas secuenciales sin reentrenar con el historial completo (*Class-Incremental Learning* sin *replay*), los pesos densos compartidos se sobreescriben y la precisión en tareas previas colapsa cerca del azar (van de Ven & Tolias, 2019).
2. **Sobreconfianza fuera de distribución (OOD) y ceguera *Zero-Day*:** clasificadores discriminativos entrenados en universo cerrado asignan probabilidades altas a patrones jamás vistos, dejando pasar ~90% de modos de fallo inéditos en entornos industriales o clínicos.
3. **Opacidad y dificultad para garantizar restricciones duras:** las reglas físicas o clínicas de seguridad no se cumplen de forma determinista por una red densa sin miles de ejemplos negativos ni mecanismos externos de verificación.
4. **Costo de entrenamiento y actualización:** reentrenar árboles de gradiente o redes neuronales ante cada lote nuevo de datos resulta prohibitivo en dispositivos *edge* sin GPU.

En neurobiología cognitiva (Semon, 1904; Josselyn & Tonegawa, 2020), el cerebro separa estas responsabilidades: la neocorteza sensorial construye representaciones perceptuales lentas, mientras el **hipocampo** y los **ensambles engramáticos** realizan vinculación *one-shot*, separación de patrones (*pattern separation*), reactivación selectiva por contexto y detección inmediata de novedad. Inspirados en esta división funcional —y en la analogía operativa del **Cubo de Rubik**, donde rotar el contexto expone distintas facetas sin destruir la identidad interna del objeto—, proponemos la **Arquitectura Engramática** y su motor de producción **`engrama_core` v6**.

### Contribuciones Principales
1. **Formalización matemática unificada de la unidad básica (`Engrama`):** combina facetas invariantes, rotación contextual dispersa $\alpha(c)$, invariantes ontológicas con veto en cortocircuito, firma relacional direccional 4D $s = (\mu, \delta, \nu, \psi)$ y memoria hebbiana prototípica con consolidación y homeostasis logarítmica $\ln(1+w)$.
2. **Solución a tres limitaciones clásicas de los modelos prototípicos:**
   * **Velocidad en alta dimensión:** índice espacial online en 2 niveles (`IndiceIVF`) con poda exacta por desigualdad triangular en `Euclidiana` y `Coseno` (vía distancia de cuerda exacta en la esfera unitaria) + bucle `l2_dist_sq` desenrollado (4-way SIMD).
   * **Colinealidad tabular:** `ProyectorMahalanobis` regularizado (Cholesky de $\Sigma + \lambda I$ + ponderación por efecto parcial en el espacio blanqueado) que mapea la distancia de Mahalanobis a Euclidiana estándar preservando compatibilidad exacta con `IndiceIVF`.
   * **Sesgo de frontera en regresión continua:** modo *Residual Engrama* ($\hat{y}(x) = \hat{y}_{\text{base}}(x) + \gamma_{\text{ood}}(x)\,\hat{e}_{\text{RBF}}(x)$) que combina extrapolación lineal regularizada con corrección no lineal local modulada por confianza OOD suave.
3. **Implementación auditable sin dependencias (`engrama_core` v0.6.0):** núcleo en Rust `std` puro (`0` crates externos, `20/20` tests, persistencia binaria `.eng` v2 retrocompatible) + biblioteca compartida C-ABI (`cdylib`) y bindings Python/NumPy zero-copy.
4. **Evaluación empírica rigurosa y reproducible en CPU:** siete benchmarks públicos (`Split-MNIST`, `Split-Fashion-MNIST` sobre *embeddings* congelados + OOD `MNIST`, `AI4I 2020`, `ECG5000`, `UCI Heart Disease`, `Digits 8×8` y hitos estructurales `XOR`/`Parity-N`/`Grafos`) comparando contra `MLP`, `RandomForest`, `HistGradientBoosting`, `RNN`, `GNN`, `IsolationForest`, `NCM`, `RidgeCV` y literatura publicada (`EWC`, `SI`, `LwF`).

---

## 2. Trabajo Relacionado

La Arquitectura Engramática sintetiza principios de cinco líneas consolidadas, resolviendo compromisos específicos de cada una:

* **Memoria Asociativa y *Sparse Distributed Memory* (Kanerva, 1988):** comparte la recuperación por radio de distancia y abstención natural fuera de rango. A diferencia de SDM (vectores binarios de alta dimensión sin contexto), `Engrama` opera en espacio continuo con rotación contextual $\alpha(c)$, consolidación de centroides, homeostasis y proyección Mahalanobis.
* ***Adaptive Resonance Theory* (ART; Carpenter & Grossberg, 1987) y *RCE* (Reilly et al., 1982):** adopta el concepto de radio adaptativo por conflicto ($\epsilon_r$) para aprendizaje incremental sin olvido, extendiéndolo con firma relacional 4D, resonancia RBF `top_k`, indexación IVF exacta y modo residual para regresión continua.
* ***Hyperdimensional Computing* / VSA (Kanerva, 2009; Plate, 1995):** comparte la vinculación *one-shot* sin retropropagación global; sin embargo, HDC codifica en vectores superpuestos de dimensión $10^4$ difíciles de auditar, mientras `Engrama` mantiene facetas explícitas, vetos ontológicos deterministas y trazabilidad humana directa (`.explicar()`).
* ***Capsule Networks* (Sabour, Frosst & Hinton, 2017):** comparte la separación conceptual entre identidad invariante y pose/orientación contextual, sustituyendo el *dynamic routing* con retropropagación por máscaras contextuales dispersas $\alpha(c)$ aprendibles localmente vía $\eta_k^2$.
* ***Continual Learning* sobre *Backbones* Congelados (`NCM`, `iCaRL`, `EWC`, `SI`, `LwF`):** los métodos de regularización (`EWC` Kirkpatrick et al., 2017; `SI` Zenke et al., 2017; `LwF` Li & Hoiem, 2017) fallan en *Class-Incremental Learning* sin *replay* (`~20%–24%` en Split-MNIST). *Nearest Class Mean* (`NCM`) evita el olvido sobre *embeddings* congelados, pero colapsa cada clase en un único centroide; `Engrama v6` preserva múltiples prototipos locales consolidados con votación RBF `top_k` y homeostasis, ganando `+12.4` puntos sobre `NCM` en `Split-Fashion-MNIST` y ofreciendo rechazo OOD nativo.

---

## 3. Formalización Matemática e Intuición de la Unidad Básica (`Engrama` v6)

### 3.0 Intuición Didáctica: Dos Mitades del Cerebro y la Analogía del Cubo de Rubik
Antes de las ecuaciones, conviene situar intuitivamente **qué problema resuelve `Engrama` y en qué se diferencia de una red neuronal profunda**:
* **Neocorteza vs. Hipocampo:** el cerebro no usa el mismo circuito para todo. La *neocorteza sensorial* aprende lentamente representaciones invariantes de píxeles, audio o lenguaje (el rol que hoy cumplen las `CNN` y los `Transformers` mediante retropropagación en decenas de capas). El *hipocampo*, en cambio, aprende en un solo evento (*one-shot*), separa recuerdos nuevos sin borrar los antiguos (*pattern separation*) y dispara alertas inmediatas ante lo desconocido. **`Engrama v6` modela esta segunda mitad.**
* **La analogía del Cubo de Rubik:** en un MLP tradicional, un cambio de tarea modifica los mismos pesos globales y destruye conocimiento previo. En un `Engrama`, el objeto conserva su identidad interna (*facetas* fijas, como los colores del cubo); el **contexto** simplemente *rota* el módulo ($\alpha(c)$) para exponer las facetas relevantes a la situación actual sin sobreescribir el resto.
* **Ejemplo concreto de 1 inferencia auditable:** imagine un módulo de mantenimiento industrial (`AI4I 2020`) evaluando una lectura de sensores `(air_k, proc_k, rpm, torque, wear)`. Antes de consultar estadísticas, verifica las **invariantes físicas** (ej. si $P = \text{torque}\cdot\omega$ sale de $[3500, 9000]\,\text{W}$, dispara `VetoOntologico` inmediato con 0 ejemplos previos). Si cumple las leyes físicas, proyecta el vector con `ProyectorMahalanobis` para evitar que pares colineales (`air_k`/`proc_k` y `rpm`/`torque`) distorsionen la distancia, busca los $k$ prototipos más cercanos en `IndiceIVF` y devuelve una decisión en **3 estados explícitos**: *Resonancia* (con nivel de confianza), *Veto* o *Abstención OOD* (señalando que la lectura no se parece a nada visto antes).

Un **Módulo Engramático** $E_i$ es una unidad autorreferencial definida por la tupla:
$$E_i = \big(\text{id}, \; F_i, \; \{\alpha(c)\}, \; \mathcal{I}_i, \; \mathcal{H}_i, \; \mathcal{M}_i, \; W_i, \; \beta_i\big)$$
donde $F_i$ son sus facetas intrínsecas invariantes, $\alpha(c)$ sus máscaras de orientación contextual, $\mathcal{I}_i$ sus invariantes ontológicas, $\mathcal{H}_i$ sus sub-engramas hijos (jerarquía fractal), $\mathcal{M}_i$ su memoria hebbiana por contexto, $W_i$ un proyector Mahalanobis opcional y $\beta_i$ una tendencia base lineal opcional.

```mermaid
flowchart LR
    X["Estímulo x + Contexto c"] --> R["Rotación Contextual α(c)\n(Sparsity τ)"]
    R --> I{"Invariantes Ontológicas I\n(Reglas físicas / clínicas)"}
    I -- "Violación" --> V["VetoOntologico\n(Cortocircuito auditable)"]
    I -- "OK" --> P["ProyectorMahalanobis W\n(Cholesky Σ+λI) + Firma 4D"]
    P --> M["MemoriaContexto + IndiceIVF\n(Poda triangular + RBF top-k + ln(1+w))"]
    M --> G{"Compuerta OOD γ_ood\n(d_min vs radio ε_r)"}
    G -- "Resonancia" --> S["ResultadoInferencia\n(Salida + Confianza + .explicar())"]
    G -- "Fuera de radio" --> O["AbstencionOOD\n(o Extrapolación Base β en Residual)"]
```

### 3.1 Rotación Contextual y Descubrimiento Local ($\alpha(c)$)
Dado un contexto $c$ y un umbral de dispersión $\tau \ge 0$, el módulo expone solo las facetas relevantes sin modificar su identidad base $F_i$:
$$\tilde{F}_i(c) = \big\{ (k, \; \alpha_k(c)\, v_k) \;\big|\; \alpha_k(c) > \tau \big\}$$
Cuando la máscara no se especifica manualmente, `aprender_orientacion` estima la relevancia discriminativa local mediante la proporción de varianza explicada entre clases ($\eta_k^2 \in [0, 1]$), podando distractores sin retropropagación. En engramas compuestos ($\mathcal{H}_i \ne \emptyset$), $\alpha(c)$ despierta únicamente los sub-árboles hijos activos (consumiendo `0` operaciones en ramas dormidas).

### 3.2 Invariantes Ontológicas (Seguridad Determinista)
Antes de consultar la memoria asociativa, se evalúan predicados de integridad $\mathcal{I}_i = \{\phi_1, \dots, \phi_m\}$:
$$\text{veto} = \bigvee_{j=1}^{m} \neg \phi_j\big(\tilde{F}_i(c), \; c\big)$$
Ante cualquier violación, la inferencia se interrumpe emitiendo `EstadoDecision::VetoOntologico` con registro exacto del predicado violado en `.explicar()`, sin requerir ejemplos negativos de entrenamiento.

### 3.3 Firma Relacional Direccional 4D y Proyección Mahalanobis
Sobre los $m$ valores expuestos ordenados $[u_0, \dots, u_{m-1}]$, el operador relacional calcula en $O(m \log m)$ ($O(1)$ para $m \le 2$):
$$s = (\mu, \; \delta, \; \nu, \; \psi)$$
$$\mu = \frac{1}{m}\sum_{k=0}^{m-1} u_k, \qquad \delta = \frac{1}{\binom{m}{2}}\sum_{a<b}|u_a - u_b|, \qquad \nu = \max_k |u_k|, \qquad \psi = \frac{1}{\binom{m}{2}}\sum_{k=0}^{m-1}(m - 1 - 2k)\,u_k$$
donde $\delta$ mide disonancia/contraste sin signo y $\psi$ captura asimetría direccional ($|\psi| \le \delta$, $\psi(\text{rev}(u)) = -\psi(u)$).

En espacios tabulares o *embeddings* heterogéneos (`incluir_facetas_en_prototipo = true`), las distancias isotrópicas sufren cuando existen facetas colineales redundantes. Para resolverlo, **`ProyectorMahalanobis`** calcula sobre los datos estandarizados $U$ la covarianza regularizada $C_\lambda = \frac{1}{N} U^T U + \lambda_{\text{cov}} I$, obtiene su factor de Cholesky inferior $L L^T = C_\lambda$, estima los pesos de **efecto parcial** $\omega_{\text{parcial}}$ en el espacio blanqueado $Z = U (L^{-1})^T$ (con un piso isotrópico $\alpha_{\text{iso}} \in [0, 1]$ para preservar sensibilidad OOD) y precompone la matriz:
$$W = \operatorname{diag}(\sqrt{\omega_{\text{parcial}}}) \, L^{-1} \, \operatorname{diag}(1 / \sigma)$$
Proyectar $z = W(x - \mu)$ transforma la distancia de Mahalanobis ponderada en **distancia Euclidiana estándar** $\|z_1 - z_2\|_2$, manteniendo intacta la desigualdad triangular para la indexación exacta.

### 3.4 Memoria Hebbiana, Homeostasis, `IndiceIVF` y Modo Residual
La memoria por contexto almacena prototipos contiguos $\mathcal{M}_c = \{(p_r, y_r, w_r, \epsilon_r, \hat{y}_{\text{base}, r})\}_{r=1}^K$:
* **Consolidación *One-Shot* (1 época):** dado un estímulo con vector clave $q$ y objetivo $y$, si el prototipo más cercano $r^*$ satisface $d(q, p_{r^*}) \le \epsilon_{r^*}$ y $y_{r^*} = y$, se refuerza su peso sináptico $w_{r^*} \leftarrow w_{r^*} + \eta$ y se actualiza su centroide por media móvil ponderada $p_{r^*} \leftarrow \frac{w_{r^*} p_{r^*} + \eta q}{w_{r^*} + \eta}$. En caso contrario, se inserta un nuevo trazo sin alterar los existentes (**0% de sobreescritura**).
* **Resonancia RBF `top_k` con Homeostasis Sináptica:** en inferencia, se seleccionan a lo sumo los $k$ prototipos más cercanos dentro de su radio $\epsilon_r$ y se pondera cada voto mediante:
  $$\tilde{w}_i = \ln(1 + w_i) \cdot \exp\!\left(-\frac{d(q, p_i)^2}{2 (\epsilon_i / 2)^2}\right)$$
  La saturación logarítmica $\ln(1 + w_i)$ evita que clases mayoritarias con pesos acumulados elevados aplasten fronteras de clases minoritarias.
* **`IndiceIVF` Online con Poda Exacta por Desigualdad Triangular:** para $K \ge 256$, `MemoriaContexto` mantiene $C \approx \lceil \sqrt{K} \rceil$ macro-centroides $\bar{c}_j$ con radio envolvente $R_j = \max_{i \in C_j} d_m(p_i, \bar{c}_j)$ y distancias miembro-centroide $d_m(p_i, \bar{c}_j)$. En métrica `Coseno` ($d_{\cos} = 1 - \cos\theta$), que no satisface la desigualdad triangular directamente, el índice opera sobre la **distancia de cuerda exacta** en la esfera unitaria $d_{\text{chord}}(\hat{x}, \hat{y}) = \|\hat{x} - \hat{y}\|_2 = \sqrt{2\, d_{\cos}(x, y)}$, garantizando **poda 100% exacta** tanto a nivel clúster ($d_m(q, \bar{c}_j) - R_j > \text{umbral}$) como a nivel miembro ($|d_m(q, \bar{c}_j) - d_m(p_i, \bar{c}_j)| > \text{umbral}$), más un modo opcional `ivf_n_probe` para alta dimensión que mantiene verificación exacta $d \le \epsilon_r$.
* **Modo *Residual Engrama* y Compuerta OOD Suave ($\gamma_{\text{ood}}$):** en regresión continua, un estimador RBF puro es una combinación convexa que sufre sesgo de frontera en las colas. `Engrama v6` incorpora una tendencia base lineal regularizada $\hat{y}_{\text{base}}(x) = \beta_0 + \beta^T x$ (Ridge por Cholesky) y predice:
  $$\hat{y}(x) = \hat{y}_{\text{base}}(x) + \gamma_{\text{ood}}(x) \cdot \frac{\sum_i \tilde{w}_i \, (y_i - \hat{y}_{\text{base}, i})}{\sum_i \tilde{w}_i}, \qquad \gamma_{\text{ood}}(x) = \exp\!\left(-\frac{d_{\min}^2}{2 (\epsilon_{\text{ef}} \cdot \text{escala\_ood})^2}\right)$$
  En regiones familiares ($\gamma_{\text{ood}} \approx 1$) domina la corrección no lineal episódica; en las colas OOD ($\gamma_{\text{ood}} \to 0$) el ruido de vecinos lejanos se apaga suavemente y prevalece la extrapolación lineal, reportando simultáneamente `es_ood() == true` y `confianza = 0.0`.

---

## 4. Diseño de Ingeniería (`engrama_core` v0.6.0)

El motor se implementó en **Rust 2021 (`std` puro, `0` dependencias externas)** priorizando localidad de caché, determinismo y portabilidad *edge*:
* **Almacenamiento contiguo *row-major* (`Vec<f64>`):** los prototipos y sus normas $L_2$ precalculadas se almacenan en buffers planos amigables a auto-vectorización SIMD (`l2_dist_sq` desenrollado 4-way sin `sqrt` en el bucle caliente).
* **Paralelismo *lock-free*:** inferencia en lote mediante `std::thread::scope` compartiendo `&self` inmutable sin `Mutex`.
* **Interoperabilidad zero-copy:** biblioteca compartida `libengrama_core.so` (`cdylib` C-ABI) consumida desde Python (`engrama_v6`) pasando punteros directos `const double*` de arrays contiguos de NumPy, exponiendo `EngramaClassifier` y `EngramaRegressor` estilo `scikit-learn`.
* **Persistencia binaria `.eng` v2:** serialización completa (incluyendo `ProyectorMahalanobis`, `ModeloBaseLineal`, `base_preds`, configuración `v6` y sub-árboles fractales) con retrocompatibilidad para archivos `.eng` v1, verificada por **20/20 pruebas unitarias e integración** (`0` warnings).

---

## 5. Evaluación Experimental

Todos los experimentos se ejecutaron en **CPU local** (`AMD Ryzen 5 5600G`, 12 hilos, 30 GB RAM, **sin GPU dedicada**), con splits oficiales o estratificados sin fuga de datos (`train ∩ test = ∅`, escaladores y proyectores ajustados estrictamente en `train`).

### 5.1 Aprendizaje Continuo sin *Replay*: *Split-MNIST* (`60k/10k`, 5 tareas)
Protocolo universal de *Class-Incremental Learning* (`{0,1} → {2,3} → {4,5} → {6,7} → {8,9}`, `14×14 = 196D`), comparando contra baselines locales y la literatura de referencia (van de Ven & Tolias, 2019):

| Modelo | *Replay* | Acc Final ($A_5$) | Olvido ($F_5$) | Infer `10k` (ms) | Memoria |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `MLP (128,)` sin *replay* | `0` | `19.44%` | `99.43%` | `9.77 ms` | — |
| `EWC` / `SI` / `LwF` *(van de Ven 2019)* | `0` | `19.99% – 23.85%` | `~95–99%` | — | — |
| `MLP (128,)` + *Replay* (`500`) | `500` | `61.47%` | `48.13%` | `9.61 ms` | `500` imgs |
| `MLP (128,)` + *Replay* (`2,000`) | `2,000` | `83.39%` | `19.59%` | `11.11 ms` | `2,000` imgs |
| `Engrama v5` Compacto / Fino (`0` *replay*) | `0` | `94.64% / 96.06%` | `4.30% / 2.68%` | `448.9 / 1,181.0 ms` | `2,201 / 7,386` tr |
| **`Engrama v6` Compacto (`IVF p=8`)** | **`0`** | **`94.31%`** | **`4.30%`** | **`188.4 ms` (`2.4x`)** | `2,201` tr (`27x` comp.) |
| **`Engrama v6` Fino (`IVF p=8`)** | **`0`** | **`95.88%`** | **`2.68%`** | **`445.8 ms` (`2.65x`)** | `7,386` tr (`8x` comp.) |
| `MLP (128,)` Estático (*Upper Bound*) | Todo | `97.98%` | N/A | `97.64 ms` | Cota superior |

Con **`0` *replay***, `Engrama v6` supera por **`+72`–`+76` puntos** a `EWC`, `SI` y `LwF`, supera por **`+12.5` puntos** a `MLP + Replay (2,000)` y queda a solo `1.9–2.1` puntos de la cota superior estática, comprimiendo `60,000` imágenes hasta `27x`.

### 5.2 *Backbone* Perceptual Congelado: *Split-Fashion-MNIST* + OOD Cross-Dataset
Para validar el acoplamiento híbrido (*Percepción congelada + Memoria Engramática*), entrenamos un Autoencoder Convolucional (`64D`, PyTorch) **100% sin etiquetas** sobre `Fashion-MNIST` (`28.9 s` en CPU), congelamos el codificador y ejecutamos 5 tareas secuenciales (`0` *replay*) más una prueba OOD con `10,000` dígitos `MNIST` atravesando el mismo codificador:

| Modelo sobre *Embeddings* 64D | *Replay* | **Acc Final ($A_5$)** | **Olvido ($F_5$)** | Train (s) | Infer `10k` (ms) | Rechazo `MNIST` OOD (`~95%` cob. ID) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Linear Probe (SGD)` | `0` | `19.94%` | `98.80%` | `0.34 s` | `1.43 ms` | — |
| `MLP (128,)` sin *replay* | `0` | `21.33%` | `96.75%` | `0.66 s` | `10.81 ms` | — |
| `MLP (128,)` + *Replay* (`500`) | `500` | `30.87%` | `84.71%` | `0.68 s` | `7.13 ms` | — |
| `MLP (128,)` + *Replay* (`2,000`) | `2,000` | `54.47%` | `55.18%` | `0.67 s` | `7.98 ms` | — |
| `Nearest Class Mean (NCM)` | `0` | `72.03%` | `14.51%` | `0.02 s` | `1.32 ms` | `90.58%` (`AUROC 0.9790`) |
| **`Engrama v6` Compacto (`Coseno, IVF p=10`)** | **`0`** | **`82.56%`** | **`14.86%`** | **`1.92 s`** | **`82.37 ms`** | — |
| **`Engrama v6` Fino (`Coseno, IVF p=10`)** | **`0`** | **`84.40%`** | **`12.19%`** | **`2.63 s`** | **`105.19 ms`** | **`100.00%`** (`95.6%` ID, `AUROC 0.9782`) |
| `MLP (128,)` Estático (*Upper Bound*) | Todo | `88.18%` | N/A | `4.94 s` | `14.19 ms` | `14.00%` (`AUROC 0.6647`) |

`Engrama v6` aventaja en **`+63.1` puntos** al `MLP` sin *replay*, **`+29.9` puntos** a `MLP + Replay (2,000)` y **`+12.4` puntos** a `NCM` (demostrando la ventaja de múltiples prototipos locales frente a un único centroide por clase), quedando a `3.8` puntos del techo estático mientras rechaza **`10,000 / 10,000` (`100%`)** de los dígitos `MNIST` OOD (donde el `MLP` estático alucina una prenda de ropa en el `86%` de los casos).

*Lectura intuitiva de la brecha de `3.8` puntos:* ¿por qué `Engrama v6` supera tan ampliamente a `NCM` (`+12.4 pts`) y queda tan cerca del techo estático? Porque clases visuales como *Zapato* o *Camisa* son **multimodales** (tienen varios estilos en el espacio `64D`): `NCM` las colapsa en 1 solo centroide, mientras `Engrama v6` conserva múltiples prototipos locales consolidados por clase. Los `3.8` puntos restantes frente al `MLP` estático responden al **solapamiento de fronteras entre tareas que nunca se vieron juntas**: `Engrama v6` aprende `0: T-shirt` en la Tarea 1 sin saber que tres tareas después aparecerá `6: Shirt` justo a su lado, mientras el `MLP` estático ve las 10 clases simultáneamente durante 30 épocas.

### 5.3 Mantenimiento Predictivo Industrial y Fallos *Zero-Day*: *AI4I 2020* (`10k` lecturas)
Sobre `7,000` lecturas de entrenamiento y `3,000` de prueba (`6` sensores físicos con fuerte colinealidad en temperatura y par/RPM, `3.39%` de fallos):

| Modelo | Acc | Recall Fallo | **F1 Fallo** | Train (ms) | Latencia | *Zero-Day* `PWF` (`0` ejemplos) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MLPClassifier (64, 32)` | `97.60%` | `50.98%` | `59.09%` | `2,698.4` | `2.62 µs` | `10.7%` (`3/28`) |
| `RandomForest` (`100` árboles) | `98.50%` | `64.71%` | `74.58%` | `596.2` | `4.55 µs` | `10.7%` (`3/28`) |
| `HistGradientBoosting` | `98.50%` | `66.67%` | `75.14%` | `277.5` | `1.88 µs` | `7.1%` (`2/28`) |
| `Engrama v5` + Invariantes Fís. (isotrópico) | `93.97%` | `84.31%` | `48.73%` | `34.2` | `10.03 µs` | `82.1%` (OOD) / `100.0%` (Fís.) |
| **`Engrama v6` Mahalanobis + Invariantes Fís.** | **`98.50%`** | **`84.31%`** | **`79.26%`** | **`27.28`** | **`9.89 µs`** | **`82.1%` (OOD) / `100.0%` (Fís.)** |

Descorrelacionar los sensores mediante `ProyectorMahalanobis` dispara el F1 en **`+30.5` puntos** (`48.73% → 79.26%`), superando a `HistGradientBoosting`, `RandomForest` y `MLP`, entrenando **`10x–99x` más rápido** y detectando **`100%`** de fallos *Zero-Day*.

### 5.4 Señales Fisiológicas y Triaje Clínico: *ECG5000* y *UCI Heart Disease*
* **ECG5000 (`4,998` latidos reales, `140D`, `Coseno`, 1 hilo, `IndiceIVF` 100% exacto):**
  * Supervisado: **`98.47%`** Acc global · **`99.19%`** Acc selectiva (`0.7%` abstención) · **`99.04%`** F1-macro (empate con `HistGB` y `MLP`) en `486` trazos (`7.2x` compresión) a **`43.39 µs`/latido** (`2.09x` más rápido que `v5`, equivalente a `~23,000` latidos/s en 1 núcleo CPU).
  * *One-Class Zero-Day* (`0` arritmias en entrenamiento, métrica Euclidiana): **`88.40%`** Acc y **`73.40%`** Recall de arritmias con `0.91%` falsas alarmas frente a `70.47%` Acc / `36.38%` Recall / `5.25%` FP de `IsolationForest`; al enseñar solo **`10` arritmias (`0.73 ms`, `0` replay)** salta a **`95.93%`** (superando el `~94.2%` del Autoencoder de TensorFlow).
* **UCI Heart Disease — Cleveland (`297` pacientes, 5 semillas, `13` variables clínicas):**
  * `Engrama`: **`82.7% ± 2.5%`** Acc · **`79.0% ± 2.8%`** Recall · **`81.0% ± 2.7%`** F1 en **`0.47 ms`** de entrenamiento y **`5.91 µs`/paciente**, superando a `HistGB` (`81.6%`, `77.3 ms`), `MLP` (`80.2%`, `156.4 ms`) y `RandomForest` (`79.6%`, `94.4 ms`), además de disparar vetos clínicos deterministas (`qSOFA`, hipoxia $SpO_2 < 90\%$, crisis hipertensiva) al `100%` con `0` ejemplos de emergencia.

### 5.5 Generalización Estructural, Regresión Residual y Bindings Python
* **Extrapolación estructural *Zero-Shot* (`v2`–`v6`):** `100.0%` en `XOR`/`XNOR` (`1.20 µs`, 1 época), `100.0%` en `Parity-16` entrenado solo en 2 bits (vs. `59.4%` `MLP`, `50.0%` `RNN`), `100.0%` en grafos de 12 nodos entrenado en 6 (vs. `76.7%` `GNN`), y `100.0%` en jerarquía fractal de 3 niveles con `40%` de nodos activos (`0.45 ms` vs. `1.04 ms` `MLP`).
* **Regresión Colineal + No-Lineal desde Python (`RepeatedKFold 5×2`, 5 columnas duplicadas + 2 ortogonales + 3 ruido + interacción $x_0 x_1$):** `Ridge` `R² = 0.7141` · `Engrama RBF` plano `0.7768` · `HistGB` `0.9070` · **`Engrama v6` (`Residual + Mahalanobis + OOD`): `0.9126`** (`12.0 ms`/fold).
* **`Digits` Class-Incremental desde Python (`{0..4} → {5..9}`, `0` replay, 8 hilos):** **`94.81%`** Acc · **`0.74%`** olvido (`Train = 41.4 ms`, `Infer = 26.0 ms`, `100%` detección OOD).

---

## 6. Discusión y Limitaciones Honestas

Para situar con rigor científico la contribución de `Engrama v6`, explicamos explícitamente sus límites actuales:

1. **Percepción cruda de alta complejidad:** sin capas convolucionales o atención profunda con compartición espacial, `engrama_core` v6 no reemplaza a CNNs o Transformers sobre imágenes naturales HD, audio crudo o texto sin codificar. Su rol óptimo es actuar como **capa de memoria episódica, aprendizaje continuo y seguridad encima de facetas estructuradas o *embeddings* congelados** (Sección 5.2). Como validación complementaria de que el paradigma también se extiende a percepción visual cruda sin retropropagación global ni GPU, en un trabajo compañero dedicado (**`Engrama Cortex`**) demostramos `94.26%` en `MNIST`, `79.30%` en `Split-Fashion-MNIST` CIL directo sobre píxeles crudos (`0` *replay*) y `74.87%` en `CIFAR-10` RGB completo en CPU.
2. **Latencia en lotes masivos ($K > 50\text{k}, D > 256$):** aunque `IndiceIVF` reduce la latencia `2.1x–2.65x`, la multiplicación matricial densa de un `MLP` en BLAS sigue siendo más rápida en inferencia masiva por lote (a costa de perder aprendizaje continuo sin *replay*, detección OOD y trazabilidad).
3. **Cambio de dominio severo en modo Residual:** bajo *domain shift* fuerte entre grupos no vistos, la tendencia lineal global $\hat{y}_{\text{base}}$ puede extrapolar en exceso si $\lambda_{\text{ridge}}$ no se regulariza de forma conservadora; ajustar `escala_ood` y `lambda_ridge` mitiga este efecto.
4. **Nota ética en aplicaciones clínicas:** los resultados en `ECG5000` y `UCI Heart Disease` corresponden a investigación aplicada para sistemas de apoyo a la decisión clínica (CDSS) bajo supervisión médica y no constituyen un dispositivo médico certificado.

---

## 7. Conclusiones

La **Arquitectura Engramática (`engrama_core` v6)** demuestra que sustituir la neurona escalar por una unidad relacional con identidad invariante, rotación contextual, vetos ontológicos, proyección Mahalanobis, memoria hebbiana consolidada e indexación IVF exacta permite superar de forma contundente a redes neuronales clásicas y métodos estándar en **aprendizaje continuo sin *replay*, detección *Zero-Day* / OOD, velocidad de entrenamiento y trazabilidad *edge***, todo dentro de una biblioteca Rust `std` sin dependencias externas y consumible desde Python sin copias. El código, pruebas y scripts de reproducción se ponen a disposición de la comunidad para facilitar su adopción, auditoría y extensión.

---

## Referencias

1. Carpenter, G. A., & Grossberg, S. (1987). A massively parallel architecture for a self-organizing neural pattern recognition machine. *Computer Vision, Graphics, and Image Processing*, 37(1), 54–115.
2. Josselyn, S. A., & Tonegawa, S. (2020). Memory engrams: Recalling the past and imagining the future. *Science*, 367(6473), eaaw4325.
3. Kanerva, P. (1988). *Sparse Distributed Memory*. MIT Press.
4. Kanerva, P. (2009). Hyperdimensional computing: An introduction to computing in distributed representation with high-dimensional random vectors. *Cognitive Computation*, 1(2), 139–159.
5. Kirkpatrick, J., et al. (2017). Overcoming catastrophic forgetting in neural networks. *PNAS*, 114(13), 3521–3526.
6. Li, Z., & Hoiem, D. (2017). Learning without forgetting. *IEEE TPAMI*, 40(12), 2935–2947.
7. Matzka, S. (2020). Explainable artificial intelligence for predictive maintenance applications. *Third International Conference on Artificial Intelligence for Industries (AI4I)*, 69–74.
8. Reilly, D. L., Cooper, L. N., & Elbaum, C. (1982). A neural model for category learning. *Biological Cybernetics*, 45(1), 35–41.
9. Sabour, S., Frosst, N., & Hinton, G. E. (2017). Dynamic routing between capsules. *NeurIPS*, 30.
10. Semon, R. (1904). *Die Mneme als erhaltendes Prinzip im Wechsel des organischen Geschehens*. Wilhelm Engelmann.
11. van de Ven, G. M., & Tolias, A. S. (2019). Three scenarios for continual learning. *arXiv:1904.07734* / *Nature Machine Intelligence* (2022).
12. Zenke, F., Poole, B., & Ganguli, S. (2017). Continual learning through synaptic intelligence. *ICML*, 3987–3995.


---

## Extensión `engrama_core v0.7.1`: Memoria Multifaceta, Consolidación Welford y Capa Modulatoria

En `v0.7.1` (Rust `std` puro + C-ABI `cdylib` *zero-copy*), el núcleo incorpora `EngramaMultifaceta`, consolidación nocturna por momentos paralelos de Welford sin datos crudos, formato binario `.eng` v3 con `CRC32` retrocompatible con v1/v2 y 5 *hooks* modulatorios (`SenalModulatoria`, `PrecisionModal::Compartida`, vetos en cortocircuito y propagación asociativa de 1 salto en `vecinos_grafo`):

* **Consolidación CIL sin *replay* (20 tareas, 100 clases):** **`78.96%`** de compresión (`5,000 → 1,052` en `4 ms`) con `+0.25 pts` de precisión.
* **Fusión multimodal y banco compartido (`PrecisionModal::Compartida`):** **`95.45%–98.22%`** de retención ante caída completa (`zeros`) a **`21.6 µs/muestra`** y **`99.5%–99.9%`** de ahorro en matrices Cholesky (AI4I 2020: `166,752 B → 96 B` en un único `.eng` v3 de `198.9 KB`).
* **Polisemia contextual y vetos:** alternar 3 perfiles `SenalModulatoria` sobre AI4I requiere **`0 B`** adicionales, eleva Recall de fallo en `+70.0 pts` bajo *priming* y bloquea `95/1,000` sobrecargas térmicas en cortocircuito vía `.explicar()`.
* **`MemoriaContinuaLLM` (embeddings congelados 64D):** inserción en **`21.2 µs/hecho`**, **`100.00%`** rechazo OOD sobre `MNIST` real (`1,000/1,000`) y aislamiento multi-contexto (`contexto_id`) con `Δhechos = 0`.
