# Guía Didáctica: `Engrama Core` (`v0.8.0`)

> **En una frase:** `Engrama Core` es una **memoria relacional determinista y modulable** escrita en Rust puro (`faer` + `rayon`, `0` GPU, `0` *backpropagation*), diseñada para **aprender en microsegundos sin olvidar**, **sobrevivir a la caída de sensores**, **detectar lo desconocido (OOD / Zero-Day)** y **explicar cada decisión** (`.explicar()`).

---

## 1. Intuición: ¿qué problema resuelve?

Una red neuronal clásica (MLP, Transformer, CNN) guarda todo su conocimiento **mezclado en los mismos pesos globales**. Si le enseñas una regla nueva hoy mediante gradientes, modifica pesos que pertenecían a recuerdos viejos (*olvido catastrófico*). Además, si recibe un dato fuera de su experiencia, casi siempre responde con alta confianza en lugar de abstenerse.

`Engrama Core` toma el enfoque opuesto, inspirado en la memoria episódica/semántica del hipocampo:
* **No ajusta pesos globales con gradientes:** almacena **engramas** (prototipos geométricos locales con su propia covarianza/precisión y relaciones).
* **No reentrena para aprender:** un hecho o clase nueva se inserta en una sola pasada (*one-shot*) en microsegundos, sin tocar los engramas anteriores.
* **Sabe decir "no sé":** si una consulta cae lejos de todos los engramas conocidos, se abstiene (`es_ood = True`) en vez de adivinar.
* **Separa la memoria del criterio:** la memoria base queda intacta, y una señal externa (`SenalModulatoria`) cambia la perspectiva en tiempo de inferencia sin duplicar memoria (`0 B` extra).

---

## 2. Anatomía interna de `Engrama Core`

Cada unidad almacenada en `MotorMultifaceta` (`EngramaMultifaceta`) contiene:

1. **Facetas multimodales desacopladas** `{(m, μ_m, Ω_m, w_m, n_m)}`:
   Cada modalidad $m$ (por ejemplo, sensor térmico, vibración, o un *embedding* congelado) tiene su propio centroide $\mu_m$, peso $w_m$, soporte $n_m$ y **matriz de precisión adaptativa** $\Omega_m = (\Sigma_m + \lambda I)^{-1}$:
   * **$D \le 128$:** `CholeskyCompleta` (captura correlaciones entre variables usando `faer 0.20`).
   * **$D > 128$:** `Diagonal` en $O(D)$ (evita explosión $O(D^2)$ en *embeddings* de alta dimensión).
   * **Banco compartido (`PrecisionModal::Compartida`):** múltiples engramas comparten una misma matriz de precisión con un factor de escala local $\kappa_i$ (ahorro de `99.5%–99.9%` en RAM de matrices Cholesky).
2. **Índice espacial `IndiceIVF`:** agrupa engramas en celdas para evitar comparar contra toda la memoria en cada consulta (búsqueda sub-lineal).
3. **Grafo asociativo Hebbiano (`vecinos_grafo`):** aristas con peso entre engramas relacionados para propagación asociativa de 1 salto.
4. **Invariantes ontológicas ($\mathcal{I}$):** reglas duras deterministas (p. ej. límites físicos o clínicos) que se evalúan **en cortocircuito antes** de puntuar.
5. **Traza causal (`TrazaMultifaceta`):** registro estructurado de cada inferencia accesible mediante `.explicar()`.

---

## 3. Esquema del proceso de aprendizaje e inferencia

El ciclo de vida de `Engrama Core` ocurre en **3 fases limpias** (sin épocas, sin *replay* de datos viejos y sin *backpropagation*):

```mermaid
flowchart TD
    A["Entrada nueva: (clase y, modalidades {x_1 .. x_M})"] --> B["Fase 1: Aprendizaje Online / One-Shot (~21 µs)"]
    B --> B1["Crear EngramaMultifaceta (μ_m, Ω_m adaptativa o banco compartido)"]
    B1 --> B2["Indexar en IndiceIVF + aristas opcionales en vecinos_grafo"]
    B2 --> C["Fase 2 (Opcional): Consolidación Nocturna sin datos (~4 ms)"]
    C --> C1["Agrupar engramas cercanos de la misma clase dentro de cada celda IVF"]
    C1 --> C2["Fusionar momentos exactos de Welford (μ_AB, Σ_AB) -> Esquema Semántico"]
    C2 --> D["Fase 3: Inferencia Modulada (memoria base inmutable)"]

    Q["Consulta en vivo {x_1 .. x_M} + SenalModulatoria"] --> D
    D --> D1{"¿Viola alguna invariante ontológica?"}
    D1 -- "Sí" --> V["CORTOCIRCUITO: VetoOntologico + .explicar()"]
    D1 -- "No" --> D2["Detectar sensores caídos (zeros/NaN -> α_m = 0) y renormalizar en O(M)"]
    D2 --> D3["Calcular resonancia RBF (Mahalanobis) + ganancia/priming (0 B extra) + 1 salto grafo"]
    D3 --> D4{"¿Confianza >= umbral_ood?"}
    D4 -- "No" --> OOD["Abstencion (es_ood = True) + .explicar()"]
    D4 -- "Sí" --> OK["ResonanciaRbf: Decisión + Confianza + .explicar()"]
```

### Explicación paso a paso de cada fase

#### Fase 1 — Aprendizaje *Online* / *One-Shot* (`aprender` / `aprender_hecho`)
* **Entrada:** un ejemplo etiquetado con una o varias modalidades.
* **Operación:** se normaliza/valida la finitud de cada vector, se instancia un `EngramaMultifaceta` (o se referencia un banco de precisión compartido) y se inserta en el `IndiceIVF`.
* **Por qué no olvida:** los engramas existentes no se sobrescriben ni se perturban con pasos de gradiente.
* **Costo típico en CPU:** `~21–47 µs` por hecho en `MemoriaContinuaLLM` (384D/64D).

#### Fase 2 — Consolidación Nocturna sin datos crudos (`consolidar_memoria`)
* **Problema que resuelve:** si se insertan miles de ejemplos similares, la memoria episódica crece innecesariamente.
* **Operación:** dentro de cada celda del `IndiceIVF`, los engramas de la misma clase cuya distancia de Mahalanobis mutua es menor que $\theta_{\text{sim}}$ se fusionan en un **Esquema Semántico** usando las ecuaciones exactas de **Welford**:
  $$\mu_{AB} = \frac{n_A \mu_A + n_B \mu_B}{n_A + n_B}, \qquad \Sigma_{AB} = \frac{n_A \Sigma_A + n_B \Sigma_B}{n_A + n_B} + \frac{n_A n_B}{(n_A + n_B)^2}(\mu_A - \mu_B)(\mu_A - \mu_B)^T$$
* **Ventaja:** comprime la memoria (ej. `~79%` de reducción de prototipos en `~4 ms` en paralelo con `rayon`) **sin necesidad de conservar los datos crudos históricos**.

#### Fase 3 — Inferencia Modulada (`inferir` / `inferir_modulado`)
1. **Cortocircuito ontológico:** si la entrada viola una invariante (ej. `monto > tope` o `presión > límite`), se detiene antes de evaluar similitudes y devuelve `VetoOntologico` con el nombre exacto de la regla.
2. **Atención multimodal resistente a caída sensorial:** cualquier modalidad ausente, en ceros o con `NaN` recibe confianza `0`, y los pesos efectivos $\alpha_m$ del resto de sensores se renormalizan automáticamente en $O(M)$.
3. **Modulación contextual (`SenalModulatoria`):** permite cambiar la ganancia por modalidad ($g_m$), la temperatura RBF ($\tau_{\text{rbf}}$) y el *priming* por clase ($\pi_y$) según el contexto operativo (`contexto_id`) con **`0 B` de crecimiento en memoria**.
4. **Filtro OOD y trazabilidad:** si la mejor resonancia queda por debajo de `umbral_ood`, devuelve `Abstencion`. En todos los casos registra en `.explicar()` el estado, `ctx`, pesos `alfa`, sensores ausentes, aporte del grafo y vetos.

---

## 4. Comparativa: `Engrama Core` vs. `Engrama Cortex`

| Característica | `Engrama Core` (`v0.8.0`) | `Engrama Cortex` (`v0.3.0`) |
| :--- | :--- | :--- |
| **Propósito** | Memoria asociativa, fusión multimodal, OOD y control | Percepción visual directa sobre píxeles crudos |
| **Entrada natural** | Vectores tabulares, sensores o *embeddings* congelados | Imágenes crudas ($H \times W \times C$) |
| **Tipo de aprendizaje** | *One-shot* / continuo en vivo (`~µs`) + Welford sin datos | Local por etapas en lote (`V1 -> V2 -> Geometría -> CG-Ridge`) |
| **Resistencia al olvido** | Nativa (trazos desacoplados, `0` *replay*) | Congelando `V1+V2` tras la tarea inicial |
| **Relación entre ambos** | **Consumidor / memoria superior:** recibe las features que extrae `Cortex` (o cualquier encoder externo) y le envía *priming top-down* en el bucle `inferir_bucle` | **Extractor perceptual inferior:** convierte píxeles en descriptores estables para `Core` |

---

## 5. Comparativa honesta: `Engrama Core` vs. Modelos Clásicos

| Criterio | `Engrama Core` | MLP / Red Profunda (Backprop) | LightGBM / GBDT | Ridge / Modelo Lineal | k-NN / NCM clásico |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Aprendizaje continuo sin *replay*** | **Muy alto** (`96.06%` Split-MNIST, `2.68%` olvido) | **Muy bajo** (`~19%` sin replay; olvido catastrófico) | **Nulo** (requiere reentrenar) | **Bajo** (olvida o requiere replay) | **Alto** (pero NCM es 1 solo centroide por clase) |
| **Latencia de aprendizaje online** | **Microsegundos** (`~21 µs/hecho`) | Milisegundos–horas | Segundos–minutos | Milisegundos | Microsegundos |
| **Detección OOD / Zero-Day** | **Nativa y determinista** (distancia Mahalanobis + umbral) | **Débil** (sobreconfianza fuera de dominio) | **Débil** (extrapola constantes por hoja) | **Débil** (explota linealmente) | **Media** (euclidiana sin covarianza ni veto) |
| **Caída total de sensores (`zeros`/`NaN`)** | **Nativa en $O(M)$** sin reentrenar | Se degrada salvo entrenamiento con *dropout* modal | Requiere manejo explícito en entrenamiento | Se rompe sin imputación | Se degrada si no renormaliza por modalidad |
| **Reglas duras / Cambio de criterio** | **Nativas** (`VetoOntologico` + `SenalModulatoria`, `0 B`) | No deterministas | No nativas | No nativas | No nativas |
| **Trazabilidad causal** | **Directa** (`.explicar()` con engrama, `alfa`, veto, `ctx`) | Caja negra (requiere SHAP/LIME aproximados) | Parcial (SHAP por árbol) | Alta (coeficientes $\beta$) | Alta (vecinos) |
| **Precisión en datos crudos (imagen/audio/texto)** | **No aplica solo** (necesita un encoder o `Cortex`) | **Superior** (SOTA en GPU) | Bajo en datos crudos | Bajo en datos crudos | Bajo en datos crudos |
| **Precisión en tablas estáticas grandes (offline)** | Competitivo en `N` pequeño/colineal; no reemplaza a GBDT en millones de filas | Medio–alto | **Superior** (estándar en tabular estático) | Bueno si la relación es lineal | Bajo en alta dimensión |

---

## 6. Cuándo SÍ y cuándo NO usar `Engrama Core` (Fronteras honestas)

### Cuándo SÍ conviene
* **Memoria continua y filtro OOD para LLMs locales (`MemoriaContinuaLLM`):** aprender reglas nuevas en microsegundos y bloquear alucinaciones fuera de dominio.
* **Sistemas *edge* / industriales / clínicos en CPU pura:** sensores con riesgo de caída, detección Zero-Day y requisitos estrictos de vetos deterministas y auditoría.
* **Aprendizaje incremental sin *replay*:** cuando por privacidad o almacenamiento no puedes guardar datos históricos para reentrenar.

### Cuándo NO conviene
* **Percepción cruda de alta resolución** (audio de habla compleja, imágenes naturales complejas, lenguaje crudo): ahí `Engrama Core` debe actuar **encima** de un encoder congelado (o de `Engrama Cortex`), nunca en lugar de él.
* **Problemas tabulares estáticos masivos sin requisito online/OOD:** un `LightGBM`/`CatBoost` bien ajustado en entrenamiento offline suele ser más práctico y preciso.
* **Almacenes masivos sin consolidación ($K > 50\text{k}$ engramas sin IVF/Welford):** el costo de búsqueda lineal crece con el número de prototipos.

---

## 7. Referencias en el repositorio
* Núcleo Rust: [crates/engrama_core/src/](file:///home/vigmarcarlo/Proyectos/Engrama/crates/engrama_core/src)
* SDK Python: [python/engrama/core.py](file:///home/vigmarcarlo/Proyectos/Engrama/python/engrama/core.py) y [python/engrama/llm_bridge.py](file:///home/vigmarcarlo/Proyectos/Engrama/python/engrama/llm_bridge.py)
* Referencia técnica de API y formato `.eng` v3: [docs/api_referencia.md](file:///home/vigmarcarlo/Proyectos/Engrama/docs/api_referencia.md)
* Demostrador rápido en CPU: [examples/demo_memoria_llm_edge.py](file:///home/vigmarcarlo/Proyectos/Engrama/examples/demo_memoria_llm_edge.py)

