# Guía Didáctica: `Engrama Cortex` (`v0.3.0`)

> **En una frase:** `Engrama Cortex` es una **arquitectura de percepción visual multicapa sin *backpropagation* global**, escrita en Rust puro (`matrixmultiply` SGEMM + `rayon`, `0` GPU, `0` VRAM), diseñada para extraer representaciones geométricas estables directamente desde píxeles crudos en CPU y acoplarse con `Engrama Core`.

---

## 1. Intuición: ¿por qué existe `Cortex` separado de `Core`?

Si alimentas píxeles crudos ($32 \times 32 \times 3$) directamente a una memoria de prototipos como `Engrama Core`, ocurre un problema geométrico inmediato: **desplazar una imagen 3 píxeles a la derecha cambia casi todas las coordenadas del vector**, haciendo que un mismo objeto parezca completamente distinto (en MNIST desplazado $\pm 3\text{ px}$, `Engrama Core` plano cae de `92.28%` a `47.18%`).

Para resolver eso sin recurrir a GPUs ni a *backpropagation* global, `Engrama Cortex` emula la jerarquía temprana de la corteza visual (`V1 -> V2 -> Geometría espacial`):
* **Aprende filtros locales etapa por etapa** (ninguna capa envía gradientes hacia atrás a capas previas).
* **Descarta el fondo plano en `0` operaciones** (poda nativa de parches sin contraste).
* **Fuerza dispersión extrema (`k-WTA`, >96% ceros)** en la capa intermedia para capturar co-ocurrencias limpias de bordes y partes.
* **Verifica coherencia espacial (`EnrutamientoGeometrico`)** y clasifica con un solver lineal matricial-libre (`CG-Ridge`, `0` MB de matriz Gram) + prototipos residuales.

---

## 2. Anatomía jerárquica de `Engrama Cortex`

1. **`CapaV1` (bordes y texturas locales):**
   * Extrae parches $k \times k \times C$ de la imagen.
   * Aplica **Normalización de Contraste Local (LCN)** y **poda nativa de fondo** (si la varianza del parche $\sigma_{i,j} < \tau_{\text{bg}}$, se salta en `0` operaciones; hasta `49.2%` de ahorro en imágenes con fondo uniforme).
   * Empaqueta parches activos y aplica **blanqueo ZCA** + proyección sobre diccionario V1 usando `matrixmultiply::sgemm` (AVX2/FMA).
   * Emite **activaciones de polaridad dual**:
     $$a^+_m(p) = \max(0,\; s_m - \theta), \qquad a^-_m(p) = \max(0,\; -s_m - \theta)$$
2. **`CapaV2Dispersa` (co-ocurrencias de partes en formato CSR):**
   * Aplica *pooling* híbrido ($0.5\max + 0.5\,L_2$) sobre el mapa V1.
   * Aplica inhibición lateral **`k-WTA`** (conserva solo los $k \in [16, 32]$ canales más activos por posición $\to >96\%$ ceros en estructura dispersa CSR).
   * Agrupa super-parches $3 \times 3$ dispersos mediante ***K-Means* esférico local** para formar el diccionario V2.
3. **Pirámide Espacial (`SPM`) + Kernel Hellinger ($\sqrt{\cdot}$):**
   * Resume los mapas V1 y V2 por cuadrantes espaciales preservando estructura topológica y aplica raíz cuadrada (Hellinger) para estabilizar magnitudes.
4. **`EnrutamientoGeometrico` (consenso espacial de partes):**
   * Cada canal activo $j$ en coordenada $(y, x)$ aprende su desplazamiento esperado $\Delta_{j,c}$ hacia el centro del objeto de clase $c$ y emite un voto $\hat{p}_{j \to c} = (y, x) + \Delta_{j,c}$.
   * Si los votos coinciden (baja dispersión $\sigma_c$), refuerza esa clase; si están dispersos ($\min_c \sigma_c > \sigma_{\max}$), dispara una **alerta de anomalía estructural / OOD**.
5. **`CabezaResidual` (`CG-Ridge` matricial-libre + prototipos residuales):**
   * Resuelve $(X_{\text{std}}^T X_{\text{std}} + \lambda I) W = X_{\text{std}}^T Y$ mediante **Gradiente Conjugado por bloques con SGEMM** sin materializar nunca la matriz de Gram $X^T X$ (`0` MB de Gram; reduce el ajuste en CIFAR-10 de `121.2 s` a `15.6 s`).
   * Entrena prototipos residuales locales sobre el error $r_i = y_i - S_{\text{ridge}}(x_i)$.

---

## 3. Esquema del proceso de aprendizaje (4 etapas locales, `0` *backprop*)

```mermaid
flowchart TD
    I["Imágenes crudas (H × W × C)"] --> E1["Etapa 1 — CapaV1 (Sin supervisión)"]
    E1 --> E1a["Parches -> LCN + Poda de fondo (0 ops) -> Blanqueo ZCA (SGEMM)"]
    E1a --> E1b["Aprender diccionario V1 -> Proyección dual-polaridad (a+, a-)"]

    E1b --> E2["Etapa 2 — CapaV2Dispersa (Sin supervisión)"]
    E2 --> E2a["Pooling híbrido (Max + L2) -> Inhibición lateral k-WTA (>96% ceros CSR)"]
    E2a --> E2b["Super-parches 3×3 dispersos -> K-Means esférico -> Diccionario V2"]

    E2b --> E3["Etapa 3 — Geometría y Descriptores"]
    E3 --> E3a["Pirámide Espacial (SPM V1 + V2) + Kernel Hellinger (√·)"]
    E3 --> E3b["EnrutamientoGeometrico: aprende desplazamientos Δ_{j,c} por clase"]

    E3a --> E4["Etapa 4 — CabezaResidual (Supervisada local)"]
    E3b --> E4
    E4 --> E4a["CG-Ridge matricial-libre (SGEMM, 0 MB Gram) -> Tendencia S_ridge(x)"]
    E4a --> E4b["Prototipos residuales sobre r_i = y_i - S_ridge(x_i)"]
    E4b --> OUT["Predicción final o Features congeladas para Engrama Core"]
```

### Acoplamiento con `Engrama Core`: el Bucle Cortical–Hipocampal (`inferir_bucle`)

Cuando `Cortex` y `Core` trabajan juntos en inferencia, el sistema evita gastar cómputo extra en casos fáciles y solo refina cuando detecta incertidumbre o degradación:

```mermaid
flowchart LR
    IMG["Imagen nueva"] --> P1["1.ª Pasada rápida (Bottom-Up): Cortex -> Features -> Engrama Core"]
    P1 --> DEC{"¿Confianza alta y sin OOD ni anomalía geométrica?"}
    DEC -- "Sí (~96% imágenes limpias)" --> FAST["Respuesta directa (~484 µs)"]
    DEC -- "No (OOD, ruido u oclusión)" --> TD["Priming Top-Down: Core + Enrutamiento envían ganancia por canal a Cortex (sin mutar pesos)"]
    TD --> P2["2.ª Pasada focalizada: CapaV1/V2/SPM modulados -> Re-evaluación en Core"]
    P2 --> FINAL["Decisión refinada + Traza .explicar()"]
```

### Estrategia anti-*drift* en aprendizaje continuo visual
En aprendizaje continuo por clases (p. ej. *Split-Fashion-MNIST*, 5 tareas, `0` *replay*):
* **Modo A (recomendado):** se entrenan `V1 + V2` en la tarea inicial y se **congelan** como base perceptual fija, mientras la memoria/cabeza aprende nuevas clases sin olvidar (`79.30%` precisión final, `86.41%` Avg Inc en `26.1 s` en CPU).
* **Modo B (aditivo sin congelar):** modificar el diccionario V2 entre tareas provoca *drift* representacional y empeora el olvido (`61.20%`).

---

## 4. Comparativa: `Engrama Cortex` vs. `Engrama Core`

| Dimensión | `Engrama Cortex` (`v0.3.0`) | `Engrama Core` (`v0.8.0`) |
| :--- | :--- | :--- |
| **Analogía biológica** | Corteza visual temprana (`V1 -> V2 -> Geometría`) | Hipocampo / memoria asociativa modulada |
| **Qué resuelve** | Invarianza a traslación, contraste, bordes y partes en píxeles crudos | Aprendizaje continuo *one-shot*, fusión multimodal, OOD y vetos |
| **Velocidad de aprendizaje** | Segundos–minutos en CPU (lote local: `~100–148 s` en CIFAR-10 completo) | Microsegundos por hecho (`~21 µs` *online*) |
| **Uso típico en conjunto** | Extrae el vector de características `F(img)` sin GPU | Almacena, consolida, modula y verifica `F(img)` con OOD y `.explicar()` |

---

## 5. Comparativa honesta: `Engrama Cortex` vs. Modelos Clásicos de Visión

| Criterio | `Engrama Cortex` (`v0.3.0`) | CNN / ResNet (Backprop) | Vision Transformer (ViT) | ZCA+KMeans / PCANet / SoftHebb (sin backprop) | MLP sobre píxeles crudos |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Hardware requerido** | **CPU pura (`0` GPU / `0` VRAM)** | GPU recomendada/necesaria para escalar | GPU indispensable | CPU / GPU ligera | CPU / GPU |
| **Backpropagation global** | **No** (aprendizaje 100% local) | Sí | Sí | No | Sí |
| **CIFAR-10 RGB (50k/10k)** | **`75.45%` std / `76.36%` TTA** (`147.8 s`, `4.57 GB` RAM, `0` GPU) | **`92%–96%+`** (ResNet en GPU) | **`95%–99%`** (preentrenado en GPU) | `~70%–81%` (según escala y cómputo) | `~50%–56%` |
| **Aprendizaje continuo sin *replay*** | **Alto** (`79.30%` Split-Fashion-MNIST congelando V1+V2) | **Muy bajo** sin replay | **Muy bajo** sin replay/prompts | Medio–alto si congela filtros | **Muy bajo** (`~19%`) |
| **Detección de anomalía estructural** | **Nativa** (`EnrutamientoGeometrico` + `Core`) | No nativa | No nativa | No nativa | No nativa |
| **Refinamiento condicional *top-down*** | **Sí** (`inferir_bucle`, 2.ª pasada solo en casos dudosos) | No (siempre 1 pasada fija) | No | No | No |
| **Escalabilidad a visión abierta (ImageNet, detección compleja)** | **Limitada** (jerarquía poco profunda de 2 etapas) | **Muy alta** | **Estado del arte** | Limitada | Muy baja |

---

## 6. Cuándo SÍ y cuándo NO usar `Engrama Cortex` (Fronteras honestas)

### Cuándo SÍ conviene
* **Visión *edge* sin GPU (`0` VRAM):** clasificación o inspección visual compacta en CPU con presupuesto estricto de RAM y entrenamiento rápido en segundos/minutos.
* **Aprendizaje continuo visual *on-device*:** aprender nuevas categorías visuales sin *replay* ni *backpropagation* acoplando `Cortex` congelado + `Engrama Core`.
* **Investigación en aprendizaje local / biológicamente plausible:** probar percepción sin transporte global de pesos, inhibición `k-WTA` y modulación *top-down*.

### Cuándo NO conviene
* **Clasificación RGB abierta de máxima precisión (ImageNet, CIFAR-10 >90%, detección/segmentación compleja):** las CNNs y ViTs entrenados con *backpropagation* en GPU mantienen una ventaja muy amplia (`>90%` vs `~76%` en CIFAR-10).
* **Audio de habla compleja o dominios que requieren preentrenamiento lingüístico/fonético masivo:** `Cortex` aprende filtros locales desde cero y no sustituye a modelos preentrenados en miles de horas de habla o millones de imágenes.
* **Oclusión física severa que exige reconstruir información faltante:** el bucle *top-down* solo modula ganancia de canales existentes (`+0.40 pts` bajo oclusión `8×8`); no posee un modelo generativo que reconstruya píxeles destruidos.

---

## 7. Referencias en el repositorio
* Núcleo Rust visual: [crates/engrama_cortex/src/](file:///home/vigmarcarlo/Proyectos/Engrama/crates/engrama_cortex/src)
* SDK Python: [python/engrama/cortex.py](file:///home/vigmarcarlo/Proyectos/Engrama/python/engrama/cortex.py)
* Benchmark reproducible CIFAR-10: [benchmarks/cortex/bench_cifar10_v2.py](file:///home/vigmarcarlo/Proyectos/Engrama/benchmarks/cortex/bench_cifar10_v2.py)
* Benchmark del bucle cortical–hipocampal: [benchmarks/core/bench_modulacion_v071.py](file:///home/vigmarcarlo/Proyectos/Engrama/benchmarks/core/bench_modulacion_v071.py)

