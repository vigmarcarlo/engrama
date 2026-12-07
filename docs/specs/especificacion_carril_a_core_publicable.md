# Especificación Técnica — Carril A: `Engrama Core` v6 (Unidad Básica Refinada para Publicación y Aplicación)

**Estado:** Especificación de diseño  
**Base de partida:** `v5/` (`engrama_core` v0.5.0 en Rust puro, `0` dependencias externas)  
**Objetivo:** Consolidar la unidad básica `Engrama` como librería científica y de producción lista para publicación, despliegue *edge* y acoplamiento como capa de memoria episódica, aprendizaje continuo y seguridad auditable sobre *embeddings* modernos.

---

## 1. Diagnóstico de `v5` y Problemas a Resolver

`v5` demostró resultados competitivos o superiores a modelos clásicos en **Split-MNIST (`96.06%`, 0 replay, `2.68%` olvido)**, **UCI Heart Disease (`82.7%`, superando RF/MLP/HistGB)**, **ECG5000 (`99.19%` selectiva)** y **AI4I 2020 *Zero-Day* (`82.1%–100%` vs `7.1%–10.7%`)**. Sin embargo, quedan 4 brechas concretas para publicación y uso real:

1. **Complejidad de inferencia lineal $O(K \cdot D)$:** con $K > 2{,}000$ trazos en alta dimensión (`Split-MNIST` `10k × 196D`), la búsqueda exacta tarda `449–1,181 ms` frente a `~10 ms` de un MLP en BLAS.
2. **Geometría isotrópica en tablas heterogéneas y desbalanceadas:** en `AI4I 2020`, `F1 = 48.7%` queda debajo de `HistGB` (`75.1%`) porque todas las coordenadas pesan igual en la distancia y las abstenciones OOD se cuentan como falsas alarmas binarias.
3. **Orientación marginal limitada ($\eta_k^2$):** `aprender_orientacion` detecta relevancia marginal por faceta, pero falla cuando la señal solo existe en interacción de pares (ej. `XOR` oculto entre distractores, donde $\eta_k^2 = 0$).
4. **Ergonomía y configuración acumulada (`ConfigEngrama`):** 15 campos planos heredados de `v1`–`v5` y ausencia de bindings directos a Python/NumPy para acoplar el core Rust sobre *embeddings* reales (CLIP, DINOv2, Whisper, LLMs).

---

## 2. Rediseño de la Unidad Básica (`Engrama` v6)

### 2.1 Limpieza y Estructuración de `ConfigEngrama`
En lugar de 15 banderas sueltas, agrupar la configuración en 3 subestructuras ortogonales + perfiles preconfigurados (*presets*) validados:

```rust
pub struct ConfigGeometria {
    pub metrica: MetricaDistancia,         // Euclidiana | Coseno | Ponderada(Vec<f64>)
    pub modo_resonancia: ModoResonancia,   // Estricto | Rbf { top_k: Option<usize> }
    pub incluir_facetas_en_prototipo: bool,
    pub sensible_al_orden: bool,
    pub salida_continua: bool,
}

pub struct ConfigPlasticidad {
    pub radio_inicial: f64,
    pub radio_adaptativo: bool,
    pub radio_minimo: f64,
    pub tasa_hebb: f64,
    pub consolidar_prototipos: bool,
    pub homeostasis_sinaptica: bool,
    pub max_trazos: Option<usize>,
}

pub struct ConfigEjecucion {
    pub umbral_activacion: f64,
    pub trazar: bool,
    pub usar_indice_ivf: bool,             // Activación automática si K >= umbral_ivf
    pub umbral_ivf: usize,                 // Por defecto: 512
}
```

**Perfiles (*Presets*) de fábrica:**
* `ConfigEngrama::simbolico_relacional()` — firma 4D pura, resonancia estricta, trazabilidad activa (para lógica, grafos, reglas y seguridad).
* `ConfigEngrama::prototipico_rbf()` — prototipo enriquecido, RBF `top_k=7`, homeostasis `ln(1+w)`, índice IVF automático (para tablas, señales y *embeddings*).
* `ConfigEngrama::edge_one_class()` — detector de anomalías / *Zero-Day* con abstención calibrada y mínima huella de memoria.

---

### 2.2 Índice Espacial Online en 2 Niveles (`IndiceIVF` en Rust `std`)
Para romper el cuello $O(K \cdot D)$ sin perder `0` dependencias ni garantías OOD:

* **Régimen pequeño ($K < 512$):** escaneo lineal contiguo `Vec<f64>` (óptimo en caché L1/L2 y auto-vectorización SIMD).
* **Régimen grande ($K \ge 512$):** índice **IVF online** mantenido por `MemoriaContexto`:
  * Mantiene $C \approx \lceil \sqrt{K} \rceil$ **macro-centroides** (clústeres de prototipos), cada uno con su centroide $\bar{c}_j$, su lista de índices de trazos y su **radio envolvente máximo** $R_j = \max_{r \in C_j} (\|p_r - \bar{c}_j\| + \epsilon_r)$.
  * **En inserción/consolidación:** asigna el nuevo trazo al macro-centroide más cercano (o divide un clúster si supera $2\sqrt{K}$ trazos) en $O(\sqrt{K} \cdot D)$.
  * **En inferencia:**
    1. Calcula distancia $d(q, \bar{c}_j)$ a los $C$ macro-centroides ($O(\sqrt{K} \cdot D)$).
    2. **Poda exacta por desigualdad triangular:** descarta cualquier clúster donde $d(q, \bar{c}_j) > R_j$ (es matemáticamente imposible que contenga un trazo resonante).
    3. Sondea únicamente los clústeres candidatos (o los `n_probe` más cercanos en modo aproximado configurable) y ejecuta la resonancia RBF `top_k` exacta.
* **Propiedad clave:** en modo exacto con poda triangular, el resultado es **bit-a-bit idéntico** a la búsqueda lineal (cero degradación de precisión y **garantía OOD intacta**), reduciendo las evaluaciones de distancia en `5x–15x`.

---

### 2.3 Métrica Anisotrópica Ponderada ($\omega_k$) y Detección de Interacciones
Para corregir el desempeño en tablas heterogéneas (`AI4I 2020`) y cerrar la deuda técnica de `XOR` oculto:

1. **Distancia ponderada:**
   $$d_{\omega}(x, p) = \sqrt{\sum_{k=1}^{D} \omega_k (x_k - p_k)^2}, \qquad \omega_k \ge 0, \quad \frac{1}{D}\sum_{k=1}^{D} \omega_k = 1$$
2. **Estimación local de pesos $\omega_k$ sin backprop:**
   * **Primer orden (marginal):** $\eta_k^2$ (varianza explicada entre clases, ya existente en `aprender_orientacion`).
   * **Segundo orden (interacciones por pares, opcional cuando $\max_k \eta_k^2 < \tau_{\text{int}}$):** para pares $(a, b)$ de facetas, calcula el poder discriminativo de su disonancia local $|v_a - v_b|$ y su producto centrado $(v_a - \bar{v}_a)(v_b - \bar{v}_b)$ respecto a la clase $y$. Esto rescata facetas cuya señal es puramente relacional (ej. `XOR` oculto entre distractores) sin explosión combinatoria para $D \le 64$.
3. **Decisión formal de 3 salidas (separando Fallo vs. Incertidumbre OOD):**
   * Exponer en `ResultadoInferencia`: `salida: Option<Salida>`, `confianza: f64` (margen normalizado entre clase ganadora y segunda mejor), `estado: EstadoDecision` (`Resonancia`, `VetoOntologico`, `AbstencionOOD`).
   * En benchmarks desbalanceados (`AI4I 2020`), permite evaluar por separado la **precisión/F1 sobre predicciones seguras** y la **tasa de derivación/alerta OOD**, evitando inflar falsos positivos al mezclar ambos conceptos.

---

### 2.4 Interoperabilidad Python (`engrama_py` vía `PyO3`) y Persistencia `.eng` v2
* **Crate separado `v6/engrama_py/`** (el núcleo `engrama_core` sigue con **`0` dependencias**):
  * Expone `Engrama`, `ConfigEngrama`, `aprender_lote(X, y)` e `inferir_lote(X)` aceptando buffers contiguos de NumPy (`float64`/`float32`) sin copias innecesarias.
  * Permite acoplar `Engrama` en 5 líneas de Python encima de cualquier extractor moderno (`DINOv2`, `CLIP`, `Whisper`, `SentenceTransformers`).
* **Formato binario `.eng` versionado:** incluir cabecera con versión de esquema, pesos $\omega_k$ y opción de reconstruir `IndiceIVF` al cargar.

---

## 3. Plan de Validación y KPIs de Publicación (Carril A)

| Benchmark | Referencia `v5` | Meta `v6` (Carril A) | Qué valida |
| :--- | :---: | :---: | :--- |
| **Split-MNIST (`10k × 196D`, 0 replay)** | `96.06%` · `1,181 ms` | **`≥ 95.5%`** · **`< 150 ms`** | Índice IVF + paridad sin olvido |
| **AI4I 2020 (Estático + Zero-Day `PWF`)** | `F1=48.7%` · `ZD=82–100%` | **`F1 ≥ 68%`** · **`ZD ≥ 85–100%`** | Métrica anisotrópica $\omega_k$ + 3 salidas |
| **UCI Heart Disease (5 semillas)** | `82.7% ± 2.5%` · `0.47 ms` | Mantener **`≥ 82.5%`** | No regresión en datos pequeños |
| **ECG5000 (Supervisado + Zero-Day)** | `99.19%` sel. · `90.5 µs` | **`≥ 99.1%`** · **`< 40 µs`** | Latencia *edge* mejorada |
| **XOR oculto (2 relevantes + 10 distractores)** | No resuelto ($\eta_k^2=0$) | **`≥ 95%`** autónomo | Descubrimiento de interacciones de 2º orden |
| **Nuevo — Split-CIFAR-100 sobre *Embeddings* congelados** | — | **`≥ 80%`** (0 replay, `< 5%` olvido) | Caso de uso estrella para publicación (Memoria Episódica + Foundation Models) |

---

## 4. Hoja de Ruta de Implementación (Carril A)
1. **Fase A1:** Refactor de `ConfigEngrama` (presets) + `ResultadoInferencia` con confianza/margen + tests de paridad `13/13`.
2. **Fase A2:** Implementación de `IndiceIVF` con poda triangular exacta + benchmark de aceleración en `Split-MNIST` y `ECG5000`.
3. **Fase A3:** Métrica ponderada $\omega_k$ + detección de interacciones de 2º orden + re-evaluación en `AI4I 2020` y `XOR` oculto.
4. **Fase A4:** Bindings `PyO3` (`engrama_py`) + experimento publicable de **Continual Learning sobre *Embeddings*** (DINOv2/CLIP en Split-CIFAR-100) + borrador de paper técnico.
