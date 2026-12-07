# Especificaciones Técnicas de Ingeniería: Salto Arquitectónico (`engrama_core v0.7.0` + `engrama_cortex v0.2.0`)

**Estado:** Revisado y Alineado con el Workspace — Listo para Implementación en Antigravity  
**Restricciones Invariantes del Workspace:**
1. **Rust `std` puro (`0` dependencias externas en crates core y FFI)**, compilado como librería `rlib` y C-ABI `cdylib`.
2. **`0` *Backpropagation* global / `0` GPU / `0` VRAM** (ejecución determinista en CPU).
3. **Trazabilidad total:** Toda predicción o veto debe exponer su ruta causal mediante `.explicar()` (incluyendo pesos modales efectivos, modalidades ausentes y origen consolidado/episódico).
4. **Compatibilidad:** Lectura retrocompatible de archivos `.eng` v1/v2 existentes (`MAGIC = b"ENGR"`, `version = 1u16 | 2u16`) mientras se escribe `.eng` v3 con verificación `CRC32`.
5. **Frontera de precisión numérica:** El núcleo histórico v0.6 (`Engrama` / `MemoriaContexto`) se mantiene en `f64` para no romper paridad ni tests existentes; los nuevos módulos `EngramaMultifaceta`, `engrama_cortex` y la C-ABI v0.7/v0.2 operan nativamente en `f32` (promoción automática `f64 → f32` al cargar `.eng` v1/v2).

---

## 1. Mapa de Cambios en el Workspace Rust + Python

Se adopta la estructura limpia del workspace (`crates/`, `python/`, `benchmarks/`, `tests/`, `docs/`), incorporando `crates/engrama_ffi` como crate dedicado que unifica la exposición C-ABI de `engrama_core` y `engrama_cortex`:

```text
Engrama/
├── Cargo.toml                              # Workspace: crates/engrama_core (0.7.0), crates/engrama_cortex (0.2.0), crates/engrama_ffi (0.7.0)
├── crates/
│   ├── engrama_core/
│   │   └── src/
│   │       ├── lib.rs                      # Re-exporta módulos v0.6 y nuevos módulos v0.7
│   │       ├── engrama.rs                  # Núcleo v0.6 existente (f64, sin breaking changes)
│   │       ├── engrama_multifaceta.rs      # [NUEVO] Engrama multifaceta (f32), atención α_m(c) y .explicar()
│   │       ├── consolidacion.rs            # [NUEVO] Consolidación nocturna (Welford paralelo + poda IVF)
│   │       ├── metrica.rs                  # ProyectorMahalanobis y ModeloBaseLineal existentes
│   │       ├── indice.rs                   # IndiceIVF existente con poda por desigualdad triangular
│   │       ├── invariantes.rs              # Motor de vetos ontológicos en cortocircuito
│   │       ├── persistencia.rs             # Formato .eng v1/v2 existente (MAGIC b"ENGR")
│   │       ├── serializacion_v3.rs         # [NUEVO] Formato binario .eng v3 (multimodal + CRC32 + fallback v1/v2)
│   │       └── ffi.rs                      # C-ABI v0.6 existente (conservada por retrocompatibilidad)
│   ├── engrama_cortex/
│   │   └── src/
│   │       ├── lib.rs                      # Re-exporta CapaV2 dispersa y EnrutamientoGeometrico
│   │       ├── capa_visual.rs              # CapaV1 congelable (LCN/ZCA, polaridad dual, poda de fondo)
│   │       ├── capa_v2.rs                  # [NUEVO] Co-ocurrencia espacial dispersa, k-WTA, K-Means esférico y L2-pooling
│   │       ├── enrutamiento.rs             # [NUEVO] Consenso geométrico entre partes (Capsule-like voting + OOD)
│   │       ├── pooling.rs                  # Pirámide espacial multi-escala (SPM V1 + V2) y Pooling híbrido
│   │       └── cabeza_residual.rs          # Ridge multiclase + GLVQ + prototipos residuales
│   └── engrama_ffi/                        # [NUEVO] Crate cdylib unificado (0 deps externas)
│       ├── Cargo.toml                      # Depende únicamente de engrama_core y engrama_cortex
│       └── src/
│           └── c_api.rs                    # Endpoints v0.7/v0.2 zero-copy (*const f32) + ciclo de vida seguro
├── python/
│   └── engrama/
│       ├── __init__.py
│       ├── core.py                         # [NUEVO] Wrapper ctypes/numpy zero-copy para multifaceta, .eng v3 y consolidación
│       ├── cortex.py                       # [NUEVO] Wrapper para jerarquía V1 -> V2 y enrutamiento
│       └── llm_bridge.py                   # [NUEVO] Conector memoria continua + filtro OOD para embeddings congelados
├── benchmarks/
│   ├── cortex/
│   │   └── bench_cifar10_v2.py             # [NUEVO] Ablación V1 vs V1+V2+Enrutamiento en CIFAR-10 (meta: >= 80%)
│   └── core/
│       ├── bench_consolidacion_cil.py      # [NUEVO] Split-CIFAR100 (20 tareas, 0 replay) midiendo compresión de memoria
│       └── bench_multimodal_drop.py        # [NUEVO] Caída sensorial (zeros) y fusión multifaceta (< 100 µs/muestra)
└── tests/
    └── test_v07_v02.py                     # [NUEVO] Suite de integración Python + Rust (FFI, .eng v2->v3, LLM bridge)
```

---

## 2. Especificación Técnica 1: `engrama_cortex v0.2.0` (`CapaV2` Dispersa + Enrutamiento)

### 2.1 Objetivo
Superar el techo de `74.87%` (Flip TTA) / `73.87%` (estándar) en `CIFAR-10` capturando relaciones espaciales entre partes de orden superior sin *backpropagation*, manteniendo consumo de RAM $< 5.0\text{ GB}$ y entrenamiento total en CPU $< 45\text{ s}$.

### 2.2 Pipeline de `CapaV2` (`engrama_cortex/src/capa_v2.rs`)
1. **Entrada:** Tensor de salida de `CapaV1` de dimensiones $(H_1 \times W_1 \times C_1)$, con $C_1 = 1{,}024$ (polaridad dual).
2. **Inhibición Lateral *k-Winners-Take-All* (`k-WTA`) con Representación Dispersa Real:**
   * En cada celda espacial $(y, x)$, conservar únicamente los $k$ canales con mayor activación ($k \in [16, 32]$).
   * Almacenar el mapa `k-WTA` en formato disperso nativo `MapaDisperso` (`Vec<(u16, f32)>` por celda, $>96\%$ ceros implícitos) para que los productos punto de `CapaV2` iteren **únicamente sobre índices activos** (aceleración real $>15\times$ y ahorro de RAM).
3. **Extracción de Súper-Parches de Co-ocurrencia Multi-Escala:**
   * Ventanas $P_2 \times P_2$ ($P_2 = 3$, *stride* $= 1$) en formato disperso:
     * **Dilatación $d = 1$:** co-ocurrencia local ($3 \times 3$ adyacente).
     * **Dilatación $d = 2$ (opcional/configurable):** co-ocurrencia de contexto medio ($5 \times 5$ efectivo), procesada con un diccionario independiente o compartiendo presupuesto de centroides ($M_{2,d1} + M_{2,d2} = 512$) para evitar duplicar dimensionalidad.
   * Descartar parches cuya norma $L_2 < \tau_{\text{fondo}}$ en `0` operaciones de proyección.
4. **Aprendizaje Local de Diccionario `V2` (`K-Means` Esférico / `SoftHebb`):**
   * Entrenar $M_2 = 512$ centroides normalizados ($\|w_j\|_2 = 1$) mediante actualizaciones locales sin gradiente global sobre submuestreo estratificado de parches activos (paralelizable por bloques en `std::thread`).
   * Aplicar **polaridad dual** $[\max(0, z - \mu), \; \max(0, -z - \mu)]$ generando $C_2 = 1{,}024$ canales `V2`.
5. **Pooling Híbrido (`Max-Pool` + `L2-Pool`) en `pooling.rs`:**
   * Combinar $0.5 \cdot \max(\cdot) + 0.5 \cdot \sqrt{\sum (\cdot)^2 + \epsilon}$ sobre ventanas $2 \times 2$ para lograr invariancia a micro-traslaciones y deformaciones elásticas.
6. **Fusión Piramidal Acotada (`SPM` Multi-Capa):**
   * Concatenar `SPM(V1)` + `SPM(V2)` normalizados por bloque ($L_2$) antes de `CabezaResidual`.
   * **Control de presupuesto dimensional (RAM $< 5\text{ GB}$):** Usar pirámide compacta (ej. $1\times 1 + 2\times 2 = 5$ celdas por nivel, o $1\times 1 + 2\times 2 + 3\times 3$ con selección top-$\eta^2$ de canales) de modo que la dimensión final entregada a `CabezaResidual` sea $\le 12{,}288\text{D}$ (o utilizar proyección `ProyectorMahalanobis` / Ridge dual si supera $8{,}192\text{D}$).

### 2.3 Consenso Geométrico entre Partes (`engrama_cortex/src/enrutamiento.rs`)
* **Entrenamiento local de desplazamientos $\Delta_{j,c}$:** Durante la fase de ajuste, para cada canal activo $j$ en `V2` en posición normalizada $(y, x) \in [0, 1]^2$ de una imagen de clase $c$, acumular el desplazamiento hacia el centro geométrico $(0.5, 0.5)$ ponderado por activación $a_j(y, x)$:
  $$\Delta_{j,c} = \frac{\sum a_j(y, x) \cdot \big((0.5, 0.5) - (y, x)\big)}{\sum a_j(y, x) + \epsilon}$$
* **Inferencia y detección OOD estructural:** Cada filtro activo $j$ en $(y, x)$ vota por $\hat{p}_{j \to c} = (y, x) + \Delta_{j,c}$ con peso $a_j(y, x)$. Se calcula la varianza espacial ponderada $\sigma_c^2$ de los votos para cada clase $c$.
  * El puntaje de consenso $s_{\text{geo}}(c) = \exp(-\sigma_c^2 / (2\sigma_{\max}^2))$ modula los *logits* de `CabezaResidual` mediante mezcla controlada $(1 - \beta) \cdot \text{logit}_{\text{res}}(c) + \beta \cdot s_{\text{geo}}(c)$.
  * Si $\min_c \sigma_c > \sigma_{\max}$, se penaliza la confianza global y se activa la bandera `anomalia_estructural = true` (OOD) en la traza `.explicar()`.

---

## 3. Especificación Técnica 2: `engrama_core v0.7.0` (Multifaceta + Consolidación + `.eng` v3)

### 3.1 Engrama Multifaceta (`engrama_core/src/engrama_multifaceta.rs`)
Sustituye el vector único por una estructura compuesta por $M$ modalidades desacopladas con **precisión adaptativa según dimensionalidad** (evitando la explosión $O(D^2)/O(D^3)$ en embeddings de alta dimensión):

```rust
/// Estrategia de matriz de precisión según dimensionalidad D:
/// - D <= 128: Cholesky completa O(D^2) de (Sigma_m + lambda*I)^-1 (máxima fidelidad correlacional)
/// - D > 128:  Precisión diagonal O(D) = 1 / (var_i + lambda) (garantiza < 100 µs en embeddings LLM)
#[derive(Debug, Clone)]
pub enum PrecisionModal {
    Diagonal {
        varianza: Vec<f32>,         // sigma_i^2 para Welford exacto
        inv_varianza: Vec<f32>,     // 1 / (sigma_i^2 + lambda) precalculada
    },
    CholeskyCompleta {
        covarianza: Vec<f32>,       // Triangular inferior de Sigma_m (para fusión Welford exacta)
        precision_cholesky: Vec<f32>, // Triangular inferior L tal que L * L^T = (Sigma_m + lambda*I)^-1
    },
}

#[derive(Debug, Clone)]
pub struct FacetaModal {
    pub modalidad_id: u8,           // 0: Visual, 1: Tabular/Señal, 2: Texto/Embedding
    pub dim: u32,
    pub centroide: Vec<f32>,
    pub precision: PrecisionModal,
    pub peso_base: f32,             // Importancia intrínseca aprendida
    pub n_muestras: u64,            // Soporte exacto para actualización de Welford
    pub activaciones: u64,
}

#[derive(Debug, Clone)]
pub struct EngramaMultifaceta {
    pub id: u64,
    pub clase_id: u32,
    pub facetas: Vec<FacetaModal>,
    pub vecinos_grafo: Vec<(u64, u8, f32)>, // (destino_id, tipo_relacion, fuerza_hebbiana)
    pub es_esquema_consolidado: bool,
}
```

* **Detección de caída sensorial y Atención Contextual Dinámica $\alpha_m(c)$:**
  * Para cada modalidad recibida $x_m$:
    * Si $x_m$ está ausente, contiene valores no finitos o su norma $\|x_m\|_2 < \epsilon_{\text{sensor}}$ (`1e-6`, p. ej. vector de ceros por caída de sensor), se asigna $\text{confianza}_m = 0.0$ y se registra en `modalidades_ausentes`.
    * Si está activa, se calcula la distancia de Mahalanobis normalizada por dimensión $\tilde{d}_m^2 = \frac{1}{D_m}(x_m - \mu_m)^T \Sigma_m^{-1} (x_m - \mu_m)$ y $\text{confianza}_m = \exp(-0.5 \cdot \tilde{d}_m^2) \in (0, 1]$.
  * Renormalización en tiempo $O(M)$:
    $$\alpha_m(c) = \frac{\text{confianza}_m \cdot \text{peso\_base}_m}{\sum_k \text{confianza}_k \cdot \text{peso\_base}_k}$$
  * Si todas las modalidades fallan ($\sum_k \text{confianza}_k \cdot \text{peso\_base}_k \le \epsilon$), el motor retorna `EstadoDecision::Abstencion` con bandera `es_ood = true`.
* **Contrato de Trazabilidad (`.explicar()`):**
  * Retorna `TrazaMultifaceta` con: `clase_predicha`, `confianza_global`, `es_ood`, `veto_ontologico: Option<String>`, `engrama_ganador_id`, `es_esquema_consolidado`, `pesos_alfa_efectivos: Vec<(u8, f32)>`, `modalidades_ausentes: Vec<u8>` y `distancias_por_faceta: Vec<(u8, f32)>`.

### 3.2 Consolidación Nocturna / Incremental (`engrama_core/src/consolidacion.rs`)
Método `motor.consolidar_memoria(umbral_similitud: f32, min_soporte: usize) -> ResumenConsolidacion`:
1. **Agrupamiento intra-clase:** Dentro de cada celda del `IndiceIVF`, agrupar engramas episódicos de la misma `clase_id` cuya **distancia de Mahalanobis mutua simetrizada** sea $< \text{umbral\_similitud}$:
   $$d_{\text{mutua}}(A, B) = \frac{1}{2}\Big(d_A(\mu_B) + d_B(\mu_A)\Big)$$
   (solo se consolidan grupos con tamaño $\ge \text{min\_soporte}$).
2. **Fusión sin datos crudos (Welford paralelo exacto):** Para cada faceta modal compartida, combinar momentos usando $n_A = \text{n\_muestras}_A$, $n_B = \text{n\_muestras}_B$:
   $$\mu_{AB} = \frac{n_A \mu_A + n_B \mu_B}{n_A + n_B}, \quad \Sigma_{AB} = \frac{n_A \Sigma_A + n_B \Sigma_B}{n_A + n_B} + \frac{n_A n_B}{(n_A + n_B)^2}(\mu_A - \mu_B)(\mu_A - \mu_B)^T$$
   (en modo `Diagonal`, se actualiza únicamente el vector de varianzas elemento a elemento en $O(D)$).
3. **Recálculo de Precisión y Poda IVF:** Recalcular `inv_varianza` o factorización Cholesky de $(\Sigma_{AB} + \lambda I)^{-1}$, reemplazar los $k$ prototipos episódicos redundantes por `1` **Esquema Semántico Consolidado** (`es_esquema_consolidado = true`, `n_muestras = sum(n_i)`), y actualizar los radios de poda del `IndiceIVF`.

### 3.3 Formato Binario `.eng` v3 (`engrama_core/src/serializacion_v3.rs`)
* **Header (32 bytes, little-endian):**
  * Bytes `0..4`: Magic `b"ENGR"` (consistente con `persistencia.rs` v1/v2).
  * Bytes `4..6`: Versión `3u16`.
  * Bytes `6..8`: Flags `u16` (bit 0: multifaceta, bit 1: IVF indexado, bit 2: invariantes activas, bit 3: esquema consolidado presente).
  * Bytes `8..16`: Conteo de engramas `u64`.
  * Bytes `16..20`: Checksum `CRC32` (IEEE 802.3, implementado en `std` puro sin crates externos) calculado sobre todo el payload posterior al header.
  * Bytes `20..32`: Reservado (`[0u8; 12]`).
* **Retrocompatibilidad garantizada:** Al leer un archivo `.eng`, inspeccionar `magic` (`b"ENGR"`) y `version`:
  * Si `version == 1 || version == 2`: delegar automáticamente al deserializador existente en `persistencia.rs` y promover en memoria cada prototipo a `EngramaMultifaceta` con 1 faceta modal (`modalidad_id = 0`, casteo `f64 → f32`).
  * Si `version == 3`: validar `CRC32` antes de deserializar; si no coincide, devolver `EngramaError::CorrupcionDatos`.

---

## 4. Especificación Técnica 3: Puente FFI *Zero-Copy* y Conector LLM

* **Interfaz C-ABI (`engrama_ffi/src/c_api.rs`):**
  * Vectores pasados como punteros `*const f32` desde `numpy.ndarray` contiguos (`np.ascontiguousarray(..., dtype=np.float32)`) sin copias de memoria ni serialización JSON en la ruta caliente.
  * Ciclo de vida explícito: `engrama_mf_crear`, `engrama_mf_aprender`, `engrama_mf_inferir`, `engrama_mf_consolidar`, `engrama_mf_guardar_v3`, `engrama_mf_cargar`, `engrama_mf_explicar` (retorna `*mut c_char`), `engrama_mf_liberar_str` y `engrama_mf_destruir`.
* **Clase `MemoriaContinuaLLM` (`python/engrama/llm_bridge.py`):**
  * Recibe embeddings congelados `f32` de cualquier modelo local o remoto (ej. `BGE-small`, `CLIP`, `Nomic`) usando `PrecisionModal::Diagonal` para garantizar latencia sub-milisegundo.
  * Expone `.aprender_hecho(embedding, etiqueta, metadatos)` en $< 1\text{ ms}$ (los `metadatos` Python se almacenan en un índice local en Python por `engrama_id: u64`, manteniendo la FFI 100% numérica).
  * Expone `.verificar_y_recuperar(embedding)` que devuelve `(decision, confianza, es_ood, metadatos, traza_explicacion)`, bloqueando alucinaciones o acciones fuera de dominio antes de ejecutar herramientas o responder al usuario.

---

## 5. Criterios de Aceptación y Benchmarks Obligatorios

Para dar por completada la iteración en Antigravity, se deben ejecutar y validar los 4 criterios siguientes:

| ID | Prueba / Benchmark | Protocolo y Métrica de Éxito Obligatoria |
| :--- | :--- | :--- |
| **CA-1** | `cargo test --workspace` | `100%` de tests unitarios y de integración pasando (incluyendo momentos de Welford, carga retrocompatible de `.eng` v2 real `b"ENGR"` $\to$ v3 y rechazo por corrupción de `CRC32`). |
| **CA-2** | `benchmarks/cortex/bench_cifar10_v2.py` | Sobre `CIFAR-10` (`benchmarks/publicos/data/cifar10_*`), reportar estándar y Flip TTA: precisión test $\ge \mathbf{80.0\%}$ (superando el `74.87%` de `v0.1.0`), RAM pico $< 5.0\text{ GB}$, tiempo entrenamiento CPU $< 45\text{ s}$, `0` GPU. |
| **CA-3** | `benchmarks/core/bench_consolidacion_cil.py` | En `Split-CIFAR100` (20 tareas de 5 clases, `0` *replay*, sobre extractor congelado tras T0 o embeddings congelados), `.consolidar_memoria()` reduce $\ge \mathbf{60\%}$ el número de prototipos con pérdida de precisión $< \mathbf{1.0\%}$. |
| **CA-4** | `benchmarks/core/bench_multimodal_drop.py` | Dataset de 2 modalidades (ej. vista visual + vista tabular/espectral); ante anulación completa (`zeros`) de 1 de 2 modalidades en test, `EngramaMultifaceta` mantiene precisión $\ge \mathbf{90\%}$ respecto al desempeño multimodal completo, con latencia p50 $< 100\text{ }\mu\text{s}$/muestra. |

---

## 6. Secuencia de Ejecución para Agentes en Antigravity

Ejecutar las tareas en estricto orden secuencial validando `cargo test --workspace` tras cada bloque:

1. **Bloque A (Core v0.7.0):** Implementar `engrama_multifaceta.rs` (`PrecisionModal` adaptativa + atención $\alpha_m(c)$ + `.explicar()`), `consolidacion.rs` (Welford paralelo + poda IVF) y `serializacion_v3.rs` (`b"ENGR"` v3 + `CRC32` + fallback v1/v2) en `crates/engrama_core/`. Validar con tests unitarios de Welford, caída modal y corrupción de checksum.
2. **Bloque B (Cortex v0.2.0):** Implementar `capa_v2.rs` (`k-WTA` disperso real + `K-Means` esférico + pooling híbrido en `pooling.rs`) y `enrutamiento.rs` en `crates/engrama_cortex/`. Ejecutar ablación en `CIFAR-10` (`benchmarks/cortex/bench_cifar10_v2.py`).
3. **Bloque C (FFI & Python Bridge):** Crear `crates/engrama_ffi/src/c_api.rs`, añadir al `Cargo.toml` raíz, e implementar `python/engrama/{core,cortex,llm_bridge}.py`. Ejecutar `tests/test_v07_v02.py` y los benchmarks **CA-2**, **CA-3** y **CA-4**.
