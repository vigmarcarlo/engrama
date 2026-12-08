# Referencia Técnica de API — Arquitectura Engramática (`v0.7.1` / `v0.2.1`)

## 1. Frontera de Precisión Numérica (`f64` vs `f32`)

| Componente | Precisión Nativa | Justificación |
| :--- | :---: | :--- |
| `engrama_core::Engrama` (núcleo histórico v0.6) | `f64` | Paridad exacta con pruebas v1–v6 y estabilidad en tablas pequeñas. |
| `engrama_core::MotorMultifaceta` (`v0.7.0–v0.7.1`) | `f32` (momentos Welford en `f64`) | Alineación directa *zero-copy* con NumPy/embeddings LLM y mitad de RAM. |
| `engrama_cortex` (`v0.2.1`, `CapaV1`, `CapaV2Dispersa`, `EnrutamientoGeometrico`) | `f32` (acumulación CG-Ridge en `f64`) | Rendimiento AVX2/FMA en CPU sin cancelación numérica en Gradiente Conjugado. |
| `engrama_ffi` (C-ABI `cdylib`) | `*const f32` contiguo | Transferencia *zero-copy* desde `np.ascontiguousarray(..., dtype=np.float32)`. |

Al cargar un archivo `.eng` v1 o v2 (`f64`) desde `MotorMultifaceta::cargar_archivo`, cada prototipo se promueve automáticamente a `EngramaMultifaceta` en `f32` con `modalidad_id = 0`.

---

## 2. Formato Binario `.eng` v3 (`CRC32` + Retrocompatibilidad)

Definido en [crates/engrama_core/src/serializacion_v3.rs](file:///home/vigmarcarlo/Proyectos/Engrama/crates/engrama_core/src/serializacion_v3.rs) en Rust `std` puro (`0` dependencias externas).

### Cabecera Fija (32 bytes, little-endian)

| Offset | Tamaño | Tipo | Descripción |
| :---: | :---: | :---: | :--- |
| `0..4` | 4 B | `[u8; 4]` | Magic bytes `b"ENGR"` (compartido con `.eng` v1/v2). |
| `4..6` | 2 B | `u16` | Versión del formato (`1`, `2` o `3`). |
| `6..8` | 2 B | `u16` | Bitmask de flags (`0x01`: multifaceta, `0x02`: IVF, `0x04`: invariantes, `0x08`: esquemas consolidados, `0x10`: `bancos_precision`). |
| `8..16` | 8 B | `u64` | Número total de engramas en el payload. |
| `16..20` | 4 B | `u32` | Checksum `CRC32` IEEE 802.3 (`0xEDB88320`) calculado sobre todo el payload posterior al byte 32. |
| `20..32` | 12 B | `[u8; 12]` | Reservado (`0x00`). |

* **Retrocompatibilidad:** si `version == 1 || version == 2`, el cargador delega automáticamente en `Engrama::cargar_archivo` y promueve los prototipos en memoria a `MotorMultifaceta`.
* **Integridad:** cualquier alteración de 1 bit en el payload v3 dispara `EngramaError::CorrupcionDatos` antes de deserializar.

---

## 3. API Core (`engrama_core v0.7.1` y `python/engrama/core.py`)

### `MotorMultifaceta`
* `MotorMultifaceta(lambda_reg=0.25, umbral_cholesky=128, eps_sensor=1e-6, umbral_ood=0.15, radio_fusion_online=0.0, usar_ivf=True, ivf_n_probe=8, ivf_max_celdas=64)`
  * `PrecisionModal` se selecciona automáticamente por dimensionalidad: `CholeskyCompleta` empaquetada para $D \le \text{umbral\_cholesky}$ y `Diagonal` para $D > \text{umbral\_cholesky}$.
* `registrar_banco_precision(dim: int, lambda_reg: float = 0.25, es_cholesky: bool = True) -> int`: registra un banco compartido (`PrecisionModal::Compartida`) y retorna `banco_id`.
* `aprender(clase_id: int, modalidades: dict[int, ndarray] | list[(int, ndarray)], pesos=None) -> int`: inserta un engrama multimodal y retorna `engrama_id`.
* `aprender_con_banco(clase_id: int, modalidades, bancos: list[int], escalas=None) -> int`: inserta un engrama referenciando bancos compartidos (`0 B` de matriz Cholesky duplicada por engrama).
* `conectar_grafo(origen_id: int, destino_id: int, tipo_relacion: int = 1, fuerza: float = 1.0)`: crea/refuerza una arista hebbiana en `vecinos_grafo`.
* `agregar_invariante_umbral(nombre: str, feature_idx: int, max_val: float)`: registra una regla ontológica en cortocircuito (`x{feature_idx} <= max_val`) evaluada **antes** de puntuar.
* `inferir(modalidades) -> ResultadoInferenciaMF`: inferencia base con detección automática de sensores caídos (`zeros`/NaN) y renormalización $\alpha_m(c)$ en $O(M)$.
* `inferir_modulado(modalidades, contexto_id=0, ganancia_modal=None, temperatura_rbf=1.0, priming_clases=None) -> ResultadoInferenciaMF`: aplica `SenalModulatoria`, invariantes en cortocircuito y 1 salto asociativo en `vecinos_grafo` sin mutar centroides ni duplicar trazos.
* `inferir_lote(mod_ids, bloques) -> (clases, confianzas, es_ood)`: inferencia vectorizada *zero-copy*.
* `consolidar_memoria(umbral_similitud=1.5, min_soporte=2) -> ResumenConsolidacion`: consolidación nocturna Welford paralelo sin datos crudos + poda de radios IVF.
* `guardar_v3(ruta)` / `MotorMultifaceta.cargar(ruta)`: persistencia `.eng` v3 (y lectura v1/v2).
* `explicar() -> str`: devuelve la traza causal serializada de `TrazaMultifaceta`.

### Contrato de Trazabilidad (`TrazaMultifaceta`)
Campos registrados en cada llamada a `inferir` / `inferir_modulado`:
* `estado`: `ResonanciaRbf`, `Abstencion` o `VetoOntologico`.
* `clase_predicha`, `confianza_global`, `es_ood`, `engrama_ganador_id`, `es_esquema_consolidado`.
* `contexto_id`: contexto modulatorio activo (`ctx=...`).
* `contribucion_grafo`: aporte asociativo de 1 salto desde `vecinos_grafo` (`grafo=+...`).
* `veto_ontologico`: nombre exacto de la regla violada (`veto="..."`).
* `pesos_alfa_efectivos`: pesos $\alpha_m(c)$ normalizados (`alfa=[m0:...,m1:...]`).
* `modalidades_ausentes`: sensores descartados por caída o valores no finitos (`ausentes=[...]`).

---

## 4. API Visual y Bucle Cortical-Hipocampal (`engrama_cortex v0.2.1` y `python/engrama/cortex.py`)

### Rust (`engrama_cortex`)
* `CapaV1::transformar_modulado(img, cfg_parche, ganancia_top_down, mascara_espacial)`: modulación *top-down* en inferencia sin mutar `utilidades` ni prototipos.
* `CapaV2Dispersa::proyectar_modulado(mapa_sp, ganancia_canales_v1)`: proyección dispersa sobre el CSR `MapaDisperso` modulando solo entradas no nulas ($O(\text{nnz})$).
* `PiramideEspacial::codificar_f32_modulado(mapa, pesos_regiones)`: atención espacial por cuadrante preservando dimensión.
* `EnrutamientoGeometrico::generar_priming_canales(clases_objetivo, piso)`: genera ganancias en `[piso, 1.0]` desde `especificidad`.
* `EngramaCortex::inferir_con_bucle_core(img, motor, router, umbral_refinamiento, piso_priming) -> ResultadoBucleCortical`: 1 pasada *bottom-up* en casos claros; 2da pasada focalizada ante OOD, baja confianza o anomalía estructural.

### Python (`EngramaCortexV2`)
* `EngramaCortexV2(alto=32, ancho=32, canales=3, n_filtros_v1=256, usar_v2=True, k_wta=24, n_centroides_v2=256, dilatacion_v2=1, lambda_ridge=350.0, usar_enrutamiento=True)`
* `entrenar(x_train, y_train, num_clases=10, flip_aug=True, hilos=0) -> int`
* `evaluar(x_test, y_test, flip_tta=True, hilos=0) -> ResultadoCortex`
* `extraer_features(x_imgs, hilos=0) -> ndarray`
* `inferir_bucle(img, motor, umbral_refinamiento=0.65, piso_priming=0.25) -> ResultadoBucle` (expone `.clase_id`, `.confianza`, `.delta_confianza`, `.refinado`, `.hubo_refinamiento`, `.es_ood`).

---

## 5. Puente LLM (`python/engrama/llm_bridge.py`)

### `MemoriaContinuaLLM`
* `MemoriaContinuaLLM(lambda_reg=0.05, umbral_ood=0.45, usar_ivf=True)`
* `aprender_hecho(embedding, etiqueta: str, metadatos: dict | None = None) -> int`: aprendizaje local *one-shot* en `~21–47 µs/hecho` (metadatos indexados en Python por `engrama_id`).
* `verificar_y_recuperar(embedding) -> (decision, confianza, es_ood, metadatos, traza)`
* `verificar_y_recuperar_modulado(embedding, contexto_id=0, priming_etiquetas=None, temperatura_rbf=1.0) -> (decision, confianza, es_ood, metadatos, traza)`
* `consolidar(umbral_similitud=1.5, min_soporte=2) -> ResumenConsolidacion`
* `guardar_v3(ruta)`
