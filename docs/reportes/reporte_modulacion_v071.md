# Reporte Empírico — Capa Modulatoria `v0.7.1` (5 Hooks Modulatorios)

**Fecha:** 2026-12-08  
**Tag base:** `v0.7.1-modulacion`  
**Entorno:** CPU pura (12 hilos, Linux x86_64), **`0` GPU / `0` VRAM**, **`0` *backpropagation* global**, Rust `std` puro (`0` dependencias externas).  
**Script reproducible:** [benchmarks/core/bench_modulacion_v071.py](file:///home/vigmarcarlo/Proyectos/Engrama/benchmarks/core/bench_modulacion_v071.py)

---

## 1. Escenario Industrial (`AI4I 2020`): Polisemia Contextual, Grafo, Vetos y Banco Compartido (`Hooks 1 y 2`)

* **Protocolo:** Los 6 sensores reales de `AI4I 2020` se separan en 2 modalidades (`M0`: térmica/operación 3D; `M1`: mecánica/desgaste 3D). Se entrenan `1,737` engramas con `PrecisionModal::Compartida` (Cholesky 3D en 2 bancos compartidos) y enlaces asociativos en `vecinos_grafo`, se persiste **un único archivo `.eng` v3 (`198.9 KB`)** con `CRC32` y se recarga desde disco con la regla física `sobrecarga_termica_ai4i` (`x0 <= 2.2σ`) activa en cortocircuito.
* **Huella de precisión:** **`166,752 B → 96 B` (`99.9%` de ahorro de memoria Cholesky)** gracias a `PrecisionModal::Compartida`.

| Perfil `SenalModulatoria` (`1,000` muestras test) | Acc | Recall Fallo | Vetos Cortocircuito | `vecinos_grafo > 0` | Latencia | $\Delta$ Memoria |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Modo Estándar** (`ctx=10`) | `69.20%` | `12.50%` | `95 / 1000` | `4` | `297.2 µs` | **`0 B`** |
| **2. Alta Sensibilidad** (`ctx=20`, `priming={1: 0.06}`) | `14.60%` | **`82.50%` (`+70.0 pts`)** | `95 / 1000` | `0` | `304.3 µs` | **`0 B`** |
| **3. Degradación Sensorial** (`ctx=30`, `M1=0.0`) | **`82.80%`** | `15.00%` | `95 / 1000` | `0` | `269.9 µs` | **`0 B`** |

**Hallazgos clave:**
* Un único modelo `.eng` v3 permite alternar políticas de operación (estándar, alta sensibilidad ante fallos críticos o exclusión de un sensor degradado) con **`0 B` de memoria adicional** y trazabilidad exacta de vetos (`veto="sobrecarga_termica_ai4i"`) y saltos de grafo en `.explicar()`.

---

## 2. Escenario Visual Rápido (`Fashion-MNIST`, `10k` train / `2k` test): Bucle `Cortex <-> Core` (`Hooks 3, 4 y 5`)

* **Protocolo:** `EngramaCortexV2` (`28×28×1`, `32` filtros V1 + `32` centroides V2 dispersos + `EnrutamientoGeometrico`) acoplado a `MotorMultifaceta` consolidado (`3,000 → 618` prototipos en **`3.11 s`** CPU). Evaluación de **1-Pasada (*bottom-up*)** frente a **Bucle Condicional (`inferir_bucle`, `umbral_refinamiento = 0.72`)** sobre `500` imágenes de test por condición:

| Condición de Degradación | 1-Pasada | Bucle Condicional | Delta | `% Refinado` (2da pasada) | Latencia `p50` | Latencia `p95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Limpio** | `80.20%` | `80.20%` | `+0.00 pts` | **`3.8%`** | `636 µs` | `838 µs` |
| **Bajo Contraste (`0.35×`)** | `78.80%` | `78.80%` | `+0.00 pts` | **`5.0%`** | `629 µs` | `936 µs` |
| **Ruido Gaussiano ($\sigma = 0.20$)** | `48.60%` | `48.60%` | `+0.00 pts` | **`22.0%`** | `683 µs` | `998 µs` |
| **Oclusión `8×8` central** | `46.80%` | **`47.20%`** | **`+0.40 pts`** | **`38.6%`** | `697 µs` | `1,033 µs` |

**Hallazgos clave:**
* **Disparo selectivo verificado:** en imágenes limpias solo el `3.8%` activa la segunda pasada (evitando cómputo innecesario), mientras que bajo ruido (`22.0%`) y oclusión (`38.6%`) el sistema detecta automáticamente la pérdida de confianza y ejecuta la pasada focalizada con ganancia positiva en oclusión (`+0.40 pts`) manteniendo `p50 < 700 µs`.
* **Observación científica honesta:** para lograr ganancias mayores (`+3–5 pts`) bajo ruido/oclusión en la segunda pasada, el siguiente paso natural es propagar el `priming` de canales también como `ganancia_canal` sobre la distancia en `MotorMultifaceta` (evitando desalineación de escala entre el descriptor modulado y el prototipo entrenado en limpio).

---

## 3. Escenario `MemoriaContinuaLLM` (`fashion_conv_ae64_embeddings` + `MNIST OOD` real)

* **Protocolo:** Inserción incremental de `500` hechos sobre embeddings congelados 64D (`Fashion-MNIST`), consolidación Welford (`500 → 460`), evaluación sobre `1,000` muestras *In-Domain* vs `1,000` muestras **OOD reales (`MNIST`)** y prueba de aislamiento multi-contexto sobre un vector frontera (`prenda_0` vs `prenda_6`).

| Métrica | Resultado Medido |
| :--- | :--- |
| **Latencia de inserción incremental** | **`21.2 µs / hecho`** (`47×` por debajo de `< 1 ms`) |
| **Precisión In-Domain (selectiva)** | **`83.75%`** (cobertura `52.3%`) |
| **Rechazo OOD real (`MNIST`)** | **`100.00%`** (`1,000 / 1,000` bloqueados) |
| **Aislamiento Multi-Contexto (`Δhechos = 0`)** | `ctx=101 → prenda_0 (conf=0.665)` · `ctx=202 → prenda_6 (conf=0.528)` |
| **Traza OOD verificada (`.explicar()`)** | `estado=Abstencion clase=Some(5) confianza=0.0029 ood=true ganador=Some(300) consolidado=false alfa=[m2:1.000]` |
| **Traza Multi-Contexto verificada** | `estado=ResonanciaRbf clase=Some(0) confianza=0.6651 ood=false ganador=Some(504) consolidado=true ctx=101 alfa=[m2:1.000]` |

