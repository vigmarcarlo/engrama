# Especificaciones del Proyecto: Arquitectura Engramática (PoC)

**Objetivo:** Diseñar, implementar y validar una unidad computacional relacional (**Módulo Engramático**) inspirada en la neurobiología cognitiva y la analogía del Cubo de Rubik, comparando su desempeño, capacidad de generalización y eficiencia frente al **Perceptrón tradicional / MLP** en problemas fundamentales de la inteligencia artificial.

---

## 1. Marco Conceptual y Fundamentos Arquitectónicos

El proyecto parte de la premisa de que la unidad mínima portadora de significado no es el nodo escalar ($y = \sigma(\sum w_i x_i + b)$), sino una **microestructura relacional (Engrama)** capaz de almacenar múltiples facetas intrínsecas y reconfigurar su interpretación según el contexto sin destruir su identidad.

### Principios de Diseño (Analogía del Cubo de Rubik)
1. **Identidad Invariante y Facetas (*Colors*):** Cada módulo posee atributos o estados internos fijos que definen su naturaleza.
2. **Rotación Contextual (*Orientation*):** El contexto externo no reescribe los pesos del módulo; selecciona y expone qué "cara" o faceta del engrama participa en el cómputo actual.
3. **Evaluación Relacional Interna (*Symmetry vs. Dissonance*):** Antes de emitir una señal al exterior, el módulo evalúa la coherencia o contraste entre sus facetas activadas.
4. **Plasticidad Hebbiana Local (*One-Shot Binding*):** El aprendizaje fortalece o crea vínculos específicos entre estados relacionales y resultados sin alterar el resto de la red (evitando el *olvido catastrófico*).
5. **Invariantes Ontológicas (*Structural Constraints*):** Reglas internas de integridad que vetan combinaciones imposibles o contradictorias de forma nativa.

---

## 2. Especificaciones de los Modelos a Comparar

Para garantizar rigor científico en los benchmarks, ambos modelos operarán bajo las mismas entradas y métricas de evaluación.

### Modelo A: Baseline (Perceptrón / MLP Estándar)
* **Arquitectura:** Red neuronal densa con capas ocultas y funciones de activación no lineales (ReLU / Sigmoide).
* **Mecanismo de aprendizaje:** Retropropagación (*Backpropagation*) y descenso de gradiente estocástico/Adam sobre múltiples épocas.
* **Representación:** Tensores planos y pesos superpuestos en matrices densas.

### Modelo B: Propuesta Experimental (Módulo Engramático)
* **Estructura de datos del Módulo:**
  * `id`: Identificador único del engrama.
  * `facetas`: Diccionario o vector de estados sensoriales/lógicos activos.
  * `operador_relacional`: Función intrínseca que mide contraste, simetría o grado de activación conjunta entre facetas.
  * `memoria_hebbiana`: Tabla asociativa dispersa (`estado_relacional` $\rightarrow$ `respuesta` / `peso_sinaptico`).
  * `invariantes`: Lista de predicados de validación estructural.
* **Operación de Inferencia:**
  1. Recepción de estímulos en las facetas correspondientes.
  2. Verificación de invariantes estructurales.
  3. Cálculo del estado relacional interno (ej. equilibrio vs. disonancia).
  4. Activación dispersa (*Sparse Activation*) hacia los módulos conectados.

---

## 3. Batería de Pruebas de Concepto (Hoja de Ruta Incremental)

El desarrollo se dividirá en **4 hitos progresivos**, superando primero los problemas históricos de Minsky & Papert antes de escalar a redes semánticas.

### Hito 1: Separabilidad No Lineal (`XOR` y `XNOR`)
* **Descripción:** Evaluar la capacidad de resolver funciones lógicas linealmente inseparables.
* **Criterio de éxito:** El Módulo Engramático debe resolver `XOR` y `XNOR` utilizando **1 sola unidad** (sin capas ocultas) y aprendiendo en **1 sola pasada (*1 época*)**, frente a las múltiples capas y decenas de épocas requeridas por el MLP.

### Hito 2: Composición y Generalización Estructural (`Parity-N`)
* **Descripción:** Entrenar ambos modelos únicamente con entradas de 2 bits (`XOR`) y evaluar su desempeño en cadenas de 4, 8 y 16 bits sin reentrenamiento (*Zero-Shot Generalization*).
* **Criterio de éxito:** Demostrar que el Módulo Engramático mantiene un **100% de precisión** al escalar la dimensionalidad de entrada gracias a su invariante relacional, mientras que el MLP tradicional falla por rigidez dimensional o sobreajuste.

### Hito 3: Razonamiento Topológico (Problema de Conectividad)
* **Descripción:** Determinar si dos nodos $A$ y $B$ están conectados dentro de una matriz o grafo discreto de tamaño variable.
* **Criterio de éxito:** Resolver la conectividad mediante **propagación de activación (*spreading activation*)** entre módulos engramáticos enlazados, superando la pérdida de estructura espacial que sufren los perceptrones al aplanar matrices.

### Hito 4: Polisemia Contextual y Aprendizaje Continuo ("El Efecto Rubik")
* **Descripción:** Presentar una misma entidad con múltiples facetas en diferentes contextos (ej. *Agua* en contexto *Sed* vs. *Incendio Eléctrico*) e introducir reglas nuevas de forma incremental.
* **Criterio de éxito:**
  * **0% de olvido catastrófico** en reglas previas tras aprender nuevos hechos.
  * **Bloqueo inmediato** de acciones peligrosas mediante invariantes ontológicas sin requerir miles de ejemplos negativos.

---

## 4. Métricas de Evaluación (Benchmarking)

Cada experimento registrará automáticamente las siguientes métricas comparativas:

| Métrica | Definición | Objetivo del Módulo Engramático |
| :--- | :--- | :--- |
| **Eficiencia de Muestra (*Sample Efficiency*)** | Número de ejemplos y épocas necesarios para alcanzar 100% de precisión. | Convergencia en **1 época** (*One-Shot*). |
| **Operaciones Activas (*Sparsity / FLOPs*)** | Porcentaje de unidades/parámetros calculados por cada inferencia. | Activación dispersa ($< 20\%$ de la red). |
| **Generalización *Zero-Shot*** | Precisión al aumentar la complejidad estructural sin reentrenar. | Mantener **100%** en escalado de paridad/topología. |
| **Tasa de Olvido Catastrófico** | Degradación de precisión en tareas antiguas tras aprender una tarea nueva. | **0.0%** de degradación. |
| **Trazabilidad** | Capacidad de extraer la regla exacta que produjo la decisión. | **100% auditable** (ruta directa sin aproximaciones). |

---

## 5. Lineamientos para la Configuración en Antigravity

Para estructurar el workspace en **Antigravity** de forma limpia, modular y lista para iterar con agentes de desarrollo, sigue esta organización de proyecto:

### Estructura de Directorios Recomendada
```text
engram-poc/
├── docs/
│   ├── arquitectura_conocimiento_biologico.md   # Fundamentos teóricos
│   └── especificaciones_modulo_engramatico.md   # Este documento de diseño
├── src/
│   ├── core/
│   │   ├── engrama.py          # Clase base del Módulo Engramático (facetas, rotación, Hebb)
│   │   ├── red_engramatica.py  # Orquestador de grafos y propagación de activación
│   │   └── invariantes.py      # Motor de restricciones ontológicas
│   ├── baselines/
│   │   └── mlp_numpy.py        # Implementación limpia de Perceptrón / MLP desde cero
│   └── utils/
│       └── metricas.py         # Medición de épocas, FLOPs simulados y olvido catastrófico
├── experiments/
│   ├── exp01_xor.py            # Benchmark Hito 1
│   ├── exp02_parity_n.py       # Benchmark Hito 2
│   ├── exp03_conectividad.py   # Benchmark Hito 3
│   └── exp04_rubik_contexto.py # Benchmark Hito 4
├── tests/
│   └── test_engrama.py         # Pruebas unitarias de facetas e invariantes
├── requirements.txt            # numpy, networkx, pytest, matplotlib
└── README.md
```

### Reglas de Implementación (Coding Guidelines)
1. **Cero Cajas Negras en el Core:** Todo módulo en `src/core/` debe implementar un método `.explicar()` que devuelva en lenguaje estructurado qué facetas se activaron, qué estado relacional se detectó y qué regla/vínculo disparó la salida.
2. **Desacoplamiento Estricto:** Mantener `engrama.py` libre de dependencias pesadas de *Deep Learning* (usar únicamente Python estándar y `numpy` para operaciones vectoriales) para medir su eficiencia computacional pura.
3. **Reproducibilidad:** Fijar semillas aleatorias (`np.random.seed(42)`) en todos los archivos de `experiments/` para que las comparaciones contra el `MLP` sean deterministas y auditables.
4. **Prompts / Directivas para Agentes en Antigravity:** Al delegar tareas de código dentro del IDE, instruir explícitamente: *"Implementa cada hito siguiendo la arquitectura relacional de `src/core/engrama.py`, prohibiendo el uso de retropropagación global dentro del Módulo Engramático y asegurando que cada experimento genere una tabla comparativa contra `src/baselines/mlp_numpy.py`"*.