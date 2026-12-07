# Tareas Pendientes de Investigación y Estado de Avance (`v1` y `v2`)

Registro maestro de las observaciones técnicas y preguntas abiertas derivadas de [especificaciones_del_proyecto_m_dulo_engram_tico_vs_neurona_escalar.md](especificaciones_del_proyecto_m_dulo_engram_tico_vs_neurona_escalar.md).

---

## Estado del Backlog (`T1`–`T6`)

| ID | Tarea | Estado | Entregable / Verificación |
| :---: | :--- | :---: | :--- |
| **T1** | Formalización matemática unificada del Módulo Engramático | **Completada** | [v1/docs/contrato_matematico_engrama.md](v1/docs/contrato_matematico_engrama.md) y extensión 4D en [v2/docs/contrato_matematico_v2.md](v2/docs/contrato_matematico_v2.md) |
| **T2** | Memoria Hebbiana tolerante al ruido, consolidación y poda | **Completada** | [v2/src/core/engrama.py](v2/src/core/engrama.py) (buffer amortizado $O(1)$, centroides ponderados, `max_trazos`, `podar_memoria`) y [v2/experiments/exp03_escala_y_continuo.py](v2/experiments/exp03_escala_y_continuo.py) |
| **T3** | Hito 5: Prueba de estrés con ruido gaussiano y datos continuos | **Completada** | [v1/experiments/exp05_ruido_continuo.py](v1/experiments/exp05_ruido_continuo.py) y círculos concéntricos 2D en [v2/experiments/exp03_escala_y_continuo.py](v2/experiments/exp03_escala_y_continuo.py) |
| **T4** | Calibración de baselines y comparativa avanzada | **Completada** | `RNNNumpy`, `GNNNumpy` y `MLP + Replay` en [v2/experiments/exp04_baselines_avanzados.py](v2/experiments/exp04_baselines_avanzados.py) |
| **T5** | Auditoría de eficiencia computacional real (latencia y ops) | **Completada** | [v1/src/utils/metricas.py](v1/src/utils/metricas.py), [v2/src/utils/metricas.py](v2/src/utils/metricas.py) y benchmark hasta ~10k trazos |
| **T6** | Mapeo formal con el estado del arte neuro-simbólico | **Completada** | [v2/docs/arquitectura_conocimiento_biologico.md](v2/docs/arquitectura_conocimiento_biologico.md) |

---

## Reportes de Resultados
* **Iteración v1.1 (congelada):** [v1/docs/comparativa_engrama_vs_mlp_v1_1.md](v1/docs/comparativa_engrama_vs_mlp_v1_1.md)
* **Iteración v2 (activa):** [v2/docs/reporte_resultados_v2.md](v2/docs/reporte_resultados_v2.md)

## Fronteras Abiertas para una Futura `v3`
1. **Descubrimiento de orientaciones en relaciones no marginales:** extender `aprender_orientacion` para detectar pares de facetas cuya relevancia solo emerge en interacción (ej. `XOR` oculto entre distractores, donde $\eta_k^2 = 0$).
2. **Composición jerárquica heterogénea:** encadenar múltiples engramas con distintas especializaciones semánticas/lógicas en una red persistente.
3. **Acoplamiento híbrido (Percepción + Engrama):** conectar el Módulo Engramático como capa de memoria episódica, razonamiento y seguridad sobre *embeddings* de modelos perceptivos reales.
