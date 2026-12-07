# Arquitectura Engramática (`engrama_core` + `engrama_cortex`)

Workspace oficial de la **Arquitectura Engramática** en **Rust `std` puro (`0` dependencias externas, `0` GPU / `0` VRAM)** con bindings Python zero-copy (`ctypes` + NumPy).

## Estructura del Repositorio

```text
Engrama/
├── Cargo.toml                  # Workspace Rust unificado
├── crates/                     # Motor activo (Rust std puro)
│   ├── engrama_core/           # Núcleo general (v0.6.0 -> v0.7.0)
│   └── engrama_cortex/         # Motor visual multicapa (v0.1.0 -> v0.2.0)
├── python/                     # SDK Python unificado (engrama)
├── benchmarks/                 # Evaluación reproducible (core, cortex, publicos, salud)
├── tests/                      # Suite de integración Python + Rust
├── apps/                       # Demos y aplicaciones externas
├── docs/                       # Especificaciones (specs/), reportes (reportes/), artículos (paper/)
└── archive/                    # Historial de prototipos v1..v5 y vision_poc (fuera de git)
```

## Crates del Workspace

* **`crates/engrama_core/` (`v0.6.0` — El Hipocampo computacional):** Unidad computacional relacional auditable para **aprendizaje continuo sin *replay***, detección ***Zero-Day* / OOD**, invariantes ontológicas deterministas, `IndiceIVF` online con poda exacta por desigualdad triangular, `ProyectorMahalanobis`, modo ***Residual Engrama*** con compuerta OOD suave y persistencia binaria `.eng` v2.
  * `Split-MNIST` (`0` *replay*): **`96.06%`** (`2.68%` olvido; `95.88%` en `445.8 ms` con `IVF`).
  * `Split-Fashion-MNIST` sobre *embeddings* congelados 64D (`0` *replay*): **`84.40%`** (`+12.4 pts` sobre `NCM`, `+29.9 pts` sobre `MLP + 2k replay`) + **`100.00%`** rechazo `MNIST` OOD.
  * `AI4I 2020`: **`79.26%` F1** (superando a `HistGradientBoosting`, `RandomForest` y `MLP`) + **`100%`** *Zero-Day* a **`9.89 µs`/lectura**.
  * `ECG5000`: **`99.19%`** selectiva a **`43.39 µs`/latido** en 1 hilo; `UCI Heart Disease`: **`82.7% ± 2.5%`** en `0.47 ms`.
  * Reporte completo: [crates/engrama_core/docs/reporte_resultados_v6.md](crates/engrama_core/docs/reporte_resultados_v6.md).
* **`crates/engrama_cortex/` (`v0.1.0` — La Neocorteza visual sin *backprop*):** Motor visual multicapa sobre `engrama_core` operando directamente en píxeles crudos (`CapaV1` compartida + LCN/ZCA + polaridad dual + poda de fondo + `SPM` + `GLVQ` + `CabezaResidual`).
  * `MNIST` trasladado $\pm 3$ px (`0` *augmentation*): **`94.26%`** centrado · **`79.12%`** trasladado (`+31.94 pts` vs. plano).
  * `Fashion-MNIST` (`60k/10k`) + `Split-Fashion-MNIST` CIL (`0` *replay*, píxeles crudos): **`84.41%`** estático · **`79.30%`** CIL final (`26.09 s` CPU).
  * `CIFAR-10` RGB completo (`50k×2 / 10k`, `0` GPU, `0` *backprop*): **`73.87%`** estándar · **`74.87%`** Flip TTA (`3.61 GB` RAM).
  * Reporte completo: [docs/reportes/reporte_engrama_cortex_carril_b.md](docs/reportes/reporte_engrama_cortex_carril_b.md).

## Artículos Científicos (`docs/paper/`)
* **Artículo 1 (`engrama_core` v6):** [docs/paper/engrama_v6_articulo.pdf](docs/paper/engrama_v6_articulo.pdf) · [LaTeX](docs/paper/engrama_v6_articulo.tex) · [Markdown](docs/paper/engrama_v6_articulo.md)
* **Artículo 2 (`engrama_cortex`):** [docs/paper/engrama_cortex_articulo.pdf](docs/paper/engrama_cortex_articulo.pdf) · [LaTeX](docs/paper/engrama_cortex_articulo.tex) · [Markdown](docs/paper/engrama_cortex_articulo.md)

## Inicio Rápido
```bash
# 1. Ejecutar toda la suite de pruebas (0 dependencias externas)
cargo test --workspace

# 2. Compilar librería nativa compartida (cdylib) para bindings Python
cargo build --release -p engrama_core --lib

# 3. Verificar bindings Python zero-copy
python3 crates/engrama_core/python/test_engrama_py.py
```

## Licencia
Distribuido bajo licencia **Apache-2.0** — ver [LICENSE](LICENSE).
