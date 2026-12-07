# Arquitectura Engramática — v6 (`engrama_core` v0.6.0 — Rust `std` + Bindings Python)

Versión consolidada y publicable del **Carril A (`Engrama Core`)** con **`0` dependencias externas** en Rust (`rlib` + `cdylib`):
* Perfiles de `ConfigEngrama` (`simbolico_relacional`, `prototipico_rbf`, `edge_one_class`, `regresion_residual`) y `ResultadoInferencia` en 3 estados con `confianza`.
* **`IndiceIVF` online** con poda exacta por desigualdad triangular (`Euclidiana` y `Coseno`) + `ivf_n_probe` configurable.
* **`ProyectorMahalanobis`** (Cholesky $\Sigma + \lambda I$ + efectos parciales), **`ModeloBaseLineal`** (Ridge), modo ***Residual Engrama*** y **compuerta OOD suave** ($\gamma_{\text{ood}}$).
* **Bindings Python zero-copy** (`engrama_core/python/engrama_v6/`) con `EngramaClassifier` y `EngramaRegressor`.

## Documentación
* Especificación técnica: [../docs/especificacion_carril_a_core_publicable.md](../docs/especificacion_carril_a_core_publicable.md)
* Reporte consolidado de resultados: [docs/reporte_resultados_v6.md](docs/reporte_resultados_v6.md)

## Compilación y Ejecución
```bash
cd engrama_core
cargo test
cargo build --release --lib

# Benchmarks Rust
cargo run --release --example bench_ai4i
cargo run --release --example bench_ecg_arritmias
cargo run --release --example bench_split_mnist

# Suite Python (zero-copy NumPy -> libengrama_core.so)
python3 python/test_engrama_py.py
python3 python/bench_frozen_embeddings.py
```
