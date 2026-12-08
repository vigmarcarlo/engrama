# Metadatos de Envío a arXiv y Zenodo (`v0.8.1-arxiv-ready`)

Este documento centraliza los metadatos listos para copiar y pegar en **arXiv** y **Zenodo** para los dos manuscritos del proyecto **Engrama** (sincronizados con la etiqueta de código `v0.8.0-rust-blas`).

---

## Paper 1 — Engrama Core (`engrama_core v0.8.0`)

* **Paquete arXiv:** `dist/arxiv/engrama_core_v080_arxiv.tar.gz`
* **PDF compilado (EN):** `docs/paper/engrama_core_en.pdf`
* **PDF compilado (ES):** `docs/paper/engrama_core_es.pdf`
* **Categoría primaria arXiv:** `cs.AI` (Artificial Intelligence)
* **Categoría secundaria arXiv:** `cs.LG` (Machine Learning)
* **Autor:** Vigmar José Carlo Morales (`vigmarcarlo@gmail.com`)
* **Licencia recomendada arXiv:** arXiv.org perpetual, non-exclusive license (o CC BY 4.0)
* **Comentarios arXiv:** `5 pages, 4 tables. Pure-Rust implementation (engrama_core v0.8.0, 0 GPU). Code and reproducible benchmarks archived at Zenodo DOI: 10.5281/zenodo.24980564.`

### Título definitivo
```text
Engrama Core: A Modulated Relational Memory Architecture for Replay-Free Continual Learning, Multimodal Robustness, and Deterministic OOD Detection
```

### Abstract para arXiv (`1,696` caracteres — cumple `< 1,920`)
```text
Deep neural networks trained via global backpropagation excel at raw sensory perception, yet face persistent structural limitations in Class-Incremental Learning, edge deployment, deterministic safety enforcement, and Out-of-Distribution (OOD) detection. We present Engrama Core, a modulated relational memory architecture in pure Rust (faer 0.20 + rayon, zero system C/Fortran dependencies, 0 GPU) with a zero-copy C-ABI for Python/NumPy. It integrates five mechanisms: (1) decoupled multimodal facets (EngramaMultifaceta) with O(M) dynamic attention resilient to complete sensor dropout; (2) shared precision banks (PrecisionModal::Compartida) and regularized Mahalanobis projection (Sigma + lambda*I); (3) data-free parallel Welford consolidation and online IndiceIVF indexing; (4) contextual modulation (SenalModulatoria), 1-hop associative graph propagation, and short-circuit ontological vetoes; and (5) causal traceability (.explicar()) with CRC32-verified .eng v3 persistence. Evaluated on CPU, Engrama Core achieves 96.06% on Split-MNIST (0 replay, 2.68% forgetting), 84.40% on Split-Fashion-MNIST over frozen 64D embeddings (+12.4 pts over NCM, +29.9 pts over MLP + 2,000 replay) with 100.00% MNIST OOD rejection, 79.26% F1 and 100.0% Zero-Day detection on AI4I 2020 (9.89 us/sample), and 99.19% selective accuracy on ECG5000 (43.39 us/beat). Across 20-task consolidation (100 classes, 0 replay), Welford merging compresses 78.96% of prototypes in 4 ms (99.75% -> 100.00%); under zero-dropout it retains 95.45%-98.22% at 21.57 us/sample saving 99.5%-99.9% Cholesky memory; and MemoriaContinuaLLM inserts facts in 21.1 us with 100.00% OOD rejection and 0 B contextual switching overhead.
```

### Palabras clave
`Replay-free continual learning, modulated associative memory, OOD detection, Zero-Day detection, Welford consolidation, Mahalanobis metric, pure-Rust edge inference`

### BibTeX
```bibtex
@misc{carlomorales2026engramacore,
  author       = {Carlo Morales, Vigmar Jos{\'e}},
  title        = {Engrama Core: A Modulated Relational Memory Architecture for Replay-Free Continual Learning, Multimodal Robustness, and Deterministic OOD Detection},
  year         = {2026},
  howpublished = {arXiv preprint (Engrama Project v0.8.0)},
  note         = {Software archived at Zenodo DOI: 10.5281/zenodo.24980564}
}
```

---

## Paper 2 — Engrama Cortex (`engrama_cortex v0.3.0`)

* **Paquete arXiv:** `dist/arxiv/engrama_cortex_v030_arxiv.tar.gz`
* **PDF compilado (EN):** `docs/paper/engrama_cortex_en.pdf`
* **PDF compilado (ES):** `docs/paper/engrama_cortex_es.pdf`
* **Categoría primaria arXiv:** `cs.CV` (Computer Vision and Pattern Recognition)
* **Categoría secundaria arXiv:** `cs.NE` (Neural and Evolutionary Computing)
* **Autor:** Vigmar José Carlo Morales (`vigmarcarlo@gmail.com`)
* **Licencia recomendada arXiv:** arXiv.org perpetual, non-exclusive license (o CC BY 4.0)
* **Comentarios arXiv:** `4 pages, 4 tables. Pure-Rust implementation (engrama_cortex v0.3.0, 0 GPU, 0 global backpropagation). Companion to Engrama Core. Code archived at Zenodo DOI: 10.5281/zenodo.24980564.`

### Título definitivo
```text
Engrama Cortex: Backpropagation-Free Visual Perception with Sparse k-WTA Co-Occurrence, Geometric Routing, and Matrix-Free Residual Inference
```

### Abstract para arXiv (`1,754` caracteres — cumple `< 1,920`)
```text
Convolutional neural networks trained via global backpropagation dominate computer vision, yet rely on GPUs, non-local weight transport, and suffer catastrophic forgetting under sequential class learning. As the perceptual counterpart to Engrama Core, we present Engrama Cortex, a multilayer visual architecture in pure Rust (matrixmultiply SGEMM + rayon, 0 GPU, 0 VRAM) operating directly on raw pixels (H x W x C) without global backpropagation. The architecture integrates five local components: (1) patch extraction with local contrast normalization (LCN), native background pruning (skipping up to 49.2% of uniform patches in 0 operations), and batch SGEMM-accelerated ZCA whitening and dual-polarity CapaV1 projection; (2) CapaV2Dispersa with CSR sparse k-WTA lateral inhibition (>96% zeros), spherical K-Means local dictionary learning, and hybrid Max+L2 pooling; (3) geometric part consensus (EnrutamientoGeometrico) for logit modulation and structural OOD detection; (4) a residual classification head (CabezaResidual) combining matrix-free Conjugate Gradient Ridge (CG-Ridge, 0 MB Gram matrix, 121.19 s -> 15.64 s fit) with local residual prototypes; and (5) a 1-hop conditional cortical-hippocampal loop (inferir_con_bucle_core) triggering top-down refinement only under uncertainty or degradation. Evaluated strictly on CPU (12 threads, 0 GPU): on shifted MNIST (+/-3 px) it achieves 94.26% centered and 79.12% shifted (+31.94 pts); on Fashion-MNIST (60k/10k) 84.41% static and 79.30% final (86.41% Avg Inc) on replay-free Split-Fashion-MNIST CIL (26.09 s), with 4.0% refinement rate on clean images (p50 = 484 us) vs 38.8% under 8x8 occlusion (+0.40 pts); and on full RGB CIFAR-10 75.45% standard and 76.36% Flip TTA in 4.57 GB RAM (0 VRAM).
```

### Palabras clave
`Backpropagation-free vision, sparse k-WTA coding, geometric consensus routing, replay-free visual continual learning, matrix-free CG-Ridge, pure-Rust SGEMM`

### BibTeX
```bibtex
@misc{carlomorales2026engramacortex,
  author       = {Carlo Morales, Vigmar Jos{\'e}},
  title        = {Engrama Cortex: Backpropagation-Free Visual Perception with Sparse k-WTA Co-Occurrence, Geometric Routing, and Matrix-Free Residual Inference},
  year         = {2026},
  howpublished = {arXiv preprint (Engrama Project v0.3.0)},
  note         = {Software archived at Zenodo DOI: 10.5281/zenodo.24980564}
}
```

---

## Lista de Verificación Pre-Envío (arXiv + Zenodo)

1. Crear el *GitHub Release* sobre el tag `v0.8.0-rust-blas` (o `v0.8.1-arxiv-ready`) con el webhook de **Zenodo** habilitado para obtener el DOI permanente (`10.5281/zenodo.24980564`).
2. Reemplazar `10.5281/zenodo.24980564` en `docs/paper/engrama_{core,cortex}_{en,es}.tex` y regenerar los paquetes `dist/arxiv/*.tar.gz`.
3. Subir `dist/arxiv/engrama_core_v080_arxiv.tar.gz` (`cs.AI` / `cs.LG`) y `dist/arxiv/engrama_cortex_v030_arxiv.tar.gz` (`cs.CV` / `cs.NE`) en https://arxiv.org/submit.
