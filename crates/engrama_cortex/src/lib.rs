//! `engrama_cortex` — Motor visual multicapa complementario a `engrama_core` (v6).
//!
//! Combina:
//! 1. Capas perceptivas V1/V2 con plasticidad Hebbiana, polaridad dual y **modulación *top-down* ($\eta^2$)**.
//! 2. Proyección métrica discriminativa **`ProyectorMahalanobis` de `engrama_core` v6** y **Cabeza Residual** (Ridge Cholesky paralelo + GLVQ).
//! 3. **Refinamiento local por épocas (atracción/repulsión GLVQ)** sobre prototipos sin *backpropagation* global.

pub mod cabeza_epocas;
pub mod cabeza_residual;
pub mod capa_visual;
pub mod cortex;
pub mod parche;
pub mod pooling;

pub use cabeza_epocas::{CabezaCortex, ConfigCabezaCortex, ResumenEpoca};
pub use cabeza_residual::{CabezaResidual, ConfigCabezaResidual, ReporteResidual};
pub use capa_visual::{
    CapaV1, CapaV2, ConfigV1, ConfigV2, MapaActivacion, ModoActivacion,
};
pub use cortex::{ConfigCortex, EngramaCortex, ReporteCortex};
pub use parche::{BlanqueadorZca, ConfigParche, EstadisticasPoda, Imagen2D, RngLigero};
pub use pooling::{ModoPooling, ModoSpm, PiramideEspacial, PoolEspacial};
