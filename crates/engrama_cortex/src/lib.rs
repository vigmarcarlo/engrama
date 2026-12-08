//! `engrama_cortex` (v0.2.0) — Motor visual multicapa complementario a `engrama_core` (v0.7.0).
//!
//! Combina:
//! 1. `CapaV1` congelable (LCN/ZCA, polaridad dual, poda de fondo) y `CapaV2Dispersa` (`k-WTA`,
//!    súper-parches dispersos multi-dilatación, K-Means Esférico / SoftHebb y pooling híbrido Max+L2).
//! 2. `EnrutamientoGeometrico` (consenso espacial entre partes + detección de anomalía estructural OOD).
//! 3. `ProyectorMahalanobis` de `engrama_core` y `CabezaResidual` (Ridge Cholesky + GLVQ).

pub mod cabeza_epocas;
pub mod cabeza_residual;
pub mod capa_v2;
pub mod capa_visual;
pub mod cortex;
pub mod enrutamiento;
pub mod parche;
pub mod pooling;

pub use cabeza_epocas::{CabezaCortex, ConfigCabezaCortex, ResumenEpoca};
pub use cabeza_residual::{CabezaResidual, ConfigCabezaResidual, ReporteResidual};
pub use capa_v2::{
    CapaV2Dispersa, ConfigV2Dispersa, EstadisticasV2, MapaDisperso, ParcheDispersoV2,
};
pub use capa_visual::{
    CapaV1, CapaV2, ConfigV1, ConfigV2, MapaActivacion, ModoActivacion,
};
pub use cortex::{ConfigCortex, EngramaCortex, ReporteCortex, ResultadoBucleCortical};
pub use enrutamiento::{ConfigEnrutamiento, EnrutamientoGeometrico, ResultadoEnrutamiento};
pub use parche::{BlanqueadorZca, ConfigParche, EstadisticasPoda, Imagen2D, RngLigero};
pub use pooling::{ModoPooling, ModoSpm, PiramideEspacial, PoolEspacial};
