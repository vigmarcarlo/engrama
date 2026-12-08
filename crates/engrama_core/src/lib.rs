//! `engrama_core` (v0.7.0): Núcleo Engramático autorreferencial, relacional, multifaceta y auditable en Rust puro (`std`).

pub mod consolidacion;
pub mod engrama;
pub mod engrama_multifaceta;
pub mod ffi;
pub mod indice;
pub mod invariantes;
pub mod metrica;
pub mod persistencia;
pub mod red;
pub mod serializacion_v3;
pub mod tipos;

pub use consolidacion::{
    distancia_mahalanobis_mutua, fusionar_facetas_welford, ResumenConsolidacion,
};
pub use engrama::{Engrama, Estimulo};
pub use engrama_multifaceta::{
    ConfigMultifaceta, EngramaMultifaceta, FacetaModal, MotorMultifaceta, PrecisionModal,
    ResultadoMultifaceta, SenalModulatoria, TrazaMultifaceta,
};
pub use invariantes::{Invariante, MotorInvariantes, ResultadoValidacion};
pub use metrica::{ModeloBaseLineal, ProyectorMahalanobis};
pub use red::{RedEngramatica, TrazaPropagacion};
pub use serializacion_v3::{
    crc32_ieee, deserializar_v3_bytes, promover_engrama_v2_a_multifaceta, serializar_v3_bytes,
    HeaderEngV3, FLAG_BANCOS_PRECISION, FLAG_ESQUEMA_CONSOLIDADO, FLAG_INVARIANTES_ACTIVAS,
    FLAG_IVF_INDEXADO, FLAG_MULTIFACETA, HEADER_V3_BYTES, MAGIC_ENG, VERSION_V3,
};
pub use tipos::{
    ConfigEjecucion, ConfigEngrama, ConfigGeometria, ConfigPlasticidad, EngramaError,
    EstadoDecision, Facetas, FirmaRelacional, MetricaDistancia, ModoResonancia,
    ResultadoInferencia, Salida, TrazaEngramatica,
};
