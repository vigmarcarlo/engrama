//! `engrama_core` (v6): Núcleo Engramático autorreferencial, relacional y auditable en Rust puro.

pub mod engrama;
pub mod ffi;
pub mod indice;
pub mod invariantes;
pub mod metrica;
pub mod persistencia;
pub mod red;
pub mod tipos;

pub use engrama::{Engrama, Estimulo};
pub use invariantes::{Invariante, MotorInvariantes, ResultadoValidacion};
pub use metrica::{ModeloBaseLineal, ProyectorMahalanobis};
pub use red::{RedEngramatica, TrazaPropagacion};
pub use tipos::{
    ConfigEjecucion, ConfigEngrama, ConfigGeometria, ConfigPlasticidad, EngramaError,
    EstadoDecision, Facetas, FirmaRelacional, MetricaDistancia, ModoResonancia,
    ResultadoInferencia, Salida, TrazaEngramatica,
};
