//! Engrama Multifaceta (`engrama_core v0.7.0`):
//! - Modalidades desacopladas (`FacetaModal`) operando nativamente en `f32`.
//! - Precisión adaptativa (`PrecisionModal`): `CholeskyCompleta` para $D \le 128$ y
//!   `Diagonal` para $D > 128$ (garantizando $< 100\,\mu\text{s}$ en embeddings LLM).
//! - Atención contextual dinámica $\alpha_m(c)$ en $O(M)$ con detección automática
//!   de caída sensorial (`zeros` / NaN / ausencia).
//! - Índice IVF ligero en `f32` con poda exacta por desigualdad triangular.
//! - Trazabilidad causal completa mediante `.explicar()` (`TrazaMultifaceta`).

use std::collections::HashMap;

use crate::invariantes::MotorInvariantes;
use crate::tipos::{EngramaError, EstadoDecision, Facetas};

/// Índice en arreglo triangular inferior empaquetado (row-major, $j \le i$).
#[inline]
pub(crate) fn idx_tri(i: usize, j: usize) -> usize {
    debug_assert!(j <= i);
    i * (i + 1) / 2 + j
}

/// Número de elementos de una matriz triangular inferior de dimensión `d`.
#[inline]
pub(crate) fn len_tri(d: usize) -> usize {
    d * (d + 1) / 2
}

/// Norma L2 en `f32` con acumulación en `f32` desenrollada.
#[inline]
pub(crate) fn norma_l2_f32(v: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut chunks = v.chunks_exact(4);
    for c in chunks.by_ref() {
        s0 += c[0] * c[0];
        s1 += c[1] * c[1];
        s2 += c[2] * c[2];
        s3 += c[3] * c[3];
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    for &x in chunks.remainder() {
        acc += x * x;
    }
    acc.sqrt()
}

/// Distancia euclidiana al cuadrado en `f32`.
#[inline]
pub(crate) fn l2_sq_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut ca = a.chunks_exact(4);
    let mut cb = b.chunks_exact(4);
    for (xa, xb) in ca.by_ref().zip(cb.by_ref()) {
        let d0 = xa[0] - xb[0];
        let d1 = xa[1] - xb[1];
        let d2 = xa[2] - xb[2];
        let d3 = xa[3] - xb[3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    for (&x, &y) in ca.remainder().iter().zip(cb.remainder().iter()) {
        let d = x - y;
        acc += d * d;
    }
    acc
}

/// Calcula el factor triangular inferior $L = C^{-1}$ donde $C C^T = \Sigma + \lambda I$.
/// De este modo, la distancia de Mahalanobis al cuadrado es exactamente $\|L (x - \mu)\|_2^2$.
pub(crate) fn calcular_precision_cholesky(cov_tri: &[f32], dim: usize, lambda: f32) -> Vec<f32> {
    let n_tri = len_tri(dim);
    let lam = lambda.max(1e-6) as f64;
    let mut c = vec![0.0f64; n_tri];

    // 1. Factorización Cholesky: C * C^T = Sigma + lambda * I
    for i in 0..dim {
        for j in 0..=i {
            let mut sum = cov_tri[idx_tri(i, j)] as f64;
            if i == j {
                sum += lam;
            }
            for k in 0..j {
                sum -= c[idx_tri(i, k)] * c[idx_tri(j, k)];
            }
            if i == j {
                let diag = if sum > 1e-12 { sum } else { lam.max(1e-12) };
                c[idx_tri(i, j)] = diag.sqrt();
            } else {
                let c_jj = c[idx_tri(j, j)];
                c[idx_tri(i, j)] = if c_jj > 1e-12 { sum / c_jj } else { 0.0 };
            }
        }
    }

    // 2. Inversión triangular inferior: L = C^{-1}
    let mut l_inv = vec![0.0f64; n_tri];
    for i in 0..dim {
        let c_ii = c[idx_tri(i, i)];
        l_inv[idx_tri(i, i)] = if c_ii > 1e-12 { 1.0 / c_ii } else { 1.0 };
        for j in 0..i {
            let mut sum = 0.0f64;
            for k in j..i {
                sum += c[idx_tri(i, k)] * l_inv[idx_tri(k, j)];
            }
            l_inv[idx_tri(i, j)] = if c_ii > 1e-12 { -sum / c_ii } else { 0.0 };
        }
    }

    l_inv.into_iter().map(|v| v as f32).collect()
}

/// Estrategia de matriz de precisión adaptativa según dimensionalidad `D`:
/// - `D <= umbral_cholesky` (defecto 128): Cholesky completa empaquetada $O(D^2)$.
/// - `D > umbral_cholesky`: Precisión diagonal $O(D)$ para latencia $< 100\,\mu\text{s}$.
/// - `Compartida`: referencia a un banco de precisión compartido en `MotorMultifaceta`
///   con factor de escala local (evita duplicar matrices Cholesky por engrama).
#[derive(Debug, Clone, PartialEq)]
pub enum PrecisionModal {
    Diagonal {
        /// Varianza muestral $\sigma_i^2$ para fusión exacta de Welford.
        varianza: Vec<f32>,
        /// Precisión precalculada $1 / (\sigma_i^2 + \lambda)$.
        inv_varianza: Vec<f32>,
    },
    CholeskyCompleta {
        /// Triangular inferior empaquetada de $\Sigma_m$ (longitud $D(D+1)/2$).
        covarianza: Vec<f32>,
        /// Triangular inferior empaquetada $L = C^{-1}$ tal que $L^T L = (\Sigma_m + \lambda I)^{-1}$.
        precision_cholesky: Vec<f32>,
    },
    /// Referencia ligera (6 bytes lógicos) a un banco compartido en `MotorMultifaceta::bancos_precision`.
    Compartida {
        banco_id: u16,
        escala_local: f32,
    },
}

impl PrecisionModal {
    pub fn nueva_inicial(dim: usize, lambda: f32, umbral_cholesky: usize) -> Self {
        let lam = lambda.max(1e-6);
        if dim <= umbral_cholesky {
            let n_tri = len_tri(dim);
            let covarianza = vec![0.0f32; n_tri];
            let mut precision_cholesky = vec![0.0f32; n_tri];
            let inv_sqrt_lam = 1.0 / lam.sqrt();
            for i in 0..dim {
                precision_cholesky[idx_tri(i, i)] = inv_sqrt_lam;
            }
            Self::CholeskyCompleta {
                covarianza,
                precision_cholesky,
            }
        } else {
            Self::Diagonal {
                varianza: vec![0.0f32; dim],
                inv_varianza: vec![1.0 / lam; dim],
            }
        }
    }

    /// Recalcula la matriz/vector de precisión a partir de la covarianza/varianza almacenada.
    pub fn recalcular(&mut self, dim: usize, lambda: f32) {
        let lam = lambda.max(1e-6);
        match self {
            Self::Diagonal {
                varianza,
                inv_varianza,
            } => {
                inv_varianza.resize(dim, 1.0 / lam);
                for (inv, &var) in inv_varianza.iter_mut().zip(varianza.iter()) {
                    *inv = 1.0 / (var.max(0.0) + lam);
                }
            }
            Self::CholeskyCompleta {
                covarianza,
                precision_cholesky,
            } => {
                *precision_cholesky = calcular_precision_cholesky(covarianza, dim, lam);
            }
            Self::Compartida { .. } => {}
        }
    }

    pub fn es_diagonal(&self) -> bool {
        matches!(self, Self::Diagonal { .. })
    }

    pub fn es_compartida(&self) -> bool {
        matches!(self, Self::Compartida { .. })
    }

    /// Huella de memoria en bytes de los buffers heap de esta matriz de precisión.
    pub fn memoria_bytes(&self) -> usize {
        match self {
            Self::Diagonal {
                varianza,
                inv_varianza,
            } => (varianza.len() + inv_varianza.len()) * std::mem::size_of::<f32>(),
            Self::CholeskyCompleta {
                covarianza,
                precision_cholesky,
            } => (covarianza.len() + precision_cholesky.len()) * std::mem::size_of::<f32>(),
            Self::Compartida { .. } => 0,
        }
    }
}

/// Faceta independiente de una modalidad sensorial dentro de un `EngramaMultifaceta`.
#[derive(Debug, Clone, PartialEq)]
pub struct FacetaModal {
    /// Identificador de modalidad (ej. 0: Visual, 1: Tabular/Señal, 2: Texto/Embedding).
    pub modalidad_id: u8,
    pub dim: u32,
    pub centroide: Vec<f32>,
    pub precision: PrecisionModal,
    /// Importancia intrínseca de la modalidad (> 0).
    pub peso_base: f32,
    /// Soporte exacto de muestras incorporadas (para Welford paralelo).
    pub n_muestras: u64,
    pub activaciones: u64,
}

impl FacetaModal {
    pub fn nueva(
        modalidad_id: u8,
        vector: &[f32],
        peso_base: f32,
        lambda: f32,
        umbral_cholesky: usize,
    ) -> Result<Self, EngramaError> {
        if vector.is_empty() {
            return Err(EngramaError::DimensionIncompatible {
                esperada: 1,
                recibida: 0,
            });
        }
        for &v in vector {
            if !v.is_finite() {
                return Err(EngramaError::ValorNoFinito(format!(
                    "faceta modalidad {modalidad_id}"
                )));
            }
        }
        let dim = vector.len();
        Ok(Self {
            modalidad_id,
            dim: dim as u32,
            centroide: vector.to_vec(),
            precision: PrecisionModal::nueva_inicial(dim, lambda, umbral_cholesky),
            peso_base: peso_base.max(1e-6),
            n_muestras: 1,
            activaciones: 1,
        })
    }

    /// Distancia de Mahalanobis al cuadrado: $(x - \mu)^T (\Sigma + \lambda I)^{-1} (x - \mu)$.
    #[inline]
    pub fn distancia_mahalanobis_sq(&self, x: &[f32]) -> f32 {
        self.distancia_mahalanobis_sq_con_bancos(x, &[], None)
    }

    /// Distancia de Mahalanobis al cuadrado resolviendo `PrecisionModal::Compartida` en `bancos`
    /// y aplicando opcionalmente `ganancia_canal` sobre el residual $(x - \mu)$ sin mutar el engrama.
    #[inline]
    pub fn distancia_mahalanobis_sq_con_bancos(
        &self,
        x: &[f32],
        bancos: &[PrecisionModal],
        ganancia_canal: Option<&[f32]>,
    ) -> f32 {
        let d = self.dim as usize;
        if x.len() != d || d == 0 {
            return f32::INFINITY;
        }
        let (prec_eff, escala): (&PrecisionModal, f32) = match &self.precision {
            PrecisionModal::Compartida {
                banco_id,
                escala_local,
            } => match bancos.get(*banco_id as usize) {
                Some(b) => (b, escala_local.max(1e-6)),
                None => return l2_sq_f32(x, &self.centroide) * escala_local.max(1e-6),
            },
            otra => (otra, 1.0),
        };
        let dist = match prec_eff {
            PrecisionModal::Diagonal { inv_varianza, .. } => {
                let mut acc = 0.0f32;
                if let Some(g) = ganancia_canal {
                    for i in 0..d {
                        let gi = g.get(i).copied().unwrap_or(1.0);
                        let diff = (x[i] - self.centroide[i]) * gi;
                        acc += diff * diff * inv_varianza[i];
                    }
                } else {
                    for ((&xi, &mi), &inv_v) in
                        x.iter().zip(self.centroide.iter()).zip(inv_varianza.iter())
                    {
                        let diff = xi - mi;
                        acc += diff * diff * inv_v;
                    }
                }
                acc.max(0.0)
            }
            PrecisionModal::CholeskyCompleta {
                precision_cholesky, ..
            } => {
                let mut acc = 0.0f32;
                if let Some(g) = ganancia_canal {
                    for i in 0..d {
                        let row_start = i * (i + 1) / 2;
                        let mut y_i = 0.0f32;
                        for j in 0..=i {
                            let gj = g.get(j).copied().unwrap_or(1.0);
                            y_i += precision_cholesky[row_start + j]
                                * ((x[j] - self.centroide[j]) * gj);
                        }
                        acc += y_i * y_i;
                    }
                } else {
                    for i in 0..d {
                        let row_start = i * (i + 1) / 2;
                        let mut y_i = 0.0f32;
                        for j in 0..=i {
                            y_i += precision_cholesky[row_start + j] * (x[j] - self.centroide[j]);
                        }
                        acc += y_i * y_i;
                    }
                }
                acc.max(0.0)
            }
            PrecisionModal::Compartida { .. } => l2_sq_f32(x, &self.centroide),
        };
        dist * escala
    }

    /// Distancia de Mahalanobis al cuadrado normalizada por dimensión: $\tilde{d}_m^2 = d_M^2 / D$.
    #[inline]
    pub fn distancia_mahalanobis_norm_sq(&self, x: &[f32]) -> f32 {
        let d = self.dim.max(1) as f32;
        self.distancia_mahalanobis_sq(x) / d
    }

    #[inline]
    pub fn distancia_mahalanobis_norm_sq_con_bancos(
        &self,
        x: &[f32],
        bancos: &[PrecisionModal],
        ganancia_canal: Option<&[f32]>,
    ) -> f32 {
        let d = self.dim.max(1) as f32;
        self.distancia_mahalanobis_sq_con_bancos(x, bancos, ganancia_canal) / d
    }

    /// Actualización online exacta (Welford) al incorporar una muestra adicional en esta faceta.
    pub fn actualizar_online(&mut self, x: &[f32], lambda: f32) -> Result<(), EngramaError> {
        let d = self.dim as usize;
        if x.len() != d {
            return Err(EngramaError::DimensionIncompatible {
                esperada: d,
                recibida: x.len(),
            });
        }
        let n_prev = self.n_muestras as f64;
        let n_new = (self.n_muestras + 1) as f64;
        let mut delta = vec![0.0f64; d];
        let mut delta2 = vec![0.0f64; d];
        for i in 0..d {
            let mu_old = self.centroide[i] as f64;
            let xi = x[i] as f64;
            let d1 = xi - mu_old;
            let mu_new = mu_old + d1 / n_new;
            delta[i] = d1;
            delta2[i] = xi - mu_new;
            self.centroide[i] = mu_new as f32;
        }
        match &mut self.precision {
            PrecisionModal::Diagonal { varianza, .. } => {
                for i in 0..d {
                    let m2 = (varianza[i] as f64) * n_prev + delta[i] * delta2[i];
                    varianza[i] = (m2 / n_new).max(0.0) as f32;
                }
            }
            PrecisionModal::CholeskyCompleta { covarianza, .. } => {
                for i in 0..d {
                    for j in 0..=i {
                        let k = idx_tri(i, j);
                        let m2 = (covarianza[k] as f64) * n_prev + delta[i] * delta2[j];
                        covarianza[k] = (m2 / n_new) as f32;
                    }
                }
            }
            PrecisionModal::Compartida { .. } => {}
        }
        self.n_muestras += 1;
        self.activaciones += 1;
        self.precision.recalcular(d, lambda);
        Ok(())
    }
}

/// Engrama con facetas modales desacopladas, grafo hebbiano y bandera de consolidación.
#[derive(Debug, Clone, PartialEq)]
pub struct EngramaMultifaceta {
    pub id: u64,
    pub clase_id: u32,
    pub facetas: Vec<FacetaModal>,
    /// Aristas del grafo relacional: `(destino_id, tipo_relacion, fuerza_hebbiana)`.
    pub vecinos_grafo: Vec<(u64, u8, f32)>,
    pub es_esquema_consolidado: bool,
}

impl EngramaMultifaceta {
    pub fn faceta(&self, modalidad_id: u8) -> Option<&FacetaModal> {
        self.facetas.iter().find(|f| f.modalidad_id == modalidad_id)
    }

    pub fn faceta_mut(&mut self, modalidad_id: u8) -> Option<&mut FacetaModal> {
        self.facetas
            .iter_mut()
            .find(|f| f.modalidad_id == modalidad_id)
    }
}

/// Señal modulatoria contextual (`engrama_core v0.7.1`) separada de la estructura base invariante.
/// Permite cambiar de perspectiva, enfocar modalidades/canales y aplicar *priming* sin mutar
/// centroides ni duplicar trazos en memoria.
#[derive(Debug, Clone, PartialEq)]
pub struct SenalModulatoria {
    pub contexto_id: u32,
    /// Ganancias multiplicativas por modalidad `(modalidad_id, ganancia >= 0.0)`.
    pub ganancia_modal: Vec<(u8, f32)>,
    /// Ganancias por canal dentro de una modalidad `(modalidad_id, Vec<f32>)`.
    pub ganancia_canal: Vec<(u8, Vec<f32>)>,
    /// Temperatura del kernel RBF (> 0.0; `1.0` por defecto).
    pub temperatura_rbf: f32,
    /// *Priming* contextual sobre clases candidatas `(clase_id, sesgo_positivo_o_negativo)`.
    pub priming_clases: Vec<(u32, f32)>,
}

impl Default for SenalModulatoria {
    fn default() -> Self {
        Self {
            contexto_id: 0,
            ganancia_modal: Vec::new(),
            ganancia_canal: Vec::new(),
            temperatura_rbf: 1.0,
            priming_clases: Vec::new(),
        }
    }
}

/// Traza causal completa devuelta por `.explicar()` para auditoría y detección OOD.
#[derive(Debug, Clone, PartialEq)]
pub struct TrazaMultifaceta {
    pub estado: EstadoDecision,
    pub clase_predicha: Option<u32>,
    pub confianza_global: f32,
    pub es_ood: bool,
    pub veto_ontologico: Option<String>,
    pub engrama_ganador_id: Option<u64>,
    pub es_esquema_consolidado: bool,
    /// Identificador de contexto modulatorio activo (`None` si inferencia base).
    pub contexto_id: Option<u32>,
    /// Contribución aditiva de propagación asociativa de 1 salto en `vecinos_grafo`.
    pub contribucion_grafo: f32,
    /// Pesos de atención dinámica efectivos `(modalidad_id, alpha_m)`.
    pub pesos_alfa_efectivos: Vec<(u8, f32)>,
    /// Modalidades ausentes, nulas (`zeros`) o con valores no finitos.
    pub modalidades_ausentes: Vec<u8>,
    /// Distancias de Mahalanobis normalizadas $\tilde{d}_m^2$ por faceta evaluada.
    pub distancias_por_faceta: Vec<(u8, f32)>,
}

impl TrazaMultifaceta {
    /// Serializa una explicación legible y determinista para logs, CLI o puente FFI.
    pub fn resumen_texto(&self) -> String {
        let mut s = format!(
            "estado={:?} clase={:?} confianza={:.4} ood={} ganador={:?} consolidado={}",
            self.estado,
            self.clase_predicha,
            self.confianza_global,
            self.es_ood,
            self.engrama_ganador_id,
            self.es_esquema_consolidado
        );
        if let Some(ctx) = self.contexto_id {
            s.push_str(&format!(" ctx={ctx}"));
        }
        if self.contribucion_grafo.abs() > 1e-6 {
            s.push_str(&format!(" grafo={:+.4}", self.contribucion_grafo));
        }
        if let Some(ref v) = self.veto_ontologico {
            s.push_str(&format!(" veto=\"{v}\""));
        }
        if !self.pesos_alfa_efectivos.is_empty() {
            s.push_str(" alfa=[");
            for (i, (m, a)) in self.pesos_alfa_efectivos.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                s.push_str(&format!("m{m}:{a:.3}"));
            }
            s.push(']');
        }
        if !self.modalidades_ausentes.is_empty() {
            s.push_str(&format!(" ausentes={:?}", self.modalidades_ausentes));
        }
        s
    }
}

/// Resultado de una consulta multimodal en `MotorMultifaceta`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResultadoMultifaceta {
    pub clase_id: Option<u32>,
    pub confianza: f32,
    pub es_ood: bool,
    pub engrama_id: Option<u64>,
    pub traza: TrazaMultifaceta,
}

/// Configuración del `MotorMultifaceta` (`engrama_core v0.7.0`).
#[derive(Debug, Clone, PartialEq)]
pub struct ConfigMultifaceta {
    /// Regularización $\lambda$ en $(\Sigma_m + \lambda I)^{-1}$.
    pub lambda_reg: f32,
    /// Umbral dimensional para elegir `CholeskyCompleta` ($D \le$ umbral) vs `Diagonal` ($D >$ umbral).
    pub umbral_cholesky: usize,
    /// Umbral de norma $L_2$ bajo el cual una modalidad se considera caída (`zeros`).
    pub eps_sensor: f32,
    /// Umbral de confianza bajo el cual se marca `es_ood = true`.
    pub umbral_ood: f32,
    /// Radio opcional de fusión online intra-clase (0.0 = siempre almacena episódico para consolidar luego).
    pub radio_fusion_online: f32,
    /// Activa el índice IVF ligero para búsqueda y consolidación por celdas.
    pub usar_ivf: bool,
    /// Número de celdas IVF exploradas en inferencia.
    pub ivf_n_probe: usize,
    /// Número máximo de celdas IVF creadas.
    pub ivf_max_celdas: usize,
}

impl Default for ConfigMultifaceta {
    fn default() -> Self {
        Self {
            lambda_reg: 0.25,
            umbral_cholesky: 128,
            eps_sensor: 1e-6,
            umbral_ood: 0.15,
            radio_fusion_online: 0.0,
            usar_ivf: true,
            ivf_n_probe: 8,
            ivf_max_celdas: 64,
        }
    }
}

/// Celda del índice IVF en `f32` sobre la modalidad primaria para búsqueda y consolidación.
#[derive(Debug, Clone)]
pub(crate) struct CeldaIvfMf {
    pub(crate) modalidad_id: u8,
    pub(crate) centroide: Vec<f32>,
    pub(crate) radio_env: f32,
    pub(crate) miembros: Vec<usize>,
    pub(crate) dist_miembros: Vec<f32>,
}

/// Motor principal de `engrama_core v0.7.1` con memoria multifaceta, bancos de precisión compartidos,
/// modulación contextual, IVF, consolidación e invariantes ontológicas.
pub struct MotorMultifaceta {
    pub config: ConfigMultifaceta,
    pub(crate) engramas: Vec<EngramaMultifaceta>,
    pub(crate) bancos_precision: Vec<PrecisionModal>,
    pub(crate) siguiente_id: u64,
    pub(crate) ivf_celdas: Vec<CeldaIvfMf>,
    pub invariantes: MotorInvariantes,
    pub(crate) ultima_traza: Option<TrazaMultifaceta>,
}

impl std::fmt::Debug for MotorMultifaceta {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MotorMultifaceta")
            .field("num_engramas", &self.engramas.len())
            .field("num_bancos_precision", &self.bancos_precision.len())
            .field("num_celdas_ivf", &self.ivf_celdas.len())
            .field("num_invariantes", &self.invariantes.len())
            .field("config", &self.config)
            .finish()
    }
}

impl MotorMultifaceta {
    pub fn nuevo(config: ConfigMultifaceta) -> Self {
        Self {
            config,
            engramas: Vec::new(),
            bancos_precision: Vec::new(),
            siguiente_id: 1,
            ivf_celdas: Vec::new(),
            invariantes: MotorInvariantes::nuevo(),
            ultima_traza: None,
        }
    }

    /// Registra una matriz/vector de precisión en el banco compartido y retorna su `banco_id`.
    /// Permite que múltiples engramas usen `PrecisionModal::Compartida` sin duplicar Cholesky.
    pub fn registrar_banco_precision(&mut self, precision: PrecisionModal) -> u16 {
        let id = self.bancos_precision.len() as u16;
        self.bancos_precision.push(precision);
        id
    }

    pub fn bancos_precision(&self) -> &[PrecisionModal] {
        &self.bancos_precision
    }

    /// Huella total en bytes de las matrices de precisión (engramas + bancos compartidos).
    pub fn memoria_precision_bytes(&self) -> usize {
        let de_engramas: usize = self
            .engramas
            .iter()
            .flat_map(|e| e.facetas.iter())
            .map(|f| f.precision.memoria_bytes())
            .sum();
        let de_bancos: usize = self
            .bancos_precision
            .iter()
            .map(|b| b.memoria_bytes())
            .sum();
        de_engramas + de_bancos
    }

    /// Aprende un engrama multimodal asignando un banco de precisión compartido (`PrecisionModal::Compartida`)
    /// a las modalidades indicadas en `bancos: &[(modalidad_id, banco_id, escala_local)]`.
    pub fn aprender_con_banco(
        &mut self,
        clase_id: u32,
        modalidades: &[(u8, &[f32])],
        bancos: &[(u8, u16, f32)],
    ) -> Result<u64, EngramaError> {
        if modalidades.is_empty() {
            return Err(EngramaError::EjemplosVacios);
        }
        let mut facetas = Vec::with_capacity(modalidades.len());
        for &(mod_id, vec_m) in modalidades {
            if vec_m.is_empty() {
                return Err(EngramaError::DimensionIncompatible {
                    esperada: 1,
                    recibida: 0,
                });
            }
            for &v in vec_m {
                if !v.is_finite() {
                    return Err(EngramaError::ValorNoFinito(format!(
                        "faceta modalidad {mod_id}"
                    )));
                }
            }
            let precision = if let Some(&(_, banco_id, escala_local)) =
                bancos.iter().find(|&&(m, _, _)| m == mod_id)
            {
                PrecisionModal::Compartida {
                    banco_id,
                    escala_local: escala_local.max(1e-6),
                }
            } else {
                PrecisionModal::nueva_inicial(
                    vec_m.len(),
                    self.config.lambda_reg,
                    self.config.umbral_cholesky,
                )
            };
            facetas.push(FacetaModal {
                modalidad_id: mod_id,
                dim: vec_m.len() as u32,
                centroide: vec_m.to_vec(),
                precision,
                peso_base: 1.0,
                n_muestras: 1,
                activaciones: 1,
            });
        }
        let id = self.siguiente_id;
        self.siguiente_id += 1;
        let idx = self.engramas.len();
        self.engramas.push(EngramaMultifaceta {
            id,
            clase_id,
            facetas,
            vecinos_grafo: Vec::new(),
            es_esquema_consolidado: false,
        });
        if self.config.usar_ivf {
            self.insertar_en_ivf(idx);
        }
        Ok(id)
    }

    pub fn num_engramas(&self) -> usize {
        self.engramas.len()
    }

    pub fn num_consolidados(&self) -> usize {
        self.engramas
            .iter()
            .filter(|e| e.es_esquema_consolidado)
            .count()
    }

    pub fn engramas(&self) -> &[EngramaMultifaceta] {
        &self.engramas
    }

    pub fn num_celdas_ivf(&self) -> usize {
        self.ivf_celdas.len()
    }

    /// Devuelve la última traza causal registrada por `.inferir()`.
    pub fn explicar(&self) -> Option<&TrazaMultifaceta> {
        self.ultima_traza.as_ref()
    }

    /// Aprende un nuevo engrama multimodal (o actualiza el más cercano si `radio_fusion_online > 0`).
    pub fn aprender(
        &mut self,
        clase_id: u32,
        modalidades: &[(u8, &[f32])],
    ) -> Result<u64, EngramaError> {
        let pesos: Vec<f32> = vec![1.0; modalidades.len()];
        self.aprender_con_pesos(clase_id, modalidades, &pesos)
    }

    /// Aprende especificando un `peso_base` por modalidad.
    pub fn aprender_con_pesos(
        &mut self,
        clase_id: u32,
        modalidades: &[(u8, &[f32])],
        pesos_base: &[f32],
    ) -> Result<u64, EngramaError> {
        if modalidades.is_empty() {
            return Err(EngramaError::EjemplosVacios);
        }
        if modalidades.len() != pesos_base.len() {
            return Err(EngramaError::DimensionIncompatible {
                esperada: modalidades.len(),
                recibida: pesos_base.len(),
            });
        }

        // Fusión online opcional si está habilitada
        if self.config.radio_fusion_online > 0.0 {
            let mut mejor_idx = None;
            let mut mejor_d = self.config.radio_fusion_online;
            for (idx, eng) in self.engramas.iter().enumerate() {
                if eng.clase_id != clase_id {
                    continue;
                }
                let mut suma_d = 0.0f32;
                let mut n_comp = 0usize;
                for &(mod_id, vec_m) in modalidades {
                    if let Some(f) = eng.faceta(mod_id) {
                        if f.dim as usize == vec_m.len() {
                            suma_d += f.distancia_mahalanobis_norm_sq(vec_m).sqrt();
                            n_comp += 1;
                        }
                    }
                }
                if n_comp > 0 {
                    let d_prom = suma_d / (n_comp as f32);
                    if d_prom < mejor_d {
                        mejor_d = d_prom;
                        mejor_idx = Some(idx);
                    }
                }
            }
            if let Some(idx) = mejor_idx {
                let lam = self.config.lambda_reg;
                let eng = &mut self.engramas[idx];
                for &(mod_id, vec_m) in modalidades {
                    if let Some(f) = eng.faceta_mut(mod_id) {
                        f.actualizar_online(vec_m, lam)?;
                    }
                }
                let id = eng.id;
                if self.config.usar_ivf {
                    self.actualizar_radios_ivf();
                }
                return Ok(id);
            }
        }

        let mut facetas = Vec::with_capacity(modalidades.len());
        for (&(mod_id, vec_m), &peso) in modalidades.iter().zip(pesos_base.iter()) {
            facetas.push(FacetaModal::nueva(
                mod_id,
                vec_m,
                peso,
                self.config.lambda_reg,
                self.config.umbral_cholesky,
            )?);
        }

        let id = self.siguiente_id;
        self.siguiente_id += 1;
        let idx = self.engramas.len();
        self.engramas.push(EngramaMultifaceta {
            id,
            clase_id,
            facetas,
            vecinos_grafo: Vec::new(),
            es_esquema_consolidado: false,
        });

        if self.config.usar_ivf {
            self.insertar_en_ivf(idx);
        }

        Ok(id)
    }

    /// Conecta dos engramas en el grafo relacional con fuerza hebbiana.
    pub fn conectar_grafo(&mut self, origen_id: u64, destino_id: u64, tipo_relacion: u8, fuerza: f32) {
        if let Some(eng) = self.engramas.iter_mut().find(|e| e.id == origen_id) {
            if let Some(edge) = eng
                .vecinos_grafo
                .iter_mut()
                .find(|(d, t, _)| *d == destino_id && *t == tipo_relacion)
            {
                edge.2 = edge.2.max(fuerza);
            } else {
                eng.vecinos_grafo.push((destino_id, tipo_relacion, fuerza));
            }
        }
    }

    /// Inferencia multimodal base (delega en `inferir_modulado` sin modulación ni facetas extra).
    pub fn inferir(&mut self, modalidades: &[(u8, &[f32])]) -> ResultadoMultifaceta {
        self.inferir_modulado(modalidades, None, None)
    }

    /// Inferencia modulada (`engrama_core v0.7.1`):
    /// 1. Evalúa `self.invariantes` en cortocircuito antes de puntuar (veto ontológico inmediato).
    /// 2. Aplica `ganancia_modal`, `ganancia_canal` y `temperatura_rbf` sin mutar la memoria base.
    /// 3. Ejecuta 1 salto de propagación asociativa en `vecinos_grafo` y aplica `priming_clases`.
    /// 4. Registra la traza causal completa en `self.ultima_traza` (`.explicar()`).
    pub fn inferir_modulado(
        &mut self,
        modalidades: &[(u8, &[f32])],
        facetas_inv: Option<&Facetas>,
        modulacion: Option<&SenalModulatoria>,
    ) -> ResultadoMultifaceta {
        let res = self.inferir_modulado_inmutable(modalidades, facetas_inv, modulacion);
        if let Some(gid) = res.engrama_id {
            if let Some(eng) = self.engramas.iter_mut().find(|e| e.id == gid) {
                for f in &mut eng.facetas {
                    f.activaciones += 1;
                }
            }
        }
        self.ultima_traza = Some(res.traza.clone());
        res
    }

    /// Inferencia inmutable base (sin mutar estado interno; apta para benchmarks paralelos).
    pub fn inferir_inmutable(&self, modalidades: &[(u8, &[f32])]) -> ResultadoMultifaceta {
        self.inferir_modulado_inmutable(modalidades, None, None)
    }

    /// Inferencia modulada inmutable (evaluación completa de invariantes, ganancias, 1 salto de grafo y priming).
    pub fn inferir_modulado_inmutable(
        &self,
        modalidades: &[(u8, &[f32])],
        facetas_inv: Option<&Facetas>,
        modulacion: Option<&SenalModulatoria>,
    ) -> ResultadoMultifaceta {
        let ctx_id = modulacion.map(|m| m.contexto_id);

        // 0. Evaluación de invariantes ontológicas en cortocircuito ANTES de puntuar
        if !self.invariantes.is_empty() {
            let ctx_str = ctx_id.map(|c| c.to_string());
            let facetas_auto;
            let facetas_ref: &Facetas = if let Some(f) = facetas_inv {
                f
            } else {
                let vals_f64: Vec<f64> = modalidades
                    .first()
                    .map(|&(_, v0)| {
                        v0.iter()
                            .copied()
                            .filter(|v| v.is_finite())
                            .map(|v| v as f64)
                            .collect()
                    })
                    .unwrap_or_default();
                facetas_auto = Facetas::desde_slice(&vals_f64).unwrap_or_default();
                &facetas_auto
            };
            let val = self.invariantes.validar(facetas_ref, ctx_str.as_deref());
            if !val.valido {
                let regla = val
                    .invariante_violada
                    .unwrap_or_else(|| "invariante_desconocida".to_string());
                let traza = TrazaMultifaceta {
                    estado: EstadoDecision::VetoOntologico,
                    clase_predicha: None,
                    confianza_global: 0.0,
                    es_ood: true,
                    veto_ontologico: Some(regla),
                    engrama_ganador_id: None,
                    es_esquema_consolidado: false,
                    contexto_id: ctx_id,
                    contribucion_grafo: 0.0,
                    pesos_alfa_efectivos: Vec::new(),
                    modalidades_ausentes: Vec::new(),
                    distancias_por_faceta: Vec::new(),
                };
                return ResultadoMultifaceta {
                    clase_id: None,
                    confianza: 0.0,
                    es_ood: true,
                    engrama_id: None,
                    traza,
                };
            }
        }

        // 1. Detectar modalidades válidas vs caídas (zeros / NaN / vacías)
        let mut activas: Vec<(u8, &[f32])> = Vec::with_capacity(modalidades.len());
        let mut ausentes: Vec<u8> = Vec::new();
        for &(mod_id, vec_m) in modalidades {
            let valida = !vec_m.is_empty()
                && vec_m.iter().all(|v| v.is_finite())
                && norma_l2_f32(vec_m) >= self.config.eps_sensor;
            if valida {
                activas.push((mod_id, vec_m));
            } else {
                ausentes.push(mod_id);
            }
        }

        if activas.is_empty() || self.engramas.is_empty() {
            let traza = TrazaMultifaceta {
                estado: EstadoDecision::Abstencion,
                clase_predicha: None,
                confianza_global: 0.0,
                es_ood: true,
                veto_ontologico: None,
                engrama_ganador_id: None,
                es_esquema_consolidado: false,
                contexto_id: ctx_id,
                contribucion_grafo: 0.0,
                pesos_alfa_efectivos: Vec::new(),
                modalidades_ausentes: ausentes,
                distancias_por_faceta: Vec::new(),
            };
            return ResultadoMultifaceta {
                clase_id: None,
                confianza: 0.0,
                es_ood: true,
                engrama_id: None,
                traza,
            };
        }

        // 2. Seleccionar candidatos (si hay modulación modal/canal o grafo activo, evaluar todos si IVF puede podar)
        let candidatos = if modulacion.is_some() {
            (0..self.engramas.len()).collect()
        } else {
            self.seleccionar_candidatos(&activas)
        };

        let temp_rbf = modulacion
            .map(|m| m.temperatura_rbf.max(1e-4))
            .unwrap_or(1.0);

        // 3. Evaluar cada candidato con atención contextual dinámica O(M) + ganancias modales/canal
        let mut evals: Vec<(usize, f32, Vec<(u8, f32)>, Vec<(u8, f32)>)> =
            Vec::with_capacity(candidatos.len());
        let mut buf_conf: Vec<(u8, f32, f32, f32)> = Vec::with_capacity(activas.len());

        for &idx in &candidatos {
            let eng = &self.engramas[idx];
            buf_conf.clear();
            let mut denom = 0.0f32;

            for &(mod_id, vec_m) in &activas {
                if let Some(faceta) = eng.faceta(mod_id) {
                    if faceta.dim as usize == vec_m.len() {
                        let g_modal = modulacion
                            .and_then(|m| {
                                m.ganancia_modal
                                    .iter()
                                    .find(|&&(id, _)| id == mod_id)
                                    .map(|&(_, g)| g.max(0.0))
                            })
                            .unwrap_or(1.0);
                        if g_modal <= 1e-9 {
                            continue;
                        }
                        let g_canal: Option<&[f32]> = modulacion.and_then(|m| {
                            m.ganancia_canal
                                .iter()
                                .find(|&&(id, _)| id == mod_id)
                                .map(|(_, v)| v.as_slice())
                        });
                        let d_norm_sq = faceta.distancia_mahalanobis_norm_sq_con_bancos(
                            vec_m,
                            &self.bancos_precision,
                            g_canal,
                        );
                        let conf_m = (-0.5 * d_norm_sq / temp_rbf).exp();
                        let peso_eff = faceta.peso_base * g_modal;
                        let w = conf_m * peso_eff;
                        denom += w;
                        buf_conf.push((mod_id, conf_m, peso_eff, d_norm_sq));
                    }
                }
            }

            if buf_conf.is_empty() || denom <= 1e-12 {
                continue;
            }

            let inv_denom = 1.0 / denom;
            let mut score = 0.0f32;
            let mut alfas = Vec::with_capacity(buf_conf.len());
            let mut dists = Vec::with_capacity(buf_conf.len());
            for &(mod_id, conf_m, peso_eff, d_norm_sq) in &buf_conf {
                let alfa_m = (conf_m * peso_eff) * inv_denom;
                score += alfa_m * conf_m;
                alfas.push((mod_id, alfa_m));
                dists.push((mod_id, d_norm_sq));
            }
            evals.push((idx, score, alfas, dists));
        }

        if evals.is_empty() {
            let traza = TrazaMultifaceta {
                estado: EstadoDecision::Abstencion,
                clase_predicha: None,
                confianza_global: 0.0,
                es_ood: true,
                veto_ontologico: None,
                engrama_ganador_id: None,
                es_esquema_consolidado: false,
                contexto_id: ctx_id,
                contribucion_grafo: 0.0,
                pesos_alfa_efectivos: Vec::new(),
                modalidades_ausentes: ausentes,
                distancias_por_faceta: Vec::new(),
            };
            return ResultadoMultifaceta {
                clase_id: None,
                confianza: 0.0,
                es_ood: true,
                engrama_id: None,
                traza,
            };
        }

        // 4. Propagación asociativa de 1 salto sobre `vecinos_grafo` desde los top-K engramas activos
        let mut bonus_grafo: HashMap<u64, f32> = HashMap::new();
        let hay_aristas = evals
            .iter()
            .any(|(idx, _, _, _)| !self.engramas[*idx].vecinos_grafo.is_empty());
        if hay_aristas {
            let mut orden_top: Vec<usize> = (0..evals.len()).collect();
            orden_top.sort_by(|&a, &b| evals[b].1.total_cmp(&evals[a].1));
            for &pos in orden_top.iter().take(4) {
                let (idx_u, score_u, _, _) = &evals[pos];
                if *score_u <= 0.1 {
                    break;
                }
                for &(dest_id, _tipo, fuerza) in &self.engramas[*idx_u].vecinos_grafo {
                    let delta = 0.35 * (*score_u) * fuerza.clamp(0.0, 1.0);
                    *bonus_grafo.entry(dest_id).or_insert(0.0) += delta;
                }
            }
        }

        // 5. Combinar score base + 1 salto de grafo + priming_clases y elegir ganador
        let mut mejor_pos = 0usize;
        let mut mejor_score_final = f32::NEG_INFINITY;
        let mut mejor_bonus_grafo = 0.0f32;

        for (pos, (idx, score_base, _, _)) in evals.iter().enumerate() {
            let eng = &self.engramas[*idx];
            let b_grafo = bonus_grafo.get(&eng.id).copied().unwrap_or(0.0);
            let priming = modulacion
                .and_then(|m| {
                    m.priming_clases
                        .iter()
                        .find(|&&(cid, _)| cid == eng.clase_id)
                        .map(|&(_, p)| p)
                })
                .unwrap_or(0.0);
            let score_final = (*score_base + b_grafo + priming).clamp(0.0, 1.0);
            if score_final > mejor_score_final {
                mejor_score_final = score_final;
                mejor_pos = pos;
                mejor_bonus_grafo = b_grafo;
            }
        }

        let (idx_gan, _base, mejor_alfas, mejor_dists) = evals.swap_remove(mejor_pos);
        let ganador = &self.engramas[idx_gan];
        let confianza = mejor_score_final.clamp(0.0, 1.0);
        let es_ood = confianza < self.config.umbral_ood;
        let estado = if es_ood {
            EstadoDecision::Abstencion
        } else {
            EstadoDecision::ResonanciaRbf
        };
        let traza = TrazaMultifaceta {
            estado,
            clase_predicha: Some(ganador.clase_id),
            confianza_global: confianza,
            es_ood,
            veto_ontologico: None,
            engrama_ganador_id: Some(ganador.id),
            es_esquema_consolidado: ganador.es_esquema_consolidado,
            contexto_id: ctx_id,
            contribucion_grafo: mejor_bonus_grafo,
            pesos_alfa_efectivos: mejor_alfas,
            modalidades_ausentes: ausentes,
            distancias_por_faceta: mejor_dists,
        };
        ResultadoMultifaceta {
            clase_id: Some(ganador.clase_id),
            confianza,
            es_ood,
            engrama_id: Some(ganador.id),
            traza,
        }
    }

    /// Selecciona índices candidatos usando el índice IVF si la modalidad primaria está activa.
    fn seleccionar_candidatos(&self, activas: &[(u8, &[f32])]) -> Vec<usize> {
        let n = self.engramas.len();
        if !self.config.usar_ivf || self.ivf_celdas.is_empty() || n <= 64 {
            return (0..n).collect();
        }
        let mod_ivf = self.ivf_celdas[0].modalidad_id;
        let query_opt = activas.iter().find(|(m, _)| *m == mod_ivf).map(|(_, v)| *v);
        let Some(query) = query_opt else {
            // La modalidad indexada en IVF está caída -> evaluar todos para no perder precisión
            return (0..n).collect();
        };
        if query.len() != self.ivf_celdas[0].centroide.len() {
            return (0..n).collect();
        }

        let mut dists_celdas: Vec<(usize, f32)> = self
            .ivf_celdas
            .iter()
            .enumerate()
            .map(|(ci, c)| (ci, l2_sq_f32(query, &c.centroide).sqrt()))
            .collect();
        dists_celdas.sort_by(|a, b| a.1.total_cmp(&b.1));

        let n_probe = self.config.ivf_n_probe.max(1).min(dists_celdas.len());
        let mut candidatos = Vec::new();
        for &(ci, _) in dists_celdas.iter().take(n_probe) {
            candidatos.extend_from_slice(&self.ivf_celdas[ci].miembros);
        }
        if candidatos.is_empty() {
            (0..n).collect()
        } else {
            candidatos
        }
    }

    /// Inserta un engrama recién creado en el índice IVF ligero.
    pub(crate) fn insertar_en_ivf(&mut self, idx: usize) {
        let Some(prim) = self.engramas[idx].facetas.first() else {
            return;
        };
        let mod_id = prim.modalidad_id;
        let vec = &prim.centroide;

        // Número objetivo de celdas ~ sqrt(N), acotado por ivf_max_celdas
        let objetivo = ((self.engramas.len() as f32).sqrt().ceil() as usize)
            .clamp(1, self.config.ivf_max_celdas.max(1));

        if self.ivf_celdas.is_empty()
            || (self.ivf_celdas.len() < objetivo && self.ivf_celdas[0].modalidad_id == mod_id
                && self.ivf_celdas[0].centroide.len() == vec.len()
                && self.engramas.len() % 4 == 1)
        {
            self.ivf_celdas.push(CeldaIvfMf {
                modalidad_id: mod_id,
                centroide: vec.clone(),
                radio_env: 0.0,
                miembros: vec![idx],
                dist_miembros: vec![0.0],
            });
            return;
        }

        if self.ivf_celdas[0].modalidad_id != mod_id
            || self.ivf_celdas[0].centroide.len() != vec.len()
        {
            // Modalidad o dimensión distinta a la primaria del IVF: colocar en celda 0
            self.ivf_celdas[0].miembros.push(idx);
            self.ivf_celdas[0].dist_miembros.push(0.0);
            return;
        }

        let mut mejor_c = 0usize;
        let mut mejor_d = f32::INFINITY;
        for (ci, c) in self.ivf_celdas.iter().enumerate() {
            let d = l2_sq_f32(vec, &c.centroide).sqrt();
            if d < mejor_d {
                mejor_d = d;
                mejor_c = ci;
            }
        }
        let celda = &mut self.ivf_celdas[mejor_c];
        celda.miembros.push(idx);
        celda.dist_miembros.push(mejor_d);
        if mejor_d > celda.radio_env {
            celda.radio_env = mejor_d;
        }
    }

    /// Reconstruye todas las celdas IVF y recalcula sus radios envolventes (usado tras consolidación o carga v3).
    pub fn reconstruir_ivf(&mut self) {
        self.ivf_celdas.clear();
        if !self.config.usar_ivf || self.engramas.is_empty() {
            return;
        }
        let Some(prim0) = self.engramas[0].facetas.first() else {
            return;
        };
        let mod_id = prim0.modalidad_id;
        let dim = prim0.centroide.len();
        let n = self.engramas.len();
        let n_celdas = ((n as f32).sqrt().ceil() as usize)
            .clamp(1, self.config.ivf_max_celdas.max(1))
            .min(n);

        // Semillas deterministas uniformemente espaciadas
        let paso = (n / n_celdas).max(1);
        for k in 0..n_celdas {
            let seed_idx = (k * paso).min(n - 1);
            if let Some(f) = self.engramas[seed_idx].faceta(mod_id) {
                if f.centroide.len() == dim {
                    self.ivf_celdas.push(CeldaIvfMf {
                        modalidad_id: mod_id,
                        centroide: f.centroide.clone(),
                        radio_env: 0.0,
                        miembros: Vec::new(),
                        dist_miembros: Vec::new(),
                    });
                }
            }
        }
        if self.ivf_celdas.is_empty() {
            return;
        }

        // Asignar cada engrama a su celda más cercana
        for (idx, eng) in self.engramas.iter().enumerate() {
            if let Some(f) = eng.faceta(mod_id) {
                if f.centroide.len() == dim {
                    let mut mejor_c = 0usize;
                    let mut mejor_d = f32::INFINITY;
                    for (ci, c) in self.ivf_celdas.iter().enumerate() {
                        let d = l2_sq_f32(&f.centroide, &c.centroide).sqrt();
                        if d < mejor_d {
                            mejor_d = d;
                            mejor_c = ci;
                        }
                    }
                    let c = &mut self.ivf_celdas[mejor_c];
                    c.miembros.push(idx);
                    c.dist_miembros.push(mejor_d);
                    if mejor_d > c.radio_env {
                        c.radio_env = mejor_d;
                    }
                    continue;
                }
            }
            self.ivf_celdas[0].miembros.push(idx);
            self.ivf_celdas[0].dist_miembros.push(0.0);
        }

        // Eliminar celdas vacías
        self.ivf_celdas.retain(|c| !c.miembros.is_empty());
        self.actualizar_radios_ivf();
    }

    /// Actualiza centroides y radios de poda de todas las celdas IVF.
    pub(crate) fn actualizar_radios_ivf(&mut self) {
        for c in &mut self.ivf_celdas {
            let dim = c.centroide.len();
            let mut nuevo_cent = vec![0.0f32; dim];
            let mut cnt = 0usize;
            for &idx in &c.miembros {
                if let Some(f) = self.engramas[idx].faceta(c.modalidad_id) {
                    if f.centroide.len() == dim {
                        for (acc, &v) in nuevo_cent.iter_mut().zip(f.centroide.iter()) {
                            *acc += v;
                        }
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                let inv = 1.0 / (cnt as f32);
                for v in &mut nuevo_cent {
                    *v *= inv;
                }
                c.centroide = nuevo_cent;
            }
            c.radio_env = 0.0;
            c.dist_miembros.clear();
            for &idx in &c.miembros {
                let d = self.engramas[idx]
                    .faceta(c.modalidad_id)
                    .filter(|f| f.centroide.len() == dim)
                    .map(|f| l2_sq_f32(&f.centroide, &c.centroide).sqrt())
                    .unwrap_or(0.0);
                c.dist_miembros.push(d);
                if d > c.radio_env {
                    c.radio_env = d;
                }
            }
        }
    }
}
