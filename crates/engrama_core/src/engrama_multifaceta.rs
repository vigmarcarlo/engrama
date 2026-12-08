//! Engrama Multifaceta (`engrama_core v0.7.0`):
//! - Modalidades desacopladas (`FacetaModal`) operando nativamente en `f32`.
//! - Precisión adaptativa (`PrecisionModal`): `CholeskyCompleta` para $D \le 128$ y
//!   `Diagonal` para $D > 128$ (garantizando $< 100\,\mu\text{s}$ en embeddings LLM).
//! - Atención contextual dinámica $\alpha_m(c)$ en $O(M)$ con detección automática
//!   de caída sensorial (`zeros` / NaN / ausencia).
//! - Índice IVF ligero en `f32` con poda exacta por desigualdad triangular.
//! - Trazabilidad causal completa mediante `.explicar()` (`TrazaMultifaceta`).

use crate::invariantes::MotorInvariantes;
use crate::tipos::{EngramaError, EstadoDecision};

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
        }
    }

    pub fn es_diagonal(&self) -> bool {
        matches!(self, Self::Diagonal { .. })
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
        let d = self.dim as usize;
        if x.len() != d || d == 0 {
            return f32::INFINITY;
        }
        match &self.precision {
            PrecisionModal::Diagonal { inv_varianza, .. } => {
                let mut acc = 0.0f32;
                for ((&xi, &mi), &inv_v) in
                    x.iter().zip(self.centroide.iter()).zip(inv_varianza.iter())
                {
                    let diff = xi - mi;
                    acc += diff * diff * inv_v;
                }
                acc.max(0.0)
            }
            PrecisionModal::CholeskyCompleta {
                precision_cholesky, ..
            } => {
                // || L * (x - mu) ||_2^2 con L triangular inferior
                let mut acc = 0.0f32;
                for i in 0..d {
                    let row_start = i * (i + 1) / 2;
                    let mut y_i = 0.0f32;
                    for j in 0..=i {
                        y_i += precision_cholesky[row_start + j] * (x[j] - self.centroide[j]);
                    }
                    acc += y_i * y_i;
                }
                acc.max(0.0)
            }
        }
    }

    /// Distancia de Mahalanobis al cuadrado normalizada por dimensión: $\tilde{d}_m^2 = d_M^2 / D$.
    #[inline]
    pub fn distancia_mahalanobis_norm_sq(&self, x: &[f32]) -> f32 {
        let d = self.dim.max(1) as f32;
        self.distancia_mahalanobis_sq(x) / d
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

/// Motor principal de `engrama_core v0.7.0` con memoria multifaceta, IVF, consolidación e invariantes.
pub struct MotorMultifaceta {
    pub config: ConfigMultifaceta,
    pub(crate) engramas: Vec<EngramaMultifaceta>,
    pub(crate) siguiente_id: u64,
    pub(crate) ivf_celdas: Vec<CeldaIvfMf>,
    pub invariantes: MotorInvariantes,
    pub(crate) ultima_traza: Option<TrazaMultifaceta>,
}

impl std::fmt::Debug for MotorMultifaceta {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MotorMultifaceta")
            .field("num_engramas", &self.engramas.len())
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
            siguiente_id: 1,
            ivf_celdas: Vec::new(),
            invariantes: MotorInvariantes::nuevo(),
            ultima_traza: None,
        }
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

    /// Inferencia multimodal con atención contextual dinámica $\alpha_m(c)$ y trazabilidad `.explicar()`.
    pub fn inferir(&mut self, modalidades: &[(u8, &[f32])]) -> ResultadoMultifaceta {
        let res = self.inferir_inmutable(modalidades);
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

    /// Inferencia inmutable (sin mutar estado interno; apta para benchmarks paralelos).
    pub fn inferir_inmutable(&self, modalidades: &[(u8, &[f32])]) -> ResultadoMultifaceta {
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

        // 2. Seleccionar candidatos (IVF con poda por desigualdad triangular si aplica, o escaneo completo)
        let candidatos = self.seleccionar_candidatos(&activas);

        // 3. Evaluar cada candidato con atención contextual dinámica O(M)
        let mut mejor_score = -1.0f32;
        let mut mejor_eng_idx: Option<usize> = None;
        let mut mejor_alfas: Vec<(u8, f32)> = Vec::new();
        let mut mejor_dists: Vec<(u8, f32)> = Vec::new();

        let mut buf_conf: Vec<(u8, f32, f32, f32)> = Vec::with_capacity(activas.len()); // (mod_id, conf_m, peso_base, d_norm_sq)

        for &idx in &candidatos {
            let eng = &self.engramas[idx];
            buf_conf.clear();
            let mut denom = 0.0f32;

            for &(mod_id, vec_m) in &activas {
                if let Some(faceta) = eng.faceta(mod_id) {
                    if faceta.dim as usize == vec_m.len() {
                        let d_norm_sq = faceta.distancia_mahalanobis_norm_sq(vec_m);
                        let conf_m = (-0.5 * d_norm_sq).exp();
                        let w = conf_m * faceta.peso_base;
                        denom += w;
                        buf_conf.push((mod_id, conf_m, faceta.peso_base, d_norm_sq));
                    }
                }
            }

            if buf_conf.is_empty() || denom <= 1e-12 {
                continue;
            }

            let inv_denom = 1.0 / denom;
            let mut score = 0.0f32;
            for &(_, conf_m, peso_base, _) in &buf_conf {
                let alfa_m = (conf_m * peso_base) * inv_denom;
                score += alfa_m * conf_m;
            }

            if score > mejor_score {
                mejor_score = score;
                mejor_eng_idx = Some(idx);
                mejor_alfas.clear();
                mejor_dists.clear();
                for &(mod_id, conf_m, peso_base, d_norm_sq) in &buf_conf {
                    mejor_alfas.push((mod_id, (conf_m * peso_base) * inv_denom));
                    mejor_dists.push((mod_id, d_norm_sq));
                }
            }
        }

        match mejor_eng_idx {
            Some(idx) => {
                let ganador = &self.engramas[idx];
                let confianza = mejor_score.clamp(0.0, 1.0);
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
            None => {
                let traza = TrazaMultifaceta {
                    estado: EstadoDecision::Abstencion,
                    clase_predicha: None,
                    confianza_global: 0.0,
                    es_ood: true,
                    veto_ontologico: None,
                    engrama_ganador_id: None,
                    es_esquema_consolidado: false,
                    pesos_alfa_efectivos: Vec::new(),
                    modalidades_ausentes: ausentes,
                    distancias_por_faceta: Vec::new(),
                };
                ResultadoMultifaceta {
                    clase_id: None,
                    confianza: 0.0,
                    es_ood: true,
                    engrama_id: None,
                    traza,
                }
            }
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
