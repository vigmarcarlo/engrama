//! Tipos fundamentales, configuración y errores del núcleo `engrama_core` (v4).

use std::fmt;

/// Errores explícitos de validación o topología (cero panics silenciosos).
#[derive(Debug, Clone, PartialEq)]
pub enum EngramaError {
    RadioInvalido(f64),
    UmbralInvalido(f64),
    TasaHebbInvalida(f64),
    MaxTrazosInvalido(usize),
    ValorNoFinito(String),
    EjemplosVacios,
    HijoDuplicado(String),
    ModuloNoEncontrado(String),
    SecuenciaCorta(usize),
    DimensionIncompatible { esperada: usize, recibida: usize },
    IoError(String),
    FormatoInvalido(String),
    CorrupcionDatos(String),
}

impl fmt::Display for EngramaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RadioInvalido(v) => write!(f, "radio debe ser >= 0.0 y finito, recibido: {v}"),
            Self::UmbralInvalido(v) => {
                write!(f, "umbral debe estar en [0.0, 1.0], recibido: {v}")
            }
            Self::TasaHebbInvalida(v) => write!(f, "tasa_hebb debe ser > 0.0, recibido: {v}"),
            Self::MaxTrazosInvalido(v) => write!(f, "max_trazos debe ser >= 1, recibido: {v}"),
            Self::ValorNoFinito(ctx) => write!(f, "valor numérico no finito en {ctx}"),
            Self::EjemplosVacios => write!(f, "se requiere al menos un ejemplo"),
            Self::HijoDuplicado(id) => write!(f, "ya existe un hijo con id '{id}'"),
            Self::ModuloNoEncontrado(id) => write!(f, "módulo no encontrado: '{id}'"),
            Self::SecuenciaCorta(n) => {
                write!(f, "se requieren al menos 2 elementos para cascada, recibidos: {n}")
            }
            Self::DimensionIncompatible { esperada, recibida } => write!(
                f,
                "dimensión de prototipo incompatible: esperada {esperada}, recibida {recibida}"
            ),
            Self::IoError(msg) => write!(f, "error de E/S: {msg}"),
            Self::FormatoInvalido(msg) => write!(f, "formato .eng inválido: {msg}"),
            Self::CorrupcionDatos(msg) => write!(f, "corrupción de datos detectada: {msg}"),
        }
    }
}

impl std::error::Error for EngramaError {}

/// Valida que un escalar `f64` sea finito.
#[inline]
pub fn validar_finito(valor: f64, campo: &str) -> Result<f64, EngramaError> {
    if !valor.is_finite() {
        return Err(EngramaError::ValorNoFinito(campo.to_string()));
    }
    Ok(valor)
}

/// Salida polimórfica de un Módulo Engramático (discreta, continua o simbólica).
#[derive(Debug, Clone, PartialEq)]
pub enum Salida {
    Entero(i64),
    Real(f64),
    Texto(String),
}

impl Salida {
    /// Convierte la salida a `f64` cuando es numérica (usado en acoplamiento hijo -> padre).
    #[inline]
    pub fn como_f64(&self) -> Option<f64> {
        match self {
            Self::Entero(v) => Some(*v as f64),
            Self::Real(v) => Some(*v),
            Self::Texto(_) => None,
        }
    }

    /// Comparación consistente para refuerzo hebbiano (con tolerancia en modo continuo).
    #[inline]
    pub fn equivale_a(&self, otra: &Self, salida_continua: bool) -> bool {
        if salida_continua {
            if let (Some(a), Some(b)) = (self.como_f64(), otra.como_f64()) {
                return (a - b).abs() <= 1e-6;
            }
        }
        self == otra
    }

    /// Clave determinista para votación categórica en resonancia RBF y consenso de hijos.
    pub fn clave_clase(&self) -> String {
        match self {
            Self::Entero(v) => format!("i:{v}"),
            Self::Real(v) => format!("f:{:.6}", v),
            Self::Texto(s) => format!("s:{s}"),
        }
    }
}

impl From<i64> for Salida {
    fn from(v: i64) -> Self {
        Self::Entero(v)
    }
}

impl From<f64> for Salida {
    fn from(v: f64) -> Self {
        Self::Real(v)
    }
}

impl From<&str> for Salida {
    fn from(s: &str) -> Self {
        Self::Texto(s.to_string())
    }
}

impl From<String> for Salida {
    fn from(s: String) -> Self {
        Self::Texto(s)
    }
}

/// Colección de facetas que preserva estrictamente el orden de inserción (crítico para ψ).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Facetas {
    pares: Vec<(String, f64)>,
}

impl Facetas {
    pub fn nueva() -> Self {
        Self { pares: Vec::new() }
    }

    pub fn con_capacidad(cap: usize) -> Self {
        Self {
            pares: Vec::with_capacity(cap),
        }
    }

    pub fn desde_slice(valores: &[f64]) -> Result<Self, EngramaError> {
        let mut pares = Vec::with_capacity(valores.len());
        for (i, &v) in valores.iter().enumerate() {
            validar_finito(v, "estimulo")?;
            pares.push((format!("x{i}"), v));
        }
        Ok(Self { pares })
    }

    pub fn desde_pares(items: &[(&str, f64)]) -> Result<Self, EngramaError> {
        let mut f = Self::con_capacidad(items.len());
        for &(k, v) in items {
            f.insertar_o_actualizar(k, v)?;
        }
        Ok(f)
    }

    pub fn insertar_o_actualizar(
        &mut self,
        clave: impl Into<String>,
        valor: f64,
    ) -> Result<(), EngramaError> {
        let clave_str = clave.into();
        validar_finito(valor, &clave_str)?;
        if let Some((_, val_existente)) = self.pares.iter_mut().find(|(k, _)| k == &clave_str) {
            *val_existente = valor;
        } else {
            self.pares.push((clave_str, valor));
        }
        Ok(())
    }

    #[inline]
    pub fn obtener(&self, clave: &str) -> Option<f64> {
        self.pares.iter().find(|(k, _)| k == clave).map(|(_, v)| *v)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.pares.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pares.is_empty()
    }

    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, (String, f64)> {
        self.pares.iter()
    }

    #[inline]
    pub fn pares(&self) -> &[(String, f64)] {
        &self.pares
    }
}

/// Firma relacional 4D: s = (μ, δ, ν, ψ).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FirmaRelacional {
    pub energia_media: f64,
    pub disonancia: f64,
    pub pico_activacion: f64,
    pub asimetria_direccional: f64,
}

impl FirmaRelacional {
    #[inline]
    pub fn como_array(&self) -> [f64; 4] {
        [
            self.energia_media,
            self.disonancia,
            self.pico_activacion,
            self.asimetria_direccional,
        ]
    }
}

/// Modo de resonancia en la memoria hebbiana.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModoResonancia {
    Estricto,
    Rbf,
}

/// Métrica de distancia en el espacio de prototipos.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricaDistancia {
    Euclidiana,
    Coseno,
}

/// Estado final auditable de una decisión engramática.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EstadoDecision {
    SinInferencias,
    VetoOntologico,
    ResonanciaHebbiana,
    ResonanciaRbf,
    ConsensoHijos,
    Abstencion,
}

/// Sub-configuración geométrica de la unidad básica (`v6`).
#[derive(Debug, Clone)]
pub struct ConfigGeometria {
    pub metrica: MetricaDistancia,
    pub modo_resonancia: ModoResonancia,
    pub top_k_rbf: Option<usize>,
    pub incluir_facetas_en_prototipo: bool,
    pub sensible_al_orden: bool,
    pub salida_continua: bool,
}

/// Sub-configuración de plasticidad hebbiana y memoria (`v6`).
#[derive(Debug, Clone)]
pub struct ConfigPlasticidad {
    pub radio_resonancia: f64,
    pub radio_adaptativo: bool,
    pub radio_minimo: f64,
    pub tasa_hebb: f64,
    pub consolidar_prototipos: bool,
    pub homeostasis_sinaptica: bool,
    pub max_trazos: Option<usize>,
}

/// Sub-configuración de ejecución, dispersión e indexación (`v6`).
#[derive(Debug, Clone)]
pub struct ConfigEjecucion {
    pub umbral_activacion: f64,
    pub trazar: bool,
    pub usar_indice_ivf: bool,
    pub umbral_ivf: usize,
    pub ivf_n_probe: Option<usize>,
}

/// Resultado formal de 3 estados (Resonancia / VetoOntologico / Abstencion) con confianza (`v6`).
#[derive(Debug, Clone, PartialEq)]
pub struct ResultadoInferencia {
    pub salida: Option<Salida>,
    pub estado: EstadoDecision,
    pub confianza: f64,
    pub distancia_prototipo: Option<f64>,
    pub trazos_resonantes: usize,
    pub vetado: bool,
}

impl ResultadoInferencia {
    #[inline]
    pub fn es_resonante(&self) -> bool {
        self.salida.is_some() && !self.vetado
    }

    #[inline]
    pub fn es_ood(&self) -> bool {
        self.estado == EstadoDecision::Abstencion
    }

    #[inline]
    pub fn es_veto(&self) -> bool {
        self.vetado || self.estado == EstadoDecision::VetoOntologico
    }
}

/// Configuración de un Módulo Engramático (`v6` — compatible con `v3`/`v4`/`v5` + perfiles e IVF).
#[derive(Debug, Clone)]
pub struct ConfigEngrama {
    pub radio_resonancia: f64,
    pub umbral_activacion: f64,
    pub tasa_hebb: f64,
    pub sensible_al_orden: bool,
    pub consolidar_prototipos: bool,
    pub max_trazos: Option<usize>,
    pub radio_adaptativo: bool,
    pub radio_minimo: f64,
    pub modo_resonancia: ModoResonancia,
    pub salida_continua: bool,
    pub incluir_facetas_en_prototipo: bool,
    pub trazar: bool,
    pub top_k_rbf: Option<usize>,
    pub homeostasis_sinaptica: bool,
    pub metrica: MetricaDistancia,
    pub usar_indice_ivf: bool,
    pub umbral_ivf: usize,
    pub ivf_n_probe: Option<usize>,
    pub modo_residual: bool,
    pub escala_ood: f64,
}

impl Default for ConfigEngrama {
    fn default() -> Self {
        Self {
            radio_resonancia: 0.35,
            umbral_activacion: 0.0,
            tasa_hebb: 1.0,
            sensible_al_orden: true,
            consolidar_prototipos: true,
            max_trazos: None,
            radio_adaptativo: false,
            radio_minimo: 0.05,
            modo_resonancia: ModoResonancia::Estricto,
            salida_continua: false,
            incluir_facetas_en_prototipo: false,
            trazar: true,
            top_k_rbf: None,
            homeostasis_sinaptica: false,
            metrica: MetricaDistancia::Euclidiana,
            usar_indice_ivf: true,
            umbral_ivf: 256,
            ivf_n_probe: None,
            modo_residual: false,
            escala_ood: 0.5,
        }
    }
}

impl ConfigEngrama {
    /// Construye `ConfigEngrama` a partir de los 3 bloques ortogonales (`v6`).
    pub fn desde_bloques(
        geo: ConfigGeometria,
        plas: ConfigPlasticidad,
        ej: ConfigEjecucion,
    ) -> Self {
        Self {
            radio_resonancia: plas.radio_resonancia,
            umbral_activacion: ej.umbral_activacion,
            tasa_hebb: plas.tasa_hebb,
            sensible_al_orden: geo.sensible_al_orden,
            consolidar_prototipos: plas.consolidar_prototipos,
            max_trazos: plas.max_trazos,
            radio_adaptativo: plas.radio_adaptativo,
            radio_minimo: plas.radio_minimo,
            modo_resonancia: geo.modo_resonancia,
            salida_continua: geo.salida_continua,
            incluir_facetas_en_prototipo: geo.incluir_facetas_en_prototipo,
            trazar: ej.trazar,
            top_k_rbf: geo.top_k_rbf,
            homeostasis_sinaptica: plas.homeostasis_sinaptica,
            metrica: geo.metrica,
            usar_indice_ivf: ej.usar_indice_ivf,
            umbral_ivf: ej.umbral_ivf,
            ivf_n_probe: ej.ivf_n_probe,
            modo_residual: false,
            escala_ood: 0.5,
        }
    }

    pub fn geometria(&self) -> ConfigGeometria {
        ConfigGeometria {
            metrica: self.metrica,
            modo_resonancia: self.modo_resonancia,
            top_k_rbf: self.top_k_rbf,
            incluir_facetas_en_prototipo: self.incluir_facetas_en_prototipo,
            sensible_al_orden: self.sensible_al_orden,
            salida_continua: self.salida_continua,
        }
    }

    pub fn plasticidad(&self) -> ConfigPlasticidad {
        ConfigPlasticidad {
            radio_resonancia: self.radio_resonancia,
            radio_adaptativo: self.radio_adaptativo,
            radio_minimo: self.radio_minimo,
            tasa_hebb: self.tasa_hebb,
            consolidar_prototipos: self.consolidar_prototipos,
            homeostasis_sinaptica: self.homeostasis_sinaptica,
            max_trazos: self.max_trazos,
        }
    }

    pub fn ejecucion(&self) -> ConfigEjecucion {
        ConfigEjecucion {
            umbral_activacion: self.umbral_activacion,
            trazar: self.trazar,
            usar_indice_ivf: self.usar_indice_ivf,
            umbral_ivf: self.umbral_ivf,
            ivf_n_probe: self.ivf_n_probe,
        }
    }

    /// Perfil 1: lógica relacional, grafos, reglas y seguridad auditable (firma 4D pura).
    pub fn simbolico_relacional() -> Self {
        Self::default()
    }

    /// Perfil 2: tablas, señales fisiológicas y embeddings (RBF top-k + homeostasis + IVF).
    pub fn prototipico_rbf(radio_resonancia: f64) -> Self {
        Self {
            radio_resonancia,
            modo_resonancia: ModoResonancia::Rbf,
            top_k_rbf: Some(7),
            incluir_facetas_en_prototipo: true,
            consolidar_prototipos: true,
            homeostasis_sinaptica: true,
            trazar: false,
            usar_indice_ivf: true,
            umbral_ivf: 256,
            ..Self::default()
        }
    }

    /// Perfil 3: detección de anomalías / Zero-Day en edge con abstención calibrada.
    pub fn edge_one_class(radio_resonancia: f64) -> Self {
        Self {
            radio_resonancia,
            modo_resonancia: ModoResonancia::Estricto,
            incluir_facetas_en_prototipo: true,
            consolidar_prototipos: true,
            trazar: false,
            usar_indice_ivf: true,
            umbral_ivf: 256,
            ..Self::default()
        }
    }

    /// Perfil 4: regresión continua con extrapolación en colas (Residual Engrama + compuerta OOD suave).
    pub fn regresion_residual(radio_resonancia: f64) -> Self {
        Self {
            radio_resonancia,
            modo_resonancia: ModoResonancia::Rbf,
            top_k_rbf: Some(15),
            salida_continua: true,
            modo_residual: true,
            escala_ood: 0.5,
            incluir_facetas_en_prototipo: true,
            consolidar_prototipos: true,
            homeostasis_sinaptica: true,
            trazar: false,
            usar_indice_ivf: true,
            umbral_ivf: 256,
            ..Self::default()
        }
    }

    pub fn validar(&self) -> Result<(), EngramaError> {
        if !self.radio_resonancia.is_finite() || self.radio_resonancia < 0.0 {
            return Err(EngramaError::RadioInvalido(self.radio_resonancia));
        }
        if !self.umbral_activacion.is_finite()
            || self.umbral_activacion < 0.0
            || self.umbral_activacion > 1.0
        {
            return Err(EngramaError::UmbralInvalido(self.umbral_activacion));
        }
        if !self.tasa_hebb.is_finite() || self.tasa_hebb <= 0.0 {
            return Err(EngramaError::TasaHebbInvalida(self.tasa_hebb));
        }
        if let Some(m) = self.max_trazos {
            if m < 1 {
                return Err(EngramaError::MaxTrazosInvalido(m));
            }
        }
        if !self.radio_minimo.is_finite() || self.radio_minimo < 0.0 {
            return Err(EngramaError::RadioInvalido(self.radio_minimo));
        }
        Ok(())
    }
}

/// Traza auditable completa de una inferencia (incluye sub-árbol fractal si aplica).
#[derive(Debug, Clone)]
pub struct TrazaEngramatica {
    pub engrama_id: String,
    pub contexto: Option<String>,
    pub facetas_expuestas: Facetas,
    pub invariantes_ok: bool,
    pub invariante_violada: Option<String>,
    pub motivo_veto: Option<String>,
    pub firma_relacional: FirmaRelacional,
    pub estado_decision: EstadoDecision,
    pub vetado: bool,
    pub distancia_prototipo: Option<f64>,
    pub peso_sinaptico: Option<f64>,
    pub salida: Option<Salida>,
    pub operaciones_activas: usize,
    pub trazos_resonantes: usize,
    pub hijos_despiertos: Option<Vec<String>>,
    pub hijos_dormidos: Option<Vec<String>>,
    pub sparsity_jerarquica: Option<f64>,
    pub trazas_hijos: Vec<(String, TrazaEngramatica)>,
}

