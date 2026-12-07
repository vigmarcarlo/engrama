//! Implementación del Módulo Engramático v6 en Rust puro (memoria contigua + IndiceIVF exacto + jerarquía fractal).

use std::collections::BTreeMap;

use crate::indice::{l2_dist_sq, IndiceIVF};
use crate::invariantes::{Invariante, MotorInvariantes};
use crate::metrica::{ModeloBaseLineal, ProyectorMahalanobis};
use crate::tipos::{
    validar_finito, ConfigEngrama, EngramaError, EstadoDecision, Facetas, FirmaRelacional,
    MetricaDistancia, ModoResonancia, ResultadoInferencia, Salida, TrazaEngramatica,
};

/// Entrada flexible para hojas (`Slice` / `Facetas`) o jerarquías fractales (`PorHijo`).
#[derive(Debug, Clone)]
pub enum Estimulo {
    Vacio,
    Slice(Vec<f64>),
    Facetas(Facetas),
    PorHijo {
        hijos: Vec<(String, Estimulo)>,
        extras: Facetas,
    },
}

impl Estimulo {
    pub fn desde_slice(vals: &[f64]) -> Self {
        Self::Slice(vals.to_vec())
    }

    pub fn desde_pares(items: &[(&str, f64)]) -> Result<Self, EngramaError> {
        Ok(Self::Facetas(Facetas::desde_pares(items)?))
    }

    pub fn por_hijo(hijos: Vec<(&str, Estimulo)>) -> Self {
        Self::PorHijo {
            hijos: hijos
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
            extras: Facetas::nueva(),
        }
    }
}

/// Almacenamiento contiguo row-major (`K * dim`) de trazos hebbianos para un contexto,
/// con normas precalculadas e índice IVF exacto opcional (`v6`).
#[derive(Debug, Clone, Default)]
pub(crate) struct MemoriaContexto {
    pub(crate) dim: usize,
    pub(crate) datos: Vec<f64>,
    pub(crate) normas: Vec<f64>,
    pub(crate) salidas: Vec<Salida>,
    pub(crate) pesos: Vec<f64>,
    pub(crate) radios: Vec<f64>,
    pub(crate) orden: Vec<u64>,
    pub(crate) base_preds: Vec<f64>,
    pub(crate) indice: Option<IndiceIVF>,
}

impl MemoriaContexto {
    #[inline]
    pub(crate) fn norma_l2(v: &[f64]) -> f64 {
        let mut acc = 0.0f64;
        for &x in v {
            acc += x * x;
        }
        acc.sqrt()
    }

    #[inline]
    fn len(&self) -> usize {
        self.salidas.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.salidas.is_empty()
    }

    #[inline]
    fn prototipo(&self, idx: usize) -> &[f64] {
        let inicio = idx * self.dim;
        &self.datos[inicio..inicio + self.dim]
    }

    #[inline]
    fn prototipo_mut(&mut self, idx: usize) -> &mut [f64] {
        let inicio = idx * self.dim;
        &mut self.datos[inicio..inicio + self.dim]
    }

    fn agregar(
        &mut self,
        prototipo: &[f64],
        salida: Salida,
        peso: f64,
        radio: f64,
        seq_id: u64,
        base_pred: f64,
        usar_ivf: bool,
        umbral_ivf: usize,
        metrica: MetricaDistancia,
    ) -> Result<(), EngramaError> {
        if self.dim == 0 {
            self.dim = prototipo.len();
        } else if self.dim != prototipo.len() {
            return Err(EngramaError::DimensionIncompatible {
                esperada: self.dim,
                recibida: prototipo.len(),
            });
        }
        let idx = self.salidas.len();
        let norma = Self::norma_l2(prototipo);
        self.datos.extend_from_slice(prototipo);
        self.normas.push(norma);
        self.salidas.push(salida);
        self.pesos.push(peso);
        self.radios.push(radio);
        self.orden.push(seq_id);
        self.base_preds.push(base_pred);

        if usar_ivf {
            if let Some(ref mut ind) = self.indice {
                if ind.metrica() == metrica {
                    ind.insertar(idx, prototipo, norma, &self.datos, &self.normas);
                } else {
                    self.indice = Some(IndiceIVF::construir(
                        &self.datos,
                        &self.normas,
                        self.dim,
                        self.salidas.len(),
                        metrica,
                    ));
                }
            } else if self.salidas.len() >= umbral_ivf.max(16) {
                self.indice = Some(IndiceIVF::construir(
                    &self.datos,
                    &self.normas,
                    self.dim,
                    self.salidas.len(),
                    metrica,
                ));
            }
        }
        Ok(())
    }

    fn actualizar_prototipo_consolidado(&mut self, idx: usize) {
        let inicio = idx * self.dim;
        let norma = Self::norma_l2(&self.datos[inicio..inicio + self.dim]);
        self.normas[idx] = norma;
        if let Some(ref mut ind) = self.indice {
            let proto = &self.datos[inicio..inicio + self.dim];
            ind.actualizar_punto(idx, proto, norma);
        }
    }

    pub(crate) fn reconstruir_indice(&mut self, metrica: MetricaDistancia, umbral_ivf: usize) {
        if self.salidas.len() >= umbral_ivf.max(16) && self.dim > 0 {
            self.indice = Some(IndiceIVF::construir(
                &self.datos,
                &self.normas,
                self.dim,
                self.salidas.len(),
                metrica,
            ));
        } else {
            self.indice = None;
        }
    }

    fn eliminar_indice(&mut self, idx: usize) {
        let inicio = idx * self.dim;
        self.datos.drain(inicio..inicio + self.dim);
        self.normas.remove(idx);
        self.salidas.remove(idx);
        self.pesos.remove(idx);
        self.radios.remove(idx);
        self.orden.remove(idx);
        self.base_preds.remove(idx);
        self.indice = None;
        if self.salidas.is_empty() {
            self.dim = 0;
        }
    }

    /// Distancia según la métrica configurada (Euclidiana L2 o Coseno), amigable a SIMD.
    #[inline]
    fn distancia(a: &[f64], b: &[f64], metrica: MetricaDistancia) -> f64 {
        match metrica {
            MetricaDistancia::Euclidiana => l2_dist_sq(a, b).sqrt(),
            MetricaDistancia::Coseno => {
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for (&x, &y) in a.iter().zip(b.iter()) {
                    dot += x * y;
                    na += x * x;
                    nb += y * y;
                }
                let denom = (na * nb).sqrt();
                if denom <= 1e-12 {
                    1.0
                } else {
                    (1.0 - (dot / denom).clamp(-1.0, 1.0)).max(0.0)
                }
            }
        }
    }

    /// Vecino más cercano (usa `IndiceIVF` si está disponible y coincide en métrica).
    fn buscar_cercano(
        &self,
        clave: &[f64],
        metrica: MetricaDistancia,
        usar_ivf: bool,
        n_probe: Option<usize>,
    ) -> Result<Option<(usize, f64, usize)>, EngramaError> {
        let n = self.len();
        if n == 0 {
            return Ok(None);
        }
        if self.dim != clave.len() {
            return Err(EngramaError::DimensionIncompatible {
                esperada: self.dim,
                recibida: clave.len(),
            });
        }

        if usar_ivf {
            if let Some(ref ind) = self.indice {
                if ind.metrica() == metrica {
                    let (idx, dist, comps) = ind.buscar_cercano_exacto(
                        clave,
                        &self.datos,
                        &self.normas,
                        &self.pesos,
                        &self.orden,
                        n_probe,
                    );
                    return Ok(Some((idx, dist, comps)));
                }
            }
        }

        let mut mejor_idx = 0usize;
        if metrica == MetricaDistancia::Euclidiana {
            let mut mejor_d2 = f64::INFINITY;
            for i in 0..n {
                let d2 = l2_dist_sq(self.prototipo(i), clave);
                if d2 + 1e-12 < mejor_d2 {
                    mejor_d2 = d2;
                    mejor_idx = i;
                } else if (d2.sqrt() - mejor_d2.sqrt()).abs() <= 1e-12 {
                    let p_curr = self.pesos[i];
                    let p_best = self.pesos[mejor_idx];
                    if p_curr > p_best
                        || ((p_curr - p_best).abs() <= 1e-12 && self.orden[i] > self.orden[mejor_idx])
                    {
                        mejor_idx = i;
                        mejor_d2 = d2;
                    }
                }
            }
            return Ok(Some((mejor_idx, mejor_d2.sqrt(), n)));
        }

        let mut mejor_dist = f64::INFINITY;
        for i in 0..n {
            let d = Self::distancia(self.prototipo(i), clave, metrica);
            if d + 1e-12 < mejor_dist {
                mejor_dist = d;
                mejor_idx = i;
            } else if (d - mejor_dist).abs() <= 1e-12 {
                let p_curr = self.pesos[i];
                let p_best = self.pesos[mejor_idx];
                if p_curr > p_best
                    || ((p_curr - p_best).abs() <= 1e-12 && self.orden[i] > self.orden[mejor_idx])
                {
                    mejor_idx = i;
                }
            }
        }
        Ok(Some((mejor_idx, mejor_dist, n)))
    }
}

/// Módulo Engramático v6: unidad relacional, fractal, indexada y auditable en Rust puro.
pub struct Engrama {
    pub id: String,
    pub facetas: Facetas,
    pub orientaciones: BTreeMap<String, Facetas>,
    pub motor_invariantes: MotorInvariantes,
    pub config: ConfigEngrama,
    pub hijos: Vec<Engrama>,
    pub proyector: Option<ProyectorMahalanobis>,
    pub modelo_base: Option<ModeloBaseLineal>,

    pub(crate) memorias: BTreeMap<Option<String>, MemoriaContexto>,
    pub(crate) contador_trazos: u64,
    ultima_traza: Option<TrazaEngramatica>,
}

impl Engrama {
    pub fn nuevo(id: impl Into<String>, config: ConfigEngrama) -> Result<Self, EngramaError> {
        config.validar()?;
        Ok(Self {
            id: id.into(),
            facetas: Facetas::nueva(),
            orientaciones: BTreeMap::new(),
            motor_invariantes: MotorInvariantes::nuevo(),
            config,
            hijos: Vec::new(),
            proyector: None,
            modelo_base: None,
            memorias: BTreeMap::new(),
            contador_trazos: 0,
            ultima_traza: None,
        })
    }

    pub fn con_defecto(id: impl Into<String>) -> Self {
        Self::nuevo(id, ConfigEngrama::default()).expect("configuración por defecto válida")
    }

    pub fn definir_facetas(&mut self, facetas: Facetas) {
        self.facetas = facetas;
    }

    pub fn agregar_invariante(&mut self, invariante: Invariante) {
        self.motor_invariantes.agregar(invariante);
    }

    pub fn registrar_orientacion(&mut self, contexto: impl Into<String>, mascara: Facetas) {
        self.orientaciones.insert(contexto.into(), mascara);
    }

    #[inline]
    pub fn es_hoja(&self) -> bool {
        self.hijos.is_empty()
    }

    pub fn agregar_hijo(&mut self, hijo: Engrama) -> Result<(), EngramaError> {
        if self.hijos.iter().any(|h| h.id == hijo.id) {
            return Err(EngramaError::HijoDuplicado(hijo.id));
        }
        self.hijos.push(hijo);
        Ok(())
    }

    pub fn obtener_hijo_mut(&mut self, hijo_id: &str) -> Option<&mut Engrama> {
        self.hijos.iter_mut().find(|h| h.id == hijo_id)
    }

    pub fn contar_nodos_subarbol(&self) -> usize {
        1 + self
            .hijos
            .iter()
            .map(Engrama::contar_nodos_subarbol)
            .sum::<usize>()
    }

    pub fn total_trazos(&self) -> usize {
        self.memorias.values().map(MemoriaContexto::len).sum()
    }

    pub fn radios_trazos(&self, contexto: Option<&str>) -> Vec<f64> {
        let clave = contexto.map(str::to_string);
        self.memorias
            .get(&clave)
            .map(|m| m.radios.clone())
            .unwrap_or_default()
    }

    pub fn pesos_trazos(&self, contexto: Option<&str>) -> Vec<f64> {
        let clave = contexto.map(str::to_string);
        self.memorias
            .get(&clave)
            .map(|m| m.pesos.clone())
            .unwrap_or_default()
    }

    pub fn limpiar_traza(&mut self) {
        self.ultima_traza = None;
        for h in &mut self.hijos {
            h.limpiar_traza();
        }
    }

    pub fn explicar(&self) -> Option<&TrazaEngramatica> {
        self.ultima_traza.as_ref()
    }

    /// Reconstruye explícitamente los índices IVF de todas las memorias contextuales.
    pub fn reconstruir_indices(&mut self) {
        if self.config.usar_indice_ivf {
            for mem in self.memorias.values_mut() {
                mem.reconstruir_indice(self.config.metrica, self.config.umbral_ivf);
            }
        } else {
            for mem in self.memorias.values_mut() {
                mem.indice = None;
            }
        }
    }

    /// Número de macro-clústeres IVF activos en el contexto indicado (0 si usa escaneo lineal).
    pub fn num_clusters_ivf(&self, contexto: Option<&str>) -> usize {
        let clave = contexto.map(str::to_string);
        self.memorias
            .get(&clave)
            .and_then(|m| m.indice.as_ref())
            .map(|ind| ind.num_clusters())
            .unwrap_or(0)
    }

    /// Ajusta un proyector Mahalanobis regularizado (descorrelación + efectos parciales) sobre `datos`.
    pub fn ajustar_proyector_mahalanobis(
        &mut self,
        datos: &[f64],
        dim: usize,
        objetivos: Option<&[Salida]>,
        lambda_cov: f64,
        piso_isotropico: f64,
    ) -> Result<(), EngramaError> {
        let proj = ProyectorMahalanobis::ajustar(
            datos,
            dim,
            objetivos,
            self.config.salida_continua,
            lambda_cov,
            piso_isotropico,
        )?;
        self.proyector = Some(proj);
        Ok(())
    }

    /// Ajusta la tendencia base lineal regularizada (Ridge) para el modo *Residual Engrama*.
    pub fn ajustar_base_lineal(
        &mut self,
        datos: &[f64],
        dim: usize,
        y: &[f64],
        lambda_ridge: f64,
    ) -> Result<(), EngramaError> {
        let base = ModeloBaseLineal::ajustar(datos, dim, y, lambda_ridge)?;
        self.modelo_base = Some(base);
        Ok(())
    }

    /// Entrenamiento completo en 1 pasada para regresión residual con Mahalanobis + compuerta OOD.
    pub fn ajustar_regresion_completa(
        &mut self,
        datos: &[f64],
        dim: usize,
        y: &[f64],
        lambda_cov: f64,
        piso_isotropico: f64,
        lambda_ridge: f64,
        contexto: Option<&str>,
    ) -> Result<(), EngramaError> {
        let salidas: Vec<Salida> = y.iter().map(|&v| Salida::Real(v)).collect();
        self.ajustar_proyector_mahalanobis(datos, dim, Some(&salidas), lambda_cov, piso_isotropico)?;
        self.ajustar_base_lineal(datos, dim, y, lambda_ridge)?;
        self.config.salida_continua = true;
        self.config.modo_residual = true;
        let n = y.len();
        for i in 0..n {
            let fila = &datos[i * dim..(i + 1) * dim];
            self.aprender_slice(fila, y[i], contexto)?;
        }
        Ok(())
    }

    #[inline]
    fn puede_fast_path_slice(&self, contexto: Option<&str>) -> bool {
        self.es_hoja()
            && self.facetas.is_empty()
            && self.motor_invariantes.is_empty()
            && self.config.umbral_activacion == 0.0
            && match contexto {
                None => true,
                Some(ctx) => !self.orientaciones.contains_key(ctx),
            }
    }

    /// Firma relacional 4D directa sobre `&[f64]` sin asignar `String`s (paridad bit-a-bit).
    pub fn calcular_firma_relacional_slice(
        valores: &[f64],
        sensible_al_orden: bool,
    ) -> FirmaRelacional {
        let m = valores.len();
        if m == 0 {
            return FirmaRelacional::default();
        }
        if m == 1 {
            let u0 = valores[0];
            return FirmaRelacional {
                energia_media: u0,
                disonancia: 0.0,
                pico_activacion: u0.abs(),
                asimetria_direccional: 0.0,
            };
        }
        if m == 2 {
            let u0 = valores[0];
            let u1 = valores[1];
            return FirmaRelacional {
                energia_media: 0.5 * (u0 + u1),
                disonancia: (u0 - u1).abs(),
                pico_activacion: u0.abs().max(u1.abs()),
                asimetria_direccional: if sensible_al_orden { u0 - u1 } else { 0.0 },
            };
        }

        let mut suma = 0.0f64;
        let mut pico = 0.0f64;
        let mut vals = Vec::with_capacity(m);
        for &v in valores {
            suma += v;
            let av = v.abs();
            if av > pico {
                pico = av;
            }
            vals.push(v);
        }
        let mf = m as f64;
        let mu = suma / mf;
        let num_pares = mf * (mf - 1.0) * 0.5;

        let psi = if sensible_al_orden {
            let mut acc_psi = 0.0f64;
            for (i, &v) in vals.iter().enumerate() {
                let coef = (mf - 1.0) - 2.0 * (i as f64);
                acc_psi += coef * v;
            }
            acc_psi / num_pares
        } else {
            0.0
        };

        vals.sort_by(|a, b| a.total_cmp(b));
        let mut acc_delta = 0.0f64;
        for (i, &v) in vals.iter().enumerate() {
            let coef = 2.0 * (i as f64) - (mf - 1.0);
            acc_delta += coef * v;
        }
        let delta = acc_delta / num_pares;

        FirmaRelacional {
            energia_media: mu,
            disonancia: delta,
            pico_activacion: pico,
            asimetria_direccional: psi,
        }
    }

    fn construir_vector_clave_slice(&self, valores: &[f64]) -> (FirmaRelacional, Vec<f64>) {
        if let Some(ref proj) = self.proyector {
            if valores.len() == proj.dim {
                let z = proj.proyectar(valores);
                let firma = Self::calcular_firma_relacional_slice(&z, self.config.sensible_al_orden);
                let arr = firma.como_array();
                if !self.config.incluir_facetas_en_prototipo || z.is_empty() {
                    return (firma, arr.to_vec());
                }
                let mut clave = Vec::with_capacity(z.len() + 4);
                clave.extend_from_slice(&z);
                clave.extend_from_slice(&arr);
                return (firma, clave);
            }
        }
        let firma = Self::calcular_firma_relacional_slice(valores, self.config.sensible_al_orden);
        let arr = firma.como_array();
        if !self.config.incluir_facetas_en_prototipo || valores.is_empty() {
            return (firma, arr.to_vec());
        }
        let mut clave = Vec::with_capacity(valores.len() + 4);
        clave.extend_from_slice(valores);
        clave.extend_from_slice(&arr);
        (firma, clave)
    }

    /// Calcula la firma relacional 4D: s = (μ, δ, ν, ψ).
    /// Complejidad: O(1) para m <= 2; O(m log m) para δ y O(m) para ψ en m > 2.
    pub fn calcular_firma_relacional(
        facetas: &Facetas,
        sensible_al_orden: bool,
    ) -> FirmaRelacional {
        let m = facetas.len();
        if m == 0 {
            return FirmaRelacional::default();
        }
        let pares = facetas.pares();
        if m == 1 {
            let u0 = pares[0].1;
            return FirmaRelacional {
                energia_media: u0,
                disonancia: 0.0,
                pico_activacion: u0.abs(),
                asimetria_direccional: 0.0,
            };
        }
        if m == 2 {
            let u0 = pares[0].1;
            let u1 = pares[1].1;
            return FirmaRelacional {
                energia_media: 0.5 * (u0 + u1),
                disonancia: (u0 - u1).abs(),
                pico_activacion: u0.abs().max(u1.abs()),
                asimetria_direccional: if sensible_al_orden { u0 - u1 } else { 0.0 },
            };
        }

        let mut suma = 0.0f64;
        let mut pico = 0.0f64;
        let mut vals = Vec::with_capacity(m);
        for &(_, v) in pares {
            suma += v;
            let av = v.abs();
            if av > pico {
                pico = av;
            }
            vals.push(v);
        }
        let mf = m as f64;
        let mu = suma / mf;
        let num_pares = mf * (mf - 1.0) * 0.5;

        let psi = if sensible_al_orden {
            let mut acc_psi = 0.0f64;
            for (i, &v) in vals.iter().enumerate() {
                let coef = (mf - 1.0) - 2.0 * (i as f64);
                acc_psi += coef * v;
            }
            acc_psi / num_pares
        } else {
            0.0
        };

        vals.sort_by(|a, b| a.total_cmp(b));
        let mut acc_delta = 0.0f64;
        for (i, &v) in vals.iter().enumerate() {
            let coef = 2.0 * (i as f64) - (mf - 1.0);
            acc_delta += coef * v;
        }
        let delta = acc_delta / num_pares;

        FirmaRelacional {
            energia_media: mu,
            disonancia: delta,
            pico_activacion: pico,
            asimetria_direccional: psi,
        }
    }

    fn construir_vector_clave(&self, expuestas: &Facetas) -> (FirmaRelacional, Vec<f64>) {
        let firma = Self::calcular_firma_relacional(expuestas, self.config.sensible_al_orden);
        let arr = firma.como_array();
        if !self.config.incluir_facetas_en_prototipo || expuestas.is_empty() {
            return (firma, arr.to_vec());
        }
        let mut clave = Vec::with_capacity(expuestas.len() + 4);
        for &(_, v) in expuestas.pares() {
            clave.push(v);
        }
        clave.extend_from_slice(&arr);
        (firma, clave)
    }

    /// Combina facetas intrínsecas con estímulos externos y aplica rotación contextual α(c).
    pub fn rotar_contexto(
        &self,
        estimulos: Option<&Facetas>,
        contexto: Option<&str>,
    ) -> Result<Facetas, EngramaError> {
        let mut combinadas = self.facetas.clone();
        if let Some(est) = estimulos {
            for (k, v) in est.iter() {
                combinadas.insertar_o_actualizar(k.as_str(), *v)?;
            }
        }

        let Some(ctx) = contexto else {
            return Ok(if 1.0 > self.config.umbral_activacion || self.config.umbral_activacion == 0.0 {
                combinadas
            } else {
                Facetas::nueva()
            });
        };

        let Some(mascara) = self.orientaciones.get(ctx) else {
            return Ok(if 1.0 > self.config.umbral_activacion || self.config.umbral_activacion == 0.0 {
                combinadas
            } else {
                Facetas::nueva()
            });
        };

        let tau = self.config.umbral_activacion;
        let mut expuestas = Facetas::con_capacidad(combinadas.len());
        for (k, v) in combinadas.iter() {
            let alpha = mascara.obtener(k).unwrap_or(0.0);
            if alpha > tau {
                expuestas.insertar_o_actualizar(k.as_str(), alpha * (*v))?;
            }
        }
        Ok(expuestas)
    }

    /// Descubre automáticamente la máscara de orientación α(c) mediante η² (varianza explicada).
    pub fn aprender_orientacion(
        &mut self,
        contexto: impl Into<String>,
        ejemplos: &[(Facetas, Salida)],
        umbral_relevancia: f64,
    ) -> Result<Facetas, EngramaError> {
        if ejemplos.is_empty() {
            return Err(EngramaError::EjemplosVacios);
        }
        if !umbral_relevancia.is_finite() || !(0.0..=1.0).contains(&umbral_relevancia) {
            return Err(EngramaError::UmbralInvalido(umbral_relevancia));
        }

        let mut filas: Vec<Facetas> = Vec::with_capacity(ejemplos.len());
        let mut claves_clase: Vec<String> = Vec::with_capacity(ejemplos.len());
        let mut todas_claves: Vec<String> = Vec::new();

        for (est, y) in ejemplos {
            let mut comb = self.facetas.clone();
            for (k, v) in est.iter() {
                comb.insertar_o_actualizar(k.as_str(), *v)?;
            }
            for (k, _) in comb.iter() {
                if !todas_claves.iter().any(|x| x == k) {
                    todas_claves.push(k.clone());
                }
            }
            filas.push(comb);
            claves_clase.push(y.clave_clase());
        }

        let mut clases_unicas: Vec<String> = Vec::new();
        for c in &claves_clase {
            if !clases_unicas.iter().any(|x| x == c) {
                clases_unicas.push(c.clone());
            }
        }

        let n = filas.len() as f64;
        let mut scores: Vec<(String, f64)> = Vec::with_capacity(todas_claves.len());
        let mut max_score = 0.0f64;

        for k in &todas_claves {
            let vals: Vec<f64> = filas.iter().map(|f| f.obtener(k).unwrap_or(0.0)).collect();
            let sc = if clases_unicas.len() >= 2 {
                let media = vals.iter().sum::<f64>() / n;
                let var_total = vals.iter().map(|&v| (v - media).powi(2)).sum::<f64>() / n;
                if var_total <= 1e-12 {
                    0.0
                } else {
                    let mut var_entre = 0.0f64;
                    for cu in &clases_unicas {
                        let mut sum_c = 0.0f64;
                        let mut cnt_c = 0usize;
                        for (i, c_val) in claves_clase.iter().enumerate() {
                            if c_val == cu {
                                sum_c += vals[i];
                                cnt_c += 1;
                            }
                        }
                        if cnt_c > 0 {
                            let media_c = sum_c / (cnt_c as f64);
                            var_entre += ((cnt_c as f64) / n) * (media_c - media).powi(2);
                        }
                    }
                    var_entre / var_total
                }
            } else {
                vals.iter().map(|v| v.abs()).sum::<f64>() / n
            };
            if sc > max_score {
                max_score = sc;
            }
            scores.push((k.clone(), sc));
        }

        let mut mascara = Facetas::nueva();
        if max_score > 1e-9 {
            for (k, sc) in scores {
                let norm = sc / max_score;
                if norm >= umbral_relevancia {
                    let redondeado = (norm * 10_000.0).round() / 10_000.0;
                    mascara.insertar_o_actualizar(k, redondeado)?;
                }
            }
        }

        self.orientaciones.insert(contexto.into(), mascara.clone());
        Ok(mascara)
    }

    fn seleccionar_hijos_activos(&self, contexto: Option<&str>) -> (Vec<usize>, Vec<String>, Vec<String>) {
        let Some(ctx) = contexto else {
            let idxs: Vec<usize> = (0..self.hijos.len()).collect();
            let nombres: Vec<String> = self.hijos.iter().map(|h| h.id.clone()).collect();
            return (idxs, nombres, Vec::new());
        };
        let Some(mascara) = self.orientaciones.get(ctx) else {
            let idxs: Vec<usize> = (0..self.hijos.len()).collect();
            let nombres: Vec<String> = self.hijos.iter().map(|h| h.id.clone()).collect();
            return (idxs, nombres, Vec::new());
        };

        let tau = self.config.umbral_activacion;
        let mut idxs = Vec::new();
        let mut despiertos = Vec::new();
        let mut dormidos = Vec::new();
        for (i, h) in self.hijos.iter().enumerate() {
            if mascara.obtener(&h.id).unwrap_or(0.0) > tau {
                idxs.push(i);
                despiertos.push(h.id.clone());
            } else {
                dormidos.push(h.id.clone());
            }
        }
        (idxs, despiertos, dormidos)
    }

    fn extraer_estimulo_para_hijo<'a>(estimulo: &'a Estimulo, hijo_id: &str) -> &'a Estimulo {
        if let Estimulo::PorHijo { hijos, .. } = estimulo {
            if let Some((_, est_h)) = hijos.iter().find(|(k, _)| k == hijo_id) {
                return est_h;
            }
        }
        estimulo
    }

    fn normalizar_estimulo_hoja(estimulo: &Estimulo) -> Result<Option<Facetas>, EngramaError> {
        match estimulo {
            Estimulo::Vacio => Ok(None),
            Estimulo::Slice(vals) => Ok(Some(Facetas::desde_slice(vals)?)),
            Estimulo::Facetas(f) => {
                for (k, v) in f.iter() {
                    validar_finito(*v, k)?;
                }
                Ok(Some(f.clone()))
            }
            Estimulo::PorHijo { extras, .. } => {
                if extras.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(extras.clone()))
                }
            }
        }
    }

    fn evaluar_hijos(
        &mut self,
        estimulo: &Estimulo,
        contexto: Option<&str>,
    ) -> Result<(Facetas, Vec<String>, Vec<String>, Vec<(String, TrazaEngramatica)>, usize, usize), EngramaError> {
        let (idxs, despiertos, dormidos) = self.seleccionar_hijos_activos(contexto);
        let mut facetas_comb = Facetas::nueva();
        if let Estimulo::PorHijo { extras, .. } = estimulo {
            for (k, v) in extras.iter() {
                facetas_comb.insertar_o_actualizar(k.as_str(), *v)?;
            }
        }

        let mut trazas_hijos = Vec::new();
        let mut ops_hijos = 0usize;
        let mut nodos_ejecutados = 1usize;

        for idx in idxs {
            let hijo_id = self.hijos[idx].id.clone();
            let est_h = Self::extraer_estimulo_para_hijo(estimulo, &hijo_id);
            let res_h = self.hijos[idx].inferir(est_h, contexto)?;

            if let Some(traza) = self.hijos[idx].explicar().cloned() {
                ops_hijos += traza.operaciones_activas;
                if let Some(sp) = traza.sparsity_jerarquica {
                    nodos_ejecutados += (sp * (self.hijos[idx].contar_nodos_subarbol() as f64)).round() as usize;
                } else {
                    nodos_ejecutados += 1;
                }
                if self.config.trazar {
                    trazas_hijos.push((hijo_id.clone(), traza));
                }
            } else {
                nodos_ejecutados += 1;
            }

            if let Some(salida_h) = res_h {
                if let Some(val_num) = salida_h.como_f64() {
                    facetas_comb.insertar_o_actualizar(hijo_id, val_num)?;
                }
            }
        }

        Ok((
            facetas_comb,
            despiertos,
            dormidos,
            trazas_hijos,
            ops_hijos,
            nodos_ejecutados,
        ))
    }

    /// Plasticidad Hebbiana Local (One-Shot Binding) con radio adaptativo, consolidación y poda.
    pub fn aprender(
        &mut self,
        estimulo: &Estimulo,
        salida_objetivo: impl Into<Salida>,
        contexto: Option<&str>,
    ) -> Result<(), EngramaError> {
        let salida_obj = salida_objetivo.into();
        let facetas_est = if !self.es_hoja() {
            let (f, _, _, _, _, _) = self.evaluar_hijos(estimulo, contexto)?;
            Some(f)
        } else {
            Self::normalizar_estimulo_hoja(estimulo)?
        };

        let expuestas = self.rotar_contexto(facetas_est.as_ref(), contexto)?;
        let (_, clave) = self.construir_vector_clave(&expuestas);
        let ctx_key = contexto.map(str::to_string);

        // Adaptación de radios por conflicto (estilo RCE / ART)
        let metrica = self.config.metrica;
        let mut radio_nuevo = self.config.radio_resonancia;
        if self.config.radio_adaptativo {
            if let Some(mem) = self.memorias.get_mut(&ctx_key) {
                if !mem.is_empty() && mem.dim == clave.len() {
                    let mut dist_enemigo_min = f64::INFINITY;
                    for i in 0..mem.len() {
                        if !mem.salidas[i].equivale_a(&salida_obj, self.config.salida_continua) {
                            let d = MemoriaContexto::distancia(mem.prototipo(i), &clave, metrica);
                            if d < dist_enemigo_min {
                                dist_enemigo_min = d;
                            }
                            if d <= mem.radios[i] {
                                mem.radios[i] = self.config.radio_minimo.max(0.95 * d);
                            }
                        }
                    }
                    if dist_enemigo_min.is_finite() {
                        radio_nuevo = self
                            .config
                            .radio_resonancia
                            .min(self.config.radio_minimo.max(0.95 * dist_enemigo_min));
                    }
                }
            }
        }

        let mem = self.memorias.entry(ctx_key).or_default();
        if let Some((mejor_idx, mejor_dist, _)) = mem.buscar_cercano(
            &clave,
            metrica,
            self.config.usar_indice_ivf,
            self.config.ivf_n_probe,
        )? {
            let radio_ef = if self.config.radio_adaptativo {
                mem.radios[mejor_idx]
            } else {
                self.config.radio_resonancia
            };
            if mejor_dist <= radio_ef
                && mem.salidas[mejor_idx].equivale_a(&salida_obj, self.config.salida_continua)
            {
                let peso_viejo = mem.pesos[mejor_idx];
                let nuevo_peso = peso_viejo + self.config.tasa_hebb;
                if self.config.consolidar_prototipos && mejor_dist > 0.0 {
                    let tasa = self.config.tasa_hebb;
                    let proto = mem.prototipo_mut(mejor_idx);
                    for (p, &c) in proto.iter_mut().zip(clave.iter()) {
                        *p = (peso_viejo * (*p) + tasa * c) / nuevo_peso;
                    }
                    mem.actualizar_prototipo_consolidado(mejor_idx);
                }
                mem.pesos[mejor_idx] = nuevo_peso;
                return Ok(());
            }
        }

        self.contador_trazos += 1;
        mem.agregar(
            &clave,
            salida_obj,
            self.config.tasa_hebb,
            radio_nuevo,
            self.contador_trazos,
            0.0,
            self.config.usar_indice_ivf,
            self.config.umbral_ivf,
            metrica,
        )?;

        if let Some(limite) = self.config.max_trazos {
            if self.total_trazos() > limite {
                self.podar_excedente(limite);
            }
        }
        Ok(())
    }

    fn aprender_clave_interna(
        &mut self,
        clave: Vec<f64>,
        salida_obj: Salida,
        base_pred: f64,
        contexto: Option<&str>,
    ) -> Result<(), EngramaError> {
        let ctx_key = contexto.map(str::to_string);
        let metrica = self.config.metrica;
        let mut radio_nuevo = self.config.radio_resonancia;
        if self.config.radio_adaptativo {
            if let Some(mem) = self.memorias.get_mut(&ctx_key) {
                if !mem.is_empty() && mem.dim == clave.len() {
                    let mut dist_enemigo_min = f64::INFINITY;
                    for i in 0..mem.len() {
                        if !mem.salidas[i].equivale_a(&salida_obj, self.config.salida_continua) {
                            let d = MemoriaContexto::distancia(mem.prototipo(i), &clave, metrica);
                            if d < dist_enemigo_min {
                                dist_enemigo_min = d;
                            }
                            if d <= mem.radios[i] {
                                mem.radios[i] = self.config.radio_minimo.max(0.95 * d);
                            }
                        }
                    }
                    if dist_enemigo_min.is_finite() {
                        radio_nuevo = self
                            .config
                            .radio_resonancia
                            .min(self.config.radio_minimo.max(0.95 * dist_enemigo_min));
                    }
                }
            }
        }

        let mem = self.memorias.entry(ctx_key).or_default();
        if let Some((mejor_idx, mejor_dist, _)) = mem.buscar_cercano(
            &clave,
            metrica,
            self.config.usar_indice_ivf,
            self.config.ivf_n_probe,
        )? {
            let radio_ef = if self.config.radio_adaptativo {
                mem.radios[mejor_idx]
            } else {
                self.config.radio_resonancia
            };
            if mejor_dist <= radio_ef
                && mem.salidas[mejor_idx].equivale_a(&salida_obj, self.config.salida_continua)
            {
                let peso_viejo = mem.pesos[mejor_idx];
                let nuevo_peso = peso_viejo + self.config.tasa_hebb;
                if self.config.consolidar_prototipos && mejor_dist > 0.0 {
                    let tasa = self.config.tasa_hebb;
                    let proto = mem.prototipo_mut(mejor_idx);
                    for (p, &c) in proto.iter_mut().zip(clave.iter()) {
                        *p = (peso_viejo * (*p) + tasa * c) / nuevo_peso;
                    }
                    mem.base_preds[mejor_idx] =
                        (peso_viejo * mem.base_preds[mejor_idx] + tasa * base_pred) / nuevo_peso;
                    mem.actualizar_prototipo_consolidado(mejor_idx);
                }
                mem.pesos[mejor_idx] = nuevo_peso;
                return Ok(());
            }
        }

        self.contador_trazos += 1;
        mem.agregar(
            &clave,
            salida_obj,
            self.config.tasa_hebb,
            radio_nuevo,
            self.contador_trazos,
            base_pred,
            self.config.usar_indice_ivf,
            self.config.umbral_ivf,
            metrica,
        )?;

        if let Some(limite) = self.config.max_trazos {
            if self.total_trazos() > limite {
                self.podar_excedente(limite);
            }
        }
        Ok(())
    }

    /// Atajo ergonómico para aprender directamente desde un slice `&[f64]` (con fast-path sin `String`s).
    pub fn aprender_slice(
        &mut self,
        valores: &[f64],
        salida_objetivo: impl Into<Salida>,
        contexto: Option<&str>,
    ) -> Result<(), EngramaError> {
        if self.puede_fast_path_slice(contexto) {
            for &v in valores {
                validar_finito(v, "estimulo")?;
            }
            let base_pred = self
                .modelo_base
                .as_ref()
                .filter(|b| b.dim == valores.len())
                .map(|b| b.predecir(valores))
                .unwrap_or(0.0);
            let (_, clave) = self.construir_vector_clave_slice(valores);
            return self.aprender_clave_interna(clave, salida_objetivo.into(), base_pred, contexto);
        }
        let est = Estimulo::desde_slice(valores);
        self.aprender(&est, salida_objetivo, contexto)
    }

    fn podar_excedente(&mut self, limite: usize) -> usize {
        let total = self.total_trazos();
        if total <= limite {
            return 0;
        }
        let mut eliminados = 0usize;
        while self.total_trazos() > limite {
            // Buscar el trazo más débil (menor peso, luego menor orden de inserción)
            let mut candidato: Option<(Option<String>, usize, f64, u64)> = None;
            for (ctx_k, mem) in &self.memorias {
                for i in 0..mem.len() {
                    let p = mem.pesos[i];
                    let ord = mem.orden[i];
                    let es_menor = match &candidato {
                        None => true,
                        Some((_, _, bp, bord)) => p < *bp || ((p - *bp).abs() <= 1e-12 && ord < *bord),
                    };
                    if es_menor {
                        candidato = Some((ctx_k.clone(), i, p, ord));
                    }
                }
            }
            if let Some((ctx_k, idx, _, _)) = candidato {
                if let Some(mem) = self.memorias.get_mut(&ctx_k) {
                    mem.eliminar_indice(idx);
                    eliminados += 1;
                }
            } else {
                break;
            }
        }
        eliminados
    }

    /// Poda sináptica explícita: elimina trazos con `peso < peso_minimo`.
    pub fn podar_memoria(&mut self, peso_minimo: f64) -> usize {
        let mut eliminados = 0usize;
        for mem in self.memorias.values_mut() {
            let mut i = 0usize;
            while i < mem.len() {
                if mem.pesos[i] < peso_minimo {
                    mem.eliminar_indice(i);
                    eliminados += 1;
                } else {
                    i += 1;
                }
            }
        }
        eliminados
    }

    fn obtener_memoria(&self, contexto: Option<&str>) -> Option<&MemoriaContexto> {
        let ctx_key = contexto.map(str::to_string);
        if let Some(mem) = self.memorias.get(&ctx_key) {
            if !mem.is_empty() {
                return Some(mem);
            }
        }
        if contexto.is_some() {
            if let Some(mem) = self.memorias.get(&None) {
                if !mem.is_empty() {
                    return Some(mem);
                }
            }
        }
        None
    }

    fn inferir_rbf(
        &self,
        clave: &[f64],
        contexto: Option<&str>,
        y_base_consulta: Option<f64>,
    ) -> Result<(Option<Salida>, Option<f64>, Option<f64>, usize, usize, f64), EngramaError> {
        let usar_residual =
            self.config.salida_continua && self.config.modo_residual && y_base_consulta.is_some();

        let Some(mem) = self.obtener_memoria(contexto) else {
            if let Some(yb) = y_base_consulta.filter(|_| usar_residual) {
                return Ok((Some(Salida::Real(yb)), None, None, 0, 0, 0.0));
            }
            return Ok((None, None, None, 0, 0, 0.0));
        };
        if mem.dim != clave.len() {
            return Err(EngramaError::DimensionIncompatible {
                esperada: mem.dim,
                recibida: clave.len(),
            });
        }

        let n = mem.len();
        let metrica = self.config.metrica;
        let (mut candidatos, mejor_dist_global, mejor_idx_global, comparaciones) =
            if self.config.usar_indice_ivf
                && mem
                    .indice
                    .as_ref()
                    .map(|ind| ind.metrica() == metrica)
                    .unwrap_or(false)
            {
                mem.indice.as_ref().unwrap().buscar_rbf_exacto(
                    clave,
                    &mem.datos,
                    &mem.normas,
                    &mem.radios,
                    self.config.radio_adaptativo,
                    self.config.radio_resonancia,
                    self.config.top_k_rbf,
                    self.config.ivf_n_probe,
                )
            } else if metrica == MetricaDistancia::Euclidiana {
                let mut mejor_d2 = f64::INFINITY;
                let mut mejor_i = 0usize;
                let mut cands: Vec<(f64, usize, f64)> = Vec::new();
                let r_glob = self.config.radio_resonancia;
                let r_glob_sq = r_glob * r_glob;
                let adapt = self.config.radio_adaptativo;
                for i in 0..n {
                    let d2 = l2_dist_sq(mem.prototipo(i), clave);
                    if d2 < mejor_d2 {
                        mejor_d2 = d2;
                        mejor_i = i;
                    }
                    let (r, r2) = if adapt {
                        let ri = mem.radios[i];
                        (ri, ri * ri)
                    } else {
                        (r_glob, r_glob_sq)
                    };
                    if d2 <= r2 {
                        cands.push((d2.sqrt(), i, r));
                    }
                }
                if let Some(k) = self.config.top_k_rbf {
                    if k > 0 && cands.len() > k {
                        cands.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
                        cands.truncate(k);
                    }
                }
                (cands, mejor_d2.sqrt(), mejor_i, n)
            } else {
                let mut mejor_d = f64::INFINITY;
                let mut mejor_i = 0usize;
                let mut cands: Vec<(f64, usize, f64)> = Vec::new();
                for i in 0..n {
                    let d = MemoriaContexto::distancia(mem.prototipo(i), clave, metrica);
                    if d < mejor_d {
                        mejor_d = d;
                        mejor_i = i;
                    }
                    let r = if self.config.radio_adaptativo {
                        mem.radios[i]
                    } else {
                        self.config.radio_resonancia
                    };
                    if d <= r {
                        cands.push((d, i, r));
                    }
                }
                if let Some(k) = self.config.top_k_rbf {
                    if k > 0 && cands.len() > k {
                        cands.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
                        cands.truncate(k);
                    }
                }
                (cands, mejor_d, mejor_i, n)
            };

        if candidatos.is_empty() {
            let salida_ood = if usar_residual {
                y_base_consulta.map(Salida::Real)
            } else {
                None
            };
            return Ok((
                salida_ood,
                Some(mejor_dist_global),
                Some(mem.pesos[mejor_idx_global]),
                comparaciones,
                0,
                0.0,
            ));
        }

        // Garantizar truncado exacto si top_k está activo
        if let Some(k) = self.config.top_k_rbf {
            if k > 0 && candidatos.len() > k {
                candidatos.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
                candidatos.truncate(k);
            }
        }

        let activos = candidatos.len();
        let mut mejor_dist_act = f64::INFINITY;
        let mut mejor_idx_act = candidatos[0].1;
        let mut mejor_radio_act = candidatos[0].2;
        let mut suma_w = 0.0f64;
        let mut suma_wy = 0.0f64;
        let mut votos: Vec<(String, Salida, f64)> = Vec::new();

        for &(d, i, r) in &candidatos {
            if d < mejor_dist_act {
                mejor_dist_act = d;
                mejor_idx_act = i;
                mejor_radio_act = r;
            }
            let sigma = (r * 0.5).max(1e-6);
            let peso_ef = if self.config.homeostasis_sinaptica {
                (1.0 + mem.pesos[i]).ln()
            } else {
                mem.pesos[i]
            };
            let w_rbf = peso_ef * (-0.5 * (d / sigma).powi(2)).exp();
            if self.config.salida_continua {
                if let Some(y_val) = mem.salidas[i].como_f64() {
                    let objetivo_ef = if usar_residual {
                        y_val - mem.base_preds[i]
                    } else {
                        y_val
                    };
                    suma_w += w_rbf;
                    suma_wy += w_rbf * objetivo_ef;
                }
            } else {
                let ck = mem.salidas[i].clave_clase();
                if let Some((_, _, v)) = votos.iter_mut().find(|(k, _, _)| k == &ck) {
                    *v += w_rbf;
                } else {
                    votos.push((ck, mem.salidas[i].clone(), w_rbf));
                }
            }
        }

        let (salida, confianza) = if self.config.salida_continua {
            let sigma_ood = (mejor_radio_act * self.config.escala_ood.max(1e-3)).max(1e-6);
            let gamma_ood = (-0.5 * (mejor_dist_act / sigma_ood).powi(2)).exp();
            if let Some(yb) = y_base_consulta.filter(|_| usar_residual) {
                let residuo = if suma_w > 0.0 { suma_wy / suma_w } else { 0.0 };
                (Some(Salida::Real(yb + gamma_ood * residuo)), gamma_ood)
            } else {
                let sal = if suma_w > 0.0 {
                    Some(Salida::Real(suma_wy / suma_w))
                } else {
                    Some(mem.salidas[mejor_idx_act].clone())
                };
                (sal, gamma_ood)
            }
        } else {
            let suma_votos: f64 = votos.iter().map(|v| v.2).sum();
            votos.sort_by(|a, b| b.2.total_cmp(&a.2));
            let conf = if suma_votos > 0.0 {
                let v1 = votos[0].2;
                let v2 = votos.get(1).map(|v| v.2).unwrap_or(0.0);
                ((v1 - v2) / suma_votos).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (votos.into_iter().next().map(|(_, s, _)| s), conf)
        };

        Ok((
            salida,
            Some(mejor_dist_act),
            Some(mem.pesos[mejor_idx_act]),
            comparaciones,
            activos,
            confianza,
        ))
    }

    /// Ciclo completo de inferencia (hoja o jerárquico fractal).
    pub fn inferir(
        &mut self,
        estimulo: &Estimulo,
        contexto: Option<&str>,
    ) -> Result<Option<Salida>, EngramaError> {
        let (facetas_est, hijos_despiertos, hijos_dormidos, trazas_hijos, ops_hijos, sparsity_jer) =
            if !self.es_hoja() {
                let (f, desp, dorm, tr_h, ops_h, nodos_ej) =
                    self.evaluar_hijos(estimulo, contexto)?;
                let total = self.contar_nodos_subarbol().max(1);
                (
                    Some(f),
                    Some(desp),
                    Some(dorm),
                    tr_h,
                    ops_h,
                    Some((nodos_ej as f64) / (total as f64)),
                )
            } else {
                (Self::normalizar_estimulo_hoja(estimulo)?, None, None, Vec::new(), 0, None)
            };

        let expuestas = self.rotar_contexto(facetas_est.as_ref(), contexto)?;
        let validacion = self.motor_invariantes.validar(&expuestas, contexto);
        let (firma, clave) = self.construir_vector_clave(&expuestas);
        let mut ops = ops_hijos + expuestas.len() + validacion.evaluaciones;

        if !validacion.valido {
            if self.config.trazar {
                self.ultima_traza = Some(TrazaEngramatica {
                    engrama_id: self.id.clone(),
                    contexto: contexto.map(str::to_string),
                    facetas_expuestas: expuestas,
                    invariantes_ok: false,
                    invariante_violada: validacion.invariante_violada,
                    motivo_veto: validacion.motivo,
                    firma_relacional: firma,
                    estado_decision: EstadoDecision::VetoOntologico,
                    vetado: true,
                    distancia_prototipo: None,
                    peso_sinaptico: None,
                    salida: None,
                    operaciones_activas: ops,
                    trazos_resonantes: 0,
                    hijos_despiertos,
                    hijos_dormidos,
                    sparsity_jerarquica: sparsity_jer,
                    trazas_hijos,
                });
            }
            return Ok(None);
        }

        if self.config.modo_resonancia == ModoResonancia::Rbf {
            let (salida_rbf, dist, peso, comparaciones, n_res, _) =
                self.inferir_rbf(&clave, contexto, None)?;
            ops += comparaciones;
            let estado = if n_res > 0 {
                EstadoDecision::ResonanciaRbf
            } else {
                EstadoDecision::Abstencion
            };
            if self.config.trazar {
                self.ultima_traza = Some(TrazaEngramatica {
                    engrama_id: self.id.clone(),
                    contexto: contexto.map(str::to_string),
                    facetas_expuestas: expuestas,
                    invariantes_ok: true,
                    invariante_violada: None,
                    motivo_veto: None,
                    firma_relacional: firma,
                    estado_decision: estado,
                    vetado: false,
                    distancia_prototipo: dist,
                    peso_sinaptico: peso,
                    salida: salida_rbf.clone(),
                    operaciones_activas: ops,
                    trazos_resonantes: n_res,
                    hijos_despiertos,
                    hijos_dormidos,
                    sparsity_jerarquica: sparsity_jer,
                    trazas_hijos,
                });
            }
            return Ok(salida_rbf);
        }

        let Some(mem) = self.obtener_memoria(contexto) else {
            if self.config.trazar {
                self.ultima_traza = Some(TrazaEngramatica {
                    engrama_id: self.id.clone(),
                    contexto: contexto.map(str::to_string),
                    facetas_expuestas: expuestas,
                    invariantes_ok: true,
                    invariante_violada: None,
                    motivo_veto: None,
                    firma_relacional: firma,
                    estado_decision: EstadoDecision::Abstencion,
                    vetado: false,
                    distancia_prototipo: None,
                    peso_sinaptico: None,
                    salida: None,
                    operaciones_activas: ops,
                    trazos_resonantes: 0,
                    hijos_despiertos,
                    hijos_dormidos,
                    sparsity_jerarquica: sparsity_jer,
                    trazas_hijos,
                });
            }
            return Ok(None);
        };

        let Some((mejor_idx, dist, comparaciones)) = mem.buscar_cercano(
            &clave,
            self.config.metrica,
            self.config.usar_indice_ivf,
            self.config.ivf_n_probe,
        )?
        else {
            return Ok(None);
        };
        ops += comparaciones;
        let radio_lim = if self.config.radio_adaptativo {
            mem.radios[mejor_idx]
        } else {
            self.config.radio_resonancia
        };
        let peso = mem.pesos[mejor_idx];
        let salida_ok = if dist <= radio_lim {
            Some(mem.salidas[mejor_idx].clone())
        } else {
            None
        };
        let (estado, n_res) = if salida_ok.is_some() {
            (EstadoDecision::ResonanciaHebbiana, 1)
        } else {
            (EstadoDecision::Abstencion, 0)
        };

        if self.config.trazar {
            self.ultima_traza = Some(TrazaEngramatica {
                engrama_id: self.id.clone(),
                contexto: contexto.map(str::to_string),
                facetas_expuestas: expuestas,
                invariantes_ok: true,
                invariante_violada: None,
                motivo_veto: None,
                firma_relacional: firma,
                estado_decision: estado,
                vetado: false,
                distancia_prototipo: Some(dist),
                peso_sinaptico: Some(peso),
                salida: salida_ok.clone(),
                operaciones_activas: ops,
                trazos_resonantes: n_res,
                hijos_despiertos,
                hijos_dormidos,
                sparsity_jerarquica: sparsity_jer,
                trazas_hijos,
            });
        }

        Ok(salida_ok)
    }

    /// Atajo de inferencia directa sobre un slice `&[f64]` (con fast-path si `trazar=false`).
    pub fn inferir_slice(
        &mut self,
        valores: &[f64],
        contexto: Option<&str>,
    ) -> Result<Option<Salida>, EngramaError> {
        if !self.config.trazar && self.puede_fast_path_slice(contexto) {
            return self.inferir_slice_inmutable(valores, contexto);
        }
        let est = Estimulo::desde_slice(valores);
        self.inferir(&est, contexto)
    }

    /// Inferencia formal de 3 estados (`ResultadoInferencia`) con confianza y margen (`v6`).
    pub fn inferir_con_resultado(
        &mut self,
        estimulo: &Estimulo,
        contexto: Option<&str>,
    ) -> Result<ResultadoInferencia, EngramaError> {
        let trazar_prev = self.config.trazar;
        self.config.trazar = true;
        let salida = self.inferir(estimulo, contexto)?;
        self.config.trazar = trazar_prev;

        let Some(tr) = self.ultima_traza.as_ref() else {
            return Ok(ResultadoInferencia {
                salida,
                estado: EstadoDecision::Abstencion,
                confianza: 0.0,
                distancia_prototipo: None,
                trazos_resonantes: 0,
                vetado: false,
            });
        };

        let confianza = if tr.vetado || tr.estado_decision == EstadoDecision::Abstencion {
            0.0
        } else if tr.estado_decision == EstadoDecision::ResonanciaRbf {
            let (_, clave) = self.construir_vector_clave(&tr.facetas_expuestas);
            let (_, _, _, _, _, conf) = self.inferir_rbf(&clave, contexto, None)?;
            conf
        } else {
            let sigma = (self.config.radio_resonancia * 0.5).max(1e-6);
            let d = tr.distancia_prototipo.unwrap_or(0.0);
            (-0.5 * (d / sigma).powi(2)).exp()
        };

        Ok(ResultadoInferencia {
            salida,
            estado: tr.estado_decision,
            confianza,
            distancia_prototipo: tr.distancia_prototipo,
            trazos_resonantes: tr.trazos_resonantes,
            vetado: tr.vetado,
        })
    }

    /// Inferencia inmutable en 3 estados sobre `&[f64]` (lock-free, sin mutar `ultima_traza`).
    pub fn inferir_slice_resultado(
        &self,
        valores: &[f64],
        contexto: Option<&str>,
    ) -> Result<ResultadoInferencia, EngramaError> {
        let y_base_consulta = self
            .modelo_base
            .as_ref()
            .filter(|b| b.dim == valores.len())
            .map(|b| b.predecir(valores));

        let clave = if self.puede_fast_path_slice(contexto) {
            for &v in valores {
                validar_finito(v, "estimulo")?;
            }
            self.construir_vector_clave_slice(valores).1
        } else {
            let f_est = Facetas::desde_slice(valores)?;
            let expuestas = self.rotar_contexto(Some(&f_est), contexto)?;
            if !self.motor_invariantes.validar(&expuestas, contexto).valido {
                return Ok(ResultadoInferencia {
                    salida: None,
                    estado: EstadoDecision::VetoOntologico,
                    confianza: 0.0,
                    distancia_prototipo: None,
                    trazos_resonantes: 0,
                    vetado: true,
                });
            }
            self.construir_vector_clave(&expuestas).1
        };

        if self.config.modo_resonancia == ModoResonancia::Rbf {
            let (salida_rbf, dist, _, _, n_res, conf) =
                self.inferir_rbf(&clave, contexto, y_base_consulta)?;
            let estado = if n_res > 0 {
                EstadoDecision::ResonanciaRbf
            } else {
                EstadoDecision::Abstencion
            };
            return Ok(ResultadoInferencia {
                salida: salida_rbf,
                estado,
                confianza: conf,
                distancia_prototipo: dist,
                trazos_resonantes: n_res,
                vetado: false,
            });
        }

        let Some(mem) = self.obtener_memoria(contexto) else {
            return Ok(ResultadoInferencia {
                salida: None,
                estado: EstadoDecision::Abstencion,
                confianza: 0.0,
                distancia_prototipo: None,
                trazos_resonantes: 0,
                vetado: false,
            });
        };
        let Some((mejor_idx, dist, _)) = mem.buscar_cercano(
            &clave,
            self.config.metrica,
            self.config.usar_indice_ivf,
            self.config.ivf_n_probe,
        )?
        else {
            return Ok(ResultadoInferencia {
                salida: None,
                estado: EstadoDecision::Abstencion,
                confianza: 0.0,
                distancia_prototipo: None,
                trazos_resonantes: 0,
                vetado: false,
            });
        };
        let radio_lim = if self.config.radio_adaptativo {
            mem.radios[mejor_idx]
        } else {
            self.config.radio_resonancia
        };
        if dist <= radio_lim {
            let sigma = (radio_lim * 0.5).max(1e-6);
            let conf = (-0.5 * (dist / sigma).powi(2)).exp();
            Ok(ResultadoInferencia {
                salida: Some(mem.salidas[mejor_idx].clone()),
                estado: EstadoDecision::ResonanciaHebbiana,
                confianza: conf,
                distancia_prototipo: Some(dist),
                trazos_resonantes: 1,
                vetado: false,
            })
        } else {
            Ok(ResultadoInferencia {
                salida: None,
                estado: EstadoDecision::Abstencion,
                confianza: 0.0,
                distancia_prototipo: Some(dist),
                trazos_resonantes: 0,
                vetado: false,
            })
        }
    }

    /// Inferencia en lote ultrarrápida sobre una matriz plana `(N * dim)` en modo hoja.
    pub fn inferir_lote_slices(
        &mut self,
        datos_planos: &[f64],
        dim: usize,
        contexto: Option<&str>,
    ) -> Result<Vec<Option<Salida>>, EngramaError> {
        if dim == 0 || datos_planos.len() % dim != 0 {
            return Err(EngramaError::DimensionIncompatible {
                esperada: dim,
                recibida: datos_planos.len(),
            });
        }
        let n = datos_planos.len() / dim;
        let mut salidas = Vec::with_capacity(n);
        for i in 0..n {
            let fila = &datos_planos[i * dim..(i + 1) * dim];
            salidas.push(self.inferir_slice(fila, contexto)?);
        }
        Ok(salidas)
    }

    /// Inferencia inmutable (sin mutar `ultima_traza`) para paralelismo lock-free en modo hoja.
    pub fn inferir_slice_inmutable(
        &self,
        valores: &[f64],
        contexto: Option<&str>,
    ) -> Result<Option<Salida>, EngramaError> {
        Ok(self.inferir_slice_resultado(valores, contexto)?.salida)
    }

    /// Inferencia paralela en lote usando `std::thread::scope` (0 dependencias externas, lock-free).
    pub fn inferir_lote_paralelo(
        &self,
        datos_planos: &[f64],
        dim: usize,
        contexto: Option<&str>,
        hilos: usize,
    ) -> Result<Vec<Option<Salida>>, EngramaError> {
        if dim == 0 || datos_planos.len() % dim != 0 {
            return Err(EngramaError::DimensionIncompatible {
                esperada: dim,
                recibida: datos_planos.len(),
            });
        }
        let n = datos_planos.len() / dim;
        if n == 0 {
            return Ok(Vec::new());
        }
        let n_hilos = hilos.max(1).min(n);
        if n_hilos == 1 {
            let mut res = Vec::with_capacity(n);
            for i in 0..n {
                res.push(self.inferir_slice_inmutable(&datos_planos[i * dim..(i + 1) * dim], contexto)?);
            }
            return Ok(res);
        }

        let chunk_filas = (n + n_hilos - 1) / n_hilos;
        let mut bloques: Vec<Result<Vec<Option<Salida>>, EngramaError>> = Vec::with_capacity(n_hilos);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_hilos);
            for t in 0..n_hilos {
                let ini = t * chunk_filas;
                if ini >= n {
                    break;
                }
                let fin = ((t + 1) * chunk_filas).min(n);
                let sub = &datos_planos[ini * dim..fin * dim];
                handles.push(s.spawn(move || {
                    let mut local = Vec::with_capacity(fin - ini);
                    for i in 0..(fin - ini) {
                        local.push(
                            self.inferir_slice_inmutable(&sub[i * dim..(i + 1) * dim], contexto)?,
                        );
                    }
                    Ok(local)
                }));
            }
            for h in handles {
                bloques.push(h.join().expect("hilo de inferencia paralela falló"));
            }
        });

        let mut salidas = Vec::with_capacity(n);
        for b in bloques {
            salidas.extend(b?);
        }
        Ok(salidas)
    }

    /// Reflejo local con escalamiento al padre: consulta al hijo `hijo_id` y si se abstiene
    /// (sin veto), escala automáticamente la consulta a `self`.
    pub fn inferir_reflejo_o_escalar(
        &mut self,
        hijo_id: &str,
        estimulo: &Estimulo,
        contexto: Option<&str>,
    ) -> Result<Option<Salida>, EngramaError> {
        let Some(pos) = self.hijos.iter().position(|h| h.id == hijo_id) else {
            return Err(EngramaError::ModuloNoEncontrado(hijo_id.to_string()));
        };
        let res_hijo = self.hijos[pos].inferir(estimulo, contexto)?;
        let fue_vetado = self.hijos[pos]
            .explicar()
            .map(|t| t.vetado)
            .unwrap_or(false);
        if res_hijo.is_some() || fue_vetado {
            return Ok(res_hijo);
        }
        self.inferir(estimulo, contexto)
    }

    /// Consenso multiclase ponderado por confianza radial entre sub-engramas hijos despiertos.
    pub fn inferir_consenso_hijos(
        &mut self,
        estimulo: &Estimulo,
        contexto: Option<&str>,
        min_hijos_activos: usize,
    ) -> Result<Option<Salida>, EngramaError> {
        if self.es_hoja() {
            return self.inferir(estimulo, contexto);
        }
        let (idxs, despiertos, dormidos) = self.seleccionar_hijos_activos(contexto);
        let mut votos: Vec<(String, Salida, f64)> = Vec::new();
        let mut trazas_hijos = Vec::new();
        let mut ops_totales = 0usize;
        let mut resonantes = 0usize;

        for idx in idxs {
            let hijo_id = self.hijos[idx].id.clone();
            let est_h = Self::extraer_estimulo_para_hijo(estimulo, &hijo_id);
            let pred = self.hijos[idx].inferir(est_h, contexto)?;
            let traza_opt = self.hijos[idx].explicar().cloned();
            let (vetado, dist) = if let Some(ref tr) = traza_opt {
                ops_totales += tr.operaciones_activas;
                (tr.vetado, tr.distancia_prototipo.unwrap_or(0.0))
            } else {
                (false, 0.0)
            };

            if let (Some(salida_h), false) = (pred, vetado) {
                resonantes += 1;
                let sigma = (self.hijos[idx].config.radio_resonancia * 0.5).max(1e-6);
                let conf = (-0.5 * (dist / sigma).powi(2)).exp();
                let ck = salida_h.clave_clase();
                if let Some((_, _, v)) = votos.iter_mut().find(|(k, _, _)| k == &ck) {
                    *v += conf;
                } else {
                    votos.push((ck, salida_h, conf));
                }
            }

            if self.config.trazar {
                if let Some(tr) = traza_opt {
                    trazas_hijos.push((hijo_id, tr));
                }
            }
        }

        let salida = if !votos.is_empty() && resonantes >= min_hijos_activos {
            votos
                .into_iter()
                .max_by(|a, b| a.2.total_cmp(&b.2))
                .map(|(_, s, _)| s)
        } else {
            None
        };

        if self.config.trazar {
            let total = self.contar_nodos_subarbol().max(1);
            self.ultima_traza = Some(TrazaEngramatica {
                engrama_id: self.id.clone(),
                contexto: contexto.map(str::to_string),
                facetas_expuestas: Facetas::nueva(),
                invariantes_ok: true,
                invariante_violada: None,
                motivo_veto: None,
                firma_relacional: FirmaRelacional::default(),
                estado_decision: if salida.is_some() {
                    EstadoDecision::ConsensoHijos
                } else {
                    EstadoDecision::Abstencion
                },
                vetado: false,
                distancia_prototipo: None,
                peso_sinaptico: None,
                salida: salida.clone(),
                operaciones_activas: ops_totales,
                trazos_resonantes: resonantes,
                hijos_despiertos: Some(despiertos.clone()),
                hijos_dormidos: Some(dormidos),
                sparsity_jerarquica: Some(((1 + despiertos.len()) as f64) / (total as f64)),
                trazas_hijos,
            });
        }

        Ok(salida)
    }
}
