//! Capas visuales `CapaV1` y `CapaV2` con plasticidad Hebbiana homeostática,
//! **modulación *top-down* por utilidad discriminativa ($\eta^2$)** y
//! reemplazo de prototipos de fondo por parches de ejemplos difíciles (*hard-example mining*).

use rayon::prelude::*;

use crate::parche::{
    extraer_parche_lcn, BlanqueadorZca, ConfigParche, EstadisticasPoda, Imagen2D, RngLigero,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ModoActivacion {
    SoftThreshold { tau: f32 },
    /// Polaridad dual (estilo Coates & Ng): conserva tanto `max(0, cos - tau)` como `max(0, -cos - tau)`
    /// proyectado en activación positiva de magnitud `(|cos| - tau)+` o signo.
    SoftThresholdAbs { tau: f32 },
    /// Polaridad dual en canales separados (`2 * M` canales): `max(0, cos - tau)` y `max(0, -cos - tau)`
    /// al mismo costo de producto punto.
    PolaridadDual { tau: f32 },
}

/// Mapa de activación 3D contiguo (`H × W × C`).
#[derive(Debug, Clone)]
pub struct MapaActivacion {
    pub alto: usize,
    pub ancho: usize,
    pub canales: usize,
    pub datos: Vec<f32>,
}

impl MapaActivacion {
    #[inline]
    pub fn celda(&self, y: usize, x: usize) -> &[f32] {
        let base = (y * self.ancho + x) * self.canales;
        &self.datos[base..base + self.canales]
    }

    /// Promedio espacial por canal (vector `canales`) para calcular utilidad $\eta^2$.
    pub fn promedio_por_canal(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.canales];
        let n = (self.alto * self.ancho).max(1) as f32;
        for y in 0..self.alto {
            for x in 0..self.ancho {
                let c = self.celda(y, x);
                for ch in 0..self.canales {
                    out[ch] += c[ch];
                }
            }
        }
        let inv = 1.0 / n;
        for v in &mut out {
            *v *= inv;
        }
        out
    }
}

/// Calcula el coeficiente discriminativo $\eta^2 \in [0, 1]$ de cada canal respecto a las clases.
/// Canales que disparan igual en todas las clases (= fondo) obtienen $\eta^2 \approx 0$.
pub fn calcular_eta_cuadrado_canales(
    medias_por_imagen: &[f32],
    n_imgs: usize,
    canales: usize,
    etiquetas: &[u8],
) -> Vec<f32> {
    assert_eq!(medias_por_imagen.len(), n_imgs * canales);
    assert_eq!(etiquetas.len(), n_imgs);

    let max_clase = etiquetas.iter().copied().max().unwrap_or(0) as usize + 1;
    let mut sumas_clase = vec![0.0f64; max_clase * canales];
    let mut cuentas_clase = vec![0usize; max_clase];
    let mut suma_global = vec![0.0f64; canales];
    let mut suma_sq_global = vec![0.0f64; canales];

    for i in 0..n_imgs {
        let cls = etiquetas[i] as usize;
        cuentas_clase[cls] += 1;
        let fila = &medias_por_imagen[i * canales..(i + 1) * canales];
        let base_c = cls * canales;
        for ch in 0..canales {
            let v = fila[ch] as f64;
            sumas_clase[base_c + ch] += v;
            suma_global[ch] += v;
            suma_sq_global[ch] += v * v;
        }
    }

    let n_f = n_imgs.max(1) as f64;
    let mut etas = vec![0.0f32; canales];
    for ch in 0..canales {
        let mu = suma_global[ch] / n_f;
        let ss_tot = (suma_sq_global[ch] - n_f * mu * mu).max(0.0);
        if ss_tot <= 1e-12 {
            continue;
        }
        let mut ss_bet = 0.0f64;
        for cls in 0..max_clase {
            let nc = cuentas_clase[cls];
            if nc > 0 {
                let mu_c = sumas_clase[cls * canales + ch] / (nc as f64);
                let diff = mu_c - mu;
                ss_bet += (nc as f64) * diff * diff;
            }
        }
        etas[ch] = (ss_bet / ss_tot).clamp(0.0, 1.0) as f32;
    }
    etas
}

/// Convierte puntajes $\eta^2$ en pesos de modulación suave en `[piso, 1.0]`.
pub fn pesos_modulacion_desde_eta(etas: &[f32], piso: f32) -> Vec<f32> {
    let max_e = etas.iter().copied().fold(0.0f32, f32::max);
    if max_e <= 1e-9 {
        return vec![1.0; etas.len()];
    }
    etas.iter()
        .map(|&e| piso + (1.0 - piso) * (e / max_e).sqrt())
        .collect()
}

// =============================================================================
// Capa V1
// =============================================================================

#[derive(Debug, Clone, Copy)]
pub struct ConfigV1 {
    pub max_prototipos: usize,
    pub tamano_k: usize,
    pub canales: usize,
    pub epsilon_vis: f32,
    pub eta: f32,
    pub lambda_homeostasis: f32,
    pub alpha_frecuencia: f32,
    pub modo: ModoActivacion,
}

impl ConfigV1 {
    /// Número de canales de salida según `ModoActivacion` (`2 * max_prototipos` en `PolaridadDual`).
    #[inline]
    pub fn canales_salida(&self) -> usize {
        match self.modo {
            ModoActivacion::PolaridadDual { .. } => self.max_prototipos * 2,
            _ => self.max_prototipos,
        }
    }
}

impl Default for ConfigV1 {
    fn default() -> Self {
        Self {
            max_prototipos: 96,
            tamano_k: 5,
            canales: 3,
            epsilon_vis: 0.35,
            eta: 1.0,
            lambda_homeostasis: 0.5,
            alpha_frecuencia: 0.002,
            modo: ModoActivacion::SoftThreshold { tau: 0.15 },
        }
    }
}

#[derive(Debug, Clone)]
pub struct CapaV1 {
    pub config: ConfigV1,
    pub dim_parche: usize,
    prototipos: Vec<f32>,
    pesos: Vec<f32>,
    frecuencias: Vec<f32>,
    /// Pesos de modulación *top-down* por prototipo (1.0 por defecto).
    pub utilidades: Vec<f32>,
    pub zca: Option<BlanqueadorZca>,
    /// Matriz fusionada offline $W_{\text{eff}} = W_{\text{proto}} \cdot M_{\text{ZCA}}$ (normalizada por fila)
    /// para ejecutar una única proyección lineal AVX2 en `transformar`.
    prototipos_eff: Option<Vec<f32>>,
    sesgos_eff: Vec<f32>,
}

impl CapaV1 {
    pub fn nueva(config: ConfigV1) -> Self {
        let dim_parche = config.tamano_k * config.tamano_k * config.canales;
        Self {
            config,
            dim_parche,
            prototipos: Vec::with_capacity(config.max_prototipos * dim_parche),
            pesos: Vec::with_capacity(config.max_prototipos),
            frecuencias: Vec::with_capacity(config.max_prototipos),
            utilidades: Vec::with_capacity(config.max_prototipos),
            zca: None,
            prototipos_eff: None,
            sesgos_eff: Vec::new(),
        }
    }

    /// Precalcula offline la fusión exacta $W_{\text{eff}} = W_{\text{proto}} \cdot M_{\text{ZCA}}$
    /// y los sesgos $b_{\text{eff}} = -W_{\text{eff}} \mu_{\text{ZCA}}$, eliminando el costo
    /// de multiplicar por `M_ZCA` en cada parche durante `transformar`.
    pub fn fusionar_zca(&mut self) {
        let Some(ref zca) = self.zca else {
            self.prototipos_eff = None;
            self.sesgos_eff.clear();
            return;
        };
        let m = self.num_prototipos();
        let d = self.dim_parche;
        if m == 0 || zca.dim != d {
            return;
        }
        let mut w_eff = vec![0.0f32; m * d];
        let mut b_eff = vec![0.0f32; m];
        for i in 0..m {
            let p_row = &self.prototipos[i * d..(i + 1) * d];
            let dst = &mut w_eff[i * d..(i + 1) * d];
            // dst[j] = sum_k p_row[k] * zca.matriz_w[k * d + j]
            for k in 0..d {
                let pk = p_row[k];
                let z_row = &zca.matriz_w[k * d..(k + 1) * d];
                for j in 0..d {
                    dst[j] += pk * z_row[j];
                }
            }
            // Normalizar cada fila de W_eff para mantener escala coseno estable con `tau`
            let norm_sq: f32 = dst.iter().map(|v| v * v).sum();
            let inv = if norm_sq > 1e-12 {
                1.0 / norm_sq.sqrt()
            } else {
                1.0
            };
            let mut bias = 0.0f32;
            for j in 0..d {
                dst[j] *= inv;
                bias -= dst[j] * zca.media[j];
            }
            b_eff[i] = bias;
        }
        self.prototipos_eff = Some(w_eff);
        self.sesgos_eff = b_eff;
    }

    #[inline]
    pub fn num_prototipos(&self) -> usize {
        self.pesos.len()
    }

    #[inline]
    pub fn canales_salida(&self) -> usize {
        match self.config.modo {
            ModoActivacion::PolaridadDual { .. } => self.pesos.len() * 2,
            _ => self.pesos.len(),
        }
    }

    #[inline]
    pub fn prototipo(&self, idx: usize) -> &[f32] {
        let base = idx * self.dim_parche;
        &self.prototipos[base..base + self.dim_parche]
    }

    pub fn entrenar_diccionario(&mut self, parches: &[Vec<f32>], pasadas: usize) {
        for _ in 0..pasadas.max(1) {
            for p in parches {
                self.aprender_parche(p);
            }
        }
    }

    /// Entrena el diccionario `V1` con **K-Means Esférico** paralelo (`std::thread::scope`)
    /// sobre parches ya blanqueados y normalizados ($L_2 = 1$). 0 backprop, >10× más rápido en CPU.
    pub fn entrenar_kmeans_esferico_paralelo(
        &mut self,
        muestra: &[Vec<f32>],
        iteraciones: usize,
        semilla: u64,
        hilos: usize,
    ) {
        if muestra.is_empty() {
            return;
        }
        let m = self.config.max_prototipos.min(muestra.len()).max(1);
        let d = self.dim_parche;
        let mut rng = RngLigero::nuevo(semilla);

        let mut centroides = vec![0.0f32; m * d];
        for c in 0..m {
            let idx = rng.rango_usize(muestra.len());
            centroides[c * d..(c + 1) * d].copy_from_slice(&muestra[idx]);
        }

        let h_eff = hilos.max(1).min(muestra.len());
        let bloque = (muestra.len() + h_eff - 1) / h_eff;

        for iter in 0..iteraciones.max(1) {
            let cent_ref = &centroides;
            let partes: Vec<(Vec<f32>, Vec<usize>)> = muestra
                .par_chunks(bloque)
                .map(|chunk| {
                    let mut sumas = vec![0.0f32; m * d];
                    let mut cuentas = vec![0usize; m];
                    let b = chunk.len();
                    let mut p_mat = vec![0.0f32; b * d];
                    for (bi, p) in chunk.iter().enumerate() {
                        p_mat[bi * d..(bi + 1) * d].copy_from_slice(p);
                    }
                    let mut scores = vec![0.0f32; b * m];
                    unsafe {
                        matrixmultiply::sgemm(
                            b,
                            d,
                            m,
                            1.0,
                            p_mat.as_ptr(),
                            d as isize,
                            1,
                            cent_ref.as_ptr(),
                            1,
                            d as isize,
                            0.0,
                            scores.as_mut_ptr(),
                            m as isize,
                            1,
                        );
                    }
                    for bi in 0..b {
                        let row = &scores[bi * m..(bi + 1) * m];
                        let mut best_c = 0usize;
                        let mut best_dot = f32::NEG_INFINITY;
                        for (c, &v) in row.iter().enumerate() {
                            if v > best_dot {
                                best_dot = v;
                                best_c = c;
                            }
                        }
                        cuentas[best_c] += 1;
                        let dst = &mut sumas[best_c * d..(best_c + 1) * d];
                        let p = &chunk[bi];
                        for i in 0..d {
                            dst[i] += p[i];
                        }
                    }
                    (sumas, cuentas)
                })
                .collect();

            let mut sumas_g = vec![0.0f32; m * d];
            let mut cuentas_g = vec![0usize; m];
            for (s_loc, c_loc) in partes {
                for i in 0..sumas_g.len() {
                    sumas_g[i] += s_loc[i];
                }
                for c in 0..m {
                    cuentas_g[c] += c_loc[c];
                }
            }

            for c in 0..m {
                let dst = &mut centroides[c * d..(c + 1) * d];
                if cuentas_g[c] == 0 {
                    let idx = (c * 31 + iter * 13) % muestra.len();
                    dst.copy_from_slice(&muestra[idx]);
                } else {
                    let src = &sumas_g[c * d..(c + 1) * d];
                    let norm_sq: f32 = src.iter().map(|v| v * v).sum();
                    if norm_sq > 1e-12 {
                        let inv = 1.0 / norm_sq.sqrt();
                        for i in 0..d {
                            dst[i] = src[i] * inv;
                        }
                    }
                }
            }
        }

        self.prototipos = centroides;
        self.pesos = vec![1.0; m];
        self.frecuencias = vec![1.0 / (m as f32); m];
        self.utilidades = vec![1.0; m];
    }

    fn aprender_parche(&mut self, parche: &[f32]) {
        let n = self.num_prototipos();
        if n == 0 {
            self.insertar(parche);
            return;
        }
        let obj_f = 1.0 / (self.config.max_prototipos.max(1) as f32);
        let mut mejor = 0usize;
        let mut mejor_eff = f32::INFINITY;
        let mut mejor_cos = f32::INFINITY;

        for m in 0..n {
            let d_cos = (1.0 - dot(parche, self.prototipo(m))).max(0.0);
            let d_eff = d_cos + self.config.lambda_homeostasis * (self.frecuencias[m] - obj_f);
            if d_eff < mejor_eff {
                mejor_eff = d_eff;
                mejor_cos = d_cos;
                mejor = m;
            }
        }

        if mejor_cos > self.config.epsilon_vis && n < self.config.max_prototipos {
            self.insertar(parche);
            return;
        }

        let w = self.pesos[mejor];
        let eta = self.config.eta;
        let inv = 1.0 / (w + eta);
        let base = mejor * self.dim_parche;
        let mut norm_sq = 0.0f32;
        for i in 0..self.dim_parche {
            let v = (w * self.prototipos[base + i] + eta * parche[i]) * inv;
            self.prototipos[base + i] = v;
            norm_sq += v * v;
        }
        if norm_sq > 1e-12 {
            let inv_n = 1.0 / norm_sq.sqrt();
            for i in 0..self.dim_parche {
                self.prototipos[base + i] *= inv_n;
            }
        }
        self.pesos[mejor] = w + eta;

        let af = self.config.alpha_frecuencia;
        let dec = 1.0 - af;
        for (m, f) in self.frecuencias.iter_mut().enumerate() {
            *f = (*f * dec) + if m == mejor { af } else { 0.0 };
        }
    }

    fn insertar(&mut self, parche: &[f32]) {
        self.prototipos.extend_from_slice(parche);
        self.pesos.push(1.0);
        self.frecuencias
            .push(1.0 / (self.config.max_prototipos.max(1) as f32));
        self.utilidades.push(1.0);
    }

    /// **Modulación *top-down* + Minería de Errores:**
    /// Actualiza los pesos de utilidad $\alpha_m$ y reemplaza la fracción `fraccion_reemp`
    /// de prototipos menos discriminativos (fondo) por nuevos parches de ejemplos mal clasificados.
    pub fn modular_y_reemplazar_fondo(
        &mut self,
        etas: &[f32],
        piso_utilidad: f32,
        fraccion_reemp: f32,
        parches_dificiles: &[Vec<f32>],
    ) -> usize {
        self.utilidades = pesos_modulacion_desde_eta(etas, piso_utilidad);
        let n = self.num_prototipos();
        let k_reemp = ((n as f32) * fraccion_reemp).round() as usize;
        if k_reemp == 0 || parches_dificiles.is_empty() {
            return 0;
        }

        // Ordenar índices por menor η² (los más parecidos a fondo inútil)
        let mut orden: Vec<(usize, f32)> = etas.iter().copied().enumerate().collect();
        orden.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut reemplazados = 0usize;
        let paso = (parches_dificiles.len() / k_reemp.max(1)).max(1);
        for (slot_i, &(m_idx, _)) in orden.iter().take(k_reemp).enumerate() {
            let p_idx = (slot_i * paso) % parches_dificiles.len();
            let nuevo = &parches_dificiles[p_idx];
            let base = m_idx * self.dim_parche;
            self.prototipos[base..base + self.dim_parche].copy_from_slice(nuevo);
            self.pesos[m_idx] = 1.0;
            self.utilidades[m_idx] = 1.0;
            reemplazados += 1;
        }
        reemplazados
    }

    pub fn transformar(
        &self,
        img: &Imagen2D,
        cfg_parche: &ConfigParche,
    ) -> (MapaActivacion, EstadisticasPoda) {
        let k = cfg_parche.tamano_k;
        let paso = cfg_parche.paso.max(1);
        let n_proto = self.num_prototipos();
        let c_out = self.canales_salida();
        let out_h = (img.alto - k) / paso + 1;
        let out_w = (img.ancho - k) / paso + 1;

        let d = self.dim_parche;
        let mut datos = vec![0.0f32; out_h * out_w * c_out];
        let mut buf = vec![0.0f32; d];
        let mut stats = EstadisticasPoda {
            total: out_h * out_w,
            activos: 0,
            podados: 0,
        };

        let max_p = out_h * out_w;
        let mut parches_raw: Vec<f32> = Vec::with_capacity(max_p * d);
        let mut pos_raw: Vec<usize> = Vec::with_capacity(max_p);
        let usar_fusion = self.prototipos_eff.is_some();

        // 1. Extraer parches LCN activos (poda de fondo nativa)
        for fy in 0..out_h {
            let y0 = fy * paso;
            for fx in 0..out_w {
                let x0 = fx * paso;
                if extraer_parche_lcn(img, y0, x0, cfg_parche, &mut buf).is_none() {
                    stats.podados += 1;
                    continue;
                }
                pos_raw.push((fy * out_w + fx) * c_out);
                parches_raw.extend_from_slice(&buf);
            }
        }

        let n_raw = pos_raw.len();
        if n_raw == 0 || n_proto == 0 {
            return (
                MapaActivacion {
                    alto: out_h,
                    ancho: out_w,
                    canales: c_out,
                    datos,
                },
                stats,
            );
        }

        // 2. Blanqueo ZCA por lotes con una sola llamada a `matrixmultiply::sgemm`
        let (parches_activos, pos_activas) = if !usar_fusion {
            if let Some(ref zca) = self.zca {
                // Centrar parches respecto a zca.media
                for p in 0..n_raw {
                    let row = &mut parches_raw[p * d..(p + 1) * d];
                    for j in 0..d {
                        row[j] -= zca.media[j];
                    }
                }
                let mut z_mat = vec![0.0f32; n_raw * d];
                unsafe {
                    matrixmultiply::sgemm(
                        n_raw,
                        d,
                        d,
                        1.0,
                        parches_raw.as_ptr(),
                        d as isize,
                        1,
                        zca.matriz_w.as_ptr(),
                        1,
                        d as isize,
                        0.0,
                        z_mat.as_mut_ptr(),
                        d as isize,
                        1,
                    );
                }
                let mut p_ok = Vec::with_capacity(n_raw * d);
                let mut pos_ok = Vec::with_capacity(n_raw);
                for p in 0..n_raw {
                    let row = &z_mat[p * d..(p + 1) * d];
                    let norm_sq: f32 = row.iter().map(|v| v * v).sum();
                    if norm_sq <= 1e-12 {
                        stats.podados += 1;
                        continue;
                    }
                    let inv = 1.0 / norm_sq.sqrt();
                    pos_ok.push(pos_raw[p]);
                    for &v in row {
                        p_ok.push(v * inv);
                    }
                }
                (p_ok, pos_ok)
            } else {
                (parches_raw, pos_raw)
            }
        } else {
            (parches_raw, pos_raw)
        };

        let n_act = pos_activas.len();
        stats.activos = n_act;
        if n_act == 0 {
            return (
                MapaActivacion {
                    alto: out_h,
                    ancho: out_w,
                    canales: c_out,
                    datos,
                },
                stats,
            );
        }

        // 3. Proyección matriz-matriz P (n_act × d) * W^T (d × n_proto) con `matrixmultiply::sgemm`
        let w_mat: &[f32] = self
            .prototipos_eff
            .as_deref()
            .unwrap_or(&self.prototipos);
        let sesgos: Option<&[f32]> = if usar_fusion {
            Some(&self.sesgos_eff)
        } else {
            None
        };

        let mut scores = vec![0.0f32; n_act * n_proto];
        unsafe {
            matrixmultiply::sgemm(
                n_act,
                d,
                n_proto,
                1.0,
                parches_activos.as_ptr(),
                d as isize,
                1,
                w_mat.as_ptr(),
                1,
                d as isize,
                0.0,
                scores.as_mut_ptr(),
                n_proto as isize,
                1,
            );
        }

        // 4. Activación no lineal + modulación utilidades sobre la matriz de scores
        for p_idx in 0..n_act {
            let base_out = pos_activas[p_idx];
            let s_row = &scores[p_idx * n_proto..(p_idx + 1) * n_proto];
            match self.config.modo {
                ModoActivacion::SoftThreshold { tau } => {
                    for m in 0..n_proto {
                        let bm = sesgos.map_or(0.0, |sb| sb[m]);
                        let act = (s_row[m] + bm - tau).max(0.0);
                        if act > 0.0 {
                            datos[base_out + m] = act * self.utilidades[m];
                        }
                    }
                }
                ModoActivacion::SoftThresholdAbs { tau } => {
                    for m in 0..n_proto {
                        let bm = sesgos.map_or(0.0, |sb| sb[m]);
                        let act = ((s_row[m] + bm).abs() - tau).max(0.0);
                        if act > 0.0 {
                            datos[base_out + m] = act * self.utilidades[m];
                        }
                    }
                }
                ModoActivacion::PolaridadDual { tau } => {
                    for m in 0..n_proto {
                        let bm = sesgos.map_or(0.0, |sb| sb[m]);
                        let v = s_row[m] + bm;
                        let u = self.utilidades[m];
                        let pos = (v - tau).max(0.0);
                        if pos > 0.0 {
                            datos[base_out + 2 * m] = pos * u;
                        }
                        let neg = (-v - tau).max(0.0);
                        if neg > 0.0 {
                            datos[base_out + 2 * m + 1] = neg * u;
                        }
                    }
                }
            }
        }

        (
            MapaActivacion {
                alto: out_h,
                ancho: out_w,
                canales: c_out,
                datos,
            },
            stats,
        )
    }

    /// Hook 3 (`v0.7.1`): Modulación *top-down* en inferencia sin mutar `self.utilidades` ni el diccionario base.
    /// - `ganancia_top_down`: ganancia por canal de salida (`len == c_out`) o por prototipo (`len == n_proto`).
    /// - `mascara_espacial`: pesos por celda espacial (`len == out_h * out_w`) en `[0, +inf)`.
    pub fn transformar_modulado(
        &self,
        img: &Imagen2D,
        cfg_parche: &ConfigParche,
        ganancia_top_down: Option<&[f32]>,
        mascara_espacial: Option<&[f32]>,
    ) -> (MapaActivacion, EstadisticasPoda) {
        let (mut mapa, stats) = self.transformar(img, cfg_parche);
        if ganancia_top_down.is_none() && mascara_espacial.is_none() {
            return (mapa, stats);
        }
        let c_out = mapa.canales;
        let n_proto = self.num_prototipos();
        let n_celdas = mapa.alto * mapa.ancho;

        for celda_idx in 0..n_celdas {
            let m_esp = mascara_espacial
                .and_then(|m| m.get(celda_idx).copied())
                .unwrap_or(1.0)
                .max(0.0);
            let base = celda_idx * c_out;
            if m_esp <= 1e-9 {
                for ch in 0..c_out {
                    mapa.datos[base + ch] = 0.0;
                }
                continue;
            }
            if let Some(g) = ganancia_top_down {
                if g.len() == c_out {
                    for ch in 0..c_out {
                        mapa.datos[base + ch] *= g[ch].max(0.0) * m_esp;
                    }
                } else if g.len() == n_proto && c_out == 2 * n_proto {
                    for p in 0..n_proto {
                        let gp = g[p].max(0.0) * m_esp;
                        mapa.datos[base + 2 * p] *= gp;
                        mapa.datos[base + 2 * p + 1] *= gp;
                    }
                } else {
                    for ch in 0..c_out {
                        let gc = g.get(ch).copied().unwrap_or(1.0).max(0.0) * m_esp;
                        mapa.datos[base + ch] *= gc;
                    }
                }
            } else {
                for ch in 0..c_out {
                    mapa.datos[base + ch] *= m_esp;
                }
            }
        }
        (mapa, stats)
    }
}

// =============================================================================
// Capa V2 (Relacional con firma direccional + modulación top-down)
// =============================================================================

#[derive(Debug, Clone, Copy)]
pub struct ConfigV2 {
    pub max_prototipos: usize,
    pub tamano_k: usize,
    pub paso: usize,
    pub canales_entrada: usize,
    pub tau_energia: f32,
    pub gamma_firma: f32,
    pub epsilon_vis: f32,
    pub eta: f32,
    pub lambda_homeostasis: f32,
    pub alpha_frecuencia: f32,
    pub modo: ModoActivacion,
}

impl Default for ConfigV2 {
    fn default() -> Self {
        Self {
            max_prototipos: 96,
            tamano_k: 3,
            paso: 1,
            canales_entrada: 96,
            tau_energia: 0.04,
            gamma_firma: 0.20,
            epsilon_vis: 0.35,
            eta: 1.0,
            lambda_homeostasis: 0.5,
            alpha_frecuencia: 0.002,
            modo: ModoActivacion::SoftThreshold { tau: 0.15 },
        }
    }
}

#[derive(Debug, Clone)]
pub struct CapaV2 {
    pub config: ConfigV2,
    pub dim_vector: usize,
    prototipos: Vec<f32>,
    pesos: Vec<f32>,
    frecuencias: Vec<f32>,
    pub utilidades: Vec<f32>,
}

impl CapaV2 {
    pub fn nueva(config: ConfigV2) -> Self {
        let dim_vector = config.tamano_k * config.tamano_k * config.canales_entrada + 4;
        Self {
            config,
            dim_vector,
            prototipos: Vec::with_capacity(config.max_prototipos * dim_vector),
            pesos: Vec::with_capacity(config.max_prototipos),
            frecuencias: Vec::with_capacity(config.max_prototipos),
            utilidades: Vec::with_capacity(config.max_prototipos),
        }
    }

    #[inline]
    pub fn num_prototipos(&self) -> usize {
        self.pesos.len()
    }

    #[inline]
    pub fn canales_salida(&self) -> usize {
        match self.config.modo {
            ModoActivacion::PolaridadDual { .. } => self.pesos.len() * 2,
            _ => self.pesos.len(),
        }
    }

    #[inline]
    pub fn prototipo(&self, idx: usize) -> &[f32] {
        let base = idx * self.dim_vector;
        &self.prototipos[base..base + self.dim_vector]
    }

    pub fn extraer_parche_v2(
        &self,
        mapa: &MapaActivacion,
        y0: usize,
        x0: usize,
        buf: &mut [f32],
    ) -> bool {
        let k = self.config.tamano_k;
        let c = mapa.canales;
        let dim_c = k * k * c;
        let mut idx = 0usize;
        let mut e_tot = 0.0f32;
        let mut e_sq = 0.0f32;
        let mut e_izq = 0.0f32;
        let mut e_der = 0.0f32;
        let mut e_sup = 0.0f32;
        let mut e_inf = 0.0f32;
        let mut norm_c_sq = 0.0f32;
        let mitad = (k as f32 - 1.0) * 0.5;

        for dy in 0..k {
            let wy = dy as f32 - mitad;
            for dx in 0..k {
                let wx = dx as f32 - mitad;
                let celda = mapa.celda(y0 + dy, x0 + dx);
                let mut ec = 0.0f32;
                for &v in celda {
                    buf[idx] = v;
                    idx += 1;
                    ec += v;
                    norm_c_sq += v * v;
                }
                e_tot += ec;
                e_sq += ec * ec;
                if wx < 0.0 {
                    e_izq += ec;
                } else if wx > 0.0 {
                    e_der += ec;
                }
                if wy < 0.0 {
                    e_sup += ec;
                } else if wy > 0.0 {
                    e_inf += ec;
                }
            }
        }

        if e_tot < self.config.tau_energia || norm_c_sq <= 1e-12 {
            return false;
        }
        let inv_nc = 1.0 / norm_c_sq.sqrt();
        for v in &mut buf[..dim_c] {
            *v *= inv_nc;
        }

        let inv_celdas = 1.0 / ((k * k) as f32);
        let mu = e_tot * inv_celdas;
        let delta = (e_sq * inv_celdas - mu * mu).max(0.0).sqrt();
        let denom = e_tot + 1e-6;
        let mut firma = [mu, delta, (e_der - e_izq) / denom, (e_inf - e_sup) / denom];
        let nf_sq: f32 = firma.iter().map(|v| v * v).sum();
        if nf_sq > 1e-12 && self.config.gamma_firma > 0.0 {
            let esc = self.config.gamma_firma / nf_sq.sqrt();
            for f in &mut firma {
                *f *= esc;
            }
        } else {
            firma = [0.0; 4];
        }
        buf[dim_c..dim_c + 4].copy_from_slice(&firma);

        let inv_tot = 1.0 / (1.0 + self.config.gamma_firma * self.config.gamma_firma).sqrt();
        for v in buf.iter_mut() {
            *v *= inv_tot;
        }
        true
    }

    pub fn muestrear_desde_mapas(
        &self,
        mapas: &[MapaActivacion],
        max_parches: usize,
        semilla: u64,
    ) -> Vec<Vec<f32>> {
        if mapas.is_empty() || max_parches == 0 {
            return Vec::new();
        }
        let k = self.config.tamano_k;
        let paso = self.config.paso.max(1);
        let mut rng = RngLigero::nuevo(semilla);
        let mut muestra = Vec::with_capacity(max_parches);
        let mut buf = vec![0.0f32; self.dim_vector];
        let max_intentos = max_parches.saturating_mul(10).max(5_000);

        for _ in 0..max_intentos {
            if muestra.len() >= max_parches {
                break;
            }
            let mapa = &mapas[rng.rango_usize(mapas.len())];
            if mapa.alto < k || mapa.ancho < k {
                continue;
            }
            let out_h = (mapa.alto - k) / paso + 1;
            let out_w = (mapa.ancho - k) / paso + 1;
            let y0 = rng.rango_usize(out_h) * paso;
            let x0 = rng.rango_usize(out_w) * paso;
            if self.extraer_parche_v2(mapa, y0, x0, &mut buf) {
                muestra.push(buf.clone());
            }
        }
        muestra
    }

    pub fn entrenar_diccionario(&mut self, muestra: &[Vec<f32>], pasadas: usize) {
        for _ in 0..pasadas.max(1) {
            for v in muestra {
                self.aprender_vector(v);
            }
        }
    }

    fn aprender_vector(&mut self, vec_unit: &[f32]) {
        let n = self.num_prototipos();
        if n == 0 {
            self.insertar(vec_unit);
            return;
        }
        let obj_f = 1.0 / (self.config.max_prototipos.max(1) as f32);
        let mut mejor = 0usize;
        let mut mejor_eff = f32::INFINITY;
        let mut mejor_cos = f32::INFINITY;
        for m in 0..n {
            let d_cos = (1.0 - dot(vec_unit, self.prototipo(m))).max(0.0);
            let d_eff = d_cos + self.config.lambda_homeostasis * (self.frecuencias[m] - obj_f);
            if d_eff < mejor_eff {
                mejor_eff = d_eff;
                mejor_cos = d_cos;
                mejor = m;
            }
        }
        if mejor_cos > self.config.epsilon_vis && n < self.config.max_prototipos {
            self.insertar(vec_unit);
            return;
        }
        let w = self.pesos[mejor];
        let eta = self.config.eta;
        let inv = 1.0 / (w + eta);
        let base = mejor * self.dim_vector;
        let mut norm_sq = 0.0f32;
        for i in 0..self.dim_vector {
            let v = (w * self.prototipos[base + i] + eta * vec_unit[i]) * inv;
            self.prototipos[base + i] = v;
            norm_sq += v * v;
        }
        if norm_sq > 1e-12 {
            let inv_n = 1.0 / norm_sq.sqrt();
            for i in 0..self.dim_vector {
                self.prototipos[base + i] *= inv_n;
            }
        }
        self.pesos[mejor] = w + eta;

        let af = self.config.alpha_frecuencia;
        let dec = 1.0 - af;
        for (m, f) in self.frecuencias.iter_mut().enumerate() {
            *f = (*f * dec) + if m == mejor { af } else { 0.0 };
        }
    }

    fn insertar(&mut self, vec_unit: &[f32]) {
        self.prototipos.extend_from_slice(vec_unit);
        self.pesos.push(1.0);
        self.frecuencias
            .push(1.0 / (self.config.max_prototipos.max(1) as f32));
        self.utilidades.push(1.0);
    }

    pub fn modular_utilidades(&mut self, etas: &[f32], piso: f32) {
        self.utilidades = pesos_modulacion_desde_eta(etas, piso);
    }

    pub fn transformar(&self, mapa_v1: &MapaActivacion) -> MapaActivacion {
        let k = self.config.tamano_k;
        let paso = self.config.paso.max(1);
        let n_proto = self.num_prototipos();
        let out_h = (mapa_v1.alto - k) / paso + 1;
        let out_w = (mapa_v1.ancho - k) / paso + 1;
        let mut datos = vec![0.0f32; out_h * out_w * n_proto];
        let mut buf = vec![0.0f32; self.dim_vector];

        for fy in 0..out_h {
            let y0 = fy * paso;
            for fx in 0..out_w {
                let x0 = fx * paso;
                if !self.extraer_parche_v2(mapa_v1, y0, x0, &mut buf) {
                    continue;
                }
                let base_out = (fy * out_w + fx) * n_proto;
                match self.config.modo {
                    ModoActivacion::SoftThreshold { tau } => {
                        for m in 0..n_proto {
                            let act = (dot(&buf, self.prototipo(m)) - tau).max(0.0);
                            if act > 0.0 {
                                datos[base_out + m] = act * self.utilidades[m];
                            }
                        }
                    }
                    ModoActivacion::SoftThresholdAbs { tau }
                    | ModoActivacion::PolaridadDual { tau } => {
                        for m in 0..n_proto {
                            let act = (dot(&buf, self.prototipo(m)).abs() - tau).max(0.0);
                            if act > 0.0 {
                                datos[base_out + m] = act * self.utilidades[m];
                            }
                        }
                    }
                }
            }
        }

        MapaActivacion {
            alto: out_h,
            ancho: out_w,
            canales: n_proto,
            datos,
        }
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;
    let mut ca = a.chunks_exact(8);
    let mut cb = b.chunks_exact(8);
    for (xa, xb) in ca.by_ref().zip(cb.by_ref()) {
        s0 += xa[0] * xb[0];
        s1 += xa[1] * xb[1];
        s2 += xa[2] * xb[2];
        s3 += xa[3] * xb[3];
        s4 += xa[4] * xb[4];
        s5 += xa[5] * xb[5];
        s6 += xa[6] * xb[6];
        s7 += xa[7] * xb[7];
    }
    let mut acc = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (&x, &y) in ca.remainder().iter().zip(cb.remainder().iter()) {
        acc += x * y;
    }
    acc
}

