//! Consenso Geométrico entre Partes (`engrama_cortex v0.2.0` — *Capsule-like routing* sin *backprop*):
//! - Cada filtro activo $j$ de `V2` en posición $(y, x)$ aprende su desplazamiento esperado
//!   $\Delta_{j,c}$ hacia el centroide espacial de la clase $c$.
//! - En inferencia, cada parte activa emite un voto $\hat{p}_{j \to c} = (y, x) + \Delta_{j,c}$.
//! - La coherencia espacial (inversa de la dispersión $\sigma_c$) modula los *logits* de
//!   `CabezaResidual` y dispara la bandera de anomalía estructural (OOD) si $\min_c \sigma_c > \sigma_{\max}$.

use crate::capa_visual::MapaActivacion;

/// Configuración del módulo de enrutamiento geométrico.
#[derive(Debug, Clone, Copy)]
pub struct ConfigEnrutamiento {
    /// Dispersión espacial máxima admisible ($\sigma_{\max}$) antes de marcar anomalía estructural (OOD).
    pub sigma_max: f32,
    /// Peso $\beta \in [0, 1]$ del consenso geométrico al modular los *logits* de `CabezaResidual`.
    pub beta_consenso: f32,
    /// Umbral mínimo de activación para emitir un voto espacial.
    pub umbral_voto: f32,
}

impl Default for ConfigEnrutamiento {
    fn default() -> Self {
        Self {
            sigma_max: 0.22,
            beta_consenso: 0.15,
            umbral_voto: 0.02,
        }
    }
}

/// Resultado auditable del consenso geométrico para una imagen.
#[derive(Debug, Clone)]
pub struct ResultadoEnrutamiento {
    /// Puntuación de consenso $s_{\text{geo}}(c) = \exp(-\sigma_c^2 / (2 \sigma_{\max}^2)) \in [0, 1]$.
    pub puntajes_consenso: Vec<f32>,
    /// Dispersión espacial $\sigma_c$ de los votos recibidos para cada clase.
    pub dispersiones_sigma: Vec<f32>,
    /// Mínima dispersión entre todas las clases.
    pub min_dispersion: f32,
    /// Bandera de anomalía estructural (OOD) cuando las partes no forman una configuración coherente.
    pub anomalia_estructural: bool,
    /// Clase con mayor consenso geométrico.
    pub mejor_clase_geo: usize,
}

impl ResultadoEnrutamiento {
    /// Ruta causal legible para trazabilidad `.explicar()`.
    pub fn explicar(&self) -> String {
        let mejor_s = self
            .puntajes_consenso
            .get(self.mejor_clase_geo)
            .copied()
            .unwrap_or(0.0);
        format!(
            "enrutamiento_geo: mejor_clase={} consenso={:.4} min_sigma={:.4} anomalia_estructural={}",
            self.mejor_clase_geo, mejor_s, self.min_dispersion, self.anomalia_estructural
        )
    }
}

/// Motor de consenso geométrico entre partes sobre mapas `V2`.
#[derive(Debug, Clone)]
pub struct EnrutamientoGeometrico {
    pub config: ConfigEnrutamiento,
    pub num_clases: usize,
    pub num_canales: usize,
    /// Desplazamientos aprendidos $\Delta_{j,c} = (\Delta y, \Delta x)$ en orden `clase * num_canales + j`.
    pub desplazamientos: Vec<[f32; 2]>,
    /// Especificidad de cada canal $j$ para cada clase $c$ en `[0, 1]`.
    pub especificidad: Vec<f32>,
    // Acumuladores internos durante entrenamiento incremental
    acum_dy: Vec<f64>,
    acum_dx: Vec<f64>,
    acum_w: Vec<f64>,
}

impl EnrutamientoGeometrico {
    pub fn nuevo(num_clases: usize, num_canales: usize, config: ConfigEnrutamiento) -> Self {
        let total = num_clases * num_canales;
        Self {
            config,
            num_clases,
            num_canales,
            desplazamientos: vec![[0.0, 0.0]; total],
            especificidad: vec![0.0; total],
            acum_dy: vec![0.0; total],
            acum_dx: vec![0.0; total],
            acum_w: vec![0.0; total],
        }
    }

    /// Acumula localmente los desplazamientos hacia el centro $(0.5, 0.5)$ de un mapa `V2` de clase `clase_id`.
    pub fn acumular_mapa(&mut self, mapa_v2: &MapaActivacion, clase_id: usize) {
        if clase_id >= self.num_clases || mapa_v2.canales != self.num_canales {
            return;
        }
        let h = mapa_v2.alto.max(1) as f64;
        let w = mapa_v2.ancho.max(1) as f64;
        let base_c = clase_id * self.num_canales;
        let umbral = self.config.umbral_voto;

        for y in 0..mapa_v2.alto {
            let dy = 0.5 - ((y as f64 + 0.5) / h);
            for x in 0..mapa_v2.ancho {
                let dx = 0.5 - ((x as f64 + 0.5) / w);
                let celda = mapa_v2.celda(y, x);
                for (ch, &act) in celda.iter().enumerate() {
                    if act > umbral {
                        let a = act as f64;
                        let idx = base_c + ch;
                        self.acum_dy[idx] += a * dy;
                        self.acum_dx[idx] += a * dx;
                        self.acum_w[idx] += a;
                    }
                }
            }
        }
    }

    /// Finaliza el entrenamiento calculando $\Delta_{j,c}$ y la especificidad discriminativa por canal.
    pub fn finalizar_entrenamiento(&mut self) {
        let eps = 1e-9f64;
        let mut suma_por_canal = vec![0.0f64; self.num_canales];
        for c in 0..self.num_clases {
            let base = c * self.num_canales;
            for ch in 0..self.num_canales {
                suma_por_canal[ch] += self.acum_w[base + ch];
            }
        }

        for c in 0..self.num_clases {
            let base = c * self.num_canales;
            for ch in 0..self.num_canales {
                let idx = base + ch;
                let w = self.acum_w[idx];
                if w > eps {
                    self.desplazamientos[idx] =
                        [(self.acum_dy[idx] / w) as f32, (self.acum_dx[idx] / w) as f32];
                    self.especificidad[idx] = (w / (suma_por_canal[ch] + eps)) as f32;
                } else {
                    self.desplazamientos[idx] = [0.0, 0.0];
                    self.especificidad[idx] = 0.0;
                }
            }
        }
    }

    /// Entrena en lote sobre una colección de mapas `V2` y sus etiquetas.
    pub fn ajustar(&mut self, mapas_v2: &[MapaActivacion], etiquetas: &[u8]) {
        for (mapa, &y) in mapas_v2.iter().zip(etiquetas.iter()) {
            self.acumular_mapa(mapa, y as usize);
        }
        self.finalizar_entrenamiento();
    }

    /// Evalúa la coherencia geométrica de los votos espaciales emitidos por `mapa_v2`.
    pub fn evaluar(&self, mapa_v2: &MapaActivacion) -> ResultadoEnrutamiento {
        let h = mapa_v2.alto.max(1) as f32;
        let w = mapa_v2.ancho.max(1) as f32;
        let umbral = self.config.umbral_voto;
        let dos_sigma_sq = 2.0 * self.config.sigma_max.max(1e-4).powi(2);

        // Acumuladores de momentos de los votos por clase: sum(w), sum(w*py), sum(w*px), sum(w*(py^2+px^2))
        let mut sum_w = vec![0.0f64; self.num_clases];
        let mut sum_py = vec![0.0f64; self.num_clases];
        let mut sum_px = vec![0.0f64; self.num_clases];
        let mut sum_p2 = vec![0.0f64; self.num_clases];

        if mapa_v2.canales == self.num_canales {
            for y in 0..mapa_v2.alto {
                let yn = (y as f32 + 0.5) / h;
                for x in 0..mapa_v2.ancho {
                    let xn = (x as f32 + 0.5) / w;
                    let celda = mapa_v2.celda(y, x);
                    for (ch, &act) in celda.iter().enumerate() {
                        if act <= umbral {
                            continue;
                        }
                        for c in 0..self.num_clases {
                            let idx = c * self.num_canales + ch;
                            let esp = self.especificidad[idx];
                            if esp <= 1e-4 {
                                continue;
                            }
                            let peso = (act * esp) as f64;
                            let delta = self.desplazamientos[idx];
                            let py = (yn + delta[0]) as f64;
                            let px = (xn + delta[1]) as f64;
                            sum_w[c] += peso;
                            sum_py[c] += peso * py;
                            sum_px[c] += peso * px;
                            sum_p2[c] += peso * (py * py + px * px);
                        }
                    }
                }
            }
        }

        let mut puntajes_consenso = vec![0.0f32; self.num_clases];
        let mut dispersiones_sigma = vec![f32::INFINITY; self.num_clases];
        let mut min_dispersion = f32::INFINITY;
        let mut mejor_clase_geo = 0usize;
        let mut mejor_puntaje = -1.0f32;

        for c in 0..self.num_clases {
            if sum_w[c] > 1e-9 {
                let my = sum_py[c] / sum_w[c];
                let mx = sum_px[c] / sum_w[c];
                let var = (sum_p2[c] / sum_w[c] - (my * my + mx * mx)).max(0.0) as f32;
                let sigma = var.sqrt();
                let score = (-var / dos_sigma_sq).exp();
                dispersiones_sigma[c] = sigma;
                puntajes_consenso[c] = score;
                if sigma < min_dispersion {
                    min_dispersion = sigma;
                }
                if score > mejor_puntaje {
                    mejor_puntaje = score;
                    mejor_clase_geo = c;
                }
            }
        }

        let anomalia_estructural =
            !min_dispersion.is_finite() || min_dispersion > self.config.sigma_max;

        ResultadoEnrutamiento {
            puntajes_consenso,
            dispersiones_sigma,
            min_dispersion,
            anomalia_estructural,
            mejor_clase_geo,
        }
    }

    /// Modula los *logits* producidos por `CabezaResidual` combinándolos con el consenso geométrico.
    pub fn modular_logits(&self, logits_residual: &[f32], res: &ResultadoEnrutamiento) -> Vec<f32> {
        let beta = self.config.beta_consenso.clamp(0.0, 1.0);
        let mut out = Vec::with_capacity(logits_residual.len());
        for (c, &logit) in logits_residual.iter().enumerate() {
            let s_geo = res.puntajes_consenso.get(c).copied().unwrap_or(0.0);
            out.push((1.0 - beta) * logit + beta * s_geo);
        }
        out
    }

    /// Hook 4 (`v0.7.1`): Genera ganancias *top-down* en `[piso, 1.0]` dirigidas a los canales
    /// característicos de `clases_objetivo` usando `self.especificidad`.
    pub fn generar_priming_canales(&self, clases_objetivo: &[usize], piso: f32) -> Vec<f32> {
        let piso_c = piso.clamp(0.0, 1.0);
        if self.num_canales == 0 || clases_objetivo.is_empty() {
            return vec![1.0; self.num_canales];
        }
        let mut puntajes = vec![0.0f32; self.num_canales];
        let mut max_p = 0.0f32;
        for ch in 0..self.num_canales {
            let mut best = 0.0f32;
            for &c in clases_objetivo {
                if c < self.num_clases {
                    let e = self.especificidad[c * self.num_canales + ch];
                    if e > best {
                        best = e;
                    }
                }
            }
            puntajes[ch] = best;
            if best > max_p {
                max_p = best;
            }
        }
        if max_p <= 1e-9 {
            return vec![1.0; self.num_canales];
        }
        let inv = 1.0 / max_p;
        puntajes
            .into_iter()
            .map(|p| piso_c + (1.0 - piso_c) * (p * inv))
            .collect()
    }
}
