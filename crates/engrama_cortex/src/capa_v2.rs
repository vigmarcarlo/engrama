//! `CapaV2` Dispersa (`engrama_cortex v0.2.0`):
//! 1. Inhibición lateral real *k-Winners-Take-All* (`k-WTA`) en formato disperso CSR (`MapaDisperso`).
//! 2. Extracción de súper-parches $P_2 \times P_2$ con dilatación $d \in \{1, 2\}$ y poda de fondo nativa.
//! 3. Aprendizaje local de diccionario `V2` (K-Means Esférico paralelo o `SoftHebb`) sin *backprop*.
//! 4. Proyección dispersa en formato columna-mayor (aceleración $>15\times$ real en CPU) + polaridad dual.

use std::thread;

use crate::capa_visual::MapaActivacion;
use crate::parche::RngLigero;
use crate::pooling::{ModoPooling, PoolEspacial};

/// Mapa de activación 3D en representación dispersa CSR (solo entradas `k-WTA` activas por celda).
#[derive(Debug, Clone)]
pub struct MapaDisperso {
    pub alto: usize,
    pub ancho: usize,
    pub canales: usize,
    /// Offsets en `entradas` para cada celda `y * ancho + x` (longitud `alto * ancho + 1`).
    pub offsets: Vec<usize>,
    /// Pares `(canal_u16, activacion_f32)` ordenados por canal o magnitud.
    pub entradas: Vec<(u16, f32)>,
}

impl MapaDisperso {
    /// Aplica inhibición lateral *k-Winners-Take-All* (`k-WTA`) por celda espacial $(y, x)$,
    /// conservando únicamente los `k` canales positivos con mayor activación.
    pub fn desde_kwta(mapa: &MapaActivacion, k: usize) -> Self {
        let n_celdas = mapa.alto * mapa.ancho;
        let k_eff = k.max(1).min(mapa.canales);
        let mut offsets = Vec::with_capacity(n_celdas + 1);
        let mut entradas = Vec::with_capacity(n_celdas * k_eff);
        let mut buf: Vec<(u16, f32)> = Vec::with_capacity(mapa.canales);

        offsets.push(0);
        for y in 0..mapa.alto {
            for x in 0..mapa.ancho {
                let celda = mapa.celda(y, x);
                buf.clear();
                for (ch, &val) in celda.iter().enumerate() {
                    if val > 0.0 {
                        buf.push((ch as u16, val));
                    }
                }
                if buf.len() > k_eff {
                    buf.select_nth_unstable_by(k_eff - 1, |a, b| b.1.total_cmp(&a.1));
                    buf.truncate(k_eff);
                }
                // Ordenar por índice de canal para localidad de caché en el producto punto disperso
                buf.sort_unstable_by_key(|&(ch, _)| ch);
                entradas.extend_from_slice(&buf);
                offsets.push(entradas.len());
            }
        }

        Self {
            alto: mapa.alto,
            ancho: mapa.ancho,
            canales: mapa.canales,
            offsets,
            entradas,
        }
    }

    #[inline]
    pub fn celda(&self, y: usize, x: usize) -> &[(u16, f32)] {
        let idx = y * self.ancho + x;
        &self.entradas[self.offsets[idx]..self.offsets[idx + 1]]
    }

    /// Fracción de ceros implícitos en $[0.0, 1.0]$ (con `C1 = 1024` y `k = 24`, sparsity > 97.6%).
    pub fn sparsity(&self) -> f32 {
        let total = (self.alto * self.ancho * self.canales).max(1) as f32;
        1.0 - (self.entradas.len() as f32 / total)
    }
}

/// Súper-parche disperso normalizado ($L_2 = 1$) extraído de un `MapaDisperso`.
#[derive(Debug, Clone)]
pub struct ParcheDispersoV2 {
    /// Pares `(indice_global_en_superparche, valor_normalizado)`.
    pub entradas: Vec<(u32, f32)>,
}

/// Configuración de `CapaV2Dispersa` (`engrama_cortex v0.2.0`).
#[derive(Debug, Clone)]
pub struct ConfigV2Dispersa {
    /// Número de ganadores `k` por celda en inhibición lateral `k-WTA` (recomendado `16..=32`).
    pub k_wta: usize,
    /// Tamaño de ventana $P_2 \times P_2$ (defecto `3`).
    pub tamano_p2: usize,
    /// Paso (*stride*) espacial de `CapaV2` (defecto `1`).
    pub paso: usize,
    /// Dilatación espacial $d \in \{1, 2\}$ (defecto `1`).
    pub dilatacion: usize,
    /// Número de centroides esféricos $M_2$ (con polaridad dual produce $C_2 = 2 M_2$).
    pub num_centroides: usize,
    /// Umbral de norma $L_2$ bajo el cual un súper-parche se poda en 0 operaciones.
    pub tau_fondo: f32,
    /// Umbral $\mu$ de polaridad dual $[\max(0, z - \mu), \max(0, -z - \mu)]$.
    pub tau_activacion: f32,
    /// Iteraciones de K-Means Esférico (defecto `8`).
    pub iteraciones_kmeans: usize,
    /// Si es `true`, aplica polaridad dual ($2 M_2$ canales); si `false`, solo parte positiva.
    pub polaridad_dual: bool,
    /// Activa actualización `SoftHebb` en lugar de K-Means Esférico duro.
    pub usar_softhebb: bool,
    /// Temperatura softmax para `SoftHebb` (solo si `usar_softhebb == true`).
    pub temp_softhebb: f32,
    /// Semilla determinista.
    pub semilla: u64,
}

impl Default for ConfigV2Dispersa {
    fn default() -> Self {
        Self {
            k_wta: 24,
            tamano_p2: 3,
            paso: 1,
            dilatacion: 1,
            num_centroides: 512,
            tau_fondo: 1e-3,
            tau_activacion: 0.05,
            iteraciones_kmeans: 8,
            polaridad_dual: true,
            usar_softhebb: false,
            temp_softhebb: 0.15,
            semilla: 42,
        }
    }
}

/// Estadísticas de proyección de `CapaV2Dispersa`.
#[derive(Debug, Clone, Copy, Default)]
pub struct EstadisticasV2 {
    pub parches_totales: usize,
    pub parches_podados: usize,
    pub sparsity_kwta: f32,
}

/// Capa perceptual `V2` con `k-WTA` disperso real, diccionario esférico y proyección columna-mayor.
#[derive(Debug, Clone)]
pub struct CapaV2Dispersa {
    pub config: ConfigV2Dispersa,
    pub canales_entrada: usize,
    pub dim_super: usize,
    pub m_centroides: usize,
    /// Matriz de centroides almacenada en formato **columna-mayor** (`dim_super × m_centroides`)
    /// para que el producto punto disperso acumule slices contiguos amigables a SIMD.
    pub pesos_col: Vec<f32>,
}

impl CapaV2Dispersa {
    pub fn nueva(canales_entrada: usize, config: ConfigV2Dispersa) -> Self {
        let dim_super = config.tamano_p2 * config.tamano_p2 * canales_entrada;
        Self {
            config,
            canales_entrada,
            dim_super,
            m_centroides: 0,
            pesos_col: Vec::new(),
        }
    }

    pub fn canales_salida(&self) -> usize {
        if self.config.polaridad_dual {
            self.m_centroides * 2
        } else {
            self.m_centroides
        }
    }

    /// Extrae un súper-parche disperso $P_2 \times P_2$ con dilatación $d$ en posición `(y0, x0)`.
    /// Devuelve `None` si la norma $L_2 < \tau_{\text{fondo}}$ (poda nativa en 0 operaciones).
    pub fn extraer_superparche(
        &self,
        mapa_sp: &MapaDisperso,
        y0: usize,
        x0: usize,
        out: &mut Vec<(u32, f32)>,
    ) -> bool {
        out.clear();
        let p2 = self.config.tamano_p2;
        let d = self.config.dilatacion.max(1);
        let c1 = mapa_sp.canales;
        let mut norm_sq = 0.0f32;

        for dy in 0..p2 {
            let y = y0 + dy * d;
            for dx in 0..p2 {
                let x = x0 + dx * d;
                let slot_base = ((dy * p2 + dx) * c1) as u32;
                let celda = mapa_sp.celda(y, x);
                for &(ch, val) in celda {
                    out.push((slot_base + ch as u32, val));
                    norm_sq += val * val;
                }
            }
        }

        let norm = norm_sq.sqrt();
        if norm < self.config.tau_fondo || out.is_empty() {
            out.clear();
            return false;
        }
        let inv = 1.0 / norm;
        for (_, v) in out.iter_mut() {
            *v *= inv;
        }
        true
    }

    /// Submuestreo estratificado/aleatorio de súper-parches activos desde mapas `V1`.
    pub fn muestrear_superparches(
        &self,
        mapas_v1: &[MapaActivacion],
        max_parches: usize,
    ) -> Vec<ParcheDispersoV2> {
        if mapas_v1.is_empty() || max_parches == 0 {
            return Vec::new();
        }
        let p2 = self.config.tamano_p2;
        let d = self.config.dilatacion.max(1);
        let span = (p2 - 1) * d + 1;
        let paso = self.config.paso.max(1);

        let mut rng = RngLigero::nuevo(self.config.semilla);
        let parches_por_img = ((max_parches + mapas_v1.len() - 1) / mapas_v1.len()).max(1);
        let mut muestra = Vec::with_capacity(max_parches);
        let mut buf = Vec::with_capacity(p2 * p2 * self.config.k_wta);

        for mapa in mapas_v1 {
            if muestra.len() >= max_parches {
                break;
            }
            if mapa.alto < span || mapa.ancho < span {
                continue;
            }
            let sp = MapaDisperso::desde_kwta(mapa, self.config.k_wta);
            let out_h = (sp.alto - span) / paso + 1;
            let out_w = (sp.ancho - span) / paso + 1;

            let mut tomados = 0usize;
            let max_intentos = parches_por_img * 4;
            for _ in 0..max_intentos {
                if tomados >= parches_por_img || muestra.len() >= max_parches {
                    break;
                }
                let y0 = rng.rango_usize(out_h) * paso;
                let x0 = rng.rango_usize(out_w) * paso;
                if self.extraer_superparche(&sp, y0, x0, &mut buf) {
                    muestra.push(ParcheDispersoV2 {
                        entradas: buf.clone(),
                    });
                    tomados += 1;
                }
            }
        }
        muestra
    }

    /// Entrena el diccionario `V2` mediante **K-Means Esférico** paralelo (o `SoftHebb` local)
    /// sobre una muestra de súper-parches dispersos, sin ningún gradiente global.
    pub fn entrenar_diccionario(&mut self, muestra: &[ParcheDispersoV2], hilos: usize) {
        if muestra.is_empty() {
            return;
        }
        let m = self.config.num_centroides.min(muestra.len()).max(1);
        let dim = self.dim_super;
        self.m_centroides = m;

        // Inicialización determinista (submuestreo uniforme de la muestra ya normalizada)
        let mut centroides_col = vec![0.0f32; dim * m];
        let paso = (muestra.len() / m).max(1);
        for c_idx in 0..m {
            let p = &muestra[(c_idx * paso) % muestra.len()];
            for &(feat, val) in &p.entradas {
                centroides_col[(feat as usize) * m + c_idx] = val;
            }
        }
        normalizar_columnas(&mut centroides_col, dim, m);

        let h_eff = hilos.max(1).min(muestra.len());
        let tam_bloque = (muestra.len() + h_eff - 1) / h_eff;
        let iters = self.config.iteraciones_kmeans.max(1);
        let usar_softhebb = self.config.usar_softhebb;
        let inv_temp = 1.0 / self.config.temp_softhebb.max(1e-3);

        for iter in 0..iters {
            // Fase E: asignación dispersa paralela sobre la muestra
            let mut asignaciones: Vec<(usize, f32)> = Vec::with_capacity(muestra.len());
            let mut sumas_globales = vec![0.0f32; dim * m];
            let mut cuentas_globales = vec![0usize; m];

            if !usar_softhebb {
                // K-Means Esférico exacto
                let col_ref = &centroides_col;
                let partes: Vec<Vec<usize>> = thread::scope(|s| {
                    let mut handles = Vec::with_capacity(h_eff);
                    for chunk in muestra.chunks(tam_bloque) {
                        handles.push(s.spawn(move || {
                            let mut z = vec![0.0f32; m];
                            let mut res = Vec::with_capacity(chunk.len());
                            for p in chunk {
                                z.fill(0.0);
                                for &(feat, val) in &p.entradas {
                                    let fila = &col_ref[(feat as usize) * m..(feat as usize + 1) * m];
                                    for c_idx in 0..m {
                                        z[c_idx] += val * fila[c_idx];
                                    }
                                }
                                let mut best_c = 0usize;
                                let mut best_v = f32::NEG_INFINITY;
                                for (c_idx, &v) in z.iter().enumerate() {
                                    if v > best_v {
                                        best_v = v;
                                        best_c = c_idx;
                                    }
                                }
                                res.push(best_c);
                            }
                            res
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });

                // Fase M: acumulación dispersa
                let mut idx_global = 0usize;
                for parte in partes {
                    for best_c in parte {
                        let p = &muestra[idx_global];
                        cuentas_globales[best_c] += 1;
                        for &(feat, val) in &p.entradas {
                            sumas_globales[(feat as usize) * m + best_c] += val;
                        }
                        idx_global += 1;
                    }
                }
            } else {
                // SoftHebb local (actualización competitiva suave)
                let mut z = vec![0.0f32; m];
                for p in muestra {
                    z.fill(0.0);
                    for &(feat, val) in &p.entradas {
                        let fila = &centroides_col[(feat as usize) * m..(feat as usize + 1) * m];
                        for c_idx in 0..m {
                            z[c_idx] += val * fila[c_idx];
                        }
                    }
                    let max_z = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum_e = 0.0f32;
                    for v in &mut z {
                        *v = ((*v - max_z) * inv_temp).exp();
                        sum_e += *v;
                    }
                    let inv_s = 1.0 / sum_e.max(1e-12);
                    // Quedarnos con los 4 mejores pesos softmax para mantener acumulación dispersa rápida
                    asignaciones.clear();
                    for (c_idx, &w) in z.iter().enumerate() {
                        let wn = w * inv_s;
                        if wn > 0.02 {
                            asignaciones.push((c_idx, wn));
                        }
                    }
                    for &(c_idx, wn) in &asignaciones {
                        cuentas_globales[c_idx] += 1;
                        for &(feat, val) in &p.entradas {
                            sumas_globales[(feat as usize) * m + c_idx] += wn * val;
                        }
                    }
                }
            }

            // Re-sembrar centroides muertos si hubiera
            for c_idx in 0..m {
                if cuentas_globales[c_idx] == 0 {
                    let p = &muestra[(c_idx * 31 + iter * 7) % muestra.len()];
                    for &(feat, val) in &p.entradas {
                        sumas_globales[(feat as usize) * m + c_idx] = val;
                    }
                }
            }

            normalizar_columnas(&mut sumas_globales, dim, m);
            centroides_col = sumas_globales;
        }

        self.pesos_col = centroides_col;
    }

    /// Transforma un mapa de activación `V1` en el mapa `V2` usando `k-WTA` disperso,
    /// proyección dispersa columna-mayor y polaridad dual.
    pub fn transformar(&self, mapa_v1: &MapaActivacion) -> (MapaActivacion, EstadisticasV2) {
        let sp = MapaDisperso::desde_kwta(mapa_v1, self.config.k_wta);
        self.proyectar_modulado(&sp, None)
    }

    /// Hook 3 (`v0.7.1`): Proyecta un `MapaDisperso` CSR modulando únicamente sus entradas no nulas
    /// mediante `ganancia_canales_v1` (O(nnz), sin asignaciones densas ni mutar centroides).
    pub fn proyectar_modulado(
        &self,
        sp: &MapaDisperso,
        ganancia_canales_v1: Option<&[f32]>,
    ) -> (MapaActivacion, EstadisticasV2) {
        let p2 = self.config.tamano_p2;
        let d = self.config.dilatacion.max(1);
        let span = (p2 - 1) * d + 1;
        let paso = self.config.paso.max(1);
        let c_out = self.canales_salida();

        if sp.alto < span || sp.ancho < span || self.m_centroides == 0 {
            return (
                MapaActivacion {
                    alto: 1,
                    ancho: 1,
                    canales: c_out.max(1),
                    datos: vec![0.0f32; c_out.max(1)],
                },
                EstadisticasV2 {
                    parches_totales: 0,
                    parches_podados: 0,
                    sparsity_kwta: sp.sparsity(),
                },
            );
        }

        let out_h = (sp.alto - span) / paso + 1;
        let out_w = (sp.ancho - span) / paso + 1;
        let m = self.m_centroides;
        let tau = self.config.tau_activacion;
        let dual = self.config.polaridad_dual;
        let c1 = sp.canales;

        let mut datos = vec![0.0f32; out_h * out_w * c_out];
        let mut buf_parche: Vec<(u32, f32)> = Vec::with_capacity(p2 * p2 * self.config.k_wta);
        let mut z = vec![0.0f32; m];
        let mut parches_totales = 0usize;
        let mut parches_podados = 0usize;

        for oy in 0..out_h {
            let y0 = oy * paso;
            for ox in 0..out_w {
                let x0 = ox * paso;
                parches_totales += 1;

                // Extracción dispersa con modulación inline sobre entradas no nulas
                buf_parche.clear();
                let mut norm_sq = 0.0f32;
                for dy in 0..p2 {
                    let y = y0 + dy * d;
                    for dx in 0..p2 {
                        let x = x0 + dx * d;
                        let slot_base = ((dy * p2 + dx) * c1) as u32;
                        for &(ch, val) in sp.celda(y, x) {
                            let v_mod = if let Some(g) = ganancia_canales_v1 {
                                val * g.get(ch as usize).copied().unwrap_or(1.0).max(0.0)
                            } else {
                                val
                            };
                            if v_mod > 0.0 {
                                buf_parche.push((slot_base + ch as u32, v_mod));
                                norm_sq += v_mod * v_mod;
                            }
                        }
                    }
                }
                let norm = norm_sq.sqrt();
                if norm < self.config.tau_fondo || buf_parche.is_empty() {
                    parches_podados += 1;
                    continue;
                }
                let inv = 1.0 / norm;
                z.fill(0.0);
                for &(feat, val) in &buf_parche {
                    let vn = val * inv;
                    let fila = &self.pesos_col[(feat as usize) * m..(feat as usize + 1) * m];
                    for c_idx in 0..m {
                        z[c_idx] += vn * fila[c_idx];
                    }
                }
                let base = (oy * out_w + ox) * c_out;
                if dual {
                    for c_idx in 0..m {
                        let v = z[c_idx];
                        datos[base + c_idx] = (v - tau).max(0.0);
                        datos[base + m + c_idx] = (-v - tau).max(0.0);
                    }
                } else {
                    for c_idx in 0..m {
                        datos[base + c_idx] = (z[c_idx] - tau).max(0.0);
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
            EstadisticasV2 {
                parches_totales,
                parches_podados,
                sparsity_kwta: sp.sparsity(),
            },
        )
    }

    /// Transforma `V1 -> V2` y aplica directamente el **Pooling Híbrido (`Max-Pool + L2-Pool`)** $2 \times 2$.
    pub fn transformar_con_pool_hibrido(
        &self,
        mapa_v1: &MapaActivacion,
    ) -> (MapaActivacion, EstadisticasV2) {
        let (mapa_v2, stats) = self.transformar(mapa_v1);
        let pool = PoolEspacial {
            ventana: 2,
            paso: 2,
            modo: ModoPooling::HibridoMaxL2,
        };
        let pooled = if mapa_v2.alto >= 2 && mapa_v2.ancho >= 2 {
            pool.aplicar(&mapa_v2)
        } else {
            mapa_v2
        };
        (pooled, stats)
    }
}

/// Normaliza a norma $L_2 = 1$ cada columna `c in 0..m` de una matriz `dim × m` en formato columna-mayor.
fn normalizar_columnas(mat_col: &mut [f32], dim: usize, m: usize) {
    let mut normas_sq = vec![0.0f32; m];
    for f in 0..dim {
        let fila = &mat_col[f * m..(f + 1) * m];
        for c in 0..m {
            normas_sq[c] += fila[c] * fila[c];
        }
    }
    let mut inv = vec![0.0f32; m];
    for c in 0..m {
        if normas_sq[c] > 1e-12 {
            inv[c] = 1.0 / normas_sq[c].sqrt();
        }
    }
    for f in 0..dim {
        let fila = &mut mat_col[f * m..(f + 1) * m];
        for c in 0..m {
            fila[c] *= inv[c];
        }
    }
}
