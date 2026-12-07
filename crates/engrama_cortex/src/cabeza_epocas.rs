//! `CabezaCortex`: combina el `ProyectorMahalanobis` de `engrama_core` v6
//! (para apagar direcciones de fondo natural mediante $\eta^2$ en espacio blanqueado)
//! con **refinamiento competitivo multi-época GLVQ** (atracción/repulsión local sobre prototipos).

use std::thread;
use std::time::Instant;

use engrama_core::{ProyectorMahalanobis, Salida};

use crate::parche::RngLigero;

#[derive(Debug, Clone, Copy)]
pub struct ConfigCabezaCortex {
    pub usar_mahalanobis: bool,
    pub lambda_cov: f64,
    pub piso_isotropico: f64,
    pub prototipos_por_clase: usize,
    pub epocas_glvq: usize,
    pub lr_inicial: f64,
    pub lr_final: f64,
    pub temperatura_glvq: f64,
    pub tam_minilote_glvq: usize,
    pub top_k_inferencia: usize,
    pub semilla: u64,
    pub num_hilos: usize,
}

impl Default for ConfigCabezaCortex {
    fn default() -> Self {
        let hilos = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            usar_mahalanobis: true,
            lambda_cov: 0.30,
            piso_isotropico: 0.12,
            prototipos_por_clase: 64,
            epocas_glvq: 6,
            lr_inicial: 0.12,
            lr_final: 0.01,
            temperatura_glvq: 4.0,
            tam_minilote_glvq: 256,
            top_k_inferencia: 11,
            semilla: 42,
            num_hilos: hilos,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ResumenEpoca {
    pub epoca: usize,
    pub acc_train: f64,
    pub tiempo_s: f64,
    pub num_errores: usize,
}

#[derive(Debug, Clone)]
pub struct CabezaCortex {
    pub config: ConfigCabezaCortex,
    pub dim: usize,
    pub num_clases: usize,
    pub proyector: Option<ProyectorMahalanobis>,
    /// Prototipos contiguos (`num_prototipos * dim`), norma L2 = 1.
    prototipos: Vec<f64>,
    clases_proto: Vec<u8>,
}

impl CabezaCortex {
    pub fn nueva(config: ConfigCabezaCortex) -> Self {
        Self {
            config,
            dim: 0,
            num_clases: 0,
            proyector: None,
            prototipos: Vec::new(),
            clases_proto: Vec::new(),
        }
    }

    pub fn num_prototipos(&self) -> usize {
        self.clases_proto.len()
    }

    /// Proyecta una matriz plana `(n × dim)` usando `ProyectorMahalanobis` (si está activo)
    /// y normaliza cada fila a norma $L_2 = 1$ en paralelo.
    pub fn proyectar_lote(&self, x: &[f64], dim: usize) -> Vec<f64> {
        let n = x.len() / dim;
        let hilos = self.config.num_hilos.max(1).min(n.max(1));
        let tam_bloque = (n + hilos - 1) / hilos;
        let proy = self.proyector.as_ref();

        let mut partes = Vec::with_capacity(hilos);
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(hilos);
            for b in 0..hilos {
                let ini = b * tam_bloque;
                let fin = (ini + tam_bloque).min(n);
                if ini >= fin {
                    continue;
                }
                let slice = &x[ini * dim..fin * dim];
                handles.push(s.spawn(move || {
                    let mut out = Vec::with_capacity(slice.len());
                    for i in 0..(fin - ini) {
                        let fila = &slice[i * dim..(i + 1) * dim];
                        let mut z = if let Some(p) = proy {
                            p.proyectar(fila)
                        } else {
                            fila.to_vec()
                        };
                        normalizar_l2(&mut z);
                        out.extend_from_slice(&z);
                    }
                    out
                }));
            }
            for h in handles {
                partes.push(h.join().expect("hilo proyección falló"));
            }
        });

        let mut total = Vec::with_capacity(x.len());
        for p in partes {
            total.extend_from_slice(&p);
        }
        total
    }

    /// Entrena la cabeza:
    /// 1) Ajusta `ProyectorMahalanobis` (v6) si `usar_mahalanobis=true`.
    /// 2) Inicializa `K` prototipos por clase mediante K-means ligero intra-clase.
    /// 3) Ejecuta `epocas_glvq` épocas de refinamiento local atracción/repulsión (GLVQ).
    /// Devuelve `(resumenes_por_epoca, indices_errores_finales, tiempo_mahalanobis_s)`.
    pub fn entrenar(
        &mut self,
        x_raw: &[f64],
        dim: usize,
        y: &[u8],
    ) -> (Vec<ResumenEpoca>, Vec<usize>, f64) {
        let n = y.len();
        assert_eq!(x_raw.len(), n * dim);
        self.dim = dim;
        self.num_clases = (y.iter().copied().max().unwrap_or(0) as usize) + 1;

        // 1. Ajustar ProyectorMahalanobis de engrama_core v6
        let t_mah = Instant::now();
        if self.config.usar_mahalanobis {
            let objetivos: Vec<Salida> = y.iter().map(|&c| Salida::Entero(c as i64)).collect();
            let proy = ProyectorMahalanobis::ajustar(
                x_raw,
                dim,
                Some(&objetivos),
                false,
                self.config.lambda_cov,
                self.config.piso_isotropico,
            )
            .expect("error ajustando ProyectorMahalanobis v6");
            self.proyector = Some(proy);
        } else {
            self.proyector = None;
        }
        let z_tr = self.proyectar_lote(x_raw, dim);
        let tiempo_mah_s = t_mah.elapsed().as_secs_f64();

        // 2. Inicializar K prototipos por clase (muestreo + 1 pasada de consolidación intra-clase)
        let mut rng = RngLigero::nuevo(self.config.semilla);
        self.prototipos.clear();
        self.clases_proto.clear();

        for cls in 0..self.num_clases {
            let mut idxs: Vec<usize> = (0..n).filter(|&i| y[i] as usize == cls).collect();
            if idxs.is_empty() {
                continue;
            }
            rng.barajar(&mut idxs);
            let k_c = self.config.prototipos_por_clase.min(idxs.len()).max(1);
            let inicio_p = self.clases_proto.len();
            for &idx in &idxs[..k_c] {
                self.prototipos
                    .extend_from_slice(&z_tr[idx * dim..(idx + 1) * dim]);
                self.clases_proto.push(cls as u8);
            }
            // 1 pasada rápida de consolidación intra-clase para centrar prototipos
            let mut pesos = vec![1.0f64; k_c];
            for &idx in &idxs[k_c..] {
                let z = &z_tr[idx * dim..(idx + 1) * dim];
                let mut best = 0usize;
                let mut best_d2 = f64::INFINITY;
                for j in 0..k_c {
                    let p = &self.prototipos[(inicio_p + j) * dim..(inicio_p + j + 1) * dim];
                    let d2 = l2_sq(z, p);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best = j;
                    }
                }
                let w = pesos[best];
                let inv = 1.0 / (w + 1.0);
                let base = (inicio_p + best) * dim;
                for d in 0..dim {
                    self.prototipos[base + d] = (w * self.prototipos[base + d] + z[d]) * inv;
                }
                normalizar_l2(&mut self.prototipos[base..base + dim]);
                pesos[best] = w + 1.0;
            }
        }

        // 3. Épocas de refinamiento local GLVQ PARALELIZADAS por mini-lotes (atracción/repulsión)
        let mut orden: Vec<usize> = (0..n).collect();
        let mut resumenes = Vec::with_capacity(self.config.epocas_glvq);
        let mut errores_ultimos = Vec::new();
        let n_proto = self.num_prototipos();
        let batch_sz = self.config.tam_minilote_glvq.max(32);
        let hilos = self.config.num_hilos.max(1);

        for ep in 0..self.config.epocas_glvq {
            let t_ep = Instant::now();
            rng.barajar(&mut orden);

            let frac = if self.config.epocas_glvq <= 1 {
                0.0
            } else {
                (ep as f64) / ((self.config.epocas_glvq - 1) as f64)
            };
            let lr = self.config.lr_inicial * (1.0 - frac) + self.config.lr_final * frac;
            let temp = self.config.temperatura_glvq;

            let mut aciertos = 0usize;
            errores_ultimos.clear();

            for lote in orden.chunks(batch_sz) {
                let protos_ref = &self.prototipos;
                let clases_ref = &self.clases_proto;
                let z_ref = &z_tr;
                let h_eff = hilos.min(lote.len().max(1));
                let sub = (lote.len() + h_eff - 1) / h_eff;

                let mut parciales = Vec::with_capacity(h_eff);
                thread::scope(|s| {
                    let mut handles = Vec::with_capacity(h_eff);
                    for sub_lote in lote.chunks(sub) {
                        handles.push(s.spawn(move || {
                            let mut deltas = vec![0.0f64; n_proto * dim];
                            let mut counts = vec![0u32; n_proto];
                            let mut ok_local = 0usize;
                            let mut err_local = Vec::new();

                            for &idx in sub_lote {
                                let z = &z_ref[idx * dim..(idx + 1) * dim];
                                let cls = y[idx];

                                let mut i_pos = 0usize;
                                let mut d_pos = f64::INFINITY;
                                let mut i_neg = 0usize;
                                let mut d_neg = f64::INFINITY;

                                for m in 0..n_proto {
                                    let p = &protos_ref[m * dim..(m + 1) * dim];
                                    let d2 = l2_sq(z, p);
                                    if clases_ref[m] == cls {
                                        if d2 < d_pos {
                                            d_pos = d2;
                                            i_pos = m;
                                        }
                                    } else if d2 < d_neg {
                                        d_neg = d2;
                                        i_neg = m;
                                    }
                                }

                                if d_pos < d_neg {
                                    ok_local += 1;
                                } else {
                                    err_local.push(idx);
                                }

                                let denom = d_pos + d_neg + 1e-9;
                                let mu = (d_pos - d_neg) / denom;
                                if mu > -0.35 {
                                    let sig = 1.0 / (1.0 + (-temp * mu).exp());
                                    let phi_prime = temp * sig * (1.0 - sig);
                                    let f_pos =
                                        lr * phi_prime * (2.0 * d_neg / (denom * denom)).min(2.0);
                                    let f_neg =
                                        lr * phi_prime * (2.0 * d_pos / (denom * denom)).min(2.0);

                                    let bp = i_pos * dim;
                                    for d in 0..dim {
                                        deltas[bp + d] += f_pos * (z[d] - protos_ref[bp + d]);
                                    }
                                    counts[i_pos] += 1;

                                    let bn = i_neg * dim;
                                    for d in 0..dim {
                                        deltas[bn + d] -= f_neg * (z[d] - protos_ref[bn + d]);
                                    }
                                    counts[i_neg] += 1;
                                }
                            }
                            (deltas, counts, ok_local, err_local)
                        }));
                    }
                    for h in handles {
                        parciales.push(h.join().expect("hilo GLVQ falló"));
                    }
                });

                // Reducir y aplicar deltas promediados por prototipo activo en el mini-lote
                let mut tot_deltas = vec![0.0f64; n_proto * dim];
                let mut tot_counts = vec![0u32; n_proto];
                for (dl, ct, ok_l, err_l) in parciales {
                    aciertos += ok_l;
                    errores_ultimos.extend_from_slice(&err_l);
                    for m in 0..n_proto {
                        if ct[m] > 0 {
                            tot_counts[m] += ct[m];
                            let b = m * dim;
                            for d in 0..dim {
                                tot_deltas[b + d] += dl[b + d];
                            }
                        }
                    }
                }
                for m in 0..n_proto {
                    let c = tot_counts[m];
                    if c > 0 {
                        let inv_c = 1.0 / (c as f64).sqrt();
                        let b = m * dim;
                        for d in 0..dim {
                            self.prototipos[b + d] += tot_deltas[b + d] * inv_c;
                        }
                        normalizar_l2(&mut self.prototipos[b..b + dim]);
                    }
                }
            }

            resumenes.push(ResumenEpoca {
                epoca: ep + 1,
                acc_train: (aciertos as f64) / (n as f64),
                tiempo_s: t_ep.elapsed().as_secs_f64(),
                num_errores: errores_ultimos.len(),
            });
        }

        // Si epocas_glvq == 0, evaluar errores sobre entrenamiento para minería si se requiere
        if self.config.epocas_glvq == 0 {
            let preds = self.predecir_z_paralelo(&z_tr);
            for (i, (&p, &lbl)) in preds.iter().zip(y.iter()).enumerate() {
                if p != lbl {
                    errores_ultimos.push(i);
                }
            }
        }

        (resumenes, errores_ultimos, tiempo_mah_s)
    }

    /// Evalúa en paralelo un lote de descriptores crudos y devuelve `(accuracy, infer_ms)`.
    pub fn evaluar_lote(&self, x_raw: &[f64], y: &[u8]) -> (f64, f64) {
        let t0 = Instant::now();
        let z = self.proyectar_lote(x_raw, self.dim);
        let preds = self.predecir_z_paralelo(&z);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;

        let ok = preds
            .iter()
            .zip(y.iter())
            .filter(|(&p, &lbl)| p == lbl)
            .count();
        ((ok as f64) / (y.len().max(1) as f64), ms)
    }

    /// Evalúa con *Test-Time Augmentation* (TTA): promedia los vectores proyectados `z`
    /// de la imagen original y su espejo horizontal antes de votar.
    pub fn evaluar_lote_tta(&self, x_orig: &[f64], x_flip: &[f64], y: &[u8]) -> (f64, f64) {
        let t0 = Instant::now();
        let mut z1 = self.proyectar_lote(x_orig, self.dim);
        let z2 = self.proyectar_lote(x_flip, self.dim);
        let n = y.len();
        for i in 0..n {
            let b = i * self.dim;
            for d in 0..self.dim {
                z1[b + d] = 0.5 * (z1[b + d] + z2[b + d]);
            }
            normalizar_l2(&mut z1[b..b + self.dim]);
        }
        let preds = self.predecir_z_paralelo(&z1);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ok = preds
            .iter()
            .zip(y.iter())
            .filter(|(&p, &lbl)| p == lbl)
            .count();
        ((ok as f64) / (n.max(1) as f64), ms)
    }

    fn predecir_z_paralelo(&self, z_all: &[f64]) -> Vec<u8> {
        let dim = self.dim;
        let n = z_all.len() / dim;
        let n_proto = self.num_prototipos();
        let k_top = self.config.top_k_inferencia.min(n_proto).max(1);
        let num_clases = self.num_clases;
        let hilos = self.config.num_hilos.max(1).min(n.max(1));
        let tam_bloque = (n + hilos - 1) / hilos;

        let mut partes = Vec::with_capacity(hilos);
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(hilos);
            for b in 0..hilos {
                let ini = b * tam_bloque;
                let fin = (ini + tam_bloque).min(n);
                if ini >= fin {
                    continue;
                }
                let slice = &z_all[ini * dim..fin * dim];
                handles.push(s.spawn(move || {
                    let mut preds = Vec::with_capacity(fin - ini);
                    let mut dists = vec![(0usize, 0.0f64); n_proto];
                    let mut votos = vec![0.0f64; num_clases];

                    for i in 0..(fin - ini) {
                        let z = &slice[i * dim..(i + 1) * dim];
                        for m in 0..n_proto {
                            let p = &self.prototipos[m * dim..(m + 1) * dim];
                            dists[m] = (m, l2_sq(z, p));
                        }
                        if k_top < n_proto {
                            dists.select_nth_unstable_by(k_top - 1, |a, b| {
                                a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
                            });
                        }
                        votos.fill(0.0);
                        let min_d2 = dists[..k_top]
                            .iter()
                            .map(|x| x.1)
                            .fold(f64::INFINITY, f64::min);
                        let escala = (min_d2 * 0.5).max(0.05);
                        for &(m, d2) in &dists[..k_top] {
                            let w = (-(d2 - min_d2) / escala).exp();
                            votos[self.clases_proto[m] as usize] += w;
                        }
                        let mut mejor_c = 0usize;
                        let mut mejor_v = -1.0f64;
                        for (c, &v) in votos.iter().enumerate() {
                            if v > mejor_v {
                                mejor_v = v;
                                mejor_c = c;
                            }
                        }
                        preds.push(mejor_c as u8);
                    }
                    preds
                }));
            }
            for h in handles {
                partes.push(h.join().expect("hilo inferencia CabezaCortex falló"));
            }
        });

        let mut total = Vec::with_capacity(n);
        for p in partes {
            total.extend_from_slice(&p);
        }
        total
    }
}

#[inline]
fn l2_sq(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        acc += d * d;
    }
    acc
}

#[inline]
fn normalizar_l2(v: &mut [f64]) {
    let n2: f64 = v.iter().map(|x| x * x).sum();
    if n2 > 1e-12 {
        let inv = 1.0 / n2.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cabeza_cortex_mejora_con_mahalanobis_y_epocas_glvq() {
        // Dos clases linealmente separables con 4 dimensiones de ruido
        let mut x = Vec::new();
        let mut y = Vec::new();
        let mut rng = RngLigero::nuevo(123);
        for i in 0..200 {
            let cls = (i % 2) as u8;
            let señal = if cls == 0 { -1.0 } else { 1.0 };
            let r1 = (rng.siguiente_u64() % 1000) as f64 / 500.0 - 1.0;
            let r2 = (rng.siguiente_u64() % 1000) as f64 / 500.0 - 1.0;
            x.extend_from_slice(&[señal, r1 * 3.0, r2 * 3.0, r1 - r2]);
            y.push(cls);
        }
        let cfg = ConfigCabezaCortex {
            usar_mahalanobis: true,
            prototipos_por_clase: 4,
            epocas_glvq: 5,
            num_hilos: 2,
            ..Default::default()
        };
        let mut cab = CabezaCortex::nueva(cfg);
        let (res, _, _) = cab.entrenar(&x, 4, &y);
        assert_eq!(res.len(), 5);
        let (acc, _) = cab.evaluar_lote(&x, &y);
        assert!(acc > 0.90, "acc esperada > 90%, obtenida {acc}");
    }
}

