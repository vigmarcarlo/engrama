//! Índice espacial online en 2 niveles (`IndiceIVF`) con poda exacta por desigualdad triangular.
//!
//! 0 dependencias externas (Rust `std`). Garantiza paridad exacta con el escaneo lineal tanto
//! en métrica `Euclidiana` ($L_2$) como en `Coseno` (vía distancia de cuerda exacta en la esfera
//! unitaria: $\|\hat{x} - \hat{y}\|_2 = \sqrt{2\, d_{\cos}(x, y)}$).

use crate::tipos::MetricaDistancia;

const EPS_PODA: f64 = 1e-9;

#[inline]
pub(crate) fn l2_dist_sq(a: &[f64], b: &[f64]) -> f64 {
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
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

#[inline]
fn l2_dist(a: &[f64], b: &[f64]) -> f64 {
    l2_dist_sq(a, b).sqrt()
}

#[inline]
fn normalizar_a_esfera(v: &[f64], out: &mut [f64]) -> bool {
    let mut n2 = 0.0f64;
    for &x in v {
        n2 += x * x;
    }
    let norm = n2.sqrt();
    if norm <= 1e-12 {
        for o in out.iter_mut() {
            *o = 0.0;
        }
        return true; // vector nulo
    }
    let inv = 1.0 / norm;
    for (o, &x) in out.iter_mut().zip(v.iter()) {
        *o = x * inv;
    }
    false
}

#[inline]
fn dist_espacio_metrico(
    q_metrico: &[f64],
    q_nulo: bool,
    p_raw: &[f64],
    p_norma: f64,
    metrica: MetricaDistancia,
) -> f64 {
    match metrica {
        MetricaDistancia::Euclidiana => l2_dist(q_metrico, p_raw),
        MetricaDistancia::Coseno => {
            if q_nulo || p_norma <= 1e-12 {
                // d_cos = 1.0 -> chord = sqrt(2)
                return std::f64::consts::SQRT_2;
            }
            let mut dot = 0.0f64;
            for (&qx, &px) in q_metrico.iter().zip(p_raw.iter()) {
                dot += qx * px;
            }
            let cos = (dot / p_norma).clamp(-1.0, 1.0);
            (2.0 * (1.0 - cos)).max(0.0).sqrt()
        }
    }
}

#[inline]
fn a_distancia_real(d_metrica: f64, metrica: MetricaDistancia) -> f64 {
    match metrica {
        MetricaDistancia::Euclidiana => d_metrica,
        MetricaDistancia::Coseno => (0.5 * d_metrica * d_metrica).min(2.0),
    }
}

#[inline]
fn radio_a_metrica(r: f64, metrica: MetricaDistancia) -> f64 {
    match metrica {
        MetricaDistancia::Euclidiana => r,
        MetricaDistancia::Coseno => (2.0 * r.max(0.0)).sqrt(),
    }
}

#[derive(Debug, Clone)]
struct ClusterIVF {
    centroide: Vec<f64>,
    radio_env: f64,
    miembros: Vec<usize>,
    dist_miembros: Vec<f64>,
    tiene_cero: bool,
}

/// Índice IVF online con poda exacta por desigualdad triangular (cluster + miembro + top-k).
#[derive(Debug, Clone)]
pub(crate) struct IndiceIVF {
    dim: usize,
    metrica: MetricaDistancia,
    clusters: Vec<ClusterIVF>,
    cluster_de: Vec<usize>,
}

impl IndiceIVF {
    /// Construye un índice IVF compacto sobre los `n` prototipos actuales en `datos`.
    pub(crate) fn construir(
        datos: &[f64],
        normas: &[f64],
        dim: usize,
        n: usize,
        metrica: MetricaDistancia,
    ) -> Self {
        if n == 0 || dim == 0 {
            return Self {
                dim,
                metrica,
                clusters: Vec::new(),
                cluster_de: Vec::new(),
            };
        }

        let k_clusters = ((n as f64).sqrt().ceil() as usize).clamp(4, 128).min(n);
        let paso = (n / k_clusters).max(1);
        let mut centroides: Vec<Vec<f64>> = Vec::with_capacity(k_clusters);
        let mut buf = vec![0.0f64; dim];

        for c in 0..k_clusters {
            let idx = (c * paso) % n;
            let p = &datos[idx * dim..(idx + 1) * dim];
            if metrica == MetricaDistancia::Coseno {
                normalizar_a_esfera(p, &mut buf);
                centroides.push(buf.clone());
            } else {
                centroides.push(p.to_vec());
            }
        }

        let mut asignacion = vec![0usize; n];
        // 2 iteraciones rápidas de Lloyd para compactar radios envolventes
        for iter in 0..2 {
            for i in 0..n {
                let p = &datos[i * dim..(i + 1) * dim];
                let p_norm = normas[i];
                let p_ref: &[f64] = if metrica == MetricaDistancia::Coseno {
                    normalizar_a_esfera(p, &mut buf);
                    &buf
                } else {
                    p
                };
                let mut best_c = 0usize;
                let mut best_d = f64::INFINITY;
                for (c, cen) in centroides.iter().enumerate() {
                    let d = if metrica == MetricaDistancia::Coseno && p_norm <= 1e-12 {
                        0.0
                    } else {
                        l2_dist(p_ref, cen)
                    };
                    if d < best_d {
                        best_d = d;
                        best_c = c;
                    }
                }
                asignacion[i] = best_c;
            }

            if iter < 1 {
                let mut sumas = vec![vec![0.0f64; dim]; k_clusters];
                let mut conteos = vec![0usize; k_clusters];
                for i in 0..n {
                    let c = asignacion[i];
                    let p = &datos[i * dim..(i + 1) * dim];
                    let p_ref: &[f64] = if metrica == MetricaDistancia::Coseno {
                        normalizar_a_esfera(p, &mut buf);
                        &buf
                    } else {
                        p
                    };
                    for (s, &v) in sumas[c].iter_mut().zip(p_ref.iter()) {
                        *s += v;
                    }
                    conteos[c] += 1;
                }
                for c in 0..k_clusters {
                    if conteos[c] > 0 {
                        let inv = 1.0 / (conteos[c] as f64);
                        for (cen_v, &sum_v) in centroides[c].iter_mut().zip(sumas[c].iter()) {
                            *cen_v = sum_v * inv;
                        }
                    }
                }
            }
        }

        let mut clusters: Vec<ClusterIVF> = centroides
            .into_iter()
            .map(|centroide| ClusterIVF {
                centroide,
                radio_env: 0.0,
                miembros: Vec::new(),
                dist_miembros: Vec::new(),
                tiene_cero: false,
            })
            .collect();

        for i in 0..n {
            let c = asignacion[i];
            let p = &datos[i * dim..(i + 1) * dim];
            let p_nulo = metrica == MetricaDistancia::Coseno && normas[i] <= 1e-12;
            let d = if metrica == MetricaDistancia::Coseno {
                normalizar_a_esfera(p, &mut buf);
                l2_dist(&buf, &clusters[c].centroide)
            } else {
                l2_dist(p, &clusters[c].centroide)
            };
            clusters[c].miembros.push(i);
            clusters[c].dist_miembros.push(d);
            if d > clusters[c].radio_env {
                clusters[c].radio_env = d;
            }
            if p_nulo {
                clusters[c].tiene_cero = true;
            }
        }

        // Eliminar clusters vacíos y compactar mapa `cluster_de`
        let mut clusters_no_vacios = Vec::with_capacity(clusters.len());
        let mut cluster_de = vec![0usize; n];
        for cl in clusters {
            if !cl.miembros.is_empty() {
                let nuevo_id = clusters_no_vacios.len();
                for &m in &cl.miembros {
                    cluster_de[m] = nuevo_id;
                }
                clusters_no_vacios.push(cl);
            }
        }

        Self {
            dim,
            metrica,
            clusters: clusters_no_vacios,
            cluster_de,
        }
    }

    #[inline]
    pub(crate) fn metrica(&self) -> MetricaDistancia {
        self.metrica
    }

    #[inline]
    pub(crate) fn num_clusters(&self) -> usize {
        self.clusters.len()
    }

    /// Inserta online el prototipo `idx` y divide el clúster si crece demasiado.
    pub(crate) fn insertar(
        &mut self,
        idx: usize,
        proto: &[f64],
        norma: f64,
        datos: &[f64],
        normas: &[f64],
    ) {
        let mut buf = vec![0.0f64; self.dim];
        let p_nulo = self.metrica == MetricaDistancia::Coseno && norma <= 1e-12;
        let p_ref: &[f64] = if self.metrica == MetricaDistancia::Coseno {
            normalizar_a_esfera(proto, &mut buf);
            &buf
        } else {
            proto
        };

        let mut best_c = 0usize;
        let mut best_d = f64::INFINITY;
        for (c, cl) in self.clusters.iter().enumerate() {
            let d = l2_dist(p_ref, &cl.centroide);
            if d < best_d {
                best_d = d;
                best_c = c;
            }
        }

        if self.clusters.is_empty() {
            self.clusters.push(ClusterIVF {
                centroide: p_ref.to_vec(),
                radio_env: 0.0,
                miembros: vec![idx],
                dist_miembros: vec![0.0],
                tiene_cero: p_nulo,
            });
            if idx >= self.cluster_de.len() {
                self.cluster_de.resize(idx + 1, 0);
            }
            self.cluster_de[idx] = 0;
            return;
        }

        let cl = &mut self.clusters[best_c];
        cl.miembros.push(idx);
        cl.dist_miembros.push(best_d);
        if best_d > cl.radio_env {
            cl.radio_env = best_d;
        }
        if p_nulo {
            cl.tiene_cero = true;
        }
        if idx >= self.cluster_de.len() {
            self.cluster_de.resize(idx + 1, 0);
        }
        self.cluster_de[idx] = best_c;

        let n_tot = self.cluster_de.len();
        let max_tam = (2 * ((n_tot as f64).sqrt().ceil() as usize)).max(48);
        if cl.miembros.len() > max_tam && self.clusters.len() < 256 {
            self.dividir_cluster(best_c, datos, normas);
        }
    }

    fn dividir_cluster(&mut self, c_idx: usize, datos: &[f64], normas: &[f64]) {
        let dim = self.dim;
        let metrica = self.metrica;
        let miembros_viejos = self.clusters[c_idx].miembros.clone();
        if miembros_viejos.len() < 4 {
            return;
        }

        // Semilla 1: centroide actual; Semilla 2: miembro más lejano al centroide
        let mut farthest_pos = 0usize;
        let mut farthest_d = -1.0f64;
        for (pos, &d) in self.clusters[c_idx].dist_miembros.iter().enumerate() {
            if d > farthest_d {
                farthest_d = d;
                farthest_pos = pos;
            }
        }
        let seed2_idx = miembros_viejos[farthest_pos];
        let mut buf = vec![0.0f64; dim];
        let c1 = self.clusters[c_idx].centroide.clone();
        let c2 = if metrica == MetricaDistancia::Coseno {
            normalizar_a_esfera(&datos[seed2_idx * dim..(seed2_idx + 1) * dim], &mut buf);
            buf.clone()
        } else {
            datos[seed2_idx * dim..(seed2_idx + 1) * dim].to_vec()
        };

        let mut g1 = Vec::new();
        let mut g2 = Vec::new();
        let mut s1 = vec![0.0f64; dim];
        let mut s2 = vec![0.0f64; dim];

        for &m in &miembros_viejos {
            let p = &datos[m * dim..(m + 1) * dim];
            let p_ref: &[f64] = if metrica == MetricaDistancia::Coseno {
                normalizar_a_esfera(p, &mut buf);
                &buf
            } else {
                p
            };
            if l2_dist(p_ref, &c1) <= l2_dist(p_ref, &c2) {
                g1.push(m);
                for (acc, &v) in s1.iter_mut().zip(p_ref.iter()) {
                    *acc += v;
                }
            } else {
                g2.push(m);
                for (acc, &v) in s2.iter_mut().zip(p_ref.iter()) {
                    *acc += v;
                }
            }
        }

        if g1.is_empty() || g2.is_empty() {
            return;
        }

        let inv1 = 1.0 / (g1.len() as f64);
        for v in &mut s1 {
            *v *= inv1;
        }
        let inv2 = 1.0 / (g2.len() as f64);
        for v in &mut s2 {
            *v *= inv2;
        }

        let construir_cl = |miembros: Vec<usize>, centroide: Vec<f64>, buf: &mut [f64]| {
            let mut dist_miembros = Vec::with_capacity(miembros.len());
            let mut radio_env = 0.0f64;
            let mut tiene_cero = false;
            for &m in &miembros {
                let p = &datos[m * dim..(m + 1) * dim];
                if metrica == MetricaDistancia::Coseno && normas[m] <= 1e-12 {
                    tiene_cero = true;
                }
                let d = if metrica == MetricaDistancia::Coseno {
                    normalizar_a_esfera(p, buf);
                    l2_dist(buf, &centroide)
                } else {
                    l2_dist(p, &centroide)
                };
                if d > radio_env {
                    radio_env = d;
                }
                dist_miembros.push(d);
            }
            ClusterIVF {
                centroide,
                radio_env,
                miembros,
                dist_miembros,
                tiene_cero,
            }
        };

        let cl1 = construir_cl(g1, s1, &mut buf);
        let cl2 = construir_cl(g2, s2, &mut buf);
        let nuevo_id = self.clusters.len();
        for &m in &cl2.miembros {
            self.cluster_de[m] = nuevo_id;
        }
        self.clusters[c_idx] = cl1;
        self.clusters.push(cl2);
    }

    /// Actualiza la distancia y cota envolvente cuando `consolidar_prototipos` mueve el trazo `idx`.
    pub(crate) fn actualizar_punto(&mut self, idx: usize, proto: &[f64], norma: f64) {
        if idx >= self.cluster_de.len() {
            return;
        }
        let c_idx = self.cluster_de[idx];
        let cl = &mut self.clusters[c_idx];
        let d = if self.metrica == MetricaDistancia::Coseno {
            if norma <= 1e-12 {
                cl.tiene_cero = true;
            }
            let mut buf = vec![0.0f64; self.dim];
            normalizar_a_esfera(proto, &mut buf);
            l2_dist(&buf, &cl.centroide)
        } else {
            l2_dist(proto, &cl.centroide)
        };
        if let Some(pos) = cl.miembros.iter().position(|&m| m == idx) {
            cl.dist_miembros[pos] = d;
        }
        if d > cl.radio_env {
            cl.radio_env = d;
        }
    }

    /// Búsqueda de vecino más cercano (exacta si `n_probe = None`, o rápida sondeando `p` clústeres).
    pub(crate) fn buscar_cercano_exacto(
        &self,
        clave: &[f64],
        datos: &[f64],
        normas: &[f64],
        pesos: &[f64],
        orden: &[u64],
        n_probe: Option<usize>,
    ) -> (usize, f64, usize) {
        let dim = self.dim;
        let metrica = self.metrica;
        let mut q_buf = Vec::new();
        let (q_metrico, q_nulo): (&[f64], bool) = if metrica == MetricaDistancia::Coseno {
            q_buf.resize(dim, 0.0);
            let nulo = normalizar_a_esfera(clave, &mut q_buf);
            (&q_buf, nulo)
        } else {
            (clave, false)
        };

        let mut orden_cl: Vec<(f64, f64, usize)> = Vec::with_capacity(self.clusters.len());
        for (c_idx, cl) in self.clusters.iter().enumerate() {
            let dc = l2_dist(q_metrico, &cl.centroide);
            let lb = if q_nulo || cl.tiene_cero {
                0.0
            } else {
                (dc - cl.radio_env).max(0.0)
            };
            orden_cl.push((lb, dc, c_idx));
        }
        if let Some(p) = n_probe {
            let p_lim = p.max(1).min(orden_cl.len());
            if p_lim < orden_cl.len() {
                orden_cl.select_nth_unstable_by(p_lim - 1, |a, b| a.1.total_cmp(&b.1));
                orden_cl.truncate(p_lim);
            }
            orden_cl.sort_by(|a, b| a.1.total_cmp(&b.1));
        } else {
            orden_cl.sort_by(|a, b| a.0.total_cmp(&b.0));
        }

        let mut mejor_idx = 0usize;
        let mut mejor_dist_m = f64::INFINITY;
        let mut comps = self.clusters.len();

        for (lb, dc, c_idx) in orden_cl {
            if n_probe.is_none() && lb > mejor_dist_m + EPS_PODA {
                break;
            }
            let cl = &self.clusters[c_idx];
            let puede_podar_miembro = !q_nulo && !cl.tiene_cero;
            for (pos, &i) in cl.miembros.iter().enumerate() {
                if puede_podar_miembro && (dc - cl.dist_miembros[pos]).abs() > mejor_dist_m + EPS_PODA {
                    continue;
                }
                comps += 1;
                let p = &datos[i * dim..(i + 1) * dim];
                let dm = dist_espacio_metrico(q_metrico, q_nulo, p, normas[i], metrica);
                let d_real = a_distancia_real(dm, metrica);
                let mejor_real = a_distancia_real(mejor_dist_m, metrica);

                if d_real + 1e-12 < mejor_real {
                    mejor_dist_m = dm;
                    mejor_idx = i;
                } else if (d_real - mejor_real).abs() <= 1e-12 {
                    let p_curr = pesos[i];
                    let p_best = pesos[mejor_idx];
                    if p_curr > p_best
                        || ((p_curr - p_best).abs() <= 1e-12 && orden[i] > orden[mejor_idx])
                    {
                        mejor_idx = i;
                        if dm < mejor_dist_m {
                            mejor_dist_m = dm;
                        }
                    }
                }
            }
        }

        (mejor_idx, a_distancia_real(mejor_dist_m, metrica), comps)
    }

    /// Búsqueda RBF (100% exacta si `n_probe = None`, o sondeando `p` clústeres más cercanos con `d <= r` exacto).
    pub(crate) fn buscar_rbf_exacto(
        &self,
        clave: &[f64],
        datos: &[f64],
        normas: &[f64],
        radios: &[f64],
        radio_adaptativo: bool,
        radio_global: f64,
        top_k: Option<usize>,
        n_probe: Option<usize>,
    ) -> (Vec<(f64, usize, f64)>, f64, usize, usize) {
        let dim = self.dim;
        let metrica = self.metrica;
        let mut q_buf = Vec::new();
        let (q_metrico, q_nulo): (&[f64], bool) = if metrica == MetricaDistancia::Coseno {
            q_buf.resize(dim, 0.0);
            let nulo = normalizar_a_esfera(clave, &mut q_buf);
            (&q_buf, nulo)
        } else {
            (clave, false)
        };

        let r_max_real = if radio_adaptativo {
            radios.iter().copied().fold(0.0f64, f64::max)
        } else {
            radio_global
        };
        let r_max_m = radio_a_metrica(r_max_real, metrica);

        let mut orden_cl: Vec<(f64, f64, usize)> = Vec::with_capacity(self.clusters.len());
        for (c_idx, cl) in self.clusters.iter().enumerate() {
            let dc = l2_dist(q_metrico, &cl.centroide);
            let lb = if q_nulo || cl.tiene_cero {
                0.0
            } else {
                (dc - cl.radio_env).max(0.0)
            };
            orden_cl.push((lb, dc, c_idx));
        }
        if let Some(p) = n_probe {
            let p_lim = p.max(1).min(orden_cl.len());
            if p_lim < orden_cl.len() {
                orden_cl.select_nth_unstable_by(p_lim - 1, |a, b| a.1.total_cmp(&b.1));
                orden_cl.truncate(p_lim);
            }
            orden_cl.sort_by(|a, b| a.1.total_cmp(&b.1));
        } else {
            orden_cl.sort_by(|a, b| a.0.total_cmp(&b.0));
        }

        let k_lim = top_k.filter(|&k| k > 0);
        let mut candidatos: Vec<(f64, usize, f64)> = Vec::new();
        let mut mejor_dist_global_m = f64::INFINITY;
        let mut mejor_idx_global = 0usize;
        let mut umbral_k_m = f64::INFINITY;
        let mut comps = self.clusters.len();

        for (lb, dc, c_idx) in orden_cl {
            if n_probe.is_none() {
                if k_lim.is_some() && umbral_k_m.is_finite() && lb > umbral_k_m + EPS_PODA {
                    break;
                }
                if !candidatos.is_empty() && lb > r_max_m + EPS_PODA {
                    break;
                }
                if candidatos.is_empty() && lb > r_max_m.max(mejor_dist_global_m) + EPS_PODA {
                    break;
                }
            } else {
                if k_lim.is_some() && umbral_k_m.is_finite() && lb > umbral_k_m + EPS_PODA {
                    continue;
                }
                if !candidatos.is_empty() && lb > r_max_m + EPS_PODA {
                    continue;
                }
            }

            let cl = &self.clusters[c_idx];
            let puede_podar_miembro = !q_nulo && !cl.tiene_cero;

            for (pos, &i) in cl.miembros.iter().enumerate() {
                let r_real = if radio_adaptativo {
                    radios[i]
                } else {
                    radio_global
                };
                let r_i_m = radio_a_metrica(r_real, metrica);

                if puede_podar_miembro {
                    let lb_i = (dc - cl.dist_miembros[pos]).abs();
                    if k_lim.is_some() && umbral_k_m.is_finite() {
                        if lb_i > umbral_k_m.min(r_i_m) + EPS_PODA {
                            continue;
                        }
                    } else if !candidatos.is_empty() {
                        if lb_i > r_i_m + EPS_PODA {
                            continue;
                        }
                    } else if lb_i > r_i_m.max(mejor_dist_global_m) + EPS_PODA {
                        continue;
                    }
                }

                comps += 1;
                let p = &datos[i * dim..(i + 1) * dim];
                let dm = dist_espacio_metrico(q_metrico, q_nulo, p, normas[i], metrica);

                if dm < mejor_dist_global_m {
                    mejor_dist_global_m = dm;
                    mejor_idx_global = i;
                }

                let d_real = a_distancia_real(dm, metrica);
                if d_real <= r_real {
                    if let Some(k) = k_lim {
                        if candidatos.len() < k {
                            candidatos.push((d_real, i, r_real));
                            if candidatos.len() == k {
                                let max_d = candidatos
                                    .iter()
                                    .map(|c| c.0)
                                    .fold(0.0f64, f64::max);
                                umbral_k_m = radio_a_metrica(max_d, metrica);
                            }
                        } else if dm < umbral_k_m + EPS_PODA {
                            // Reemplazar el más lejano del buffer top-k si mejora
                            let mut worst_pos = 0usize;
                            let mut worst_d = candidatos[0].0;
                            for (p_idx, c) in candidatos.iter().enumerate().skip(1) {
                                if c.0 > worst_d {
                                    worst_d = c.0;
                                    worst_pos = p_idx;
                                }
                            }
                            if d_real < worst_d {
                                candidatos[worst_pos] = (d_real, i, r_real);
                                let new_max = candidatos
                                    .iter()
                                    .map(|c| c.0)
                                    .fold(0.0f64, f64::max);
                                umbral_k_m = radio_a_metrica(new_max, metrica);
                            }
                        }
                    } else {
                        candidatos.push((d_real, i, r_real));
                    }
                }
            }
        }

        (
            candidatos,
            a_distancia_real(mejor_dist_global_m, metrica),
            mejor_idx_global,
            comps,
        )
    }
}
