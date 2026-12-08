//! Extracción de parches 2D, Normalización Local de Contraste (LCN),
//! blanqueamiento ZCA opcional en Rust puro `std` y poda de fondo.

/// Imagen 2D en memoria contigua (`H × W × C`).
#[derive(Debug, Clone)]
pub struct Imagen2D {
    pub alto: usize,
    pub ancho: usize,
    pub canales: usize,
    pub datos: Vec<f32>,
}

impl Imagen2D {
    pub fn nueva(alto: usize, ancho: usize, canales: usize, datos: Vec<f32>) -> Self {
        assert_eq!(datos.len(), alto * ancho * canales);
        Self {
            alto,
            ancho,
            canales,
            datos,
        }
    }

    /// Devuelve el espejo horizontal de la imagen (aumento gratuito en CPU).
    pub fn voltear_horizontal(&self) -> Self {
        let mut salida = vec![0.0f32; self.datos.len()];
        let c = self.canales;
        for y in 0..self.alto {
            for x in 0..self.ancho {
                let src = (y * self.ancho + (self.ancho - 1 - x)) * c;
                let dst = (y * self.ancho + x) * c;
                salida[dst..dst + c].copy_from_slice(&self.datos[src..src + c]);
            }
        }
        Self {
            alto: self.alto,
            ancho: self.ancho,
            canales: self.canales,
            datos: salida,
        }
    }
}

/// Configuración de extracción de parches.
#[derive(Debug, Clone, Copy)]
pub struct ConfigParche {
    pub tamano_k: usize,
    pub paso: usize,
    pub tau_fondo: f32,
    pub epsilon_lcn: f32,
}

impl Default for ConfigParche {
    fn default() -> Self {
        Self {
            tamano_k: 5,
            paso: 1,
            tau_fondo: 0.02,
            epsilon_lcn: 1e-4,
        }
    }
}

/// Estadísticas de poda espacial.
#[derive(Debug, Clone, Copy, Default)]
pub struct EstadisticasPoda {
    pub total: usize,
    pub activos: usize,
    pub podados: usize,
}

impl EstadisticasPoda {
    pub fn acumular(&mut self, otra: EstadisticasPoda) {
        self.total += otra.total;
        self.activos += otra.activos;
        self.podados += otra.podados;
    }

    pub fn tasa_poda(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            (self.podados as f64) / (self.total as f64)
        }
    }
}

/// PRNG ligero determinista (XorShift64).
#[derive(Debug, Clone)]
pub struct RngLigero {
    estado: u64,
}

impl RngLigero {
    pub fn nuevo(semilla: u64) -> Self {
        Self {
            estado: if semilla == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                semilla
            },
        }
    }

    #[inline]
    pub fn siguiente_u64(&mut self) -> u64 {
        let mut x = self.estado;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.estado = x;
        x
    }

    #[inline]
    pub fn rango_usize(&mut self, limite: usize) -> usize {
        (self.siguiente_u64() as usize) % limite
    }

    pub fn barajar<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        for i in (1..n).rev() {
            let j = self.rango_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Extrae y aplica LCN + norma unitaria $L_2 = 1$ al parche en `(y0, x0)`.
#[inline]
pub fn extraer_parche_lcn(
    img: &Imagen2D,
    y0: usize,
    x0: usize,
    cfg: &ConfigParche,
    buf: &mut [f32],
) -> Option<f32> {
    let k = cfg.tamano_k;
    let c = img.canales;
    let n = k * k * c;
    debug_assert_eq!(buf.len(), n);

    let mut idx = 0usize;
    let mut suma = 0.0f32;
    let mut suma_sq = 0.0f32;
    for dy in 0..k {
        let base = ((y0 + dy) * img.ancho + x0) * c;
        let slice = &img.datos[base..base + k * c];
        for &v in slice {
            buf[idx] = v;
            suma += v;
            suma_sq += v * v;
            idx += 1;
        }
    }

    let inv_n = 1.0 / (n as f32);
    let mu = suma * inv_n;
    let var = (suma_sq * inv_n - mu * mu).max(0.0);
    let sigma = var.sqrt();
    if sigma < cfg.tau_fondo {
        return None;
    }

    let inv_denom = 1.0 / (var + cfg.epsilon_lcn).sqrt();
    let mut norm_sq = 0.0f32;
    for v in buf.iter_mut() {
        let val = (*v - mu) * inv_denom;
        *v = val;
        norm_sq += val * val;
    }
    if norm_sq <= 1e-12 {
        return None;
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    for v in buf.iter_mut() {
        *v *= inv_norm;
    }
    Some(sigma)
}

/// Muestrea parches activos aleatorios de un conjunto de imágenes (o subconjunto por índices).
pub fn muestrear_parches(
    imagenes: &[Imagen2D],
    indices_permitidos: Option<&[usize]>,
    cfg: &ConfigParche,
    max_parches: usize,
    semilla: u64,
) -> Vec<Vec<f32>> {
    let n_pool = indices_permitidos.map_or(imagenes.len(), |idx| idx.len());
    if n_pool == 0 || max_parches == 0 {
        return Vec::new();
    }
    let k = cfg.tamano_k;
    let paso = cfg.paso.max(1);
    let dim = k * k * imagenes[0].canales;

    let mut rng = RngLigero::nuevo(semilla);
    let mut muestra = Vec::with_capacity(max_parches);
    let mut buf = vec![0.0f32; dim];

    let max_intentos = max_parches.saturating_mul(10).max(5_000);
    for _ in 0..max_intentos {
        if muestra.len() >= max_parches {
            break;
        }
        let img_idx = match indices_permitidos {
            Some(ids) => ids[rng.rango_usize(ids.len())],
            None => rng.rango_usize(imagenes.len()),
        };
        let img = &imagenes[img_idx];
        let out_h = (img.alto - k) / paso + 1;
        let out_w = (img.ancho - k) / paso + 1;
        let y0 = rng.rango_usize(out_h) * paso;
        let x0 = rng.rango_usize(out_w) * paso;
        if extraer_parche_lcn(img, y0, x0, cfg, &mut buf).is_some() {
            muestra.push(buf.clone());
        }
    }
    muestra
}

/// Blanqueador ZCA local en Rust puro `std` (rotaciones cíclicas de Jacobi).
#[derive(Debug, Clone)]
pub struct BlanqueadorZca {
    pub dim: usize,
    pub media: Vec<f32>,
    pub matriz_w: Vec<f32>,
}

impl BlanqueadorZca {
    pub fn ajustar(parches: &[Vec<f32>], eps_zca: f64) -> Self {
        let dim = parches[0].len();
        let n_usar = parches.len().min(40_000);
        let paso = (parches.len() / n_usar).max(1);

        let mut media_f64 = vec![0.0f64; dim];
        let mut count = 0usize;
        for p in parches.iter().step_by(paso).take(n_usar) {
            for i in 0..dim {
                media_f64[i] += p[i] as f64;
            }
            count += 1;
        }
        let inv_n = 1.0 / (count.max(1) as f64);
        for m in &mut media_f64 {
            *m *= inv_n;
        }

        let mut cov = vec![0.0f64; dim * dim];
        let mut cent = vec![0.0f64; dim];
        for p in parches.iter().step_by(paso).take(n_usar) {
            for i in 0..dim {
                cent[i] = (p[i] as f64) - media_f64[i];
            }
            for i in 0..dim {
                let ci = cent[i];
                let fila = i * dim;
                for j in i..dim {
                    cov[fila + j] += ci * cent[j];
                }
            }
        }
        for i in 0..dim {
            for j in i..dim {
                let v = cov[i * dim + j] * inv_n;
                cov[i * dim + j] = v;
                cov[j * dim + i] = v;
            }
        }

        let (evals, evecs) = jacobi_eigen(&mut cov, dim, 50);
        let inv_sqrt: Vec<f64> = evals
            .iter()
            .map(|&l| 1.0 / (l.max(0.0) + eps_zca).sqrt())
            .collect();

        let mut matriz_w = vec![0.0f32; dim * dim];
        for i in 0..dim {
            for j in i..dim {
                let mut acc = 0.0f64;
                for k in 0..dim {
                    acc += evecs[i * dim + k] * inv_sqrt[k] * evecs[j * dim + k];
                }
                let vf = acc as f32;
                matriz_w[i * dim + j] = vf;
                matriz_w[j * dim + i] = vf;
            }
        }

        Self {
            dim,
            media: media_f64.into_iter().map(|v| v as f32).collect(),
            matriz_w,
        }
    }

    #[inline]
    pub fn aplicar_en_sitio(&self, vec: &mut [f32], tmp: &mut [f32]) -> bool {
        let d = self.dim;
        for i in 0..d {
            tmp[i] = vec[i] - self.media[i];
        }
        let mut norm_sq = 0.0f32;
        for i in 0..d {
            let fila = &self.matriz_w[i * d..(i + 1) * d];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            let mut cf = fila.chunks_exact(4);
            let mut ct = tmp.chunks_exact(4);
            for (xf, xt) in cf.by_ref().zip(ct.by_ref()) {
                s0 += xf[0] * xt[0];
                s1 += xf[1] * xt[1];
                s2 += xf[2] * xt[2];
                s3 += xf[3] * xt[3];
            }
            let mut acc = (s0 + s1) + (s2 + s3);
            for (&xf, &xt) in cf.remainder().iter().zip(ct.remainder().iter()) {
                acc += xf * xt;
            }
            vec[i] = acc;
            norm_sq += acc * acc;
        }
        if norm_sq <= 1e-12 {
            return false;
        }
        let inv = 1.0 / norm_sq.sqrt();
        for v in vec.iter_mut() {
            *v *= inv;
        }
        true
    }

    pub fn transformar_muestra(&self, parches: &mut [Vec<f32>]) {
        let mut tmp = vec![0.0f32; self.dim];
        for p in parches.iter_mut() {
            self.aplicar_en_sitio(p, &mut tmp);
        }
    }
}

fn jacobi_eigen(a: &mut [f64], d: usize, max_barridos: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0f64; d * d];
    for i in 0..d {
        v[i * d + i] = 1.0;
    }
    for _ in 0..max_barridos {
        let mut max_off = 0.0f64;
        for p in 0..d {
            for q in (p + 1)..d {
                let apq = a[p * d + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq < 1e-12 {
                    continue;
                }
                let app = a[p * d + p];
                let aqq = a[q * d + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * d + p] = app - t * apq;
                a[q * d + q] = aqq + t * apq;
                a[p * d + q] = 0.0;
                a[q * d + p] = 0.0;

                for k in 0..d {
                    if k != p && k != q {
                        let akp = a[k * d + p];
                        let akq = a[k * d + q];
                        let np = c * akp - s * akq;
                        let nq = s * akp + c * akq;
                        a[k * d + p] = np;
                        a[p * d + k] = np;
                        a[k * d + q] = nq;
                        a[q * d + k] = nq;
                    }
                    let vkp = v[k * d + p];
                    let vkq = v[k * d + q];
                    v[k * d + p] = c * vkp - s * vkq;
                    v[k * d + q] = s * vkp + c * vkq;
                }
            }
        }
        if max_off < 1e-10 {
            break;
        }
    }
    ((0..d).map(|i| a[i * d + i]).collect(), v)
}

