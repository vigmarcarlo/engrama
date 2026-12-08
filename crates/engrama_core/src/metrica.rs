//! Métrica anisotrópica regularizada (`ProyectorMahalanobis`) y tendencia base lineal
//! (`ModeloBaseLineal` — Ridge) en Rust `std` puro (`0` dependencias externas).
//!
//! 1. `ProyectorMahalanobis`: descorrelaciona facetas colineales mediante Cholesky de
//!    $\Sigma + \lambda I$ y pondera cada dirección ortogonal por su efecto parcial sobre $y$.
//!    Al proyectar $z = W (x - \mu)$, la distancia de Mahalanobis pasa a ser Euclidiana estándar
//!    en $z$, manteniendo 100% compatibilidad con `IndiceIVF` y `l2_dist_sq` SIMD.
//! 2. `ModeloBaseLineal`: tendencia lineal regularizada $\hat{y}_{\text{base}}(x) = \beta_0 + \beta^T x$
//!    para el modo *Residual Engrama* (extrapolación limpia en colas + compuerta OOD suave).

use faer::{Mat, Side};

use crate::tipos::{EngramaError, Salida};

/// Factorización de Cholesky inferior $A = L L^T$ mediante `faer` (100% Rust puro)
/// sobre vista matricial *zero-copy* (simétrica definida positiva `d × d`).
pub(crate) fn cholesky_lower(a: &[f64], d: usize) -> Option<Vec<f64>> {
    if d == 0 || a.len() < d * d {
        return None;
    }
    // `a` es simétrica, por lo que su vista column-major coincide exactamente con row-major
    let view = faer::mat::from_column_major_slice(&a[..d * d], d, d);
    let llt = view.cholesky(Side::Lower).ok()?;
    let l_mat = llt.compute_l();
    let mut l = vec![0.0f64; d * d];
    for i in 0..d {
        for j in 0..=i {
            l[i * d + j] = l_mat[(i, j)];
        }
    }
    Some(l)
}

/// Resuelve $L z = b$ (sustitución hacia adelante) para $L$ triangular inferior `d × d`.
#[inline]
pub(crate) fn resolver_l_inferior(l: &[f64], d: usize, b: &[f64], out: &mut [f64]) {
    for i in 0..d {
        let mut sum = b[i];
        let row = &l[i * d..i * d + i];
        for j in 0..i {
            sum -= row[j] * out[j];
        }
        out[i] = sum / l[i * d + i];
    }
}

/// Resuelve $A x = b$ dado el factor de Cholesky $L$ ($A = L L^T$) usando `faer` triangular solve.
pub(crate) fn resolver_cholesky(l: &[f64], d: usize, b: &[f64]) -> Vec<f64> {
    let mut l_mat = Mat::<f64>::zeros(d, d);
    for i in 0..d {
        for j in 0..=i {
            l_mat[(i, j)] = l[i * d + j];
        }
    }
    let mut rhs = Mat::<f64>::zeros(d, 1);
    for i in 0..d {
        rhs[(i, 0)] = b[i];
    }
    // L * z = b, luego L^T * x = z
    faer::linalg::triangular_solve::solve_lower_triangular_in_place(
        l_mat.as_ref(),
        rhs.as_mut(),
        faer::Parallelism::None,
    );
    faer::linalg::triangular_solve::solve_upper_triangular_in_place(
        l_mat.as_ref().transpose(),
        rhs.as_mut(),
        faer::Parallelism::None,
    );
    (0..d).map(|i| rhs[(i, 0)]).collect()
}

/// Proyector lineal de blanqueo + ponderación por efecto parcial (`W (x - media)`).
///
/// Convierte la distancia de Mahalanobis ponderada en distancia Euclidiana estándar en $\mathbb{R}^D$,
/// preservando la desigualdad triangular exacta para `IndiceIVF`.
#[derive(Debug, Clone)]
pub struct ProyectorMahalanobis {
    pub dim: usize,
    pub media: Vec<f64>,
    /// Matriz `dim × dim` row-major: `W = diag(sqrt(w_parcial)) * L^{-1} * diag(1 / std)`.
    pub matriz_w: Vec<f64>,
    /// Pesos de importancia parcial en el espacio descorrelacionado (para inspección / `.explicar()`).
    pub pesos_parciales: Vec<f64>,
}

impl ProyectorMahalanobis {
    /// Ajusta un proyector Mahalanobis regularizado sobre una matriz plana `datos` (`n × dim`).
    ///
    /// - `lambda_cov`: regularización de covarianza ($\Sigma + \lambda I$, típico `0.05`–`0.2`).
    /// - `piso_isotropico`: peso mínimo relativo en `[0.0, 1.0]` (típico `0.15`–`0.25`) para no
    ///   cegar la detección OOD en direcciones de baja correlación con `y`.
    /// - `objetivos`: si se provee, pondera cada dirección ortogonal por su efecto parcial sobre `y`
    ///   (Ridge parcial para `salida_continua=true`, o $\eta^2$ en espacio blanqueado para clases).
    pub fn ajustar(
        datos: &[f64],
        dim: usize,
        objetivos: Option<&[Salida]>,
        salida_continua: bool,
        lambda_cov: f64,
        piso_isotropico: f64,
    ) -> Result<Self, EngramaError> {
        if dim == 0 || datos.len() % dim != 0 {
            return Err(EngramaError::DimensionIncompatible {
                esperada: dim,
                recibida: datos.len(),
            });
        }
        let n = datos.len() / dim;
        if n == 0 {
            return Err(EngramaError::EjemplosVacios);
        }

        let nf = n as f64;
        let mut media = vec![0.0f64; dim];
        for i in 0..n {
            let fila = &datos[i * dim..(i + 1) * dim];
            for j in 0..dim {
                media[j] += fila[j];
            }
        }
        for m in &mut media {
            *m /= nf;
        }

        let mut std_inv = vec![1.0f64; dim];
        for j in 0..dim {
            let mut var = 0.0f64;
            for i in 0..n {
                let diff = datos[i * dim + j] - media[j];
                var += diff * diff;
            }
            let sd = (var / nf).sqrt();
            std_inv[j] = if sd > 1e-8 { 1.0 / sd } else { 0.0 };
        }

        // Matriz de datos estandarizados U (n × dim)
        let mut u = vec![0.0f64; n * dim];
        for i in 0..n {
            for j in 0..dim {
                u[i * dim + j] = (datos[i * dim + j] - media[j]) * std_inv[j];
            }
        }

        // Covarianza regularizada C = (1/n) U^T U + lambda_cov * I
        let lam = lambda_cov.max(1e-4);
        let mut cov = vec![0.0f64; dim * dim];
        for i in 0..n {
            let fila = &u[i * dim..(i + 1) * dim];
            for a in 0..dim {
                let va = fila[a];
                for b in 0..=a {
                    cov[a * dim + b] += va * fila[b];
                }
            }
        }
        for a in 0..dim {
            for b in 0..=a {
                let val = cov[a * dim + b] / nf;
                cov[a * dim + b] = val;
                cov[b * dim + a] = val;
            }
            cov[a * dim + a] += lam;
        }

        let l = cholesky_lower(&cov, dim).unwrap_or_else(|| {
            // Fallback seguro diagonal si hubiera degeneración numérica extrema
            let mut eye = vec![0.0f64; dim * dim];
            for i in 0..dim {
                eye[i * dim + i] = (1.0 + lam).sqrt();
            }
            eye
        });

        // Calcular L^{-1} resolviendo L * col = e_j
        let mut l_inv = vec![0.0f64; dim * dim];
        let mut ej = vec![0.0f64; dim];
        let mut col = vec![0.0f64; dim];
        for j in 0..dim {
            ej[j] = 1.0;
            resolver_l_inferior(&l, dim, &ej, &mut col);
            for i in 0..dim {
                l_inv[i * dim + j] = col[i];
            }
            ej[j] = 0.0;
        }

        // Transformar U al espacio blanqueado Z = U * (L^{-1})^T para estimar efectos parciales
        let mut pesos_parciales = vec![1.0f64; dim];
        if let Some(ys) = objetivos {
            if ys.len() == n {
                let mut z = vec![0.0f64; n * dim];
                for i in 0..n {
                    let u_row = &u[i * dim..(i + 1) * dim];
                    let z_row = &mut z[i * dim..(i + 1) * dim];
                    for r in 0..dim {
                        let w_row = &l_inv[r * dim..(r + 1) * dim];
                        let mut acc = 0.0f64;
                        for c in 0..dim {
                            acc += w_row[c] * u_row[c];
                        }
                        z_row[r] = acc;
                    }
                }

                let scores = if salida_continua {
                    Self::efectos_parciales_continuos(&z, ys, n, dim)
                } else {
                    Self::efectos_parciales_clases(&z, ys, n, dim)
                };

                let media_sc: f64 = scores.iter().sum::<f64>() / (dim as f64);
                let piso = piso_isotropico.clamp(0.0, 1.0);
                if media_sc > 1e-12 {
                    for j in 0..dim {
                        let rel = scores[j] / media_sc;
                        pesos_parciales[j] = piso + (1.0 - piso) * rel;
                    }
                }
            }
        }

        // Componer W = diag(sqrt(pesos_parciales)) * L^{-1} * diag(std_inv)
        let mut matriz_w = vec![0.0f64; dim * dim];
        for i in 0..dim {
            let sw = pesos_parciales[i].max(0.0).sqrt();
            for j in 0..dim {
                matriz_w[i * dim + j] = sw * l_inv[i * dim + j] * std_inv[j];
            }
        }

        Ok(Self {
            dim,
            media,
            matriz_w,
            pesos_parciales,
        })
    }

    fn efectos_parciales_continuos(z: &[f64], ys: &[Salida], n: usize, dim: usize) -> Vec<f64> {
        let mut y_vals = Vec::with_capacity(n);
        let mut y_sum = 0.0f64;
        for s in ys {
            let v = s.como_f64().unwrap_or(0.0);
            y_vals.push(v);
            y_sum += v;
        }
        let nf = n as f64;
        let y_mean = y_sum / nf;

        // En espacio blanqueado Z (ya descorrelacionado), la correlación al cuadrado
        // de cada dirección ortogonal con y mide su aporte parcial neto.
        let mut scores = vec![0.0f64; dim];
        for j in 0..dim {
            let mut z_mean = 0.0f64;
            for i in 0..n {
                z_mean += z[i * dim + j];
            }
            z_mean /= nf;

            let mut cov_zy = 0.0f64;
            let mut var_z = 0.0f64;
            for i in 0..n {
                let dz = z[i * dim + j] - z_mean;
                cov_zy += dz * (y_vals[i] - y_mean);
                var_z += dz * dz;
            }
            if var_z > 1e-12 {
                let beta = cov_zy / (var_z + 1e-3);
                scores[j] = (beta * beta) * (var_z / nf);
            }
        }
        scores
    }

    fn efectos_parciales_clases(z: &[f64], ys: &[Salida], n: usize, dim: usize) -> Vec<f64> {
        let claves: Vec<String> = ys.iter().map(Salida::clave_clase).collect();
        let mut clases: Vec<String> = Vec::new();
        for c in &claves {
            if !clases.iter().any(|x| x == c) {
                clases.push(c.clone());
            }
        }
        if clases.len() < 2 {
            return vec![1.0; dim];
        }

        let nf = n as f64;
        let mut scores = vec![0.0f64; dim];
        for j in 0..dim {
            let mut media = 0.0f64;
            for i in 0..n {
                media += z[i * dim + j];
            }
            media /= nf;
            let mut var_tot = 0.0f64;
            for i in 0..n {
                let d = z[i * dim + j] - media;
                var_tot += d * d;
            }
            var_tot /= nf;
            if var_tot <= 1e-12 {
                continue;
            }
            let mut var_entre = 0.0f64;
            for cu in &clases {
                let mut sum_c = 0.0f64;
                let mut cnt_c = 0usize;
                for i in 0..n {
                    if &claves[i] == cu {
                        sum_c += z[i * dim + j];
                        cnt_c += 1;
                    }
                }
                if cnt_c > 0 {
                    let mc = sum_c / (cnt_c as f64);
                    var_entre += ((cnt_c as f64) / nf) * (mc - media).powi(2);
                }
            }
            scores[j] = var_entre / var_tot;
        }
        scores
    }

    /// Proyecta un vector `x` (`len == self.dim`) al espacio Mahalanobis blanqueado `z`.
    #[inline]
    pub fn proyectar(&self, x: &[f64]) -> Vec<f64> {
        let d = self.dim;
        let mut centrado = vec![0.0f64; d];
        for j in 0..d {
            centrado[j] = x[j] - self.media[j];
        }
        let mut out = vec![0.0f64; d];
        for i in 0..d {
            let row = &self.matriz_w[i * d..(i + 1) * d];
            let mut acc = 0.0f64;
            for j in 0..d {
                acc += row[j] * centrado[j];
            }
            out[i] = acc;
        }
        out
    }
}

/// Tendencia base lineal regularizada (Ridge en Rust `std`) para *Residual Engrama*.
#[derive(Debug, Clone)]
pub struct ModeloBaseLineal {
    pub dim: usize,
    pub intercepto: f64,
    pub coeficientes: Vec<f64>,
}

impl ModeloBaseLineal {
    /// Ajusta $\hat{y}_{\text{base}}(x) = \beta_0 + \beta^T x$ con regularización L2 `lambda_ridge`.
    pub fn ajustar(
        datos: &[f64],
        dim: usize,
        y: &[f64],
        lambda_ridge: f64,
    ) -> Result<Self, EngramaError> {
        if dim == 0 || datos.len() % dim != 0 {
            return Err(EngramaError::DimensionIncompatible {
                esperada: dim,
                recibida: datos.len(),
            });
        }
        let n = datos.len() / dim;
        if n == 0 || y.len() != n {
            return Err(EngramaError::EjemplosVacios);
        }

        let nf = n as f64;
        let mut media_x = vec![0.0f64; dim];
        let mut media_y = 0.0f64;
        for i in 0..n {
            media_y += y[i];
            let fila = &datos[i * dim..(i + 1) * dim];
            for j in 0..dim {
                media_x[j] += fila[j];
            }
        }
        media_y /= nf;
        for m in &mut media_x {
            *m /= nf;
        }

        let mut std_x = vec![1.0f64; dim];
        for j in 0..dim {
            let mut var = 0.0f64;
            for i in 0..n {
                let d = datos[i * dim + j] - media_x[j];
                var += d * d;
            }
            let sd = (var / nf).sqrt();
            std_x[j] = if sd > 1e-8 { sd } else { 1.0 };
        }

        // Sistema normal estandarizado: (U^T U + lambda * I) beta_u = U^T (y - media_y)
        let lam = lambda_ridge.max(1e-6);
        let mut a = vec![0.0f64; dim * dim];
        let mut b = vec![0.0f64; dim];
        let mut u_row = vec![0.0f64; dim];

        for i in 0..n {
            let fila = &datos[i * dim..(i + 1) * dim];
            let yc = y[i] - media_y;
            for j in 0..dim {
                u_row[j] = (fila[j] - media_x[j]) / std_x[j];
                b[j] += u_row[j] * yc;
            }
            for r in 0..dim {
                let ur = u_row[r];
                for c in 0..=r {
                    a[r * dim + c] += ur * u_row[c];
                }
            }
        }
        for r in 0..dim {
            for c in 0..=r {
                a[c * dim + r] = a[r * dim + c];
            }
            a[r * dim + r] += lam;
        }

        let beta_u = match cholesky_lower(&a, dim) {
            Some(l) => resolver_cholesky(&l, dim, &b),
            None => vec![0.0f64; dim],
        };

        let mut coeficientes = vec![0.0f64; dim];
        let mut intercepto = media_y;
        for j in 0..dim {
            let coef = beta_u[j] / std_x[j];
            coeficientes[j] = coef;
            intercepto -= coef * media_x[j];
        }

        Ok(Self {
            dim,
            intercepto,
            coeficientes,
        })
    }

    #[inline]
    pub fn predecir(&self, x: &[f64]) -> f64 {
        let mut acc = self.intercepto;
        for (&c, &v) in self.coeficientes.iter().zip(x.iter()) {
            acc += c * v;
        }
        acc
    }
}
