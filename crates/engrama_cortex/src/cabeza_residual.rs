//! `CabezaResidual`: implementa **Residual Engrama** real (fiel a `v6`) en alta dimensión visual:
//! 1. **Tendencia Global Cerrada (Ridge Multiclase One-vs-Rest vía Cholesky paralelo, 0 backprop):**
//!    acumula $X^T X$ en paralelo (`f32` amigable a SIMD) y resuelve en `f64` por Cholesky.
//! 2. **Prototipos Residuales Reales (entrenados sobre el error $r_i = y_i - \hat{s}_{\text{ridge}}(x_i)$):**
//!    se ubican en los ejemplos de mayor error/frontera dentro del subespacio discriminativo
//!    (canales más relevantes + logits de Ridge) y aprenden vectores de corrección local
//!    $\Delta_m \in \mathbb{R}^C$ en pocas épocas locales (0 backprop global).
//! 3. **Fusión Residual Exacta:** $\hat{s}(x) = s_{\text{ridge}}(x) + \beta\,\hat{\Delta}_{\text{proto}}(z(x))$.

use std::thread;
use std::time::Instant;

use rayon::prelude::*;

use crate::parche::RngLigero;

#[derive(Debug, Clone, Copy)]
pub struct ConfigCabezaResidual {
    pub lambda_ridge: f64,
    pub top_d_residuo: usize,
    pub num_prototipos_residuo: usize,
    pub epocas_residuo: usize,
    pub lr_delta: f64,
    pub lr_centro: f64,
    pub reg_delta: f64,
    pub tam_minilote: usize,
    pub top_k_residuo: usize,
    /// Escala $\beta$ de la corrección residual sumada a Ridge (`s_ridge + beta * delta_proto`).
    pub beta_residuo: f64,
    pub semilla: u64,
    pub num_hilos: usize,
}

impl Default for ConfigCabezaResidual {
    fn default() -> Self {
        let hilos = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            lambda_ridge: 250.0,
            top_d_residuo: 256,
            num_prototipos_residuo: 640,
            epocas_residuo: 6,
            lr_delta: 0.15,
            lr_centro: 0.02,
            reg_delta: 0.002,
            tam_minilote: 512,
            top_k_residuo: 12,
            beta_residuo: 0.65,
            semilla: 42,
            num_hilos: hilos,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ReporteResidual {
    pub tiempo_ridge_s: f64,
    pub tiempo_residuo_s: f64,
    pub dim_entrada: usize,
    pub dim_subespacio: usize,
    pub num_prototipos: usize,
    pub acc_train_ridge: f64,
    pub acc_train_residual: f64,
}

#[derive(Debug, Clone)]
pub struct CabezaResidual {
    pub config: ConfigCabezaResidual,
    pub dim: usize,
    pub num_clases: usize,
    media: Vec<f32>,
    inv_std: Vec<f32>,
    /// Pesos Ridge `dim × num_clases` (row-major por característica) y sesgos `num_clases`.
    pesos_w: Vec<f64>,
    sesgos_b: Vec<f64>,
    /// Índices de las `top_d_residuo` características más discriminativas + sus pesos.
    indices_sub: Vec<usize>,
    pesos_sub: Vec<f64>,
    /// Dimensión del subespacio residual = `indices_sub.len() + num_clases` (incluye logits Ridge).
    dim_sub: usize,
    /// Prototipos residuales (`num_proto * dim_sub`, norma L2 = 1).
    prototipos: Vec<f64>,
    /// Vectores de corrección residual por prototipo (`num_proto * num_clases`).
    deltas_proto: Vec<f64>,
}

impl CabezaResidual {
    pub fn nueva(config: ConfigCabezaResidual) -> Self {
        Self {
            config,
            dim: 0,
            num_clases: 0,
            media: Vec::new(),
            inv_std: Vec::new(),
            pesos_w: Vec::new(),
            sesgos_b: Vec::new(),
            indices_sub: Vec::new(),
            pesos_sub: Vec::new(),
            dim_sub: 0,
            prototipos: Vec::new(),
            deltas_proto: Vec::new(),
        }
    }

    /// Entrena Ridge Multiclase (Gram paralelo `f32` + Cholesky `f64`) y luego entrena
    /// los **prototipos residuales reales** sobre los errores $r_i = y_i - s_{\text{ridge}}(x_i)$.
    pub fn entrenar(&mut self, x_f32: &[f32], dim: usize, y: &[u8]) -> ReporteResidual {
        let n = y.len();
        assert_eq!(x_f32.len(), n * dim);
        self.dim = dim;
        self.num_clases = (y.iter().copied().max().unwrap_or(0) as usize) + 1;
        let k_cls = self.num_clases;
        let hilos = self.config.num_hilos.max(1).min(n.max(1));

        // ---------------------------------------------------------------------
        // 1. Estandarización + Gram paralelo en f32 (SIMD-friendly) + Cholesky f64
        // ---------------------------------------------------------------------
        let t_ridge = Instant::now();
        let mut media = vec![0.0f64; dim];
        let mut var = vec![0.0f64; dim];
        for i in 0..n {
            let fila = &x_f32[i * dim..(i + 1) * dim];
            for j in 0..dim {
                let v = fila[j] as f64;
                media[j] += v;
                var[j] += v * v;
            }
        }
        let inv_n = 1.0 / (n as f64);
        let mut inv_std = vec![0.0f64; dim];
        for j in 0..dim {
            media[j] *= inv_n;
            let v = (var[j] * inv_n - media[j] * media[j]).max(0.0);
            inv_std[j] = 1.0 / (v.sqrt() + 1e-4);
        }
        self.media = media.iter().map(|&v| v as f32).collect();
        self.inv_std = inv_std.iter().map(|&v| v as f32).collect();

        let mut media_y = vec![0.0f64; k_cls];
        for &lbl in y {
            media_y[lbl as usize] += 1.0;
        }
        for m in &mut media_y {
            *m *= inv_n;
        }

        let media_ref = &self.media;
        let inv_std_ref = &self.inv_std;
        let media_y_f32: Vec<f32> = media_y.iter().map(|&v| v as f32).collect();
        let media_y_ref = &media_y_f32;

        // ---------------------------------------------------------------------
        // Solucionador CG-Ridge matricial-libre paralelo (0 MB Gram D×D):
        // Resuelve (X_std^T X_std + lambda * I) W = X_std^T (Y - media_y)
        // para las k_cls clases simultáneamente en una sola pasada sobre x_f32 por iteración.
        // ---------------------------------------------------------------------
        let tam_bloque = (n + hilos - 1) / hilos;

        // 1a. Calcular RHS B = X_std^T (Y - media_y) en paralelo (layout C × dim)
        let partes_b: Vec<(Vec<f64>, Vec<f64>)> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(hilos);
            for h in 0..hilos {
                let ini = h * tam_bloque;
                let fin = (ini + tam_bloque).min(n);
                if ini >= fin {
                    continue;
                }
                handles.push(s.spawn(move || {
                    let mut b_raw = vec![0.0f64; k_cls * dim];
                    let mut sum_yc = vec![0.0f64; k_cls];
                    for i in ini..fin {
                        let x = &x_f32[i * dim..(i + 1) * dim];
                        let lbl = y[i] as usize;
                        for c in 0..k_cls {
                            let yc = (if c == lbl { 1.0f32 } else { 0.0f32 } - media_y_ref[c]) as f64;
                            sum_yc[c] += yc;
                            let dst = &mut b_raw[c * dim..(c + 1) * dim];
                            for j in 0..dim {
                                dst[j] += yc * (x[j] as f64);
                            }
                        }
                    }
                    (b_raw, sum_yc)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut rhs_c = vec![0.0f64; k_cls * dim];
        let mut sum_yc_tot = vec![0.0f64; k_cls];
        for (b_l, sy_l) in partes_b {
            for i in 0..rhs_c.len() {
                rhs_c[i] += b_l[i];
            }
            for c in 0..k_cls {
                sum_yc_tot[c] += sy_l[c];
            }
        }
        for c in 0..k_cls {
            let sy = sum_yc_tot[c];
            let base = c * dim;
            for j in 0..dim {
                rhs_c[base + j] = (inv_std_ref[j] as f64)
                    * (rhs_c[base + j] - (media_ref[j] as f64) * sy);
            }
        }

        // 1b. Gradiente Conjugado paralelo sobre las k_cls clases simultáneamente
        let mut w_c = vec![0.0f64; k_cls * dim];
        let mut r_c = rhs_c.clone();
        let mut p_c = rhs_c.clone();
        let mut rz_old = vec![0.0f64; k_cls];
        let mut tol_sq = vec![0.0f64; k_cls];
        let mut activa = vec![true; k_cls];
        for c in 0..k_cls {
            let base = c * dim;
            let mut s = 0.0f64;
            for j in 0..dim {
                let v = r_c[base + j];
                s += v * v;
            }
            rz_old[c] = s;
            tol_sq[c] = (s * 1e-8).max(1e-18); // ||r|| / ||b|| < 1e-4
            if s <= tol_sq[c] {
                activa[c] = false;
            }
        }

        let max_iter = 64usize;
        let lam = self.config.lambda_ridge;
        let mut s_shift = vec![0.0f32; k_cls];

        for _iter in 0..max_iter {
            let clases_activas: Vec<usize> = (0..k_cls).filter(|&c| activa[c]).collect();
            if clases_activas.is_empty() {
                break;
            }
            let n_act = clases_activas.len();

            // Precalcular P_tilde (dim × n_act, row-major) y desplazamiento s = dot(media, p_tilde)
            let mut p_tilde_dm = vec![0.0f32; dim * n_act];
            for (ai, &c) in clases_activas.iter().enumerate() {
                let base_p = c * dim;
                let mut sh = 0.0f64;
                for j in 0..dim {
                    let pt = (p_c[base_p + j] as f32) * inv_std_ref[j];
                    p_tilde_dm[j * n_act + ai] = pt;
                    sh += (media_ref[j] as f64) * (pt as f64);
                }
                s_shift[ai] = sh as f32;
            }

            let pt_ref = &p_tilde_dm;
            let sh_ref = &s_shift[..n_act];

            // Multiplicación matriz-matriz simultánea (X_chunk * P_tilde y V_chunk^T * X_chunk)
            // usando `matrixmultiply::sgemm` (micro-kernels AVX2/FMA) paralelizada con `rayon`
            // y acumulada en `f64` por bloque de 512 muestras para estabilidad numérica total.
            // Bloques grandes (~1 bloque por hilo) para minimizar asignaciones y reducciones
            let chunk_n = (n / hilos.max(1)).max(1024).min(4096);
            let n_chunks = (n + chunk_n - 1) / chunk_n;
            let partes_ap: Vec<(Vec<f64>, Vec<f64>)> = (0..n_chunks)
                .into_par_iter()
                .map(|ch_idx| {
                    let ini = ch_idx * chunk_n;
                    let fin = (ini + chunk_n).min(n);
                    let b = fin - ini;
                    let x_blk = &x_f32[ini * dim..fin * dim];

                    // 1. V = X_blk (b × dim) * P_tilde (dim × n_act) -> (b × n_act)
                    let mut v_blk = vec![0.0f32; b * n_act];
                    unsafe {
                        matrixmultiply::sgemm(
                            b,
                            dim,
                            n_act,
                            1.0,
                            x_blk.as_ptr(),
                            dim as isize,
                            1,
                            pt_ref.as_ptr(),
                            n_act as isize,
                            1,
                            0.0,
                            v_blk.as_mut_ptr(),
                            n_act as isize,
                            1,
                        );
                    }
                    let mut sv_loc = vec![0.0f64; n_act];
                    for bi in 0..b {
                        let row = &mut v_blk[bi * n_act..(bi + 1) * n_act];
                        for ai in 0..n_act {
                            row[ai] -= sh_ref[ai];
                            sv_loc[ai] += row[ai] as f64;
                        }
                    }

                    // 2. G_blk = V^T (n_act × b) * X_blk (b × dim) -> (n_act × dim)
                    let mut g_blk_f32 = vec![0.0f32; n_act * dim];
                    unsafe {
                        matrixmultiply::sgemm(
                            n_act,
                            b,
                            dim,
                            1.0,
                            v_blk.as_ptr(),
                            1,
                            n_act as isize,
                            x_blk.as_ptr(),
                            dim as isize,
                            1,
                            0.0,
                            g_blk_f32.as_mut_ptr(),
                            dim as isize,
                            1,
                        );
                    }
                    let g_loc: Vec<f64> = g_blk_f32.into_iter().map(|v| v as f64).collect();
                    (g_loc, sv_loc)
                })
                .collect();

            let mut g_tot = vec![0.0f64; n_act * dim];
            let mut sv_tot = vec![0.0f64; n_act];
            for (g_l, sv_l) in partes_ap {
                for i in 0..g_tot.len() {
                    g_tot[i] += g_l[i];
                }
                for ai in 0..n_act {
                    sv_tot[ai] += sv_l[ai];
                }
            }

            // Paso de actualización CG en f64 por clase activa
            for (ai, &c) in clases_activas.iter().enumerate() {
                let base_c = c * dim;
                let base_g = ai * dim;
                let sv = sv_tot[ai];
                let mut p_ap = 0.0f64;
                let mut ap_col = vec![0.0f64; dim];
                for j in 0..dim {
                    let ap_j = (inv_std_ref[j] as f64)
                        * (g_tot[base_g + j] - (media_ref[j] as f64) * sv)
                        + lam * p_c[base_c + j];
                    ap_col[j] = ap_j;
                    p_ap += p_c[base_c + j] * ap_j;
                }
                if p_ap <= 1e-18 {
                    activa[c] = false;
                    continue;
                }
                let alpha = rz_old[c] / p_ap;
                let mut rz_new = 0.0f64;
                for j in 0..dim {
                    w_c[base_c + j] += alpha * p_c[base_c + j];
                    let rj = r_c[base_c + j] - alpha * ap_col[j];
                    r_c[base_c + j] = rj;
                    rz_new += rj * rj;
                }
                if rz_new <= tol_sq[c] {
                    activa[c] = false;
                } else {
                    let beta = rz_new / rz_old[c];
                    for j in 0..dim {
                        p_c[base_c + j] = r_c[base_c + j] + beta * p_c[base_c + j];
                    }
                    rz_old[c] = rz_new;
                }
            }
        }

        // Transponer w_c (k_cls × dim) a pesos_w (dim × k_cls)
        let mut pesos_w = vec![0.0f64; dim * k_cls];
        for c in 0..k_cls {
            let base = c * dim;
            for r in 0..dim {
                pesos_w[r * k_cls + c] = w_c[base + r];
            }
        }
        self.pesos_w = pesos_w;
        self.sesgos_b = media_y;
        let tiempo_ridge_s = t_ridge.elapsed().as_secs_f64();

        // ---------------------------------------------------------------------
        // 2. Prototipos Residuales Reales sobre r_i = y_onehot - s_ridge(x_i)
        // ---------------------------------------------------------------------
        let t_res = Instant::now();

        // Predecir logits Ridge sobre train en paralelo
        let sc_ridge_tr = self.predecir_ridge_lote(x_f32, n);
        let mut ok_ridge_tr = 0usize;
        let mut errores_idx = Vec::new();
        for i in 0..n {
            let sr = &sc_ridge_tr[i * k_cls..(i + 1) * k_cls];
            if argmax(sr) == y[i] as usize {
                ok_ridge_tr += 1;
            } else {
                errores_idx.push(i);
            }
        }
        let acc_train_ridge = (ok_ridge_tr as f64) / (n as f64);

        // Seleccionar top_d_residuo canales más discriminativos según ||W_{j,:}||_2
        let mut importancias: Vec<(usize, f64)> = (0..dim)
            .map(|j| {
                let base = j * k_cls;
                let norm: f64 = self.pesos_w[base..base + k_cls]
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
                    .sqrt();
                (j, norm)
            })
            .collect();
        importancias.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let d_sel = self.config.top_d_residuo.min(dim).max(1);
        let max_imp = importancias[0].1.max(1e-9);
        self.indices_sub = importancias[..d_sel].iter().map(|x| x.0).collect();
        self.pesos_sub = importancias[..d_sel]
            .iter()
            .map(|x| (x.1 / max_imp).sqrt())
            .collect();
        self.dim_sub = d_sel + k_cls;
        let d_sub = self.dim_sub;

        // Extraer subespacio aumentado Z_sub = [top_d_canales_ponderados, logits_ridge] (norma L2 = 1)
        let z_sub = self.extraer_subespacio(x_f32, &sc_ridge_tr, n);

        // Inicializar prototipos priorizando ejemplos difíciles (70% errores de Ridge + 30% generales)
        let mut rng = RngLigero::nuevo(self.config.semilla);
        let n_proto = self.config.num_prototipos_residuo.min(n).max(k_cls);
        self.prototipos = Vec::with_capacity(n_proto * d_sub);
        self.deltas_proto = vec![0.0f64; n_proto * k_cls];

        rng.barajar(&mut errores_idx);
        let n_desde_err = ((n_proto * 7) / 10).min(errores_idx.len());
        for &idx in &errores_idx[..n_desde_err] {
            self.prototipos
                .extend_from_slice(&z_sub[idx * d_sub..(idx + 1) * d_sub]);
        }
        let mut todos: Vec<usize> = (0..n).collect();
        rng.barajar(&mut todos);
        for &idx in &todos[..(n_proto - n_desde_err)] {
            self.prototipos
                .extend_from_slice(&z_sub[idx * d_sub..(idx + 1) * d_sub]);
        }

        // Épocas paralelas por mini-lotes entrenando Δ_m directamente sobre el error residual
        let batch_sz = self.config.tam_minilote.max(64);
        let k_top = self.config.top_k_residuo.min(n_proto).max(1);
        let beta = self.config.beta_residuo;
        let mut acc_train_residual = acc_train_ridge;

        for ep in 0..self.config.epocas_residuo {
            rng.barajar(&mut todos);
            let frac = if self.config.epocas_residuo <= 1 {
                0.0
            } else {
                (ep as f64) / ((self.config.epocas_residuo - 1) as f64)
            };
            let lr_d = self.config.lr_delta * (1.0 - 0.7 * frac);
            let lr_c = self.config.lr_centro * (1.0 - 0.7 * frac);
            let reg = self.config.reg_delta;

            let mut aciertos_ep = 0usize;

            for lote in todos.chunks(batch_sz) {
                let protos_ref = &self.prototipos;
                let deltas_ref = &self.deltas_proto;
                let z_ref = &z_sub;
                let sr_ref = &sc_ridge_tr;
                let h_eff = hilos.min(lote.len().max(1));
                let sub = (lote.len() + h_eff - 1) / h_eff;

                let mut parc = Vec::with_capacity(h_eff);
                thread::scope(|s| {
                    let mut handles = Vec::with_capacity(h_eff);
                    for sub_lote in lote.chunks(sub) {
                        handles.push(s.spawn(move || {
                            let mut grad_delta = vec![0.0f64; n_proto * k_cls];
                            let mut grad_centro = vec![0.0f64; n_proto * d_sub];
                            let mut peso_acum = vec![0.0f64; n_proto];
                            let mut dists = vec![(0usize, 0.0f64); n_proto];
                            let mut pred_delta = vec![0.0f64; k_cls];
                            let mut s_comb = vec![0.0f64; k_cls];
                            let mut ok_l = 0usize;

                            for &idx in sub_lote {
                                let z = &z_ref[idx * d_sub..(idx + 1) * d_sub];
                                let sr = &sr_ref[idx * k_cls..(idx + 1) * k_cls];
                                let lbl = y[idx] as usize;

                                for m in 0..n_proto {
                                    let p = &protos_ref[m * d_sub..(m + 1) * d_sub];
                                    dists[m] = (m, l2_sq(z, p));
                                }
                                if k_top < n_proto {
                                    dists.select_nth_unstable_by(k_top - 1, |a, b| {
                                        a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
                                    });
                                }

                                let min_d2 = dists[..k_top]
                                    .iter()
                                    .map(|x| x.1)
                                    .fold(f64::INFINITY, f64::min);
                                let escala = (min_d2 * 0.5).max(0.08);

                                pred_delta.fill(0.0);
                                let mut sum_w = 0.0f64;
                                let mut pesos_k = [(0usize, 0.0f64); 32];
                                let k_use = k_top.min(32);
                                for j in 0..k_use {
                                    let (m, d2) = dists[j];
                                    let w = (-(d2 - min_d2) / escala).exp();
                                    pesos_k[j] = (m, w);
                                    sum_w += w;
                                }
                                let inv_w = if sum_w > 1e-12 { 1.0 / sum_w } else { 0.0 };
                                for j in 0..k_use {
                                    let (m, w) = pesos_k[j];
                                    let wn = w * inv_w;
                                    pesos_k[j].1 = wn;
                                    let dm = &deltas_ref[m * k_cls..(m + 1) * k_cls];
                                    for c in 0..k_cls {
                                        pred_delta[c] += wn * dm[c];
                                    }
                                }

                                // Predicción combinada: s_ridge + beta * delta_proto
                                for c in 0..k_cls {
                                    s_comb[c] = sr[c] + beta * pred_delta[c];
                                }
                                let acertado = argmax(&s_comb) == lbl;
                                if acertado {
                                    ok_l += 1;
                                }

                                // Error residual objetivo: e_c = y_onehot[c] - s_comb[c]
                                let mut err_norm_sq = 0.0f64;
                                let mut err_vec = [0.0f64; 32];
                                for c in 0..k_cls {
                                    let target = if c == lbl { 1.0 } else { 0.0 };
                                    let e = target - s_comb[c];
                                    err_vec[c] = e;
                                    err_norm_sq += e * e;
                                }

                                // Actualizar Δ_m y ligeramente el centro p_m en los top_k activos
                                for j in 0..k_use {
                                    let (m, wn) = pesos_k[j];
                                    if wn < 1e-4 {
                                        continue;
                                    }
                                    peso_acum[m] += wn;
                                    let bd = m * k_cls;
                                    for c in 0..k_cls {
                                        grad_delta[bd + c] += wn * err_vec[c];
                                    }
                                    // Atraer el prototipo hacia ejemplos donde aún hay error significativo
                                    if !acertado || err_norm_sq > 0.25 {
                                        let bc = m * d_sub;
                                        for d in 0..d_sub {
                                            grad_centro[bc + d] += wn * (z[d] - protos_ref[bc + d]);
                                        }
                                    }
                                }
                            }
                            (grad_delta, grad_centro, peso_acum, ok_l)
                        }));
                    }
                    for h in handles {
                        parc.push(h.join().expect("hilo residual falló"));
                    }
                });

                let mut tot_gd = vec![0.0f64; n_proto * k_cls];
                let mut tot_gc = vec![0.0f64; n_proto * d_sub];
                let mut tot_w = vec![0.0f64; n_proto];
                for (gd, gc, wa, ok_l) in parc {
                    aciertos_ep += ok_l;
                    for m in 0..n_proto {
                        if wa[m] > 0.0 {
                            tot_w[m] += wa[m];
                            let bd = m * k_cls;
                            for c in 0..k_cls {
                                tot_gd[bd + c] += gd[bd + c];
                            }
                            let bc = m * d_sub;
                            for d in 0..d_sub {
                                tot_gc[bc + d] += gc[bc + d];
                            }
                        }
                    }
                }

                for m in 0..n_proto {
                    let wm = tot_w[m];
                    if wm > 1e-9 {
                        let inv_wm = 1.0 / (wm + 1.0);
                        let bd = m * k_cls;
                        for c in 0..k_cls {
                            let val = self.deltas_proto[bd + c] * (1.0 - reg)
                                + lr_d * tot_gd[bd + c] * inv_wm;
                            self.deltas_proto[bd + c] = val.clamp(-1.5, 1.5);
                        }
                        if lr_c > 0.0 {
                            let bc = m * d_sub;
                            for d in 0..d_sub {
                                self.prototipos[bc + d] += lr_c * tot_gc[bc + d] * inv_wm;
                            }
                            normalizar_l2(&mut self.prototipos[bc..bc + d_sub]);
                        }
                    }
                }
            }
            acc_train_residual = (aciertos_ep as f64) / (n as f64);
        }

        let tiempo_residuo_s = t_res.elapsed().as_secs_f64();

        ReporteResidual {
            tiempo_ridge_s,
            tiempo_residuo_s,
            dim_entrada: dim,
            dim_subespacio: d_sub,
            num_prototipos: n_proto,
            acc_train_ridge,
            acc_train_residual,
        }
    }

    fn predecir_ridge_lote(&self, x_f32: &[f32], n: usize) -> Vec<f64> {
        let dim = self.dim;
        let k_cls = self.num_clases;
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
                handles.push(s.spawn(move || {
                    let mut out = vec![0.0f64; (fin - ini) * k_cls];
                    for (loc_i, i) in (ini..fin).enumerate() {
                        let fila = &x_f32[i * dim..(i + 1) * dim];
                        let dst = &mut out[loc_i * k_cls..(loc_i + 1) * k_cls];
                        dst.copy_from_slice(&self.sesgos_b);
                        for j in 0..dim {
                            let val = ((fila[j] - self.media[j]) * self.inv_std[j]) as f64;
                            let bw = j * k_cls;
                            for c in 0..k_cls {
                                dst[c] += val * self.pesos_w[bw + c];
                            }
                        }
                    }
                    out
                }));
            }
            for h in handles {
                partes.push(h.join().expect("hilo Ridge pred falló"));
            }
        });
        let mut total = Vec::with_capacity(n * k_cls);
        for p in partes {
            total.extend_from_slice(&p);
        }
        total
    }

    fn extraer_subespacio(&self, x_f32: &[f32], sc_ridge: &[f64], n: usize) -> Vec<f64> {
        let dim = self.dim;
        let k_cls = self.num_clases;
        let d_sel = self.indices_sub.len();
        let d_sub = self.dim_sub;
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
                handles.push(s.spawn(move || {
                    let mut out = vec![0.0f64; (fin - ini) * d_sub];
                    for (loc_i, i) in (ini..fin).enumerate() {
                        let fila = &x_f32[i * dim..(i + 1) * dim];
                        let sr = &sc_ridge[i * k_cls..(i + 1) * k_cls];
                        let dst = &mut out[loc_i * d_sub..(loc_i + 1) * d_sub];
                        for (k, &j) in self.indices_sub.iter().enumerate() {
                            dst[k] = ((fila[j] - self.media[j]) * self.inv_std[j]) as f64
                                * self.pesos_sub[k];
                        }
                        // Normalizar bloque visual y anexar logits de Ridge ponderados
                        normalizar_l2(&mut dst[..d_sel]);
                        for c in 0..k_cls {
                            dst[d_sel + c] = sr[c] * 0.5;
                        }
                        normalizar_l2(dst);
                    }
                    out
                }));
            }
            for h in handles {
                partes.push(h.join().expect("hilo subespacio falló"));
            }
        });
        let mut total = Vec::with_capacity(n * d_sub);
        for p in partes {
            total.extend_from_slice(&p);
        }
        total
    }

    /// Calcula `(scores_ridge, scores_residual_combinado)` de dimensión `n × num_clases`.
    pub fn puntuar_lote(&self, x_f32: &[f32]) -> (Vec<f64>, Vec<f64>) {
        let dim = self.dim;
        let n = x_f32.len() / dim;
        let k_cls = self.num_clases;
        let d_sub = self.dim_sub;
        let n_proto = self.deltas_proto.len() / k_cls;
        let k_top = self.config.top_k_residuo.min(n_proto).max(1);
        let beta = self.config.beta_residuo;
        let hilos = self.config.num_hilos.max(1).min(n.max(1));
        let tam_bloque = (n + hilos - 1) / hilos;

        let sc_ridge = self.predecir_ridge_lote(x_f32, n);
        let z_sub = self.extraer_subespacio(x_f32, &sc_ridge, n);

        let mut partes = Vec::with_capacity(hilos);
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(hilos);
            for b in 0..hilos {
                let ini = b * tam_bloque;
                let fin = (ini + tam_bloque).min(n);
                if ini >= fin {
                    continue;
                }
                let z_slice = &z_sub[ini * d_sub..fin * d_sub];
                let sr_slice = &sc_ridge[ini * k_cls..fin * k_cls];
                handles.push(s.spawn(move || {
                    let m_n = fin - ini;
                    let mut sc_comb = vec![0.0f64; m_n * k_cls];
                    let mut dists = vec![(0usize, 0.0f64); n_proto];

                    for loc_i in 0..m_n {
                        let z = &z_slice[loc_i * d_sub..(loc_i + 1) * d_sub];
                        let sr = &sr_slice[loc_i * k_cls..(loc_i + 1) * k_cls];
                        let out = &mut sc_comb[loc_i * k_cls..(loc_i + 1) * k_cls];
                        out.copy_from_slice(sr);

                        for m in 0..n_proto {
                            let p = &self.prototipos[m * d_sub..(m + 1) * d_sub];
                            dists[m] = (m, l2_sq(z, p));
                        }
                        if k_top < n_proto {
                            dists.select_nth_unstable_by(k_top - 1, |a, b| {
                                a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
                            });
                        }
                        let min_d2 = dists[..k_top]
                            .iter()
                            .map(|x| x.1)
                            .fold(f64::INFINITY, f64::min);
                        let escala = (min_d2 * 0.5).max(0.08);

                        let mut sum_w = 0.0f64;
                        let mut delta_acc = [0.0f64; 32];
                        for &(m, d2) in &dists[..k_top] {
                            let w = (-(d2 - min_d2) / escala).exp();
                            sum_w += w;
                            let dm = &self.deltas_proto[m * k_cls..(m + 1) * k_cls];
                            for c in 0..k_cls {
                                delta_acc[c] += w * dm[c];
                            }
                        }
                        if sum_w > 1e-12 {
                            let inv = beta / sum_w;
                            for c in 0..k_cls {
                                out[c] += delta_acc[c] * inv;
                            }
                        }
                    }
                    sc_comb
                }));
            }
            for h in handles {
                partes.push(h.join().expect("hilo eval residual falló"));
            }
        });

        let mut all_comb = Vec::with_capacity(n * k_cls);
        for p in partes {
            all_comb.extend_from_slice(&p);
        }
        (sc_ridge, all_comb)
    }

    /// Evalúa devolviendo `(acc_ridge, acc_residual_real, infer_ms)`.
    pub fn evaluar(&self, x_f32: &[f32], y: &[u8]) -> (f64, f64, f64) {
        let t0 = Instant::now();
        let (sc_r, sc_c) = self.puntuar_lote(x_f32);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (ar, ac) = self.medir_acc(&sc_r, &sc_c, y);
        (ar, ac, ms)
    }

    /// Evalúa con TTA (promediando puntajes de original + espejo horizontal).
    pub fn evaluar_tta(&self, x_orig: &[f32], x_flip: &[f32], y: &[u8]) -> (f64, f64) {
        let (r1, c1) = self.puntuar_lote(x_orig);
        let (r2, c2) = self.puntuar_lote(x_flip);
        let sc_r: Vec<f64> = r1.iter().zip(r2.iter()).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let sc_c: Vec<f64> = c1.iter().zip(c2.iter()).map(|(&a, &b)| 0.5 * (a + b)).collect();
        self.medir_acc(&sc_r, &sc_c, y)
    }

    fn medir_acc(&self, sc_r: &[f64], sc_c: &[f64], y: &[u8]) -> (f64, f64) {
        let n = y.len();
        let k = self.num_clases;
        let mut ok_r = 0usize;
        let mut ok_c = 0usize;
        for i in 0..n {
            if argmax(&sc_r[i * k..(i + 1) * k]) == y[i] as usize {
                ok_r += 1;
            }
            if argmax(&sc_c[i * k..(i + 1) * k]) == y[i] as usize {
                ok_c += 1;
            }
        }
        let nf = n.max(1) as f64;
        ((ok_r as f64) / nf, (ok_c as f64) / nf)
    }
}

#[inline]
fn argmax(v: &[f64]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i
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

#[allow(dead_code)]
fn cholesky_lower(a: &[f64], d: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut sum = a[i * d + j];
            for k in 0..j {
                sum -= l[i * d + k] * l[j * d + k];
            }
            if i == j {
                if sum <= 1e-15 || !sum.is_finite() {
                    return None;
                }
                l[i * d + j] = sum.sqrt();
            } else {
                l[i * d + j] = sum / l[j * d + j];
            }
        }
    }
    Some(l)
}

#[allow(dead_code)]
fn resolver_cholesky(l: &[f64], d: usize, b: &[f64], out: &mut [f64]) {
    let mut z = vec![0.0f64; d];
    for i in 0..d {
        let mut sum = b[i];
        let row = &l[i * d..i * d + i];
        for j in 0..i {
            sum -= row[j] * z[j];
        }
        z[i] = sum / l[i * d + i];
    }
    for i in (0..d).rev() {
        let mut sum = z[i];
        for j in (i + 1)..d {
            sum -= l[j * d + i] * out[j];
        }
        out[i] = sum / l[i * d + i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prototipos_residuales_corrigen_no_linealidad_sobre_ridge() {
        // Problema XOR en 2D: Ridge lineal puro falla (~50%), prototipos residuales deben resolverlo (>90%)
        let mut x = Vec::new();
        let mut y = Vec::new();
        let mut rng = RngLigero::nuevo(99);
        for i in 0..400 {
            let a = if (i % 4) < 2 { 1.0f32 } else { -1.0f32 };
            let b = if (i % 2) == 0 { 1.0f32 } else { -1.0f32 };
            let cls = if (a * b) > 0.0 { 1u8 } else { 0u8 };
            let n1 = ((rng.siguiente_u64() % 1000) as f32 / 5000.0) - 0.1;
            let n2 = ((rng.siguiente_u64() % 1000) as f32 / 5000.0) - 0.1;
            x.extend_from_slice(&[a + n1, b + n2]);
            y.push(cls);
        }
        let cfg = ConfigCabezaResidual {
            lambda_ridge: 1.0,
            top_d_residuo: 2,
            num_prototipos_residuo: 16,
            epocas_residuo: 8,
            lr_delta: 0.35,
            beta_residuo: 1.0,
            num_hilos: 2,
            ..Default::default()
        };
        let mut cab = CabezaResidual::nueva(cfg);
        cab.entrenar(&x, 2, &y);
        let (ar, ac, _) = cab.evaluar(&x, &y);
        assert!(
            ac > ar + 0.35 && ac > 0.90,
            "los prototipos residuales deben resolver XOR sobre Ridge: ridge={ar:.3}, residual={ac:.3}"
        );
    }
}
