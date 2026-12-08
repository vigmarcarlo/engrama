//! Consolidación nocturna / incremental (`engrama_core v0.7.0`):
//! Agrupamiento intra-clase por celda IVF mediante distancia de Mahalanobis mutua
//! simetrizada, fusión exacta de momentos de segundo orden (Welford paralelo sin datos
//! crudos), recálculo de precisión Cholesky/Diagonal y poda de radios del índice IVF.

use std::collections::{BTreeMap, HashMap};

use rayon::prelude::*;

use crate::engrama_multifaceta::{
    idx_tri, EngramaMultifaceta, FacetaModal, MotorMultifaceta, PrecisionModal,
};

/// Métricas resumidas devueltas por `MotorMultifaceta::consolidar_memoria`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResumenConsolidacion {
    pub engramas_antes: usize,
    pub engramas_despues: usize,
    pub grupos_fusionados: usize,
    pub esquemas_creados: usize,
    /// Fracción de reducción de prototipos en `[0.0, 1.0]`: `1.0 - (despues / antes)`.
    pub tasa_compresion: f32,
}

/// Distancia de Mahalanobis mutua simetrizada (normalizada por dimensión) entre dos engramas:
/// $d_{\text{mutua}}(A, B) = \frac{1}{2} \big(\sqrt{\tilde{d}_A^2(\mu_B)} + \sqrt{\tilde{d}_B^2(\mu_A)}\big)$,
/// promediada sobre todas las modalidades compartidas.
pub fn distancia_mahalanobis_mutua(a: &EngramaMultifaceta, b: &EngramaMultifaceta) -> f32 {
    let mut suma = 0.0f32;
    let mut n_comp = 0usize;
    for fa in &a.facetas {
        if let Some(fb) = b.faceta(fa.modalidad_id) {
            if fa.dim == fb.dim {
                let d_ab = fa.distancia_mahalanobis_norm_sq(&fb.centroide).sqrt();
                let d_ba = fb.distancia_mahalanobis_norm_sq(&fa.centroide).sqrt();
                suma += 0.5 * (d_ab + d_ba);
                n_comp += 1;
            }
        }
    }
    if n_comp == 0 {
        f32::INFINITY
    } else {
        suma / (n_comp as f32)
    }
}

/// Fusión exacta sin datos crudos de dos `FacetaModal` de la misma modalidad y dimensión
/// mediante actualización paralela de momentos de segundo orden (Welford paralelo):
///
/// $$\mu_{AB} = \frac{n_A \mu_A + n_B \mu_B}{n_A + n_B}$$
/// $$\Sigma_{AB} = \frac{n_A \Sigma_A + n_B \Sigma_B}{n_A + n_B} + \frac{n_A n_B}{(n_A + n_B)^2}(\mu_A - \mu_B)(\mu_A - \mu_B)^T$$
pub fn fusionar_facetas_welford(a: &FacetaModal, b: &FacetaModal, lambda: f32) -> FacetaModal {
    debug_assert_eq!(a.modalidad_id, b.modalidad_id);
    debug_assert_eq!(a.dim, b.dim);

    let d = a.dim as usize;
    let na = a.n_muestras.max(1) as f64;
    let nb = b.n_muestras.max(1) as f64;
    let nab = na + nb;
    let wa = na / nab;
    let wb = nb / nab;
    let factor_diff = (na * nb) / (nab * nab);

    let mut diff = vec![0.0f64; d];
    let mut centroide = vec![0.0f32; d];
    for i in 0..d {
        let ma = a.centroide[i] as f64;
        let mb = b.centroide[i] as f64;
        diff[i] = ma - mb;
        centroide[i] = (wa * ma + wb * mb) as f32;
    }

    let mut precision = match (&a.precision, &b.precision) {
        (
            PrecisionModal::CholeskyCompleta { covarianza: ca, .. },
            PrecisionModal::CholeskyCompleta { covarianza: cb, .. },
        ) => {
            let mut cov_ab = vec![0.0f32; ca.len()];
            for i in 0..d {
                for j in 0..=i {
                    let k = idx_tri(i, j);
                    let val = wa * (ca[k] as f64)
                        + wb * (cb[k] as f64)
                        + factor_diff * diff[i] * diff[j];
                    cov_ab[k] = val as f32;
                }
            }
            PrecisionModal::CholeskyCompleta {
                covarianza: cov_ab,
                precision_cholesky: Vec::new(),
            }
        }
        (
            PrecisionModal::Diagonal { varianza: va, .. },
            PrecisionModal::Diagonal { varianza: vb, .. },
        ) => {
            let mut var_ab = vec![0.0f32; d];
            for i in 0..d {
                let val = wa * (va[i] as f64)
                    + wb * (vb[i] as f64)
                    + factor_diff * diff[i] * diff[i];
                var_ab[i] = val.max(0.0) as f32;
            }
            PrecisionModal::Diagonal {
                varianza: var_ab,
                inv_varianza: Vec::new(),
            }
        }
        (
            PrecisionModal::Compartida {
                banco_id: ba,
                escala_local: ea,
            },
            PrecisionModal::Compartida {
                banco_id: bb,
                escala_local: eb,
            },
        ) if ba == bb => PrecisionModal::Compartida {
            banco_id: *ba,
            escala_local: (wa * (*ea as f64) + wb * (*eb as f64)) as f32,
        },
        // Fallback heterogéneo: proyectar ambas a Diagonal
        (pa, pb) => {
            let mut var_ab = vec![0.0f32; d];
            for i in 0..d {
                let va_i = match pa {
                    PrecisionModal::Diagonal { varianza, .. } => varianza[i] as f64,
                    PrecisionModal::CholeskyCompleta { covarianza, .. } => {
                        covarianza[idx_tri(i, i)] as f64
                    }
                    PrecisionModal::Compartida { .. } => 0.0,
                };
                let vb_i = match pb {
                    PrecisionModal::Diagonal { varianza, .. } => varianza[i] as f64,
                    PrecisionModal::CholeskyCompleta { covarianza, .. } => {
                        covarianza[idx_tri(i, i)] as f64
                    }
                    PrecisionModal::Compartida { .. } => 0.0,
                };
                let val = wa * va_i + wb * vb_i + factor_diff * diff[i] * diff[i];
                var_ab[i] = val.max(0.0) as f32;
            }
            PrecisionModal::Diagonal {
                varianza: var_ab,
                inv_varianza: Vec::new(),
            }
        }
    };

    precision.recalcular(d, lambda);

    FacetaModal {
        modalidad_id: a.modalidad_id,
        dim: a.dim,
        centroide,
        precision,
        peso_base: (wa * (a.peso_base as f64) + wb * (b.peso_base as f64)) as f32,
        n_muestras: a.n_muestras.saturating_add(b.n_muestras),
        activaciones: a.activaciones.saturating_add(b.activaciones),
    }
}

/// Fusiona un grupo de engramas de la misma clase en un único **Esquema Semántico Consolidado**.
fn fusionar_grupo_engramas(
    grupo: &[&EngramaMultifaceta],
    nuevo_id: u64,
    lambda: f32,
) -> EngramaMultifaceta {
    let clase_id = grupo[0].clase_id;
    let mut facetas_por_mod: BTreeMap<u8, FacetaModal> = BTreeMap::new();

    for eng in grupo {
        for f in &eng.facetas {
            match facetas_por_mod.get(&f.modalidad_id) {
                None => {
                    facetas_por_mod.insert(f.modalidad_id, f.clone());
                }
                Some(acum) if acum.dim == f.dim => {
                    let fusionada = fusionar_facetas_welford(acum, f, lambda);
                    facetas_por_mod.insert(f.modalidad_id, fusionada);
                }
                Some(_) => {}
            }
        }
    }

    // Consolidar aristas del grafo preservando la fuerza hebbiana máxima
    let mut aristas: BTreeMap<(u64, u8), f32> = BTreeMap::new();
    for eng in grupo {
        for &(dest, tipo, fuerza) in &eng.vecinos_grafo {
            let entry = aristas.entry((dest, tipo)).or_insert(0.0);
            if fuerza > *entry {
                *entry = fuerza;
            }
        }
    }
    let vecinos_grafo = aristas
        .into_iter()
        .map(|((dest, tipo), fuerza)| (dest, tipo, fuerza))
        .collect();

    EngramaMultifaceta {
        id: nuevo_id,
        clase_id,
        facetas: facetas_por_mod.into_values().collect(),
        vecinos_grafo,
        es_esquema_consolidado: true,
    }
}

impl MotorMultifaceta {
    /// Consolidación nocturna / incremental de la memoria episódica en esquemas semánticos.
    ///
    /// 1. Agrupa engramas intra-clase dentro de cada celda del `IndiceIVF` cuya distancia de
    ///    Mahalanobis mutua sea `< umbral_similitud`.
    /// 2. Fusiona los grupos con soporte `>= min_soporte` mediante Welford paralelo exacto
    ///    sin requerir datos crudos.
    /// 3. Recalcula precisión Cholesky/Diagonal y actualiza los radios de poda del `IndiceIVF`.
    pub fn consolidar_memoria(
        &mut self,
        umbral_similitud: f32,
        min_soporte: usize,
    ) -> ResumenConsolidacion {
        let engramas_antes = self.engramas.len();
        let min_s = min_soporte.max(2);
        if engramas_antes < min_s {
            return ResumenConsolidacion {
                engramas_antes,
                engramas_despues: engramas_antes,
                grupos_fusionados: 0,
                esquemas_creados: 0,
                tasa_compresion: 0.0,
            };
        }

        // Asegurar partición IVF vigente
        if self.config.usar_ivf && self.ivf_celdas.is_empty() {
            self.reconstruir_ivf();
        }

        let celdas_indices: Vec<Vec<usize>> = if self.config.usar_ivf && !self.ivf_celdas.is_empty()
        {
            self.ivf_celdas.iter().map(|c| c.miembros.clone()).collect()
        } else {
            vec![(0..engramas_antes).collect()]
        };

        let lam = self.config.lambda_reg;
        let engramas_ref = &self.engramas;

        // Agrupamiento y fusión Welford paralela por celda IVF con `rayon`
        let resultados_celdas: Vec<(Vec<(Vec<u64>, EngramaMultifaceta)>, Vec<EngramaMultifaceta>)> =
            celdas_indices
                .into_par_iter()
                .map(|miembros| {
                    let mut por_clase: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
                    for idx in miembros {
                        por_clase
                            .entry(engramas_ref[idx].clase_id)
                            .or_default()
                            .push(idx);
                    }
                    let mut esquemas_loc = Vec::new();
                    let mut sin_fusionar_loc = Vec::new();

                    for (_clase_id, indices_clase) in por_clase {
                        let mut visitado = vec![false; indices_clase.len()];
                        for i in 0..indices_clase.len() {
                            if visitado[i] {
                                continue;
                            }
                            visitado[i] = true;
                            let seed_idx = indices_clase[i];
                            let mut grupo_indices = vec![seed_idx];

                            for j in (i + 1)..indices_clase.len() {
                                if visitado[j] {
                                    continue;
                                }
                                let cand_idx = indices_clase[j];
                                let d_mut = distancia_mahalanobis_mutua(
                                    &engramas_ref[seed_idx],
                                    &engramas_ref[cand_idx],
                                );
                                if d_mut < umbral_similitud {
                                    visitado[j] = true;
                                    grupo_indices.push(cand_idx);
                                }
                            }

                            if grupo_indices.len() >= min_s {
                                let refs: Vec<&EngramaMultifaceta> =
                                    grupo_indices.iter().map(|&idx| &engramas_ref[idx]).collect();
                                let ids_viejos: Vec<u64> = refs.iter().map(|e| e.id).collect();
                                let esquema = fusionar_grupo_engramas(&refs, 0, lam);
                                esquemas_loc.push((ids_viejos, esquema));
                            } else {
                                for idx in grupo_indices {
                                    sin_fusionar_loc.push(engramas_ref[idx].clone());
                                }
                            }
                        }
                    }
                    (esquemas_loc, sin_fusionar_loc)
                })
                .collect();

        let mut nuevos_engramas: Vec<EngramaMultifaceta> = Vec::new();
        let mut remap_ids: HashMap<u64, u64> = HashMap::new();
        let mut grupos_fusionados = 0usize;
        let mut esquemas_creados = 0usize;

        for (esquemas_loc, sin_fusionar_loc) in resultados_celdas {
            for (ids_viejos, mut esquema) in esquemas_loc {
                let nuevo_id = self.siguiente_id;
                self.siguiente_id += 1;
                esquema.id = nuevo_id;
                for old_id in ids_viejos {
                    remap_ids.insert(old_id, nuevo_id);
                }
                nuevos_engramas.push(esquema);
                grupos_fusionados += 1;
                esquemas_creados += 1;
            }
            for e in sin_fusionar_loc {
                remap_ids.insert(e.id, e.id);
                nuevos_engramas.push(e);
            }
        }

        // Remapear referencias del grafo relacional tras la fusión y evitar auto-lazos
        for eng in &mut nuevos_engramas {
            let mut dedup: BTreeMap<(u64, u8), f32> = BTreeMap::new();
            for &(dest, tipo, fuerza) in &eng.vecinos_grafo {
                let dest_nuevo = remap_ids.get(&dest).copied().unwrap_or(dest);
                if dest_nuevo != eng.id {
                    let e = dedup.entry((dest_nuevo, tipo)).or_insert(0.0);
                    if fuerza > *e {
                        *e = fuerza;
                    }
                }
            }
            eng.vecinos_grafo = dedup
                .into_iter()
                .map(|((d, t), f)| (d, t, f))
                .collect();
        }

        self.engramas = nuevos_engramas;
        if self.config.usar_ivf {
            self.reconstruir_ivf();
        }

        let engramas_despues = self.engramas.len();
        let tasa_compresion = if engramas_antes > 0 {
            1.0 - (engramas_despues as f32 / engramas_antes as f32)
        } else {
            0.0
        };

        ResumenConsolidacion {
            engramas_antes,
            engramas_despues,
            grupos_fusionados,
            esquemas_creados,
            tasa_compresion,
        }
    }
}

