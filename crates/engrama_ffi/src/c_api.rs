//! Interfaz C-ABI *zero-copy* (`cdylib`) para `engrama_core v0.7.0` y `engrama_cortex v0.2.0`.
//!
//! Todos los vectores numéricos se reciben como punteros `*const f32` directamente desde
//! arreglos contiguos de NumPy (`np.ascontiguousarray(..., dtype=np.float32)`) sin copias ni JSON.

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::slice;
use std::thread;

use rayon::prelude::*;

use engrama_core::{ConfigMultifaceta, Invariante, MotorMultifaceta, PrecisionModal, SenalModulatoria};
use engrama_cortex::parche::muestrear_parches;
use engrama_cortex::{
    BlanqueadorZca, CabezaResidual, CapaV1, CapaV2Dispersa, ConfigCabezaResidual,
    ConfigEnrutamiento, ConfigParche, ConfigV1, ConfigV2Dispersa, EnrutamientoGeometrico,
    Imagen2D, ModoActivacion, ModoPooling, ModoSpm, PiramideEspacial, PoolEspacial,
};

// =============================================================================
// 1. C-ABI para engrama_core v0.7.0 (MotorMultifaceta + Consolidación + .eng v3)
// =============================================================================

/// Crea un `MotorMultifaceta` en el heap y retorna su puntero opaco.
#[no_mangle]
pub extern "C" fn engrama_mf_crear(
    lambda_reg: f32,
    umbral_cholesky: u32,
    eps_sensor: f32,
    umbral_ood: f32,
    radio_fusion_online: f32,
    usar_ivf: u8,
    ivf_n_probe: u32,
    ivf_max_celdas: u32,
) -> *mut MotorMultifaceta {
    let cfg = ConfigMultifaceta {
        lambda_reg: if lambda_reg.is_finite() && lambda_reg > 0.0 {
            lambda_reg
        } else {
            0.25
        },
        umbral_cholesky: umbral_cholesky as usize,
        eps_sensor: if eps_sensor.is_finite() && eps_sensor >= 0.0 {
            eps_sensor
        } else {
            1e-6
        },
        umbral_ood: if umbral_ood.is_finite() {
            umbral_ood
        } else {
            0.15
        },
        radio_fusion_online: if radio_fusion_online.is_finite() && radio_fusion_online >= 0.0 {
            radio_fusion_online
        } else {
            0.0
        },
        usar_ivf: usar_ivf != 0,
        ivf_n_probe: (ivf_n_probe as usize).max(1),
        ivf_max_celdas: (ivf_max_celdas as usize).max(1),
    };
    Box::into_raw(Box::new(MotorMultifaceta::nuevo(cfg)))
}

/// Libera un `MotorMultifaceta` creado con `engrama_mf_crear` o `engrama_mf_cargar`.
#[no_mangle]
pub unsafe extern "C" fn engrama_mf_destruir(ptr: *mut MotorMultifaceta) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

/// Aprende un ejemplo multimodal *zero-copy* desde un buffer contiguo `datos_flat`.
/// Retorna el `engrama_id` asignado (`> 0`), o `0` en caso de error.
#[no_mangle]
pub unsafe extern "C" fn engrama_mf_aprender(
    ptr: *mut MotorMultifaceta,
    clase_id: u32,
    n_mods: usize,
    mod_ids: *const u8,
    dims: *const u32,
    pesos: *const f32,
    datos_flat: *const f32,
) -> u64 {
    if ptr.is_null() || n_mods == 0 || mod_ids.is_null() || dims.is_null() || datos_flat.is_null() {
        return 0;
    }
    let motor = &mut *ptr;
    let ids = slice::from_raw_parts(mod_ids, n_mods);
    let ds = slice::from_raw_parts(dims, n_mods);
    let total_floats: usize = ds.iter().map(|&d| d as usize).sum();
    let flat = slice::from_raw_parts(datos_flat, total_floats);

    let mut mods: Vec<(u8, &[f32])> = Vec::with_capacity(n_mods);
    let mut off = 0usize;
    for i in 0..n_mods {
        let d = ds[i] as usize;
        mods.push((ids[i], &flat[off..off + d]));
        off += d;
    }

    let res = if pesos.is_null() {
        motor.aprender(clase_id, &mods)
    } else {
        let ps = slice::from_raw_parts(pesos, n_mods);
        motor.aprender_con_pesos(clase_id, &mods, ps)
    };
    res.unwrap_or(0)
}

/// Inferencia multimodal *zero-copy* de una muestra (actualiza `.explicar()`).
/// Retorna `1` si hay predicción válida (no abstención), `0` en caso de abstención o error.
#[no_mangle]
pub unsafe extern "C" fn engrama_mf_inferir(
    ptr: *mut MotorMultifaceta,
    n_mods: usize,
    mod_ids: *const u8,
    dims: *const u32,
    datos_flat: *const f32,
    out_clase: *mut i64,
    out_confianza: *mut f32,
    out_es_ood: *mut u8,
    out_engrama_id: *mut u64,
) -> u8 {
    if ptr.is_null() || n_mods == 0 || mod_ids.is_null() || dims.is_null() || datos_flat.is_null() {
        return 0;
    }
    let motor = &mut *ptr;
    let ids = slice::from_raw_parts(mod_ids, n_mods);
    let ds = slice::from_raw_parts(dims, n_mods);
    let total_floats: usize = ds.iter().map(|&d| d as usize).sum();
    let flat = slice::from_raw_parts(datos_flat, total_floats);

    let mut mods: Vec<(u8, &[f32])> = Vec::with_capacity(n_mods);
    let mut off = 0usize;
    for i in 0..n_mods {
        let d = ds[i] as usize;
        mods.push((ids[i], &flat[off..off + d]));
        off += d;
    }

    let r = motor.inferir(&mods);
    if !out_clase.is_null() {
        *out_clase = r.clase_id.map(|c| c as i64).unwrap_or(-1);
    }
    if !out_confianza.is_null() {
        *out_confianza = r.confianza;
    }
    if !out_es_ood.is_null() {
        *out_es_ood = r.es_ood as u8;
    }
    if !out_engrama_id.is_null() {
        *out_engrama_id = r.engrama_id.unwrap_or(0);
    }
    u8::from(r.clase_id.is_some())
}

/// Inferencia *zero-copy* por lotes (sin overhead de bucle en Python).
#[no_mangle]
pub unsafe extern "C" fn engrama_mf_inferir_lote(
    ptr: *const MotorMultifaceta,
    n_muestras: usize,
    n_mods: usize,
    mod_ids: *const u8,
    dims: *const u32,
    datos_flat: *const f32,
    out_clases: *mut i64,
    out_confianzas: *mut f32,
    out_ood: *mut u8,
) -> usize {
    if ptr.is_null()
        || n_muestras == 0
        || n_mods == 0
        || mod_ids.is_null()
        || dims.is_null()
        || datos_flat.is_null()
        || out_clases.is_null()
        || out_confianzas.is_null()
        || out_ood.is_null()
    {
        return 0;
    }
    let motor = &*ptr;
    let ids = slice::from_raw_parts(mod_ids, n_mods);
    let ds = slice::from_raw_parts(dims, n_mods);
    let stride: usize = ds.iter().map(|&d| d as usize).sum();
    let flat = slice::from_raw_parts(datos_flat, n_muestras * stride);
    let clases = slice::from_raw_parts_mut(out_clases, n_muestras);
    let confs = slice::from_raw_parts_mut(out_confianzas, n_muestras);
    let oods = slice::from_raw_parts_mut(out_ood, n_muestras);

    // Inferencia paralela zero-copy con `rayon` cuando el lote es grande
    if n_muestras >= 128 {
        let resultados: Vec<(i64, f32, u8)> = (0..n_muestras)
            .into_par_iter()
            .map(|i| {
                let mut mods: Vec<(u8, &[f32])> = Vec::with_capacity(n_mods);
                let mut off = i * stride;
                for m in 0..n_mods {
                    let d = ds[m] as usize;
                    mods.push((ids[m], &flat[off..off + d]));
                    off += d;
                }
                let r = motor.inferir_inmutable(&mods);
                (r.clase_id.map(|c| c as i64).unwrap_or(-1), r.confianza, r.es_ood as u8)
            })
            .collect();
        for (i, (c, cf, o)) in resultados.into_iter().enumerate() {
            clases[i] = c;
            confs[i] = cf;
            oods[i] = o;
        }
    } else {
        let mut mods: Vec<(u8, &[f32])> = Vec::with_capacity(n_mods);
        for i in 0..n_muestras {
            mods.clear();
            let mut off = i * stride;
            for m in 0..n_mods {
                let d = ds[m] as usize;
                mods.push((ids[m], &flat[off..off + d]));
                off += d;
            }
            let r = motor.inferir_inmutable(&mods);
            clases[i] = r.clase_id.map(|c| c as i64).unwrap_or(-1);
            confs[i] = r.confianza;
            oods[i] = r.es_ood as u8;
        }
    }
    n_muestras
}

/// Ejecuta consolidación nocturna Welford + poda IVF y retorna la `tasa_compresion` en `[0, 1]`.
#[no_mangle]
pub unsafe extern "C" fn engrama_mf_consolidar(
    ptr: *mut MotorMultifaceta,
    umbral_similitud: f32,
    min_soporte: usize,
    out_antes: *mut usize,
    out_despues: *mut usize,
    out_esquemas: *mut usize,
) -> f32 {
    if ptr.is_null() {
        return 0.0;
    }
    let motor = &mut *ptr;
    let r = motor.consolidar_memoria(umbral_similitud, min_soporte);
    if !out_antes.is_null() {
        *out_antes = r.engramas_antes;
    }
    if !out_despues.is_null() {
        *out_despues = r.engramas_despues;
    }
    if !out_esquemas.is_null() {
        *out_esquemas = r.esquemas_creados;
    }
    r.tasa_compresion
}

#[no_mangle]
pub unsafe extern "C" fn engrama_mf_num_engramas(ptr: *const MotorMultifaceta) -> usize {
    if ptr.is_null() {
        0
    } else {
        (*ptr).num_engramas()
    }
}

#[no_mangle]
pub unsafe extern "C" fn engrama_mf_num_consolidados(ptr: *const MotorMultifaceta) -> usize {
    if ptr.is_null() {
        0
    } else {
        (*ptr).num_consolidados()
    }
}

/// Guarda el motor en formato binario `.eng` v3 con verificación `CRC32`. Retorna `0` si OK, `-1` si error.
#[no_mangle]
pub unsafe extern "C" fn engrama_mf_guardar_v3(
    ptr: *const MotorMultifaceta,
    ruta_cstr: *const c_char,
) -> i32 {
    if ptr.is_null() || ruta_cstr.is_null() {
        return -1;
    }
    let Ok(ruta) = CStr::from_ptr(ruta_cstr).to_str() else {
        return -1;
    };
    match (*ptr).guardar_v3(ruta) {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

/// Carga un archivo `.eng` (v1, v2 o v3 con verificación `CRC32`) y devuelve el puntero opaco (null si error).
#[no_mangle]
pub unsafe extern "C" fn engrama_mf_cargar(ruta_cstr: *const c_char) -> *mut MotorMultifaceta {
    if ruta_cstr.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(ruta) = CStr::from_ptr(ruta_cstr).to_str() else {
        return std::ptr::null_mut();
    };
    match MotorMultifaceta::cargar_archivo(ruta) {
        Ok(m) => Box::into_raw(Box::new(m)),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Devuelve la explicación textual de la última inferencia (liberar con `engrama_mf_liberar_str`).
#[no_mangle]
pub unsafe extern "C" fn engrama_mf_explicar(ptr: *const MotorMultifaceta) -> *mut c_char {
    if ptr.is_null() {
        return std::ptr::null_mut();
    }
    let txt = match (*ptr).explicar() {
        Some(t) => t.resumen_texto(),
        None => "sin_inferencias".to_string(),
    };
    CString::new(txt)
        .map(|c| c.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

/// Libera un string retornado por `engrama_mf_explicar`.
#[no_mangle]
pub unsafe extern "C" fn engrama_mf_liberar_str(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}

/// Hook 2 (`v0.7.1`): Registra un banco compartido de precisión (`Diagonal` o `CholeskyCompleta`)
/// y retorna su `banco_id` (`>= 0`), o `-1` en caso de error.
#[no_mangle]
pub unsafe extern "C" fn engrama_mf_registrar_banco_precision(
    ptr: *mut MotorMultifaceta,
    dim: u32,
    lambda_reg: f32,
    es_cholesky: u8,
) -> i32 {
    if ptr.is_null() || dim == 0 {
        return -1;
    }
    let motor = &mut *ptr;
    let umbral = if es_cholesky != 0 {
        dim as usize
    } else {
        0usize
    };
    let prec = PrecisionModal::nueva_inicial(dim as usize, lambda_reg, umbral);
    motor.registrar_banco_precision(prec) as i32
}

/// Aprende un engrama multimodal referenciando bancos de precisión compartidos (`banco_id >= 0`).
#[no_mangle]
pub unsafe extern "C" fn engrama_mf_aprender_con_banco(
    ptr: *mut MotorMultifaceta,
    clase_id: u32,
    n_mods: usize,
    mod_ids: *const u8,
    dims: *const u32,
    banco_ids: *const i32,
    escalas: *const f32,
    datos_flat: *const f32,
) -> u64 {
    if ptr.is_null()
        || n_mods == 0
        || mod_ids.is_null()
        || dims.is_null()
        || banco_ids.is_null()
        || escalas.is_null()
        || datos_flat.is_null()
    {
        return 0;
    }
    let motor = &mut *ptr;
    let ids = slice::from_raw_parts(mod_ids, n_mods);
    let ds = slice::from_raw_parts(dims, n_mods);
    let bids = slice::from_raw_parts(banco_ids, n_mods);
    let escs = slice::from_raw_parts(escalas, n_mods);
    let total_floats: usize = ds.iter().map(|&d| d as usize).sum();
    let flat = slice::from_raw_parts(datos_flat, total_floats);

    let mut mods: Vec<(u8, &[f32])> = Vec::with_capacity(n_mods);
    let mut bancos: Vec<(u8, u16, f32)> = Vec::new();
    let mut off = 0usize;
    for i in 0..n_mods {
        let d = ds[i] as usize;
        mods.push((ids[i], &flat[off..off + d]));
        if bids[i] >= 0 {
            bancos.push((ids[i], bids[i] as u16, escs[i]));
        }
        off += d;
    }
    motor
        .aprender_con_banco(clase_id, &mods, &bancos)
        .unwrap_or(0)
}

/// Devuelve la huella total en bytes de las matrices de precisión en memoria.
#[no_mangle]
pub unsafe extern "C" fn engrama_mf_memoria_precision_bytes(
    ptr: *const MotorMultifaceta,
) -> usize {
    if ptr.is_null() {
        0
    } else {
        (*ptr).memoria_precision_bytes()
    }
}

/// Conecta dos engramas en el grafo relacional (`vecinos_grafo`) con fuerza hebbiana.
#[no_mangle]
pub unsafe extern "C" fn engrama_mf_conectar_grafo(
    ptr: *mut MotorMultifaceta,
    origen_id: u64,
    destino_id: u64,
    tipo_relacion: u8,
    fuerza: f32,
) {
    if !ptr.is_null() {
        (*ptr).conectar_grafo(origen_id, destino_id, tipo_relacion, fuerza);
    }
}

/// Registra una invariante ontológica física/clínica en cortocircuito (`x{feature_idx} <= max_val`).
#[no_mangle]
pub unsafe extern "C" fn engrama_mf_agregar_invariante_umbral(
    ptr: *mut MotorMultifaceta,
    nombre_cstr: *const c_char,
    feature_idx: u32,
    max_val: f64,
) -> i32 {
    if ptr.is_null() || nombre_cstr.is_null() || !max_val.is_finite() {
        return -1;
    }
    let Ok(nombre) = CStr::from_ptr(nombre_cstr).to_str() else {
        return -1;
    };
    let clave = format!("x{feature_idx}");
    let desc = format!("{clave} <= {max_val}");
    (*ptr).invariantes.agregar(Invariante::nueva(
        nombre.to_string(),
        desc,
        move |f, _| f.obtener(&clave).map(|v| v <= max_val).unwrap_or(true),
    ));
    0
}

/// Hook 1 (`v0.7.1`): Inferencia modulada *zero-copy* con `SenalModulatoria`
/// (invariantes en cortocircuito, ganancias modales, temperatura RBF, 1 salto de grafo y priming).
#[no_mangle]
pub unsafe extern "C" fn engrama_mf_inferir_modulado(
    ptr: *mut MotorMultifaceta,
    n_mods: usize,
    mod_ids: *const u8,
    dims: *const u32,
    datos_flat: *const f32,
    contexto_id: u32,
    n_gan_modal: usize,
    gan_mod_ids: *const u8,
    gan_mod_vals: *const f32,
    temperatura_rbf: f32,
    n_priming: usize,
    prim_clases: *const u32,
    prim_vals: *const f32,
    out_clase: *mut i64,
    out_confianza: *mut f32,
    out_es_ood: *mut u8,
    out_engrama_id: *mut u64,
) -> u8 {
    if ptr.is_null() || n_mods == 0 || mod_ids.is_null() || dims.is_null() || datos_flat.is_null() {
        return 0;
    }
    let motor = &mut *ptr;
    let ids = slice::from_raw_parts(mod_ids, n_mods);
    let ds = slice::from_raw_parts(dims, n_mods);
    let total_floats: usize = ds.iter().map(|&d| d as usize).sum();
    let flat = slice::from_raw_parts(datos_flat, total_floats);

    let mut mods: Vec<(u8, &[f32])> = Vec::with_capacity(n_mods);
    let mut off = 0usize;
    for i in 0..n_mods {
        let d = ds[i] as usize;
        mods.push((ids[i], &flat[off..off + d]));
        off += d;
    }

    let mut ganancia_modal = Vec::new();
    if n_gan_modal > 0 && !gan_mod_ids.is_null() && !gan_mod_vals.is_null() {
        let gids = slice::from_raw_parts(gan_mod_ids, n_gan_modal);
        let gvals = slice::from_raw_parts(gan_mod_vals, n_gan_modal);
        for i in 0..n_gan_modal {
            ganancia_modal.push((gids[i], gvals[i]));
        }
    }

    let mut priming_clases = Vec::new();
    if n_priming > 0 && !prim_clases.is_null() && !prim_vals.is_null() {
        let pcls = slice::from_raw_parts(prim_clases, n_priming);
        let pvals = slice::from_raw_parts(prim_vals, n_priming);
        for i in 0..n_priming {
            priming_clases.push((pcls[i], pvals[i]));
        }
    }

    let senal = SenalModulatoria {
        contexto_id,
        ganancia_modal,
        ganancia_canal: Vec::new(),
        temperatura_rbf: if temperatura_rbf.is_finite() && temperatura_rbf > 0.0 {
            temperatura_rbf
        } else {
            1.0
        },
        priming_clases,
    };

    let r = motor.inferir_modulado(&mods, None, Some(&senal));
    if !out_clase.is_null() {
        *out_clase = r.clase_id.map(|c| c as i64).unwrap_or(-1);
    }
    if !out_confianza.is_null() {
        *out_confianza = r.confianza;
    }
    if !out_es_ood.is_null() {
        *out_es_ood = r.es_ood as u8;
    }
    if !out_engrama_id.is_null() {
        *out_engrama_id = r.engrama_id.unwrap_or(0);
    }
    u8::from(r.clase_id.is_some())
}

// =============================================================================
// 2. C-ABI para engrama_cortex v0.2.0 (V1 + CapaV2Dispersa + Enrutamiento + CabezaResidual)
// =============================================================================

pub struct CortexV2Handle {
    alto: usize,
    ancho: usize,
    canales: usize,
    n_filtros_v1: usize,
    usar_v2: bool,
    k_wta: usize,
    n_centroides_v2: usize,
    dilatacion_v2: usize,
    lambda_ridge: f64,
    usar_enrutamiento: bool,
    cfg_parche: ConfigParche,
    v1: Option<CapaV1>,
    v2: Option<CapaV2Dispersa>,
    spm_v1: PiramideEspacial,
    spm_v2: PiramideEspacial,
    router: Option<EnrutamientoGeometrico>,
    cabeza: Option<CabezaResidual>,
    dim_feat: usize,
}

impl CortexV2Handle {
    fn extraer_descriptores_y_consenso(
        &self,
        imgs: &[Imagen2D],
        hilos: usize,
        calcular_consenso: bool,
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let v1 = self.v1.as_ref().expect("V1 no entrenada");
        let v2_opt = self.v2.as_ref();
        let router_opt = if calcular_consenso {
            self.router.as_ref()
        } else {
            None
        };
        let cfg_p = &self.cfg_parche;
        let spm_v1 = &self.spm_v1;
        let spm_v2 = &self.spm_v2;
        let dim = self.dim_feat;
        let pool_v1 = PoolEspacial {
            ventana: 2,
            paso: 2,
            modo: ModoPooling::HibridoMaxL2,
        };

        let n = imgs.len();
        let h_eff = hilos.max(1).min(n.max(1));
        let bloque = (n + h_eff - 1) / h_eff;

        let partes: Vec<(Vec<f32>, Vec<Vec<f32>>)> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(h_eff);
            for chunk in imgs.chunks(bloque) {
                handles.push(s.spawn(move || {
                    let mut out = Vec::with_capacity(chunk.len() * dim);
                    let mut geo_out = if router_opt.is_some() {
                        Vec::with_capacity(chunk.len())
                    } else {
                        Vec::new()
                    };
                    for img in chunk {
                        let (mapa_v1, _) = v1.transformar(img, cfg_p);
                        if let Some(v2) = v2_opt {
                            let v1_pooled = if mapa_v1.alto >= 8 && mapa_v1.ancho >= 8 {
                                pool_v1.aplicar(&mapa_v1)
                            } else {
                                mapa_v1.clone()
                            };
                            let (mapa_v2_pool, _) = v2.transformar_con_pool_hibrido(&v1_pooled);
                            if let Some(router) = router_opt {
                                geo_out.push(router.evaluar(&mapa_v2_pool).puntajes_consenso);
                            }
                            let mut desc =
                                spm_v1.fusionar_multicapa_f32(&mapa_v1, spm_v2, &mapa_v2_pool, 1.0);
                            for v in &mut desc {
                                *v = v.max(0.0).sqrt();
                            }
                            out.extend_from_slice(&desc);
                        } else {
                            let mut desc = spm_v1.codificar_f32(&mapa_v1);
                            for v in &mut desc {
                                *v = v.max(0.0).sqrt();
                            }
                            out.extend_from_slice(&desc);
                        }
                    }
                    (out, geo_out)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut total = Vec::with_capacity(n * dim);
        let mut total_geo = Vec::new();
        for (p, g) in partes {
            total.extend_from_slice(&p);
            total_geo.extend(g);
        }
        (total, total_geo)
    }

    fn extraer_descriptores(&self, imgs: &[Imagen2D], hilos: usize) -> Vec<f32> {
        self.extraer_descriptores_y_consenso(imgs, hilos, false).0
    }
}

/// Crea un pipeline `EngramaCortex v0.2.0` configurable (solo V1 o jerarquía V1 + V2 dispersa + Enrutamiento).
#[no_mangle]
pub extern "C" fn engrama_cortex_crear(
    alto: usize,
    ancho: usize,
    canales: usize,
    n_filtros_v1: usize,
    usar_v2: u8,
    k_wta: usize,
    n_centroides_v2: usize,
    dilatacion_v2: usize,
    lambda_ridge: f64,
    usar_enrutamiento: u8,
) -> *mut CortexV2Handle {
    // Mantener paso: 1 en V1 siempre (aprovechando poda de fondo) para máxima resolución espacial
    let cfg_parche = ConfigParche {
        tamano_k: 6,
        paso: 1,
        tau_fondo: 0.01,
        epsilon_lcn: 1e-4,
    };
    let spm_v1 = PiramideEspacial {
        niveles: vec![2],
        modo: ModoSpm::Promedio,
        normalizar_l2: false,
    };
    let spm_v2 = PiramideEspacial {
        niveles: vec![2],
        modo: ModoSpm::Promedio,
        normalizar_l2: false,
    };
    let handle = CortexV2Handle {
        alto,
        ancho,
        canales,
        n_filtros_v1: n_filtros_v1.max(16),
        usar_v2: usar_v2 != 0,
        k_wta: k_wta.clamp(8, 64),
        n_centroides_v2: n_centroides_v2.max(16),
        dilatacion_v2: dilatacion_v2.max(1),
        lambda_ridge: if lambda_ridge.is_finite() && lambda_ridge > 0.0 {
            lambda_ridge
        } else {
            350.0
        },
        usar_enrutamiento: usar_enrutamiento != 0,
        cfg_parche,
        v1: None,
        v2: None,
        spm_v1,
        spm_v2,
        router: None,
        cabeza: None,
        dim_feat: 0,
    };
    Box::into_raw(Box::new(handle))
}

#[no_mangle]
pub unsafe extern "C" fn engrama_cortex_destruir(ptr: *mut CortexV2Handle) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

fn construir_imagenes(x: &[f32], n: usize, alto: usize, ancho: usize, canales: usize) -> Vec<Imagen2D> {
    let dim = alto * ancho * canales;
    (0..n)
        .map(|i| Imagen2D::nueva(alto, ancho, canales, x[i * dim..(i + 1) * dim].to_vec()))
        .collect()
}

/// Entrena el pipeline completo (V1+ZCA -> opcional V2 dispersa -> opcional Enrutamiento -> CabezaResidual).
/// Retorna `0` si OK, `-1` si error.
#[no_mangle]
pub unsafe extern "C" fn engrama_cortex_entrenar(
    ptr: *mut CortexV2Handle,
    x_train: *const f32,
    y_train: *const u8,
    n_train: usize,
    num_clases: usize,
    flip_aug: u8,
    hilos: usize,
    out_dim_feat: *mut usize,
) -> i32 {
    if ptr.is_null() || x_train.is_null() || y_train.is_null() || n_train == 0 {
        return -1;
    }
    let ctx = &mut *ptr;
    let dim_img = ctx.alto * ctx.ancho * ctx.canales;
    let x_slice = slice::from_raw_parts(x_train, n_train * dim_img);
    let y_slice = slice::from_raw_parts(y_train, n_train);

    let imgs_base = construir_imagenes(x_slice, n_train, ctx.alto, ctx.ancho, ctx.canales);
    let mut imgs_all = imgs_base;
    let mut y_all = y_slice.to_vec();
    if flip_aug != 0 {
        let flips: Vec<Imagen2D> = imgs_all.iter().map(|im| im.voltear_horizontal()).collect();
        imgs_all.extend(flips);
        y_all.extend_from_slice(y_slice);
    }

    let h_eff = if hilos == 0 {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
    } else {
        hilos
    };

    let t_v1 = std::time::Instant::now();
    // 1. CapaV1 + ZCA + K-Means Esférico paralelo (12 hilos) + Polaridad Dual
    let n_parches = (imgs_all.len() * 2).min(60_000).max(4_000);
    let mut muestra_v1 = muestrear_parches(&imgs_all, None, &ctx.cfg_parche, n_parches, 42);
    let zca = BlanqueadorZca::ajustar(&muestra_v1, 0.008);
    zca.transformar_muestra(&mut muestra_v1);
    let mut v1 = CapaV1::nueva(ConfigV1 {
        max_prototipos: ctx.n_filtros_v1,
        tamano_k: ctx.cfg_parche.tamano_k,
        canales: ctx.canales,
        epsilon_vis: if ctx.n_filtros_v1 >= 512 { 0.34 } else { 0.38 },
        eta: 1.0,
        lambda_homeostasis: 0.6,
        alpha_frecuencia: 0.001,
        modo: ModoActivacion::PolaridadDual { tau: 0.25 },
    });
    v1.zca = Some(zca);
    v1.entrenar_kmeans_esferico_paralelo(&muestra_v1, 6, 42, h_eff);
    drop(muestra_v1);
    let c1 = v1.canales_salida();

    // 2. Opcional: Pool Híbrido 2x2 -> CapaV2Dispersa (k-WTA + K-Means Esférico) + EnrutamientoGeometrico
    let mut dim_feat = ctx.spm_v1.dimension_salida(c1);
    if ctx.usar_v2 {
        let pool_v1 = PoolEspacial {
            ventana: 2,
            paso: 2,
            modo: ModoPooling::HibridoMaxL2,
        };
        let n_sub_v2 = imgs_all.len().min(2_000);
        let paso_sub = (imgs_all.len() / n_sub_v2).max(1);
        let sub_imgs: Vec<&Imagen2D> = imgs_all.iter().step_by(paso_sub).take(n_sub_v2).collect();
        let cfg_p = ctx.cfg_parche;
        let v1_ref = &v1;
        let mapas_v1_sub: Vec<_> = thread::scope(|s| {
            let chunk_sz = (sub_imgs.len() + h_eff - 1) / h_eff;
            let mut hs = Vec::new();
            for ch in sub_imgs.chunks(chunk_sz.max(1)) {
                hs.push(s.spawn(move || {
                    ch.iter()
                        .map(|im| {
                            let m1 = v1_ref.transformar(im, &cfg_p).0;
                            if m1.alto >= 8 && m1.ancho >= 8 {
                                pool_v1.aplicar(&m1)
                            } else {
                                m1
                            }
                        })
                        .collect::<Vec<_>>()
                }));
            }
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });

        let mut v2 = CapaV2Dispersa::nueva(
            c1,
            ConfigV2Dispersa {
                k_wta: ctx.k_wta,
                tamano_p2: 3,
                paso: 1,
                dilatacion: ctx.dilatacion_v2,
                num_centroides: ctx.n_centroides_v2,
                tau_fondo: 1e-3,
                tau_activacion: 0.05,
                iteraciones_kmeans: 6,
                polaridad_dual: true,
                usar_softhebb: false,
                ..ConfigV2Dispersa::default()
            },
        );
        let muestra_v2 = v2.muestrear_superparches(&mapas_v1_sub, 12_000);
        v2.entrenar_diccionario(&muestra_v2, h_eff);
        let c2 = v2.canales_salida();
        dim_feat += ctx.spm_v2.dimension_salida(c2);

        if ctx.usar_enrutamiento {
            let mut router = EnrutamientoGeometrico::nuevo(
                num_clases.max(2),
                c2,
                ConfigEnrutamiento {
                    sigma_max: 0.42,
                    ..ConfigEnrutamiento::default()
                },
            );
            for (k, mapa_v1) in mapas_v1_sub.iter().enumerate() {
                let idx_orig = (k * paso_sub).min(y_all.len() - 1);
                let (mapa_v2, _) = v2.transformar_con_pool_hibrido(mapa_v1);
                router.acumular_mapa(&mapa_v2, y_all[idx_orig] as usize);
            }
            router.finalizar_entrenamiento();
            ctx.router = Some(router);
        }
        ctx.v2 = Some(v2);
    } else {
        ctx.v2 = None;
        ctx.router = None;
    }

    ctx.v1 = Some(v1);
    ctx.dim_feat = dim_feat;

    // 3. Extraer descriptores SPM, liberar imgs_all para mantener RAM < 3.3 GB y entrenar CG-Ridge
    let t_ext = std::time::Instant::now();
    let feats = ctx.extraer_descriptores(&imgs_all, h_eff);
    drop(imgs_all);
    let t_ext_s = t_ext.elapsed().as_secs_f64();
    let mut cfg_res = ConfigCabezaResidual::default();
    cfg_res.lambda_ridge = ctx.lambda_ridge;
    cfg_res.num_hilos = h_eff;
    let mut cabeza = CabezaResidual::nueva(cfg_res);
    let rep = cabeza.entrenar(&feats, dim_feat, &y_all);
    if std::env::var("CORTEX_PROFILE").ok().as_deref() == Some("1") {
        eprintln!(
            "  [profile] v1+v2_dict={:.2}s | extract={:.2}s | ridge={:.2}s | residuo={:.2}s | dim={}",
            t_v1.elapsed().as_secs_f64() - t_ext_s - rep.tiempo_ridge_s - rep.tiempo_residuo_s,
            t_ext_s,
            rep.tiempo_ridge_s,
            rep.tiempo_residuo_s,
            dim_feat
        );
    }
    ctx.cabeza = Some(cabeza);

    if !out_dim_feat.is_null() {
        *out_dim_feat = dim_feat;
    }
    0
}

/// Evalúa el pipeline entrenado sobre `x_test` / `y_test` (estándar y opcionalmente Flip TTA).
#[no_mangle]
pub unsafe extern "C" fn engrama_cortex_evaluar(
    ptr: *const CortexV2Handle,
    x_test: *const f32,
    y_test: *const u8,
    n_test: usize,
    flip_tta: u8,
    hilos: usize,
    out_acc_estandar: *mut f32,
    out_acc_tta: *mut f32,
) -> i32 {
    if ptr.is_null() || x_test.is_null() || y_test.is_null() || n_test == 0 {
        return -1;
    }
    let ctx = &*ptr;
    let Some(cabeza) = ctx.cabeza.as_ref() else {
        return -1;
    };
    let h_eff = if hilos == 0 {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
    } else {
        hilos
    };
    let dim_img = ctx.alto * ctx.ancho * ctx.canales;
    let x_slice = slice::from_raw_parts(x_test, n_test * dim_img);
    let y_slice = slice::from_raw_parts(y_test, n_test);

    let imgs = construir_imagenes(x_slice, n_test, ctx.alto, ctx.ancho, ctx.canales);
    let usar_geo = ctx.router.is_some();
    let (feats, geo_orig) = ctx.extraer_descriptores_y_consenso(&imgs, h_eff, usar_geo);

    let (_scores_r, scores_res) = cabeza.puntuar_lote(&feats);
    let k_cls = cabeza.num_clases;

    // Evaluar estándar (modulando logits con EnrutamientoGeometrico si está activo)
    let mut aciertos_std = 0usize;
    let mut logits_std_final = Vec::with_capacity(scores_res.len());
    for i in 0..n_test {
        let fila: Vec<f32> = scores_res[i * k_cls..(i + 1) * k_cls]
            .iter()
            .map(|&v| v as f32)
            .collect();
        let modulados = if let Some(ref router) = ctx.router {
            let res_geo = engrama_cortex::ResultadoEnrutamiento {
                puntajes_consenso: geo_orig[i].clone(),
                dispersiones_sigma: Vec::new(),
                min_dispersion: 0.0,
                anomalia_estructural: false,
                mejor_clase_geo: 0,
            };
            router.modular_logits(&fila, &res_geo)
        } else {
            fila
        };
        let pred = modulados
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(c, _)| c)
            .unwrap_or(0);
        if pred == y_slice[i] as usize {
            aciertos_std += 1;
        }
        logits_std_final.extend_from_slice(&modulados);
    }
    let acc_std = aciertos_std as f32 / (n_test as f32);
    if !out_acc_estandar.is_null() {
        *out_acc_estandar = acc_std;
    }

    if flip_tta != 0 {
        let flips: Vec<Imagen2D> = imgs.iter().map(|im| im.voltear_horizontal()).collect();
        let (feats_flip, geo_flip) = ctx.extraer_descriptores_y_consenso(&flips, h_eff, usar_geo);
        let (_sr_f, scores_res_f) = cabeza.puntuar_lote(&feats_flip);
        let mut aciertos_tta = 0usize;
        for i in 0..n_test {
            let fila_f: Vec<f32> = scores_res_f[i * k_cls..(i + 1) * k_cls]
                .iter()
                .map(|&v| v as f32)
                .collect();
            let mod_f = if let Some(ref router) = ctx.router {
                let res_geo = engrama_cortex::ResultadoEnrutamiento {
                    puntajes_consenso: geo_flip[i].clone(),
                    dispersiones_sigma: Vec::new(),
                    min_dispersion: 0.0,
                    anomalia_estructural: false,
                    mejor_clase_geo: 0,
                };
                router.modular_logits(&fila_f, &res_geo)
            } else {
                fila_f
            };
            let base = i * k_cls;
            let pred = (0..k_cls)
                .max_by(|&a, &b| {
                    let sa = 0.5 * (logits_std_final[base + a] + mod_f[a]);
                    let sb = 0.5 * (logits_std_final[base + b] + mod_f[b]);
                    sa.total_cmp(&sb)
                })
                .unwrap_or(0);
            if pred == y_slice[i] as usize {
                aciertos_tta += 1;
            }
        }
        if !out_acc_tta.is_null() {
            *out_acc_tta = aciertos_tta as f32 / (n_test as f32);
        }
    } else if !out_acc_tta.is_null() {
        *out_acc_tta = acc_std;
    }
    0
}

/// Extrae features `SPM(V1 [+ V2])` contiguos en `out_feats` (`n_imgs * dim_feat`) para uso externo (ej. CIL).
#[no_mangle]
pub unsafe extern "C" fn engrama_cortex_extraer_features(
    ptr: *const CortexV2Handle,
    x_imgs: *const f32,
    n_imgs: usize,
    hilos: usize,
    out_feats: *mut f32,
) -> usize {
    if ptr.is_null() || x_imgs.is_null() || out_feats.is_null() || n_imgs == 0 {
        return 0;
    }
    let ctx = &*ptr;
    if ctx.v1.is_none() || ctx.dim_feat == 0 {
        return 0;
    }
    let h_eff = if hilos == 0 {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
    } else {
        hilos
    };
    let dim_img = ctx.alto * ctx.ancho * ctx.canales;
    let x_slice = slice::from_raw_parts(x_imgs, n_imgs * dim_img);
    let imgs = construir_imagenes(x_slice, n_imgs, ctx.alto, ctx.ancho, ctx.canales);
    let feats = ctx.extraer_descriptores(&imgs, h_eff);
    let out_slice = slice::from_raw_parts_mut(out_feats, feats.len());
    out_slice.copy_from_slice(&feats);
    ctx.dim_feat
}

/// Hook 5 (`v0.7.1`): Bucle cortical-hipocampal condicional de 1 salto sobre una imagen.
/// Ejecuta pasada 1 *bottom-up* (`V1 -> V2 -> SPM -> MotorMultifaceta`) y dispara una única
/// segunda pasada focalizada con `generar_priming_canales` solo si hay OOD, baja confianza
/// (`< umbral_refinamiento`) o anomalía estructural en `EnrutamientoGeometrico`.
#[no_mangle]
pub unsafe extern "C" fn engrama_cortex_inferir_bucle(
    cortex_ptr: *const CortexV2Handle,
    motor_ptr: *mut MotorMultifaceta,
    x_img: *const f32,
    umbral_refinamiento: f32,
    piso_priming: f32,
    out_clase: *mut i64,
    out_confianza: *mut f32,
    out_delta_conf: *mut f32,
    out_hubo_refinamiento: *mut u8,
    out_es_ood: *mut u8,
) -> u8 {
    if cortex_ptr.is_null() || motor_ptr.is_null() || x_img.is_null() {
        return 0;
    }
    let ctx = &*cortex_ptr;
    let motor = &mut *motor_ptr;
    let Some(ref v1) = ctx.v1 else {
        return 0;
    };
    let dim_img = ctx.alto * ctx.ancho * ctx.canales;
    let img_slice = slice::from_raw_parts(x_img, dim_img);
    let img = Imagen2D::nueva(ctx.alto, ctx.ancho, ctx.canales, img_slice.to_vec());

    let pool_v1 = PoolEspacial {
        ventana: 2,
        paso: 2,
        modo: ModoPooling::HibridoMaxL2,
    };

    // Pasada 1: bottom-up rápida
    let (mapa_v1, _) = v1.transformar(&img, &ctx.cfg_parche);
    let (desc1, mapa_v2_opt, anomalia_geo, mejor_geo) = if let Some(ref v2) = ctx.v2 {
        let v1_p = if mapa_v1.alto >= 8 && mapa_v1.ancho >= 8 {
            pool_v1.aplicar(&mapa_v1)
        } else {
            mapa_v1.clone()
        };
        let (mv2, _) = v2.transformar_con_pool_hibrido(&v1_p);
        let (anom, mgeo) = ctx
            .router
            .as_ref()
            .map(|r| {
                let g = r.evaluar(&mv2);
                (g.anomalia_estructural, Some(g.mejor_clase_geo))
            })
            .unwrap_or((false, None));
        let mut d = ctx
            .spm_v1
            .fusionar_multicapa_f32(&mapa_v1, &ctx.spm_v2, &mv2, 1.0);
        for v in &mut d {
            *v = v.max(0.0).sqrt();
        }
        (d, Some(mv2), anom, mgeo)
    } else {
        let mut d = ctx.spm_v1.codificar_f32(&mapa_v1);
        for v in &mut d {
            *v = v.max(0.0).sqrt();
        }
        (d, None, false, None)
    };

    let res1 = motor.inferir_modulado(&[(0, &desc1)], None, None);
    let conf1 = res1.confianza;
    // Si umbral_refinamiento <= 0.0 se fuerza modo 1-Pasada estricto (baseline bottom-up)
    let necesita_ref =
        umbral_refinamiento > 0.0 && (res1.es_ood || conf1 < umbral_refinamiento || anomalia_geo);

    let (res_final, hubo_ref, delta) = if !necesita_ref {
        (res1, false, 0.0f32)
    } else {
        let mut candidatas: Vec<usize> = Vec::new();
        if let Some(c) = res1.clase_id {
            candidatas.push(c as usize);
        }
        if let Some(mg) = mejor_geo {
            if !candidatas.contains(&mg) {
                candidatas.push(mg);
            }
        }
        let desc2 = if let (Some(ref router), Some(mut mv2)) = (ctx.router.as_ref(), mapa_v2_opt) {
            let g_can = router.generar_priming_canales(&candidatas, piso_priming);
            if g_can.len() == mv2.canales {
                for celda in mv2.datos.chunks_exact_mut(mv2.canales) {
                    for (v, &gc) in celda.iter_mut().zip(g_can.iter()) {
                        *v *= gc;
                    }
                }
            }
            let mut d = ctx
                .spm_v1
                .fusionar_multicapa_f32(&mapa_v1, &ctx.spm_v2, &mv2, 1.0);
            for v in &mut d {
                *v = v.max(0.0).sqrt();
            }
            d
        } else {
            desc1
        };
        let priming_clases: Vec<(u32, f32)> =
            candidatas.iter().map(|&c| (c as u32, 0.08)).collect();
        let senal = SenalModulatoria {
            contexto_id: 2,
            ganancia_modal: Vec::new(),
            ganancia_canal: Vec::new(),
            temperatura_rbf: 1.25,
            priming_clases,
        };
        let res2 = motor.inferir_modulado(&[(0, &desc2)], None, Some(&senal));
        let d_conf = res2.confianza - conf1;
        (res2, true, d_conf)
    };

    if !out_clase.is_null() {
        *out_clase = res_final.clase_id.map(|c| c as i64).unwrap_or(-1);
    }
    if !out_confianza.is_null() {
        *out_confianza = res_final.confianza;
    }
    if !out_delta_conf.is_null() {
        *out_delta_conf = delta;
    }
    if !out_hubo_refinamiento.is_null() {
        *out_hubo_refinamiento = hubo_ref as u8;
    }
    if !out_es_ood.is_null() {
        *out_es_ood = res_final.es_ood as u8;
    }
    u8::from(res_final.clase_id.is_some())
}
