//! Interfaz C-ABI *zero-copy* (`cdylib`) para `engrama_core v0.7.0` y `engrama_cortex v0.2.0`.
//!
//! Todos los vectores numéricos se reciben como punteros `*const f32` directamente desde
//! arreglos contiguos de NumPy (`np.ascontiguousarray(..., dtype=np.float32)`) sin copias ni JSON.

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::slice;
use std::thread;

use engrama_core::{ConfigMultifaceta, MotorMultifaceta};
use engrama_cortex::parche::muestrear_parches;
use engrama_cortex::{
    BlanqueadorZca, CabezaResidual, CapaV1, CapaV2Dispersa, ConfigCabezaResidual,
    ConfigEnrutamiento, ConfigParche, ConfigV1, ConfigV2Dispersa, EnrutamientoGeometrico,
    Imagen2D, ModoActivacion, ModoSpm, PiramideEspacial,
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

    let mut mods: Vec<(u8, &[f32])> = Vec::with_capacity(n_mods);
    for i in 0..n_muestras {
        let base = i * stride;
        mods.clear();
        let mut off = base;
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
    fn extraer_descriptores(
        &self,
        imgs: &[Imagen2D],
        hilos: usize,
    ) -> Vec<f32> {
        let v1 = self.v1.as_ref().expect("V1 no entrenada");
        let v2_opt = self.v2.as_ref();
        let cfg_p = &self.cfg_parche;
        let spm_v1 = &self.spm_v1;
        let spm_v2 = &self.spm_v2;
        let dim = self.dim_feat;

        let n = imgs.len();
        let h_eff = hilos.max(1).min(n.max(1));
        let bloque = (n + h_eff - 1) / h_eff;

        let partes: Vec<Vec<f32>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(h_eff);
            for chunk in imgs.chunks(bloque) {
                handles.push(s.spawn(move || {
                    let mut out = Vec::with_capacity(chunk.len() * dim);
                    for img in chunk {
                        let (mapa_v1, _) = v1.transformar(img, cfg_p);
                        if let Some(v2) = v2_opt {
                            let (mapa_v2_pool, _) = v2.transformar_con_pool_hibrido(&mapa_v1);
                            let desc =
                                spm_v1.fusionar_multicapa_f32(&mapa_v1, spm_v2, &mapa_v2_pool, 0.85);
                            out.extend_from_slice(&desc);
                        } else {
                            let desc = spm_v1.codificar_f32(&mapa_v1);
                            out.extend_from_slice(&desc);
                        }
                    }
                    out
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut total = Vec::with_capacity(n * dim);
        for p in partes {
            total.extend_from_slice(&p);
        }
        total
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
    let cfg_parche = ConfigParche {
        tamano_k: 6,
        paso: if usar_v2 != 0 { 2 } else { 1 },
        tau_fondo: 0.01,
        epsilon_lcn: 1e-4,
    };
    let spm_v1 = PiramideEspacial {
        niveles: vec![2],
        modo: ModoSpm::Promedio,
        normalizar_l2: true,
    };
    let spm_v2 = PiramideEspacial {
        niveles: vec![1, 2],
        modo: ModoSpm::Promedio,
        normalizar_l2: true,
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

    // 1. CapaV1 + ZCA + Polaridad Dual
    let n_parches = (imgs_all.len() * 6).min(150_000).max(4_000);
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
    v1.entrenar_diccionario(&muestra_v1, 1);
    drop(muestra_v1);
    let c1 = v1.canales_salida();

    // 2. Opcional: CapaV2Dispersa (k-WTA + K-Means Esférico) + EnrutamientoGeometrico
    let mut dim_feat = ctx.spm_v1.dimension_salida(c1);
    if ctx.usar_v2 {
        // Subconjunto representativo de mapas V1 para aprender diccionario V2 rápido en CPU
        let n_sub_v2 = imgs_all.len().min(2_500);
        let paso_sub = (imgs_all.len() / n_sub_v2).max(1);
        let sub_imgs: Vec<&Imagen2D> = imgs_all.iter().step_by(paso_sub).take(n_sub_v2).collect();
        let cfg_p = ctx.cfg_parche;
        let v1_ref = &v1;
        let mapas_v1_sub: Vec<_> = thread::scope(|s| {
            let chunk_sz = (sub_imgs.len() + h_eff - 1) / h_eff;
            let mut hs = Vec::new();
            for ch in sub_imgs.chunks(chunk_sz.max(1)) {
                hs.push(s.spawn(move || {
                    ch.iter().map(|im| v1_ref.transformar(im, &cfg_p).0).collect::<Vec<_>>()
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
                ConfigEnrutamiento::default(),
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

    // 3. Extraer descriptores SPM y entrenar CabezaResidual
    let feats = ctx.extraer_descriptores(&imgs_all, h_eff);
    let mut cfg_res = ConfigCabezaResidual::default();
    cfg_res.lambda_ridge = ctx.lambda_ridge;
    cfg_res.num_hilos = h_eff;
    let mut cabeza = CabezaResidual::nueva(cfg_res);
    cabeza.entrenar(&feats, dim_feat, &y_all);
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
    let feats = ctx.extraer_descriptores(&imgs, h_eff);
    let (_acc_r, acc_res, _) = cabeza.evaluar(&feats, y_slice);
    if !out_acc_estandar.is_null() {
        *out_acc_estandar = acc_res as f32;
    }

    if flip_tta != 0 {
        let flips: Vec<Imagen2D> = imgs.iter().map(|im| im.voltear_horizontal()).collect();
        let feats_flip = ctx.extraer_descriptores(&flips, h_eff);
        let (_tta_r, tta_res) = cabeza.evaluar_tta(&feats, &feats_flip, y_slice);
        if !out_acc_tta.is_null() {
            *out_acc_tta = tta_res as f32;
        }
    } else if !out_acc_tta.is_null() {
        *out_acc_tta = acc_res as f32;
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
