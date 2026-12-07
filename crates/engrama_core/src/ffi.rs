//! Interfaz C-ABI (`cdylib`) sin dependencias externas para consumir `engrama_core` v6
//! desde Python (`ctypes` + NumPy zero-copy), C/C++ o cualquier runtime nativo.

use std::slice;

use crate::engrama::Engrama;
use crate::tipos::{
    ConfigEngrama, EstadoDecision, MetricaDistancia, ModoResonancia, Salida,
};

#[inline]
fn estado_a_u8(e: EstadoDecision) -> u8 {
    match e {
        EstadoDecision::Abstencion | EstadoDecision::SinInferencias => 0,
        EstadoDecision::ResonanciaHebbiana => 1,
        EstadoDecision::ResonanciaRbf => 2,
        EstadoDecision::VetoOntologico => 3,
        EstadoDecision::ConsensoHijos => 4,
    }
}

/// Crea un `Engrama` v6 en el heap y devuelve su puntero opaco (null si config inválida).
#[no_mangle]
pub extern "C" fn engrama_crear(
    radio: f64,
    modo_rbf: u8,
    top_k: usize,
    salida_continua: u8,
    modo_residual: u8,
    escala_ood: f64,
    homeostasis: u8,
    consolidar: u8,
    metrica_coseno: u8,
    usar_ivf: u8,
    ivf_n_probe: usize,
) -> *mut Engrama {
    let mut cfg = ConfigEngrama::default();
    cfg.radio_resonancia = radio;
    cfg.modo_resonancia = if modo_rbf != 0 {
        ModoResonancia::Rbf
    } else {
        ModoResonancia::Estricto
    };
    cfg.top_k_rbf = if top_k > 0 { Some(top_k) } else { None };
    cfg.salida_continua = salida_continua != 0;
    cfg.modo_residual = modo_residual != 0;
    cfg.escala_ood = if escala_ood.is_finite() && escala_ood > 0.0 {
        escala_ood
    } else {
        0.5
    };
    cfg.homeostasis_sinaptica = homeostasis != 0;
    cfg.consolidar_prototipos = consolidar != 0;
    cfg.incluir_facetas_en_prototipo = true;
    cfg.trazar = false;
    cfg.metrica = if metrica_coseno != 0 {
        MetricaDistancia::Coseno
    } else {
        MetricaDistancia::Euclidiana
    };
    cfg.usar_indice_ivf = usar_ivf != 0;
    cfg.ivf_n_probe = if ivf_n_probe > 0 {
        Some(ivf_n_probe)
    } else {
        None
    };

    match Engrama::nuevo("engrama_ffi", cfg) {
        Ok(eng) => Box::into_raw(Box::new(eng)),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Libera un `Engrama` creado con `engrama_crear` o `engrama_cargar`.
#[no_mangle]
pub unsafe extern "C" fn engrama_destruir(ptr: *mut Engrama) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn engrama_set_radio(ptr: *mut Engrama, radio: f64) {
    if let Some(eng) = ptr.as_mut() {
        if radio.is_finite() && radio >= 0.0 {
            eng.config.radio_resonancia = radio;
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn engrama_set_tasa_hebb(ptr: *mut Engrama, tasa: f64) {
    if let Some(eng) = ptr.as_mut() {
        if tasa.is_finite() && tasa > 0.0 {
            eng.config.tasa_hebb = tasa;
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn engrama_set_ivf_n_probe(ptr: *mut Engrama, n_probe: usize) {
    if let Some(eng) = ptr.as_mut() {
        eng.config.ivf_n_probe = if n_probe > 0 { Some(n_probe) } else { None };
    }
}

#[no_mangle]
pub unsafe extern "C" fn engrama_reconstruir_indices(ptr: *mut Engrama) {
    if let Some(eng) = ptr.as_mut() {
        eng.reconstruir_indices();
    }
}

#[no_mangle]
pub unsafe extern "C" fn engrama_total_trazos(ptr: *const Engrama) -> usize {
    ptr.as_ref().map(|e| e.total_trazos()).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn engrama_num_clusters_ivf(ptr: *const Engrama) -> usize {
    ptr.as_ref().map(|e| e.num_clusters_ivf(None)).unwrap_or(0)
}

/// Ajusta `ProyectorMahalanobis` para clasificación (`y: *const i64`, puede ser null si no supervisado).
#[no_mangle]
pub unsafe extern "C" fn engrama_ajustar_mahalanobis_cls(
    ptr: *mut Engrama,
    x: *const f64,
    y: *const i64,
    n: usize,
    dim: usize,
    lambda_cov: f64,
    piso_iso: f64,
) -> i32 {
    let Some(eng) = ptr.as_mut() else { return -1 };
    if x.is_null() || n == 0 || dim == 0 {
        return -2;
    }
    let datos = slice::from_raw_parts(x, n * dim);
    let salidas_opt: Option<Vec<Salida>> = if !y.is_null() {
        let ys = slice::from_raw_parts(y, n);
        Some(ys.iter().map(|&v| Salida::Entero(v)).collect())
    } else {
        None
    };
    match eng.ajustar_proyector_mahalanobis(
        datos,
        dim,
        salidas_opt.as_deref(),
        lambda_cov,
        piso_iso,
    ) {
        Ok(()) => 0,
        Err(_) => -3,
    }
}

/// Ajusta `ProyectorMahalanobis` para regresión (`y: *const f64`, puede ser null si no supervisado).
#[no_mangle]
pub unsafe extern "C" fn engrama_ajustar_mahalanobis_reg(
    ptr: *mut Engrama,
    x: *const f64,
    y: *const f64,
    n: usize,
    dim: usize,
    lambda_cov: f64,
    piso_iso: f64,
) -> i32 {
    let Some(eng) = ptr.as_mut() else { return -1 };
    if x.is_null() || n == 0 || dim == 0 {
        return -2;
    }
    let datos = slice::from_raw_parts(x, n * dim);
    let salidas_opt: Option<Vec<Salida>> = if !y.is_null() {
        let ys = slice::from_raw_parts(y, n);
        Some(ys.iter().map(|&v| Salida::Real(v)).collect())
    } else {
        None
    };
    match eng.ajustar_proyector_mahalanobis(
        datos,
        dim,
        salidas_opt.as_deref(),
        lambda_cov,
        piso_iso,
    ) {
        Ok(()) => 0,
        Err(_) => -3,
    }
}

/// Ajusta `ModeloBaseLineal` (Ridge) para el modo *Residual Engrama*.
#[no_mangle]
pub unsafe extern "C" fn engrama_ajustar_base_lineal(
    ptr: *mut Engrama,
    x: *const f64,
    y: *const f64,
    n: usize,
    dim: usize,
    lambda_ridge: f64,
) -> i32 {
    let Some(eng) = ptr.as_mut() else { return -1 };
    if x.is_null() || y.is_null() || n == 0 || dim == 0 {
        return -2;
    }
    let datos = slice::from_raw_parts(x, n * dim);
    let ys = slice::from_raw_parts(y, n);
    match eng.ajustar_base_lineal(datos, dim, ys, lambda_ridge) {
        Ok(()) => 0,
        Err(_) => -3,
    }
}

/// Aprende un lote completo de clasificación (`X: n × dim`, `y: n`).
#[no_mangle]
pub unsafe extern "C" fn engrama_aprender_lote_cls(
    ptr: *mut Engrama,
    x: *const f64,
    y: *const i64,
    n: usize,
    dim: usize,
) -> i32 {
    let Some(eng) = ptr.as_mut() else { return -1 };
    if x.is_null() || y.is_null() || n == 0 || dim == 0 {
        return -2;
    }
    let datos = slice::from_raw_parts(x, n * dim);
    let ys = slice::from_raw_parts(y, n);
    for i in 0..n {
        let fila = &datos[i * dim..(i + 1) * dim];
        if eng.aprender_slice(fila, ys[i], None).is_err() {
            return -3;
        }
    }
    0
}

/// Aprende un lote completo de regresión (`X: n × dim`, `y: n`).
#[no_mangle]
pub unsafe extern "C" fn engrama_aprender_lote_reg(
    ptr: *mut Engrama,
    x: *const f64,
    y: *const f64,
    n: usize,
    dim: usize,
) -> i32 {
    let Some(eng) = ptr.as_mut() else { return -1 };
    if x.is_null() || y.is_null() || n == 0 || dim == 0 {
        return -2;
    }
    let datos = slice::from_raw_parts(x, n * dim);
    let ys = slice::from_raw_parts(y, n);
    for i in 0..n {
        let fila = &datos[i * dim..(i + 1) * dim];
        if eng.aprender_slice(fila, ys[i], None).is_err() {
            return -3;
        }
    }
    0
}

/// Inferencia paralela lock-free de clasificación escribiendo directo en buffers NumPy.
#[no_mangle]
pub unsafe extern "C" fn engrama_inferir_lote_cls(
    ptr: *const Engrama,
    x: *const f64,
    n: usize,
    dim: usize,
    hilos: usize,
    out_pred: *mut i64,
    out_conf: *mut f64,
    out_estado: *mut u8,
) -> i32 {
    let Some(eng) = ptr.as_ref() else { return -1 };
    if x.is_null() || out_pred.is_null() || out_conf.is_null() || out_estado.is_null() || dim == 0 {
        return -2;
    }
    if n == 0 {
        return 0;
    }
    let datos = slice::from_raw_parts(x, n * dim);
    let preds = slice::from_raw_parts_mut(out_pred, n);
    let confs = slice::from_raw_parts_mut(out_conf, n);
    let estados = slice::from_raw_parts_mut(out_estado, n);

    let n_hilos = hilos.max(1).min(n);
    if n_hilos == 1 {
        for i in 0..n {
            let fila = &datos[i * dim..(i + 1) * dim];
            match eng.inferir_slice_resultado(fila, None) {
                Ok(res) => {
                    preds[i] = match res.salida {
                        Some(Salida::Entero(v)) => v,
                        Some(Salida::Real(v)) => v.round() as i64,
                        _ => -1,
                    };
                    confs[i] = res.confianza;
                    estados[i] = estado_a_u8(res.estado);
                }
                Err(_) => return -3,
            }
        }
        return 0;
    }

    let chunk = (n + n_hilos - 1) / n_hilos;
    let mut err_flag = false;
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_hilos);
        let mut rem_preds = preds;
        let mut rem_confs = confs;
        let mut rem_estados = estados;
        let mut offset = 0usize;

        while offset < n {
            let len = chunk.min(n - offset);
            let sub_x = &datos[offset * dim..(offset + len) * dim];
            let (p_slice, next_p) = rem_preds.split_at_mut(len);
            let (c_slice, next_c) = rem_confs.split_at_mut(len);
            let (e_slice, next_e) = rem_estados.split_at_mut(len);
            rem_preds = next_p;
            rem_confs = next_c;
            rem_estados = next_e;
            offset += len;

            handles.push(s.spawn(move || -> bool {
                for i in 0..len {
                    let fila = &sub_x[i * dim..(i + 1) * dim];
                    match eng.inferir_slice_resultado(fila, None) {
                        Ok(res) => {
                            p_slice[i] = match res.salida {
                                Some(Salida::Entero(v)) => v,
                                Some(Salida::Real(v)) => v.round() as i64,
                                _ => -1,
                            };
                            c_slice[i] = res.confianza;
                            e_slice[i] = estado_a_u8(res.estado);
                        }
                        Err(_) => return false,
                    }
                }
                true
            }));
        }
        for h in handles {
            if !h.join().unwrap_or(false) {
                err_flag = true;
            }
        }
    });

    if err_flag { -3 } else { 0 }
}

/// Inferencia paralela lock-free de regresión escribiendo directo en buffers NumPy.
#[no_mangle]
pub unsafe extern "C" fn engrama_inferir_lote_reg(
    ptr: *const Engrama,
    x: *const f64,
    n: usize,
    dim: usize,
    hilos: usize,
    out_pred: *mut f64,
    out_conf: *mut f64,
    out_estado: *mut u8,
) -> i32 {
    let Some(eng) = ptr.as_ref() else { return -1 };
    if x.is_null() || out_pred.is_null() || out_conf.is_null() || out_estado.is_null() || dim == 0 {
        return -2;
    }
    if n == 0 {
        return 0;
    }
    let datos = slice::from_raw_parts(x, n * dim);
    let preds = slice::from_raw_parts_mut(out_pred, n);
    let confs = slice::from_raw_parts_mut(out_conf, n);
    let estados = slice::from_raw_parts_mut(out_estado, n);

    let n_hilos = hilos.max(1).min(n);
    if n_hilos == 1 {
        for i in 0..n {
            let fila = &datos[i * dim..(i + 1) * dim];
            match eng.inferir_slice_resultado(fila, None) {
                Ok(res) => {
                    preds[i] = res
                        .salida
                        .and_then(|s| s.como_f64())
                        .unwrap_or(f64::NAN);
                    confs[i] = res.confianza;
                    estados[i] = estado_a_u8(res.estado);
                }
                Err(_) => return -3,
            }
        }
        return 0;
    }

    let chunk = (n + n_hilos - 1) / n_hilos;
    let mut err_flag = false;
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_hilos);
        let mut rem_preds = preds;
        let mut rem_confs = confs;
        let mut rem_estados = estados;
        let mut offset = 0usize;

        while offset < n {
            let len = chunk.min(n - offset);
            let sub_x = &datos[offset * dim..(offset + len) * dim];
            let (p_slice, next_p) = rem_preds.split_at_mut(len);
            let (c_slice, next_c) = rem_confs.split_at_mut(len);
            let (e_slice, next_e) = rem_estados.split_at_mut(len);
            rem_preds = next_p;
            rem_confs = next_c;
            rem_estados = next_e;
            offset += len;

            handles.push(s.spawn(move || -> bool {
                for i in 0..len {
                    let fila = &sub_x[i * dim..(i + 1) * dim];
                    match eng.inferir_slice_resultado(fila, None) {
                        Ok(res) => {
                            p_slice[i] = res
                                .salida
                                .and_then(|s| s.como_f64())
                                .unwrap_or(f64::NAN);
                            c_slice[i] = res.confianza;
                            e_slice[i] = estado_a_u8(res.estado);
                        }
                        Err(_) => return false,
                    }
                }
                true
            }));
        }
        for h in handles {
            if !h.join().unwrap_or(false) {
                err_flag = true;
            }
        }
    });

    if err_flag { -3 } else { 0 }
}

/// Guarda el engrama en disco en formato binario `.eng`.
#[no_mangle]
pub unsafe extern "C" fn engrama_guardar(
    ptr: *const Engrama,
    ruta_utf8: *const u8,
    ruta_len: usize,
) -> i32 {
    let Some(eng) = ptr.as_ref() else { return -1 };
    if ruta_utf8.is_null() || ruta_len == 0 {
        return -2;
    }
    let bytes = slice::from_raw_parts(ruta_utf8, ruta_len);
    let Ok(ruta) = std::str::from_utf8(bytes) else {
        return -2;
    };
    match eng.guardar_archivo(ruta) {
        Ok(()) => 0,
        Err(_) => -3,
    }
}

/// Carga un engrama desde un archivo `.eng`.
#[no_mangle]
pub unsafe extern "C" fn engrama_cargar(ruta_utf8: *const u8, ruta_len: usize) -> *mut Engrama {
    if ruta_utf8.is_null() || ruta_len == 0 {
        return std::ptr::null_mut();
    }
    let bytes = slice::from_raw_parts(ruta_utf8, ruta_len);
    let Ok(ruta) = std::str::from_utf8(bytes) else {
        return std::ptr::null_mut();
    };
    match Engrama::cargar_archivo(ruta) {
        Ok(eng) => Box::into_raw(Box::new(eng)),
        Err(_) => std::ptr::null_mut(),
    }
}

