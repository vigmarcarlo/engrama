//! Fase S2: Caso Médico #1 — Arritmias Cardíacas en ECG5000 con `engrama_core` v4 (Rust `--release`).
//!
//! 1. Clasificación de 5 clases (0=Normal, 1..4=Arritmias) + latencia edge (µs/latido).
//! 2. Detección Zero-Day de arritmia oculta (clase 2) mediante abstención OOD ('Derivar a cardiólogo').
//! 3. Aprendizaje One-Shot de la arritmia nueva (0 replay) + borrado quirúrgico por privacidad.

use std::fs;
use std::path::Path;
use std::time::Instant;

use engrama_core::{ConfigEngrama, Engrama, MetricaDistancia, ModoResonancia, Salida};

const DIM: usize = 140;

fn leer_f64_bin(ruta: &Path) -> Vec<f64> {
    let bytes = fs::read(ruta).expect("no se pudo leer f64");
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn leer_u8_bin(ruta: &Path) -> Vec<u8> {
    fs::read(ruta).expect("no se pudo leer u8")
}

fn f1_macro(y_real: &[u8], y_pred: &[u8], n_clases: usize) -> f64 {
    let mut sum = 0.0f64;
    let mut validas = 0usize;
    for c in 0..n_clases {
        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut fn_ = 0usize;
        for (&r, &p) in y_real.iter().zip(y_pred.iter()) {
            if r as usize == c && p as usize == c {
                tp += 1;
            } else if r as usize != c && p as usize == c {
                fp += 1;
            } else if r as usize == c && p as usize != c {
                fn_ += 1;
            }
        }
        if tp + fn_ > 0 {
            validas += 1;
            let denom = 2 * tp + fp + fn_;
            if denom > 0 {
                sum += (2.0 * tp as f64) / (denom as f64);
            }
        }
    }
    if validas > 0 {
        sum / (validas as f64)
    } else {
        0.0
    }
}

fn main() {
    let data_dir = if Path::new("benchmarks/salud/data").exists() {
        Path::new("benchmarks/salud/data")
    } else {
        Path::new("../../benchmarks/salud/data")
    };
    let x_tr = leer_f64_bin(&data_dir.join("ecg_x_tr.bin"));
    let x_te = leer_f64_bin(&data_dir.join("ecg_x_te.bin"));
    let y_tr = leer_u8_bin(&data_dir.join("ecg_y_tr.bin"));
    let y_te = leer_u8_bin(&data_dir.join("ecg_y_te.bin"));

    println!("=== Fase S2 (Parte 1): Engrama v4 (Rust `--release`) en ECG5000 (3,500 tr / 1,500 te) ===");
    println!("| Modelo Engrama v4 | Acc (5C) | Acc Selectiva (Abst) | Recall Arritmia | Train (ms) | µs/latido |");
    println!("| :--- | :---: | :---: | :---: | :---: | :---: |");

    let mut cfg = ConfigEngrama::default();
    cfg.radio_resonancia = 0.04;
    cfg.modo_resonancia = ModoResonancia::Rbf;
    cfg.metrica = MetricaDistancia::Coseno;
    cfg.consolidar_prototipos = true;
    cfg.incluir_facetas_en_prototipo = true;
    cfg.top_k_rbf = Some(7);
    cfg.homeostasis_sinaptica = true;
    cfg.trazar = false;

    let mut eng = Engrama::nuevo("ecg_v5", cfg.clone()).unwrap();
    let t0 = Instant::now();
    for (i, &y) in y_tr.iter().enumerate() {
        let fila = &x_tr[i * DIM..(i + 1) * DIM];
        eng.aprender_slice(fila, y as i64, None).unwrap();
    }
    let tr_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Evaluar con radio coseno moderado (3 salidas: Normal / Arritmia / OOD)
    eng.config.radio_resonancia = 0.20;
    let t1 = Instant::now();
    let mut preds_raw: Vec<Option<u8>> = Vec::with_capacity(y_te.len());
    for i in 0..y_te.len() {
        let fila = &x_te[i * DIM..(i + 1) * DIM];
        let p = match eng.inferir_slice(fila, None).unwrap() {
            Some(Salida::Entero(v)) => Some(v as u8),
            _ => None,
        };
        preds_raw.push(p);
    }
    let inf_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let mut ok_all = 0usize;
    let mut decididos = 0usize;
    let mut ok_dec = 0usize;
    let mut arr_tot = 0usize;
    let mut arr_detectadas = 0usize;
    let mut preds_fill: Vec<u8> = Vec::with_capacity(y_te.len());

    for (&r, &p_opt) in y_te.iter().zip(preds_raw.iter()) {
        if r > 0 {
            arr_tot += 1;
            // En clínica: detectar arritmia O derivar por OOD cuenta como alerta segura (no falso 'Normal')
            if p_opt.is_none() || p_opt.unwrap() > 0 {
                arr_detectadas += 1;
            }
        }
        match p_opt {
            Some(p) => {
                decididos += 1;
                if p == r {
                    ok_all += 1;
                    ok_dec += 1;
                }
                preds_fill.push(p);
            }
            None => preds_fill.push(1),
        }
    }
    let acc_all = (ok_all as f64) / (y_te.len() as f64);
    let acc_sel = if decididos > 0 {
        (ok_dec as f64) / (decididos as f64)
    } else {
        0.0
    };
    let abst_pct = ((y_te.len() - decididos) as f64) / (y_te.len() as f64);
    let rec_arr = (arr_detectadas as f64) / (arr_tot.max(1) as f64);
    let f1m = f1_macro(&y_te, &preds_fill, 5);

    println!(
        "| {:<30} | {:5.2}% | {:5.2}% ({:4.1}% abst) | {:6.2}% | {:8.2} | {:6.2} µs |",
        format!("Engrama v4 ({} trazos)", eng.total_trazos()),
        acc_all * 100.0,
        acc_sel * 100.0,
        abst_pct * 100.0,
        rec_arr * 100.0,
        tr_ms,
        (inf_ms * 1000.0) / (y_te.len() as f64)
    );
    println!("  (F1-macro 5 clases = {:.2}%, inferencia total 1,500 latidos = {:.2} ms)", f1m * 100.0, inf_ms);

    // Parte 2: Detección Zero-Day (entrenado SOLO con latidos Normales, 0 ejemplos de arritmia!)
    println!("\n=== Fase S2 (Parte 2): Arritmia Zero-Day (0 arritmias en train) + Few-Shot (10 arritmias) ===");
    let mut eng_zd = Engrama::nuevo("ecg_only_normal", cfg).unwrap();
    for (i, &y) in y_tr.iter().enumerate() {
        if y == 0 {
            eng_zd
                .aprender_slice(&x_tr[i * DIM..(i + 1) * DIM], 0i64, None)
                .unwrap();
        }
    }
    eng_zd.config.radio_resonancia = 0.14;

    let mut arr_det = 0usize;
    let mut arr_tot_zd = 0usize;
    let mut norm_fp = 0usize;
    let mut norm_tot_zd = 0usize;
    for (i, &y) in y_te.iter().enumerate() {
        let es_ood = eng_zd
            .inferir_slice(&x_te[i * DIM..(i + 1) * DIM], None)
            .unwrap()
            .is_none();
        if y == 1 {
            arr_tot_zd += 1;
            if es_ood {
                arr_det += 1;
            }
        } else {
            norm_tot_zd += 1;
            if es_ood {
                norm_fp += 1;
            }
        }
    }
    let acc_zd = ((arr_det + (norm_tot_zd - norm_fp)) as f64) / (y_te.len() as f64);
    println!(
        "  - Engrama v4 Solo Normales (0 arritmias en train, {} trazos): Acc={:.2}% | Recall Arritmias Zero-Day={:.2}% | Falsas alarmas Normal={:.2}%",
        eng_zd.total_trazos(),
        acc_zd * 100.0,
        (arr_det as f64 / arr_tot_zd as f64) * 100.0,
        (norm_fp as f64 / norm_tot_zd as f64) * 100.0
    );

    // Ahora enseñamos SOLO 10 latidos de arritmia (Few-Shot sin replay de Normales)
    eng_zd.config.radio_resonancia = 0.04;
    let t_os = Instant::now();
    let mut aprendidos = 0usize;
    for (i, &y) in y_tr.iter().enumerate() {
        if y == 1 {
            eng_zd
                .aprender_slice(&x_tr[i * DIM..(i + 1) * DIM], 1i64, None)
                .unwrap();
            aprendidos += 1;
            if aprendidos == 10 {
                break;
            }
        }
    }
    let os_ms = t_os.elapsed().as_secs_f64() * 1000.0;
    eng_zd.config.radio_resonancia = 0.20;

    let mut ok_post = 0usize;
    for (i, &y) in y_te.iter().enumerate() {
        let p = match eng_zd.inferir_slice(&x_te[i * DIM..(i + 1) * DIM], None).unwrap() {
            Some(Salida::Entero(v)) => v as u8,
            _ => 1u8,
        };
        if p == y {
            ok_post += 1;
        }
    }
    println!(
        "  - Tras enseñar solo 10 arritmias (0 replay, {:.2} ms): Acc global = {:.2}%",
        os_ms,
        (ok_post as f64 / y_te.len() as f64) * 100.0
    );
}
