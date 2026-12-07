//! Fase B3: Benchmark oficial AI4I 2020 Predictive Maintenance en `engrama_core` v4 (Rust `--release`).
//!
//! Evalúa sobre las 10,000 lecturas reales de sensores industriales (7,000 train / 3,000 test):
//! 1. Engrama v4 estadístico puro (1 época, RBF) vs. Engrama v4 + Invariantes Físicas (0 ejemplos).
//! 2. Detección de fallo Zero-Day (PWF oculto en train): alerta por Invariante / Abstención OOD
//!    + aprendizaje One-Shot de PWF sin olvido catastrófico.

use std::fs;
use std::path::Path;
use std::time::Instant;

use engrama_core::{ConfigEngrama, Engrama, Estimulo, Facetas, Invariante, ModoResonancia, Salida};

const DIM: usize = 6;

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

fn metricas_binarias(y_real: &[u8], y_pred: &[u8]) -> (f64, f64, f64) {
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut fn_ = 0usize;
    let mut ok = 0usize;
    for (&r, &p) in y_real.iter().zip(y_pred.iter()) {
        if r == p {
            ok += 1;
        }
        match (r, p) {
            (1, 1) => tp += 1,
            (0, 1) => fp += 1,
            (1, 0) => fn_ += 1,
            _ => {}
        }
    }
    let acc = (ok as f64) / (y_real.len() as f64);
    let rec = if tp + fn_ > 0 {
        (tp as f64) / ((tp + fn_) as f64)
    } else {
        0.0
    };
    let prec = if tp + fp > 0 {
        (tp as f64) / ((tp + fp) as f64)
    } else {
        0.0
    };
    let f1 = if prec + rec > 0.0 {
        2.0 * prec * rec / (prec + rec)
    } else {
        0.0
    };
    (acc, rec, f1)
}

fn agregar_invariantes_fisicas_ai4i(eng: &mut Engrama) {
    // Invariante física 1 (HDF — Heat Dissipation): delta_T < 8.6 K y RPM < 1380
    eng.agregar_invariante(Invariante::nueva(
        "ley_disipacion_termica_HDF",
        "Veto físico: gradiente térmico insuficiente (<8.6 K) a bajas RPM (<1380)",
        |f, _| {
            let air = f.obtener("air_k").unwrap_or(300.0);
            let proc_t = f.obtener("proc_k").unwrap_or(310.0);
            let rpm = f.obtener("rpm").unwrap_or(1500.0);
            !((proc_t - air) < 8.6 && rpm < 1380.0)
        },
    ));
    // Invariante física 2 (PWF — Power Failure): P = Torque * omega fuera de [3500, 9000] W
    eng.agregar_invariante(Invariante::nueva(
        "ley_potencia_mecanica_PWF",
        "Veto físico: potencia mecánica fuera de rango seguro [3500W, 9000W]",
        |f, _| {
            let rpm = f.obtener("rpm").unwrap_or(1500.0);
            let torque = f.obtener("torque").unwrap_or(40.0);
            let omega = rpm * 2.0 * std::f64::consts::PI / 60.0;
            let potencia = torque * omega;
            (3500.0..=9000.0).contains(&potencia)
        },
    ));
    // Invariante física 3 (OSF — Overstrain): ToolWear * Torque > umbral según tipo L/M/H
    eng.agregar_invariante(Invariante::nueva(
        "ley_sobreesfuerzo_OSF",
        "Veto físico: producto desgaste*torque excede límite estructural",
        |f, _| {
            let tipo = f.obtener("tipo").unwrap_or(0.0);
            let torque = f.obtener("torque").unwrap_or(0.0);
            let wear = f.obtener("wear").unwrap_or(0.0);
            let limite = if tipo < 0.5 {
                11_000.0
            } else if tipo < 1.5 {
                12_000.0
            } else {
                13_000.0
            };
            (wear * torque) <= limite
        },
    ));
}

fn main() {
    let data_dir = if Path::new("benchmarks/publicos/data").exists() {
        Path::new("benchmarks/publicos/data")
    } else {
        Path::new("../../benchmarks/publicos/data")
    };
    let _x_tr_raw = leer_f64_bin(&data_dir.join("ai4i_x_tr_raw.bin"));
    let x_te_raw = leer_f64_bin(&data_dir.join("ai4i_x_te_raw.bin"));
    let x_tr_std = leer_f64_bin(&data_dir.join("ai4i_x_tr_std.bin"));
    let x_te_std = leer_f64_bin(&data_dir.join("ai4i_x_te_std.bin"));
    let y_tr_bin = leer_u8_bin(&data_dir.join("ai4i_y_tr_bin.bin"));
    let y_te_bin = leer_u8_bin(&data_dir.join("ai4i_y_te_bin.bin"));
    let y_tr_modo = leer_u8_bin(&data_dir.join("ai4i_y_tr_modo.bin"));
    let y_te_modo = leer_u8_bin(&data_dir.join("ai4i_y_te_modo.bin"));

    println!("=== Fase B3 (Parte 1): Engrama v4 (Rust `--release`) en AI4I 2020 (7k tr / 3k te) ===");
    println!("| Modelo Engrama v4 | Acc | Recall Fallo | F1 Fallo | Train (ms) | Infer 3k (ms) | µs/lectura |");
    println!("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |");

    // 1) Engrama v4 puramente estadístico (1 época, sin invariantes físicas)
    let mut cfg = ConfigEngrama::default();
    cfg.radio_resonancia = 0.85;
    cfg.modo_resonancia = ModoResonancia::Rbf;
    cfg.consolidar_prototipos = true;
    cfg.incluir_facetas_en_prototipo = true;
    cfg.top_k_rbf = Some(5);
    cfg.homeostasis_sinaptica = true;
    cfg.trazar = false;

    let mut eng_stat = Engrama::nuevo("ai4i_stat", cfg.clone()).unwrap();
    let t0 = Instant::now();
    for (i, &y) in y_tr_bin.iter().enumerate() {
        let fila = &x_tr_std[i * DIM..(i + 1) * DIM];
        // Reforzar clase minoritaria (fallo=1) con tasa mayor para balancear 3.4% vs 96.6%
        eng_stat.config.tasa_hebb = if y == 1 { 4.0 } else { 1.0 };
        eng_stat.aprender_slice(fila, y as i64, None).unwrap();
    }
    let tr_stat_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let mut preds_stat = Vec::with_capacity(y_te_bin.len());
    for i in 0..y_te_bin.len() {
        let fila = &x_te_std[i * DIM..(i + 1) * DIM];
        // Abstención OOD en máquina industrial = alerta preventiva (1)
        let p = match eng_stat.inferir_slice(fila, None).unwrap() {
            Some(Salida::Entero(v)) => v as u8,
            _ => 1u8,
        };
        preds_stat.push(p);
    }
    let inf_stat_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let (acc_s, rec_s, f1_s) = metricas_binarias(&y_te_bin, &preds_stat);
    println!(
        "| {:<30} | {:5.2}% | {:6.2}% | {:6.2}% | {:8.2} | {:8.2} | {:6.2} µs |",
        format!("Engrama v4 Estadístico ({} tr)", eng_stat.total_trazos()),
        acc_s * 100.0,
        rec_s * 100.0,
        f1_s * 100.0,
        tr_stat_ms,
        inf_stat_ms,
        (inf_stat_ms * 1000.0) / (y_te_bin.len() as f64)
    );

    // 2) Engrama v4 Neuro-Simbólico (Invariantes Físicas + Memoria Hebbiana)
    let mut eng_fis = Engrama::nuevo("ai4i_invariantes", cfg.clone()).unwrap();
    agregar_invariantes_fisicas_ai4i(&mut eng_fis);
    let t2 = Instant::now();
    let mut preds_fis = Vec::with_capacity(y_te_bin.len());
    for i in 0..y_te_bin.len() {
        let raw = &x_te_raw[i * DIM..(i + 1) * DIM];
        let est_fis = Facetas::desde_pares(&[
            ("tipo", raw[0]),
            ("air_k", raw[1]),
            ("proc_k", raw[2]),
            ("rpm", raw[3]),
            ("torque", raw[4]),
            ("wear", raw[5]),
        ])
        .unwrap();
        let val_fis = eng_fis.motor_invariantes.validar(&est_fis, None);
        if !val_fis.valido {
            preds_fis.push(1u8); // Veto físico inmediato (0 ejemplos de entrenamiento!)
        } else {
            // Si pasa las leyes físicas, consultar la memoria estadística para TWF/RNF
            let fila_std = &x_te_std[i * DIM..(i + 1) * DIM];
            let p = match eng_stat.inferir_slice(fila_std, None).unwrap() {
                Some(Salida::Entero(v)) => v as u8,
                _ => 1u8,
            };
            preds_fis.push(p);
        }
    }
    let inf_fis_ms = t2.elapsed().as_secs_f64() * 1000.0;
    let (acc_f, rec_f, f1_f) = metricas_binarias(&y_te_bin, &preds_fis);
    println!(
        "| {:<30} | {:5.2}% | {:6.2}% | {:6.2}% | {:8.2} | {:8.2} | {:6.2} µs |",
        "Engrama v6 + Invariantes Fís.",
        acc_f * 100.0,
        rec_f * 100.0,
        f1_f * 100.0,
        tr_stat_ms,
        inf_fis_ms,
        (inf_fis_ms * 1000.0) / (y_te_bin.len() as f64)
    );

    // 2b) Engrama v6 + ProyectorMahalanobis (descorrelaciona air/proc y rpm/torque) + Invariantes
    let mut cfg_mah = ConfigEngrama::prototipico_rbf(1.25);
    cfg_mah.top_k_rbf = Some(7);
    let mut eng_mah = Engrama::nuevo("ai4i_mahalanobis", cfg_mah).unwrap();
    let t_mah0 = Instant::now();
    let y_tr_sal: Vec<Salida> = y_tr_bin.iter().map(|&y| Salida::Entero(y as i64)).collect();
    eng_mah
        .ajustar_proyector_mahalanobis(&x_tr_std, DIM, Some(&y_tr_sal), 0.05, 0.25)
        .unwrap();
    for (i, &y) in y_tr_bin.iter().enumerate() {
        let fila = &x_tr_std[i * DIM..(i + 1) * DIM];
        eng_mah.config.tasa_hebb = if y == 1 { 3.0 } else { 1.0 };
        eng_mah.aprender_slice(fila, y as i64, None).unwrap();
    }
    let tr_mah_ms = t_mah0.elapsed().as_secs_f64() * 1000.0;

    eng_mah.config.radio_resonancia = 2.6;
    let t_mah1 = Instant::now();
    let mut preds_mah = Vec::with_capacity(y_te_bin.len());
    let mut ood_cnt = 0usize;
    for i in 0..y_te_bin.len() {
        let raw = &x_te_raw[i * DIM..(i + 1) * DIM];
        let est_fis = Facetas::desde_pares(&[
            ("tipo", raw[0]),
            ("air_k", raw[1]),
            ("proc_k", raw[2]),
            ("rpm", raw[3]),
            ("torque", raw[4]),
            ("wear", raw[5]),
        ])
        .unwrap();
        if !eng_fis.motor_invariantes.validar(&est_fis, None).valido {
            preds_mah.push(1u8);
        } else {
            let fila_std = &x_te_std[i * DIM..(i + 1) * DIM];
            let res = eng_mah.inferir_slice_resultado(fila_std, None).unwrap();
            match res.salida {
                Some(Salida::Entero(v)) => preds_mah.push(v as u8),
                _ => {
                    ood_cnt += 1;
                    preds_mah.push(1u8);
                }
            }
        }
    }
    let inf_mah_ms = t_mah1.elapsed().as_secs_f64() * 1000.0;
    let (acc_m, rec_m, f1_m) = metricas_binarias(&y_te_bin, &preds_mah);
    println!(
        "| {:<30} | {:5.2}% | {:6.2}% | {:6.2}% | {:8.2} | {:8.2} | {:6.2} µs |",
        format!("Engrama v6 Mahalanobis+Fís ({}o)", ood_cnt),
        acc_m * 100.0,
        rec_m * 100.0,
        f1_m * 100.0,
        tr_mah_ms,
        inf_mah_ms,
        (inf_mah_ms * 1000.0) / (y_te_bin.len() as f64)
    );

    // 3) Sub-prueba Zero-Day (PWF=3 oculto en train) + One-Shot
    println!("\n=== Fase B3 (Parte 2): Fallo Zero-Day (PWF=3 oculto en train) en Engrama v4 ===");
    let mut eng_zd = Engrama::nuevo("ai4i_zeroday", cfg).unwrap();
    for (i, &modo) in y_tr_modo.iter().enumerate() {
        if modo == 3 {
            continue; // Ocultar completamente PWF
        }
        let fila = &x_tr_std[i * DIM..(i + 1) * DIM];
        let y = y_tr_bin[i];
        eng_zd.config.tasa_hebb = if y == 1 { 4.0 } else { 1.0 };
        eng_zd.aprender_slice(fila, y as i64, None).unwrap();
    }

    let mut det_ood_o_fallo = 0usize;
    let mut det_invariante = 0usize;
    let mut tot_pwf = 0usize;
    for (i, &modo) in y_te_modo.iter().enumerate() {
        if modo != 3 {
            continue;
        }
        tot_pwf += 1;
        let raw = &x_te_raw[i * DIM..(i + 1) * DIM];
        let f_raw = Facetas::desde_pares(&[
            ("tipo", raw[0]),
            ("air_k", raw[1]),
            ("proc_k", raw[2]),
            ("rpm", raw[3]),
            ("torque", raw[4]),
            ("wear", raw[5]),
        ])
        .unwrap();
        if !eng_fis.motor_invariantes.validar(&f_raw, None).valido {
            det_invariante += 1;
        }
        let fila_std = &x_te_std[i * DIM..(i + 1) * DIM];
        match eng_zd.inferir_slice(fila_std, None).unwrap() {
            None | Some(Salida::Entero(1)) => det_ood_o_fallo += 1,
            _ => {}
        }
    }
    println!(
        "  - Engrama v4 (sin PWF, solo OOD/memoria): detecta {:5.1}% de PWF Zero-Day ({}/{})",
        (det_ood_o_fallo as f64 / tot_pwf as f64) * 100.0,
        det_ood_o_fallo,
        tot_pwf
    );
    println!(
        "  - Engrama v4 + Invariante Física (0 ejemplos PWF): detecta {:5.1}% de PWF Zero-Day ({}/{})",
        (det_invariante as f64 / tot_pwf as f64) * 100.0,
        det_invariante,
        tot_pwf
    );
    let _ = Estimulo::Vacio;
}

