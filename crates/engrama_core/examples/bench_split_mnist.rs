//! Fase B2: Benchmark oficial Split-MNIST en `engrama_core` v4 (Rust `--release`).
//!
//! Protocolo: 5 tareas secuenciales sin replay ({0,1} -> {2,3} -> {4,5} -> {6,7} -> {8,9})
//! sobre el split oficial de MNIST (60,000 train / 10,000 test, 14×14 = 196D).

use std::fs;
use std::path::Path;
use std::time::Instant;

use engrama_core::{ConfigEngrama, Engrama, Salida};

const DIM: usize = 196;
const TAREAS: [(u8, u8); 5] = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)];

fn leer_f64_bin(ruta: &Path) -> Vec<f64> {
    let bytes = fs::read(ruta).expect("no se pudo leer archivo binario f64");
    assert!(bytes.len() % 8 == 0);
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn leer_u8_bin(ruta: &Path) -> Vec<u8> {
    fs::read(ruta).expect("no se pudo leer archivo binario u8")
}

fn evaluar_split_test(
    eng: &Engrama,
    x_te: &[f64],
    y_te: &[u8],
) -> (f64, f64, f64) {
    let t_inf = Instant::now();
    let preds_par = eng.inferir_lote_paralelo(x_te, DIM, None, 12).unwrap();
    let infer_ms = t_inf.elapsed().as_secs_f64() * 1000.0;
    let mut ok_all = 0usize;
    let mut abst = 0usize;
    for (p_opt, &lbl) in preds_par.iter().zip(y_te.iter()) {
        match p_opt {
            Some(Salida::Entero(p)) if *p == lbl as i64 => ok_all += 1,
            None => abst += 1,
            _ => {}
        }
    }
    let acc_final = (ok_all as f64) / (y_te.len() as f64);
    let abst_pct = (abst as f64) / (y_te.len() as f64);
    (acc_final, abst_pct, infer_ms)
}

fn ejecutar_split_mnist(
    nombre: &str,
    radio_train: f64,
    radio_infer: f64,
    consolidar: bool,
    x_tr: &[f64],
    y_tr: &[u8],
    x_te: &[f64],
    y_te: &[u8],
) {
    let mut cfg = ConfigEngrama::prototipico_rbf(radio_train);
    cfg.consolidar_prototipos = consolidar;
    cfg.usar_indice_ivf = false; // Entrenamiento exacto determinista

    let mut eng = Engrama::nuevo("split_mnist_v6", cfg).unwrap();
    let mut matriz_r = [[0.0f64; 5]; 5];

    let t0 = Instant::now();
    for (t_idx, &(c0, c1)) in TAREAS.iter().enumerate() {
        eng.config.radio_resonancia = radio_train;
        for (i, &lbl) in y_tr.iter().enumerate() {
            if lbl == c0 || lbl == c1 {
                let fila = &x_tr[i * DIM..(i + 1) * DIM];
                eng.aprender_slice(fila, lbl as i64, None).unwrap();
            }
        }

        // Evaluar sobre todas las tareas vistas j <= t_idx usando inferencia paralela
        eng.config.radio_resonancia = radio_infer;
        let preds_all = eng.inferir_lote_paralelo(x_te, DIM, None, 12).unwrap();
        for j in 0..=t_idx {
            let (cj0, cj1) = TAREAS[j];
            let mut ok = 0usize;
            let mut tot = 0usize;
            for (p_opt, &lbl) in preds_all.iter().zip(y_te.iter()) {
                if lbl == cj0 || lbl == cj1 {
                    if *p_opt == Some(Salida::Entero(lbl as i64)) {
                        ok += 1;
                    }
                    tot += 1;
                }
            }
            matriz_r[t_idx][j] = (ok as f64) / (tot as f64);
        }
    }
    let train_s = t0.elapsed().as_secs_f64();

    // Average Forgetting F_5
    let mut sum_olv = 0.0f64;
    for j in 0..4 {
        let mut max_j = 0.0f64;
        for t in j..5 {
            if matriz_r[t][j] > max_j {
                max_j = matriz_r[t][j];
            }
        }
        sum_olv += (max_j - matriz_r[4][j]).max(0.0);
    }
    let avg_forgetting = sum_olv / 4.0;

    eng.config.radio_resonancia = radio_infer;

    // 1) Exacto SIMD + fast-path (sin IVF)
    eng.config.usar_indice_ivf = false;
    let (acc_lin, abst_lin, ms_lin) = evaluar_split_test(&eng, x_te, y_te);
    println!(
        "| {:<36} | {:5.2}% | {:5.2}% | {:6.2} s | {:7.2} ms | {:>5} trazos (abst {:.1}%) |",
        format!("{nombre} [SIMD exacto]"),
        acc_lin * 100.0,
        avg_forgetting * 100.0,
        train_s,
        ms_lin,
        eng.total_trazos(),
        abst_lin * 100.0
    );

    // 2) IVF reconstruido con n_probe=12 y n_probe=8
    eng.config.usar_indice_ivf = true;
    eng.reconstruir_indices();
    let n_cl = eng.num_clusters_ivf(None);

    for &np in &[12usize, 8usize] {
        eng.config.ivf_n_probe = Some(np);
        let (acc_ivf, abst_ivf, ms_ivf) = evaluar_split_test(&eng, x_te, y_te);
        println!(
            "| {:<36} | {:5.2}% | {:5.2}% | {:6.2} s | {:7.2} ms | {:>5} tr · {n_cl} cl (abst {:.1}%) |",
            format!("{nombre} [IVF p={np}]"),
            acc_ivf * 100.0,
            avg_forgetting * 100.0,
            train_s,
            ms_ivf,
            eng.total_trazos(),
            abst_ivf * 100.0
        );
    }
}

fn main() {
    let data_dir = if Path::new("benchmarks/publicos/data").exists() {
        Path::new("benchmarks/publicos/data")
    } else {
        Path::new("../../benchmarks/publicos/data")
    };
    let x_tr = leer_f64_bin(&data_dir.join("mnist_x_tr_14.bin"));
    let y_tr = leer_u8_bin(&data_dir.join("mnist_y_tr.bin"));
    let x_te = leer_f64_bin(&data_dir.join("mnist_x_te_14.bin"));
    let y_te = leer_u8_bin(&data_dir.join("mnist_y_te.bin"));

    println!("=== Engrama v6 (Rust `--release`) en Split-MNIST (0 Replay, 60k/10k, 12 hilos) ===");
    println!("| Configuración Engrama v6             | Acc Final (A₅) | Olvido (F₅) | Train+Eval (s) | Infer 10k (ms) | Memoria |");
    println!("| :--- | :---: | :---: | :---: | :---: | :---: |");

    ejecutar_split_mnist(
        "v6 Compacto (ε=3.2)",
        3.2,
        6.0,
        true,
        &x_tr,
        &y_tr,
        &x_te,
        &y_te,
    );
    ejecutar_split_mnist(
        "v6 Fino (ε=2.4)",
        2.4,
        5.0,
        true,
        &x_tr,
        &y_tr,
        &x_te,
        &y_te,
    );
}

