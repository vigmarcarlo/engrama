//! `Engrama Cortex` Full Benchmark en CIFAR-10 RGB Completo (50,000 train / 10,000 test).
//!
//! Combina:
//! - V1 (128 filtros RGB + ZCA) -> Pool -> V2 (96 constelaciones) -> Pool -> SPM (1120D)
//! - Modulación Top-Down por η² + reemplazo de prototipos de fondo por hard-examples
//! - Aumento por espejo horizontal en entrenamiento (100,000 vistas para la cabeza)
//! - `ProyectorMahalanobis` de `engrama_core` v6 (regularizado, `lambda_cov = 0.35`)
//! - 8 épocas GLVQ **paralelizadas por mini-lotes** en CPU (0 GPU, 0 backprop global)
//! - Evaluación estándar y con TTA (espejo horizontal)

use std::fs;
use std::path::Path;
use std::thread;

use engrama_cortex::{
    ConfigCabezaCortex, ConfigCortex, ConfigParche, ConfigV1, ConfigV2, EngramaCortex, Imagen2D,
    ModoActivacion, ModoPooling, ModoSpm, PiramideEspacial, PoolEspacial,
};

const ALTO: usize = 32;
const ANCHO: usize = 32;
const CANALES: usize = 3;
const DIM_IMG: usize = ALTO * ANCHO * CANALES;

fn leer_f32_bin(ruta: &Path) -> Vec<f32> {
    let bytes = fs::read(ruta).expect("no se pudo leer binario f32 de CIFAR-10");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn leer_u8_bin(ruta: &Path) -> Vec<u8> {
    fs::read(ruta).expect("no se pudo leer binario u8 de CIFAR-10")
}

fn pico_ram_mb() -> f64 {
    if let Ok(txt) = fs::read_to_string("/proc/self/status") {
        for linea in txt.lines() {
            if let Some(resto) = linea.strip_prefix("VmHWM:") {
                if let Some(kb_str) = resto.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<f64>() {
                        return kb / 1024.0;
                    }
                }
            }
        }
    }
    0.0
}

fn convertir_imagenes_rgb(datos: &[f32], limite: usize) -> Vec<Imagen2D> {
    let n = (datos.len() / DIM_IMG).min(limite);
    (0..n)
        .map(|i| {
            Imagen2D::nueva(
                ALTO,
                ANCHO,
                CANALES,
                datos[i * DIM_IMG..(i + 1) * DIM_IMG].to_vec(),
            )
        })
        .collect()
}

fn main() {
    let data_dir = if Path::new("benchmarks/publicos/data").exists() {
        Path::new("benchmarks/publicos/data")
    } else {
        Path::new("../../benchmarks/publicos/data")
    };
    let x_tr_raw = leer_f32_bin(&data_dir.join("cifar10_x_tr_32.bin"));
    let y_tr_all = leer_u8_bin(&data_dir.join("cifar10_y_tr.bin"));
    let x_te_raw = leer_f32_bin(&data_dir.join("cifar10_x_te_32.bin"));
    let y_te_all = leer_u8_bin(&data_dir.join("cifar10_y_te.bin"));

    let imgs_tr_base = convertir_imagenes_rgb(&x_tr_raw, 50_000);
    let imgs_te = convertir_imagenes_rgb(&x_te_raw, 10_000);
    let y_te = &y_te_all[..imgs_te.len()];

    // Aumento gratuito por espejo horizontal: 50,000 -> 100,000 vistas de entrenamiento
    let mut imgs_tr = Vec::with_capacity(imgs_tr_base.len() * 2);
    let mut y_tr = Vec::with_capacity(imgs_tr_base.len() * 2);
    for (img, &lbl) in imgs_tr_base.iter().zip(y_tr_all.iter()) {
        imgs_tr.push(img.clone());
        y_tr.push(lbl);
        imgs_tr.push(img.voltear_horizontal());
        y_tr.push(lbl);
    }
    drop(imgs_tr_base);
    drop(x_tr_raw);
    drop(x_te_raw);

    let hilos = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    println!("=================================================================================================");
    println!(
        "  Engrama Cortex FULL — CIFAR-10 RGB Completo (50k×2=100k vistas, 10k test, {} hilos CPU, 0 GPU)",
        hilos
    );
    println!("=================================================================================================\n");

    let cfg = ConfigCortex {
        parche: ConfigParche {
            tamano_k: 5,
            paso: 1,
            tau_fondo: 0.02,
            epsilon_lcn: 1e-4,
        },
        v1: ConfigV1 {
            max_prototipos: 128,
            tamano_k: 5,
            canales: 3,
            epsilon_vis: 0.35,
            eta: 1.0,
            lambda_homeostasis: 0.5,
            alpha_frecuencia: 0.002,
            modo: ModoActivacion::SoftThreshold { tau: 0.15 },
        },
        pool_v1: PoolEspacial {
            ventana: 2,
            paso: 2,
            modo: ModoPooling::Max,
        },
        v2: ConfigV2 {
            max_prototipos: 96,
            tamano_k: 3,
            paso: 1,
            canales_entrada: 128,
            tau_energia: 0.04,
            gamma_firma: 0.20,
            epsilon_vis: 0.35,
            eta: 1.0,
            lambda_homeostasis: 0.5,
            alpha_frecuencia: 0.002,
            modo: ModoActivacion::SoftThreshold { tau: 0.15 },
        },
        pool_v2: PoolEspacial {
            ventana: 2,
            paso: 2,
            modo: ModoPooling::Max,
        },
        spm_v1: PiramideEspacial {
            niveles: vec![1, 2],
            modo: ModoSpm::Promedio,
            normalizar_l2: true,
        },
        spm_v2: PiramideEspacial {
            niveles: vec![1, 2],
            modo: ModoSpm::Promedio,
            normalizar_l2: true,
        },
        incluir_skip_v1: true,
        usar_zca_v1: true,
        eps_zca: 0.005,
        muestra_v1: 150_000,
        muestra_v2: 100_000,
        rondas_top_down: 1,
        fraccion_reemplazo_v1: 0.20,
        piso_utilidad: 0.25,
        cabeza: ConfigCabezaCortex {
            usar_mahalanobis: true,
            lambda_cov: 0.35,
            piso_isotropico: 0.12,
            prototipos_por_clase: 64,
            epocas_glvq: 8,
            lr_inicial: 0.12,
            lr_final: 0.01,
            temperatura_glvq: 4.0,
            tam_minilote_glvq: 512,
            top_k_inferencia: 11,
            semilla: 42,
            num_hilos: hilos,
        },
        semilla: 42,
        num_hilos: hilos,
    };

    let mut cortex = EngramaCortex::nuevo(cfg);
    let rep = cortex.entrenar(&imgs_tr, &y_tr);
    let (acc_norm, acc_tta, inf_ms) = cortex.evaluar_con_tta(&imgs_te, y_te);

    println!("Progresión de épocas GLVQ (ronda final, paralelas en {} hilos):", hilos);
    for r in &rep.epocas {
        println!(
            "  Época {:2}: train_acc = {:5.2}% | tiempo = {:5.2}s | errores = {}",
            r.epoca,
            r.acc_train * 100.0,
            r.tiempo_s,
            r.num_errores
        );
    }

    println!("\n=================================================================================================");
    println!("  RESULTADO FINAL CIFAR-10 (10,000 imágenes de test, 0 GPU, 0 backprop global)");
    println!("=================================================================================================");
    println!("  -> Test Accuracy (estándar):       {:6.2}%", acc_norm * 100.0);
    println!("  -> Test Accuracy (con flip TTA):   {:6.2}%", acc_tta * 100.0);
    println!(
        "  -> Tiempo total entrenamiento:     {:6.1}s (visual={:.1}s | Mahalanobis={:.1}s | épocas={:.1}s)",
        rep.tiempo_total_s, rep.tiempo_visual_s, rep.tiempo_mahalanobis_s, rep.tiempo_epocas_s
    );
    println!(
        "  -> Inferencia 10,000 fotos (CPU):  {:6.1}ms ({:.2} ms/foto)",
        inf_ms,
        inf_ms / 10_000.0
    );
    println!(
        "  -> Prototipos cabeza: {} ({}D) | Reemplazos Top-Down V1: {} | Pico RAM: {:.1} MB (0 VRAM)",
        rep.num_prototipos_cabeza,
        rep.dim_descriptor,
        rep.prototipos_v1_reemplazados,
        pico_ram_mb()
    );
}

