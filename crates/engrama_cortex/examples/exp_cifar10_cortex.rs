//! Experimento Progresivo de `Engrama Cortex` en CIFAR-10 RGB (32×32×3).
//!
//! Mide exactamente cuánto aporta cada palanca sobre el baseline de 1 pasada ciega:
//!   Nivel 0: V1+V2, 1 pasada, sin Mahalanobis ni épocas (baseline ~42%)
//!   Nivel 1: + ProyectorMahalanobis (engrama_core v6), 1 pasada
//!   Nivel 2: + Refinamiento multi-época GLVQ (atracción/repulsión de fronteras)
//!   Nivel 3: + Modulación Top-Down (η² + reemplazo de prototipos de fondo por hard-examples)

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

fn cfg_nivel(
    hilos: usize,
    usar_zca: bool,
    usar_mahalanobis: bool,
    epocas_glvq: usize,
    rondas_top_down: usize,
) -> ConfigCortex {
    ConfigCortex {
        parche: ConfigParche {
            tamano_k: 5,
            paso: 1,
            tau_fondo: 0.02,
            epsilon_lcn: 1e-4,
        },
        v1: ConfigV1 {
            max_prototipos: 96,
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
            canales_entrada: 96,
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
        usar_zca_v1: usar_zca,
        eps_zca: 0.005,
        muestra_v1: 120_000,
        muestra_v2: 80_000,
        rondas_top_down,
        fraccion_reemplazo_v1: 0.20,
        piso_utilidad: 0.25,
        cabeza: ConfigCabezaCortex {
            usar_mahalanobis,
            lambda_cov: 0.15,
            piso_isotropico: 0.10,
            prototipos_por_clase: 64,
            epocas_glvq,
            lr_inicial: 0.08,
            lr_final: 0.005,
            temperatura_glvq: 4.0,
            tam_minilote_glvq: 256,
            top_k_inferencia: 7,
            semilla: 42,
            num_hilos: hilos,
        },
        semilla: 42,
        num_hilos: hilos,
    }
}

fn correr_nivel(
    nombre: &str,
    cfg: ConfigCortex,
    imgs_tr: &[Imagen2D],
    y_tr: &[u8],
    imgs_te: &[Imagen2D],
    y_te: &[u8],
) {
    let mut cortex = EngramaCortex::nuevo(cfg);
    let rep = cortex.entrenar(imgs_tr, y_tr);
    let (acc_te, inf_ms) = cortex.evaluar(imgs_te, y_te);
    let acc_tr_fin = rep.epocas.last().map(|r| r.acc_train * 100.0).unwrap_or(0.0);

    println!(
        "| {:<40} | {:>7.2}% | {:>6.1}% | {:>6.1}s | {:>6.1}s | {:>7.1}ms | {:>5} |",
        nombre,
        acc_te * 100.0,
        acc_tr_fin,
        rep.tiempo_total_s,
        rep.tiempo_epocas_s,
        inf_ms,
        rep.num_prototipos_cabeza
    );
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

    let n_train: usize = std::env::var("CORTEX_N_TRAIN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(25_000);
    let n_test: usize = std::env::var("CORTEX_N_TEST")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5_000);

    let imgs_tr = convertir_imagenes_rgb(&x_tr_raw, n_train);
    let y_tr = &y_tr_all[..imgs_tr.len()];
    let imgs_te = convertir_imagenes_rgb(&x_te_raw, n_test);
    let y_te = &y_te_all[..imgs_te.len()];

    let hilos = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    println!("=========================================================================================================");
    println!(
        "  Engrama Cortex — Ablación Progresiva en CIFAR-10 RGB (train={}, test={}, {} hilos CPU, 0 GPU)",
        imgs_tr.len(),
        imgs_te.len(),
        hilos
    );
    println!("=========================================================================================================\n");
    println!(
        "| {:<40} | {:>8} | {:>7} | {:>7} | {:>7} | {:>9} | {:>5} |",
        "Nivel / Configuración", "Test Acc", "Tr Acc", "Total", "Épocas", "Inf(ms)", "Proto"
    );
    println!(
        "|{}|{}|{}|{}|{}|{}|{}|",
        "-".repeat(42),
        "-".repeat(10),
        "-".repeat(9),
        "-".repeat(9),
        "-".repeat(9),
        "-".repeat(11),
        "-".repeat(7)
    );

    // Nivel 0: Sin Mahalanobis ni épocas (equivalente al modelo ciego anterior)
    correr_nivel(
        "N0: 1 pasada ciega (sin Mah, 0 ep)",
        cfg_nivel(hilos, false, false, 0, 0),
        &imgs_tr,
        y_tr,
        &imgs_te,
        y_te,
    );

    // Nivel 1: + ProyectorMahalanobis de engrama_core v6 (1 pasada)
    correr_nivel(
        "N1: + ProyectorMahalanobis v6 (0 ep)",
        cfg_nivel(hilos, false, true, 0, 0),
        &imgs_tr,
        y_tr,
        &imgs_te,
        y_te,
    );

    // Nivel 2: + Épocas GLVQ (8 épocas locales de atracción/repulsión)
    correr_nivel(
        "N2: + Mahalanobis v6 + 8 épocas GLVQ",
        cfg_nivel(hilos, false, true, 8, 0),
        &imgs_tr,
        y_tr,
        &imgs_te,
        y_te,
    );

    // Nivel 3: + Modulación Top-Down (η² + minería de errores en V1/V2) + ZCA + 8 épocas
    correr_nivel(
        "N3: Full Cortex (ZCA + TopDown + 8 ep)",
        cfg_nivel(hilos, true, true, 8, 1),
        &imgs_tr,
        y_tr,
        &imgs_te,
        y_te,
    );

    println!(
        "\n-> Pico de RAM total del proceso (VmHWM): {:.1} MB (0 MB VRAM)",
        pico_ram_mb()
    );
}

