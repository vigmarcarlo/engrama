//! `Engrama Cortex` Residual Real — CIFAR-10 RGB Completo (50,000 train × 2 = 100,000 vistas / 10,000 test).
//!
//! Configurable mediante `CORTEX_FILTROS` (256 -> 512 canales duales / 2,048D; 512 -> 1,024 canales duales / 4,096D).
//! Entrena:
//! 1. V1 + ZCA + Polaridad Dual (`SPM 2×2` en `f32`)
//! 2. Ridge Multiclase cerrado (Gram paralelo `f32` SIMD + Cholesky `f64`)
//! 3. **Prototipos Residuales Reales** sobre el error $r_i = y_i - s_{\text{ridge}}(x_i)$ en 6 épocas paralelas.

use std::fs;
use std::path::Path;
use std::thread;
use std::time::Instant;

use engrama_cortex::parche::muestrear_parches;
use engrama_cortex::{
    BlanqueadorZca, CabezaResidual, CapaV1, ConfigCabezaResidual, ConfigParche, ConfigV1, Imagen2D,
    ModoActivacion, ModoSpm, PiramideEspacial,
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

fn extraer_spm_f32_paralelo(
    v1: &CapaV1,
    cfg_parche: &ConfigParche,
    spm: &PiramideEspacial,
    imagenes: &[Imagen2D],
    hilos: usize,
) -> (Vec<f32>, usize) {
    let n = imagenes.len();
    let dim = spm.dimension_salida(v1.canales_salida());
    let h_eff = hilos.max(1).min(n.max(1));
    let tam_bloque = (n + h_eff - 1) / h_eff;

    let mut partes = Vec::with_capacity(h_eff);
    thread::scope(|s| {
        let mut handles = Vec::with_capacity(h_eff);
        for chunk in imagenes.chunks(tam_bloque) {
            handles.push(s.spawn(move || {
                let mut out = Vec::with_capacity(chunk.len() * dim);
                for img in chunk {
                    let (mapa, _) = v1.transformar(img, cfg_parche);
                    let desc_f64 = spm.codificar(&mapa);
                    for v in desc_f64 {
                        out.push(v as f32);
                    }
                }
                out
            }));
        }
        for h in handles {
            partes.push(h.join().expect("hilo extracción SPM f32 falló"));
        }
    });

    let mut total = Vec::with_capacity(n * dim);
    for p in partes {
        total.extend_from_slice(&p);
    }
    (total, dim)
}

fn main() {
    let t_global = Instant::now();
    let n_filtros: usize = std::env::var("CORTEX_FILTROS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let lambda_ridge: f64 = std::env::var("CORTEX_LAMBDA")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(if n_filtros >= 512 { 500.0 } else { 250.0 });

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
        "  Engrama Cortex RESIDUAL REAL — CIFAR-10 ({} filtros -> {} canales duales, 100k/10k, {} hilos)",
        n_filtros,
        n_filtros * 2,
        hilos
    );
    println!("=================================================================================================\n");

    // 1. V1 + ZCA + Polaridad Dual
    let t_v1 = Instant::now();
    let cfg_parche = ConfigParche {
        tamano_k: 6,
        paso: 1,
        tau_fondo: 0.01,
        epsilon_lcn: 1e-4,
    };
    let n_muestra = if n_filtros >= 512 { 300_000 } else { 200_000 };
    let mut muestra = muestrear_parches(&imgs_tr, None, &cfg_parche, n_muestra, 42);
    let zca = BlanqueadorZca::ajustar(&muestra, 0.008);
    zca.transformar_muestra(&mut muestra);

    let mut v1 = CapaV1::nueva(ConfigV1 {
        max_prototipos: n_filtros,
        tamano_k: 6,
        canales: 3,
        epsilon_vis: if n_filtros >= 512 { 0.34 } else { 0.38 },
        eta: 1.0,
        lambda_homeostasis: 0.6,
        alpha_frecuencia: 0.001,
        modo: ModoActivacion::PolaridadDual { tau: 0.25 },
    });
    v1.zca = Some(zca);
    v1.entrenar_diccionario(&muestra, 1);
    drop(muestra);
    let tiempo_v1_s = t_v1.elapsed().as_secs_f64();

    // 2. Extracción paralela SPM 2×2 en f32
    let t_ext = Instant::now();
    let spm = PiramideEspacial {
        niveles: vec![2],
        modo: ModoSpm::Promedio,
        normalizar_l2: false,
    };
    let (x_tr_f32, dim) = extraer_spm_f32_paralelo(&v1, &cfg_parche, &spm, &imgs_tr, hilos);
    let tiempo_ext_s = t_ext.elapsed().as_secs_f64();
    drop(imgs_tr);

    println!(
        "-> V1+ZCA ({} filtros -> {} canales): {:.2}s | Extracción 100k ({}D): {:.2}s",
        v1.num_prototipos(),
        v1.canales_salida(),
        tiempo_v1_s,
        dim,
        tiempo_ext_s
    );

    // 3. CabezaResidual (Ridge + Prototipos sobre el residuo real r_i = y_i - s_ridge(x_i))
    let mut cabeza = CabezaResidual::nueva(ConfigCabezaResidual {
        lambda_ridge,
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
    });
    let rep = cabeza.entrenar(&x_tr_f32, dim, &y_tr);
    drop(x_tr_f32);

    println!(
        "-> CabezaResidual: Ridge={:.2}s (train={:.2}%) | Residuo ({} proto, {}D, 6 ep)={:.2}s (train={:.2}%)",
        rep.tiempo_ridge_s,
        rep.acc_train_ridge * 100.0,
        rep.num_prototipos,
        rep.dim_subespacio,
        rep.tiempo_residuo_s,
        rep.acc_train_residual * 100.0
    );

    // 4. Evaluación estándar y TTA sobre los 10,000 ejemplos de test
    let t_te = Instant::now();
    let (x_te_orig, _) = extraer_spm_f32_paralelo(&v1, &cfg_parche, &spm, &imgs_te, hilos);
    let (acc_r, acc_res, head_ms) = cabeza.evaluar(&x_te_orig, y_te);
    let total_te_ms = t_te.elapsed().as_secs_f64() * 1000.0;

    let imgs_te_flip: Vec<Imagen2D> = imgs_te.iter().map(|i| i.voltear_horizontal()).collect();
    let (x_te_flip, _) = extraer_spm_f32_paralelo(&v1, &cfg_parche, &spm, &imgs_te_flip, hilos);
    let (acc_r_tta, acc_res_tta) = cabeza.evaluar_tta(&x_te_orig, &x_te_flip, y_te);

    println!("\n=================================================================================================");
    println!(
        "  RESULTADO FINAL CIFAR-10 ({} filtros duales = {}D, 10k test, 0 GPU, 0 backprop)",
        n_filtros, dim
    );
    println!("=================================================================================================");
    println!("  | Componente                           | Estándar | Con Flip TTA | Delta vs Ridge |");
    println!("  |--------------------------------------|----------|--------------|----------------|");
    println!(
        "  | Solo Ridge Multiclase (Cholesky)     |  {:6.2}% |      {:6.2}% |           —    |",
        acc_r * 100.0,
        acc_r_tta * 100.0
    );
    println!(
        "  | **Ridge + Prototipos Residuales**    |  {:6.2}% |      {:6.2}% |  {:+.2}% / {:+.2}% |",
        acc_res * 100.0,
        acc_res_tta * 100.0,
        (acc_res - acc_r) * 100.0,
        (acc_res_tta - acc_r_tta) * 100.0
    );
    println!("=================================================================================================");
    println!(
        "  -> Tiempo total: {:.1}s | Inferencia 10k: {:.1}ms (cabeza={:.1}ms) | Pico RAM: {:.1} MB (0 VRAM)",
        t_global.elapsed().as_secs_f64(),
        total_te_ms,
        head_ms,
        pico_ram_mb()
    );
}
