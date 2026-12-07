//! CLI de alto rendimiento (`engrama_cli`) para entrenar, predecir en paralelo e inspeccionar `.eng`.
//!
//! Cero dependencias externas: intercambia matrices NumPy crudas (`<f8` / `<i64`) a velocidad nativa.

use std::env;
use std::fs;
use std::path::Path;
use std::process;
use std::time::Instant;

use engrama_core::{ConfigEngrama, Engrama, MetricaDistancia, ModoResonancia, Salida};

fn leer_f64_bin(ruta: &str) -> Result<Vec<f64>, String> {
    let bytes = fs::read(ruta).map_err(|e| format!("error leyendo {ruta}: {e}"))?;
    if bytes.len() % 8 != 0 {
        return Err(format!("tamaño inválido en {ruta}: no múltiplo de 8 bytes"));
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn leer_i64_bin(ruta: &str) -> Result<Vec<i64>, String> {
    let bytes = fs::read(ruta).map_err(|e| format!("error leyendo {ruta}: {e}"))?;
    if bytes.len() % 8 != 0 {
        return Err(format!("tamaño inválido en {ruta}: no múltiplo de 8 bytes"));
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn escribir_f64_bin(ruta: &str, vals: &[f64]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(ruta, &bytes).map_err(|e| format!("error escribiendo {ruta}: {e}"))
}

fn arg_val<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].as_str())
}

fn tiene_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn cmd_train(args: &[String]) -> Result<(), String> {
    let x_path = arg_val(args, "--x").ok_or("falta --x <archivo.bin>")?;
    let y_path = arg_val(args, "--y").ok_or("falta --y <archivo.bin>")?;
    let dim: usize = arg_val(args, "--dim")
        .ok_or("falta --dim <D>")?
        .parse()
        .map_err(|_| "--dim debe ser entero positivo")?;
    let model_path = arg_val(args, "--model").ok_or("falta --model <salida.eng>")?;

    let mut cfg = ConfigEngrama::default();
    cfg.trazar = false;
    cfg.incluir_facetas_en_prototipo = !tiene_flag(args, "--solo-firma");
    cfg.consolidar_prototipos = !tiene_flag(args, "--sin-consolidar");
    cfg.homeostasis_sinaptica = tiene_flag(args, "--homeostasis");
    cfg.salida_continua = tiene_flag(args, "--continua");
    cfg.radio_adaptativo = tiene_flag(args, "--radio-adaptativo");

    if let Some(r) = arg_val(args, "--radio") {
        cfg.radio_resonancia = r.parse().map_err(|_| "--radio inválido")?;
    }
    if let Some(m) = arg_val(args, "--modo") {
        cfg.modo_resonancia = match m {
            "estricto" => ModoResonancia::Estricto,
            "rbf" => ModoResonancia::Rbf,
            _ => return Err("--modo debe ser 'estricto' o 'rbf'".into()),
        };
    } else {
        cfg.modo_resonancia = ModoResonancia::Rbf;
    }
    if let Some(met) = arg_val(args, "--metrica") {
        cfg.metrica = match met {
            "euclidiana" => MetricaDistancia::Euclidiana,
            "coseno" => MetricaDistancia::Coseno,
            _ => return Err("--metrica debe ser 'euclidiana' o 'coseno'".into()),
        };
    }
    if let Some(k) = arg_val(args, "--top-k") {
        let kv: usize = k.parse().map_err(|_| "--top-k inválido")?;
        cfg.top_k_rbf = if kv > 0 { Some(kv) } else { None };
    }
    if let Some(mt) = arg_val(args, "--max-trazos") {
        cfg.max_trazos = Some(mt.parse().map_err(|_| "--max-trazos inválido")?);
    }

    let x = leer_f64_bin(x_path)?;
    if dim == 0 || x.len() % dim != 0 {
        return Err("dimensión de X incompatible con --dim".into());
    }
    let n = x.len() / dim;

    let mut eng = Engrama::nuevo("engrama_v5_cli", cfg).map_err(|e| e.to_string())?;
    let t0 = Instant::now();

    if eng.config.salida_continua {
        let y = leer_f64_bin(y_path)?;
        if y.len() != n {
            return Err(format!("X tiene {n} filas pero Y tiene {}", y.len()));
        }
        for i in 0..n {
            eng.aprender_slice(&x[i * dim..(i + 1) * dim], y[i], None)
                .map_err(|e| e.to_string())?;
        }
    } else {
        let y = leer_i64_bin(y_path)?;
        if y.len() != n {
            return Err(format!("X tiene {n} filas pero Y tiene {}", y.len()));
        }
        for i in 0..n {
            eng.aprender_slice(&x[i * dim..(i + 1) * dim], y[i], None)
                .map_err(|e| e.to_string())?;
        }
    }
    let train_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if let Some(parent) = Path::new(model_path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    eng.guardar_archivo(model_path).map_err(|e| e.to_string())?;

    println!(
        "{{\"ok\":true,\"n\":{},\"trazos\":{},\"train_ms\":{:.3}}}",
        n,
        eng.total_trazos(),
        train_ms
    );
    Ok(())
}

fn cmd_predict(args: &[String]) -> Result<(), String> {
    let model_path = arg_val(args, "--model").ok_or("falta --model <entrada.eng>")?;
    let x_path = arg_val(args, "--x").ok_or("falta --x <archivo.bin>")?;
    let dim: usize = arg_val(args, "--dim")
        .ok_or("falta --dim <D>")?
        .parse()
        .map_err(|_| "--dim inválido")?;
    let out_path = arg_val(args, "--out").ok_or("falta --out <pred.bin>")?;
    let threads: usize = arg_val(args, "--threads")
        .unwrap_or("12")
        .parse()
        .map_err(|_| "--threads inválido")?;

    let mut eng = Engrama::cargar_archivo(model_path).map_err(|e| e.to_string())?;
    if let Some(ri) = arg_val(args, "--radio-infer") {
        eng.config.radio_resonancia = ri.parse().map_err(|_| "--radio-infer inválido")?;
    }

    let x = leer_f64_bin(x_path)?;
    let t0 = Instant::now();
    let preds = eng
        .inferir_lote_paralelo(&x, dim, None, threads)
        .map_err(|e| e.to_string())?;
    let infer_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut abst = 0usize;
    let mut vals = Vec::with_capacity(preds.len());
    for p in preds {
        match p {
            Some(Salida::Entero(v)) => vals.push(v as f64),
            Some(Salida::Real(v)) => vals.push(v),
            _ => {
                abst += 1;
                vals.push(f64::NAN);
            }
        }
    }
    escribir_f64_bin(out_path, &vals)?;

    println!(
        "{{\"ok\":true,\"n\":{},\"abstenciones\":{},\"infer_ms\":{:.3},\"threads\":{}}}",
        vals.len(),
        abst,
        infer_ms,
        threads
    );
    Ok(())
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let model_path = arg_val(args, "--model").ok_or("falta --model <entrada.eng>")?;
    let eng = Engrama::cargar_archivo(model_path).map_err(|e| e.to_string())?;
    println!(
        "{{\"id\":\"{}\",\"trazos\":{},\"nodos_subarbol\":{},\"radio\":{},\"homeostasis\":{},\"top_k\":{:?},\"metrica\":\"{:?}\",\"modo\":\"{:?}\"}}",
        eng.id,
        eng.total_trazos(),
        eng.contar_nodos_subarbol(),
        eng.config.radio_resonancia,
        eng.config.homeostasis_sinaptica,
        eng.config.top_k_rbf,
        eng.config.metrica,
        eng.config.modo_resonancia
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Uso: engrama_cli <train|predict|info> [opciones]");
        process::exit(1);
    }
    let res = match args[1].as_str() {
        "train" => cmd_train(&args[2..]),
        "predict" => cmd_predict(&args[2..]),
        "info" => cmd_info(&args[2..]),
        otro => Err(format!("subcomando desconocido: '{otro}'")),
    };
    if let Err(msg) = res {
        eprintln!("Error: {msg}");
        process::exit(1);
    }
}

