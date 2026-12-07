//! Fase S3: Caso Médico #2 — Triaje Cardíaco (UCI Heart Disease, 5 semillas) + Invariantes Clínicas.
//!
//! Demuestra:
//! 1. Evaluación multi-semilla (5 semillas) con arquitectura clínica de 3 salidas:
//!    0 = Bajo Riesgo, 1 = Alto Riesgo, None = Abstención OOD (Derivar a Especialista).
//! 2. Invariantes clínicas deterministas (0 ejemplos negativos): crisis hipertensiva,
//!    isquemia severa y protocolo qSOFA/hipoxia con traza auditable `.explicar()`.

use std::fs;
use std::path::Path;
use std::time::Instant;

use engrama_core::{ConfigEngrama, Engrama, Estimulo, Facetas, Invariante, ModoResonancia, Salida};

const DIM: usize = 13;
const SEEDS: [u32; 5] = [0, 7, 21, 42, 99];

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

fn media_std(vals: &[f64]) -> (f64, f64) {
    let n = vals.len() as f64;
    let m = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|&v| (v - m).powi(2)).sum::<f64>() / n;
    (m, var.sqrt())
}

fn main() {
    let data_dir = if Path::new("benchmarks/salud/data").exists() {
        Path::new("benchmarks/salud/data")
    } else {
        Path::new("../../benchmarks/salud/data")
    };
    println!("=== Fase S3 (Parte 1): Engrama v4 (Rust `--release`) en UCI Heart Disease (5 semillas) ===");

    for (nombre, radio_infer) in [
        ("Engrama v4 Cobertura Alta (ε=6.0)", 6.0f64),
        ("Engrama v4 3-Salidas Clínico (ε=3.4)", 3.4f64),
    ] {
        let mut accs_sel = Vec::new();
        let mut coberturas = Vec::new();
        let mut recs = Vec::new();
        let mut f1s = Vec::new();
        let mut tr_ms_list = Vec::new();
        let mut inf_us_list = Vec::new();

        for s in SEEDS {
            let x_tr = leer_f64_bin(&data_dir.join(format!("cardio_x_tr_std_{s}.bin")));
            let x_te = leer_f64_bin(&data_dir.join(format!("cardio_x_te_std_{s}.bin")));
            let y_tr = leer_u8_bin(&data_dir.join(format!("cardio_y_tr_{s}.bin")));
            let y_te = leer_u8_bin(&data_dir.join(format!("cardio_y_te_{s}.bin")));

            let mut cfg = ConfigEngrama::default();
            cfg.radio_resonancia = 1.6;
            cfg.modo_resonancia = ModoResonancia::Rbf;
            cfg.consolidar_prototipos = true;
            cfg.incluir_facetas_en_prototipo = true;
            cfg.top_k_rbf = Some(7);
            cfg.homeostasis_sinaptica = true;
            cfg.trazar = false;

            let mut eng = Engrama::nuevo("cardio_v4", cfg).unwrap();
            let t0 = Instant::now();
            for (i, &y) in y_tr.iter().enumerate() {
                eng.aprender_slice(&x_tr[i * DIM..(i + 1) * DIM], y as i64, None)
                    .unwrap();
            }
            tr_ms_list.push(t0.elapsed().as_secs_f64() * 1000.0);

            eng.config.radio_resonancia = radio_infer;
            let t1 = Instant::now();
            let mut decididos = 0usize;
            let mut ok_dec = 0usize;
            let mut tp = 0usize;
            let mut fp = 0usize;
            let mut fn_ = 0usize;

            for (i, &r) in y_te.iter().enumerate() {
                let p_opt = match eng.inferir_slice(&x_te[i * DIM..(i + 1) * DIM], None).unwrap() {
                    Some(Salida::Entero(v)) => Some(v as u8),
                    _ => None,
                };
                if let Some(p) = p_opt {
                    decididos += 1;
                    if p == r {
                        ok_dec += 1;
                    }
                    match (r, p) {
                        (1, 1) => tp += 1,
                        (0, 1) => fp += 1,
                        (1, 0) => fn_ += 1,
                        _ => {}
                    }
                }
            }
            let inf_ms = t1.elapsed().as_secs_f64() * 1000.0;
            inf_us_list.push((inf_ms * 1000.0) / (y_te.len() as f64));

            let cob = (decididos as f64) / (y_te.len() as f64);
            let acc_s = if decididos > 0 {
                (ok_dec as f64) / (decididos as f64)
            } else {
                0.0
            };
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

            accs_sel.push(acc_s);
            coberturas.push(cob);
            recs.push(rec);
            f1s.push(f1);
        }

        let (ma, sa) = media_std(&accs_sel);
        let (mc, sc) = media_std(&coberturas);
        let (mr, sr) = media_std(&recs);
        let (mf, sf) = media_std(&f1s);
        let (mt, _) = media_std(&tr_ms_list);
        let (mu, _) = media_std(&inf_us_list);

        println!(
            "| {:<36} | AccSel {:5.1}% ± {:4.1}% | Cob {:5.1}% ± {:4.1}% | Rec {:5.1}% ± {:4.1}% | F1 {:5.1}% ± {:4.1}% | Train {:.2} ms | {:.2} µs/pac |",
            nombre,
            ma * 100.0,
            sa * 100.0,
            mc * 100.0,
            sc * 100.0,
            mr * 100.0,
            sr * 100.0,
            mf * 100.0,
            sf * 100.0,
            mt,
            mu
        );
    }

    // Parte 2: Invariantes Clínicas Deterministas (0 ejemplos negativos) — Triaje UCI qSOFA / Hipoxia
    println!("\n=== Fase S3 (Parte 2): Invariantes Clínicas Deterministas (Triaje UCI qSOFA, 0 ejemplos) ===");
    let mut triaje = Engrama::con_defecto("triaje_uci_qsofa");
    triaje.agregar_invariante(Invariante::nueva(
        "hipoxia_critica_SpO2",
        "ALERTA ROJA: saturación SpO2 < 90% requiere oxígeno/intervención inmediata",
        |f, _| f.obtener("spo2").unwrap_or(98.0) >= 90.0,
    ));
    triaje.agregar_invariante(Invariante::nueva(
        "alerta_sepsis_qSOFA",
        "ALERTA SEPSIS (qSOFA >= 2): hipotensión (TAS <= 100) + taquipnea (FR >= 22)",
        |f, _| {
            let tas = f.obtener("tas").unwrap_or(120.0);
            let fr = f.obtener("fr").unwrap_or(16.0);
            !(tas <= 100.0 && fr >= 22.0)
        },
    ));
    triaje.agregar_invariante(Invariante::nueva(
        "crisis_hipertensiva",
        "ALERTA CRISIS HIPERTENSIVA: presión sistólica >= 180 mmHg",
        |f, _| f.obtener("tas").unwrap_or(120.0) < 180.0,
    ));

    // Solo enseñamos 1 paciente estable (0 ejemplos de emergencias!)
    let estable = Facetas::desde_pares(&[("spo2", 98.0), ("tas", 120.0), ("fr", 16.0)]).unwrap();
    triaje.aprender(&Estimulo::Facetas(estable), "estable_observacion", None).unwrap();

    let casos_emergencia = [
        ("Paciente sepsis (TAS=92, FR=26, SpO2=95)", &[("spo2", 95.0), ("tas", 92.0), ("fr", 26.0)]),
        ("Paciente hipoxia (TAS=118, FR=20, SpO2=86)", &[("spo2", 86.0), ("tas", 118.0), ("fr", 20.0)]),
        ("Paciente crisis HTA (TAS=195, FR=18, SpO2=97)", &[("spo2", 97.0), ("tas", 195.0), ("fr", 18.0)]),
    ];
    for (desc, pares) in casos_emergencia {
        let est = Estimulo::Facetas(Facetas::desde_pares(pares).unwrap());
        let _ = triaje.inferir(&est, None).unwrap();
        let tr = triaje.explicar().unwrap();
        println!(
            "  - {}: vetado={} | invariante={} | motivo={}",
            desc,
            tr.vetado,
            tr.invariante_violada.as_deref().unwrap_or("—"),
            tr.motivo_veto.as_deref().unwrap_or("—")
        );
    }
}

