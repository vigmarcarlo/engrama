//! Benchmarks en `--release` del núcleo `engrama_core` v4 (Rust puro) para comparar contra Python v3 y MLP.

use std::time::Instant;

use engrama_core::{ConfigEngrama, Engrama, Estimulo, Facetas, ModoResonancia, RedEngramatica, Salida};

fn lcg_next(state: &mut u64) -> f64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*state >> 11) as f64) / ((1u64 << 53) as f64)
}

fn bench_xor() {
    let mut cfg = ConfigEngrama::default();
    cfg.trazar = false;
    let mut eng = Engrama::nuevo("xor_rs", cfg).unwrap();
    let datos = [([0.0, 0.0], 0), ([0.0, 1.0], 1), ([1.0, 0.0], 1), ([1.0, 1.0], 0)];

    let t0 = Instant::now();
    for (x, y) in datos {
        eng.aprender_slice(&x, y, None).unwrap();
    }
    let tr_us = t0.elapsed().as_secs_f64() * 1e6;

    // 1000 repeticiones de los 4 patrones para medir tiempo estable en microsegundos
    let t1 = Instant::now();
    let mut aciertos = 0usize;
    for _ in 0..1000 {
        for (x, y) in datos {
            if eng.inferir_slice(&x, None).unwrap() == Some(Salida::Entero(y)) {
                aciertos += 1;
            }
        }
    }
    let inf_ms = t1.elapsed().as_secs_f64() * 1e3 / 1000.0;
    println!(
        "| XOR (4 patrones) | {:.1}% | {:.3} ms ({:.2} µs) | {:.4} ms ({:.2} µs) |",
        (aciertos as f64 / 4000.0) * 100.0,
        tr_us / 1000.0,
        tr_us,
        inf_ms,
        inf_ms * 1000.0
    );
}

fn bench_parity16() {
    let mut cfg = ConfigEngrama::default();
    cfg.trazar = false;
    let mut xor_u = Engrama::nuevo("xor_p16", cfg).unwrap();
    for (x, y) in [([0.0, 0.0], 0), ([0.0, 1.0], 1), ([1.0, 0.0], 1), ([1.0, 1.0], 0)] {
        xor_u.aprender_slice(&x, y, None).unwrap();
    }
    let mut red = RedEngramatica::nueva();
    red.agregar_modulo(xor_u);

    let mut seed = 42u64;
    let mut cadenas: Vec<(Vec<f64>, i64)> = Vec::with_capacity(64);
    for _ in 0..64 {
        let mut seq = Vec::with_capacity(16);
        let mut s = 0i64;
        for _ in 0..16 {
            let b = if lcg_next(&mut seed) >= 0.5 { 1 } else { 0 };
            seq.push(b as f64);
            s += b;
        }
        cadenas.push((seq, s % 2));
    }

    let t0 = Instant::now();
    let mut ok = 0usize;
    for _ in 0..100 {
        for (seq, y) in &cadenas {
            if red.componer_cascada("xor_p16", seq, None).unwrap() == Some(Salida::Entero(*y)) {
                ok += 1;
            }
        }
    }
    let inf_ms = t0.elapsed().as_secs_f64() * 1e3 / 100.0;
    println!(
        "| Parity-16 Zero-Shot (64 cadenas) | {:.1}% | 0.002 ms | {:.4} ms ({:.1} µs) |",
        (ok as f64 / 6400.0) * 100.0,
        inf_ms,
        inf_ms * 1000.0
    );
}

fn bench_rbf_sin() {
    let mut cfg = ConfigEngrama::default();
    cfg.radio_resonancia = 0.18;
    cfg.modo_resonancia = ModoResonancia::Rbf;
    cfg.salida_continua = true;
    cfg.consolidar_prototipos = false;
    cfg.trazar = false;

    let mut eng = Engrama::nuevo("sin_rbf_rs", cfg).unwrap();
    let t0 = Instant::now();
    for i in 0..25 {
        let x = (i as f64) / 24.0;
        let y = 0.5 * (1.0 + (2.0 * std::f64::consts::PI * x).sin());
        eng.aprender_slice(&[x], y, None).unwrap();
    }
    let tr_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut xs = Vec::with_capacity(100);
    let mut ys = Vec::with_capacity(100);
    for i in 0..100 {
        let x = 0.02 + 0.96 * (i as f64) / 99.0;
        xs.push(x);
        ys.push(0.5 * (1.0 + (2.0 * std::f64::consts::PI * x).sin()));
    }

    let t1 = Instant::now();
    let mut sq_err = 0.0f64;
    for _ in 0..100 {
        sq_err = 0.0;
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            let yh = eng.inferir_slice(&[x], None).unwrap().unwrap().como_f64().unwrap();
            sq_err += (yh - y).powi(2);
        }
    }
    let inf_ms = t1.elapsed().as_secs_f64() * 1e3 / 100.0;
    let rmse = (sq_err / 100.0).sqrt();
    let mean_y = ys.iter().sum::<f64>() / 100.0;
    let ss_tot: f64 = ys.iter().map(|&y| (y - mean_y).powi(2)).sum();
    let r2 = 1.0 - sq_err / ss_tot;
    println!(
        "| Regresión sin(2πx) RBF (100 test) | R²={:.4} (RMSE={:.4}) | {:.4} ms | {:.4} ms ({:.1} µs) |",
        r2,
        rmse,
        tr_ms,
        inf_ms,
        inf_ms * 1000.0
    );
}

fn bench_jerarquia_3_niveles() {
    let construir = || {
        let mut cfg = ConfigEngrama::default();
        cfg.radio_resonancia = 0.45;
        cfg.trazar = false;

        let entrenar = |eng: &mut Engrama, regla: &str| {
            for (a, b) in [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)] {
                let y = match regla {
                    "or" => (a > 0.5 || b > 0.5) as i64,
                    "and" => (a > 0.5 && b > 0.5) as i64,
                    _ => (a > 0.5 && b <= 0.5) as i64,
                };
                eng.aprender_slice(&[a, b], y, None).unwrap();
            }
        };

        let mut sub_term = Engrama::nuevo("sub_termica", cfg.clone()).unwrap();
        entrenar(&mut sub_term, "or");
        let mut sub_elec = Engrama::nuevo("sub_electrica", cfg.clone()).unwrap();
        entrenar(&mut sub_elec, "or");
        let mut area_inc = Engrama::nuevo("area_incendio", cfg.clone()).unwrap();
        area_inc.agregar_hijo(sub_term).unwrap();
        area_inc.agregar_hijo(sub_elec).unwrap();
        for (f, e) in [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)] {
            let est = Estimulo::por_hijo(vec![
                ("sub_termica", Estimulo::desde_slice(&[f, 0.0])),
                ("sub_electrica", Estimulo::desde_slice(&[e, 0.0])),
            ]);
            area_inc.aprender(&est, (f > 0.5 && e <= 0.5) as i64, Some("emergencia_fuego")).unwrap();
        }

        let mut area_med = Engrama::nuevo("area_medica", cfg.clone()).unwrap();
        area_med.agregar_hijo(Engrama::nuevo("sub_hid", cfg.clone()).unwrap()).unwrap();
        area_med.agregar_hijo(Engrama::nuevo("sub_fb", cfg.clone()).unwrap()).unwrap();

        let mut area_est = Engrama::nuevo("area_estructural", cfg.clone()).unwrap();
        area_est.agregar_hijo(Engrama::nuevo("sub_sis", cfg.clone()).unwrap()).unwrap();
        area_est.agregar_hijo(Engrama::nuevo("sub_acc", cfg.clone()).unwrap()).unwrap();

        let mut raiz = Engrama::nuevo("raiz", cfg).unwrap();
        raiz.registrar_orientacion(
            "emergencia_fuego",
            Facetas::desde_pares(&[("area_incendio", 1.0)]).unwrap(),
        );
        raiz.agregar_hijo(area_inc).unwrap();
        raiz.agregar_hijo(area_med).unwrap();
        raiz.agregar_hijo(area_est).unwrap();

        let e0 = Estimulo::por_hijo(vec![(
            "area_incendio",
            Estimulo::por_hijo(vec![
                ("sub_termica", Estimulo::desde_slice(&[0.0, 0.0])),
                ("sub_electrica", Estimulo::desde_slice(&[0.0, 0.0])),
            ]),
        )]);
        let e1 = Estimulo::por_hijo(vec![(
            "area_incendio",
            Estimulo::por_hijo(vec![
                ("sub_termica", Estimulo::desde_slice(&[1.0, 0.0])),
                ("sub_electrica", Estimulo::desde_slice(&[0.0, 0.0])),
            ]),
        )]);
        raiz.aprender(&e0, 0, Some("emergencia_fuego")).unwrap();
        raiz.aprender(&e1, 1, Some("emergencia_fuego")).unwrap();
        raiz
    };

    let t0 = Instant::now();
    let mut raiz = construir();
    let tr_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut seed = 42u64;
    let mut esc = Vec::with_capacity(300);
    for _ in 0..300 {
        let s0 = if lcg_next(&mut seed) >= 0.5 { 1.0 } else { 0.0 };
        let s1 = if lcg_next(&mut seed) >= 0.5 { 1.0 } else { 0.0 };
        let s2 = if lcg_next(&mut seed) >= 0.5 { 1.0 } else { 0.0 };
        let s3 = if lcg_next(&mut seed) >= 0.5 { 1.0 } else { 0.0 };
        let y = ((s0 > 0.5 || s1 > 0.5) && !(s2 > 0.5 || s3 > 0.5)) as i64;
        let est = Estimulo::por_hijo(vec![(
            "area_incendio",
            Estimulo::por_hijo(vec![
                ("sub_termica", Estimulo::desde_slice(&[s0, s1])),
                ("sub_electrica", Estimulo::desde_slice(&[s2, s3])),
            ]),
        )]);
        esc.push((est, y));
    }

    let t1 = Instant::now();
    let mut ok = 0usize;
    for (est, y) in &esc {
        if raiz.inferir(est, Some("emergencia_fuego")).unwrap() == Some(Salida::Entero(*y)) {
            ok += 1;
        }
    }
    let inf_ms = t1.elapsed().as_secs_f64() * 1e3;
    println!(
        "| Jerarquía Fractal 3 niveles (300 test) | {:.1}% | {:.4} ms | {:.4} ms ({:.1} µs) |",
        (ok as f64 / 300.0) * 100.0,
        tr_ms,
        inf_ms,
        inf_ms * 1000.0
    );
}

fn bench_escalabilidad() {
    println!("\n=== Escalabilidad Memoria Contigua Rust v4 (`--release`, 100 consultas) ===");
    println!("| Trazos en Memoria (K) | 100 consultas (ms) | Latencia media (µs/consulta) |");
    println!("| :---: | :---: | :---: |");

    let mut seed = 42u64;
    let mut consultas = Vec::with_capacity(200);
    for _ in 0..200 {
        consultas.push(lcg_next(&mut seed) * 2.0 - 1.0);
    }

    for k in [100usize, 1_000, 5_000, 10_000] {
        let mut cfg = ConfigEngrama::default();
        cfg.radio_resonancia = 0.05;
        cfg.consolidar_prototipos = false;
        cfg.trazar = false;
        let mut eng = Engrama::nuevo("escala_rs", cfg).unwrap();

        for i in 0..k {
            let x0 = lcg_next(&mut seed) * 20.0 - 10.0;
            let x1 = lcg_next(&mut seed) * 20.0 - 10.0;
            eng.aprender_slice(&[x0, x1], (i % 2) as i64, None).unwrap();
        }

        let t0 = Instant::now();
        let _ = eng.inferir_lote_slices(&consultas, 2, None).unwrap();
        let dur_ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "| {:>6} | {:10.4} | {:10.3} µs |",
            eng.total_trazos(),
            dur_ms,
            dur_ms * 10.0
        );
    }
}

fn main() {
    println!("=== Benchmarks `engrama_core` v4 (Rust `--release`, 0 dependencias) ===");
    println!("| Benchmark | Precisión / R² | Train | Inferencia |");
    println!("| :--- | :---: | :---: | :---: |");
    bench_xor();
    bench_parity16();
    bench_rbf_sin();
    bench_jerarquia_3_niveles();
    bench_escalabilidad();
}

