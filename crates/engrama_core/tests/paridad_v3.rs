//! Suite de paridad matemática y funcional entre `v4` (Rust) y `v3` (Python).

use engrama_core::{
    ConfigEngrama, Engrama, EngramaError, EstadoDecision, Estimulo, Facetas, Invariante,
    MetricaDistancia, ModoResonancia, RedEngramatica, Salida,
};

fn assert_cerca(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol,
        "esperado {b}, obtenido {a} (dif={})",
        (a - b).abs()
    );
}

#[test]
fn test_firma_relacional_binaria_4d() {
    let s00 = Engrama::calcular_firma_relacional(&Facetas::desde_pares(&[("a", 0.0), ("b", 0.0)]).unwrap(), true);
    let s11 = Engrama::calcular_firma_relacional(&Facetas::desde_pares(&[("a", 1.0), ("b", 1.0)]).unwrap(), true);
    let s01 = Engrama::calcular_firma_relacional(&Facetas::desde_pares(&[("a", 0.0), ("b", 1.0)]).unwrap(), true);
    let s10 = Engrama::calcular_firma_relacional(&Facetas::desde_pares(&[("a", 1.0), ("b", 0.0)]).unwrap(), true);

    assert_eq!(s00.como_array(), [0.0, 0.0, 0.0, 0.0]);
    assert_eq!(s11.como_array(), [1.0, 0.0, 1.0, 0.0]);
    assert_eq!(s01.como_array(), [0.5, 1.0, 1.0, -1.0]);
    assert_eq!(s10.como_array(), [0.5, 1.0, 1.0, 1.0]);
}

#[test]
fn test_disonancia_y_asimetria_exactas_y_antisimetricas() {
    let casos: [&[f64]; 4] = [
        &[3.0],
        &[0.2, 0.9],
        &[0.0, 1.0, 3.0],
        &[-1.0, 0.5, 2.0, 2.0, 5.0],
    ];
    for vals in casos {
        let f = Facetas::desde_slice(vals).unwrap();
        let firma = Engrama::calcular_firma_relacional(&f, true);
        let m = vals.len();
        let media_ref = vals.iter().sum::<f64>() / (m as f64);
        let pico_ref = vals.iter().map(|v| v.abs()).fold(0.0f64, f64::max);

        let (delta_ref, psi_ref) = if m < 2 {
            (0.0, 0.0)
        } else {
            let mut sum_abs = 0.0;
            let mut sum_dir = 0.0;
            let mut pares = 0usize;
            for a in 0..m {
                for b in (a + 1)..m {
                    sum_abs += (vals[a] - vals[b]).abs();
                    sum_dir += vals[a] - vals[b];
                    pares += 1;
                }
            }
            (sum_abs / (pares as f64), sum_dir / (pares as f64))
        };

        assert_cerca(firma.energia_media, media_ref, 1e-12);
        assert_cerca(firma.disonancia, delta_ref, 1e-12);
        assert_cerca(firma.pico_activacion, pico_ref, 1e-12);
        assert_cerca(firma.asimetria_direccional, psi_ref, 1e-12);

        // Antisimetría exacta al invertir el orden
        let rev: Vec<f64> = vals.iter().copied().rev().collect();
        let f_rev = Facetas::desde_slice(&rev).unwrap();
        let firma_rev = Engrama::calcular_firma_relacional(&f_rev, true);
        assert_cerca(firma_rev.asimetria_direccional, -firma.asimetria_direccional, 1e-12);
    }
}

#[test]
fn test_xor_xnor_y_relaciones_asimetricas_one_shot() {
    // XOR
    let mut xor_u = Engrama::con_defecto("xor");
    for (x, y) in [([0.0, 0.0], 0), ([0.0, 1.0], 1), ([1.0, 0.0], 1), ([1.0, 1.0], 0)] {
        xor_u.aprender_slice(&x, y, None).unwrap();
    }
    for (x, y) in [([0.0, 0.0], 0), ([0.0, 1.0], 1), ([1.0, 0.0], 1), ([1.0, 1.0], 0)] {
        assert_eq!(xor_u.inferir_slice(&x, None).unwrap(), Some(Salida::Entero(y)));
        assert_eq!(xor_u.explicar().unwrap().estado_decision, EstadoDecision::ResonanciaHebbiana);
    }

    // Implicación A => B
    let mut imp = Engrama::con_defecto("implicacion");
    for (x, y) in [([0.0, 0.0], 1), ([0.0, 1.0], 1), ([1.0, 0.0], 0), ([1.0, 1.0], 1)] {
        imp.aprender_slice(&x, y, None).unwrap();
    }
    for (x, y) in [([0.0, 0.0], 1), ([0.0, 1.0], 1), ([1.0, 0.0], 0), ([1.0, 1.0], 1)] {
        assert_eq!(imp.inferir_slice(&x, None).unwrap(), Some(Salida::Entero(y)));
    }

    // Modo simétrico (compatibilidad v1): 3 trazos para XOR
    let mut cfg = ConfigEngrama::default();
    cfg.sensible_al_orden = false;
    let mut sym = Engrama::nuevo("xor_sym", cfg).unwrap();
    for (x, y) in [([0.0, 0.0], 0), ([0.0, 1.0], 1), ([1.0, 0.0], 1), ([1.0, 1.0], 0)] {
        sym.aprender_slice(&x, y, None).unwrap();
    }
    assert_eq!(sym.total_trazos(), 3);
}

#[test]
fn test_tolerancia_ruido_y_abstencion() {
    let mut eng = Engrama::con_defecto("xor_ruido");
    for (x, y) in [([0.0, 0.0], 0), ([0.0, 1.0], 1), ([1.0, 0.0], 1), ([1.0, 1.0], 0)] {
        eng.aprender_slice(&x, y, None).unwrap();
    }
    assert_eq!(eng.inferir_slice(&[0.05, 0.92], None).unwrap(), Some(Salida::Entero(1)));
    assert_eq!(eng.inferir_slice(&[0.95, 0.91], None).unwrap(), Some(Salida::Entero(0)));
    assert_eq!(eng.inferir_slice(&[5.0, 5.0], None).unwrap(), None);
    assert_eq!(eng.explicar().unwrap().estado_decision, EstadoDecision::Abstencion);
}

#[test]
fn test_rotacion_contextual_invariante_y_cero_olvido() {
    let mut agua = Engrama::con_defecto("agua");
    agua.definir_facetas(
        Facetas::desde_pares(&[("hidrata", 1.0), ("conduce_electricidad", 1.0), ("enfria", 1.0)])
            .unwrap(),
    );
    agua.registrar_orientacion("sed", Facetas::desde_pares(&[("hidrata", 1.0)]).unwrap());
    agua.registrar_orientacion("fiebre", Facetas::desde_pares(&[("enfria", 1.0)]).unwrap());
    agua.registrar_orientacion(
        "incendio_electrico",
        Facetas::desde_pares(&[("conduce_electricidad", 1.0), ("enfria", 1.0)]).unwrap(),
    );
    agua.agregar_invariante(Invariante::nueva(
        "no_agua_en_alto_voltaje",
        "Prohibido conductor en incendio eléctrico",
        |f, ctx| {
            !(ctx == Some("incendio_electrico")
                && f.obtener("conduce_electricidad").unwrap_or(0.0) > 0.5)
        },
    ));

    agua.aprender(&Estimulo::Vacio, "beber", Some("sed")).unwrap();
    agua.aprender(&Estimulo::Vacio, "compresa_fria", Some("fiebre")).unwrap();

    assert_eq!(
        agua.inferir(&Estimulo::Vacio, Some("sed")).unwrap(),
        Some(Salida::Texto("beber".into()))
    );
    assert_eq!(
        agua.inferir(&Estimulo::Vacio, Some("fiebre")).unwrap(),
        Some(Salida::Texto("compresa_fria".into()))
    );
    assert_eq!(agua.inferir(&Estimulo::Vacio, Some("incendio_electrico")).unwrap(), None);
    let tr = agua.explicar().unwrap();
    assert!(tr.vetado);
    assert_eq!(tr.invariante_violada.as_deref(), Some("no_agua_en_alto_voltaje"));
}

#[test]
fn test_parity_n_zero_shot_y_grafos_dirigidos() {
    let mut xor_u = Engrama::con_defecto("xor");
    for (x, y) in [([0.0, 0.0], 0), ([0.0, 1.0], 1), ([1.0, 0.0], 1), ([1.0, 1.0], 0)] {
        xor_u.aprender_slice(&x, y, None).unwrap();
    }
    let mut red = RedEngramatica::nueva();
    red.agregar_modulo(xor_u);

    for seq in [
        vec![1.0, 0.0, 1.0, 1.0],
        vec![1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0],
        vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0],
    ] {
        let esperado = (seq.iter().sum::<f64>() as i64) % 2;
        assert_eq!(
            red.componer_cascada("xor", &seq, None).unwrap(),
            Some(Salida::Entero(esperado))
        );
    }

    // Grafo dirigido + veto en nodo intermedio
    let mut red_g = RedEngramatica::nueva();
    for nid in ["A", "B", "C", "D"] {
        red_g.agregar_modulo(Engrama::con_defecto(nid));
    }
    red_g.conectar("A", "B", false).unwrap();
    red_g.conectar("B", "C", false).unwrap();

    let (ok, ruta) = red_g.propagar_activacion("A", Some("C"), 1.0, 0.5, None).unwrap();
    assert!(ok);
    assert_eq!(ruta, vec!["A", "B", "C"]);

    let (ok_inv, _) = red_g.propagar_activacion("C", Some("A"), 1.0, 0.5, None).unwrap();
    assert!(!ok_inv);

    red_g
        .obtener_modulo_mut("B")
        .unwrap()
        .agregar_invariante(Invariante::nueva("bloqueo", "B bloqueado", |_, _| false));
    let (ok_veto, _) = red_g.propagar_activacion("A", Some("C"), 1.0, 0.5, None).unwrap();
    assert!(!ok_veto);
    assert!(red_g.explicar_propagacion().unwrap().nodos_vetados.contains(&"B".to_string()));
}

#[test]
fn test_consolidacion_poda_y_desempate_peso() {
    let mut cfg = ConfigEngrama::default();
    cfg.radio_resonancia = 0.5;
    cfg.max_trazos = Some(2);
    let mut eng = Engrama::nuevo("cons", cfg).unwrap();

    eng.aprender_slice(&[0.0, 0.0], 0, None).unwrap();
    eng.aprender_slice(&[0.1, 0.1], 0, None).unwrap();
    assert_eq!(eng.total_trazos(), 1);
    assert_eq!(eng.pesos_trazos(None), vec![2.0]);

    eng.aprender_slice(&[1.0, 0.0], 1, None).unwrap();
    eng.aprender_slice(&[0.0, 1.0], 1, None).unwrap();
    assert_eq!(eng.total_trazos(), 2);
    let mut pesos = eng.pesos_trazos(None);
    pesos.sort_by(|a, b| a.total_cmp(b));
    assert_eq!(pesos, vec![1.0, 2.0]);

    assert_eq!(eng.podar_memoria(2.0), 1);
    assert_eq!(eng.total_trazos(), 1);
}

#[test]
fn test_radio_adaptativo_y_resonancia_rbf_suave() {
    let mut cfg = ConfigEngrama::default();
    cfg.radio_resonancia = 2.0;
    cfg.radio_adaptativo = true;
    cfg.radio_minimo = 0.05;
    let mut eng = Engrama::nuevo("adapt", cfg).unwrap();
    eng.aprender_slice(&[0.0, 0.0], 0, None).unwrap();
    eng.aprender_slice(&[0.5, 0.5], 1, None).unwrap();
    let radios = eng.radios_trazos(None);
    assert!(radios[0] < 2.0 && radios[1] < 2.0);
    assert_eq!(eng.inferir_slice(&[0.0, 0.0], None).unwrap(), Some(Salida::Entero(0)));
    assert_eq!(eng.inferir_slice(&[0.5, 0.5], None).unwrap(), Some(Salida::Entero(1)));

    // Regresión RBF suave en el punto medio
    let mut cfg_rbf = ConfigEngrama::default();
    cfg_rbf.radio_resonancia = 0.8;
    cfg_rbf.modo_resonancia = ModoResonancia::Rbf;
    cfg_rbf.salida_continua = true;
    let mut rbf = Engrama::nuevo("rbf", cfg_rbf).unwrap();
    rbf.aprender_slice(&[0.0], 0.0f64, None).unwrap();
    rbf.aprender_slice(&[1.0], 1.0f64, None).unwrap();
    let mid = rbf.inferir_slice(&[0.5], None).unwrap().unwrap().como_f64().unwrap();
    assert_cerca(mid, 0.5, 1e-3);
    assert_eq!(rbf.explicar().unwrap().trazos_resonantes, 2);
    assert_eq!(rbf.inferir_slice(&[5.0], None).unwrap(), None);
}

#[test]
fn test_jerarquia_fractal_3_niveles_sparsity_y_consenso() {
    let mut sub_calor = Engrama::con_defecto("sub_calor");
    for (x, y) in [([0.0, 0.0], 0), ([0.0, 1.0], 0), ([1.0, 0.0], 1), ([1.0, 1.0], 1)] {
        sub_calor.aprender_slice(&x, y, None).unwrap();
    }
    let mut sub_voltaje = Engrama::con_defecto("sub_voltaje");
    for (x, y) in [([0.0, 0.0], 0), ([0.0, 1.0], 1), ([1.0, 0.0], 1), ([1.0, 1.0], 1)] {
        sub_voltaje.aprender_slice(&x, y, None).unwrap();
    }
    let mut sub_dormida = Engrama::con_defecto("sub_dormida");
    sub_dormida.aprender_slice(&[1.0, 1.0], 1, None).unwrap();

    let mut area_em = Engrama::con_defecto("area_emergencia");
    area_em.agregar_hijo(sub_calor).unwrap();
    area_em.agregar_hijo(sub_voltaje).unwrap();
    for (c, v, res) in [(0.0, 0.0, 0), (1.0, 0.0, 1), (1.0, 1.0, 2)] {
        let est = Estimulo::por_hijo(vec![
            ("sub_calor", Estimulo::desde_slice(&[c, 0.0])),
            ("sub_voltaje", Estimulo::desde_slice(&[v, 0.0])),
        ]);
        area_em.aprender(&est, res, None).unwrap();
    }

    let mut area_med = Engrama::con_defecto("area_medica");
    area_med.agregar_hijo(sub_dormida).unwrap();

    let mut raiz = Engrama::con_defecto("raiz");
    raiz.registrar_orientacion(
        "emergencia",
        Facetas::desde_pares(&[("area_emergencia", 1.0)]).unwrap(),
    );
    raiz.agregar_hijo(area_em).unwrap();
    raiz.agregar_hijo(area_med).unwrap();
    assert_eq!(raiz.contar_nodos_subarbol(), 6);

    let est_co2 = Estimulo::por_hijo(vec![(
        "area_emergencia",
        Estimulo::por_hijo(vec![
            ("sub_calor", Estimulo::desde_slice(&[1.0, 0.0])),
            ("sub_voltaje", Estimulo::desde_slice(&[1.0, 0.0])),
        ]),
    )]);
    raiz.aprender(&est_co2, "usar_co2", Some("emergencia")).unwrap();

    raiz.limpiar_traza();
    let dec = raiz.inferir(&est_co2, Some("emergencia")).unwrap();
    assert_eq!(dec, Some(Salida::Texto("usar_co2".into())));

    // Sub-árbol dormido nunca se ejecutó
    assert!(raiz.hijos[1].hijos[0].explicar().is_none());
    let tr = raiz.explicar().unwrap();
    assert_eq!(tr.hijos_despiertos.as_deref(), Some(&["area_emergencia".to_string()][..]));
    assert_eq!(tr.hijos_dormidos.as_deref(), Some(&["area_medica".to_string()][..]));
    assert_cerca(tr.sparsity_jerarquica.unwrap(), 4.0 / 6.0, 1e-6);
}

#[test]
fn test_prototipo_enriquecido_consenso_y_validaciones() {
    let mut cfg = ConfigEngrama::default();
    cfg.radio_resonancia = 0.5;
    cfg.incluir_facetas_en_prototipo = true;
    let mut eng = Engrama::nuevo("enriq", cfg).unwrap();
    eng.aprender_slice(&[1.0, 0.0, 0.0, 1.0], "A", None).unwrap();
    eng.aprender_slice(&[0.0, 1.0, 1.0, 0.0], "B", None).unwrap();
    assert_eq!(eng.inferir_slice(&[1.0, 0.0, 0.0, 1.0], None).unwrap(), Some(Salida::Texto("A".into())));
    assert_eq!(eng.inferir_slice(&[0.0, 1.0, 1.0, 0.0], None).unwrap(), Some(Salida::Texto("B".into())));

    // Validación de NaN y parámetros inválidos
    assert!(matches!(eng.inferir_slice(&[f64::NAN, 1.0], None), Err(EngramaError::ValorNoFinito(_))));
    let mut bad = ConfigEngrama::default();
    bad.radio_resonancia = -0.1;
    assert!(matches!(Engrama::nuevo("bad", bad), Err(EngramaError::RadioInvalido(_))));
}

#[test]
fn test_aprender_orientacion_descubre_facetas_relevantes() {
    let mut eng = Engrama::con_defecto("auto_orient");
    let mut ejemplos = Vec::new();
    let pares = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)];
    for k in 0..24 {
        let (a, b) = pares[k % 4];
        let ruido = ((k * 37 + 11) % 100) as f64 / 100.0;
        let f = Facetas::desde_pares(&[("constante", 1.0), ("ruido", ruido), ("f2", a), ("f3", b)])
            .unwrap();
        ejemplos.push((f, Salida::Entero(if a > b { 1 } else { 0 })));
    }
    let masc = eng.aprender_orientacion("termico", &ejemplos, 0.6).unwrap();
    assert!(masc.obtener("f2").is_some());
    assert!(masc.obtener("f3").is_some());
    assert!(masc.obtener("constante").is_none());
}

#[test]
fn test_v5_top_k_homeostasis_coseno_y_paralelo() {
    // 1) Homeostasis + top_k evita que una clase mayoritaria lejana aplaste a una minoritaria cercana
    let mut cfg = ConfigEngrama::default();
    cfg.radio_resonancia = 3.0;
    cfg.modo_resonancia = ModoResonancia::Rbf;
    cfg.incluir_facetas_en_prototipo = true;
    cfg.consolidar_prototipos = false;
    cfg.top_k_rbf = Some(3);
    cfg.homeostasis_sinaptica = true;
    let mut eng = Engrama::nuevo("homeostasis", cfg).unwrap();

    // 50 repeticiones en (0, 0) -> clase 0 (peso = 50)
    for _ in 0..50 {
        eng.aprender_slice(&[0.0, 0.0], 0, None).unwrap();
    }
    // 1 solo ejemplo en (1.5, 1.5) -> clase 1 (peso = 1)
    eng.aprender_slice(&[1.5, 1.5], 1, None).unwrap();
    assert_eq!(
        eng.inferir_slice(&[1.45, 1.45], None).unwrap(),
        Some(Salida::Entero(1))
    );

    // 2) Distancia Coseno: invariante a escala de amplitud (2x vector da distancia 0)
    let mut cfg_cos = ConfigEngrama::default();
    cfg_cos.radio_resonancia = 0.05;
    cfg_cos.metrica = MetricaDistancia::Coseno;
    cfg_cos.incluir_facetas_en_prototipo = true;
    let mut eng_cos = Engrama::nuevo("coseno", cfg_cos).unwrap();
    eng_cos.aprender_slice(&[1.0, 2.0, 3.0], "patron_A", None).unwrap();
    assert_eq!(
        eng_cos.inferir_slice(&[2.0, 4.0, 6.0], None).unwrap(),
        Some(Salida::Texto("patron_A".into()))
    );

    // 3) Inferencia paralela idéntica a inferencia secuencial
    let lote = [0.0, 0.0, 1.45, 1.45, 0.1, 0.1, 1.5, 1.5];
    let seq = eng.inferir_lote_slices(&lote, 2, None).unwrap();
    let par = eng.inferir_lote_paralelo(&lote, 2, None, 4).unwrap();
    assert_eq!(seq, par);
}

#[test]
fn test_persistencia_binaria_eng_round_trip() {
    let mut cfg = ConfigEngrama::default();
    cfg.radio_resonancia = 0.25;
    cfg.modo_resonancia = ModoResonancia::Rbf;
    cfg.metrica = MetricaDistancia::Coseno;
    cfg.top_k_rbf = Some(5);
    cfg.homeostasis_sinaptica = true;
    cfg.incluir_facetas_en_prototipo = true;

    let mut hoja = Engrama::nuevo("hoja_cos", cfg.clone()).unwrap();
    hoja.aprender_slice(&[1.0, 2.0, 3.0], 7, None).unwrap();
    hoja.aprender_slice(&[3.0, 2.0, 1.0], 9, None).unwrap();

    let mut raiz = Engrama::con_defecto("raiz_persist");
    raiz.registrar_orientacion("ctx1", Facetas::desde_pares(&[("hoja_cos", 1.0)]).unwrap());
    raiz.agregar_hijo(hoja).unwrap();
    raiz.aprender(
        &Estimulo::por_hijo(vec![("hoja_cos", Estimulo::desde_slice(&[1.0, 2.0, 3.0]))]),
        "ok_persistido",
        Some("ctx1"),
    )
    .unwrap();

    let ruta = std::env::temp_dir().join("engrama_v5_roundtrip_test.eng");
    raiz.guardar_archivo(&ruta).unwrap();
    let mut cargado = Engrama::cargar_archivo(&ruta).unwrap();
    let _ = std::fs::remove_file(&ruta);

    assert_eq!(cargado.id, "raiz_persist");
    assert_eq!(cargado.hijos.len(), 1);
    assert_eq!(cargado.hijos[0].config.metrica, MetricaDistancia::Coseno);
    assert_eq!(cargado.hijos[0].config.top_k_rbf, Some(5));
    assert!(cargado.hijos[0].config.homeostasis_sinaptica);

    let est = Estimulo::por_hijo(vec![("hoja_cos", Estimulo::desde_slice(&[2.0, 4.0, 6.0]))]);
    assert_eq!(
        cargado.inferir(&est, Some("ctx1")).unwrap(),
        Some(Salida::Texto("ok_persistido".into()))
    );
}

#[test]
fn test_v6_presets_y_bloques_config() {
    let simb = ConfigEngrama::simbolico_relacional();
    assert_eq!(simb.modo_resonancia, ModoResonancia::Estricto);
    assert!(!simb.incluir_facetas_en_prototipo);

    let rbf = ConfigEngrama::prototipico_rbf(2.5);
    assert_eq!(rbf.modo_resonancia, ModoResonancia::Rbf);
    assert_eq!(rbf.top_k_rbf, Some(7));
    assert!(rbf.homeostasis_sinaptica);
    assert!(rbf.incluir_facetas_en_prototipo);
    assert!(rbf.usar_indice_ivf);

    let rebuilt = ConfigEngrama::desde_bloques(rbf.geometria(), rbf.plasticidad(), rbf.ejecucion());
    assert_eq!(rebuilt.radio_resonancia, rbf.radio_resonancia);
    assert_eq!(rebuilt.top_k_rbf, rbf.top_k_rbf);
    assert_eq!(rebuilt.usar_indice_ivf, rbf.usar_indice_ivf);
    assert_eq!(rebuilt.umbral_ivf, rbf.umbral_ivf);

    let oc = ConfigEngrama::edge_one_class(0.5);
    assert_eq!(oc.modo_resonancia, ModoResonancia::Estricto);
    assert!(oc.incluir_facetas_en_prototipo);
}

#[test]
fn test_v6_resultado_inferencia_tres_estados() {
    let mut cfg = ConfigEngrama::prototipico_rbf(1.0);
    cfg.trazar = true;
    let mut eng = Engrama::nuevo("tres_estados", cfg).unwrap();
    eng.agregar_invariante(Invariante::nueva(
        "limite_temp",
        "Temperatura crítica > 100",
        |f, _| f.obtener("x0").unwrap_or(0.0) <= 100.0,
    ));

    eng.aprender_slice(&[10.0, 1.0], 0i64, None).unwrap();
    eng.aprender_slice(&[20.0, 2.0], 1i64, None).unwrap();

    // 1) Resonancia clara
    let r_ok = eng.inferir_slice_resultado(&[10.1, 1.0], None).unwrap();
    assert!(r_ok.es_resonante());
    assert_eq!(r_ok.salida, Some(Salida::Entero(0)));
    assert!(r_ok.confianza > 0.9);

    // 2) Abstención OOD
    let r_ood = eng.inferir_slice_resultado(&[50.0, 50.0], None).unwrap();
    assert!(r_ood.es_ood());
    assert!(r_ood.salida.is_none());
    assert_eq!(r_ood.confianza, 0.0);

    // 3) Veto ontológico
    let r_veto = eng.inferir_slice_resultado(&[150.0, 1.0], None).unwrap();
    assert!(r_veto.es_veto());
    assert!(r_veto.salida.is_none());
    assert_eq!(r_veto.confianza, 0.0);
}

#[test]
fn test_v6_ivf_paridad_exacta_euclidiana_y_coseno() {
    // Generador determinista LCG simple (sin dependencias externas)
    let mut seed: u64 = 42;
    let mut next_f64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = (seed >> 11) as f64 / ((1u64 << 53) as f64);
        bits * 2.0 - 1.0
    };

    let dim = 16usize;
    let n_train = 500usize;
    let n_test = 120usize;
    let mut x_tr = Vec::with_capacity(n_train * dim);
    let mut y_tr = Vec::with_capacity(n_train);
    for i in 0..n_train {
        let clase = (i % 5) as i64;
        let c_u = clase as usize;
        for d in 0..dim {
            let base = if d / 3 == c_u { 3.0 } else { 0.0 };
            x_tr.push(base + next_f64() * 0.4);
        }
        y_tr.push(clase);
    }
    let mut x_te = Vec::with_capacity(n_test * dim);
    for i in 0..n_test {
        for d in 0..dim {
            let base = if i < 100 {
                if d / 3 == (i % 5) { 3.0 } else { 0.0 }
            } else {
                // 20 consultas OOD puras en dirección y magnitud lejana
                if d == dim - 1 { 25.0 } else { -10.0 }
            };
            x_te.push(base + next_f64() * 0.45);
        }
    }

    for &metrica in &[MetricaDistancia::Euclidiana, MetricaDistancia::Coseno] {
        let (r_train, r_infer) = match metrica {
            MetricaDistancia::Euclidiana => (0.5, 4.5),
            MetricaDistancia::Coseno => (0.01, 0.35),
        };

        let mut cfg_ivf = ConfigEngrama::prototipico_rbf(r_train);
        cfg_ivf.metrica = metrica;
        cfg_ivf.umbral_ivf = 64;
        cfg_ivf.usar_indice_ivf = true;
        cfg_ivf.trazar = true;

        let mut cfg_lin = cfg_ivf.clone();
        cfg_lin.usar_indice_ivf = false;

        let mut eng_ivf = Engrama::nuevo("ivf", cfg_ivf).unwrap();
        let mut eng_lin = Engrama::nuevo("lin", cfg_lin).unwrap();

        for i in 0..n_train {
            let fila = &x_tr[i * dim..(i + 1) * dim];
            eng_ivf.aprender_slice(fila, y_tr[i], None).unwrap();
            eng_lin.aprender_slice(fila, y_tr[i], None).unwrap();
        }

        assert_eq!(eng_ivf.total_trazos(), eng_lin.total_trazos());
        assert!(eng_ivf.num_clusters_ivf(None) >= 4);

        // Probar RBF top_k=7, RBF completo y Estricto
        for &(modo, top_k) in &[
            (ModoResonancia::Rbf, Some(7)),
            (ModoResonancia::Rbf, None),
            (ModoResonancia::Estricto, None),
        ] {
            eng_ivf.config.modo_resonancia = modo;
            eng_ivf.config.top_k_rbf = top_k;
            eng_ivf.config.radio_resonancia = r_infer;

            eng_lin.config.modo_resonancia = modo;
            eng_lin.config.top_k_rbf = top_k;
            eng_lin.config.radio_resonancia = r_infer;

            let mut ops_ivf = 0usize;
            let mut ops_lin = 0usize;
            for i in 0..n_test {
                let fila = &x_te[i * dim..(i + 1) * dim];
                let r1 = eng_ivf.inferir_slice_resultado(fila, None).unwrap();
                let r2 = eng_lin.inferir_slice_resultado(fila, None).unwrap();
                assert_eq!(
                    r1.salida, r2.salida,
                    "Discrepancia IVF vs lineal en metrica={metrica:?} modo={modo:?} top_k={top_k:?} i={i}"
                );
                assert_eq!(r1.estado, r2.estado);

                // Verificar también poda real de comparaciones
                let _ = eng_ivf.inferir_slice(fila, None).unwrap();
                let _ = eng_lin.inferir_slice(fila, None).unwrap();
                ops_ivf += eng_ivf.explicar().unwrap().operaciones_activas;
                ops_lin += eng_lin.explicar().unwrap().operaciones_activas;
            }
            assert!(
                ops_ivf < ops_lin,
                "IVF debe podar comparaciones en metrica={metrica:?} modo={modo:?} (ivf={ops_ivf}, lin={ops_lin})"
            );
        }
    }
}

#[test]
fn test_v6_residual_extrapolacion_colas_y_compuerta_ood() {
    // Tendencia lineal + onda no lineal en el interior x in [-1.5, 1.5]
    let n = 60usize;
    let mut x_tr = Vec::with_capacity(n);
    let mut y_tr = Vec::with_capacity(n);
    for i in 0..n {
        let x = -1.5 + 3.0 * (i as f64) / ((n - 1) as f64);
        let y = 100.0 + 20.0 * x + 8.0 * (2.0 * x).sin();
        x_tr.push(x);
        y_tr.push(y);
    }

    // 1) Engrama RBF plano (sin residual): no puede extrapolar en colas
    let mut cfg_plano = ConfigEngrama::prototipico_rbf(1.5);
    cfg_plano.salida_continua = true;
    cfg_plano.modo_residual = false;
    cfg_plano.consolidar_prototipos = false;
    let mut eng_plano = Engrama::nuevo("rbf_plano", cfg_plano).unwrap();
    for i in 0..n {
        eng_plano.aprender_slice(&[x_tr[i]], y_tr[i], None).unwrap();
    }

    // 2) Engrama v6 Residual + compuerta OOD suave
    let mut cfg_res = ConfigEngrama::regresion_residual(1.5);
    cfg_res.consolidar_prototipos = false;
    let mut eng_res = Engrama::nuevo("rbf_residual", cfg_res).unwrap();
    eng_res
        .ajustar_regresion_completa(&x_tr, 1, &y_tr, 0.05, 0.2, 1e-2, None)
        .unwrap();

    // En el interior (x = 0.75), Residual captura la no-linealidad y mejora al modelo lineal puro
    let x_int: f64 = 0.75;
    let y_real_int = 100.0 + 20.0 * x_int + 8.0 * (2.0 * x_int).sin();
    let r_int = eng_res.inferir_slice_resultado(&[x_int], None).unwrap();
    let y_pred_int = r_int.salida.unwrap().como_f64().unwrap();
    let y_base_int = eng_res.modelo_base.as_ref().unwrap().predecir(&[x_int]);
    assert!(
        (y_pred_int - y_real_int).abs() < (y_base_int - y_real_int).abs(),
        "Residual debe superar al lineal puro en el interior (res={y_pred_int:.2}, base={y_base_int:.2}, real={y_real_int:.2})"
    );
    assert!(r_int.confianza > 0.8);

    // En la cola extrema (x = 3.0, muy lejos de [-1.5, 1.5]), Residual extrapola linealmente (~160)
    // y señala OOD (confianza = 0.0), mientras el RBF plano se abstiene o se queda atascado <= 130.
    let r_cola = eng_res.inferir_slice_resultado(&[3.0], None).unwrap();
    let y_cola = r_cola.salida.as_ref().unwrap().como_f64().unwrap();
    assert!(y_cola > 150.0 && y_cola < 180.0, "Cola esperada ~160-176, recibida {y_cola}");
    assert_eq!(r_cola.confianza, 0.0);
    assert!(r_cola.es_ood());

    let y_plano_cola = eng_plano.inferir_slice_resultado(&[3.0], None).unwrap();
    assert!(y_plano_cola.salida.is_none());
}

#[test]
fn test_v6_mahalanobis_colinealidad_y_efecto_parcial() {
    // Replica el escenario de colinealidad de c3:
    // 5 copias casi idénticas de x0 + 1 rasgo ortogonal x1 + 2 distractores de ruido
    let mut seed: u64 = 12345;
    let mut rand_u = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = (seed >> 11) as f64 / ((1u64 << 53) as f64);
        bits * 2.0 - 1.0
    };

    let dim = 8usize;
    let n_tr = 300usize;
    let n_te = 120usize;
    let mut gen = |n: usize| -> (Vec<f64>, Vec<f64>) {
        let mut x = Vec::with_capacity(n * dim);
        let mut y = Vec::with_capacity(n);
        for _ in 0..n {
            let x0 = rand_u() * 2.0;
            let x1 = rand_u() * 2.0;
            // 5 columnas colineales de x0
            for _ in 0..5 {
                x.push(x0 + rand_u() * 0.05);
            }
            // 1 columna ortogonal x1 + 2 distractores
            x.push(x1);
            x.push(rand_u() * 2.0);
            x.push(rand_u() * 2.0);
            // Señal: tendencia lineal + interacción no lineal x0 * x1
            y.push(50.0 + 3.0 * x0 + 3.0 * x1 + 2.5 * x0 * x1);
        }
        (x, y)
    };

    let (x_tr, y_tr) = gen(n_tr);
    let (x_te, y_te) = gen(n_te);

    let r2 = |preds: &[f64], real: &[f64]| -> f64 {
        let mean = real.iter().sum::<f64>() / (real.len() as f64);
        let ss_tot: f64 = real.iter().map(|&v| (v - mean).powi(2)).sum();
        let ss_res: f64 = real.iter().zip(preds.iter()).map(|(&r, &p)| (r - p).powi(2)).sum();
        1.0 - ss_res / ss_tot
    };

    // 1) Engrama v5 plano (sin Mahalanobis ni Residual)
    let mut cfg_v5 = ConfigEngrama::prototipico_rbf(8.0);
    cfg_v5.salida_continua = true;
    cfg_v5.top_k_rbf = Some(15);
    cfg_v5.consolidar_prototipos = false;
    let mut eng_v5 = Engrama::nuevo("v5_colineal", cfg_v5).unwrap();
    for i in 0..n_tr {
        eng_v5
            .aprender_slice(&x_tr[i * dim..(i + 1) * dim], y_tr[i], None)
            .unwrap();
    }
    let preds_v5: Vec<f64> = (0..n_te)
        .map(|i| {
            eng_v5
                .inferir_slice(&x_te[i * dim..(i + 1) * dim], None)
                .unwrap()
                .and_then(|s| s.como_f64())
                .unwrap_or(50.0)
        })
        .collect();

    // 2) Engrama v6 Residual + Mahalanobis + Compuerta OOD
    let mut cfg_v6 = ConfigEngrama::regresion_residual(8.0);
    cfg_v6.top_k_rbf = Some(15);
    cfg_v6.consolidar_prototipos = false;
    let mut eng_v6 = Engrama::nuevo("v6_mahalanobis_res", cfg_v6).unwrap();
    eng_v6
        .ajustar_regresion_completa(&x_tr, dim, &y_tr, 0.05, 0.15, 1.0, None)
        .unwrap();

    let preds_ridge: Vec<f64> = (0..n_te)
        .map(|i| {
            eng_v6
                .modelo_base
                .as_ref()
                .unwrap()
                .predecir(&x_te[i * dim..(i + 1) * dim])
        })
        .collect();
    let preds_v6: Vec<f64> = (0..n_te)
        .map(|i| {
            eng_v6
                .inferir_slice_resultado(&x_te[i * dim..(i + 1) * dim], None)
                .unwrap()
                .salida
                .unwrap()
                .como_f64()
                .unwrap()
        })
        .collect();

    let r2_v5 = r2(&preds_v5, &y_te);
    let r2_ridge = r2(&preds_ridge, &y_te);
    let r2_v6 = r2(&preds_v6, &y_te);

    assert!(
        r2_v6 > 0.96 && r2_v6 > r2_v5 + 0.05,
        "v6 Residual+Mahalanobis debe superar holgadamente a v5 plano (v6={r2_v6:.4}, v5={r2_v5:.4})"
    );
    assert!(
        r2_v6 > r2_ridge + 0.10,
        "v6 Residual+Mahalanobis debe superar a Ridge puro en señal no lineal (v6={r2_v6:.4}, ridge={r2_ridge:.4})"
    );
}

#[test]
fn test_v6_persistencia_eng_v2_mahalanobis_y_residual() {
    let dim = 3usize;
    let mut x_tr = Vec::new();
    let mut y_tr = Vec::new();
    for i in 0..40 {
        let a = -1.5 + 3.0 * (i as f64) / 39.0;
        let b = ((i % 7) as f64 - 3.0) * 0.4;
        x_tr.extend_from_slice(&[a, a * 1.01, b]);
        y_tr.push(80.0 + 15.0 * a - 5.0 * b + 4.0 * (a * b));
    }

    let mut cfg = ConfigEngrama::regresion_residual(4.0);
    cfg.escala_ood = 0.25;
    cfg.ivf_n_probe = Some(4);
    cfg.consolidar_prototipos = false;
    let mut eng = Engrama::nuevo("persist_v6_full", cfg).unwrap();
    eng.ajustar_regresion_completa(&x_tr, dim, &y_tr, 0.05, 0.2, 1.0, None)
        .unwrap();

    let ruta = std::env::temp_dir().join("engrama_v6_roundtrip_mah_res.eng");
    eng.guardar_archivo(&ruta).unwrap();
    let cargado = Engrama::cargar_archivo(&ruta).unwrap();
    let _ = std::fs::remove_file(&ruta);

    assert!(cargado.proyector.is_some());
    assert!(cargado.modelo_base.is_some());
    assert!(cargado.config.modo_residual);
    assert!((cargado.config.escala_ood - 0.25).abs() < 1e-12);
    assert_eq!(cargado.config.ivf_n_probe, Some(4));

    // Paridad exacta en interior y en cola extrema OOD
    for q in &[vec![0.4, 0.41, 0.2], vec![5.0, 5.05, -2.0]] {
        let r1 = eng.inferir_slice_resultado(q, None).unwrap();
        let r2 = cargado.inferir_slice_resultado(q, None).unwrap();
        let y1 = r1.salida.unwrap().como_f64().unwrap();
        let y2 = r2.salida.unwrap().como_f64().unwrap();
        assert!((y1 - y2).abs() < 1e-12, "y1={y1} vs y2={y2}");
        assert!((r1.confianza - r2.confianza).abs() < 1e-12);
        assert_eq!(r1.estado, r2.estado);
    }
}




