use engrama_core::{
    deserializar_v3_bytes, serializar_v3_bytes, ConfigMultifaceta, EstadoDecision, Facetas,
    Invariante, MotorMultifaceta, PrecisionModal, SenalModulatoria, FLAG_BANCOS_PRECISION,
};

#[test]
fn test_hook1_veto_ontologico_cortocircuito_en_inferir_modulado() {
    let mut motor = MotorMultifaceta::nuevo(ConfigMultifaceta::default());
    motor
        .aprender(0, &[(0, &[1.0, 0.0, 0.0])])
        .unwrap();
    motor.invariantes.agregar(Invariante::nueva(
        "limite_temperatura",
        "bloquea lecturas por encima de 100 grados",
        |f, _| f.obtener("temp").map(|t| t <= 100.0).unwrap_or(true),
    ));

    // Caso válido -> pasa invariante y clasifica normalmente
    let f_ok = Facetas::desde_pares(&[("temp", 60.0)]).unwrap();
    let r_ok = motor.inferir_modulado(&[(0, &[0.99, 0.01, 0.0])], Some(&f_ok), None);
    assert_eq!(r_ok.clase_id, Some(0));
    assert!(r_ok.traza.veto_ontologico.is_none());

    // Caso que viola la invariante -> veto ontológico inmediato en cortocircuito
    let f_bad = Facetas::desde_pares(&[("temp", 150.0)]).unwrap();
    let senal = SenalModulatoria {
        contexto_id: 7,
        ..SenalModulatoria::default()
    };
    let r_veto = motor.inferir_modulado(&[(0, &[1.0, 0.0, 0.0])], Some(&f_bad), Some(&senal));
    assert_eq!(r_veto.clase_id, None);
    assert!(r_veto.es_ood);
    assert_eq!(r_veto.traza.estado, EstadoDecision::VetoOntologico);
    assert_eq!(
        r_veto.traza.veto_ontologico.as_deref(),
        Some("limite_temperatura")
    );
    assert_eq!(r_veto.traza.contexto_id, Some(7));
    assert!(motor
        .explicar()
        .unwrap()
        .resumen_texto()
        .contains("veto=\"limite_temperatura\""));
}

#[test]
fn test_hook1_cambio_perspectiva_y_propagacion_grafo_sin_duplicar_trazos() {
    let mut motor = MotorMultifaceta::nuevo(ConfigMultifaceta {
        lambda_reg: 0.25,
        umbral_ood: 0.1,
        ..ConfigMultifaceta::default()
    });

    // Dos engramas en dos modalidades:
    // Clase 0 coincide en Modalidad 0 ([1,0]) pero difiere en Modalidad 1 ([0,1])
    // Clase 1 difiere en Modalidad 0 ([0,1]) pero coincide en Modalidad 1 ([1,0])
    let id0 = motor
        .aprender(0, &[(0, &[1.0, 0.0]), (1, &[0.0, 1.0])])
        .unwrap();
    let id1 = motor
        .aprender(1, &[(0, &[0.0, 1.0]), (1, &[1.0, 0.0])])
        .unwrap();
    assert_eq!(motor.num_engramas(), 2);

    // Consulta ambigua: coincide en M0 con Clase 0 y en M1 con Clase 1
    let q = [(0u8, &[1.0f32, 0.0][..]), (1u8, &[1.0f32, 0.0][..])];

    // Perspectiva A (ctx 10): prioriza Modalidad 0 -> gana Clase 0
    let senal_a = SenalModulatoria {
        contexto_id: 10,
        ganancia_modal: vec![(0, 1.0), (1, 0.0)],
        ..SenalModulatoria::default()
    };
    let ra = motor.inferir_modulado(&q, None, Some(&senal_a));
    assert_eq!(ra.clase_id, Some(0));
    assert_eq!(ra.traza.contexto_id, Some(10));

    // Perspectiva B (ctx 20): prioriza Modalidad 1 -> gana Clase 1 (sin duplicar trazos!)
    let senal_b = SenalModulatoria {
        contexto_id: 20,
        ganancia_modal: vec![(0, 0.0), (1, 1.0)],
        ..SenalModulatoria::default()
    };
    let rb = motor.inferir_modulado(&q, None, Some(&senal_b));
    assert_eq!(rb.clase_id, Some(1));
    assert_eq!(rb.traza.contexto_id, Some(20));
    assert_eq!(motor.num_engramas(), 2);

    // Propagación asociativa de 1 salto en `vecinos_grafo`:
    // Conectar id0 -> id1 con fuerza 1.0 y consultar cerca de id0 pero con priming ligero
    let id2 = motor
        .aprender(2, &[(0, &[0.7, 0.7]), (1, &[0.7, 0.7])])
        .unwrap();
    motor.conectar_grafo(id0, id2, 1, 1.0);
    let _ = id1;
    let r_grafo = motor.inferir_modulado(
        &[(0, &[0.85, 0.52]), (1, &[0.52, 0.85])],
        None,
        Some(&SenalModulatoria {
            contexto_id: 30,
            priming_clases: vec![(2, 0.1)],
            ..SenalModulatoria::default()
        }),
    );
    assert_eq!(r_grafo.clase_id, Some(2));
    assert!(
        r_grafo.traza.contribucion_grafo > 0.0,
        "se esperaba contribución positiva de 1 salto de grafo: {:?}",
        r_grafo.traza
    );
}

#[test]
fn test_hook2_banco_compartido_ahorro_memoria_y_roundtrip_v3() {
    let dim = 64usize; // CholeskyCompleta empaquetada = 64*65/2 * 2 * 4B = 16,640 B por faceta
    let n_engramas = 50usize;

    // 1. Sin banco compartido: cada engrama almacena su propia CholeskyCompleta
    let mut motor_sin_banco = MotorMultifaceta::nuevo(ConfigMultifaceta {
        umbral_cholesky: 128,
        ..ConfigMultifaceta::default()
    });
    for i in 0..n_engramas {
        let mut v = vec![0.0f32; dim];
        v[i % dim] = 1.0;
        motor_sin_banco.aprender((i % 5) as u32, &[(0, &v)]).unwrap();
    }
    let mem_sin_banco = motor_sin_banco.memoria_precision_bytes();

    // 2. Con banco compartido: 1 sola CholeskyCompleta en `bancos_precision` + 50 referencias ligeras
    let mut motor_con_banco = MotorMultifaceta::nuevo(ConfigMultifaceta {
        umbral_cholesky: 128,
        ..ConfigMultifaceta::default()
    });
    let banco_id = motor_con_banco.registrar_banco_precision(PrecisionModal::nueva_inicial(
        dim,
        0.25,
        128,
    ));
    for i in 0..n_engramas {
        let mut v = vec![0.0f32; dim];
        v[i % dim] = 1.0;
        motor_con_banco
            .aprender_con_banco((i % 5) as u32, &[(0, &v)], &[(0, banco_id, 1.0)])
            .unwrap();
    }
    let mem_con_banco = motor_con_banco.memoria_precision_bytes();
    let ahorro = 1.0 - (mem_con_banco as f64 / mem_sin_banco as f64);
    assert!(
        ahorro > 0.95,
        "se esperaba ahorro > 95% en matrices de precisión, obtenido: {:.2}% ({mem_con_banco} vs {mem_sin_banco})",
        ahorro * 100.0
    );

    // 3. Roundtrip binario .eng v3 con CRC32 y flag FLAG_BANCOS_PRECISION
    let bytes = serializar_v3_bytes(&motor_con_banco);
    let (hdr, mut cargado) = deserializar_v3_bytes(&bytes).unwrap();
    assert_ne!(hdr.flags & FLAG_BANCOS_PRECISION, 0);
    assert_eq!(cargado.bancos_precision().len(), 1);
    assert_eq!(cargado.memoria_precision_bytes(), mem_con_banco);

    let mut q = vec![0.0f32; dim];
    q[3] = 1.0;
    let res = cargado.inferir(&[(0, &q)]);
    assert_eq!(res.clase_id, Some(3));
    assert!(!res.es_ood);
}

