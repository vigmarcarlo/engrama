use std::path::PathBuf;

use engrama_core::{
    crc32_ieee, deserializar_v3_bytes, fusionar_facetas_welford, serializar_v3_bytes,
    ConfigEngrama, ConfigMultifaceta, Engrama, EngramaError, EstadoDecision, Estimulo, FacetaModal,
    MotorMultifaceta, PrecisionModal, Salida, FLAG_ESQUEMA_CONSOLIDADO, FLAG_IVF_INDEXADO,
    FLAG_MULTIFACETA, HEADER_V3_BYTES, VERSION_V3,
};

fn archivo_temporal(nombre: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("engrama_v07_test_{}_{}.eng", std::process::id(), nombre));
    p
}

#[test]
fn test_welford_paralelo_exacto_cholesky_y_diagonal() {
    // 1. Baja dimensión (D = 3 <= 128) -> CholeskyCompleta
    let muestras_a: Vec<[f32; 3]> = vec![
        [1.0, 2.0, -1.0],
        [1.5, 2.4, -0.5],
        [0.8, 1.9, -1.2],
        [1.2, 2.1, -0.9],
    ];
    let muestras_b: Vec<[f32; 3]> = vec![
        [2.1, 3.0, 0.2],
        [1.9, 2.8, 0.0],
        [2.3, 3.2, 0.4],
    ];

    let lambda = 0.1f32;
    let mut fa = FacetaModal::nueva(0, &muestras_a[0], 1.0, lambda, 128).unwrap();
    for m in &muestras_a[1..] {
        fa.actualizar_online(m, lambda).unwrap();
    }
    let mut fb = FacetaModal::nueva(0, &muestras_b[0], 1.0, lambda, 128).unwrap();
    for m in &muestras_b[1..] {
        fb.actualizar_online(m, lambda).unwrap();
    }

    assert!(!fa.precision.es_diagonal());
    assert!(!fb.precision.es_diagonal());

    let fab = fusionar_facetas_welford(&fa, &fb, lambda);
    assert_eq!(fab.n_muestras, 7);

    // Calcular ground-truth batch sobre A U B
    let todas: Vec<[f32; 3]> = muestras_a.iter().chain(muestras_b.iter()).copied().collect();
    let n = todas.len() as f64;
    let mut mu_gt = [0.0f64; 3];
    for x in &todas {
        for i in 0..3 {
            mu_gt[i] += x[i] as f64 / n;
        }
    }
    let mut cov_gt = [[0.0f64; 3]; 3];
    for x in &todas {
        for i in 0..3 {
            for j in 0..3 {
                cov_gt[i][j] += ((x[i] as f64) - mu_gt[i]) * ((x[j] as f64) - mu_gt[j]) / n;
            }
        }
    }

    for i in 0..3 {
        assert!(
            (fab.centroide[i] as f64 - mu_gt[i]).abs() < 1e-5,
            "media[{i}] difiere: {} vs {}",
            fab.centroide[i],
            mu_gt[i]
        );
    }

    if let PrecisionModal::CholeskyCompleta { covarianza, .. } = &fab.precision {
        let mut idx = 0;
        for i in 0..3 {
            for j in 0..=i {
                assert!(
                    (covarianza[idx] as f64 - cov_gt[i][j]).abs() < 1e-5,
                    "cov[{i},{j}] difiere: {} vs {}",
                    covarianza[idx],
                    cov_gt[i][j]
                );
                idx += 1;
            }
        }
    } else {
        panic!("se esperaba CholeskyCompleta para D = 3");
    }

    // 2. Alta dimensión (D = 256 > 128) -> Diagonal
    let v1 = vec![1.0f32; 256];
    let v2 = vec![3.0f32; 256];
    let f1 = FacetaModal::nueva(2, &v1, 1.0, lambda, 128).unwrap();
    let f2 = FacetaModal::nueva(2, &v2, 1.0, lambda, 128).unwrap();
    assert!(f1.precision.es_diagonal());
    let f12 = fusionar_facetas_welford(&f1, &f2, lambda);
    assert!(f12.precision.es_diagonal());
    assert_eq!(f12.n_muestras, 2);
    assert!((f12.centroide[0] - 2.0).abs() < 1e-5);
    if let PrecisionModal::Diagonal { varianza, inv_varianza } = &f12.precision {
        assert!((varianza[0] - 1.0).abs() < 1e-5);
        assert!((inv_varianza[0] - 1.0 / (1.0 + lambda)).abs() < 1e-5);
    } else {
        panic!("se esperaba Diagonal para D = 256");
    }
}

#[test]
fn test_multifaceta_caida_sensorial_y_explicar() {
    let mut motor = MotorMultifaceta::nuevo(ConfigMultifaceta {
        lambda_reg: 0.25,
        umbral_ood: 0.15,
        ..ConfigMultifaceta::default()
    });

    // Clase 0: Visual=[1,0,0,0], Tabular=[10, 0]
    // Clase 1: Visual=[0,1,0,0], Tabular=[0, 10]
    motor
        .aprender(0, &[(0, &[1.0, 0.0, 0.0, 0.0]), (1, &[10.0, 0.0])])
        .unwrap();
    motor
        .aprender(1, &[(0, &[0.0, 1.0, 0.0, 0.0]), (1, &[0.0, 10.0])])
        .unwrap();

    // 1. Consulta multimodal completa
    let r_full = motor.inferir(&[(0, &[0.95, 0.05, 0.0, 0.0]), (1, &[9.8, 0.1])]);
    assert_eq!(r_full.clase_id, Some(0));
    assert!(!r_full.es_ood);
    assert!(r_full.traza.modalidades_ausentes.is_empty());
    let suma_alfa: f32 = r_full.traza.pesos_alfa_efectivos.iter().map(|(_, a)| a).sum();
    assert!((suma_alfa - 1.0).abs() < 1e-5);

    // 2. Caída completa (zeros) de la modalidad 0 (Visual) -> debe clasificar por modalidad 1
    let r_drop0 = motor.inferir(&[(0, &[0.0, 0.0, 0.0, 0.0]), (1, &[0.1, 9.9])]);
    assert_eq!(r_drop0.clase_id, Some(1));
    assert!(!r_drop0.es_ood);
    assert_eq!(r_drop0.traza.modalidades_ausentes, vec![0]);
    assert_eq!(r_drop0.traza.pesos_alfa_efectivos.len(), 1);
    assert_eq!(r_drop0.traza.pesos_alfa_efectivos[0].0, 1);
    assert!((r_drop0.traza.pesos_alfa_efectivos[0].1 - 1.0).abs() < 1e-5);
    assert!(motor.explicar().unwrap().resumen_texto().contains("ausentes=[0]"));

    // 3. Caída total de todas las modalidades -> Abstención + OOD
    let r_all_zero = motor.inferir(&[(0, &[0.0; 4]), (1, &[0.0; 2])]);
    assert_eq!(r_all_zero.clase_id, None);
    assert!(r_all_zero.es_ood);
    assert_eq!(r_all_zero.traza.estado, EstadoDecision::Abstencion);
}

#[test]
fn test_consolidacion_nocturna_compresion_y_precision() {
    let mut motor = MotorMultifaceta::nuevo(ConfigMultifaceta {
        lambda_reg: 0.5,
        usar_ivf: true,
        ivf_max_celdas: 8,
        ..ConfigMultifaceta::default()
    });

    // Insertar 30 prototipos episódicos redundantes por clase (3 clases = 90 prototipos)
    let mut ids_c0 = Vec::new();
    for i in 0..30 {
        let eps = (i as f32 - 15.0) * 0.01;
        let id0 = motor
            .aprender(0, &[(0, &[1.0 + eps, 0.0 - eps, 0.2, 0.1])])
            .unwrap();
        ids_c0.push(id0);
        motor
            .aprender(1, &[(0, &[0.0 + eps, 1.0 + eps, 0.1, 0.2])])
            .unwrap();
        motor
            .aprender(2, &[(0, &[-1.0 + eps, -1.0 - eps, 0.3, -0.1])])
            .unwrap();
    }
    motor.conectar_grafo(ids_c0[0], ids_c0[1], 1, 0.9);
    assert_eq!(motor.num_engramas(), 90);

    let resumen = motor.consolidar_memoria(1.5, 2);
    assert_eq!(resumen.engramas_antes, 90);
    assert!(
        resumen.tasa_compresion >= 0.60,
        "se esperaba compresión >= 60%, obtenida: {:.1}%",
        resumen.tasa_compresion * 100.0
    );
    assert!(motor.num_consolidados() > 0);

    // Verificar que la clasificación tras consolidar sigue siendo 100% exacta
    let r0 = motor.inferir(&[(0, &[1.02, -0.01, 0.2, 0.1])]);
    let r1 = motor.inferir(&[(0, &[0.01, 0.98, 0.1, 0.2])]);
    let r2 = motor.inferir(&[(0, &[-0.99, -1.02, 0.3, -0.1])]);
    assert_eq!(r0.clase_id, Some(0));
    assert_eq!(r1.clase_id, Some(1));
    assert_eq!(r2.clase_id, Some(2));
    assert!(r0.traza.es_esquema_consolidado);
}

#[test]
fn test_serializacion_v3_roundtrip_y_corrupcion_crc32() {
    // Verificar vector de prueba estándar de CRC32 IEEE ("123456789" -> 0xCBF43926)
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

    let mut motor = MotorMultifaceta::nuevo(ConfigMultifaceta::default());
    for i in 0..10 {
        let e = i as f32 * 0.01;
        motor
            .aprender(0, &[(0, &[1.0 + e, 0.0, 0.5]), (1, &[0.2, 0.8 + e])])
            .unwrap();
    }
    motor.consolidar_memoria(1.5, 2);

    let mut bytes = serializar_v3_bytes(&motor);
    assert!(bytes.len() > HEADER_V3_BYTES);

    // Round-trip válido en memoria y en disco
    let (hdr, cargado) = deserializar_v3_bytes(&bytes).unwrap();
    assert_eq!(hdr.version, VERSION_V3);
    assert_ne!(hdr.flags & FLAG_MULTIFACETA, 0);
    assert_ne!(hdr.flags & FLAG_IVF_INDEXADO, 0);
    assert_ne!(hdr.flags & FLAG_ESQUEMA_CONSOLIDADO, 0);
    assert_eq!(cargado.num_engramas(), motor.num_engramas());

    let ruta = archivo_temporal("roundtrip_v3");
    motor.guardar_v3(&ruta).unwrap();
    let cargado_disco = MotorMultifaceta::cargar_archivo(&ruta).unwrap();
    assert_eq!(cargado_disco.num_engramas(), motor.num_engramas());
    let _ = std::fs::remove_file(&ruta);

    // Corrupción simulada de 1 bit en el payload -> debe fallar con CorrupcionDatos
    let pos = HEADER_V3_BYTES + 5;
    bytes[pos] ^= 0x01;
    let err = deserializar_v3_bytes(&bytes).unwrap_err();
    assert!(
        matches!(err, EngramaError::CorrupcionDatos(_)),
        "se esperaba CorrupcionDatos, recibido: {err:?}"
    );
}

#[test]
fn test_retrocompatibilidad_eng_v2_a_v3() {
    // 1. Crear y guardar un Engrama real v0.6 en formato .eng v2 (MAGIC = b"ENGR", version = 2)
    let mut cfg = ConfigEngrama::default();
    cfg.radio_resonancia = 2.0;
    let mut eng_v2 = Engrama::nuevo("legacy_v2", cfg).unwrap();
    eng_v2
        .aprender(&Estimulo::desde_slice(&[1.0, 0.0, 0.0]), Salida::Entero(0), None)
        .unwrap();
    eng_v2
        .aprender(&Estimulo::desde_slice(&[0.0, 1.0, 0.0]), Salida::Entero(1), None)
        .unwrap();
    eng_v2
        .aprender(&Estimulo::desde_slice(&[0.0, 0.0, 1.0]), Salida::Entero(2), None)
        .unwrap();

    let ruta_v2 = archivo_temporal("legacy_v2");
    eng_v2.guardar_archivo(&ruta_v2).unwrap();

    // 2. Cargar archivo v2 directamente desde MotorMultifaceta::cargar_archivo (promoción automática)
    let mut motor_promovido = MotorMultifaceta::cargar_archivo(&ruta_v2).unwrap();
    assert_eq!(motor_promovido.num_engramas(), 3);

    // Verificar inferencia sobre cada prototipo promovido con perturbación de ruido
    let pruebas: Vec<(u32, Vec<f32>)> = motor_promovido
        .engramas()
        .iter()
        .map(|e| {
            let mut q = e.facetas[0].centroide.clone();
            q[0] += 0.01;
            (e.clase_id, q)
        })
        .collect();
    for (clase_esperada, q) in &pruebas {
        let res = motor_promovido.inferir(&[(0, q.as_slice())]);
        assert_eq!(res.clase_id, Some(*clase_esperada));
        assert!(!res.es_ood);
    }

    // 3. Guardar como v3 y recargar
    let ruta_v3 = archivo_temporal("promovido_v3");
    motor_promovido.guardar_v3(&ruta_v3).unwrap();
    let recargado = MotorMultifaceta::cargar_archivo(&ruta_v3).unwrap();
    assert_eq!(recargado.num_engramas(), 3);

    let _ = std::fs::remove_file(&ruta_v2);
    let _ = std::fs::remove_file(&ruta_v3);
}
