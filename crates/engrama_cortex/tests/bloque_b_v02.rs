use engrama_cortex::{
    CapaV2Dispersa, ConfigEnrutamiento, ConfigV2Dispersa, EnrutamientoGeometrico, MapaActivacion,
    MapaDisperso, ModoPooling, ModoSpm, PiramideEspacial, PoolEspacial,
};

#[test]
fn test_kwta_sparsity_real_mayor_96_por_ciento() {
    let alto = 6;
    let ancho = 6;
    let canales = 1024;
    let mut datos = vec![0.0f32; alto * ancho * canales];
    for i in 0..datos.len() {
        datos[i] = ((i * 37) % 1000) as f32 / 1000.0 + 0.01;
    }
    let mapa = MapaActivacion {
        alto,
        ancho,
        canales,
        datos,
    };

    let sp = MapaDisperso::desde_kwta(&mapa, 24);
    assert!(
        sp.sparsity() > 0.96,
        "se esperaba sparsity > 96%, obtenida: {:.2}%",
        sp.sparsity() * 100.0
    );
    for y in 0..alto {
        for x in 0..ancho {
            assert_eq!(sp.celda(y, x).len(), 24);
        }
    }
}

#[test]
fn test_capa_v2_dispersa_kmeans_polaridad_dual_y_pooling_hibrido() {
    let alto = 8;
    let ancho = 8;
    let canales = 64;

    // Construir 6 mapas sintéticos con patrones espaciales repetibles
    let mut mapas = Vec::new();
    for img_id in 0..6usize {
        let mut datos = vec![0.0f32; alto * ancho * canales];
        for y in 0..alto {
            for x in 0..ancho {
                let base = (y * ancho + x) * canales;
                let ch1 = (y * 3 + x + img_id) % canales;
                let ch2 = (ch1 + 7) % canales;
                datos[base + ch1] = 1.0;
                datos[base + ch2] = 0.6;
            }
        }
        mapas.push(MapaActivacion {
            alto,
            ancho,
            canales,
            datos,
        });
    }

    let cfg = ConfigV2Dispersa {
        k_wta: 16,
        tamano_p2: 3,
        paso: 1,
        dilatacion: 1,
        num_centroides: 16,
        tau_fondo: 1e-3,
        tau_activacion: 0.05,
        iteraciones_kmeans: 5,
        polaridad_dual: true,
        usar_softhebb: false,
        ..ConfigV2Dispersa::default()
    };

    let mut v2 = CapaV2Dispersa::nueva(canales, cfg);
    let muestra = v2.muestrear_superparches(&mapas, 128);
    assert!(!muestra.is_empty());
    v2.entrenar_diccionario(&muestra, 2);
    assert_eq!(v2.canales_salida(), 32); // 16 * 2 polaridad dual

    let (mapa_v2, stats) = v2.transformar(&mapas[0]);
    assert_eq!(mapa_v2.alto, 6); // 8 - 3 + 1
    assert_eq!(mapa_v2.ancho, 6);
    assert_eq!(mapa_v2.canales, 32);
    assert!(stats.parches_totales == 36);

    // Verificar pooling híbrido Max + L2 exacto sobre ventana 2x2
    let (pooled, _) = v2.transformar_con_pool_hibrido(&mapas[0]);
    assert_eq!(pooled.alto, 3);
    assert_eq!(pooled.ancho, 3);
    assert_eq!(pooled.canales, 32);

    // Verificar fórmula exacta de ModoPooling::HibridoMaxL2 en un mapa 2x2x1 conocido
    let mapa_simple = MapaActivacion {
        alto: 2,
        ancho: 2,
        canales: 1,
        datos: vec![3.0, 4.0, 0.0, 0.0],
    };
    let pool = PoolEspacial {
        ventana: 2,
        paso: 2,
        modo: ModoPooling::HibridoMaxL2,
    };
    let res_pool = pool.aplicar(&mapa_simple);
    // max = 4.0, sqrt(3^2 + 4^2) = 5.0 -> 0.5*4 + 0.5*5 = 4.5
    assert!((res_pool.datos[0] - 4.5).abs() < 1e-5);

    // Verificar fusión piramidal multi-capa SPM(V1) + SPM(V2)
    let spm = PiramideEspacial {
        niveles: vec![1, 2],
        modo: ModoSpm::Promedio,
        normalizar_l2: true,
    };
    let desc = spm.fusionar_multicapa_f32(&mapas[0], &spm, &pooled, 1.0);
    assert_eq!(desc.len(), 5 * (64 + 32));
}

#[test]
fn test_enrutamiento_geometrico_consenso_y_anomalia_estructural_ood() {
    // 2 clases, mapa V2 6x6 con 4 canales:
    // Clase 0: parte ch=0 arriba-izquierda (y=1,x=1), parte ch=1 abajo-derecha (y=4,x=4)
    // Clase 1: parte ch=2 arriba-derecha (y=1,x=4), parte ch=3 abajo-izquierda (y=4,x=1)
    let crear_mapa = |pares: &[(usize, usize, usize)]| {
        let mut datos = vec![0.0f32; 6 * 6 * 4];
        for &(y, x, ch) in pares {
            datos[(y * 6 + x) * 4 + ch] = 1.0;
        }
        MapaActivacion {
            alto: 6,
            ancho: 6,
            canales: 4,
            datos,
        }
    };

    let m_c0 = crear_mapa(&[(1, 1, 0), (4, 4, 1)]);
    let m_c1 = crear_mapa(&[(1, 4, 2), (4, 1, 3)]);

    let mut router = EnrutamientoGeometrico::nuevo(
        2,
        4,
        ConfigEnrutamiento {
            sigma_max: 0.15,
            beta_consenso: 0.25,
            umbral_voto: 0.05,
        },
    );
    router.ajustar(&[m_c0.clone(), m_c1.clone()], &[0, 1]);

    // 1. Configuración coherente de Clase 0 -> dispersión ~ 0, sin anomalía estructural
    let res_ok = router.evaluar(&m_c0);
    assert_eq!(res_ok.mejor_clase_geo, 0);
    assert!(!res_ok.anomalia_estructural);
    assert!(res_ok.min_dispersion < 1e-4);
    assert!(res_ok.puntajes_consenso[0] > 0.99);
    assert!(res_ok.explicar().contains("anomalia_estructural=false"));

    // 2. Configuración estructuralmente rota (partes de Clase 0 en esquinas invertidas) -> OOD
    let m_roto = crear_mapa(&[(4, 4, 0), (1, 1, 1)]);
    let res_ood = router.evaluar(&m_roto);
    assert!(
        res_ood.anomalia_estructural,
        "se esperaba anomalía estructural OOD, min_sigma={}",
        res_ood.min_dispersion
    );
    assert!(res_ood.puntajes_consenso[0] < 0.2);

    // 3. Modulación de logits
    let logits_mod = router.modular_logits(&[0.5, 0.5], &res_ok);
    assert!(logits_mod[0] > logits_mod[1]);
}
