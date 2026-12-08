use engrama_core::{ConfigMultifaceta, MotorMultifaceta};
use engrama_cortex::{
    CapaV1, CapaV2Dispersa, ConfigCortex, ConfigEnrutamiento, ConfigParche, ConfigV1,
    ConfigV2Dispersa, EngramaCortex, EnrutamientoGeometrico, Imagen2D, MapaActivacion,
    MapaDisperso, ModoActivacion, ModoSpm, PiramideEspacial,
};

#[test]
fn test_hooks_3_y_4_modulacion_v1_v2_spm_y_priming_canales() {
    // 1. CapaV1::transformar_modulado sin mutar `self.utilidades`
    let img = Imagen2D::nueva(12, 12, 1, vec![0.5; 144]);
    let cfg_p = ConfigParche {
        tamano_k: 4,
        paso: 2,
        tau_fondo: 0.0,
        epsilon_lcn: 1e-4,
    };
    let mut v1 = CapaV1::nueva(ConfigV1 {
        max_prototipos: 4,
        tamano_k: 4,
        canales: 1,
        modo: ModoActivacion::SoftThreshold { tau: -1.0 },
        ..ConfigV1::default()
    });
    v1.entrenar_diccionario(&[vec![0.25; 16]], 1);
    let util_antes = v1.utilidades.clone();
    let (m_base, _) = v1.transformar(&img, &cfg_p);
    let (m_mod, _) = v1.transformar_modulado(&img, &cfg_p, Some(&[0.0, 1.0, 1.0, 1.0]), None);
    assert_eq!(v1.utilidades, util_antes, "transformar_modulado no debe mutar utilidades");
    assert_eq!(m_mod.alto, m_base.alto);
    assert_eq!(m_mod.celda(0, 0)[0], 0.0);

    // 2. CapaV2Dispersa::proyectar_modulado sobre CSR MapaDisperso
    let mapa_v1 = MapaActivacion {
        alto: 5,
        ancho: 5,
        canales: 8,
        datos: (0..(5 * 5 * 8)).map(|i| ((i % 7) as f32 + 0.2) * 0.1).collect(),
    };
    let mut v2 = CapaV2Dispersa::nueva(
        8,
        ConfigV2Dispersa {
            k_wta: 4,
            tamano_p2: 3,
            num_centroides: 4,
            ..ConfigV2Dispersa::default()
        },
    );
    let muestra = v2.muestrear_superparches(&[mapa_v1.clone()], 16);
    v2.entrenar_diccionario(&muestra, 1);
    let sp = MapaDisperso::desde_kwta(&mapa_v1, 4);
    let (mv2_zero, stats_z) = v2.proyectar_modulado(&sp, Some(&[0.0; 8]));
    assert_eq!(stats_z.parches_podados, stats_z.parches_totales);
    assert!(mv2_zero.datos.iter().all(|&v| v == 0.0));

    // 3. PiramideEspacial::codificar_f32_modulado preserva dimensión
    let spm = PiramideEspacial {
        niveles: vec![1, 2],
        modo: ModoSpm::Promedio,
        normalizar_l2: false,
    };
    let d_base = spm.codificar_f32(&mapa_v1);
    let d_mod = spm.codificar_f32_modulado(&mapa_v1, Some(&[0.0, 1.0, 1.0, 1.0, 1.0]));
    assert_eq!(d_base.len(), d_mod.len());
    assert!(d_mod[..8].iter().all(|&v| v == 0.0));

    // 4. EnrutamientoGeometrico::generar_priming_canales en [piso, 1.0]
    let mut router = EnrutamientoGeometrico::nuevo(2, 4, ConfigEnrutamiento::default());
    let mut d0 = vec![0.0f32; 4 * 4 * 4];
    d0[(1 * 4 + 1) * 4 + 0] = 1.0; // canal 0 exclusivo de clase 0
    let mut d1 = vec![0.0f32; 4 * 4 * 4];
    d1[(2 * 4 + 2) * 4 + 2] = 1.0; // canal 2 exclusivo de clase 1
    router.ajustar(
        &[
            MapaActivacion { alto: 4, ancho: 4, canales: 4, datos: d0 },
            MapaActivacion { alto: 4, ancho: 4, canales: 4, datos: d1 },
        ],
        &[0, 1],
    );
    let g = router.generar_priming_canales(&[0], 0.25);
    assert_eq!(g.len(), 4);
    assert!((g[0] - 1.0).abs() < 1e-5);
    assert!((g[2] - 0.25).abs() < 1e-5);
}

#[test]
fn test_hook5_bucle_cortical_hipocampal_1_pasada_vs_2_pasadas() {
    // Construir un EngramaCortex ligero y entrenar sobre 2 imágenes sintéticas 16x16x1
    let mut img0_data = vec![0.05f32; 16 * 16];
    let mut img1_data = vec![0.05f32; 16 * 16];
    for y in 2..14 {
        for x in 2..6 {
            img0_data[y * 16 + x] = 1.0; // barra vertical
        }
    }
    for y in 2..6 {
        for x in 2..14 {
            img1_data[y * 16 + x] = 1.0; // barra horizontal
        }
    }
    let img0 = Imagen2D::nueva(16, 16, 1, img0_data);
    let img1 = Imagen2D::nueva(16, 16, 1, img1_data);

    let mut cfg = ConfigCortex::default();
    cfg.parche = ConfigParche {
        tamano_k: 4,
        paso: 2,
        tau_fondo: 0.0,
        epsilon_lcn: 1e-4,
    };
    cfg.v1.max_prototipos = 8;
    cfg.v1.tamano_k = 4;
    cfg.v1.canales = 1;
    cfg.v2.max_prototipos = 8;
    cfg.v2.tamano_k = 2;
    cfg.usar_zca_v1 = false;
    cfg.rondas_top_down = 0;
    cfg.muestra_v1 = 64;
    cfg.muestra_v2 = 32;
    cfg.num_hilos = 2;

    let mut cortex = EngramaCortex::nuevo(cfg);
    cortex.entrenar(&[img0.clone(), img1.clone()], &[0, 1]);

    // Registrar los descriptores reales de img0 e img1 en MotorMultifaceta
    let (feats, dim) = cortex.extraer_lote_paralelo_f32(&[img0.clone(), img1.clone()]);
    let mut motor = MotorMultifaceta::nuevo(ConfigMultifaceta {
        lambda_reg: 0.02,
        umbral_ood: 0.25,
        ..ConfigMultifaceta::default()
    });
    motor.aprender(0, &[(0, &feats[0..dim])]).unwrap();
    motor.aprender(1, &[(0, &feats[dim..2 * dim])]).unwrap();

    // 1. Caso claro (imagen exacta img0) -> debe resolver en 1 sola pasada sin refinamiento
    let res_claro = cortex.inferir_con_bucle_core(&img0, &mut motor, None, 0.70, 0.25);
    assert_eq!(res_claro.pasadas, 1);
    assert!(!res_claro.hubo_refinamiento);
    assert_eq!(res_claro.resultado.clase_id, Some(0));

    // 2. Caso ambiguo/ruidoso (umbral exigente o imagen degradada) -> dispara 2da pasada focalizada
    let mut img_ruido = img0.datos.clone();
    for (i, v) in img_ruido.iter_mut().enumerate() {
        *v = (*v * 0.4) + ((i % 5) as f32) * 0.15;
    }
    let img_amb = Imagen2D::nueva(16, 16, 1, img_ruido);
    let res_amb = cortex.inferir_con_bucle_core(&img_amb, &mut motor, None, 0.999, 0.25);
    assert_eq!(res_amb.pasadas, 2);
    assert!(res_amb.hubo_refinamiento);
    assert!(res_amb.explicar().contains("refinamiento=true"));
}

