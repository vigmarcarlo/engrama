//! `EngramaCortex`: orquestador visual multicapa (`V1 -> modulación -> Pool -> V2 -> Pool -> SPM -> ProyectorMahalanobis (v6) -> CabezaCortex GLVQ`).

use std::thread;
use std::time::Instant;

use engrama_core::{MotorMultifaceta, ResultadoMultifaceta, SenalModulatoria};

use crate::cabeza_epocas::{CabezaCortex, ConfigCabezaCortex, ResumenEpoca};
use crate::capa_visual::{
    calcular_eta_cuadrado_canales, CapaV1, CapaV2, ConfigV1, ConfigV2, MapaActivacion,
};
use crate::enrutamiento::EnrutamientoGeometrico;
use crate::parche::{muestrear_parches, BlanqueadorZca, ConfigParche, Imagen2D};
use crate::pooling::{PiramideEspacial, PoolEspacial};

#[derive(Debug, Clone)]
pub struct ConfigCortex {
    pub parche: ConfigParche,
    pub v1: ConfigV1,
    pub pool_v1: PoolEspacial,
    pub v2: ConfigV2,
    pub pool_v2: PoolEspacial,
    pub spm_v1: PiramideEspacial,
    pub spm_v2: PiramideEspacial,
    pub incluir_skip_v1: bool,
    pub usar_zca_v1: bool,
    pub eps_zca: f64,
    pub muestra_v1: usize,
    pub muestra_v2: usize,
    /// Número de rondas de retroalimentación *top-down* ($\eta^2$ + minería de errores en V1/V2).
    pub rondas_top_down: usize,
    pub fraccion_reemplazo_v1: f32,
    pub piso_utilidad: f32,
    pub cabeza: ConfigCabezaCortex,
    pub semilla: u64,
    pub num_hilos: usize,
}

impl Default for ConfigCortex {
    fn default() -> Self {
        let hilos = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            parche: ConfigParche::default(),
            v1: ConfigV1::default(),
            pool_v1: PoolEspacial::default(),
            v2: ConfigV2::default(),
            pool_v2: PoolEspacial::default(),
            spm_v1: PiramideEspacial::default(),
            spm_v2: PiramideEspacial::default(),
            incluir_skip_v1: true,
            usar_zca_v1: true,
            eps_zca: 0.005,
            muestra_v1: 120_000,
            muestra_v2: 80_000,
            rondas_top_down: 1,
            fraccion_reemplazo_v1: 0.20,
            piso_utilidad: 0.25,
            cabeza: ConfigCabezaCortex::default(),
            semilla: 42,
            num_hilos: hilos,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ReporteCortex {
    pub tiempo_total_s: f64,
    pub tiempo_visual_s: f64,
    pub tiempo_mahalanobis_s: f64,
    pub tiempo_epocas_s: f64,
    pub dim_descriptor: usize,
    pub num_prototipos_cabeza: usize,
    pub prototipos_v1_reemplazados: usize,
    pub epocas: Vec<ResumenEpoca>,
}

pub struct EngramaCortex {
    pub config: ConfigCortex,
    pub v1: CapaV1,
    pub v2: CapaV2,
    pub cabeza: CabezaCortex,
}

impl EngramaCortex {
    pub fn nuevo(mut config: ConfigCortex) -> Self {
        config.v2.canales_entrada = config.v1.canales_salida();
        let v1 = CapaV1::nueva(config.v1);
        let v2 = CapaV2::nueva(config.v2);
        let cabeza = CabezaCortex::nueva(config.cabeza);
        Self {
            config,
            v1,
            v2,
            cabeza,
        }
    }

    pub fn dimension_descriptor(&self) -> usize {
        let d2 = self.config.spm_v2.dimension_salida(self.v2.canales_salida());
        if self.config.incluir_skip_v1 {
            self.config.spm_v1.dimension_salida(self.v1.canales_salida()) + d2
        } else {
            d2
        }
    }

    /// Extrae descriptores SPM directamente en `f32` nativo (sin conversión `f32 -> f64`).
    pub fn extraer_lote_paralelo_f32(&self, imagenes: &[Imagen2D]) -> (Vec<f32>, usize) {
        let n = imagenes.len();
        let dim = self.dimension_descriptor();
        let hilos = self.config.num_hilos.max(1).min(n.max(1));
        let tam_bloque = (n + hilos - 1) / hilos;

        let partes: Vec<Vec<f32>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(hilos);
            for chunk in imagenes.chunks(tam_bloque) {
                handles.push(s.spawn(move || {
                    let mut desc_buf = Vec::with_capacity(chunk.len() * dim);
                    for img in chunk {
                        let (mapa_v1, _) = self.v1.transformar(img, &self.config.parche);
                        let pool_v1 = self.config.pool_v1.aplicar(&mapa_v1);
                        let mapa_v2 = self.v2.transformar(&pool_v1);
                        let pool_v2 = self.config.pool_v2.aplicar(&mapa_v2);

                        let d2 = self.config.spm_v2.codificar_f32(&pool_v2);
                        if self.config.incluir_skip_v1 {
                            let mut d1 = self.config.spm_v1.codificar_f32(&pool_v1);
                            d1.extend_from_slice(&d2);
                            let n2: f32 = d1.iter().map(|v| v * v).sum();
                            if n2 > 1e-12 {
                                let inv = 1.0 / n2.sqrt();
                                for v in &mut d1 {
                                    *v *= inv;
                                }
                            }
                            desc_buf.extend_from_slice(&d1);
                        } else {
                            desc_buf.extend_from_slice(&d2);
                        }
                    }
                    desc_buf
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("hilo extracción Cortex f32 falló"))
                .collect()
        });

        let mut matriz = Vec::with_capacity(n * dim);
        for d in partes {
            matriz.extend_from_slice(&d);
        }
        (matriz, dim)
    }

    /// Extrae descriptores SPM (`n × dim`) y opcionalmente medias por canal de V1/V2 en paralelo.
    pub fn extraer_lote_paralelo(
        &self,
        imagenes: &[Imagen2D],
        calcular_medias: bool,
    ) -> (Vec<f64>, usize, Vec<f32>, Vec<f32>) {
        let n = imagenes.len();
        let dim = self.dimension_descriptor();
        let c1 = self.v1.num_prototipos();
        let c2 = self.v2.num_prototipos();
        let hilos = self.config.num_hilos.max(1).min(n.max(1));
        let tam_bloque = (n + hilos - 1) / hilos;

        let mut partes = Vec::with_capacity(hilos);
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(hilos);
            for chunk in imagenes.chunks(tam_bloque) {
                handles.push(s.spawn(move || {
                    let mut desc_buf = Vec::with_capacity(chunk.len() * dim);
                    let mut m1_buf = if calcular_medias {
                        Vec::with_capacity(chunk.len() * c1)
                    } else {
                        Vec::new()
                    };
                    let mut m2_buf = if calcular_medias {
                        Vec::with_capacity(chunk.len() * c2)
                    } else {
                        Vec::new()
                    };

                    for img in chunk {
                        let (mapa_v1, _) = self.v1.transformar(img, &self.config.parche);
                        let pool_v1 = self.config.pool_v1.aplicar(&mapa_v1);
                        let mapa_v2 = self.v2.transformar(&pool_v1);
                        let pool_v2 = self.config.pool_v2.aplicar(&mapa_v2);

                        if calcular_medias {
                            m1_buf.extend_from_slice(&pool_v1.promedio_por_canal());
                            m2_buf.extend_from_slice(&pool_v2.promedio_por_canal());
                        }

                        let d2 = self.config.spm_v2.codificar(&pool_v2);
                        let mut d = if self.config.incluir_skip_v1 {
                            let mut d1 = self.config.spm_v1.codificar(&pool_v1);
                            d1.extend_from_slice(&d2);
                            let n2: f64 = d1.iter().map(|v| v * v).sum();
                            if n2 > 1e-12 {
                                let inv = 1.0 / n2.sqrt();
                                for v in &mut d1 {
                                    *v *= inv;
                                }
                            }
                            d1
                        } else {
                            d2
                        };
                        desc_buf.extend_from_slice(&d);
                        d.clear();
                    }
                    (desc_buf, m1_buf, m2_buf)
                }));
            }
            for h in handles {
                partes.push(h.join().expect("hilo extracción Cortex falló"));
            }
        });

        let mut matriz = Vec::with_capacity(n * dim);
        let mut medias1 = Vec::new();
        let mut medias2 = Vec::new();
        for (d, m1, m2) in partes {
            matriz.extend_from_slice(&d);
            medias1.extend_from_slice(&m1);
            medias2.extend_from_slice(&m2);
        }
        (matriz, dim, medias1, medias2)
    }

    fn extraer_mapas_v1_muestra(
        &self,
        imagenes: &[Imagen2D],
        indices_opt: Option<&[usize]>,
        max_imgs: usize,
    ) -> Vec<MapaActivacion> {
        let seleccion: Vec<&Imagen2D> = match indices_opt {
            Some(ids) => {
                let n = ids.len().min(max_imgs);
                let paso = (ids.len() / n.max(1)).max(1);
                ids.iter()
                    .step_by(paso)
                    .take(n)
                    .map(|&i| &imagenes[i])
                    .collect()
            }
            None => {
                let n = imagenes.len().min(max_imgs);
                let paso = (imagenes.len() / n.max(1)).max(1);
                imagenes.iter().step_by(paso).take(n).collect()
            }
        };
        let hilos = self.config.num_hilos.max(1).min(seleccion.len().max(1));
        let tam_bloque = (seleccion.len() + hilos - 1) / hilos;
        let mut mapas = Vec::with_capacity(seleccion.len());

        thread::scope(|s| {
            let mut handles = Vec::with_capacity(hilos);
            for chunk in seleccion.chunks(tam_bloque) {
                handles.push(s.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len());
                    for img in chunk {
                        let (m1, _) = self.v1.transformar(img, &self.config.parche);
                        local.push(self.config.pool_v1.aplicar(&m1));
                    }
                    local
                }));
            }
            for h in handles {
                mapas.extend(h.join().expect("hilo muestra V1 falló"));
            }
        });
        mapas
    }

    /// Entrena `EngramaCortex` completo (capas V1/V2 + `ProyectorMahalanobis` v6 + épocas GLVQ +
    /// rondas opcionales de modulación *top-down* y minería de errores).
    pub fn entrenar(&mut self, imagenes: &[Imagen2D], etiquetas: &[u8]) -> ReporteCortex {
        let t_total = Instant::now();
        let mut rep = ReporteCortex::default();

        // 1. Entrenar V1 (+ ZCA opcional)
        let t_vis = Instant::now();
        let mut muestra_v1 = muestrear_parches(
            imagenes,
            None,
            &self.config.parche,
            self.config.muestra_v1,
            self.config.semilla,
        );
        if self.config.usar_zca_v1 {
            let zca = BlanqueadorZca::ajustar(&muestra_v1, self.config.eps_zca);
            zca.transformar_muestra(&mut muestra_v1);
            self.v1.zca = Some(zca);
        }
        self.v1.entrenar_diccionario(&muestra_v1, 1);

        // 2. Entrenar V2 sobre mapas V1 muestreados
        self.v2.config.canales_entrada = self.v1.num_prototipos();
        self.v2.dim_vector =
            self.v2.config.tamano_k * self.v2.config.tamano_k * self.v1.num_prototipos() + 4;
        let mapas_v1 = self.extraer_mapas_v1_muestra(imagenes, None, 2_500);
        let muestra_v2 =
            self.v2
                .muestrear_desde_mapas(&mapas_v1, self.config.muestra_v2, self.config.semilla + 77);
        self.v2.entrenar_diccionario(&muestra_v2, 1);

        // 3. Extracción inicial + entrenamiento cabeza
        let necesita_medias = self.config.rondas_top_down > 0;
        let (mut matriz_x, mut dim, mut medias1, mut medias2) =
            self.extraer_lote_paralelo(imagenes, necesita_medias);
        rep.tiempo_visual_s += t_vis.elapsed().as_secs_f64();

        let (mut resumenes, mut errores, mut t_mah) =
            self.cabeza.entrenar(&matriz_x, dim, etiquetas);
        rep.tiempo_mahalanobis_s += t_mah;
        rep.tiempo_epocas_s += resumenes.iter().map(|r| r.tiempo_s).sum::<f64>();

        // 4. Rondas de retroalimentación Top-Down (poda de fondo por η² + minería de errores)
        for ronda in 0..self.config.rondas_top_down {
            let t_td = Instant::now();
            let etas_v1 = calcular_eta_cuadrado_canales(
                &medias1,
                imagenes.len(),
                self.v1.num_prototipos(),
                etiquetas,
            );
            let etas_v2 = calcular_eta_cuadrado_canales(
                &medias2,
                imagenes.len(),
                self.v2.num_prototipos(),
                etiquetas,
            );

            // Muestrear parches difíciles de las imágenes mal clasificadas
            let mut parches_err = muestrear_parches(
                imagenes,
                if errores.is_empty() {
                    None
                } else {
                    Some(&errores)
                },
                &self.config.parche,
                15_000,
                self.config.semilla + 1000 + ronda as u64,
            );
            if let Some(ref zca) = self.v1.zca {
                zca.transformar_muestra(&mut parches_err);
            }

            let reemp = self.v1.modular_y_reemplazar_fondo(
                &etas_v1,
                self.config.piso_utilidad,
                self.config.fraccion_reemplazo_v1,
                &parches_err,
            );
            rep.prototipos_v1_reemplazados += reemp;
            self.v2.modular_utilidades(&etas_v2, self.config.piso_utilidad);

            // Re-extraer con V1/V2 modulados y re-entrenar cabeza
            let mas_rondas = ronda + 1 < self.config.rondas_top_down;
            let (mx, d, m1, m2) = self.extraer_lote_paralelo(imagenes, mas_rondas);
            matriz_x = mx;
            dim = d;
            medias1 = m1;
            medias2 = m2;
            rep.tiempo_visual_s += t_td.elapsed().as_secs_f64();

            let (res_r, err_r, tm_r) = self.cabeza.entrenar(&matriz_x, dim, etiquetas);
            resumenes = res_r;
            errores = err_r;
            t_mah = tm_r;
            rep.tiempo_mahalanobis_s += t_mah;
            rep.tiempo_epocas_s += resumenes.iter().map(|r| r.tiempo_s).sum::<f64>();
        }

        rep.dim_descriptor = dim;
        rep.num_prototipos_cabeza = self.cabeza.num_prototipos();
        rep.epocas = resumenes;
        rep.tiempo_total_s = t_total.elapsed().as_secs_f64();
        rep
    }

    pub fn evaluar(&self, imagenes: &[Imagen2D], etiquetas: &[u8]) -> (f64, f64) {
        let t0 = Instant::now();
        let (x, _, _, _) = self.extraer_lote_paralelo(imagenes, false);
        let (acc, _) = self.cabeza.evaluar_lote(&x, etiquetas);
        (acc, t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Evalúa tanto en modo normal como con *Test-Time Augmentation* (espejo horizontal).
    /// Devuelve `(acc_normal, acc_tta, tiempo_normal_ms)`.
    pub fn evaluar_con_tta(&self, imagenes: &[Imagen2D], etiquetas: &[u8]) -> (f64, f64, f64) {
        let t0 = Instant::now();
        let (x_orig, _, _, _) = self.extraer_lote_paralelo(imagenes, false);
        let (acc_norm, _) = self.cabeza.evaluar_lote(&x_orig, etiquetas);
        let ms_norm = t0.elapsed().as_secs_f64() * 1000.0;

        let imgs_flip: Vec<Imagen2D> = imagenes.iter().map(|i| i.voltear_horizontal()).collect();
        let (x_flip, _, _, _) = self.extraer_lote_paralelo(&imgs_flip, false);
        let (acc_tta, _) = self.cabeza.evaluar_lote_tta(&x_orig, &x_flip, etiquetas);
        (acc_norm, acc_tta, ms_norm)
    }

    /// Hook 5 (`v0.7.1`): Bucle cortical-hipocampal condicional de 1 salto.
    ///
    /// 1. Ejecuta una pasada rápida *bottom-up* (`V1 -> V2 -> SPM -> MotorMultifaceta`).
    /// 2. **Únicamente** cuando `MotorMultifaceta` reporta `es_ood` o `confianza < umbral_refinamiento`
    ///    (o `EnrutamientoGeometrico` reporta `anomalia_estructural`), genera ganancias *top-down*
    ///    vía `generar_priming_canales` sobre las clases candidatas y ejecuta una única segunda
    ///    pasada focalizada, registrando si hubo refinamiento y el cambio de confianza.
    pub fn inferir_con_bucle_core(
        &self,
        img: &Imagen2D,
        motor: &mut MotorMultifaceta,
        router: Option<&EnrutamientoGeometrico>,
        umbral_refinamiento: f32,
        piso_priming: f32,
    ) -> ResultadoBucleCortical {
        // --- Pasada 1 (bottom-up rápida) ---
        let (mapa_v1, _) = self.v1.transformar(img, &self.config.parche);
        let pool_v1 = self.config.pool_v1.aplicar(&mapa_v1);
        let mapa_v2 = self.v2.transformar(&pool_v1);
        let pool_v2 = self.config.pool_v2.aplicar(&mapa_v2);

        let desc1 = self.codificar_descriptor_f32(&pool_v1, &pool_v2);
        let res1 = motor.inferir_modulado(&[(0, &desc1)], None, None);
        let conf1 = res1.confianza;

        let geo_res = router.map(|r| r.evaluar(&pool_v2));
        let anomalia_geo = geo_res
            .as_ref()
            .map(|g| g.anomalia_estructural)
            .unwrap_or(false);

        let necesita_refinamiento =
            res1.es_ood || res1.confianza < umbral_refinamiento || anomalia_geo;

        if !necesita_refinamiento {
            return ResultadoBucleCortical {
                resultado: res1,
                hubo_refinamiento: false,
                pasadas: 1,
                confianza_pasada1: conf1,
                delta_confianza: 0.0,
                anomalia_estructural: anomalia_geo,
            };
        }

        // --- Pasada 2 focalizada (top-down priming desde clases candidatas) ---
        let mut candidatas: Vec<usize> = Vec::new();
        if let Some(c) = res1.clase_id {
            candidatas.push(c as usize);
        }
        if let Some(ref g) = geo_res {
            if !candidatas.contains(&g.mejor_clase_geo) {
                candidatas.push(g.mejor_clase_geo);
            }
        }

        let ganancia_td = router.map(|r| r.generar_priming_canales(&candidatas, piso_priming));

        // Aplicar ganancia top-down en V1 (si coincide en canales) o sobre pool_v2 sin mutar pesos
        let (pool_v1_mod, mut pool_v2_mod) = if let Some(ref g) = ganancia_td {
            if g.len() == self.v1.canales_salida() || g.len() == self.v1.num_prototipos() {
                let (mv1_m, _) =
                    self.v1
                        .transformar_modulado(img, &self.config.parche, Some(g), None);
                let pv1_m = self.config.pool_v1.aplicar(&mv1_m);
                let mv2_m = self.v2.transformar(&pv1_m);
                let pv2_m = self.config.pool_v2.aplicar(&mv2_m);
                (pv1_m, pv2_m)
            } else {
                let mut pv2_m = pool_v2.clone();
                if g.len() == pv2_m.canales {
                    for celda in pv2_m.datos.chunks_exact_mut(pv2_m.canales) {
                        for (v, &gc) in celda.iter_mut().zip(g.iter()) {
                            *v *= gc;
                        }
                    }
                }
                (pool_v1.clone(), pv2_m)
            }
        } else {
            (pool_v1.clone(), pool_v2.clone())
        };

        // Si había ganancia sobre pool_v2 y además coincidió con V1, no sobreescribir
        let _ = &mut pool_v2_mod;
        let desc2 = self.codificar_descriptor_f32(&pool_v1_mod, &pool_v2_mod);
        let priming_clases: Vec<(u32, f32)> = candidatas.iter().map(|&c| (c as u32, 0.08)).collect();
        let senal = SenalModulatoria {
            contexto_id: 2,
            ganancia_modal: Vec::new(),
            ganancia_canal: Vec::new(),
            temperatura_rbf: 1.25,
            priming_clases,
        };
        let res2 = motor.inferir_modulado(&[(0, &desc2)], None, Some(&senal));
        let delta = res2.confianza - conf1;

        ResultadoBucleCortical {
            resultado: res2,
            hubo_refinamiento: true,
            pasadas: 2,
            confianza_pasada1: conf1,
            delta_confianza: delta,
            anomalia_estructural: anomalia_geo,
        }
    }

    fn codificar_descriptor_f32(
        &self,
        pool_v1: &MapaActivacion,
        pool_v2: &MapaActivacion,
    ) -> Vec<f32> {
        let d2 = self.config.spm_v2.codificar_f32(pool_v2);
        if self.config.incluir_skip_v1 {
            let mut d1 = self.config.spm_v1.codificar_f32(pool_v1);
            d1.extend_from_slice(&d2);
            let n2: f32 = d1.iter().map(|v| v * v).sum();
            if n2 > 1e-12 {
                let inv = 1.0 / n2.sqrt();
                for v in &mut d1 {
                    *v *= inv;
                }
            }
            d1
        } else {
            d2
        }
    }
}

/// Resultado auditable del bucle cortical-hipocampal condicional (`Hook 5`, `v0.7.1`).
#[derive(Debug, Clone)]
pub struct ResultadoBucleCortical {
    pub resultado: ResultadoMultifaceta,
    pub hubo_refinamiento: bool,
    pub pasadas: u8,
    pub confianza_pasada1: f32,
    pub delta_confianza: f32,
    pub anomalia_estructural: bool,
}

impl ResultadoBucleCortical {
    pub fn explicar(&self) -> String {
        format!(
            "bucle_cortical: pasadas={} refinamiento={} conf1={:.4} conf_final={:.4} delta={:+.4} anomalia_geo={} | {}",
            self.pasadas,
            self.hubo_refinamiento,
            self.confianza_pasada1,
            self.resultado.confianza,
            self.delta_confianza,
            self.anomalia_estructural,
            self.resultado.traza.resumen_texto()
        )
    }
}

