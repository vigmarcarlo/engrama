//! Pooling espacial (`PoolEspacial`) y Pirámide Espacial (`PiramideEspacial`).

use crate::capa_visual::MapaActivacion;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModoPooling {
    Max,
    Promedio,
    L2,
    /// Pooling híbrido (`engrama_cortex v0.2.0`):
    /// $0.5 \cdot \max(\cdot) + 0.5 \cdot \sqrt{\sum (\cdot)^2 + \epsilon}$
    HibridoMaxL2,
}

#[derive(Debug, Clone, Copy)]
pub struct PoolEspacial {
    pub ventana: usize,
    pub paso: usize,
    pub modo: ModoPooling,
}

impl Default for PoolEspacial {
    fn default() -> Self {
        Self {
            ventana: 2,
            paso: 2,
            modo: ModoPooling::Max,
        }
    }
}

impl PoolEspacial {
    pub fn aplicar(&self, mapa: &MapaActivacion) -> MapaActivacion {
        let v = self.ventana.max(1);
        let paso = self.paso.max(1);
        let out_h = (mapa.alto.saturating_sub(v)) / paso + 1;
        let out_w = (mapa.ancho.saturating_sub(v)) / paso + 1;
        let c = mapa.canales;
        let mut datos = vec![0.0f32; out_h * out_w * c];
        let mut max_buf = if self.modo == ModoPooling::HibridoMaxL2 {
            vec![0.0f32; c]
        } else {
            Vec::new()
        };
        let mut sq_buf = if self.modo == ModoPooling::HibridoMaxL2 {
            vec![0.0f32; c]
        } else {
            Vec::new()
        };

        for oy in 0..out_h {
            let y0 = oy * paso;
            for ox in 0..out_w {
                let x0 = ox * paso;
                let base_out = (oy * out_w + ox) * c;
                match self.modo {
                    ModoPooling::Max => {
                        for dy in 0..v {
                            let y = y0 + dy;
                            if y >= mapa.alto {
                                continue;
                            }
                            for dx in 0..v {
                                let x = x0 + dx;
                                if x >= mapa.ancho {
                                    continue;
                                }
                                let celda = mapa.celda(y, x);
                                for ch in 0..c {
                                    if celda[ch] > datos[base_out + ch] {
                                        datos[base_out + ch] = celda[ch];
                                    }
                                }
                            }
                        }
                    }
                    ModoPooling::Promedio => {
                        let mut cnt = 0.0f32;
                        for dy in 0..v {
                            let y = y0 + dy;
                            if y >= mapa.alto {
                                continue;
                            }
                            for dx in 0..v {
                                let x = x0 + dx;
                                if x >= mapa.ancho {
                                    continue;
                                }
                                let celda = mapa.celda(y, x);
                                for ch in 0..c {
                                    datos[base_out + ch] += celda[ch];
                                }
                                cnt += 1.0;
                            }
                        }
                        if cnt > 0.0 {
                            let inv = 1.0 / cnt;
                            for ch in 0..c {
                                datos[base_out + ch] *= inv;
                            }
                        }
                    }
                    ModoPooling::L2 => {
                        let mut cnt = 0.0f32;
                        for dy in 0..v {
                            let y = y0 + dy;
                            if y >= mapa.alto {
                                continue;
                            }
                            for dx in 0..v {
                                let x = x0 + dx;
                                if x >= mapa.ancho {
                                    continue;
                                }
                                let celda = mapa.celda(y, x);
                                for ch in 0..c {
                                    datos[base_out + ch] += celda[ch] * celda[ch];
                                }
                                cnt += 1.0;
                            }
                        }
                        if cnt > 0.0 {
                            let inv = 1.0 / cnt;
                            for ch in 0..c {
                                datos[base_out + ch] = (datos[base_out + ch] * inv).sqrt();
                            }
                        }
                    }
                    ModoPooling::HibridoMaxL2 => {
                        max_buf.fill(0.0);
                        sq_buf.fill(0.0);
                        for dy in 0..v {
                            let y = y0 + dy;
                            if y >= mapa.alto {
                                continue;
                            }
                            for dx in 0..v {
                                let x = x0 + dx;
                                if x >= mapa.ancho {
                                    continue;
                                }
                                let celda = mapa.celda(y, x);
                                for ch in 0..c {
                                    let val = celda[ch];
                                    if val > max_buf[ch] {
                                        max_buf[ch] = val;
                                    }
                                    sq_buf[ch] += val * val;
                                }
                            }
                        }
                        const EPS: f32 = 1e-8;
                        for ch in 0..c {
                            datos[base_out + ch] =
                                0.5 * max_buf[ch] + 0.5 * (sq_buf[ch] + EPS).sqrt();
                        }
                    }
                }
            }
        }

        MapaActivacion {
            alto: out_h,
            ancho: out_w,
            canales: c,
            datos,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModoSpm {
    Promedio,
    Max,
}

#[derive(Debug, Clone)]
pub struct PiramideEspacial {
    pub niveles: Vec<usize>,
    pub modo: ModoSpm,
    pub normalizar_l2: bool,
}

impl Default for PiramideEspacial {
    fn default() -> Self {
        Self {
            niveles: vec![1, 2],
            modo: ModoSpm::Promedio,
            normalizar_l2: true,
        }
    }
}

impl PiramideEspacial {
    pub fn dimension_salida(&self, canales: usize) -> usize {
        let regiones: usize = self.niveles.iter().map(|&g| g * g).sum();
        regiones * canales
    }

    pub fn codificar(&self, mapa: &MapaActivacion) -> Vec<f64> {
        let c = mapa.canales;
        let mut salida = Vec::with_capacity(self.dimension_salida(c));

        for &grid in &self.niveles {
            for gy in 0..grid {
                let y_ini = (gy * mapa.alto) / grid;
                let y_fin = (((gy + 1) * mapa.alto) / grid).max(y_ini + 1).min(mapa.alto);
                for gx in 0..grid {
                    let x_ini = (gx * mapa.ancho) / grid;
                    let x_fin = (((gx + 1) * mapa.ancho) / grid).max(x_ini + 1).min(mapa.ancho);

                    let mut acc = vec![0.0f64; c];
                    let mut n_celdas = 0usize;
                    for y in y_ini..y_fin {
                        for x in x_ini..x_fin {
                            let celda = mapa.celda(y, x);
                            match self.modo {
                                ModoSpm::Promedio => {
                                    for ch in 0..c {
                                        acc[ch] += celda[ch] as f64;
                                    }
                                }
                                ModoSpm::Max => {
                                    for ch in 0..c {
                                        let v = celda[ch] as f64;
                                        if v > acc[ch] {
                                            acc[ch] = v;
                                        }
                                    }
                                }
                            }
                            n_celdas += 1;
                        }
                    }

                    if self.modo == ModoSpm::Promedio && n_celdas > 0 {
                        let inv = 1.0 / (n_celdas as f64);
                        for v in &mut acc {
                            *v *= inv;
                        }
                    }
                    salida.extend_from_slice(&acc);
                }
            }
        }

        if self.normalizar_l2 {
            let norm_sq: f64 = salida.iter().map(|v| v * v).sum();
            if norm_sq > 1e-12 {
                let inv = 1.0 / norm_sq.sqrt();
                for v in &mut salida {
                    *v *= inv;
                }
            }
        }
        salida
    }

    /// Versión directa en `f32` para evitar conversiones `f64 -> f32` en pipelines grandes.
    pub fn codificar_f32(&self, mapa: &MapaActivacion) -> Vec<f32> {
        self.codificar_f32_modulado(mapa, None)
    }

    /// Hook 4 (`v0.7.1`): Codificación SPM en `f32` con atención espacial por región
    /// (`pesos_regiones` de longitud `sum(grid^2)`), preservando exactamente la dimensión de salida.
    pub fn codificar_f32_modulado(
        &self,
        mapa: &MapaActivacion,
        pesos_regiones: Option<&[f32]>,
    ) -> Vec<f32> {
        let c = mapa.canales;
        let mut salida = Vec::with_capacity(self.dimension_salida(c));
        let mut acc = vec![0.0f32; c];
        let mut region_idx = 0usize;

        for &grid in &self.niveles {
            for gy in 0..grid {
                let y_ini = (gy * mapa.alto) / grid;
                let y_fin = (((gy + 1) * mapa.alto) / grid)
                    .max(y_ini + 1)
                    .min(mapa.alto);
                for gx in 0..grid {
                    let x_ini = (gx * mapa.ancho) / grid;
                    let x_fin = (((gx + 1) * mapa.ancho) / grid)
                        .max(x_ini + 1)
                        .min(mapa.ancho);

                    acc.fill(0.0);
                    let mut n_celdas = 0usize;
                    for y in y_ini..y_fin {
                        for x in x_ini..x_fin {
                            let celda = mapa.celda(y, x);
                            match self.modo {
                                ModoSpm::Promedio => {
                                    for ch in 0..c {
                                        acc[ch] += celda[ch];
                                    }
                                }
                                ModoSpm::Max => {
                                    for ch in 0..c {
                                        let v = celda[ch];
                                        if v > acc[ch] {
                                            acc[ch] = v;
                                        }
                                    }
                                }
                            }
                            n_celdas += 1;
                        }
                    }

                    let peso_reg = pesos_regiones
                        .and_then(|w| w.get(region_idx).copied())
                        .unwrap_or(1.0)
                        .max(0.0);
                    region_idx += 1;

                    let escala = if self.modo == ModoSpm::Promedio && n_celdas > 0 {
                        peso_reg / (n_celdas as f32)
                    } else {
                        peso_reg
                    };
                    if (escala - 1.0).abs() > 1e-6 {
                        for v in &mut acc {
                            *v *= escala;
                        }
                    }
                    salida.extend_from_slice(&acc);
                }
            }
        }

        if self.normalizar_l2 {
            let norm_sq: f32 = salida.iter().map(|v| v * v).sum();
            if norm_sq > 1e-12 {
                let inv = 1.0 / norm_sq.sqrt();
                for v in &mut salida {
                    *v *= inv;
                }
            }
        }
        salida
    }

    /// Fusión piramidal multi-capa (`SPM(V1)` + `SPM(V2)` normalizados por bloque $L_2$).
    pub fn fusionar_multicapa_f32(
        &self,
        mapa_v1: &MapaActivacion,
        spm_v2: &PiramideEspacial,
        mapa_v2: &MapaActivacion,
        peso_v2: f32,
    ) -> Vec<f32> {
        let mut d1 = self.codificar_f32(mapa_v1);
        let mut d2 = spm_v2.codificar_f32(mapa_v2);
        if (peso_v2 - 1.0).abs() > 1e-6 {
            for v in &mut d2 {
                *v *= peso_v2;
            }
        }
        d1.extend_from_slice(&d2);
        d1
    }
}

