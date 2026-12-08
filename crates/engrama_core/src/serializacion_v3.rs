//! Persistencia binaria `.eng` v3 (`engrama_core v0.7.0`) en Rust `std` puro (`0` deps):
//! - Header fijo de 32 bytes (`MAGIC = b"ENGR"`, `version = 3u16`, flags, conteo, `CRC32` IEEE 802.3).
//! - Verificación estricta de integridad (`EngramaError::CorrupcionDatos` ante alteración de 1 bit).
//! - Retrocompatibilidad automática: archivos `.eng` v1/v2 existentes se cargan vía
//!   `Engrama::cargar_archivo` y se promueven en memoria a `MotorMultifaceta` (`f64 -> f32`).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::engrama::Engrama;
use crate::engrama_multifaceta::{
    ConfigMultifaceta, EngramaMultifaceta, FacetaModal, MotorMultifaceta, PrecisionModal,
};
use crate::tipos::{EngramaError, Salida};

pub const MAGIC_ENG: &[u8; 4] = b"ENGR";
pub const VERSION_V3: u16 = 3;
pub const HEADER_V3_BYTES: usize = 32;

pub const FLAG_MULTIFACETA: u16 = 1 << 0;
pub const FLAG_IVF_INDEXADO: u16 = 1 << 1;
pub const FLAG_INVARIANTES_ACTIVAS: u16 = 1 << 2;
pub const FLAG_ESQUEMA_CONSOLIDADO: u16 = 1 << 3;
pub const FLAG_BANCOS_PRECISION: u16 = 1 << 4;

/// Calcula el checksum `CRC32` estándar (IEEE 802.3, polinomio `0xEDB88320`) en Rust `std` puro.
pub fn crc32_ieee(datos: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in datos {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

/// Cabecera decodificada de un archivo `.eng` v3 (32 bytes, little-endian).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeaderEngV3 {
    pub version: u16,
    pub flags: u16,
    pub num_engramas: u64,
    pub crc32: u32,
}

fn map_io(e: std::io::Error) -> EngramaError {
    EngramaError::IoError(e.to_string())
}

#[inline]
fn push_u8(buf: &mut Vec<u8>, v: u8) {
    buf.push(v);
}

#[inline]
fn push_u16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn push_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn push_vec_f32(buf: &mut Vec<u8>, slice: &[f32]) {
    push_u32(buf, slice.len() as u32);
    for &x in slice {
        push_f32(buf, x);
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], EngramaError> {
        if self.pos + n > self.data.len() {
            return Err(EngramaError::FormatoInvalido(
                "fin inesperado del payload .eng v3".to_string(),
            ));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, EngramaError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, EngramaError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, EngramaError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, EngramaError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32, EngramaError> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_vec_f32(&mut self) -> Result<Vec<f32>, EngramaError> {
        let len = self.read_u32()? as usize;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_f32()?);
        }
        Ok(out)
    }
}

/// Serializa un `MotorMultifaceta` completo a bytes `.eng` v3 (header 32B + payload con `CRC32`).
pub fn serializar_v3_bytes(motor: &MotorMultifaceta) -> Vec<u8> {
    let mut payload = Vec::new();

    // ConfigMultifaceta
    let c = &motor.config;
    push_f32(&mut payload, c.lambda_reg);
    push_u32(&mut payload, c.umbral_cholesky as u32);
    push_f32(&mut payload, c.eps_sensor);
    push_f32(&mut payload, c.umbral_ood);
    push_f32(&mut payload, c.radio_fusion_online);
    push_u8(&mut payload, c.usar_ivf as u8);
    push_u32(&mut payload, c.ivf_n_probe as u32);
    push_u32(&mut payload, c.ivf_max_celdas as u32);

    // Estado interno
    push_u64(&mut payload, motor.siguiente_id);
    push_u64(&mut payload, motor.engramas.len() as u64);

    let mut hay_consolidados = false;
    for eng in &motor.engramas {
        if eng.es_esquema_consolidado {
            hay_consolidados = true;
        }
        push_u64(&mut payload, eng.id);
        push_u32(&mut payload, eng.clase_id);
        push_u8(&mut payload, eng.es_esquema_consolidado as u8);

        // Facetas
        push_u32(&mut payload, eng.facetas.len() as u32);
        for f in &eng.facetas {
            push_u8(&mut payload, f.modalidad_id);
            push_u32(&mut payload, f.dim);
            push_f32(&mut payload, f.peso_base);
            push_u64(&mut payload, f.n_muestras);
            push_u64(&mut payload, f.activaciones);
            push_vec_f32(&mut payload, &f.centroide);

            match &f.precision {
                PrecisionModal::Diagonal {
                    varianza,
                    inv_varianza,
                } => {
                    push_u8(&mut payload, 0);
                    push_vec_f32(&mut payload, varianza);
                    push_vec_f32(&mut payload, inv_varianza);
                }
                PrecisionModal::CholeskyCompleta {
                    covarianza,
                    precision_cholesky,
                } => {
                    push_u8(&mut payload, 1);
                    push_vec_f32(&mut payload, covarianza);
                    push_vec_f32(&mut payload, precision_cholesky);
                }
                PrecisionModal::Compartida {
                    banco_id,
                    escala_local,
                } => {
                    push_u8(&mut payload, 2);
                    push_u16(&mut payload, *banco_id);
                    push_f32(&mut payload, *escala_local);
                }
            }
        }

        // Vecinos grafo
        push_u32(&mut payload, eng.vecinos_grafo.len() as u32);
        for &(dest, tipo, fuerza) in &eng.vecinos_grafo {
            push_u64(&mut payload, dest);
            push_u8(&mut payload, tipo);
            push_f32(&mut payload, fuerza);
        }
    }

    // Bancos compartidos de precisión (v0.7.1)
    let hay_bancos = !motor.bancos_precision.is_empty();
    if hay_bancos {
        push_u32(&mut payload, motor.bancos_precision.len() as u32);
        for banco in &motor.bancos_precision {
            match banco {
                PrecisionModal::Diagonal {
                    varianza,
                    inv_varianza,
                } => {
                    push_u8(&mut payload, 0);
                    push_vec_f32(&mut payload, varianza);
                    push_vec_f32(&mut payload, inv_varianza);
                }
                PrecisionModal::CholeskyCompleta {
                    covarianza,
                    precision_cholesky,
                } => {
                    push_u8(&mut payload, 1);
                    push_vec_f32(&mut payload, covarianza);
                    push_vec_f32(&mut payload, precision_cholesky);
                }
                PrecisionModal::Compartida {
                    banco_id,
                    escala_local,
                } => {
                    push_u8(&mut payload, 2);
                    push_u16(&mut payload, *banco_id);
                    push_f32(&mut payload, *escala_local);
                }
            }
        }
    }

    let crc = crc32_ieee(&payload);
    let mut flags = FLAG_MULTIFACETA;
    if motor.config.usar_ivf {
        flags |= FLAG_IVF_INDEXADO;
    }
    if !motor.invariantes.is_empty() {
        flags |= FLAG_INVARIANTES_ACTIVAS;
    }
    if hay_consolidados {
        flags |= FLAG_ESQUEMA_CONSOLIDADO;
    }
    if hay_bancos {
        flags |= FLAG_BANCOS_PRECISION;
    }

    let mut out = Vec::with_capacity(HEADER_V3_BYTES + payload.len());
    out.extend_from_slice(MAGIC_ENG);
    push_u16(&mut out, VERSION_V3);
    push_u16(&mut out, flags);
    push_u64(&mut out, motor.engramas.len() as u64);
    push_u32(&mut out, crc);
    out.extend_from_slice(&[0u8; 12]); // reservado hasta completar 32 bytes
    debug_assert_eq!(out.len(), HEADER_V3_BYTES);
    out.extend_from_slice(&payload);
    out
}

/// Deserializa un buffer `.eng` v3 verificando header y checksum `CRC32`.
pub fn deserializar_v3_bytes(bytes: &[u8]) -> Result<(HeaderEngV3, MotorMultifaceta), EngramaError> {
    if bytes.len() < HEADER_V3_BYTES {
        return Err(EngramaError::FormatoInvalido(format!(
            "archivo .eng v3 truncado: {} bytes (mínimo {HEADER_V3_BYTES})",
            bytes.len()
        )));
    }
    if &bytes[0..4] != MAGIC_ENG {
        return Err(EngramaError::FormatoInvalido(
            "cabecera mágica inválida (se esperaba 'ENGR')".to_string(),
        ));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != VERSION_V3 {
        return Err(EngramaError::FormatoInvalido(format!(
            "se esperaba versión 3, recibida: {version}"
        )));
    }
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    let num_engramas = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let crc_esperado = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);

    let payload = &bytes[HEADER_V3_BYTES..];
    let crc_calculado = crc32_ieee(payload);
    if crc_calculado != crc_esperado {
        return Err(EngramaError::CorrupcionDatos(format!(
            "checksum CRC32 inválido: esperado 0x{crc_esperado:08X}, calculado 0x{crc_calculado:08X}"
        )));
    }

    let mut cur = Cursor::new(payload);
    let config = ConfigMultifaceta {
        lambda_reg: cur.read_f32()?,
        umbral_cholesky: cur.read_u32()? as usize,
        eps_sensor: cur.read_f32()?,
        umbral_ood: cur.read_f32()?,
        radio_fusion_online: cur.read_f32()?,
        usar_ivf: cur.read_u8()? != 0,
        ivf_n_probe: cur.read_u32()? as usize,
        ivf_max_celdas: cur.read_u32()? as usize,
    };

    let siguiente_id = cur.read_u64()?;
    let n_eng = cur.read_u64()? as usize;
    if n_eng as u64 != num_engramas {
        return Err(EngramaError::CorrupcionDatos(format!(
            "conteo de engramas inconsistente: header={num_engramas}, payload={n_eng}"
        )));
    }

    let mut engramas = Vec::with_capacity(n_eng);
    for _ in 0..n_eng {
        let id = cur.read_u64()?;
        let clase_id = cur.read_u32()?;
        let es_esquema_consolidado = cur.read_u8()? != 0;

        let n_facetas = cur.read_u32()? as usize;
        let mut facetas = Vec::with_capacity(n_facetas);
        for _ in 0..n_facetas {
            let modalidad_id = cur.read_u8()?;
            let dim = cur.read_u32()?;
            let peso_base = cur.read_f32()?;
            let n_muestras = cur.read_u64()?;
            let activaciones = cur.read_u64()?;
            let centroide = cur.read_vec_f32()?;
            let tipo_prec = cur.read_u8()?;
            let precision = match tipo_prec {
                0 => {
                    let varianza = cur.read_vec_f32()?;
                    let inv_varianza = cur.read_vec_f32()?;
                    PrecisionModal::Diagonal {
                        varianza,
                        inv_varianza,
                    }
                }
                1 => {
                    let covarianza = cur.read_vec_f32()?;
                    let precision_cholesky = cur.read_vec_f32()?;
                    PrecisionModal::CholeskyCompleta {
                        covarianza,
                        precision_cholesky,
                    }
                }
                2 => {
                    let banco_id = cur.read_u16()?;
                    let escala_local = cur.read_f32()?;
                    PrecisionModal::Compartida {
                        banco_id,
                        escala_local,
                    }
                }
                other => {
                    return Err(EngramaError::FormatoInvalido(format!(
                        "tipo de precisión desconocido en .eng v3: {other}"
                    )))
                }
            };
            facetas.push(FacetaModal {
                modalidad_id,
                dim,
                centroide,
                precision,
                peso_base,
                n_muestras,
                activaciones,
            });
        }

        let n_vecinos = cur.read_u32()? as usize;
        let mut vecinos_grafo = Vec::with_capacity(n_vecinos);
        for _ in 0..n_vecinos {
            let dest = cur.read_u64()?;
            let tipo = cur.read_u8()?;
            let fuerza = cur.read_f32()?;
            vecinos_grafo.push((dest, tipo, fuerza));
        }

        engramas.push(EngramaMultifaceta {
            id,
            clase_id,
            facetas,
            vecinos_grafo,
            es_esquema_consolidado,
        });
    }

    let mut bancos_precision = Vec::new();
    if (flags & FLAG_BANCOS_PRECISION) != 0 {
        let n_bancos = cur.read_u32()? as usize;
        bancos_precision.reserve(n_bancos);
        for _ in 0..n_bancos {
            let tp = cur.read_u8()?;
            let b = match tp {
                0 => PrecisionModal::Diagonal {
                    varianza: cur.read_vec_f32()?,
                    inv_varianza: cur.read_vec_f32()?,
                },
                1 => PrecisionModal::CholeskyCompleta {
                    covarianza: cur.read_vec_f32()?,
                    precision_cholesky: cur.read_vec_f32()?,
                },
                2 => PrecisionModal::Compartida {
                    banco_id: cur.read_u16()?,
                    escala_local: cur.read_f32()?,
                },
                other => {
                    return Err(EngramaError::FormatoInvalido(format!(
                        "tipo de precisión de banco desconocido: {other}"
                    )))
                }
            };
            bancos_precision.push(b);
        }
    }

    let mut motor = MotorMultifaceta::nuevo(config);
    motor.engramas = engramas;
    motor.bancos_precision = bancos_precision;
    motor.siguiente_id = siguiente_id;
    if (flags & FLAG_IVF_INDEXADO) != 0 || motor.config.usar_ivf {
        motor.reconstruir_ivf();
    }

    let header = HeaderEngV3 {
        version,
        flags,
        num_engramas,
        crc32: crc_esperado,
    };
    Ok((header, motor))
}

/// Promueve un `Engrama` v1/v2 (`f64`) a un `MotorMultifaceta` v3 (`f32`, 1 faceta modal).
pub fn promover_engrama_v2_a_multifaceta(eng: &Engrama) -> Result<MotorMultifaceta, EngramaError> {
    let mut cfg = ConfigMultifaceta::default();
    cfg.usar_ivf = eng.config.usar_indice_ivf;
    let mut motor = MotorMultifaceta::nuevo(cfg);
    let mut mapa_clases_texto: BTreeMap<String, u32> = BTreeMap::new();
    let mut prox_clase_sintetica = 10_000u32;

    for mem in eng.memorias.values() {
        let k = mem.salidas.len();
        let d = mem.dim;
        if d == 0 || k == 0 {
            continue;
        }
        for i in 0..k {
            let slice_f64 = &mem.datos[i * d..(i + 1) * d];
            let vec_f32: Vec<f32> = slice_f64.iter().map(|&v| v as f32).collect();
            let clase_id = match &mem.salidas[i] {
                Salida::Entero(v) => (*v).max(0) as u32,
                Salida::Real(v) => v.round().max(0.0) as u32,
                Salida::Texto(s) => *mapa_clases_texto.entry(s.clone()).or_insert_with(|| {
                    let c = prox_clase_sintetica;
                    prox_clase_sintetica += 1;
                    c
                }),
            };
            let peso = (mem.pesos[i] as f32).max(1e-3);
            motor.aprender_con_pesos(clase_id, &[(0u8, vec_f32.as_slice())], &[peso])?;
        }
    }

    Ok(motor)
}

impl MotorMultifaceta {
    /// Guarda el motor completo en formato binario `.eng` v3 con verificación `CRC32`.
    pub fn guardar_v3(&self, ruta: impl AsRef<Path>) -> Result<(), EngramaError> {
        let bytes = serializar_v3_bytes(self);
        let file = File::create(ruta).map_err(map_io)?;
        let mut w = BufWriter::new(file);
        w.write_all(&bytes).map_err(map_io)?;
        w.flush().map_err(map_io)
    }

    /// Carga un archivo `.eng` detectando automáticamente la versión:
    /// - `v1` o `v2`: delega en `Engrama::cargar_archivo` y promueve a `MotorMultifaceta`.
    /// - `v3`: verifica `CRC32` y deserializa el estado multimodal completo.
    pub fn cargar_archivo(ruta: impl AsRef<Path>) -> Result<Self, EngramaError> {
        let path = ruta.as_ref();
        let mut f = BufReader::new(File::open(path).map_err(map_io)?);
        let mut prefijo = [0u8; 6];
        f.read_exact(&mut prefijo).map_err(map_io)?;

        if &prefijo[0..4] != MAGIC_ENG {
            return Err(EngramaError::FormatoInvalido(
                "cabecera mágica inválida (se esperaba 'ENGR')".to_string(),
            ));
        }
        let ver = u16::from_le_bytes([prefijo[4], prefijo[5]]);
        match ver {
            1 | 2 => {
                let eng_v2 = Engrama::cargar_archivo(path)?;
                promover_engrama_v2_a_multifaceta(&eng_v2)
            }
            VERSION_V3 => {
                let mut todo = Vec::new();
                todo.extend_from_slice(&prefijo);
                f.read_to_end(&mut todo).map_err(map_io)?;
                let (_hdr, motor) = deserializar_v3_bytes(&todo)?;
                Ok(motor)
            }
            otra => Err(EngramaError::FormatoInvalido(format!(
                "versión .eng no soportada: {otra}"
            ))),
        }
    }
}
