//! Persistencia binaria nativa (`.eng` v2, retrocompatible con v1) en Rust `std` puro (0 dependencias externas).

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::engrama::{Engrama, MemoriaContexto};
use crate::metrica::{ModeloBaseLineal, ProyectorMahalanobis};
use crate::tipos::{
    ConfigEngrama, EngramaError, Facetas, MetricaDistancia, ModoResonancia, Salida,
};

const MAGIC: &[u8; 4] = b"ENGR";
const VERSION: u16 = 2;

fn map_io(e: std::io::Error) -> EngramaError {
    EngramaError::IoError(e.to_string())
}

fn escribir_u8<W: Write>(w: &mut W, v: u8) -> Result<(), EngramaError> {
    w.write_all(&[v]).map_err(map_io)
}

fn escribir_u16<W: Write>(w: &mut W, v: u16) -> Result<(), EngramaError> {
    w.write_all(&v.to_le_bytes()).map_err(map_io)
}

fn escribir_u64<W: Write>(w: &mut W, v: u64) -> Result<(), EngramaError> {
    w.write_all(&v.to_le_bytes()).map_err(map_io)
}

fn escribir_i64<W: Write>(w: &mut W, v: i64) -> Result<(), EngramaError> {
    w.write_all(&v.to_le_bytes()).map_err(map_io)
}

fn escribir_f64<W: Write>(w: &mut W, v: f64) -> Result<(), EngramaError> {
    w.write_all(&v.to_le_bytes()).map_err(map_io)
}

fn escribir_str<W: Write>(w: &mut W, s: &str) -> Result<(), EngramaError> {
    let bytes = s.as_bytes();
    escribir_u64(w, bytes.len() as u64)?;
    w.write_all(bytes).map_err(map_io)
}

fn escribir_opt_str<W: Write>(w: &mut W, s: Option<&str>) -> Result<(), EngramaError> {
    match s {
        None => escribir_u8(w, 0),
        Some(v) => {
            escribir_u8(w, 1)?;
            escribir_str(w, v)
        }
    }
}

fn escribir_opt_usize<W: Write>(w: &mut W, v: Option<usize>) -> Result<(), EngramaError> {
    match v {
        None => escribir_u8(w, 0),
        Some(n) => {
            escribir_u8(w, 1)?;
            escribir_u64(w, n as u64)
        }
    }
}

fn escribir_facetas<W: Write>(w: &mut W, f: &Facetas) -> Result<(), EngramaError> {
    escribir_u64(w, f.len() as u64)?;
    for (k, v) in f.pares() {
        escribir_str(w, k)?;
        escribir_f64(w, *v)?;
    }
    Ok(())
}

fn escribir_salida<W: Write>(w: &mut W, s: &Salida) -> Result<(), EngramaError> {
    match s {
        Salida::Entero(v) => {
            escribir_u8(w, 0)?;
            escribir_i64(w, *v)
        }
        Salida::Real(v) => {
            escribir_u8(w, 1)?;
            escribir_f64(w, *v)
        }
        Salida::Texto(t) => {
            escribir_u8(w, 2)?;
            escribir_str(w, t)
        }
    }
}

fn escribir_engrama<W: Write>(w: &mut W, eng: &Engrama) -> Result<(), EngramaError> {
    escribir_str(w, &eng.id)?;

    // ConfigEngrama completa
    let c = &eng.config;
    escribir_f64(w, c.radio_resonancia)?;
    escribir_f64(w, c.umbral_activacion)?;
    escribir_f64(w, c.tasa_hebb)?;
    escribir_u8(w, c.sensible_al_orden as u8)?;
    escribir_u8(w, c.consolidar_prototipos as u8)?;
    escribir_opt_usize(w, c.max_trazos)?;
    escribir_u8(w, c.radio_adaptativo as u8)?;
    escribir_f64(w, c.radio_minimo)?;
    escribir_u8(
        w,
        match c.modo_resonancia {
            ModoResonancia::Estricto => 0,
            ModoResonancia::Rbf => 1,
        },
    )?;
    escribir_u8(w, c.salida_continua as u8)?;
    escribir_u8(w, c.incluir_facetas_en_prototipo as u8)?;
    escribir_u8(w, c.trazar as u8)?;
    escribir_opt_usize(w, c.top_k_rbf)?;
    escribir_u8(w, c.homeostasis_sinaptica as u8)?;
    escribir_u8(
        w,
        match c.metrica {
            MetricaDistancia::Euclidiana => 0,
            MetricaDistancia::Coseno => 1,
        },
    )?;
    // Campos v6 (.eng v2)
    escribir_u8(w, c.usar_indice_ivf as u8)?;
    escribir_u64(w, c.umbral_ivf as u64)?;
    escribir_opt_usize(w, c.ivf_n_probe)?;
    escribir_u8(w, c.modo_residual as u8)?;
    escribir_f64(w, c.escala_ood)?;

    // ProyectorMahalanobis opcional (.eng v2)
    match &eng.proyector {
        None => escribir_u8(w, 0)?,
        Some(proj) => {
            escribir_u8(w, 1)?;
            escribir_u64(w, proj.dim as u64)?;
            for &v in &proj.media {
                escribir_f64(w, v)?;
            }
            for &v in &proj.matriz_w {
                escribir_f64(w, v)?;
            }
            for &v in &proj.pesos_parciales {
                escribir_f64(w, v)?;
            }
        }
    }

    // ModeloBaseLineal opcional (.eng v2)
    match &eng.modelo_base {
        None => escribir_u8(w, 0)?,
        Some(base) => {
            escribir_u8(w, 1)?;
            escribir_u64(w, base.dim as u64)?;
            escribir_f64(w, base.intercepto)?;
            for &v in &base.coeficientes {
                escribir_f64(w, v)?;
            }
        }
    }

    // Facetas intrínsecas y orientaciones
    escribir_facetas(w, &eng.facetas)?;
    escribir_u64(w, eng.orientaciones.len() as u64)?;
    for (ctx, masc) in &eng.orientaciones {
        escribir_str(w, ctx)?;
        escribir_facetas(w, masc)?;
    }

    // Memorias contiguas por contexto
    escribir_u64(w, eng.contador_trazos)?;
    escribir_u64(w, eng.memorias.len() as u64)?;
    for (ctx_opt, mem) in &eng.memorias {
        escribir_opt_str(w, ctx_opt.as_deref())?;
        escribir_u64(w, mem.dim as u64)?;
        escribir_u64(w, mem.salidas.len() as u64)?;
        for &v in &mem.datos {
            escribir_f64(w, v)?;
        }
        for s in &mem.salidas {
            escribir_salida(w, s)?;
        }
        for &p in &mem.pesos {
            escribir_f64(w, p)?;
        }
        for &r in &mem.radios {
            escribir_f64(w, r)?;
        }
        for &o in &mem.orden {
            escribir_u64(w, o)?;
        }
        for &bp in &mem.base_preds {
            escribir_f64(w, bp)?;
        }
    }

    // Sub-árboles hijos (recursivo)
    escribir_u64(w, eng.hijos.len() as u64)?;
    for h in &eng.hijos {
        escribir_engrama(w, h)?;
    }
    Ok(())
}

fn leer_u8<R: Read>(r: &mut R) -> Result<u8, EngramaError> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(map_io)?;
    Ok(b[0])
}

fn leer_u16<R: Read>(r: &mut R) -> Result<u16, EngramaError> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(map_io)?;
    Ok(u16::from_le_bytes(b))
}

fn leer_u64<R: Read>(r: &mut R) -> Result<u64, EngramaError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(map_io)?;
    Ok(u64::from_le_bytes(b))
}

fn leer_i64<R: Read>(r: &mut R) -> Result<i64, EngramaError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(map_io)?;
    Ok(i64::from_le_bytes(b))
}

fn leer_f64<R: Read>(r: &mut R) -> Result<f64, EngramaError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(map_io)?;
    Ok(f64::from_le_bytes(b))
}

fn leer_str<R: Read>(r: &mut R) -> Result<String, EngramaError> {
    let len = leer_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(map_io)?;
    String::from_utf8(buf).map_err(|e| EngramaError::FormatoInvalido(e.to_string()))
}

fn leer_opt_str<R: Read>(r: &mut R) -> Result<Option<String>, EngramaError> {
    match leer_u8(r)? {
        0 => Ok(None),
        1 => Ok(Some(leer_str(r)?)),
        tag => Err(EngramaError::FormatoInvalido(format!("tag Option<String> inválido: {tag}"))),
    }
}

fn leer_opt_usize<R: Read>(r: &mut R) -> Result<Option<usize>, EngramaError> {
    match leer_u8(r)? {
        0 => Ok(None),
        1 => Ok(Some(leer_u64(r)? as usize)),
        tag => Err(EngramaError::FormatoInvalido(format!("tag Option<usize> inválido: {tag}"))),
    }
}

fn leer_facetas<R: Read>(r: &mut R) -> Result<Facetas, EngramaError> {
    let n = leer_u64(r)? as usize;
    let mut f = Facetas::con_capacidad(n);
    for _ in 0..n {
        let k = leer_str(r)?;
        let v = leer_f64(r)?;
        f.insertar_o_actualizar(k, v)?;
    }
    Ok(f)
}

fn leer_salida<R: Read>(r: &mut R) -> Result<Salida, EngramaError> {
    match leer_u8(r)? {
        0 => Ok(Salida::Entero(leer_i64(r)?)),
        1 => Ok(Salida::Real(leer_f64(r)?)),
        2 => Ok(Salida::Texto(leer_str(r)?)),
        tag => Err(EngramaError::FormatoInvalido(format!("tag Salida inválido: {tag}"))),
    }
}

fn leer_engrama<R: Read>(r: &mut R, ver: u16) -> Result<Engrama, EngramaError> {
    let id = leer_str(r)?;
    let mut cfg = ConfigEngrama {
        radio_resonancia: leer_f64(r)?,
        umbral_activacion: leer_f64(r)?,
        tasa_hebb: leer_f64(r)?,
        sensible_al_orden: leer_u8(r)? != 0,
        consolidar_prototipos: leer_u8(r)? != 0,
        max_trazos: leer_opt_usize(r)?,
        radio_adaptativo: leer_u8(r)? != 0,
        radio_minimo: leer_f64(r)?,
        modo_resonancia: match leer_u8(r)? {
            0 => ModoResonancia::Estricto,
            1 => ModoResonancia::Rbf,
            tag => return Err(EngramaError::FormatoInvalido(format!("modo_resonancia inválido: {tag}"))),
        },
        salida_continua: leer_u8(r)? != 0,
        incluir_facetas_en_prototipo: leer_u8(r)? != 0,
        trazar: leer_u8(r)? != 0,
        top_k_rbf: leer_opt_usize(r)?,
        homeostasis_sinaptica: leer_u8(r)? != 0,
        metrica: match leer_u8(r)? {
            0 => MetricaDistancia::Euclidiana,
            1 => MetricaDistancia::Coseno,
            tag => return Err(EngramaError::FormatoInvalido(format!("metrica inválida: {tag}"))),
        },
        usar_indice_ivf: true,
        umbral_ivf: 256,
        ivf_n_probe: None,
        modo_residual: false,
        escala_ood: 0.5,
    };

    let mut proyector = None;
    let mut modelo_base = None;
    if ver >= 2 {
        cfg.usar_indice_ivf = leer_u8(r)? != 0;
        cfg.umbral_ivf = leer_u64(r)? as usize;
        cfg.ivf_n_probe = leer_opt_usize(r)?;
        cfg.modo_residual = leer_u8(r)? != 0;
        cfg.escala_ood = leer_f64(r)?;

        match leer_u8(r)? {
            0 => {}
            1 => {
                let dim = leer_u64(r)? as usize;
                let mut media = Vec::with_capacity(dim);
                for _ in 0..dim {
                    media.push(leer_f64(r)?);
                }
                let mut matriz_w = Vec::with_capacity(dim * dim);
                for _ in 0..(dim * dim) {
                    matriz_w.push(leer_f64(r)?);
                }
                let mut pesos_parciales = Vec::with_capacity(dim);
                for _ in 0..dim {
                    pesos_parciales.push(leer_f64(r)?);
                }
                proyector = Some(ProyectorMahalanobis {
                    dim,
                    media,
                    matriz_w,
                    pesos_parciales,
                });
            }
            tag => {
                return Err(EngramaError::FormatoInvalido(format!(
                    "tag ProyectorMahalanobis inválido: {tag}"
                )));
            }
        }

        match leer_u8(r)? {
            0 => {}
            1 => {
                let dim = leer_u64(r)? as usize;
                let intercepto = leer_f64(r)?;
                let mut coeficientes = Vec::with_capacity(dim);
                for _ in 0..dim {
                    coeficientes.push(leer_f64(r)?);
                }
                modelo_base = Some(ModeloBaseLineal {
                    dim,
                    intercepto,
                    coeficientes,
                });
            }
            tag => {
                return Err(EngramaError::FormatoInvalido(format!(
                    "tag ModeloBaseLineal inválido: {tag}"
                )));
            }
        }
    }

    let mut eng = Engrama::nuevo(id, cfg)?;
    eng.proyector = proyector;
    eng.modelo_base = modelo_base;
    eng.definir_facetas(leer_facetas(r)?);

    let n_ori = leer_u64(r)? as usize;
    for _ in 0..n_ori {
        let ctx = leer_str(r)?;
        let masc = leer_facetas(r)?;
        eng.registrar_orientacion(ctx, masc);
    }

    eng.contador_trazos = leer_u64(r)?;
    let n_mem = leer_u64(r)? as usize;
    for _ in 0..n_mem {
        let ctx_opt = leer_opt_str(r)?;
        let dim = leer_u64(r)? as usize;
        let k = leer_u64(r)? as usize;
        let mut datos = Vec::with_capacity(dim * k);
        for _ in 0..(dim * k) {
            datos.push(leer_f64(r)?);
        }
        let mut salidas = Vec::with_capacity(k);
        for _ in 0..k {
            salidas.push(leer_salida(r)?);
        }
        let mut pesos = Vec::with_capacity(k);
        for _ in 0..k {
            pesos.push(leer_f64(r)?);
        }
        let mut radios = Vec::with_capacity(k);
        for _ in 0..k {
            radios.push(leer_f64(r)?);
        }
        let mut orden = Vec::with_capacity(k);
        for _ in 0..k {
            orden.push(leer_u64(r)?);
        }
        let mut base_preds = Vec::with_capacity(k);
        if ver >= 2 {
            for _ in 0..k {
                base_preds.push(leer_f64(r)?);
            }
        } else {
            base_preds.resize(k, 0.0);
        }
        let mut normas = Vec::with_capacity(k);
        for i in 0..k {
            normas.push(MemoriaContexto::norma_l2(&datos[i * dim..(i + 1) * dim]));
        }
        let mut mem = MemoriaContexto {
            dim,
            datos,
            normas,
            salidas,
            pesos,
            radios,
            orden,
            base_preds,
            indice: None,
        };
        if eng.config.usar_indice_ivf {
            mem.reconstruir_indice(eng.config.metrica, eng.config.umbral_ivf);
        }
        eng.memorias.insert(ctx_opt, mem);
    }

    let n_hijos = leer_u64(r)? as usize;
    for _ in 0..n_hijos {
        let hijo = leer_engrama(r, ver)?;
        eng.agregar_hijo(hijo)?;
    }

    Ok(eng)
}

impl Engrama {
    /// Guarda el engrama completo (incluyendo ProyectorMahalanobis, ModeloBaseLineal e hijos) en `.eng` v2.
    pub fn guardar_archivo(&self, ruta: impl AsRef<Path>) -> Result<(), EngramaError> {
        let file = File::create(ruta).map_err(map_io)?;
        let mut w = BufWriter::new(file);
        w.write_all(MAGIC).map_err(map_io)?;
        escribir_u16(&mut w, VERSION)?;
        escribir_engrama(&mut w, self)?;
        w.flush().map_err(map_io)
    }

    /// Carga un engrama previamente serializado en formato `.eng` v1 o v2.
    pub fn cargar_archivo(ruta: impl AsRef<Path>) -> Result<Self, EngramaError> {
        let file = File::open(ruta).map_err(map_io)?;
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).map_err(map_io)?;
        if &magic != MAGIC {
            return Err(EngramaError::FormatoInvalido(
                "cabecera mágica inválida (se esperaba 'ENGR')".to_string(),
            ));
        }
        let ver = leer_u16(&mut r)?;
        if ver != 1 && ver != VERSION {
            return Err(EngramaError::FormatoInvalido(format!(
                "versión .eng no soportada: {ver}"
            )));
        }
        leer_engrama(&mut r, ver)
    }
}
