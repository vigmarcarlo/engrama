//! Orquestador de grafos engramáticos: composición en cascada (`Parity-N`) y propagación de activación.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::engrama::Engrama;
use crate::tipos::{EngramaError, Facetas, Salida};

/// Traza auditable de una propagación de activación en `RedEngramatica`.
#[derive(Debug, Clone)]
pub struct TrazaPropagacion {
    pub conectado: bool,
    pub ruta: Vec<String>,
    pub nodos_activados: Vec<String>,
    pub nodos_vetados: Vec<String>,
    pub sparsity_ratio: f64,
}

/// Red dispersa de Módulos Engramáticos conectados.
#[derive(Default)]
pub struct RedEngramatica {
    modulos: BTreeMap<String, Engrama>,
    adyacencia: BTreeMap<String, Vec<String>>,
    ultima_propagacion: Option<TrazaPropagacion>,
}

impl RedEngramatica {
    pub fn nueva() -> Self {
        Self::default()
    }

    pub fn agregar_modulo(&mut self, engrama: Engrama) {
        let id = engrama.id.clone();
        self.modulos.insert(id.clone(), engrama);
        self.adyacencia.entry(id).or_default();
    }

    pub fn obtener_modulo_mut(&mut self, id: &str) -> Option<&mut Engrama> {
        self.modulos.get_mut(id)
    }

    pub fn conectar(
        &mut self,
        origen_id: &str,
        destino_id: &str,
        bidireccional: bool,
    ) -> Result<(), EngramaError> {
        if !self.modulos.contains_key(origen_id) {
            return Err(EngramaError::ModuloNoEncontrado(origen_id.to_string()));
        }
        if !self.modulos.contains_key(destino_id) {
            return Err(EngramaError::ModuloNoEncontrado(destino_id.to_string()));
        }
        let lista_o = self.adyacencia.entry(origen_id.to_string()).or_default();
        if !lista_o.iter().any(|x| x == destino_id) {
            lista_o.push(destino_id.to_string());
        }
        if bidireccional {
            let lista_d = self.adyacencia.entry(destino_id.to_string()).or_default();
            if !lista_d.iter().any(|x| x == origen_id) {
                lista_d.push(origen_id.to_string());
            }
        }
        Ok(())
    }

    /// Composición en cascada (fold) para `Parity-N` Zero-Shot sobre secuencias de longitud arbitraria.
    pub fn componer_cascada(
        &mut self,
        engrama_id: &str,
        secuencia: &[f64],
        contexto: Option<&str>,
    ) -> Result<Option<Salida>, EngramaError> {
        if secuencia.len() < 2 {
            return Err(EngramaError::SecuenciaCorta(secuencia.len()));
        }
        let Some(modulo) = self.modulos.get_mut(engrama_id) else {
            return Err(EngramaError::ModuloNoEncontrado(engrama_id.to_string()));
        };

        let mut acumulador = secuencia[0];
        let mut ultima_salida: Option<Salida> = None;
        for &bit in &secuencia[1..] {
            let res = modulo.inferir_slice(&[acumulador, bit], contexto)?;
            match res {
                Some(ref s) => {
                    if let Some(v) = s.como_f64() {
                        acumulador = v;
                        ultima_salida = res;
                    } else {
                        return Ok(res);
                    }
                }
                None => return Ok(None),
            }
        }
        Ok(ultima_salida)
    }

    /// Propagación de activación dispersa (*spreading activation*) con invariantes por nodo.
    pub fn propagar_activacion(
        &mut self,
        origen_id: &str,
        destino_id: Option<&str>,
        estimulo_inicial: f64,
        umbral_propagacion: f64,
        contexto: Option<&str>,
    ) -> Result<(bool, Vec<String>), EngramaError> {
        if !self.modulos.contains_key(origen_id) {
            return Err(EngramaError::ModuloNoEncontrado(origen_id.to_string()));
        }
        if let Some(dest) = destino_id {
            if !self.modulos.contains_key(dest) {
                return Err(EngramaError::ModuloNoEncontrado(dest.to_string()));
            }
        }

        let mut visitados: BTreeSet<String> = BTreeSet::new();
        let mut padre: BTreeMap<String, Option<String>> = BTreeMap::new();
        padre.insert(origen_id.to_string(), None);

        let mut cola: VecDeque<(String, f64)> = VecDeque::new();
        cola.push_back((origen_id.to_string(), estimulo_inicial));

        let mut activados: Vec<String> = Vec::new();
        let mut vetados: Vec<String> = Vec::new();
        let mut alcanzado = false;

        while let Some((actual_id, intensidad)) = cola.pop_front() {
            if !visitados.insert(actual_id.clone()) {
                continue;
            }
            let modulo = &self.modulos[&actual_id];
            let est = Facetas::desde_pares(&[("senal_entrada", intensidad)])?;
            let expuestas = modulo.rotar_contexto(Some(&est), contexto)?;
            let val = modulo.motor_invariantes.validar(&expuestas, contexto);
            if !val.valido {
                vetados.push(actual_id);
                continue;
            }
            let firma = Engrama::calcular_firma_relacional(&expuestas, modulo.config.sensible_al_orden);
            let pico_nu = firma.pico_activacion;
            if pico_nu < umbral_propagacion {
                continue;
            }

            activados.push(actual_id.clone());
            if destino_id == Some(actual_id.as_str()) {
                alcanzado = true;
                break;
            }

            if let Some(vecinos) = self.adyacencia.get(&actual_id) {
                for v in vecinos {
                    if !visitados.contains(v) {
                        padre.entry(v.clone()).or_insert_with(|| Some(actual_id.clone()));
                        cola.push_back((v.clone(), pico_nu));
                    }
                }
            }
        }

        let mut ruta = Vec::new();
        if let Some(dest) = destino_id {
            if alcanzado {
                let mut curr = Some(dest.to_string());
                while let Some(nid) = curr {
                    let prev = padre.get(&nid).cloned().flatten();
                    ruta.push(nid);
                    curr = prev;
                }
                ruta.reverse();
            }
        }

        let conectado = if destino_id.is_some() {
            alcanzado
        } else {
            !activados.is_empty()
        };
        let total = self.modulos.len().max(1);
        self.ultima_propagacion = Some(TrazaPropagacion {
            conectado,
            ruta: ruta.clone(),
            nodos_activados: activados,
            nodos_vetados: vetados,
            sparsity_ratio: (visitados.len() as f64) / (total as f64),
        });
        Ok((conectado, ruta))
    }

    pub fn explicar_propagacion(&self) -> Option<&TrazaPropagacion> {
        self.ultima_propagacion.as_ref()
    }
}

