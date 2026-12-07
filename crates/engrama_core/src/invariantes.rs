//! Motor de restricciones ontológicas (Invariantes Estructurales).

use crate::tipos::Facetas;

/// Predicado de integridad: devuelve `true` si es válido, `false` si dispara veto.
pub type PredicadoInvariante = Box<dyn Fn(&Facetas, Option<&str>) -> bool + Send + Sync>;

/// Restricción ontológica auditable.
pub struct Invariante {
    pub nombre: String,
    pub descripcion: String,
    predicado: PredicadoInvariante,
}

impl Invariante {
    pub fn nueva<F>(nombre: impl Into<String>, descripcion: impl Into<String>, predicado: F) -> Self
    where
        F: Fn(&Facetas, Option<&str>) -> bool + Send + Sync + 'static,
    {
        Self {
            nombre: nombre.into(),
            descripcion: descripcion.into(),
            predicado: Box::new(predicado),
        }
    }

    #[inline]
    pub fn evaluar(&self, facetas: &Facetas, contexto: Option<&str>) -> bool {
        (self.predicado)(facetas, contexto)
    }
}

/// Resultado auditable de la evaluación de invariantes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResultadoValidacion {
    pub valido: bool,
    pub invariante_violada: Option<String>,
    pub motivo: Option<String>,
    pub evaluaciones: usize,
}

/// Evalúa secuencialmente un conjunto de invariantes ontológicas.
#[derive(Default)]
pub struct MotorInvariantes {
    invariantes: Vec<Invariante>,
}

impl MotorInvariantes {
    pub fn nuevo() -> Self {
        Self {
            invariantes: Vec::new(),
        }
    }

    pub fn agregar(&mut self, invariante: Invariante) {
        self.invariantes.push(invariante);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.invariantes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.invariantes.is_empty()
    }

    pub fn validar(&self, facetas: &Facetas, contexto: Option<&str>) -> ResultadoValidacion {
        let mut evaluaciones = 0usize;
        for inv in &self.invariantes {
            evaluaciones += 1;
            if !inv.evaluar(facetas, contexto) {
                return ResultadoValidacion {
                    valido: false,
                    invariante_violada: Some(inv.nombre.clone()),
                    motivo: Some(inv.descripcion.clone()),
                    evaluaciones,
                };
            }
        }
        ResultadoValidacion {
            valido: true,
            invariante_violada: None,
            motivo: None,
            evaluaciones,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_motor_invariantes_veto_inmediato() {
        let mut motor = MotorInvariantes::nuevo();
        motor.agregar(Invariante::nueva(
            "no_agua_electricidad",
            "Agente conductor prohibido en alto voltaje",
            |f, ctx| !(ctx == Some("incendio_electrico") && f.obtener("conduce").unwrap_or(0.0) > 0.5),
        ));

        let facetas = Facetas::desde_pares(&[("conduce", 1.0)]).unwrap();
        let ok = motor.validar(&facetas, Some("sed"));
        assert!(ok.valido);
        assert_eq!(ok.evaluaciones, 1);

        let veto = motor.validar(&facetas, Some("incendio_electrico"));
        assert!(!veto.valido);
        assert_eq!(veto.invariante_violada.as_deref(), Some("no_agua_electricidad"));
    }
}

