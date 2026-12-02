//! The Dynamics section's inputs: what the next dynamic run is asked to do.

use duello::archive::ScanArchive;
use duello::dmc::{reference, DynamicReference, DynamicSpec, DynamicsError};

/// Duration per mM of protein, and its bounds (ns). At 20 mM lysozyme D
/// levels off within 2 µs, while dilute runs converge by 200 ns.
const PRODUCTION_PER_MILLIMOLAR: f64 = 100.0;
const PRODUCTION_RANGE: [f64; 2] = [200.0, 2000.0];

/// None tracks the default; `fixed` keeps what the panel doesn't edit
/// (seed, frame interval, given D's), so an opened session runs as saved.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicInputs {
    pub copies: usize,
    /// ns.
    pub burn_in: f64,
    pub production: Option<f64>,
    /// Pa·s.
    pub viscosity: Option<f64>,
    /// ns per sweep.
    pub time_step: Option<f64>,
    pub record_trajectory: bool,
    fixed: DynamicSpec,
}

impl Default for DynamicInputs {
    fn default() -> Self {
        let fixed = DynamicSpec::default();
        Self {
            copies: fixed.copies,
            burn_in: fixed.burn_in,
            production: None,
            viscosity: None,
            time_step: None,
            record_trajectory: false,
            fixed,
        }
    }
}

impl DynamicInputs {
    /// The run the inputs describe at `millimolar` protein.
    pub fn spec(&self, millimolar: f64) -> DynamicSpec {
        DynamicSpec {
            copies: self.copies,
            burn_in: self.burn_in,
            production: self.production.unwrap_or(default_production(millimolar)),
            viscosity: self.viscosity,
            time_step: self.time_step,
            record_trajectory: self.record_trajectory,
            ..self.fixed.clone()
        }
    }

    /// Inverse of `spec`, for an opened session.
    pub fn restore(&mut self, spec: &DynamicSpec) {
        *self = Self {
            copies: spec.copies,
            burn_in: spec.burn_in,
            production: Some(spec.production),
            viscosity: spec.viscosity,
            time_step: spec.time_step,
            record_trajectory: spec.record_trajectory,
            fixed: spec.clone(),
        };
    }

    /// Drops what only an opened session set (given D's, seed), keeping
    /// what the panel shows.
    pub fn forget_session(&mut self) {
        self.fixed = DynamicSpec::default();
    }

    /// D's given in the session, which stand in for the structure.
    pub fn diffusion_given(&self) -> bool {
        self.fixed.diffusion.is_some()
    }
}

pub fn default_production(millimolar: f64) -> f64 {
    let [lo, hi] = PRODUCTION_RANGE;
    (millimolar * PRODUCTION_PER_MILLIMOLAR).clamp(lo, hi)
}

/// What ↺ returns to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Defaults {
    /// Water at the scan's temperature; None outside its known range.
    pub viscosity: Option<f64>,
    pub time_step: f64,
}

impl Defaults {
    /// From `shown`'s D's, so hydrodynamics isn't run again: the step
    /// depends on the D's alone, and water's viscosity on the temperature.
    pub fn of(archive: &ScanArchive, shown: &DynamicReference) -> Result<Self, DynamicsError> {
        let given = DynamicSpec {
            diffusion: Some([shown.d_t, shown.d_r]),
            ..DynamicSpec::default()
        };
        let r = reference(archive, None, &given)?;
        Ok(Self {
            viscosity: r.viscosity,
            time_step: r.time_step,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use duello::dmc::{reference, DynamicSpec};

    /// A saved session's dynamics must come back as the same run, whatever
    /// the concentration now: an edited Duration no longer tracks it.
    #[test]
    fn restored_inputs_give_back_their_spec() {
        let saved = DynamicSpec {
            copies: 12,
            burn_in: 20.0,
            production: 700.0,
            time_step: Some(0.02),
            viscosity: Some(1.2e-3),
            diffusion: Some([10.0, 0.02]),
            seed: 7,
            record_trajectory: true,
            ..DynamicSpec::default()
        };
        let mut inputs = DynamicInputs::default();
        inputs.restore(&saved);
        for millimolar in [1.0, 20.0] {
            assert_eq!(inputs.spec(millimolar), saved);
        }
    }

    /// Crowded solutions need longer runs for D to level off: about 2 µs at
    /// 20 mM lysozyme, 200 ns when dilute.
    #[test]
    fn duration_follows_the_concentration_until_edited() {
        let mut inputs = DynamicInputs::default();
        let production = |i: &DynamicInputs, mm| i.spec(mm).production;
        assert_eq!(production(&inputs, 0.1), 200.0);
        assert_eq!(production(&inputs, 1.0), 200.0);
        assert_eq!(production(&inputs, 5.0), 500.0);
        assert_eq!(production(&inputs, 20.0), 2000.0);
        assert_eq!(production(&inputs, 80.0), 2000.0);
        inputs.production = Some(300.0);
        assert_eq!(production(&inputs, 20.0), 300.0);
    }

    /// ↺ shows what the run would use without the override: water at the
    /// scan's temperature, and the step giving the default move size for
    /// the reference's D's. Both from the one reference already computed.
    #[test]
    fn defaults_are_the_references_without_overrides() {
        let archive = crate::test_archive::archive();
        let mut inputs = DynamicInputs::default();
        inputs.restore(&DynamicSpec {
            diffusion: Some([10.0, 0.02]),
            ..DynamicSpec::default()
        });
        inputs.viscosity = Some(2e-3);
        inputs.time_step = Some(0.05);
        let shown = reference(&archive, None, &inputs.spec(1.0)).unwrap();
        let defaults = Defaults::of(&archive, &shown).unwrap();

        inputs.viscosity = None;
        inputs.time_step = None;
        let cleared = reference(&archive, None, &inputs.spec(1.0)).unwrap();
        assert_eq!(defaults.viscosity, cleared.viscosity);
        assert_eq!(defaults.time_step, cleared.time_step);
    }
}
