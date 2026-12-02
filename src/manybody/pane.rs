//! The Manybody canvas's windows.

use super::dynamics::Mode;
use crate::windows::Slot;

#[derive(Clone, Copy, PartialEq, Debug)]
/// Declared in tiling order, as `ALL` lists them.
pub enum Pane {
    Simulation,
    Scattering,
    PairCorrelation,
    Diffusion,
    Energy,
    Stats,
    Rotation,
    Experimental,
}

impl Pane {
    const ALL: [Pane; 8] = [
        Pane::Simulation,
        Pane::Scattering,
        Pane::PairCorrelation,
        Pane::Diffusion,
        Pane::Energy,
        Pane::Stats,
        Pane::Rotation,
        Pane::Experimental,
    ];

    /// The panes `mode` shows; the other mode's are hidden.
    pub fn shown(mode: Mode) -> Vec<Placed> {
        let ours = |p: &Pane| p.mode().is_none_or(|m| m == mode);
        (Self::ALL.into_iter().filter(ours))
            .map(|pane| Placed { pane, mode })
            .collect()
    }

    /// The mode whose runs fill the pane; None for both.
    pub fn mode(self) -> Option<Mode> {
        match self {
            Pane::Scattering | Pane::PairCorrelation => Some(Mode::Equilibrium),
            Pane::Diffusion | Pane::Rotation | Pane::Experimental => Some(Mode::Dynamics),
            Pane::Simulation | Pane::Energy | Pane::Stats => None,
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Pane::Energy => "Energy",
            Pane::Scattering => "Scattering",
            Pane::PairCorrelation => "g(r)",
            Pane::Stats => "MC stats",
            Pane::Simulation => "Simulation",
            Pane::Diffusion => "Diffusion",
            Pane::Rotation => "Rotation",
            Pane::Experimental => "Experimental",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Pane::Energy => {
                "Energy per molecule, U/N: through equilibration, then afresh from the \
                 start of production"
            }
            Pane::Scattering => "Structure factor and, with Detailed I(q), I(q) and P(q)",
            Pane::PairCorrelation => "Radial distribution of mass centres, g(r)",
            Pane::Stats => "Run state, move acceptance, energy statistics and downloads",
            Pane::Simulation => "3D view of the simulation box",
            Pane::Diffusion => {
                "Self-diffusion: apparent D(τ) = (1/6) dMSD/dτ over the dilute D_t⁰. \
                 D_t is read where it levels off (shaded fit window)"
            }
            Pane::Rotation => {
                "Rotational correlations C₁ and C₂ against the dilute decays, the \
                 rotational correlation time τ_c, and D_r about the principal axes"
            }
            Pane::Experimental => {
                "Results in experimental units with 95% intervals, against infinite \
                 dilution, and what the model leaves out"
            }
        }
    }
}

/// A pane as one mode lays it out.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Placed {
    pub pane: Pane,
    pub mode: Mode,
}

impl crate::windows::Pane for Placed {
    const GRID: [usize; 2] = [3, 2];

    fn title(self) -> &'static str {
        self.pane.title()
    }

    fn tooltip(self) -> &'static str {
        self.pane.tooltip()
    }

    /// 3 × 2 in both modes: the mode's two or three analyses on top, MC
    /// stats wide when Equilibrium leaves it room.
    fn slot(self) -> Slot {
        let (col, row, span) = match self.pane {
            Pane::Simulation => (0, 0, 1),
            Pane::Energy => (0, 1, 1),
            Pane::Scattering | Pane::Diffusion => (1, 0, 1),
            Pane::PairCorrelation | Pane::Rotation => (2, 0, 1),
            Pane::Experimental => (1, 1, 1),
            Pane::Stats if self.mode == Mode::Equilibrium => (1, 1, 2),
            Pane::Stats => (2, 1, 1),
        };
        Slot { col, row, span }
    }

    /// Not the title or declaration order, which may change.
    fn key(self) -> Option<&'static str> {
        Some(match self.pane {
            Pane::Simulation => "simulation",
            Pane::Scattering => "scattering",
            Pane::PairCorrelation => "pair-correlation",
            Pane::Diffusion => "diffusion",
            Pane::Energy => "energy",
            Pane::Stats => "stats",
            Pane::Rotation => "rotation",
            Pane::Experimental => "experimental",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Pane, Placed};
    use crate::manybody::dynamics::Mode;
    use crate::windows::Pane as _;

    const MODES: [Mode; 2] = [Mode::Equilibrium, Mode::Dynamics];

    #[test]
    fn each_modes_panes_tile_the_canvas() {
        for mode in MODES {
            crate::windows::assert_tiled(&Pane::shown(mode));
        }
    }

    /// A mode shows only its own panes and the shared ones, each explained.
    #[test]
    fn each_mode_shows_its_own_panes() {
        let names = |mode| -> Vec<Pane> { Pane::shown(mode).iter().map(|p| p.pane).collect() };
        let shared = [Pane::Simulation, Pane::Energy, Pane::Stats];
        let equilibrium = [Pane::Scattering, Pane::PairCorrelation];
        let dynamic = [Pane::Diffusion, Pane::Rotation, Pane::Experimental];
        let (eq, dy) = (names(Mode::Equilibrium), names(Mode::Dynamics));
        assert!(shared.iter().all(|p| eq.contains(p) && dy.contains(p)));
        assert!(equilibrium
            .iter()
            .all(|p| eq.contains(p) && !dy.contains(p)));
        assert!(dynamic.iter().all(|p| dy.contains(p) && !eq.contains(p)));
        for placed in Pane::shown(Mode::Dynamics) {
            assert!(!placed.tooltip().is_empty(), "{placed:?}");
        }
    }

    /// Windows remember their place by id: a pane of one mode must not
    /// inherit another pane's, and a shared pane in the same cell keeps its own.
    #[test]
    fn different_panes_never_share_a_window() {
        let all: Vec<Placed> = MODES.iter().flat_map(|&m| Pane::shown(m)).collect();
        for a in &all {
            for b in &all {
                let same = crate::windows::id(*a) == crate::windows::id(*b);
                if a.pane != b.pane {
                    assert!(!same, "{a:?} and {b:?}");
                }
            }
        }
        let simulation = |mode| Placed {
            pane: Pane::Simulation,
            mode,
        };
        assert_eq!(
            crate::windows::id(simulation(Mode::Equilibrium)),
            crate::windows::id(simulation(Mode::Dynamics))
        );
    }
}
