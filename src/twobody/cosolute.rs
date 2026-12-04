//! The cosolute contact term, −ε·C₃·A per pose, applied to the shown scan.

use crate::widgets::{grid, row};
use duello::archive::ScanArchive;
use duello::contact::CosoluteContact;
use duello::web_api::PmfPoint;
use duello::VirialCoeff;

/// A scan's PMF and B₂, with the cosolute term if one is on.
pub struct Pmf {
    pub points: Vec<PmfPoint>,
    pub virial: VirialCoeff,
}

#[cfg(test)]
impl Pmf {
    /// The scan's own, without a cosolute.
    pub fn scanned(archive: &ScanArchive) -> Self {
        Self {
            points: archive.points.clone(),
            virial: archive.virial.clone(),
        }
    }
}

/// ε and C₃, and the PMF they give for the shown scan. `apply` is the only
/// writer, so the PMF always belongs to the current ε, C₃ and scan.
#[derive(Default)]
pub struct Cosolute {
    contact: CosoluteContact,
    pmf: Option<Pmf>,
    /// Being dragged; recomputed on release, as a recompute walks every pose.
    pending: Option<CosoluteContact>,
}

impl Cosolute {
    /// `contact` for the next scan applied; none yet.
    pub fn new(contact: CosoluteContact) -> Self {
        Self {
            contact,
            ..Default::default()
        }
    }

    pub fn contact(&self) -> CosoluteContact {
        self.contact
    }

    /// None without a scan.
    pub fn pmf(&self) -> Option<&Pmf> {
        self.pmf.as_ref()
    }

    /// Recomputes the PMF of `archive` with `contact`. A scan without a
    /// contact table turns the term off: it has no control to do so, and
    /// Manybody would refuse it. On error the term is off, so what is shown
    /// is the scan's own PMF.
    pub fn apply(
        &mut self,
        contact: CosoluteContact,
        archive: Option<&ScanArchive>,
    ) -> anyhow::Result<()> {
        self.pending = None;
        let Some(archive) = archive else {
            (self.contact, self.pmf) = (contact, None);
            return Ok(());
        };
        let contact = match archive.contact {
            Some(_) => contact,
            None => CosoluteContact::new(0.0, contact.molarity())?,
        };
        let pmf = |contact| {
            let (points, virial) = archive.thermodynamics(contact)?;
            anyhow::Ok(Pmf { points, virial })
        };
        match pmf(contact) {
            Ok(shown) => {
                (self.contact, self.pmf) = (contact, Some(shown));
                Ok(())
            }
            Err(e) => {
                self.contact = CosoluteContact::new(0.0, contact.molarity())?;
                self.pmf = Some(pmf(self.contact)?);
                Err(e)
            }
        }
    }

    /// ε and C₃, for a scan with a contact table. True if the PMF changed.
    pub fn ui(&mut self, ui: &mut egui::Ui, archive: &ScanArchive) -> anyhow::Result<bool> {
        if archive.contact.is_none() {
            return Ok(false);
        }
        ui.strong("Cosolute contact");
        ui.add_space(2.0);
        for warning in archive.contact_warnings(self.contact) {
            ui.colored_label(ui.visuals().warn_fg_color, warning);
        }
        let shown = self.pending.unwrap_or(self.contact);
        let (mut epsilon, mut molarity) = (shown.epsilon(), shown.molarity());
        let mut dragging = false;
        grid("cosolute_grid").show(ui, |ui| {
            let tip = "Transfer free energy of the cosolute per Å² of protein surface, per \
                 molar; each pose gains −ε·C₃·A for contact area A. Positive: the \
                 cosolute is excluded from the surface, so contacts attract. Negative: \
                 it accumulates there, so contacts repel. 0 turns the term off.";
            row(ui, "ε", tip, |ui| {
                let r = ui.add(
                    egui::DragValue::new(&mut epsilon)
                        .speed(1e-3)
                        .max_decimals(4)
                        .suffix(" kJ·mol⁻¹·Å⁻²·M⁻¹"),
                );
                dragging |= r.dragged();
                r
            });
            row(ui, "C₃", "Cosolute molarity", |ui| {
                let r = ui.add(
                    egui::DragValue::new(&mut molarity)
                        .speed(0.01)
                        .range(0.0..=f64::MAX)
                        .suffix(" M"),
                );
                dragging |= r.dragged();
                r
            });
        });
        let asked = CosoluteContact::new(epsilon, molarity)?;
        if asked != shown {
            self.pending = Some(asked);
        }
        match self.pending {
            Some(asked) if !dragging => self.apply(asked, Some(archive)).map(|()| true),
            _ => Ok(false),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_archive::{archive, with_contact};

    fn b2(cosolute: &Cosolute) -> f64 {
        cosolute.pmf().unwrap().virial.b2()
    }

    // Each ε, C₃ gives the PMF it alone determines: C₃ → 0 after an active
    // term restores the scan's own B₂, as ε → 0 does.
    #[test]
    fn pmf_follows_each_change_and_zero_restores_the_scan() {
        let archive = with_contact(archive());
        let scanned = archive.virial.b2();
        let mut cosolute = Cosolute::default();
        let set = |c: &mut Cosolute, eps, c3| {
            let contact = CosoluteContact::new(eps, c3).unwrap();
            c.apply(contact, Some(&archive)).unwrap();
            b2(c)
        };
        let on = set(&mut cosolute, 0.05, 1.0);
        assert!(
            on < scanned,
            "an excluded cosolute attracts: {on} ≥ {scanned}"
        );
        assert!(
            set(&mut cosolute, 0.05, 2.0) < on,
            "twice the cosolute, more attraction"
        );
        assert_eq!(set(&mut cosolute, 0.05, 0.0), scanned);
        assert!(
            set(&mut cosolute, -0.05, 1.0) > scanned,
            "an accumulated cosolute repels"
        );
        assert_eq!(set(&mut cosolute, 0.0, 1.0), scanned);
    }

    // No control would show to turn it off, and Manybody would refuse it.
    #[test]
    fn term_is_off_for_a_scan_without_contact_table() {
        let mut cosolute = Cosolute::default();
        let active = CosoluteContact::new(0.05, 1.0).unwrap();
        cosolute.apply(active, Some(&archive())).unwrap();
        assert!(!cosolute.contact().is_active());
        assert_eq!(b2(&cosolute), archive().virial.b2());
    }
}
