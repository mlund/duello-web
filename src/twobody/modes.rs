//! The Binding Modes window: the poses that carry the scan's B₂ attraction,
//! grouped by similarity and ranked by their contribution, drawn as beads.

use crate::viewer::{charge_color, Rgba, Scene, Sphere, Viewer};
use crate::widgets::placeholder;
use duello::allatom::AllAtom;
use duello::archive::{CgBody, ScanArchive};
use duello::contact::CosoluteContact;
use duello::modes::diffusion::{DimerDiffusion, ModeDiffusion};
use duello::modes::export::{ModeExport, ModeFile};
use duello::modes::{binding_modes, BindingMode, ModeSpec, Modes};
use duello::poses::TablePose;

/// What the pane asks of the Twobody tab, which holds the structures and
/// saves files.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ModeSave {
    Csv,
    /// Both bodies' beads of this mode (index into the ranking).
    Cg(usize),
    AllAtom,
}

/// Why the all-atom save is off; shared by the pane and File ▸ Export.
pub const NEEDS_STRUCTURES: &str = "Needs the scanned structures, still loaded in \
     Onebody with the chains they were scanned with";

/// Why the table has no D columns yet.
const CSV_PENDING_TIP: &str = "D columns are added once every mode is done.";

/// Why there is no dimer diffusion.
const DIMERS_NEED_STRUCTURES: &str = "Dimer diffusion needs the scanned structures";

/// What D_t⁰, the ratio and D_r⁰ mean, naming duello's model.
fn diffusion_tip() -> String {
    format!(
        "Translational diffusion of this dimer at infinite dilution: {}, water at \
         the scan's T. Experiments see the dimer–monomer average weighted by \
         association.\n\nRatio: D_t(dimer)/D_t(molecule 1).\n\nD_r⁰: rotational \
         diffusion, the mean of hydrocrab's tensor.",
        duello::hydro::MODEL
    )
}

const UNAVAILABLE_TIP: &str = "Dimer diffusion needs water's viscosity at the scan's \
     temperature (−8 to 150 °C) and the scanned structures as they were scanned.";

/// Why there are no modes; shared by the pane and File ▸ Export.
pub const NO_MODES: &str = "No attractive poses: the pair repels in every stored orientation";

impl ModeSave {
    /// Every save, in the order the pane and the menu list them.
    pub fn all(picked: usize) -> [ModeSave; 3] {
        [ModeSave::Csv, ModeSave::Cg(picked), ModeSave::AllAtom]
    }

    pub fn label(self) -> &'static str {
        match self {
            ModeSave::Csv => "Binding modes (.csv)",
            ModeSave::Cg(_) => "Shown mode, CG (.xyz)",
            ModeSave::AllAtom => "Binding modes, all-atom (.pdb)",
        }
    }

    pub fn tip(self) -> &'static str {
        match self {
            ModeSave::Csv => "Rank, share, B₂ contribution, size and pose of every mode",
            ModeSave::Cg(_) => "The shown mode's beads, both molecules",
            ModeSave::AllAtom => "Every mode as one model, all atoms, chains A and B",
        }
    }

    /// Whether it can save: the all-atom one needs the structures.
    pub fn possible(self, all_atom: bool) -> bool {
        all_atom || self != ModeSave::AllAtom
    }

    /// As a button, enabled if `possible`; true when clicked. While dimer
    /// diffusion is `pending`, the table's tip says its D columns will follow.
    pub fn button(self, ui: &mut egui::Ui, all_atom: bool, pending: bool) -> bool {
        let button = ui.add_enabled(self.possible(all_atom), egui::Button::new(self.label()));
        let pending = pending && self == ModeSave::Csv;
        let button = button
            .on_hover_ui(|ui| {
                ui.label(self.tip());
                if pending {
                    ui.label(CSV_PENDING_TIP);
                }
            })
            .on_disabled_hover_text(NEEDS_STRUCTURES);
        button.clicked()
    }
}

/// The ranked modes and the 3D view of the picked one.
#[derive(Default)]
pub struct ModesView {
    /// Ranked once per result and cosolute, as ranking walks the whole
    /// table; an error only for a cosolute the scan has no contact areas for.
    ranked: Option<Result<Modes, String>>,
    /// The cosolute shown with the PMF, so the ranking includes it too.
    cosolute: CosoluteContact,
    /// A frame showing "Ranking…" has been drawn, so the pause that follows
    /// reads as work rather than a freeze.
    announced: bool,
    picked: usize,
    /// Bumped per result, so the viewer rebuilds its scene for a new one.
    result: u64,
    viewer: Viewer,
    /// The ranked modes' dimer diffusion; started once per result.
    dimers: Option<Dimers>,
}

/// Dimer diffusion of the shown result's modes.
enum Dimers {
    /// The scanned structures weren't at hand when the modes were ranked.
    NoStructures,
    /// It can't start, e.g. water's viscosity is unknown at the scan's T.
    Unavailable(String),
    Solving(Box<DimerDiffusion>),
}

impl Dimers {
    /// `atoms` is None without the scanned structures, an error if they
    /// no longer fit the scan.
    fn start(
        archive: &ScanArchive,
        modes: &Modes,
        atoms: Option<anyhow::Result<[AllAtom; 2]>>,
    ) -> Self {
        let Some(atoms) = atoms else {
            return Dimers::NoStructures;
        };
        let solving = atoms.and_then(|a| Ok(DimerDiffusion::new(archive, modes, a)?));
        match solving {
            Ok(d) => Dimers::Solving(Box::new(d)),
            Err(e) => Dimers::Unavailable(format!("No dimer diffusion: {e:#}")),
        }
    }

    /// One hydrocrab solve, at most; asks for another frame while any remain.
    fn step(&mut self, ctx: &egui::Context) {
        let Dimers::Solving(diffusion) = self else {
            return;
        };
        if diffusion.step().is_some() {
            ctx.request_repaint();
        }
    }

    fn diffusion(&self) -> Option<&DimerDiffusion> {
        match self {
            Dimers::Solving(diffusion) => Some(diffusion),
            _ => None,
        }
    }

    /// The picked mode's dimer, progress, and the monomers.
    fn ui(&self, ui: &mut egui::Ui, picked: usize) {
        let d = match self {
            Dimers::NoStructures => {
                ui.weak(DIMERS_NEED_STRUCTURES)
                    .on_hover_text(NEEDS_STRUCTURES);
                return;
            }
            Dimers::Unavailable(why) => {
                ui.colored_label(ui.visuals().error_fg_color, why)
                    .on_hover_text(UNAVAILABLE_TIP);
                return;
            }
            Dimers::Solving(diffusion) => diffusion,
        };
        let dimer = format!("Dimer #{}", picked + 1);
        match d.mode(picked) {
            Some(Ok(m)) => ui
                .label(diffusion_line(m, picked))
                .on_hover_text(diffusion_tip()),
            Some(Err(e)) => ui
                .colored_label(ui.visuals().error_fg_color, format!("{dimer}: {e}"))
                .on_hover_text(
                    "hydrocrab could not solve this pose; the other modes still compute",
                ),
            None => ui
                .weak(format!("{dimer}: waiting"))
                .on_hover_text("Solved in rank order, after the monomers"),
        };
        let (done, total) = d.progress();
        if !d.is_done() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(format!("Dimer diffusion… {done}/{total}"))
                    .on_hover_text(
                        "One hydrocrab solve per frame: the monomers, then each mode by rank",
                    );
            });
        }
        if let Some(line) = monomers_line(d) {
            ui.weak(line)
                .on_hover_text("Each molecule alone, at infinite dilution, same model and solvent");
        }
    }
}

/// The file `action` saves: the table, mode `i`'s beads, or the all-atom
/// models if the structures were at hand.
pub fn mode_file(action: ModeSave, export: &ModeExport) -> Option<ModeFile> {
    match action {
        ModeSave::Csv => Some(export.csv_file()),
        ModeSave::Cg(i) => export.cg_file(i),
        ModeSave::AllAtom => export.allatom_file(),
    }
}

/// Grouping and count for the pane and its exports alike; the one place to
/// change them.
pub fn spec(cosolute: CosoluteContact) -> ModeSpec {
    ModeSpec::with_cosolute(cosolute)
}

/// The ranking, or why there is none, worded for the pane, tooltip and
/// error banner alike.
fn rank(archive: &ScanArchive, cosolute: CosoluteContact) -> Result<Modes, String> {
    binding_modes(archive, spec(cosolute)).map_err(|e| format!("No binding modes: {e:#}"))
}

impl ModesView {
    /// The scan's binding modes with the shown `cosolute`, ranked on first
    /// use, or why there are none.
    pub fn modes(
        &mut self,
        archive: &ScanArchive,
        cosolute: CosoluteContact,
    ) -> Result<&Modes, &str> {
        self.follow(cosolute);
        (self.ranked.get_or_insert_with(|| rank(archive, cosolute)))
            .as_ref()
            .map_err(String::as_str)
    }

    /// Every caller that ranks passes the shown cosolute, as File ▸ Export
    /// can rank before, or without, the Twobody tab drawing; a change starts
    /// over with ranking and dimers.
    fn follow(&mut self, cosolute: CosoluteContact) {
        if cosolute != self.cosolute {
            self.cosolute = cosolute;
            self.invalidate();
        }
    }

    /// `finished` is the scan to rank, None while there is none, with the
    /// shown `cosolute`; `all_atom` says whether the scanned structures are
    /// at hand for a PDB.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        finished: Option<&ScanArchive>,
        cosolute: CosoluteContact,
        all_atom: bool,
    ) -> Option<ModeSave> {
        let Some(archive) = finished else {
            placeholder(ui, "Available once the scan finishes");
            return None;
        };
        self.follow(cosolute);
        let pending = self.diffusion_pending();
        if self.ranked.is_none() && !std::mem::replace(&mut self.announced, true) {
            placeholder(ui, "Ranking binding modes…");
            ui.ctx().request_repaint();
            return None;
        }
        let Self {
            ranked,
            cosolute,
            picked,
            result,
            viewer,
            dimers,
            ..
        } = self;
        let modes = match ranked.get_or_insert_with(|| rank(archive, *cosolute)) {
            Ok(modes) => modes,
            Err(e) => {
                placeholder(ui, e);
                return None;
            }
        };
        if modes.modes.is_empty() {
            placeholder(ui, NO_MODES);
            return None;
        }
        let diffusion = dimers.as_ref().and_then(Dimers::diffusion);
        picker(ui, &modes.modes, picked, diffusion);
        let action = saves(ui, *picked, all_atom, pending);
        ui.weak(coverage(modes))
            .on_hover_text(format!("{SHARES_TIP}\n\n{COVERAGE_TIP}"));
        if let Some(dimers) = dimers {
            dimers.ui(ui, *picked);
        }
        // Looked up after the picker, so this frame draws the pick just made;
        // the viewer caches a scene per key and would keep a stale one.
        let pose = &modes.modes[*picked].pose;
        let bodies = &archive.bodies;
        viewer.ui(ui, (*result, *picked), || scene(pose, bodies));
        action
    }

    /// The shown ranking as files, ranking first if the pane hasn't yet.
    /// Its CSV gains the D columns once every dimer is solved.
    pub fn export<'a>(
        &mut self,
        archive: &'a ScanArchive,
        cosolute: CosoluteContact,
        atoms: Option<[AllAtom; 2]>,
    ) -> Result<ModeExport<'a>, String> {
        let modes = self.modes(archive, cosolute)?.clone();
        let export = ModeExport::with_modes(archive, modes, atoms);
        Ok(match self.dimers() {
            Some(d) => export.with_diffusion(d),
            None => export,
        })
    }

    /// Called every frame, pane open or not, so File ▸ Export sees it finish.
    /// Once the pane or an export has ranked the modes (ranking stays with
    /// the pane, which announces it), starts their dimer diffusion once per
    /// result, again if the structures were missing and are now loaded;
    /// then solves one dimer. `atoms` parses the structures, only on a start.
    pub fn advance(
        &mut self,
        archive: &ScanArchive,
        cosolute: CosoluteContact,
        all_atom: bool,
        atoms: impl FnOnce() -> anyhow::Result<[AllAtom; 2]>,
        ctx: &egui::Context,
    ) {
        self.follow(cosolute);
        let ranked = self.ranked.as_ref().and_then(|r| r.as_ref().ok());
        let Some(modes) = ranked.filter(|m| !m.modes.is_empty()) else {
            return;
        };
        let retry = all_atom && matches!(self.dimers, Some(Dimers::NoStructures));
        if self.dimers.is_none() || retry {
            self.dimers = Some(Dimers::start(archive, modes, all_atom.then(atoms)));
        }
        if let Some(dimers) = &mut self.dimers {
            dimers.step(ctx);
        }
    }

    /// The modes' dimer diffusion, as far as solved.
    pub fn dimers(&self) -> Option<&DimerDiffusion> {
        self.dimers.as_ref()?.diffusion()
    }

    /// Whether dimer diffusion is still solving, so the CSV lacks its columns.
    pub fn diffusion_pending(&self) -> bool {
        self.dimers().is_some_and(|d| !d.is_done())
    }

    /// The mode on screen, as an index into the ranking.
    pub fn picked(&self) -> usize {
        self.picked
    }

    /// For a new result or cosolute: another scene entirely, so ranking,
    /// pick and view start over.
    pub fn invalidate(&mut self) {
        self.ranked = None;
        self.announced = false;
        self.picked = 0;
        self.result += 1;
        self.viewer.reset();
        self.dimers = None;
    }
}

/// What the two shares mean; part of the picker's and the coverage line's tips.
const SHARES_TIP: &str = "Share of attraction: a mode's part of the summed B₂ \
     contributions of all attractive poses. Share of K_a: its part of B₂ − B₂ʳᵉᶠ, \
     which sets K_a; these can sum past 100 %, as soft repulsion beyond the hard \
     beads offsets part of the attraction, and are absent where the pair doesn't \
     associate.";

const COVERAGE_TIP: &str = "Poses whose B beads lie within the RMSD of a mode's \
     strongest pose join it; a homodimer's swapped view counts as the same pose.";

/// How much of the attraction the listed modes carry.
fn coverage(modes: &Modes) -> String {
    let share: f64 = modes.modes.iter().map(|m| m.share).sum();
    let n = modes.modes.len();
    let noun = if n == 1 { "mode" } else { "modes" };
    let ka = modes.association.map_or(String::new(), |_| {
        let ka: f64 = modes.modes.iter().filter_map(|m| m.association_share).sum();
        format!(" ({} of K_a)", percent(ka))
    });
    format!(
        "Explains {} of the attraction{ka} in {n} {noun} (RMSD {} Å)",
        percent(share),
        spec(CosoluteContact::default()).rmsd
    )
}

/// `fraction` as a percentage; a decimal below 10 %, as diffuse attraction
/// spreads over modes that would all read 0 %.
fn percent(fraction: f64) -> String {
    let p = 100.0 * fraction;
    if p.abs() < 9.95 {
        format!("{p:.1}%")
    } else {
        format!("{p:.0}%")
    }
}

/// A dimer's D_t⁰ and how it compares with molecule 1's.
fn dimer_dt(mode: &ModeDiffusion) -> String {
    format!(
        "D_t⁰ {:.2} Å²/ns ({:.2}× molecule 1)",
        mode.dimer.translation(),
        mode.relative
    )
}

/// Mode `k`'s dimer, as the pane shows it.
fn diffusion_line(mode: &ModeDiffusion, k: usize) -> String {
    format!(
        "Dimer #{}  {} · D_r⁰ {:.4} /ns",
        k + 1,
        dimer_dt(mode),
        mode.dimer.rotation()
    )
}

fn picker(
    ui: &mut egui::Ui,
    modes: &[BindingMode],
    picked: &mut usize,
    dimers: Option<&DimerDiffusion>,
) {
    let tip = format!(
        "Binding modes: families of similar poses, ranked by how much of the B₂ \
         attraction they carry, each shown by its strongest pose.\n\n{SHARES_TIP}"
    );
    ui.horizontal(|ui| {
        ui.label("Mode").on_hover_text(&tip);
        egui::ComboBox::from_id_salt("twobody_mode")
            .selected_text(label(*picked, &modes[*picked]))
            .show_ui(ui, |ui| {
                for (k, mode) in modes.iter().enumerate() {
                    ui.selectable_value(picked, k, label(k, mode))
                        .on_hover_text(row_tip(mode, dimers.and_then(|d| d.solved(k))));
                }
            })
            .response
            .on_hover_text(tip);
        ui.weak("beads: red −, blue +; neutral sand (1), slate (2)")
            .on_hover_text(
                "Bead charge, full colour at ±1 e. Near-neutral beads are tinted by \
                 molecule: sand for molecule 1, slate for molecule 2.",
            );
    });
}

fn label(k: usize, mode: &BindingMode) -> String {
    let ka = mode
        .association_share
        .map_or(String::new(), |s| format!(" · {} of K_a", percent(s)));
    let n = mode.n_poses;
    let noun = if n == 1 { "pose" } else { "poses" };
    format!(
        "#{}  {} of attraction{ka} · {n} {noun} · U {:.1} kT · R {:.1} Å",
        k + 1,
        percent(mode.share),
        mode.pose.energy,
        mode.pose.r
    )
}

fn row_tip(mode: &BindingMode, dimer: Option<&ModeDiffusion>) -> String {
    let dimer = dimer.map_or(String::new(), |d| format!("\n\nDimer {}", dimer_dt(d)));
    format!(
        "Contributes {:.3e} Å³ to B₂ over its tabulated poses (orientations at \
         each separation); U and R are its strongest pose's, at ω = {:.0}°{dimer}",
        mode.b2,
        mode.pose.omega.to_degrees()
    )
}

/// Each monomer's D_t⁰, as far as solved.
fn monomers_line(d: &DimerDiffusion) -> Option<String> {
    let parts: Vec<String> = (1..)
        .zip(d.monomers())
        .map(|(i, m)| match m {
            Ok(m) => format!("{:.1} Å²/ns (molecule {i})", m.translation()),
            Err(e) => format!("– (molecule {i}: {e})"),
        })
        .collect();
    let noun = if parts.len() == 1 {
        "Monomer"
    } else {
        "Monomers"
    };
    (!parts.is_empty()).then(|| format!("{noun}: D_t⁰ {}", parts.join(", ")))
}

/// The pane's save buttons; the tab writes the files.
fn saves(ui: &mut egui::Ui, picked: usize, all_atom: bool, pending: bool) -> Option<ModeSave> {
    ui.horizontal(|ui| {
        let clicked =
            ModeSave::all(picked).map(|save| save.button(ui, all_atom, pending).then_some(save));
        clicked.into_iter().flatten().next()
    })
    .inner
}

/// Each molecule's neutral bead colour, warm and cool around the charge map's
/// grey, so the two bodies tell apart while red and blue still read as charge.
const NEUTRAL_TINTS: [Rgba; 2] = [[0.84, 0.78, 0.66, 1.0], [0.66, 0.74, 0.86, 1.0]];

/// The charge map with `neutral` in place of its grey; fades out as |z| → 1, so
/// a full charge looks the same in either molecule.
fn tinted_charge_color(z: f64, neutral: Rgba) -> Rgba {
    let end = charge_color(z.signum());
    let t = z.abs().min(1.0) as f32;
    std::array::from_fn(|i| (1.0 - t) * neutral[i] + t * end[i])
}

/// Both bodies as beads coloured by charge, framed about their joint centre.
fn scene(pose: &TablePose, bodies: &[CgBody; 2]) -> Scene {
    let placed = pose.place(bodies);
    let spheres: Vec<Sphere> = (placed.iter().zip(bodies).zip(NEUTRAL_TINTS))
        .flat_map(|((beads, body), neutral)| {
            (beads.iter().zip(&body.radii).zip(&body.charges)).map(move |((p, &r), &z)| Sphere {
                center: p.map(|x| x as f32),
                radius: r as f32,
                color: tinted_charge_color(z, neutral),
            })
        })
        .collect();
    let bounds = bounds(&spheres);
    Scene {
        spheres,
        bounds,
        ..Default::default()
    }
}

fn bounds(spheres: &[Sphere]) -> crate::viewer::Bounds {
    let n = spheres.len().max(1) as f32;
    let centre = spheres.iter().fold([0.0; 3], |c, s| {
        std::array::from_fn(|i| c[i] + s.center[i] / n)
    });
    let reach = |s: &Sphere| {
        let d: f32 = (0..3).map(|i| (s.center[i] - centre[i]).powi(2)).sum();
        d.sqrt() + s.radius
    };
    (centre, spheres.iter().map(reach).fold(1.0, f32::max))
}

#[cfg(test)]
mod tests {
    use super::*;
    use duello::hydro::Diffusion;

    fn off() -> CosoluteContact {
        CosoluteContact::default()
    }

    /// Each save writes duello's own file for it, from the ranking the pane
    /// already holds: the same bytes as `duello modes` and session extracts.
    #[test]
    fn each_save_writes_duellos_file_from_the_shown_ranking() {
        use duello::modes::export::ModeExport;
        let archive = crate::test_archive::attractive();
        let mut view = ModesView::default();
        let export = view.export(&archive, off(), None).unwrap();
        let fresh = ModeExport::new(&archive, spec(off()), None).unwrap();
        let name = |a| mode_file(a, &export).map(|f| f.name);
        assert_eq!(name(ModeSave::Csv), Some("modes.csv".into()));
        assert_eq!(name(ModeSave::Cg(1)), Some("mode02_cg.xyz".into()));
        assert_eq!(name(ModeSave::AllAtom), None); // no structures
        assert_eq!(
            mode_file(ModeSave::Csv, &export).unwrap().contents,
            fresh.csv()
        );
    }

    /// ε and C₃ shift the shown PMF, so the ranking follows them, as duello
    /// ranks with that cosolute; the same one again keeps the ranking.
    #[test]
    fn a_new_cosolute_reranks_the_shown_modes() {
        use crate::test_archive::{attractive, with_contact};
        use duello::modes::export::ModeExport;
        let archive = with_contact(attractive());
        let mut view = ModesView::default();
        let mut csv = |c| view.export(&archive, c, None).unwrap().csv();
        let scanned = csv(off());
        let cosolute = CosoluteContact::new(0.05, 1.0).unwrap();
        let shifted = csv(cosolute);
        assert_ne!(shifted, scanned);
        let want = ModeExport::new(&archive, spec(cosolute), None).unwrap();
        assert_eq!(shifted, want.csv());
        view.picked = 1;
        view.modes(&archive, cosolute).unwrap();
        assert_eq!(view.picked(), 1, "unchanged, so not reranked");
    }

    /// Shares set by hand, so the wording is checked against literals.
    fn two_modes(association: bool) -> Modes {
        let mut modes = binding_modes(&crate::test_archive::attractive(), spec(off())).unwrap();
        modes.modes.truncate(2);
        assert_eq!(modes.modes.len(), 2, "the fixture should give two modes");
        modes.association = association.then_some(-1.0);
        for (mode, (share, ka)) in modes.modes.iter_mut().zip([(0.42, 0.5), (0.45, 0.55)]) {
            mode.share = share;
            mode.association_share = association.then_some(ka);
        }
        modes
    }

    #[test]
    fn coverage_and_labels_give_both_shares() {
        let modes = two_modes(true);
        assert_eq!(
            coverage(&modes),
            "Explains 87% of the attraction (105% of K_a) in 2 modes (RMSD 4 Å)"
        );
        let first = label(0, &modes.modes[0]);
        let poses = format!(
            "#1  42% of attraction · 50% of K_a · {} poses · U ",
            modes.modes[0].n_poses
        );
        assert!(first.starts_with(&poses), "{first}");
    }

    /// Without association there is no K_a to share.
    #[test]
    fn without_association_only_the_attraction_share_shows() {
        let modes = two_modes(false);
        assert_eq!(
            coverage(&modes),
            "Explains 87% of the attraction in 2 modes (RMSD 4 Å)"
        );
        let first = label(0, &modes.modes[0]);
        let poses = format!(
            "#1  42% of attraction · {} poses · U ",
            modes.modes[0].n_poses
        );
        assert!(first.starts_with(&poses), "{first}");
    }

    /// Diffuse attraction leaves every mode below 1 %, which whole percent
    /// would show as 0.
    #[test]
    fn small_shares_keep_a_decimal() {
        let mut modes = two_modes(true);
        (modes.modes[0].share, modes.modes[0].association_share) = (0.0018, Some(0.093));
        let first = label(0, &modes.modes[0]);
        assert!(
            first.starts_with("#1  0.2% of attraction · 9.3% of K_a · "),
            "{first}"
        );
        assert!(coverage(&modes).starts_with("Explains 45% of the attraction (64% of K_a)"));
    }

    #[test]
    fn the_pane_renders_with_without_and_before_modes() {
        let (attractive, repulsive) = (
            crate::test_archive::attractive(),
            crate::test_archive::archive(),
        );
        for (archive, all_atom) in [
            (Some(&attractive), true),
            (Some(&repulsive), false),
            (None, false),
        ] {
            let mut view = ModesView::default();
            // The first frame announces the ranking, the second shows it.
            for _ in 0..2 {
                crate::widgets::headless(|ui| {
                    assert_eq!(view.ui(ui, archive, off(), all_atom), None);
                });
            }
        }
        assert!(binding_modes(&repulsive, spec(off()))
            .unwrap()
            .modes
            .is_empty());
    }

    /// One ranking for the pane, the exports and the CLI: duello's.
    #[test]
    fn the_view_ranks_the_scans_binding_modes() {
        let archive = crate::test_archive::attractive();
        let want = binding_modes(&archive, spec(off())).unwrap();
        assert!(!want.modes.is_empty(), "the fixture should attract");
        let mut view = ModesView::default();
        let got: Vec<f64> = view
            .modes(&archive, off())
            .unwrap()
            .modes
            .iter()
            .map(|m| m.b2)
            .collect();
        assert_eq!(got, want.modes.iter().map(|m| m.b2).collect::<Vec<_>>());
    }

    #[test]
    fn a_dimers_diffusion_reads_against_molecule_one() {
        let mode = ModeDiffusion {
            dimer: Diffusion::new(8.41, 0.0089).unwrap(),
            relative: 0.7712,
        };
        assert_eq!(
            diffusion_line(&mode, 0),
            "Dimer #1  D_t⁰ 8.41 Å²/ns (0.77× molecule 1) · D_r⁰ 0.0089 /ns"
        );
    }

    /// Hydrocrab solves done so far: monomers plus modes.
    fn solves(view: &ModesView) -> Option<usize> {
        view.dimers().map(|d| d.monomers().len() + d.modes().len())
    }

    /// One frame as the tab draws it: advance, then the pane. `atoms` is
    /// None when the structures aren't loaded; counts the parses in `parsed`.
    fn frame(
        view: &mut ModesView,
        archive: &ScanArchive,
        atoms: Option<&[AllAtom; 2]>,
        parsed: &mut usize,
    ) -> Option<ModeSave> {
        let mut saved = None;
        crate::widgets::headless(|ui| {
            let parse = || {
                *parsed += 1;
                atoms.cloned().ok_or_else(|| anyhow::anyhow!("not loaded"))
            };
            view.advance(archive, off(), atoms.is_some(), parse, ui.ctx());
            saved = view.ui(ui, Some(archive), off(), atoms.is_some());
        });
        saved
    }

    /// One hydrocrab solve per frame, so the page stays responsive (I8); a
    /// new result starts over.
    #[test]
    fn each_frame_solves_one_dimer_until_all_are_done() {
        let (archive, atoms) = crate::test_archive::tripeptide_pair();
        let n = binding_modes(&archive, spec(off())).unwrap().modes.len();
        let mut view = ModesView::default();
        let mut parsed = 0;
        let seen: Vec<_> = (0..n + 5)
            .map(|_| {
                frame(&mut view, &archive, Some(&atoms), &mut parsed);
                solves(&view)
            })
            .collect();
        // Frame 1 announces the ranking, frame 2 ranks, frame 3 solves the monomer.
        let mut want = vec![None, None];
        want.extend((1..=n + 1).map(Some));
        want.resize(n + 5, Some(n + 1));
        assert_eq!(seen, want);
        assert_eq!(parsed, 1);
        view.invalidate();
        assert_eq!(solves(&view), None);
    }

    /// Without structures nothing is parsed or solved; once they are loaded,
    /// diffusion starts.
    #[test]
    fn diffusion_waits_for_the_structures() {
        let (archive, atoms) = crate::test_archive::tripeptide_pair();
        let mut view = ModesView::default();
        let mut parsed = 0;
        for _ in 0..4 {
            frame(&mut view, &archive, None, &mut parsed);
        }
        assert_eq!(parsed, 0);
        assert!(matches!(view.dimers, Some(Dimers::NoStructures)));
        frame(&mut view, &archive, Some(&atoms), &mut parsed);
        assert_eq!((parsed, solves(&view)), (1, Some(1)));
    }

    /// A pair that repels has no modes, so nothing to parse, every frame.
    #[test]
    fn no_modes_parse_nothing() {
        let (mut archive, atoms) = crate::test_archive::tripeptide_pair();
        archive.table = crate::test_archive::archive().table;
        let mut view = ModesView::default();
        let mut parsed = 0;
        for _ in 0..4 {
            frame(&mut view, &archive, Some(&atoms), &mut parsed);
        }
        assert_eq!((parsed, solves(&view)), (0, None));
    }

    /// The saved table is today's until every dimer is solved, then
    /// duello's own CSV with diffusion: the bytes `duello modes` writes (I9).
    #[test]
    fn the_saved_csv_gains_diffusion_once_complete() {
        use duello::modes::export::ModeExport;
        let (archive, atoms) = crate::test_archive::tripeptide_pair();
        let mut view = ModesView::default();
        let mut parsed = 0;
        let saved = |view: &mut ModesView| {
            mode_file(ModeSave::Csv, &view.export(&archive, off(), None).unwrap())
                .unwrap()
                .contents
        };
        for _ in 0..3 {
            frame(&mut view, &archive, Some(&atoms), &mut parsed);
        }
        assert!(view.diffusion_pending());
        assert_eq!(
            saved(&mut view),
            ModeExport::new(&archive, spec(off()), None).unwrap().csv()
        );
        while view.diffusion_pending() {
            frame(&mut view, &archive, Some(&atoms), &mut parsed);
        }
        let modes = binding_modes(&archive, spec(off())).unwrap();
        let d = DimerDiffusion::new(&archive, &modes, atoms.clone())
            .unwrap()
            .run();
        let want = ModeExport::with_modes(&archive, modes, None)
            .with_diffusion(&d)
            .csv();
        assert!(want.contains("D_t/D_t1"));
        assert_eq!(saved(&mut view), want);
    }

    /// Solving, done, and unavailable (water's η is unknown at 500 K) all draw.
    #[test]
    fn the_pane_renders_every_diffusion_state() {
        let (archive, atoms) = crate::test_archive::tripeptide_pair();
        let mut hot = archive.clone();
        hot.settings.temperature = 500.0;
        for (archive, frames) in [(&archive, 4), (&archive, 20), (&hot, 4)] {
            let mut view = ModesView::default();
            let mut parsed = 0;
            for _ in 0..frames {
                assert_eq!(frame(&mut view, archive, Some(&atoms), &mut parsed), None);
            }
            let state = view.dimers.as_ref().unwrap();
            match (archive.settings.temperature, frames) {
                (500.0, _) => assert!(matches!(state, Dimers::Unavailable(_))),
                (_, 4) => assert!(view.diffusion_pending()),
                _ => assert!(view.dimers().unwrap().is_done()),
            }
        }
    }

    #[test]
    fn neutral_beads_take_their_molecules_tint_and_full_charges_do_not() {
        let [a, b] = NEUTRAL_TINTS;
        assert_eq!(tinted_charge_color(0.0, a), a);
        assert_eq!(tinted_charge_color(0.0, b), b);
        for z in [-1.0, 1.0, 2.0] {
            assert_eq!(tinted_charge_color(z, a), charge_color(z));
            assert_eq!(tinted_charge_color(z, b), charge_color(z));
        }
    }
}
