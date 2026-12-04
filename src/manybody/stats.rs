//! Run statistics and the downloads of what the run produced.

use super::results::Results;
use super::RunInfo;
use crate::files::save_file;
use crate::widgets::{grid, row};
use duello::nbody::{box_length, Progress, RunStats, Stage};
use std::borrow::Cow;

/// A download's outcome goes to `error`: set on failure, cleared on success.
pub fn show(
    ui: &mut egui::Ui,
    results: Results,
    progress: Progress,
    info: RunInfo,
    error: &mut Option<String>,
) {
    grid("mc_stats").striped(true).show(ui, |ui| {
        let stats = results.stats();
        run_rows(ui, progress);
        energy_rows(ui, &stats, progress, info);
        move_rows(ui, &stats, progress, info);
        system_rows(ui, info);
    });
    if info.record_trajectory && !progress.recording {
        ui.colored_label(
            ui.visuals().warn_fg_color,
            "Trajectory reached its size cap; recording stopped",
        );
    }
    match downloads(ui, results, progress) {
        Some(Err(e)) => *error = Some(format!("Save failed: {e:#}")),
        Some(Ok(())) => *error = None,
        None => {}
    }
}

/// Read-only rows of (label, tooltip, value).
pub(super) fn rows(ui: &mut egui::Ui, rows: &[(&str, &str, String)]) {
    for (label, tip, text) in rows {
        row(ui, label, tip, |ui| ui.label(text));
    }
}

pub(super) fn show_or_dash(x: Option<f64>, digits: usize) -> String {
    x.map_or(crate::widgets::MISSING.to_string(), |v| {
        format!("{v:.digits$}")
    })
}

pub(super) fn stage_label(stage: Stage) -> &'static str {
    match stage {
        Stage::Equilibrating => "equilibrating",
        Stage::Production { equilibrated: true } => "production",
        Stage::Production {
            equilibrated: false,
        } => "production (not equilibrated)",
        Stage::Stopped => "stopped",
    }
}

fn run_rows(ui: &mut egui::Ui, progress: Progress) {
    rows(
        ui,
        &[
            (
                "Stage",
                "Equilibration until the energy stops drifting, then production. \
                 \"Not equilibrated\": the sweep cap ended equilibration first.",
                stage_label(progress.stage).into(),
            ),
            (
                "Sweep",
                "Sweeps per copy so far. A sweep is N attempted moves, each on a randomly \
                 picked molecule, so one attempt per molecule on average",
                progress.sweep.to_string(),
            ),
            (
                "Frames",
                "Production frames sampled, summed over copies",
                progress.frames.to_string(),
            ),
        ],
    );
}

fn energy_rows(ui: &mut egui::Ui, stats: &RunStats, progress: Progress, info: RunInfo) {
    let n = info.n_bodies as f64;
    // Production statistics are empty until the first production frame.
    let produced = stats.energy.frames > 0;
    let per_body = |x: f64| show_or_dash(produced.then(|| x / n), 3);
    rows(
        ui,
        &[
            (
                "U/N",
                "Energy per molecule at the last check or frame, averaged over copies",
                format!("{:.3} kT", progress.energy_per_body),
            ),
            (
                "⟨U⟩/N",
                "Mean production energy per molecule",
                format!("{} kT", per_body(stats.energy.mean)),
            ),
            (
                "C_V,ex/(N k_B)",
                "Excess heat capacity per molecule from energy fluctuations, \
                 Var(U)/(N k_B²T²). It omits the ideal 3 k_B per rigid body and the \
                 temperature dependence of the effective potential (dielectric \
                 constant and screening), so it is an estimate.",
                per_body(stats.energy.variance),
            ),
        ],
    );
}

/// An MC run handed to dynamics: it stopped before producing averages or
/// curves, so only where equilibration ended.
pub fn handed_over(ui: &mut egui::Ui, progress: Progress, info: RunInfo) {
    grid("mc_stats").striped(true).show(ui, |ui| {
        run_rows(ui, progress);
        handover_energy(ui, progress);
        system_rows(ui, info);
    });
}

fn handover_energy(ui: &mut egui::Ui, progress: Progress) {
    rows(
        ui,
        &[(
            "U/N at handover",
            "Energy per molecule, averaged over copies, when equilibration ended and \
             the dynamic run took over",
            format!("{:.3} kT", progress.energy_per_body),
        )],
    );
}

fn move_rows(ui: &mut egui::Ui, stats: &RunStats, progress: Progress, info: RunInfo) {
    let tuning = progress.stage == Stage::Equilibrating && info.tune_steps;
    let step = if tuning {
        "Largest move, still being tuned for the most displacement per attempt"
    } else {
        "Largest move, fixed for production"
    };
    let accepted = "Accepted fraction of attempted moves in production";
    let msd = "Mean square step per attempted move, rejected ones counting zero";
    let (t, r) = (&stats.moves.translate, &stats.moves.rotate);
    let (translation, rotation) = stats.steps;
    rows(
        ui,
        &[
            ("Translation step", step, format!("±{translation:.2} Å")),
            ("Rotation step", step, format!("±{rotation:.3} rad")),
            (
                "Translate acceptance",
                accepted,
                show_or_dash(t.acceptance(), 3),
            ),
            (
                "Rotate acceptance",
                accepted,
                show_or_dash(r.acceptance(), 3),
            ),
            (
                "⟨Δr²⟩",
                msd,
                format!("{} Å²", show_or_dash(t.mean_square_displacement(), 3)),
            ),
            (
                "⟨Δθ²⟩",
                msd,
                format!("{} rad²", show_or_dash(r.mean_square_displacement(), 4)),
            ),
        ],
    );
}

/// What the run was started with, which later edits don't change.
fn system_rows(ui: &mut egui::Ui, info: RunInfo) {
    let box_l = box_length(info.n_bodies, info.millimolar * 1e-3);
    rows(
        ui,
        &[
            (
                "Molecules, N",
                "Molecules per copy",
                info.n_bodies.to_string(),
            ),
            (
                "Copies",
                "Independent copies; their spread gives the error bars",
                info.copies.to_string(),
            ),
            (
                "Concentration",
                "Protein concentration of the run",
                format!("{:.2} mM", info.millimolar),
            ),
            (
                "Box L",
                "Side of the cubic periodic box",
                format!("{box_l:.0} Å"),
            ),
            (
                "Ionic strength",
                "Of the scan whose table the run uses",
                format!("{:.0} mM", info.ionic_millimolar),
            ),
        ],
    );
    let c = info.contact;
    if c.is_active() {
        let tip = "Cosolute contact term added to every pair, −ε·C₃·A per contact \
                   area A; fixed when the run started";
        row(ui, "Cosolute contact", tip, |ui| ui.label(c.to_string()));
    }
}

#[derive(Clone, Copy)]
enum Download {
    Curve,
    PairCorrelation,
    Trajectory,
}

/// `Some` when a download was asked for: whether saving it worked.
fn downloads(
    ui: &mut egui::Ui,
    results: Results,
    progress: Progress,
) -> Option<anyhow::Result<()>> {
    const NO_FRAMES: &str = "Available once production frames exist";
    let trajectory = results.trajectory();
    let mut pick = None;
    ui.horizontal(|ui| {
        let mut button = |enabled: bool, label: &str, hover: &str, why_not: &str, kind| {
            let clicked = ui
                .add_enabled(enabled, egui::Button::new(label))
                .on_hover_text(hover)
                .on_disabled_hover_text(why_not)
                .clicked();
            if clicked {
                pick = Some(kind);
            }
        };
        button(
            true,
            "Curve (.csv)",
            "Scattering curves and run statistics",
            NO_FRAMES,
            Download::Curve,
        );
        button(
            progress.frames > 0,
            "g(r) (.csv)",
            "Mass-centre radial distribution; error bars need two or more copies",
            NO_FRAMES,
            Download::PairCorrelation,
        );
        button(
            trajectory.is_some(),
            "Trajectory (.traj)",
            "Production frames: positions and orientations",
            "Not recorded, or not saved with the opened session: tick Record \
             trajectory and run again",
            Download::Trajectory,
        );
    });
    Some(save(results, trajectory, pick?))
}

/// `trajectory` is `results`', fetched already to gate its button.
fn save(results: Results, trajectory: Option<Cow<[u8]>>, kind: Download) -> anyhow::Result<()> {
    // Cow: the trajectory can be large, so it is saved without a copy.
    let (bytes, name): (Cow<[u8]>, _) = match kind {
        Download::Curve => (results.report_csv().into_bytes().into(), "manybody.csv"),
        Download::PairCorrelation => {
            let csv = results.rdf_analysis().to_csv();
            (csv.into_bytes().into(), "manybody.rdf.csv")
        }
        Download::Trajectory => match trajectory {
            Some(bytes) => (bytes, "manybody.traj"),
            None => anyhow::bail!("no trajectory to save"),
        },
    };
    Ok(save_file(&bytes, name)?)
}
