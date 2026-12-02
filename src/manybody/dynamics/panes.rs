//! The Diffusion, Rotation and Experimental panes, drawn from a report.
//! Times are on the proposal clock: one sweep is the time step.

use super::experimental::{
    d_r_ratio, interval_text, per, rows, scaled, significant, value_text, MISSING,
};
use super::section::table_text;
use super::{phase_label, Live, Run};
use crate::files::save_file;
use crate::manybody::plots::{log_label, reference_color};
use crate::manybody::stats::show_or_dash;
use crate::widgets::{curve_color, curve_legend, grid, log_scaled};
use duello::dmc::{DynamicReport, Estimate, WindowCheck};
use egui_plot::{HLine, Line, LineStyle, Plot, PlotPoints, VLine};

/// Dashed in the reference colour, as the other panes' theory lines.
macro_rules! reference {
    ($line:expr, $color:expr) => {
        $line.color($color).style(LineStyle::dashed_dense())
    };
}

/// D_eff(τ)/D_t⁰ against log τ: D_t/D_t⁰ is where it levels off.
pub fn diffusion(ui: &mut egui::Ui, report: &DynamicReport, id: u64) {
    let dashed = reference_color(ui.visuals().dark_mode);
    let d0 = report.reference.d_t;
    let points: Vec<[f64; 2]> = (report.lag.iter().zip(&report.d_eff))
        .filter_map(|(&t, d)| Some([log_scaled(t, true)?, d.as_ref()? / d0]))
        .collect();
    let color = curve_color(ui.visuals().dark_mode);
    summary(ui, "D_t/D_t⁰", report.experimental.d_self_ratio);
    window_badges(ui, report);
    Plot::new(("dmc_diffusion", id))
        .legend(curve_legend())
        .x_axis_label(log_label("τ (ns)", true))
        .y_axis_label("D_eff(τ) / D_t⁰")
        .show(ui, |plot| {
            plot.line(Line::new("D_eff/D_t⁰", PlotPoints::from(points)).color(color));
            plot.hline(reference!(HLine::new("dilute", 1.0), dashed));
            if let Some(d) = report.d_t {
                plot.hline(HLine::new("D_t/D_t⁰", d.value / d0).color(color).width(1.0));
            }
            let edges = report.fit_window.into_iter().flatten();
            for edge in edges.filter_map(|t| log_scaled(t, true)) {
                plot.vline(reference!(VLine::new("fit window", edge), dashed));
            }
        });
}

/// C₁ and C₂ on a log scale, against the dilute decays e^(−l(l+1)D_r⁰t).
pub fn rotation(ui: &mut egui::Ui, report: &DynamicReport, id: u64) {
    let dashed = reference_color(ui.visuals().dark_mode);
    let d_r = report.reference.d_r;
    summary(ui, "D_r/D_r⁰", d_r_ratio(report));
    summary(ui, "τ_c/τ_c⁰", report.experimental.tau_c_ratio);
    let height = (ui.available_height() - 90.0).max(120.0);
    Plot::new(("dmc_rotation", id))
        .legend(curve_legend())
        .height(height)
        .x_axis_label("t (ns)")
        .y_axis_label(log_label("C_l(t)", true))
        .show(ui, |plot| {
            let curves = [
                (1.0, "C₁", "dilute C₁", &report.c1),
                (2.0, "C₂", "dilute C₂", &report.c2),
            ];
            for (l, name, dilute_name, c) in curves {
                plot.line(Line::new(name, log_points(&report.lag, c)));
                // log₁₀ of e^(−l(l+1)D_r⁰t).
                let slope = -l * (l + 1.0) * d_r / std::f64::consts::LN_10;
                let dilute: Vec<_> = report.lag.iter().map(|&t| [t, slope * t]).collect();
                plot.line(reference!(
                    Line::new(dilute_name, PlotPoints::from(dilute)),
                    dashed
                ));
            }
        });
    if let Some(axes) = report.d_rot_axes {
        principal_axes(ui, axes, d_r);
    }
}

/// The experimentalist's summary: a table to copy, its caveats, and the
/// acceptance-rescaled numbers as a labelled comparison.
pub fn experimental(ui: &mut egui::Ui, report: &DynamicReport, error: &mut Option<String>) {
    grid("dmc_experimental").striped(true).show(ui, |ui| {
        for header in ["", "value", "95% interval", "dilute", "ratio"] {
            ui.strong(header);
        }
        ui.end_row();
        for row in rows(report) {
            ui.label(row.label).on_hover_text(row.tip);
            ui.label(row.value);
            ui.label(row.interval);
            ui.label(row.dilute);
            ui.label(row.ratio);
            ui.end_row();
        }
    });
    window_badges(ui, report);
    caveats(ui);
    comparison(ui, report);
    if ui
        .button("Export CSV")
        .on_hover_text("MSD, C₁, C₂ and Tr Q̃ per lag, with the fits as comments")
        .clicked()
    {
        *error = save_file(report.to_csv().as_bytes(), "diffusion.csv")
            .err()
            .map(|e| format!("Save failed: {e:#}"));
    }
}

fn caveats(ui: &mut egui::Ui) {
    let warn = ui.visuals().warn_fg_color;
    ui.colored_label(warn, "⚠ No hydrodynamic interactions")
        .on_hover_text(
            "Dynamic MC moves each molecule independently, so crowding slows it only \
         through direct interactions; hydrodynamic coupling would slow it further",
        );
    ui.colored_label(warn, "⚠ DLS measures collective, not self-diffusion")
        .on_hover_text(
            "D_t is self-diffusion, as PFG-NMR, FRAP or FCS measure; DLS gives the collective D_c, which \
             repulsion raises with concentration",
        );
}

/// Acceptance-rescaled values: a sensitivity check, not the result.
fn comparison(ui: &mut egui::Ui, report: &DynamicReport) {
    let Some(rescaled) = &report.rescaled else {
        return;
    };
    egui::CollapsingHeader::new("Comparison (acceptance-rescaled)")
        .default_open(false)
        .show(ui, |ui| {
            let d0 = report.reference.d_t;
            summary(ui, "D_t/D_t⁰", rescaled.d_t.map(|d| scaled(d, 1.0 / d0)));
            summary(ui, "τ_c (ns)", rescaled.tau[1]);
        })
        .header_response
        .on_hover_text(
            "A sensitivity check, not a result: the same trajectory with times rescaled \
             by the acceptance A (Δt = A·δt), a heuristic that assumes A doesn't depend \
             on the step size. Both come from one run, so agreement mostly reflects A \
             near 1; only runs with a shorter time step show whether D depends on it",
        );
}

fn window_badges(ui: &mut egui::Ui, report: &DynamicReport) {
    let ok = if ui.visuals().dark_mode {
        egui::Color32::LIGHT_GREEN
    } else {
        egui::Color32::DARK_GREEN
    };
    let warn = ui.visuals().warn_fg_color;
    let (color, text, tip) = match report.window_check {
        Some(WindowCheck::Confirmed) => (
            ok,
            "✓ Plateau confirmed",
            "D stays within 5% when the fit window starts twice as late",
        ),
        Some(WindowCheck::Unconfirmed) => (
            warn,
            "⚠ Plateau unconfirmed",
            "D shifts by more than 5% when the fit window starts twice as late: run longer",
        ),
        Some(WindowCheck::NoPlateau) => (
            warn,
            "⚠ No plateau yet",
            "D_eff is still falling at the longest lags fitted: run longer",
        ),
        None => (
            ui.visuals().weak_text_color(),
            "Plateau not judged yet",
            "Too few frames to fit",
        ),
    };
    ui.colored_label(color, text).on_hover_text(tip);
    if !report.equilibrated {
        ui.colored_label(warn, "⚠ Started before equilibration ended")
            .on_hover_text("The MC run hit its sweep cap before its energy levelled off");
    }
    if report.trajectory_truncated {
        ui.colored_label(warn, "Trajectory reached its size cap; recording stopped");
    }
}

fn summary(ui: &mut egui::Ui, label: &str, estimate: Option<Estimate>) {
    let interval = estimate
        .and_then(|e| e.ci95)
        .map(|_| interval_text(estimate));
    let text = format!(
        "{label} {} {}",
        value_text(estimate),
        interval.unwrap_or_default()
    );
    ui.strong(text.trim_end())
        .on_hover_text("Value and bootstrap 95% interval over copies");
}

/// D_r about the principal axes, D_x ≤ D_y ≤ D_z, against the dilute mean.
fn principal_axes(ui: &mut egui::Ui, axes: [Estimate; 3], d_r: f64) {
    ui.label("D_r about the principal axes (/ns)")
        .on_hover_text(
            "Rotational diffusion about the molecule's three principal axes, from the \
         quaternion covariance. Equal for a sphere; noise alone splits them a \
         little, so read the spread as a diagnostic, not a shape",
        );
    grid("dmc_axes").show(ui, |ui| {
        for (name, e) in ["D_x", "D_y", "D_z"].into_iter().zip(axes) {
            ui.label(name);
            ui.label(value_text(Some(e)));
            ui.label(interval_text(Some(e)));
            let ratio = per(e.value, d_r).map_or(MISSING.into(), significant);
            ui.label(format!("{ratio} × D_r⁰"));
            ui.end_row();
        }
    });
}

fn log_points(t: &[f64], c: &[f64]) -> PlotPoints<'static> {
    // Decayed correlations are noise about zero, which has no logarithm.
    t.iter()
        .zip(c)
        .filter(|&(_, &c)| c > 1e-3)
        .map(|(&t, &c)| [t, c.log10()])
        .collect::<Vec<_>>()
        .into()
}

/// The dynamic run's block in MC stats: where it is, how it moves, and
/// what it holds on the GPU.
pub fn stats(ui: &mut egui::Ui, run: &Run) {
    ui.strong("Dynamics");
    grid("dmc_stats").striped(true).show(ui, |ui| {
        let report = run.report();
        let mut rows = vec![
            (
                "DMC acceptance",
                "Accepted fraction of the small diffusive moves; near 1 when dilute, \
                 lower as neighbours block moves",
                show_or_dash(report.acceptance, 3),
            ),
            (
                "Frames",
                "Production frames observed, every frame interval",
                report.frames.to_string(),
            ),
            (
                "Frame interval",
                "Physical time between frames, a whole number of sweeps",
                format!("{} ns", significant(report.frame_interval)),
            ),
        ];
        if let Run::Live(live) = run {
            rows.extend(live_rows(live));
        }
        crate::manybody::stats::rows(ui, &rows);
    });
}

fn live_rows(live: &Live) -> Vec<(&'static str, &'static str, String)> {
    let (p, gpu) = (live.progress, live.run.gpu_status());
    let total = live.duration();
    let mut rows = vec![
        (
            "Phase",
            "Burn-in decorrelates the copies; only production is observed",
            phase_label(p.phase).to_string(),
        ),
        (
            "Sweeps",
            "Completed sweeps per copy; one sweep is one time step for every molecule",
            p.completed_sweeps.to_string(),
        ),
        (
            "Time",
            "Physical time completed, on the proposal clock",
            format!("{:.1} of {total:.0} ns", p.time),
        ),
        (
            "GPU table",
            "The scan's energy table as uploaded",
            table_text(&gpu),
        ),
        (
            "GPU queue",
            "Submissions and frame readbacks still on the GPU",
            format!(
                "{} · {}",
                gpu.outstanding_submissions, gpu.pending_readbacks
            ),
        ),
    ];
    if let Some([t, r]) = live.run.step_clock() {
        rows.push((
            "Accepted step",
            "Accepted squared steps per attempt over the proposed variance, for \
             translation and rotation: a diagnostic of the time step",
            format!("{t:.3} · {r:.3}"),
        ));
    }
    rows
}
