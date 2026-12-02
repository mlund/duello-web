//! The left panel's mode toggle and Dynamics inputs.

use super::inputs::default_production;
use super::preview::{refresh_upload, Preview};
use super::{phase_label, Defaults, DynamicInputs, Dynamics, Mode};
use crate::compute::Scan;
use crate::manybody::TRAJECTORY_MEMORY;
use crate::widgets::{grid, Overridable};
use duello::archive::StructureFile;
use duello::dmc::{DynamicReference, GpuStatus};

const MIB: f64 = (1 << 20) as f64;

impl Dynamics {
    /// Chosen between runs only: the panes and inputs differ.
    pub fn ui_mode(&mut self, ui: &mut egui::Ui, enabled: bool) {
        ui.add_enabled_ui(enabled, |ui| {
            ui.horizontal(|ui| {
                ui.label("Mode");
                ui.radio_value(&mut self.mode, Mode::Equilibrium, "Equilibrium")
                    .on_hover_text("Metropolis MC: structure, scattering and g(r)");
                ui.radio_value(&mut self.mode, Mode::Dynamics, "Dynamics")
                    .on_hover_text(
                        "Equilibrate with Metropolis MC, then propagate copies of the box \
                         with Dynamic MC on the GPU: self-diffusion and rotation in the \
                         crowded solution",
                    );
            })
        })
        .response
        .on_disabled_hover_text("Stop the run to change mode");
    }

    /// Inputs of the next dynamic run, previewed before any GPU work.
    pub fn ui_section(
        &mut self,
        ui: &mut egui::Ui,
        scan: Scan,
        structure: Option<&StructureFile>,
        millimolar: f64,
        n_bodies: usize,
    ) {
        // Disjoint fields, so the inputs stay editable beside the preview.
        let Self {
            inputs,
            preview,
            upload,
            gpu,
            ..
        } = self;
        let spec = inputs.spec(millimolar);
        let preview = Preview::refresh(preview, scan, structure, &spec);
        match &preview.reference {
            Ok(r) => reference_rows(ui, r),
            Err(e) => {
                ui.colored_label(ui.visuals().error_fg_color, e.to_string());
            }
        }
        grid("dynamics_inputs").show(ui, |ui| {
            clock_inputs(ui, inputs, preview.defaults);
            run_inputs(ui, inputs, millimolar);
        });
        if let Ok(r) = &preview.reference {
            step_sizes(ui, r);
        }
        ui.checkbox(&mut inputs.record_trajectory, "Record trajectory")
            .on_hover_text(format!(
                "Keep production frames ({TRAJECTORY_MEMORY}) for the .traj download \
                 and the saved session"
            ));
        if let Some(upload) = refresh_upload(upload, gpu, scan, n_bodies, inputs.copies) {
            upload_row(ui, &upload.status);
        }
    }

    /// The run's progress in physical time; the status line names its phase.
    pub fn ui_progress(&self, ui: &mut egui::Ui) {
        let Some(live) = self.live() else { return };
        let p = live.progress;
        let total = live.duration();
        ui.add(
            egui::ProgressBar::new((p.time / total) as f32).text(format!(
                "{} · {:.0} of {total:.0} ns",
                phase_label(p.phase),
                p.time
            )),
        )
        .on_hover_text("Physical time of completed sweeps, on the proposal clock");
    }
}

fn clock_inputs(ui: &mut egui::Ui, inputs: &mut DynamicInputs, defaults: Option<Defaults>) {
    Overridable {
        label: "Viscosity",
        unit: "mPa·s",
        scale: 1e3,
        range: [0.1, 100.0],
        decimals: 3,
        hover: "Solvent viscosity η for D_t⁰ and D_r⁰. Default: water at the scan's \
                temperature (Kestin et al. 1978)",
    }
    .ui(
        ui,
        &mut inputs.viscosity,
        defaults.and_then(|d| d.viscosity),
    );
    Overridable {
        label: "Time step",
        unit: "ps",
        scale: 1e3,
        range: [0.01, 1e4],
        decimals: 2,
        hover: "Physical time per sweep, δt. Moves are Gaussian with σ_t² = 2D_t⁰δt \
                and σ_r² = 2D_r⁰δt. Default: σ_t = 0.5 Å, or σ_r = 0.1 rad if \
                smaller. Shorter steps follow the dynamics more closely but cost more \
                sweeps; at high concentration the default is not yet converged",
    }
    .ui(ui, &mut inputs.time_step, defaults.map(|d| d.time_step));
}

fn run_inputs(ui: &mut egui::Ui, inputs: &mut DynamicInputs, millimolar: f64) {
    ui.label("Burn-in");
    ui.add(
        egui::DragValue::new(&mut inputs.burn_in)
            .range(0.0..=1e5)
            .suffix(" ns"),
    )
    .on_hover_text(
        "Dynamic MC before observing, so the copies, started from the same \
         equilibrated boxes, decorrelate",
    );
    ui.end_row();
    Overridable {
        label: "Duration",
        unit: "ns",
        scale: 1.0,
        range: [1.0, 1e6],
        decimals: 0,
        hover: "Production time observed. Default grows with concentration, 100 ns \
                per mM within 200 ns–2 µs: crowded solutions need longer for D to \
                level off (about 2 µs at 20 mM lysozyme)",
    }
    .ui(
        ui,
        &mut inputs.production,
        Some(default_production(millimolar)),
    );
    ui.label("Copies");
    ui.add(egui::DragValue::new(&mut inputs.copies).range(1..=1024))
        .on_hover_text(
            "Independent boxes run side by side on the GPU; the 95% intervals are \
             bootstrapped over them, and need about 20 or more",
        );
    ui.end_row();
}

/// The energy table's size and precision on the GPU.
pub(super) fn table_text(s: &GpuStatus) -> String {
    let mib = s.table_bytes as f64 / MIB;
    format!("{mib:.0} MiB ({})", s.precision.name().to_lowercase())
}

fn reference_rows(ui: &mut egui::Ui, r: &DynamicReference) {
    let source = if r.hydro_context.is_some() {
        format!("hydrodynamics, {}", r.model)
    } else {
        r.model.clone()
    };
    ui.label(format!("D_t⁰ {:.2} Å²/ns ({source})", r.d_t))
        .on_hover_text(
            "Translational self-diffusion at infinite dilution, from the scanned structure \
         (hydrocrab bead model); results are reported relative to it",
        );
    ui.label(format!("D_r⁰ {:.4} /ns", r.d_r))
        .on_hover_text("Rotational diffusion at infinite dilution, isotropic mean");
}

fn step_sizes(ui: &mut egui::Ui, r: &DynamicReference) {
    ui.weak(format!(
        "σ_t {:.2} Å · σ_r {:.2}°",
        r.translation_sigma,
        r.rotation_sigma.to_degrees()
    ))
    .on_hover_text("Move sizes per sweep that the time step gives");
}

fn upload_row(ui: &mut egui::Ui, status: &Result<GpuStatus, duello::dmc::DynamicsError>) {
    match status {
        Ok(s) => {
            ui.label(format!("Table on GPU {}", table_text(s)))
                .on_hover_text(format!(
                    "The scan's energy table as uploaded, in {} binding(s); {:.0} MiB in all \
                 with the boxes. Half precision is used when full doesn't fit",
                    s.table_bindings,
                    s.total_bytes as f64 / MIB
                ));
        }
        Err(e) => {
            ui.colored_label(ui.visuals().error_fg_color, e.to_string());
        }
    }
}
