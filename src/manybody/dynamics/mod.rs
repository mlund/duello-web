//! Dynamic MC in the Manybody tab: after ordinary MC equilibrates, copies
//! of the box diffuse on the GPU, giving self-diffusion and rotation.

pub mod experimental;
mod inputs;
pub mod panes;
mod preview;
mod section;

use crate::budget::{retune_gpu, Instant};
use crate::compute::Scan;
use crate::transport::{Action, Phase as Transport};
use duello::archive::StructureFile;
use duello::dmc::{
    DynamicProgress, DynamicRecord, DynamicReference, DynamicReport, DynamicRun, DynamicSpec,
    DynamicsError, Gpu, Phase,
};
use duello::nbody::Frame;
pub use inputs::{Defaults, DynamicInputs};
use preview::{Preview, Upload};
use std::borrow::Cow;
use std::sync::mpsc;

/// The live report's bootstrap is redone at most this often (s): it costs
/// milliseconds, and frames can land every UI frame.
const REPORT_INTERVAL: f64 = 0.5;

/// What Run does; chosen before a run, as the panes differ.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Mode {
    /// Metropolis MC, sampling structure and scattering.
    #[default]
    Equilibrium,
    /// Metropolis MC to equilibrate, then Dynamic MC on the GPU.
    Dynamics,
}

/// A dynamic run from a session file; shown and saved again as it was.
pub struct Saved {
    pub record: DynamicRecord,
    pub trajectory: Option<Vec<u8>>,
}

/// What an MC run hands over once in production; fixed at Run, so a
/// failing reference stops the run from starting at all.
pub struct Handover {
    reference: DynamicReference,
    spec: DynamicSpec,
    /// Revision of the scan the MC run equilibrates on.
    revision: u64,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum State {
    Running,
    Paused,
    /// Done, or stopped: the GPU work behind a stopped run is gone.
    Ended,
}

/// A launched run, with the spec it was launched with for saving.
pub struct Live {
    run: DynamicRun,
    spec: DynamicSpec,
    progress: DynamicProgress,
    state: State,
    /// What the panes show, refreshed every `REPORT_INTERVAL`.
    report: DynamicReport,
    /// Progress the report was taken at, and when.
    reported: (DynamicProgress, Instant),
}

impl Live {
    /// Burn-in and production, ns.
    fn duration(&self) -> f64 {
        self.spec.burn_in + self.spec.production
    }

    fn refresh_report(&mut self) {
        let (at, when) = self.reported;
        let due = when.elapsed().as_secs_f64() >= REPORT_INTERVAL || self.state == State::Ended;
        if at != self.progress && due {
            self.report = self.run.report();
            self.reported = (self.progress, Instant::now());
        }
    }
}

/// What the panes show and Save writes: a run launched here, or opened.
// One per tab, so its size doesn't matter.
#[allow(clippy::large_enum_variant)]
pub enum Run {
    Live(Live),
    Saved(Saved),
}

impl Run {
    pub fn report(&self) -> &DynamicReport {
        match self {
            Self::Live(l) => &l.report,
            Self::Saved(s) => &s.record.report,
        }
    }

    /// For saving, so the live report is taken afresh.
    pub fn record(&self) -> Cow<'_, DynamicRecord> {
        match self {
            Self::Live(l) => Cow::Owned(DynamicRecord {
                spec: l.spec.clone(),
                report: l.run.report(),
            }),
            Self::Saved(s) => Cow::Borrowed(&s.record),
        }
    }

    pub fn trajectory(&self) -> Option<&[u8]> {
        match self {
            Self::Live(l) => l.run.trajectory(),
            Self::Saved(s) => s.trajectory.as_deref(),
        }
    }

    fn live_mut(&mut self) -> Option<&mut Live> {
        match self {
            Self::Live(l) => Some(l),
            Self::Saved(_) => None,
        }
    }
}

enum GpuSlot {
    /// Not asked for until Dynamics is chosen, so Equilibrium runs never
    /// wait on an adapter.
    Unrequested,
    Requesting(mpsc::Receiver<Result<Gpu, DynamicsError>>),
    Ready(Gpu),
    Missing,
}

/// A GPU setup in flight, and the spec it launches with.
struct Starting {
    spec: DynamicSpec,
    run: mpsc::Receiver<Result<DynamicRun, DynamicsError>>,
}

/// The Dynamics side of the tab, from choosing the mode to the saved
/// record. Once a run is handed over, the tab's transport drives it.
pub struct Dynamics {
    mode: Mode,
    inputs: DynamicInputs,
    gpu: GpuSlot,
    preview: Option<Preview>,
    upload: Option<Upload>,
    starting: Option<Starting>,
    result: Option<Run>,
    /// Sweeps asked of the GPU per UI frame, tuned by `retune_gpu`.
    sweeps_per_frame: u64,
}

impl Default for Dynamics {
    fn default() -> Self {
        Self {
            mode: Mode::default(),
            inputs: DynamicInputs::default(),
            gpu: GpuSlot::Unrequested,
            preview: None,
            upload: None,
            starting: None,
            result: None,
            sweeps_per_frame: 1,
        }
    }
}

impl Dynamics {
    pub fn mode(&self) -> Mode {
        self.mode
    }

    #[cfg(test)]
    pub fn inputs(&self) -> &DynamicInputs {
        &self.inputs
    }

    pub fn shown(&self) -> Option<&Run> {
        self.result.as_ref()
    }

    /// Copies of a launched run, which the Simulation pane then shows.
    pub fn copies(&self) -> Option<usize> {
        self.live().map(|l| l.spec.copies)
    }

    /// The latest settled pose of `copy`.
    pub fn frame(&self, copy: usize) -> Option<&Frame> {
        self.live()?.run.frame(copy)
    }

    fn live(&self) -> Option<&Live> {
        match self.result.as_ref()? {
            Run::Live(l) => Some(l),
            Run::Saved(_) => None,
        }
    }

    /// Replaces any run with a session's; a saved one brings its mode and inputs.
    pub fn show_opened(&mut self, saved: Option<Saved>) {
        self.starting = None;
        self.mode = match &saved {
            Some(saved) => {
                self.inputs.restore(&saved.record.spec);
                Mode::Dynamics
            }
            None => {
                self.inputs.forget_session();
                Mode::Equilibrium
            }
        };
        self.result = saved.map(Run::Saved);
    }

    /// Drops shown results, live or opened; the inputs stay.
    pub fn clear_results(&mut self) {
        self.result = None;
    }

    /// The transport's phase while a setup or run is underway; None when
    /// the MC run drives it.
    pub fn phase(&self) -> Option<Transport> {
        if self.starting.is_some() {
            return Some(Transport::Starting);
        }
        match self.live()?.state {
            State::Running => Some(Transport::Running),
            State::Paused => Some(Transport::Paused),
            State::Ended => None,
        }
    }

    /// The transport's actions, while [`Self::phase`] is Some.
    pub fn act(&mut self, action: Action) {
        if action == Action::Stop && self.starting.take().is_some() {
            return;
        }
        let Some(live) = self.result.as_mut().and_then(Run::live_mut) else {
            return;
        };
        live.state = match (action, live.state) {
            (_, State::Ended) => State::Ended,
            (Action::Pause, _) => State::Paused,
            (Action::Resume, _) => State::Running,
            // Work already on the GPU still lands; the browser can't cancel it.
            (Action::Stop, _) => State::Ended,
            (_, state) => state,
        };
        live.refresh_report();
    }

    /// The status line while handed over.
    pub fn status(&self) -> Option<String> {
        let live = self.live().filter(|_| self.phase().is_some())?;
        let paused = if live.state == State::Paused {
            "Paused · "
        } else {
            ""
        };
        let phase = phase_label(live.progress.phase);
        Some(format!(
            "{paused}Dynamics {phase} · {:.0} ns",
            live.progress.time
        ))
    }

    pub fn gpu_availability(&self) -> GpuAvailability {
        match self.gpu {
            GpuSlot::Unrequested | GpuSlot::Requesting(_) => GpuAvailability::Requesting,
            GpuSlot::Ready(_) => GpuAvailability::Ready,
            GpuSlot::Missing => GpuAvailability::Missing,
        }
    }

    /// Why Run can't start; `structure` is the scanned molecule's, if known.
    /// A table the GPU refuses blocks too, before the MC equilibration is
    /// spent on a launch that must fail.
    pub fn blocker(
        &mut self,
        structure: bool,
        scan: Option<Scan>,
        n_bodies: usize,
    ) -> Option<&'static str> {
        let structure = structure || self.inputs.diffusion_given();
        let blocked = blocker(self.mode, self.gpu_availability(), structure);
        if blocked.is_some() {
            return blocked;
        }
        let refused = scan
            .and_then(|scan| self.upload_check(scan, n_bodies))
            .is_some_and(|u| u.status.is_err());
        refused.then_some("The scan's table can't go on this GPU; see the Dynamics section")
    }

    /// The next run's GPU footprint on this adapter; None until one is found.
    fn upload_check(&mut self, scan: Scan, n_bodies: usize) -> Option<&Upload> {
        let copies = self.inputs.copies;
        preview::refresh_upload(&mut self.upload, &self.gpu, scan, n_bodies, copies)
    }

    /// Waiting on the GPU: an adapter, a setup, or work in flight, which
    /// still lands after Stop.
    pub fn is_busy(&self) -> bool {
        matches!(self.gpu, GpuSlot::Requesting(_))
            || matches!(self.phase(), Some(Transport::Starting | Transport::Running))
            || self.live().is_some_and(|l| {
                let gpu = l.run.gpu_status();
                gpu.outstanding_submissions + gpu.pending_readbacks > 0
            })
    }

    /// Asked once, when Dynamics is first chosen.
    fn request_gpu(&mut self) {
        if matches!(self.gpu, GpuSlot::Unrequested) {
            self.gpu = GpuSlot::Requesting(crate::manybody::spawn(Gpu::request()));
        }
    }

    fn poll_gpu(&mut self) {
        let GpuSlot::Requesting(rx) = &self.gpu else {
            return;
        };
        self.gpu = match rx.try_recv() {
            Err(mpsc::TryRecvError::Empty) => return,
            Ok(Ok(gpu)) => GpuSlot::Ready(gpu),
            Ok(Err(_)) | Err(mpsc::TryRecvError::Disconnected) => GpuSlot::Missing,
        };
    }

    /// What Run in Dynamics mode will hand over, from the previewed reference.
    /// Checks the GPU upload too, so a table that can't go up stops the
    /// run before its equilibration.
    pub fn plan(
        &mut self,
        scan: Scan,
        structure: Option<&StructureFile>,
        millimolar: f64,
        n_bodies: usize,
    ) -> Result<Handover, String> {
        let spec = DynamicSpec {
            contact: scan.contact,
            ..self.inputs.spec(millimolar)
        };
        let preview = Preview::refresh(&mut self.preview, scan, structure, &spec);
        let reference = preview.reference.clone().map_err(|e| e.to_string())?;
        if let Some(upload) = self.upload_check(scan, n_bodies) {
            upload.status.as_ref().map_err(|e| e.to_string())?;
        }
        Ok(Handover {
            reference,
            spec,
            revision: scan.revision,
        })
    }

    /// The MC run reached production: launch on its frames. The archive is
    /// copied into the setup, which the browser can't block on.
    pub fn handover(
        &mut self,
        scan: Scan,
        frames: Vec<Frame>,
        equilibrated: bool,
        handover: Handover,
    ) -> Result<(), String> {
        let Handover {
            reference,
            spec,
            revision,
        } = handover;
        // The frames and reference belong to that scan's table.
        if revision != scan.revision {
            return Err("the scan changed during equilibration; press Run again".into());
        }
        let GpuSlot::Ready(gpu) = &self.gpu else {
            return Err(DynamicsError::NoGpu.to_string());
        };
        let (gpu, archive, launched) = (gpu.clone(), scan.archive.clone(), spec.clone());
        let setup = async move {
            DynamicRun::start(&archive, reference, &frames, equilibrated, spec, &gpu).await
        };
        self.starting = Some(Starting {
            spec: launched,
            run: crate::manybody::spawn(setup),
        });
        Ok(())
    }

    /// Every UI frame: the GPU request, a setup, and the run's next budget.
    /// An error ends the run; the tab shows it.
    pub fn tick(&mut self) -> Result<(), String> {
        if self.mode == Mode::Dynamics {
            self.request_gpu();
        }
        self.poll_gpu();
        self.poll_start()?;
        self.advance()
    }

    fn poll_start(&mut self) -> Result<(), String> {
        let Some(starting) = self.starting.take() else {
            return Ok(());
        };
        match starting.run.try_recv() {
            Err(mpsc::TryRecvError::Empty) => self.starting = Some(starting),
            Err(mpsc::TryRecvError::Disconnected) => return Err("GPU setup was lost".into()),
            Ok(run) => self.launch(run.map_err(|e| e.to_string())?, starting.spec),
        }
        Ok(())
    }

    fn launch(&mut self, run: DynamicRun, spec: DynamicSpec) {
        let progress = run.progress();
        let report = run.report();
        self.result = Some(Run::Live(Live {
            run,
            spec,
            progress,
            state: State::Running,
            report,
            reported: (progress, Instant::now()),
        }));
        self.sweeps_per_frame = 1;
    }

    /// Folds in finished GPU work, then, if running, asks for more within
    /// a budget tuned by what the GPU completed since the last frame.
    fn advance(&mut self) -> Result<(), String> {
        let Some(live) = self.result.as_mut().and_then(Run::live_mut) else {
            return Ok(());
        };
        let before = live.progress.completed_sweeps;
        let running = live.state == State::Running;
        let step = live
            .run
            .step(if running { self.sweeps_per_frame } else { 0 });
        live.progress = step.map_err(|e| {
            live.state = State::Ended;
            e.to_string()
        })?;
        if live.progress.phase == Phase::Done {
            live.state = State::Ended;
        } else if running {
            let done = live.progress.completed_sweeps - before;
            let outstanding = live.run.gpu_status().outstanding_submissions;
            self.sweeps_per_frame = retune_gpu(self.sweeps_per_frame, done, outstanding);
        }
        live.refresh_report();
        Ok(())
    }
}

pub fn phase_label(phase: Phase) -> &'static str {
    match phase {
        Phase::BurnIn => "burn-in",
        Phase::Production => "production",
        Phase::Done => "done",
    }
}

/// Whether the browser has given a GPU for dynamics; requested once.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GpuAvailability {
    Requesting,
    Ready,
    Missing,
}

/// Why Run can't start in `mode`, if it can't. `structure` is whether D_t⁰
/// can be found: a scanned structure, or diffusion given in the session.
pub fn blocker(mode: Mode, gpu: GpuAvailability, structure: bool) -> Option<&'static str> {
    if mode == Mode::Equilibrium {
        return None;
    }
    match gpu {
        GpuAvailability::Requesting => Some("Looking for a GPU…"),
        GpuAvailability::Missing => {
            Some("Dynamics needs a GPU: use a browser with WebGPU (Chrome 113+, Edge 113+)")
        }
        GpuAvailability::Ready if !structure => Some(
            "Dynamics needs the scanned molecule's structure for D_t⁰: load its PDB in \
             Onebody and scan it",
        ),
        GpuAvailability::Ready => None,
    }
}

/// A finished dynamic record with experimental values, for tests.
#[cfg(test)]
pub fn sample_record() -> duello::dmc::DynamicRecord {
    use duello::dmc::{
        DynamicRecord, DynamicReference, DynamicReport, DynamicSpec, Estimate, ExperimentalView,
        WindowCheck,
    };
    let ci = |value: f64, lo: f64, hi: f64| Estimate {
        value,
        ci95: Some([lo, hi]),
    };
    let reference = DynamicReference {
        d_t: 10.98,
        d_r: 0.02,
        viscosity: Some(0.89e-3),
        time_step: 0.011,
        translation_sigma: 0.5,
        rotation_sigma: 0.02,
        model: "beads".into(),
        hydro_context: None,
    };
    let lag = vec![0.1, 1.0, 10.0];
    let some = |v: &[f64]| v.iter().map(|&x| Some(x)).collect();
    let report = DynamicReport {
        reference,
        acceptance: Some(0.7),
        frames: 100,
        msd: vec![5.0, 30.0, 250.0],
        d_eff: some(&[8.0, 5.0, 4.1]),
        msd_slope: some(&[0.9, 0.95, 1.0]),
        c1: vec![0.99, 0.9, 0.5],
        c2: vec![0.97, 0.75, 0.2],
        trace_q: vec![0.01, 0.1, 0.4],
        d_t: Some(ci(4.14, 4.11, 4.17)),
        d_axes: None,
        d_rot: Some(ci(0.01, 0.009, 0.011)),
        d_rot_axes: None,
        fit_window: Some([1.0, 10.0]),
        window_check: Some(WindowCheck::Confirmed),
        window_start_doubled: None,
        rms_over_rg: Some(3.0),
        tau: [Some(ci(50.0, 45.0, 55.0)), Some(ci(17.0, 15.6, 18.3))],
        frame_interval: 0.11,
        equilibrated: true,
        trajectory_truncated: false,
        experimental: ExperimentalView {
            d_self: Some(ci(41.4, 41.1, 41.7)),
            d_self_ratio: Some(ci(0.377, 0.374, 0.380)),
            tau_c: Some(ci(17.0, 15.6, 18.3)),
            tau_c_ratio: Some(ci(2.1, 1.9, 2.3)),
            microviscosity: Some(Estimate {
                value: 2.36,
                ci95: None,
            }),
            concentration: 286.0,
        },
        rescaled: None,
        lag,
    };
    DynamicRecord {
        spec: DynamicSpec::default(),
        report,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Equilibrium runs need neither; Dynamics says what is missing, GPU first,
    /// as without one no structure helps.
    #[test]
    fn dynamics_is_blocked_until_a_gpu_and_a_structure_are_there() {
        use GpuAvailability::{Missing, Ready, Requesting};
        for gpu in [Requesting, Ready, Missing] {
            assert_eq!(blocker(Mode::Equilibrium, gpu, false), None);
        }
        let why = |gpu, structure| blocker(Mode::Dynamics, gpu, structure).unwrap_or("");
        assert!(why(Requesting, true).contains("Looking for"));
        assert!(why(Missing, true).contains("WebGPU"));
        assert!(why(Missing, false).contains("WebGPU"));
        assert!(why(Ready, false).contains("Onebody"));
        assert_eq!(blocker(Mode::Dynamics, Ready, true), None);
    }

    /// Run in Dynamics mode equilibrates, hands over at production, and
    /// the GPU run finishes with frames; the previewed upload is what
    /// start put on the GPU. Needs an adapter; skips without one.
    #[test]
    #[ignore = "needs a GPU"]
    fn dynamics_mode_runs_from_equilibration_to_done_on_the_gpu() {
        use crate::manybody::ManybodyTab;
        use std::time::{Duration, Instant};
        let archive = crate::test_archive::archive();
        let mut tab = ManybodyTab {
            n_bodies: 8,
            copies: 1,
            ..Default::default()
        };
        tab.dynamics.mode = Mode::Dynamics;
        tab.dynamics.inputs.restore(&DynamicSpec {
            copies: 2,
            burn_in: 0.05,
            production: 1.0,
            frame_interval: 0.05,
            time_step: Some(0.01),
            diffusion: Some([10.0, 0.02]),
            ..DynamicSpec::default()
        });
        tab.dynamics.tick().unwrap();
        let GpuSlot::Ready(gpu) = &tab.dynamics.gpu else {
            return eprintln!("no GPU adapter; skipped");
        };
        let limits = gpu.limits();
        let preview = Upload::refresh(&mut None, Scan::new(&archive, 0), 8, 2, &limits)
            .status
            .clone();
        tab.start(Scan::new(&archive, 0), None, 0.01);
        assert!(tab.error.is_none(), "{:?}", tab.error);
        let deadline = Instant::now() + Duration::from_secs(120);
        while tab.dynamics.phase().is_some() || tab.dynamics.live().is_none() {
            assert!(Instant::now() < deadline, "timed out");
            assert!(tab.error.is_none(), "{:?}", tab.error);
            tab.tick(Some(Scan::new(&archive, 0)));
            std::thread::sleep(Duration::from_millis(1));
        }
        let live = tab.dynamics.live().unwrap();
        assert_eq!(live.progress.phase, Phase::Done);
        assert!(!tab.running, "the MC run stops once handed over");
        assert_eq!(
            tab.phase(),
            crate::transport::Phase::Idle,
            "done is idle, not paused"
        );
        let report = tab.dynamics.shown().unwrap().report();
        assert!(report.frames >= 20, "{}", report.frames);
        // The 3D view follows the GPU copies, not the stopped MC run.
        assert_eq!(tab.dynamics.copies(), Some(2));
        assert!(tab.dynamics.frame(1).is_some());
        let status = live.run.gpu_status();
        let preview = preview.unwrap();
        assert_eq!(
            (status.table_bytes, status.precision, status.total_bytes),
            (preview.table_bytes, preview.precision, preview.total_bytes)
        );
    }

    /// A tab showing an opened dynamic run.
    fn opened_dynamics() -> crate::manybody::ManybodyTab {
        let mut tab = crate::manybody::ManybodyTab {
            n_bodies: 8,
            copies: 1,
            ..Default::default()
        };
        let mut record = sample_record();
        record.spec.diffusion = Some([10.0, 0.02]);
        tab.show_opened(
            None,
            Some(Saved {
                record,
                trajectory: None,
            }),
        );
        tab
    }

    /// Else Save would pair a new MC run with dynamics it didn't produce.
    #[test]
    fn an_equilibrium_run_replaces_earlier_dynamics() {
        let mut tab = opened_dynamics();
        tab.dynamics.mode = Mode::Equilibrium;
        tab.start(Scan::new(&crate::test_archive::archive(), 0), None, 0.01);
        assert!(tab.run.is_some());
        assert!(tab.dynamics.shown().is_none());
        assert!(tab.saved_parts().dynamics.is_none());
    }

    /// As for MC runs, a start that fails keeps what was shown, and leaves
    /// nothing armed behind it.
    #[test]
    fn a_failed_dynamics_start_keeps_the_last_results() {
        let mut tab = opened_dynamics();
        assert_eq!(tab.dynamics.mode, Mode::Dynamics);
        tab.copies = 0;
        tab.start(Scan::new(&crate::test_archive::archive(), 0), None, 0.01);
        assert!(tab.error.is_some(), "zero copies must not start");
        assert!(tab.dynamics.shown().is_some());
        assert!(tab.handover.is_none() && !tab.is_active());
    }

    /// A session without dynamics shows its equilibrium panes.
    #[test]
    fn opening_a_session_without_dynamics_returns_to_equilibrium() {
        let mut tab = opened_dynamics();
        tab.show_opened(None, None);
        assert_eq!(tab.dynamics.mode, Mode::Equilibrium);
        assert!(tab.dynamics.shown().is_none());
    }

    /// A run stopped before its handover has no dynamics; earlier ones
    /// would be saved as if it had produced them.
    #[test]
    fn a_dynamics_run_stopped_before_handover_leaves_no_earlier_dynamics_to_save() {
        let archive = crate::test_archive::archive();
        let mut tab = opened_dynamics();
        tab.start(Scan::new(&archive, 0), None, 0.01);
        assert!(tab.handover.is_some(), "{:?}", tab.error);
        tab.tick(Some(Scan::new(&archive, 0)));
        assert!(tab.handover.is_some(), "still equilibrating");
        tab.stop();
        let parts = tab.saved_parts();
        assert!(
            parts.run.is_none() || parts.dynamics.is_none(),
            "Save pairs the new MC run with dynamics from an earlier, unrelated run"
        );
    }

    /// D's given by one session must not unblock or feed a run after
    /// opening another session that gave none.
    #[test]
    fn a_session_without_dynamics_drops_the_previous_sessions_given_ds() {
        let mut tab = opened_dynamics();
        tab.show_opened(None, None);
        tab.dynamics.mode = Mode::Dynamics;
        tab.start(Scan::new(&crate::test_archive::archive(), 0), None, 0.01);
        assert!(
            tab.handover.is_none(),
            "armed without a structure, on D's from the previously opened session"
        );
    }

    /// The frames are the MC run's, so dynamics must run on its scan, not
    /// whichever is loaded when production comes.
    #[test]
    fn the_handover_refuses_a_scan_other_than_the_mc_runs() {
        use crate::manybody::ManybodyTab;
        use std::time::{Duration, Instant};
        let archive = crate::test_archive::archive();
        // Same settings and molecule, another table: only the revision tells.
        let other = crate::test_archive::attractive();
        assert_eq!(
            (&other.settings, &other.bodies[0]),
            (&archive.settings, &archive.bodies[0])
        );
        let mut tab = ManybodyTab {
            n_bodies: 8,
            copies: 1,
            ..Default::default()
        };
        tab.dynamics.mode = Mode::Dynamics;
        tab.dynamics.inputs.restore(&DynamicSpec {
            copies: 2,
            burn_in: 0.05,
            production: 1.0,
            frame_interval: 0.05,
            time_step: Some(0.01),
            diffusion: Some([10.0, 0.02]),
            ..DynamicSpec::default()
        });
        tab.start(Scan::new(&archive, 0), None, 0.01);
        assert!(tab.handover.is_some(), "{:?}", tab.error);
        let deadline = Instant::now() + Duration::from_secs(120);
        // The user loads another scan while the MC run equilibrates.
        while tab.handover.is_some() {
            assert!(Instant::now() < deadline, "timed out");
            tab.tick(Some(Scan::new(&other, 1)));
        }
        assert!(
            tab.dynamics.starting.is_none() && tab.dynamics.live().is_none(),
            "dynamics launched on a scan the MC run never equilibrated on"
        );
        assert!(tab
            .error
            .as_deref()
            .is_some_and(|e| e.contains("scan changed")));
    }

    /// The handover lives and dies with its MC run: stopped or failed, the
    /// tab is idle with nothing left to launch.
    #[test]
    fn stopping_the_mc_run_drops_its_handover() {
        let mut tab = opened_dynamics();
        tab.start(Scan::new(&crate::test_archive::archive(), 0), None, 0.01);
        assert!(tab.handover.is_some(), "{:?}", tab.error);
        tab.stop();
        assert!(tab.handover.is_none());
        assert_eq!(tab.phase(), crate::transport::Phase::Idle);
        assert!(!tab.is_active());
    }

    /// The radio picks the next run; the panes show the results on screen,
    /// which are what Save writes.
    #[test]
    fn panes_follow_the_results_shown_not_the_next_runs_mode() {
        let mut tab = opened_dynamics();
        tab.dynamics.mode = Mode::Equilibrium;
        assert_eq!(tab.shown_mode(), Mode::Dynamics);
        assert!(tab.handed_over());

        tab.start(Scan::new(&crate::test_archive::archive(), 0), None, 0.01);
        assert_eq!(
            tab.shown_mode(),
            Mode::Equilibrium,
            "a live run is its mode's"
        );
        tab.stop();
        tab.dynamics.mode = Mode::Dynamics;
        assert_eq!(
            tab.shown_mode(),
            Mode::Equilibrium,
            "an MC result stays shown"
        );
        assert!(!tab.handed_over());
    }

    /// Stopped before production, a Dynamics-mode run handed nothing over.
    #[test]
    fn a_run_stopped_while_equilibrating_was_not_handed_over() {
        let mut tab = opened_dynamics();
        tab.start(Scan::new(&crate::test_archive::archive(), 0), None, 0.01);
        assert_eq!(
            tab.shown_mode(),
            Mode::Dynamics,
            "equilibrating for dynamics"
        );
        tab.stop();
        assert!(!tab.handed_over());
    }

    /// A tab showing an MC run (8 bodies, 20 ticks) with the dynamic run it
    /// handed over to, as a session opens one.
    fn handed_over_tab(trajectory: Option<Vec<u8>>) -> crate::manybody::ManybodyTab {
        use crate::manybody::results::Opened;
        let archive = crate::test_archive::archive();
        let mut live = crate::manybody::ManybodyTab {
            n_bodies: 8,
            copies: 1,
            ..Default::default()
        };
        live.start(Scan::new(&archive, 0), None, 0.01);
        for _ in 0..20 {
            live.tick(Some(Scan::new(&archive, 0)));
        }
        live.stop();
        let record = (live.results())
            .expect("20 ticks of an 8-body run report progress")
            .record()
            .into_owned();
        let mut tab = opened_dynamics();
        tab.show_opened(
            Some(Opened { record, trajectory }),
            Some(Saved {
                record: sample_record(),
                trajectory: None,
            }),
        );
        assert!(tab.handed_over());
        tab
    }

    /// Handed over, MC stats shows U/N at handover and the Dynamics block;
    /// a download of the Metropolis averages and S(q) it hides would save
    /// what is not shown.
    #[test]
    fn a_handed_over_runs_stats_offer_no_hidden_equilibrium_downloads() {
        let mut tab = handed_over_tab(None);
        let texts = crate::widgets::painted_texts(|ui| tab.ui_stats(ui));
        assert!(texts.iter().any(|t| t == "U/N at handover"), "{texts:?}");
        assert!(
            !texts.iter().any(|t| t == "Curve (.csv)"),
            "offers the Metropolis averages and S(q) the handed-over panes hide: {texts:?}"
        );
    }

    /// Handed over, the MC run's results are hidden and came from one
    /// production step, so Save leaves the MC run out: the file holds the
    /// dynamic run, and reopens on it with its statistics.
    #[test]
    fn save_after_handover_omits_the_mc_run() {
        let tab = handed_over_tab(Some(vec![1, 2, 3]));
        let parts = tab.saved_parts();
        assert!(parts.run.is_none() && parts.trajectory.is_none());

        let mut reopened = crate::manybody::ManybodyTab::default();
        let saved = parts.dynamics.map(|d| Saved {
            record: d.into_owned(),
            trajectory: None,
        });
        reopened.show_opened(None, saved);
        assert_eq!(reopened.shown_mode(), Mode::Dynamics);
        let texts = crate::widgets::painted_texts(|ui| reopened.ui_stats(ui));
        assert!(texts.iter().any(|t| t == "DMC acceptance"), "{texts:?}");
    }

    /// A table the GPU refuses blocks Run, so the MC equilibration isn't
    /// spent on a launch that must fail; fewer bodies are checked afresh.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_refused_upload_blocks_run() {
        let archive = crate::test_archive::archive();
        let mut dynamics = Dynamics {
            mode: Mode::Dynamics,
            ..Default::default()
        };
        dynamics.inputs.copies = 65_535;
        dynamics.tick().unwrap();
        let GpuSlot::Ready(_) = &dynamics.gpu else {
            return eprintln!("no GPU adapter; skipped");
        };
        let scan = Some(Scan::new(&archive, 3));
        // N × copies past the GPU's dispatch budget.
        let why = dynamics.blocker(true, scan, 1_000).unwrap_or("");
        assert!(why.contains("can't go on this GPU"), "{why}");
        assert_eq!(dynamics.blocker(true, scan, 2), None);
    }
}
