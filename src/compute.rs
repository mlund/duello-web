use duello::archive::{ScanArchive, StructureFile};
use duello::contact::{ContactSettings, CosoluteContact};
use duello::pair_scan::{Engine, PairScan, PairScanRequest, ScanProgress};
use duello::system::Source;
use duello::web_api::{GridSpec, ScanSettings};
use std::ops::ControlFlow;

/// Status of the computation.
pub enum ComputeStatus {
    Idle,
    Running {
        current_r: usize,
        total_r: usize,
        /// Counting contact slabs, after the energies.
        contact: bool,
    },
}

/// What a scan request adds to its settings, which the archive records.
#[derive(Clone, Debug, Default)]
pub struct ScanOptions {
    /// `None` sums exact pairs.
    pub grid: Option<GridSpec>,
    /// `Some` tabulates contact areas in a second pass.
    pub contact: Option<ContactSettings>,
}

impl ScanOptions {
    /// No grid means the exact kernel, as it always meant here.
    pub const fn engine(&self) -> Engine {
        match self.grid {
            Some(spec) => Engine::Auto(spec),
            None => Engine::Gpu,
        }
    }
}

pub type ComputeResult = ScanArchive;

/// A scan and its revision, which changes whenever the scan is replaced,
/// even by one with the same settings (another backend, another table):
/// work started on one scan tells it from the next by this.
#[derive(Clone, Copy)]
pub struct Scan<'a> {
    pub archive: &'a ComputeResult,
    pub revision: u64,
    /// Added to the scan's pair energy by runs started from it.
    pub contact: CosoluteContact,
}

#[cfg(test)]
impl<'a> Scan<'a> {
    /// Without a cosolute term.
    pub fn new(archive: &'a ComputeResult, revision: u64) -> Self {
        Self {
            archive,
            revision,
            contact: CosoluteContact::default(),
        }
    }
}

/// The panel's guess, before a scan, of what the core will decide: the same
/// contents and chains make a homo-dimer, which the B₂ normaliser needs.
pub fn same_molecule(a: &StructureFile, b: &StructureFile) -> bool {
    (&a.contents, &a.chains) == (&b.contents, &b.chains)
}

/// The core decides homo-dimers itself, from the same contents and chains.
fn request<'a>(
    settings: ScanSettings,
    contact: Option<ContactSettings>,
    [a, b]: &'a [StructureFile; 2],
) -> PairScanRequest<'a> {
    PairScanRequest {
        molecules: [Source::PdbBytes(&a.contents), Source::PdbBytes(&b.contents)],
        chains: [&a.chains, &b.chains],
        settings,
        extras: Default::default(),
        contact,
    }
}

fn prepare(
    settings: ScanSettings,
    options: ScanOptions,
    pair: &[StructureFile; 2],
) -> anyhow::Result<(PairScan, Engine)> {
    let engine = options.engine();
    Ok((
        PairScan::prepare(request(settings, options.contact, pair))?,
        engine,
    ))
}

/// Run the full scan pipeline synchronously (for native desktop).
#[cfg(not(target_arch = "wasm32"))]
pub fn run_scan_blocking(
    settings: ScanSettings,
    options: ScanOptions,
    pair: [StructureFile; 2],
    progress: impl Fn(ScanProgress) -> ControlFlow<()>,
) -> anyhow::Result<ComputeResult> {
    let (scan, engine) = prepare(settings, options, &pair)?;
    Ok(scan.run(engine, Some(&progress))?.archive)
}

/// Run the full scan pipeline asynchronously (for WASM). A GPU contact step
/// yields to the browser while it waits for its results; the CPU fallback
/// yields between short bursts. Either way the page repaints and Stop gets
/// through.
#[cfg(target_arch = "wasm32")]
pub async fn run_scan_async(
    settings: ScanSettings,
    options: ScanOptions,
    pair: [StructureFile; 2],
    progress: impl Fn(ScanProgress) -> ControlFlow<()>,
) -> anyhow::Result<ComputeResult> {
    let (scan, engine) = prepare(settings, options, &pair)?;
    let mut steps = scan.run_async(engine, Some(&progress)).await?;
    let mut burst = crate::budget::Instant::now();
    while step_contacts(&mut steps, &progress).await? {
        if burst.elapsed().as_secs_f64() * 1e3 > crate::budget::FRAME_BUDGET_MS {
            next_task().await;
            burst = crate::budget::Instant::now();
        }
    }
    steps.finish()
}

/// More poses of the contact pass, if any are left; reports them.
#[cfg(target_arch = "wasm32")]
async fn step_contacts(
    steps: &mut duello::pair_scan::ContactSteps,
    progress: impl Fn(ScanProgress) -> ControlFlow<()>,
) -> anyhow::Result<bool> {
    let Some((done, total)) = steps.step().await? else {
        return Ok(false);
    };
    let report = progress(ScanProgress::Contacts { done, total });
    anyhow::ensure!(report.is_continue(), "Scan cancelled");
    Ok(true)
}

/// Resolves on a later macrotask, after the browser has had a turn.
#[cfg(target_arch = "wasm32")]
async fn next_task() {
    let Some(window) = web_sys::window() else {
        return;
    };
    let promise = js_sys::Promise::new(&mut |resolve, _| {
        let _ = window.set_timeout_with_callback(&resolve);
    });
    let _ = wasm_bindgen_futures::JsFuture::from(promise).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The panel's homo-dimer hint, which picks the B₂ normaliser before a
    /// scan, agrees with what the scan records: names don't matter, chains do.
    #[test]
    fn the_homo_dimer_hint_matches_the_scan() {
        let file = |name: &str, chains: &[&str]| StructureFile {
            name: name.into(),
            contents: crate::onebody::tests::tripeptide(),
            chains: chains.iter().map(|c| c.to_string()).collect(),
        };
        let settings =
            crate::inputs::ScanInputs::default().settings(&Default::default(), &Default::default());
        for pair in [
            [file("a", &["A"]), file("renamed", &["A"])],
            [file("a", &["A"]), file("a", &[])],
        ] {
            let scan = PairScan::prepare(request(settings.clone(), None, &pair)).unwrap();
            assert_eq!(
                scan.settings().homo_dimer,
                same_molecule(&pair[0], &pair[1])
            );
        }
    }

    /// The panel's grid choice picks the engine: the grid where a GPU has
    /// one, else the exact pair kernel.
    #[test]
    fn options_map_to_an_engine() {
        let engine = |grid| {
            ScanOptions {
                grid,
                ..Default::default()
            }
            .engine()
        };
        let spec = GridSpec::default();
        assert_eq!(engine(Some(spec)), Engine::Auto(spec));
        assert_eq!(engine(None), Engine::Gpu);
    }
}
