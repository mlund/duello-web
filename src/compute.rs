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

/// What the scan will decide, asked before it runs: the B₂ normaliser needs it.
pub fn same_molecule(a: &StructureFile, b: &StructureFile) -> bool {
    let (sources, chains) = sources([a, b]);
    duello::pair_scan::same_molecule(&sources, chains)
}

fn sources([a, b]: [&StructureFile; 2]) -> ([Source<'_>; 2], [&[String]; 2]) {
    let molecules = [Source::PdbBytes(&a.contents), Source::PdbBytes(&b.contents)];
    (molecules, [&a.chains, &b.chains])
}

fn prepare(
    settings: ScanSettings,
    contact: Option<ContactSettings>,
    pair: &[StructureFile; 2],
) -> anyhow::Result<PairScan> {
    let (molecules, chains) = sources(pair.each_ref());
    PairScan::prepare(PairScanRequest {
        molecules,
        chains,
        settings,
        extras: Default::default(),
        contact,
    })
}

/// Run the full scan pipeline synchronously (for native desktop).
#[cfg(not(target_arch = "wasm32"))]
pub fn run_scan_blocking(
    settings: ScanSettings,
    options: ScanOptions,
    pair: [StructureFile; 2],
    progress: impl Fn(ScanProgress) -> ControlFlow<()>,
) -> anyhow::Result<ComputeResult> {
    let scan = prepare(settings, options.contact, &pair)?;
    Ok(scan
        .run(Engine::Auto(options.grid), Some(&progress))?
        .archive)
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
    let scan = prepare(settings, options.contact, &pair)?;
    let mut steps = scan
        .run_async(Engine::Auto(options.grid), Some(&progress))
        .await?;
    let mut burst = crate::budget::Instant::now();
    while steps.step(Some(&progress)).await? {
        if burst.elapsed().as_secs_f64() * 1e3 > crate::budget::FRAME_BUDGET_MS {
            next_task().await;
            burst = crate::budget::Instant::now();
        }
    }
    steps.finish()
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
