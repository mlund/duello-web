use duello::archive::StructureFile;
use duello::contact::{ContactSettings, CosoluteContact};
use duello::web_api::{
    GridSpec, ScanProgress, ScanSettings, WebScan, WebScanRequest, WebScanResult,
};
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

/// A running scan's progress: R-bins of the energy pass, then slabs of the
/// contact pass if one was asked for.
pub enum JobProgress {
    Energies(ScanProgress),
    Contacts { done: usize, total: usize },
}

/// What a scan request adds to its settings, which the archive records.
#[derive(Clone, Debug, Default)]
pub struct ScanOptions {
    /// `None` sums exact pairs.
    pub grid: Option<GridSpec>,
    /// `Some` tabulates contact areas in a second pass.
    pub contact: Option<ContactSettings>,
}

pub type ComputeResult = WebScanResult;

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

/// As in the CLI, which compares paths: the same molecule twice is a homo-dimer,
/// so the scan reuses one CG body and Manybody accepts it. Names don't matter;
/// other chains make another molecule.
pub fn same_molecule(a: &StructureFile, b: &StructureFile) -> bool {
    (&a.contents, &a.chains) == (&b.contents, &b.chains)
}

fn build_request(
    mut settings: ScanSettings,
    options: ScanOptions,
    [a, b]: [StructureFile; 2],
) -> WebScanRequest {
    settings.homo_dimer = same_molecule(&a, &b);
    WebScanRequest {
        mol1_pdb: a.contents,
        mol2_pdb: b.contents,
        chains: [a.chains, b.chains],
        grid: options.grid,
        settings,
        contact: options.contact,
    }
}

/// Run the full scan pipeline synchronously (for native desktop).
#[cfg(not(target_arch = "wasm32"))]
pub fn run_scan_blocking(
    settings: ScanSettings,
    options: ScanOptions,
    pair: [StructureFile; 2],
    progress: impl Fn(JobProgress) -> ControlFlow<()>,
) -> anyhow::Result<ComputeResult> {
    let energies = |p| progress(JobProgress::Energies(p));
    let request = build_request(settings, options, pair);
    let mut scan = duello::web_api::run_scan(request, Some(&energies))?;
    while pollster::block_on(step_contacts(&mut scan, &progress))? {}
    scan.finish()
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
    progress: impl Fn(JobProgress) -> ControlFlow<()>,
) -> anyhow::Result<ComputeResult> {
    let energies = |p| progress(JobProgress::Energies(p));
    let request = build_request(settings, options, pair);
    let mut scan = duello::web_api::run_scan_async(request, Some(&energies)).await?;
    let mut burst = crate::budget::Instant::now();
    while step_contacts(&mut scan, &progress).await? {
        if burst.elapsed().as_secs_f64() * 1e3 > crate::budget::FRAME_BUDGET_MS {
            next_task().await;
            burst = crate::budget::Instant::now();
        }
    }
    scan.finish()
}

/// More poses of `scan`'s contact pass, if any are left; reports them.
async fn step_contacts(
    scan: &mut WebScan,
    progress: impl Fn(JobProgress) -> ControlFlow<()>,
) -> anyhow::Result<bool> {
    let Some((done, total)) = scan.step().await? else {
        return Ok(false);
    };
    let report = progress(JobProgress::Contacts { done, total });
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
    use crate::inputs::ScanInputs;

    /// Picking one structure as both molecules must count as a homo-dimer,
    /// or Manybody refuses the scan; other chains make it another molecule.
    #[test]
    fn same_contents_and_chains_make_a_homo_dimer() {
        let settings = || ScanInputs::default().settings(&Default::default(), &Default::default());
        let file = |name: &str, contents: &[u8], chains: &[&str]| StructureFile {
            name: name.into(),
            contents: contents.to_vec(),
            chains: chains.iter().map(|c| c.to_string()).collect(),
        };
        let homo = |a: StructureFile, b: StructureFile| {
            build_request(settings(), ScanOptions::default(), [a, b])
                .settings
                .homo_dimer
        };
        let pdb = b"ATOM ...";
        assert!(homo(file("a", pdb, &["A"]), file("renamed", pdb, &["A"])));
        assert!(!homo(file("a", pdb, &["A"]), file("a", pdb, &["B"])));
        assert!(!homo(file("a", pdb, &[]), file("a", b"other", &[])));
    }

    /// The panel's grid choice reaches the scan, both ways.
    #[test]
    fn request_carries_the_grid_choice() {
        let settings = ScanInputs::default().settings(&Default::default(), &Default::default());
        let file = || StructureFile {
            name: "a".into(),
            contents: b"ATOM ...".to_vec(),
            chains: vec![],
        };
        for grid in [Some(GridSpec::default()), None] {
            let options = ScanOptions {
                grid,
                ..Default::default()
            };
            assert_eq!(
                build_request(settings.clone(), options, [file(), file()]).grid,
                grid
            );
        }
    }
}
