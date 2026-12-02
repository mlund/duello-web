//! What the next dynamic run would use, shown before any GPU work: the
//! dilute D's, from hydrodynamics on the browser thread (≈ 70 ms for a
//! lysozyme), and the table's GPU footprint. Both are redone only when
//! what they depend on changes, not every frame.

use super::inputs::Defaults;
use super::GpuSlot;
use crate::compute::Scan;
use duello::archive::StructureFile;
use duello::dmc::{
    estimate_upload, reference, DynamicReference, DynamicSpec, DynamicsError, GpuStatus,
};

pub struct Preview {
    viscosity: Option<f64>,
    time_step: Option<f64>,
    diffusion: Option<[f64; 2]>,
    structure: Option<StructureFingerprint>,
    revision: u64,
    pub reference: Result<DynamicReference, DynamicsError>,
    /// What ↺ returns to; None when the reference failed.
    pub defaults: Option<Defaults>,
}

impl Preview {
    /// `slot`'s preview, recomputed if stale.
    pub fn refresh<'a>(
        slot: &'a mut Option<Preview>,
        scan: Scan,
        structure: Option<&StructureFile>,
        spec: &DynamicSpec,
    ) -> &'a Preview {
        cached(
            slot,
            |p| p.fits(scan, structure, spec),
            || Self::new(scan, structure, spec),
        )
    }

    fn new(scan: Scan, structure: Option<&StructureFile>, spec: &DynamicSpec) -> Self {
        let reference = reference(scan.archive, structure, spec);
        let defaults = (reference.as_ref().ok()).and_then(|r| Defaults::of(scan.archive, r).ok());
        Self {
            viscosity: spec.viscosity,
            time_step: spec.time_step,
            diffusion: spec.diffusion,
            structure: structure.map(StructureFingerprint::of),
            revision: scan.revision,
            reference,
            defaults,
        }
    }

    fn fits(&self, scan: Scan, structure: Option<&StructureFile>, spec: &DynamicSpec) -> bool {
        (self.viscosity, self.time_step, self.diffusion)
            == (spec.viscosity, spec.time_step, spec.diffusion)
            && match (&self.structure, structure) {
                (Some(known), Some(file)) => known.is(file),
                (known, file) => known.is_none() && file.is_none(),
            }
            && self.revision == scan.revision
    }
}

/// The GPU footprint for the next run's N and copies on this adapter.
pub struct Upload {
    n_bodies: usize,
    copies: usize,
    revision: u64,
    pub status: Result<GpuStatus, DynamicsError>,
}

impl Upload {
    /// Packs the table to size it, so only on change.
    pub fn refresh<'a>(
        slot: &'a mut Option<Upload>,
        scan: Scan,
        n_bodies: usize,
        copies: usize,
        limits: &eframe::wgpu::Limits,
    ) -> &'a Upload {
        cached(
            slot,
            |u| u.is_for(scan.revision, n_bodies, copies),
            || Self {
                n_bodies,
                copies,
                revision: scan.revision,
                status: estimate_upload(scan.archive, n_bodies, copies, limits),
            },
        )
    }

    pub fn is_for(&self, revision: u64, n_bodies: usize, copies: usize) -> bool {
        (self.revision, self.n_bodies, self.copies) == (revision, n_bodies, copies)
    }
}

/// `slot`'s upload for this scan, N and copies, measured on the GPU found;
/// None before one is. Free, so a caller holding other fields can call it.
pub(super) fn refresh_upload<'a>(
    slot: &'a mut Option<Upload>,
    gpu: &GpuSlot,
    scan: Scan,
    n_bodies: usize,
    copies: usize,
) -> Option<&'a Upload> {
    let GpuSlot::Ready(gpu) = gpu else {
        return None;
    };
    Some(Upload::refresh(slot, scan, n_bodies, copies, &gpu.limits()))
}

/// `slot`'s value if it still `fits`, else a fresh one from `make`.
fn cached<T>(
    slot: &mut Option<T>,
    fits: impl FnOnce(&T) -> bool,
    make: impl FnOnce() -> T,
) -> &mut T {
    if !slot.as_ref().is_some_and(fits) {
        *slot = None;
    }
    slot.get_or_insert_with(make)
}

/// Checked every frame, so not the contents: a structure is replaced, not
/// edited, so the same allocation, size, name and chains are the same file.
struct StructureFingerprint {
    address: usize,
    len: usize,
    name: String,
    chains: Vec<String>,
}

impl StructureFingerprint {
    fn of(file: &StructureFile) -> Self {
        Self {
            address: file.contents.as_ptr() as usize,
            len: file.contents.len(),
            name: file.name.clone(),
            chains: file.chains.clone(),
        }
    }

    fn is(&self, file: &StructureFile) -> bool {
        (self.address, self.len) == (file.contents.as_ptr() as usize, file.contents.len())
            && self.name == file.name
            && self.chains == file.chains
    }
}
