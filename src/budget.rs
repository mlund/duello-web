//! Work per UI frame: long computations step a little each frame, sized so the
//! page stays responsive while they make progress.

#[cfg(not(target_arch = "wasm32"))]
pub use std::time::Instant;
#[cfg(target_arch = "wasm32")]
pub use web_time::Instant;

/// Wall time per UI frame spent stepping.
pub const FRAME_BUDGET_MS: f64 = 30.0;

/// Steps for the next frame, given that `steps` took since `start`. At most
/// doubles, so one fast frame can't make the next one stall.
pub fn retune(steps: u64, start: Instant) -> u64 {
    let ms = start.elapsed().as_secs_f64() * 1e3;
    let scale = (FRAME_BUDGET_MS / ms.max(0.1)).clamp(0.1, 2.0);
    ((steps as f64 * scale) as u64).max(1)
}

/// GPU submissions waiting beyond the running one: work queued that the
/// browser can't cancel, and that delays painting and the next frame.
const GPU_BACKLOG: u32 = 2;

/// Sweeps to ask a GPU run for next frame, given what completed this
/// frame and how many submissions are still out. Submitting costs the CPU
/// little whatever the GPU does, so wall time can't tune this: shrink
/// while work piles up, grow while the GPU keeps up with the asks.
pub fn retune_gpu(sweeps: u64, completed: u64, outstanding: u32) -> u64 {
    if outstanding >= GPU_BACKLOG {
        (sweeps / 2).max(1)
    } else if completed.saturating_mul(2) >= sweeps {
        sweeps.saturating_mul(2)
    } else {
        sweeps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GPU running `rate` sweeps per UI frame, `per_dispatch` sweeps per
    /// submission, behind a queue the budget feeds; as `DynamicRun::step`,
    /// it takes no more than `MAX_QUEUED` submissions.
    struct FakeGpu {
        rate: u64,
        queued: u64,
        per_dispatch: u64,
    }

    const MAX_QUEUED: u64 = 4;

    impl FakeGpu {
        /// One UI frame: submit up to `budget`, run, report (completed, outstanding).
        fn frame(&mut self, budget: u64) -> (u64, u32) {
            let room = MAX_QUEUED * self.per_dispatch - self.queued;
            self.queued += budget.min(room);
            let done = self.rate.min(self.queued);
            self.queued -= done;
            (done, self.queued.div_ceil(self.per_dispatch) as u32)
        }
    }

    fn drive(gpu: &mut FakeGpu, mut budget: u64, frames: usize) -> Vec<u64> {
        (0..frames)
            .map(|_| {
                let (done, outstanding) = gpu.frame(budget);
                budget = retune_gpu(budget, done, outstanding);
                budget
            })
            .collect()
    }

    /// Step time on the CPU measures submission, not GPU work, so the
    /// budget follows what the GPU completes: it settles near the GPU's
    /// rate, and a stalled GPU never makes it grow.
    #[test]
    fn the_gpu_budget_follows_completion_not_call_time() {
        let mut gpu = FakeGpu {
            rate: 40,
            queued: 0,
            per_dispatch: 16,
        };
        let open = drive(&mut gpu, 1, 60);
        let settled = *open.last().unwrap();
        assert!((20..=80).contains(&settled), "{open:?}");

        gpu.rate = 0;
        let shut = drive(&mut gpu, settled, 30);
        let mut last = settled;
        for &b in &shut {
            assert!(b <= last, "grew while stalled: {shut:?}");
            last = b;
        }
        assert_eq!(last, 1, "{shut:?}");
    }
}
