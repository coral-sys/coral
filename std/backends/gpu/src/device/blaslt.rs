//! **BLASLt picks on one GPU**: opens the pinned BLASLt library (hipBLASLt from its pinned tree,
//! cuBLASLt from its pinned bytes), admits each recorded pick at boot (the library's own check of
//! the algorithm at every row count of its bucket), and runs an admitted pick at a row count. The
//! driver's BLASLt bindings issue the library's calls on the runtime's stream 0, so a pick runs on
//! stream 0 only.
use std::sync::Arc;

use coral_driver_ffi::blaslt::{LtHandle, LtPick};
use coral_driver_ffi::{FfiErr, LibRun, LtAdmitted, LtTemplate, VendorError};

pub use coral_driver_ffi::gpu::MatrixLibraryFiles;
use super::{queuing_failed, own_refusal, Gpu, LaunchFailed, Ticket, VendorDriver};
use crate::backend::{
    REFUSED_LIB_STREAM, REFUSED_NO_LIBRARY, REFUSED_NULL_OPERAND, REFUSED_PICK, REFUSED_PICK_ROWS,
    REFUSED_WORKSPACE, REFUSED_WORKSPACE_SHORT,
};

/// Why the BLASLt library did not open.
#[derive(Debug)]
pub enum MatrixLibraryRefusal {
    /// It is already open on this device.
    AlreadyOpen,
    /// The code form is the other vendor's (a tree on a CUDA device, bytes on a HIP device).
    OtherVendor,
    /// The pinned open refused.
    Ffi(FfiErr),
    /// This device could not be made current on the calling thread.
    Bind(VendorError),
    /// The first device has no library open.
    FirstNotOpen,
}

/// The pinned library's handle on this GPU, and the picks that it admitted, in pick order.
pub(super) struct OpenMatrixLibrary<V: VendorDriver> {
    pub(super) lib: LtHandle<V::Library>,
    pub(super) picks: Vec<LtPick>,
}

impl<V: VendorDriver> Gpu<V> {
    /// **Opens this device's pinned BLASLt library**: hipBLASLt from its tree on a HIP device,
    /// cuBLASLt from its bytes on a CUDA device, each checked against its pins. The handle is bound
    /// to this device for teardown. Refused for the other vendor's code form, a second open, or any
    /// refusal of the pinned open. A process loads a pinned tree once: another device of the
    /// process takes its handle from this one ([`Gpu::open_blaslt_like`]).
    pub fn open_blaslt(
        &mut self,
        code: MatrixLibraryFiles<'_>,
    ) -> Result<(), MatrixLibraryRefusal> {
        if self.lt.is_some() {
            return Err(MatrixLibraryRefusal::AlreadyOpen);
        }
        let bind = self.rt().device_bind();
        // The library makes the handle on the calling thread's current device.
        bind.bind().map_err(MatrixLibraryRefusal::Bind)?;
        let lib = V::open_blas(code)
            .ok_or(MatrixLibraryRefusal::OtherVendor)?
            .and_then(|lib| LtHandle::blas_on(Arc::new(lib), bind))
            .map_err(MatrixLibraryRefusal::Ffi)?;
        self.lt = Some(OpenMatrixLibrary {
            lib,
            picks: Vec::new(),
        });
        Ok(())
    }

    /// **Opens on this device the BLASLt library that `first` has open**: another handle on the
    /// same loaded library ([`LtHandle::blas_like`]), made with this device current and
    /// bound to it. The loader keeps one copy of a library in a process, so a second open of the
    /// same pinned tree is refused; every device but the first gets its handle this way. Picks are
    /// admitted on it as on the first. Refused when this device already has a library open, and
    /// when `first` has none.
    pub fn open_blaslt_like(&mut self, first: &Gpu<V>) -> Result<(), MatrixLibraryRefusal> {
        if self.lt.is_some() {
            return Err(MatrixLibraryRefusal::AlreadyOpen);
        }
        let first = first
            .lt
            .as_ref()
            .ok_or(MatrixLibraryRefusal::FirstNotOpen)?;
        let bind = self.rt().device_bind();
        bind.bind().map_err(MatrixLibraryRefusal::Bind)?;
        let lib = first
            .lib
            .blas_like(bind)
            .map_err(MatrixLibraryRefusal::Ffi)?;
        self.lt = Some(OpenMatrixLibrary {
            lib,
            picks: Vec::new(),
        });
        Ok(())
    }

    /// **Admits one recorded pick at boot**: `template`'s product with algorithm `algo` over row
    /// bucket `rows` (`(lo, hi]`), by the library's check at every row count of the bucket, with a
    /// workspace of at most `max_workspace`. Picks are admitted in pick order. It returns the
    /// pick's index, by which a run names it. Refused before the library is open and on any refusal
    /// of the admission.
    pub fn admit_blaslt(
        &mut self,
        template: &LtTemplate,
        rows: (u64, u64),
        algo: &[u64; 8],
        max_workspace: u64,
    ) -> Result<u32, VendorError> {
        let lt = self.lt.as_mut().ok_or(own_refusal(REFUSED_NO_LIBRARY))?;
        let rt = self.owned.rt.rt();
        let p = lt.lib.admit_pick(template, rows, algo, max_workspace, rt)?;
        let i = p.index();
        lt.picks.push(p);
        Ok(i)
    }

    /// **The digest of the pinned BLASLt library that this device opened**: hipBLASLt's tree digest
    /// (the SHA-256 of its package's `library-files` text), or the digest of cuBLASLt's pinned
    /// bytes. It is the `code-sha256` that the manifests of its picks name. `None` before the open.
    pub fn blaslt_digest(&self) -> Option<[u8; 32]> {
        Some(self.lt.as_ref()?.lib.library_digest())
    }

    /// **Runs admitted pick `run.pick` into the open capture** on stream 0, with no event after it.
    /// The bindings attest its nodes as one library call.
    pub(super) fn blaslt_in_capture(&mut self, run: &LibRun) -> Result<(), VendorError> {
        lib_run_ok(run)?;
        let lt = self.lt.as_ref().ok_or(own_refusal(REFUSED_NO_LIBRARY))?;
        lt.lib
            .matmul_call(true, lt.pick_for(run)?, run, self.owned.rt.rt())
    }

    /// **Runs admitted pick `run.pick` at `run.m` rows** on stream 0 (the bindings' library
    /// stream), on `run`'s operand addresses and workspace, with a ticket after it exactly when
    /// `record`. Refused before the library is called: a pick that this device did not admit, a row
    /// count outside its bucket, too little workspace, and operands that the bindings' checks
    /// refuse. A failed record after an enqueued call, and any error out of the bindings, is
    /// reported `in_flight` (`queuing_failed`).
    pub fn launch_blaslt(
        &mut self,
        stream: u32,
        run: &LibRun,
        record: bool,
    ) -> Result<Option<Ticket>, LaunchFailed> {
        let refused = |err| LaunchFailed {
            err,
            in_flight: false,
        };
        if stream != 0 {
            return Err(refused(own_refusal(REFUSED_LIB_STREAM)));
        }
        self.none_began().map_err(refused)?;
        lib_run_ok(run).map_err(refused)?;
        #[cfg(coral_graph_probe)]
        self.probe.op(super::probe::ProbeOp::Calls(1));
        self.watched(refused, |gpu| {
            let lt = gpu
                .lt
                .as_ref()
                .ok_or(refused(own_refusal(REFUSED_NO_LIBRARY)))?;
            let p = lt.pick_for(run).map_err(refused)?;
            lt.lib
                .matmul_call(false, p, run, gpu.owned.rt.rt())
                .map_err(queuing_failed)?;
            gpu.record_if(record, stream).map_err(|err| LaunchFailed {
                err,
                in_flight: true,
            })
        })
    }
}

impl<V: VendorDriver> OpenMatrixLibrary<V> {
    /// The pick that `run` names, after checking that the run fits it.
    fn pick_for(&self, run: &LibRun) -> Result<&LtPick, VendorError> {
        let p = self
            .picks
            .iter()
            .find(|p| p.index() == run.pick)
            .ok_or(own_refusal(REFUSED_PICK))?;
        pick_fits(p.admitted(), run)?;
        Ok(p)
    }
}

/// **Checks a BLASLt call against its admitted pick, before the library**: its row count must be
/// inside the bucket `(lo, hi]`, and its workspace at least what the algorithm reported.
/// `LtAdmitted::call` refuses either with the vendor's code 1; it is checked here first so that the
/// log names it.
fn pick_fits(a: &LtAdmitted, run: &LibRun) -> Result<(), VendorError> {
    let (lo, hi) = a.rows();
    if run.m <= lo || run.m > hi {
        return Err(own_refusal(REFUSED_PICK_ROWS));
    }
    if run.workspace_len < a.workspace() {
        return Err(own_refusal(REFUSED_WORKSPACE_SHORT));
    }
    Ok(())
}

/// **Checks a BLASLt call's own form, before the library**: the workspace's address and length are
/// both zero or both set, and no operand is null. The bindings refuse both with the vendor's code
/// 1; it is checked here first so that the log names it.
fn lib_run_ok(run: &LibRun) -> Result<(), VendorError> {
    if (run.workspace == 0) != (run.workspace_len == 0) {
        return Err(own_refusal(REFUSED_WORKSPACE));
    }
    if let Some(i) = run.addrs.iter().position(|&a| a == 0) {
        return Err(own_refusal(REFUSED_NULL_OPERAND * 1000 - i as i32));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A BLASLt call's form is checked before the library, each refusal with its own code**: a
    /// workspace with an address and no length (or the reverse), and a null operand (named by its
    /// index). Control: a well-formed call passes.
    #[test]
    fn a_lib_call_of_bad_form_is_refused_by_its_own_code() {
        let ok = LibRun {
            pick: 0,
            m: 4,
            addrs: [0x10, 0x20, 0x30, 0x30],
            workspace: 0x40,
            workspace_len: 64,
        };
        assert!(lib_run_ok(&ok).is_ok());
        let code = |r: Result<(), VendorError>| r.err().map(|e| e.code().cast_signed());
        assert_eq!(
            code(lib_run_ok(&LibRun {
                workspace_len: 0,
                ..ok
            })),
            Some(REFUSED_WORKSPACE)
        );
        assert_eq!(
            code(lib_run_ok(&LibRun { workspace: 0, ..ok })),
            Some(REFUSED_WORKSPACE)
        );
        assert!(lib_run_ok(&LibRun {
            workspace: 0,
            workspace_len: 0,
            ..ok
        })
        .is_ok());
        assert_eq!(
            code(lib_run_ok(&LibRun {
                addrs: [0x10, 0, 0x30, 0x30],
                ..ok
            })),
            Some(REFUSED_NULL_OPERAND * 1000 - 1)
        );
    }
}
