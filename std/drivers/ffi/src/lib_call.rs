//! **One matrix product by raw device address**: what stands beside the checks of
//! [`crate::checks::lt`], where the product, its admission and its call are judged. The one handle
//! of both vendors ([`crate::blaslt::LtHandle::matmul_call`]) hands such a call to its pinned
//! library. Its addresses are no slices: each span that it touches must lie inside one live
//! allocation of the stream's runtime ([`call_is_live`]). Which allocation the caller names, and
//! that no other stream uses those bytes, is its premise, the same trust that a SIMT kernel's
//! pointer argument carries (assumption `std/drivers/ffi`).
use crate::{DriverRuntime, VendorError};
use crate::checks::lt::{batch_span_bytes, LibMatmul, LtRefusal, LtRefused};

/// A refusal of the checks is the vendors' own code for an invalid value.
impl From<LtRefusal> for VendorError {
    fn from(_: LtRefusal) -> VendorError {
        VendorError::INVALID_VALUE
    }
}

/// The library's own refusal stands as it came.
impl From<LtRefused<VendorError>> for VendorError {
    fn from(why: LtRefused<VendorError>) -> VendorError {
        match why {
            LtRefused::Own(why) => why.into(),
            LtRefused::Library(why) => why,
        }
    }
}

/// **Refuses a call that names memory `rt` does not hold**, after [`LibMatmul::check`]: each
/// operand's span (all its batch's matrices) and the workspace must lie inside one live device
/// buffer of `rt` ([`DriverRuntime::covers_device`]). C is asked for at beta 0 too, where the
/// library is handed its address and reads nothing there.
pub fn call_is_live(call: &LibMatmul, rt: &DriverRuntime) -> Result<(), VendorError> {
    call.check()?;
    let operands = call.mats.iter().zip(&call.addrs).zip(&call.batch.strides);
    let held = operands.into_iter().all(|((m, &at), &stride)| {
        batch_span_bytes(m, call.batch.count, stride).is_some_and(|n| rt.covers_device(at, n))
    });
    if held && rt.covers_device(call.workspace, call.workspace_len) {
        Ok(())
    } else {
        Err(VendorError::INVALID_VALUE)
    }
}
