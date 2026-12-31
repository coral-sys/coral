//! **The host slice kernel as plan data**: its contract, for the plan builder. The launch names the
//! kernel by its code digest (one for the slice, one for the copy, as the deployment's target gives
//! them) and says what it does by its arguments: a slice's words, a copy's byte count.
//!
//! One event with one host launch. The input port is the whole weight in its host buffer, one item
//! of one member of `rows * columns` elements; the body is the op that cuts it, `coral/slice` or
//! `coral/section-slice`, with the part's words; the output is the contiguous staging buffer, as
//! many elements as the part has. Both views are affine in the element: the stride lives in the
//! body op, not in a view.
use crate::slice::HostSlice;
use coral_plan_ir::ids::BufferIx;
use vstd::prelude::*;

verus! {

/// **The host slice kernel's code digest**, the `host_slice_digest` a plan target carries. A host
/// kernel is proved Rust in this crate, so there is no binary to hash: the digest is the kernel's
/// name, then zeros. It only names which host kernel a launch runs, and the launch's arguments say
/// what it cuts. So no change of the kernel's code moves it: that is right because the kernel is
/// proved. (Spelled as numbers: Verus takes no byte string.)
pub const HOST_SLICE_DIGEST: [u8; 32] = [
    99,
    111,
    114,
    97,
    108,
    47,
    104,
    111,
    115,
    116,
    45,
    115,
    108,
    105,
    99,
    101,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
];

/// **The host copy kernel's code digest** (the same kernel with no op), the `host_copy_digest` a
/// plan target carries.
pub const HOST_COPY_DIGEST: [u8; 32] = [
    99,
    111,
    114,
    97,
    108,
    47,
    104,
    111,
    115,
    116,
    45,
    99,
    111,
    112,
    121,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
];

/// **The code digest of the host kernel that makes bytes** ([`crate::made`]).
pub const HOST_FP4_DIGEST: [u8; 32] = [
    99,
    111,
    114,
    97,
    108,
    47,
    104,
    111,
    115,
    116,
    45,
    98,
    121,
    116,
    101,
    115,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
];

/// **The code digest of the host kernel that cuts codes and scales** ([`crate::scaled_unit`]).
pub const HOST_SCALED_DIGEST: [u8; 32] = [
    99,
    111,
    114,
    97,
    108,
    47,
    104,
    111,
    115,
    116,
    45,
    115,
    99,
    97,
    108,
    101,
    100,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
];

/// **One host slice unit, as the plan builder names it**: the part, the plan's indices for the op
/// row of the cut, the host kernel's catalog entry, the rank it serves, the host device, the
/// weight's codec, the launch digest (the host slice kernel's code digest, or the host copy's for a
/// copy), and where the whole weight and the staging buffer lie (buffer and byte offset). A unit
/// with no op is a copy of one range that holds one value.
pub struct HostSliceUnit {
    /// The part kept.
    pub slice: HostSlice,
    /// The row of the cut's op in the deployment's op table; `None` for a copy.
    pub op: Option<u64>,
    /// The host slice kernel's index in the kernel catalog.
    pub kernel: u64,
    /// The rank whose part it cuts.
    pub rank: u64,
    /// The host's device index.
    pub host: u64,
    /// The weight's codec row.
    pub codec: u64,
    /// The number format of what is written: the weight's own but for a kernel that makes its bytes
    /// anew ([`crate::made`]).
    pub out_codec: u64,
    /// The launch digest: the kernel's code digest, the plan's (the slice's words are the launch's
    /// arguments).
    pub digest: [u8; 32],
    /// The whole weight: buffer and byte offset.
    pub src: (BufferIx, u64),
    /// The staging buffer: buffer and byte offset.
    pub dst: (BufferIx, u64),
    /// More numbers of the launch, behind the slice's, where the kernel does more than cut
    /// ([`crate::made`], [`crate::scaled_unit`]); empty for a slice and a copy.
    pub more: Vec<u64>,
}

} // verus!
/// The unit's contract as plan data, proved to denote the kernel's own contract (`meets::data`).
pub use crate::meets::data::{host_slice_contract, made_unit_of, unit_of};

#[cfg(test)]
mod tests;
