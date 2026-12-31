//! **The three lists of files by which a server reads the H100's manifests and the tables of its
//! kernels' structs**, which lie in many folders of `std/kernels/h100`. Startup pins the files of
//! each list, so a wrong line here is refused and opens nothing.
use coral_device_h100::pins::{KERNELS, PICKS, STRUCTS};
use vstd::prelude::*;

verus! {

/// **The manifests of the code objects**, one per line: the entry, its path under the kernels'
/// directory and its SHA-256. A line that starts with `#` is a comment.
pub const fn kernels() -> (r: &'static str)
    ensures
        r@ == KERNELS@,
{
    KERNELS
}

/// The manifests of cuBLASLt's products, in the same form.
pub const fn picks() -> (r: &'static str)
    ensures
        r@ == PICKS@,
{
    PICKS
}

/// The tables of the fields of the kernels' structs, in the same form.
pub const fn structs() -> (r: &'static str)
    ensures
        r@ == STRUCTS@,
{
    STRUCTS
}

} // verus!
