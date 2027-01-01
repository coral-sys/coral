//! **The MI210's kernels, as the verified startup asks for them** (see `README.md`):
//! [`Mi210Kernels`].
#![forbid(unsafe_code)]

use coral_plan_kernel_declarations::kernel_of;
use coral_backend_gpu_init::card::KernelCard;
use coral_plan_ir::plugin::kernels::{DeclaredKernel, KernelDeclarations, PartAsked};
use vstd::prelude::*;

verus! {

// Trust assumption `kernel-declarations`.
/// The MI210 as data: the builds that the contracts of its table name, and the digest of each. It
/// has no definition: a proof has it from what `card` returned.
pub uninterp spec fn the_card() -> KernelCard;

// Trust assumption `kernel-declarations`.
/// Trusted (assumption `kernel-declarations`): these are the builds and the digests that `declared`
/// reads, and the lists of what no file states of them. A start holds the rest against the opened
/// files.
#[verifier::external_body]
pub fn card() -> (r: KernelCard)
    ensures
        r == the_card(),
{
    KernelCard {
        builds: coral_kernel_mi210::declared::BUILDS,
        codes: coral_kernel_mi210::declared::CODES,
        typed: coral_kernel_mi210::typed::TYPED,
        collectives: coral_kernel_mi210::declared::COLLECTIVES,
        listed: coral_kernel_mi210::typed::LISTED,
    }
}

/// **The kernels of the MI210**: the table of `coral_kernel_mi210::declared`, and nothing beside
/// it.
pub struct Mi210Kernels;

impl KernelDeclarations for Mi210Kernels {
    fn target() -> &'static str {
        "hip:gfx90a"
    }

    closed spec fn is_target(t: Seq<char>) -> bool {
        t == "hip:gfx90a"@
    }

    // Trust assumption `kernel-declarations`.
    /// It has no definition: a proof has it from what `declared` returned, and from nothing else.
    uninterp spec fn answered(name: Seq<char>, row: u64, args: Seq<i64>, x: DeclaredKernel) -> bool;

    // Trust assumption `kernel-declarations`.
    /// Trusted (assumption `kernel-declarations`): this is what each kernel of the card does. It
    /// promises that what it returns is `answered`, and nothing of what it is.
    #[verifier::external_body]
    fn declared(name: &str, row: u64, args: &[i64]) -> Option<DeclaredKernel> {
        kernel_of(coral_kernel_mi210::declared::declared(name, row, args)?)
    }

    /// No answer.
    // verus-lint: allow(bytes): a digest is bytes
    closed spec fn program_answered(
        parts: Seq<PartAsked>,
        inner: Seq<bool>,
        digest: Seq<u8>,
    ) -> bool {
        false
    }

    fn program(_parts: &[PartAsked], _inner: &[bool]) -> Option<Vec<u8>> {
        None
    }
}

} // verus!
