//! **The TPU's kernels, as the verified startup asks for them** (see `README.md`): [`TpuKernels`],
//! for one kind of chip ([`ChipKind`]).
#![forbid(unsafe_code)]

use coral_plan_kernel_declarations::kernel_of;
use coral_kernel_tpu::programs::{digest_for, question, PartOfUnit};
use coral_plan_ir::plugin::kernels::{DeclaredKernel, KernelDeclarations, PartAsked};
use std::marker::PhantomData;
use vstd::prelude::*;

verus! {

/// **A kind of TPU chip, as a type.** Everything that is made for one kind of chip names it: a
/// program that was compiled for the one does not run on the other, and a plan's target is its
/// word.
pub trait ChipKind: Send + Sync + 'static {
    /// The word of a plan's target.
    fn target() -> (r: &'static str)
        ensures
            Self::is_target(r@),
    ;

    /// `t` is that word.
    spec fn is_target(t: Seq<char>) -> bool;

    /// The chip's own name, as the manifest of a compiled file has it in the name of its mesh.
    fn chip() -> (r: &'static str)
        ensures
            Self::is_chip(r@),
    ;

    /// `t` is that name.
    spec fn is_chip(t: Seq<char>) -> bool;

    /// The two words of one kind go together, and no other kind has either.
    proof fn lemma_words(target: Seq<char>, chip: Seq<char>)
        requires
            Self::is_target(target),
            Self::is_chip(chip),
        ensures
            (target == "tpu:v5e"@ && chip == "v5e"@) || (target == "tpu:v6e"@ && chip == "v6e"@),
    ;
}

/// TPU v5e.
pub struct V5e;

impl ChipKind for V5e {
    fn target() -> &'static str {
        "tpu:v5e"
    }

    // verus-lint: allow(no-new-open-spec): the word itself, which a reader has to see
    open spec fn is_target(t: Seq<char>) -> bool {
        t == "tpu:v5e"@
    }

    fn chip() -> &'static str {
        "v5e"
    }

    // verus-lint: allow(no-new-open-spec): the name itself, which a reader has to see
    open spec fn is_chip(t: Seq<char>) -> bool {
        t == "v5e"@
    }

    proof fn lemma_words(target: Seq<char>, chip: Seq<char>) {
    }
}

/// TPU v6e.
pub struct V6e;

impl ChipKind for V6e {
    fn target() -> &'static str {
        "tpu:v6e"
    }

    // verus-lint: allow(no-new-open-spec): the word itself, which a reader has to see
    open spec fn is_target(t: Seq<char>) -> bool {
        t == "tpu:v6e"@
    }

    fn chip() -> &'static str {
        "v6e"
    }

    // verus-lint: allow(no-new-open-spec): the name itself, which a reader has to see
    open spec fn is_chip(t: Seq<char>) -> bool {
        t == "v6e"@
    }

    proof fn lemma_words(target: Seq<char>, chip: Seq<char>) {
    }
}

/// **The kernels of the TPU for chips of the kind `K`**: the table of `coral_kernel_tpu::declared`,
/// and nothing beside it. Each is a compiled program that one launch runs once on all chips.
pub struct TpuKernels<K> {
    of: PhantomData<K>,
}

impl<K: ChipKind> KernelDeclarations for TpuKernels<K> {
    fn target() -> &'static str {
        K::target()
    }

    closed spec fn is_target(t: Seq<char>) -> bool {
        K::is_target(t)
    }

    // Trust assumption `kernel-declarations`.
    /// It has no definition: a proof has it from what `declared` returned, and from nothing else.
    uninterp spec fn answered(name: Seq<char>, row: u64, args: Seq<i64>, x: DeclaredKernel) -> bool;

    // Trust assumption `kernel-declarations`.
    /// Trusted (assumption `kernel-declarations`): this is what each kernel of the mesh does. It
    /// promises that what it returns is `answered`, and nothing of what it is.
    #[verifier::external_body]
    fn declared(name: &str, row: u64, args: &[i64]) -> Option<DeclaredKernel> {
        kernel_of(coral_kernel_tpu::declared::declared(name, row, args)?)
    }

    // Trust assumption `kernel-declarations`.
    /// It has no definition: a proof has it from what `program` returned, and from nothing else.
    // verus-lint: allow(bytes): a digest is bytes
    uninterp spec fn program_answered(
        parts: Seq<PartAsked>,
        inner: Seq<bool>,
        digest: Seq<u8>,
    ) -> bool;

    // Trust assumption `kernel-declarations`.
    /// Trusted (assumption `kernel-declarations`), and a sentence of its own beside `declared`: the
    /// program with this digest does what these kernels do one after the other, wired so.
    #[verifier::external_body]
    fn program(parts: &[PartAsked], inner: &[bool]) -> Option<Vec<u8>> {
        let parts: Vec<PartOfUnit<'_>> = parts.iter().map(
            |p|
                PartOfUnit {
                    name: &p.name,
                    variant: p.row,
                    sizes: &p.args,
                    wires: &p.wires,
                    params: &p.params,
                },
        ).collect();
        Some(digest_for(K::target(), &question(&parts, inner))?.to_vec())
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{ChipKind, TpuKernels, V5e, V6e};
    use coral_plan_ir::plugin::kernels::KernelDeclarations;

    /// Two kinds are two targets, and each kind's kernels are of its own.
    #[test]
    fn each_kind_has_its_own_target() {
        assert_eq!((V5e::target(), V5e::chip()), ("tpu:v5e", "v5e"));
        assert_eq!((V6e::target(), V6e::chip()), ("tpu:v6e", "v6e"));
        assert_eq!(TpuKernels::<V5e>::target(), V5e::target());
        assert_eq!(TpuKernels::<V6e>::target(), V6e::target());
    }

    /// The mesh's own table answers, and its answer turns into the startup's form.
    #[test]
    fn a_kernel_of_the_table_is_declared() {
        assert!(TpuKernels::<V5e>::declared("all_adds", 0, &[32]).is_some());
    }

    /// No kernel of one operator over whole arrays is there: those are texts of the tests alone
    /// (`tests/one-chip-kernels`).
    #[test]
    fn a_kernel_for_one_chip_is_not_declared() {
        let gone = [
            "add",
            "angles",
            "attend",
            "attention_gate",
            "choose",
            "cut_gates",
            "embed",
            "experts",
            "gate",
            "head_norm",
            "keep",
            "norm",
            "norm_plus_one",
            "norm_queries",
            "product",
            "recurrent_step",
            "sampler",
            "take_rows",
            "turn",
            "turn_first",
        ];
        for name in gone {
            for sizes in [
                &[32][..],
                &[32, 32],
                &[32, 512],
                &[32, 32, 1024],
                &[32, 32, 2048],
            ] {
                assert!(
                    TpuKernels::<V5e>::declared(name, 0, sizes).is_none(),
                    "{name}"
                );
            }
        }
    }

    /// Another name, a variant that the table does not have, and more rows than a step holds
    /// declare nothing.
    #[test]
    fn what_the_table_does_not_hold_is_not_declared() {
        assert!(TpuKernels::<V5e>::declared("no_such_kernel", 0, &[32]).is_none());
        assert!(TpuKernels::<V5e>::declared("all_adds", 1_000, &[32]).is_none());
        assert!(TpuKernels::<V5e>::declared("all_adds", 0, &[513]).is_none());
        assert!(TpuKernels::<V5e>::declared("all_adds", 0, &[]).is_none());
    }
}
