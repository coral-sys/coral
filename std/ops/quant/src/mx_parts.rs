//! **The two parts of a rounded row** ([`crate::mx`]): the numbers of the format, and the scale of
//! each group. Multiplied number by number, they give the result of `coral/quant-mx`. A model that
//! keeps such a row for later tokens keeps the two parts, as they are stored in a kernel's memory,
//! and the reader multiplies them.
#[cfg(verus_keep_ghost)]
use crate::mx::{mx_code, mx_scale, mx_shaped};
#[cfg(verus_keep_ghost)]
use crate::scale::largest_size;
#[cfg(verus_keep_ghost)]
use coral_math::index::row;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, one_each, unlimited};
use coral_graph_ir::plugin::op::{unlimited_exec, OpClass, OpSpec, PortBound};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use core::marker::PhantomData;
use vstd::prelude::*;

verus! {

/// One of the two parts of a rounded row.
pub trait MxPart {
    /// The id of the part's operator.
    spec fn name() -> Seq<char>;

    /// Returns the id of the part's operator.
    fn name_exec() -> (s: &'static str)
        ensures
            s@ == Self::name(),
    ;

    /// The digest of the formula's text, as for [`OpSpec::meaning_exec`].
    fn meaning_exec() -> [u8; 32];

    /// How many numbers the part has.
    spec fn count(w: Seq<nat>) -> nat;

    /// Number `i` of the part, for the row `x`.
    spec fn at(w: Seq<nat>, x: Tensor, i: int) -> real;

    /// Computes `count`, for words that `mx_words` accepts.
    fn count_exec(w: &[u64]) -> (n: u64)
        requires
            mx_words(attr_words(w@)),
        ensures
            n == Self::count(attr_words(w@)),
    ;
}

/// `coral/mx-codes`. Words: those of `coral/quant-mx`: length, group, bits, least. Input: `length`
/// numbers. The result is, for each of them, the number of the format that represents it.
pub struct MxCodes;

/// `coral/mx-scales`. Words and input as for `coral/mx-codes`. The result is the scale of each
/// group.
pub struct MxScales;

/// The operator of the part `P`.
pub struct PartOp<P: MxPart>(PhantomData<P>);

/// The words are valid: the length is a multiple of the group size, and the format is a known one.
// verus-lint: allow(no-new-open-spec): what the words may be
pub open spec fn mx_words(w: Seq<nat>) -> bool {
    w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[0] % w[1] == 0 && (w[2] == 4 || w[2] == 8)
}

/// The scale of group `g` of `x`.
// verus-lint: allow(no-new-open-spec): a group's scale
pub open spec fn group_scale(w: Seq<nat>, x: Tensor, g: nat) -> real {
    mx_scale(largest_size(row(x, w[1], g)), w[2], w[3])
}

impl MxPart for MxCodes {
    open spec fn name() -> Seq<char> {
        "coral/mx-codes"@
    }

    fn name_exec() -> (s: &'static str) {
        "coral/mx-codes"
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x31,
            0x7f,
            0x37,
            0xfd,
            0x45,
            0x10,
            0xf6,
            0xde,
            0x3d,
            0x10,
            0x17,
            0x18,
            0xfb,
            0x14,
            0xdf,
            0x99,
            0x33,
            0x31,
            0x43,
            0x7a,
            0xa4,
            0xe2,
            0x41,
            0xc4,
            0x2f,
            0x96,
            0xd1,
            0xb7,
            0x52,
            0x28,
            0x4d,
            0x3b,
        ]
    }

    open spec fn count(w: Seq<nat>) -> nat {
        w[0]
    }

    open spec fn at(w: Seq<nat>, x: Tensor, i: int) -> real {
        mx_code(x[i], group_scale(w, x, (i / w[1] as int) as nat), w[2])
    }

    fn count_exec(w: &[u64]) -> (n: u64) {
        w[0]
    }
}

impl MxPart for MxScales {
    open spec fn name() -> Seq<char> {
        "coral/mx-scales"@
    }

    fn name_exec() -> (s: &'static str) {
        "coral/mx-scales"
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xc8,
            0xd9,
            0xe3,
            0xdd,
            0xd8,
            0x51,
            0x7c,
            0xe3,
            0x3d,
            0x95,
            0x43,
            0x74,
            0xf0,
            0x3f,
            0x0d,
            0x4e,
            0x2a,
            0x55,
            0x2f,
            0x99,
            0x9c,
            0xc4,
            0xf4,
            0x24,
            0x20,
            0x89,
            0x32,
            0xc9,
            0x05,
            0xd2,
            0xd0,
            0xf6,
        ]
    }

    open spec fn count(w: Seq<nat>) -> nat {
        w[0] / w[1]
    }

    open spec fn at(w: Seq<nat>, x: Tensor, i: int) -> real {
        group_scale(w, x, i as nat)
    }

    fn count_exec(w: &[u64]) -> (n: u64) {
        w[0] / w[1]
    }
}

impl<P: MxPart> Named for PartOp<P> {
    open spec fn id() -> Seq<char> {
        P::name()
    }

    fn id_exec() -> (s: &'static str) {
        P::name_exec()
    }
}

impl<P: MxPart> OpSpec for PartOp<P> {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(1), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(1), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Rounded
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Rounded)
    }

    fn may_hand_on(_w: &[u64]) -> (r: bool) {
        false
    }

    fn meaning_exec() -> [u8; 32] {
        P::meaning_exec()
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        mx_words(w)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if mx_shaped(w, ins) {
            Some(Seq::new(P::count(w), |i: int| P::at(w, ins[0][0], i)))
        } else {
            None
        }
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        Self::check(w)?;
        if lens.len() != 1 || lens[0] != w[0] {
            return None;
        }
        proof {
            reveal(mx_shaped);
            reveal(one_each);
            let ghost ins = seq![seq![Seq::new(w@[0] as nat, |i: int| 0real)]];
            assert(one_each(ins, lens@));
            assert(Self::exact(attr_words(w@), ins) is Some);
        }
        Some(P::count_exec(w))
    }

    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[0] % w[1] == 0 && (w[2] == 4 || w[2] == 8) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

} // verus!
