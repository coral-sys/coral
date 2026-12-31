//! **The chosen experts plus one more product**: the sum that [`crate::experts`] defines, plus a
//! matrix times a row, as at the end of a layer with chosen experts and a shared one. As one
//! operator this is a single sum over an index, so a plan that computes it on several devices adds
//! their parts only once.
use crate::experts::RoundedExperts;
#[cfg(verus_keep_ghost)]
use coral_math::linalg::xmv;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, one_each, unlimited};
use coral_graph_ir::plugin::op::{unlimited_exec, OpClass, OpSpec, PortBound};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// `coral/rounded-experts-and-product`. Words: the fourteen of `coral/rounded-experts`, then
/// `inner`, the length of the product's row. Inputs: the seven of `coral/rounded-experts`; a row of
/// `inner`; a weight of `width` rows of `inner`, as checkpoints store it. The result is what
/// `coral/rounded-experts` gives, plus the weight times the row.
pub struct ExpertsAndProduct;

/// The matrix `ins[1]`, `out` rows of `inner`, times the row `ins[0]`.
// verus-lint: allow(no-new-open-spec): the second half of the operator's meaning
pub open spec fn row_product(out: nat, inner: nat, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if ins.len() == 2 && ins[0].len() == 1 && ins[1].len() == 1 && ins[0][0].len() == inner
        && ins[1][0].len() == out * inner {
        Some(xmv(ins[1][0], out, inner, ins[0][0]))
    } else {
        None
    }
}

/// The value of the operator: the values of the two halves added, where both have one.
#[verifier::opaque]
pub open spec fn experts_and_product(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if w.len() == 15 && ins.len() == 9 {
        match (
            RoundedExperts::exact(w.subrange(0, 14), ins.subrange(0, 7)),
            row_product(w[2], w[14], ins.subrange(7, 9)),
        ) {
            (Some(a), Some(b)) => Some(Seq::new(w[2], |e: int| a[e] + b[e])),
            _ => None,
        }
    } else {
        None
    }
}

/// Some inputs of these lengths for which the experts have a value, where there are any.
proof fn lemma_experts_there(w: Seq<nat>, lens: Seq<u64>) -> (a: Seq<Seq<Tensor>>)
    requires
        exists|ins: Seq<Seq<Tensor>>| #[trigger]
            one_each(ins, lens) && RoundedExperts::exact(w, ins) is Some,
    ensures
        one_each(a, lens),
        RoundedExperts::exact(w, a) is Some,
{
    choose|ins: Seq<Seq<Tensor>>| #[trigger]
        one_each(ins, lens) && RoundedExperts::exact(w, ins) is Some
}

impl Named for ExpertsAndProduct {
    open spec fn id() -> Seq<char> {
        "coral/rounded-experts-and-product"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/rounded-experts-and-product"
    }
}

impl OpSpec for ExpertsAndProduct {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(9), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(9), None)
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
        [
            0xbd,
            0x22,
            0x62,
            0xf5,
            0xfe,
            0xe4,
            0xcf,
            0xaf,
            0xb6,
            0xba,
            0x70,
            0x79,
            0xa7,
            0x5b,
            0x6a,
            0x0f,
            0xad,
            0x77,
            0x02,
            0x81,
            0xd5,
            0x3d,
            0xfe,
            0x79,
            0xc6,
            0x0f,
            0x8f,
            0xf4,
            0x57,
            0x0d,
            0xa1,
            0x7d,
        ]
    }

    /// The first fourteen words are those of `coral/rounded-experts`, and the product's row is not
    /// empty.
    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 15 && RoundedExperts::wf(w.subrange(0, 14)) && w[14] >= 1
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        experts_and_product(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            reveal(experts_and_product);
        }
        if w.len() != 15 || lens.len() != 9 {
            return None;
        }
        let (words, first) = (slice_subrange(w, 0, 14), slice_subrange(lens, 0, 7));
        RoundedExperts::out_len(words, first)?;
        let weight = w[2].checked_mul(w[14])?;
        if lens[7] != w[14] || lens[8] != weight {
            return None;
        }
        proof {
            let v = attr_words(w@);
            assert(attr_words(words@) =~= v.subrange(0, 14));
            // Inputs of the experts that have a value, and zeros for the product.
            let a = lemma_experts_there(attr_words(words@), first@);
            let b = seq![
                seq![Seq::new(lens@[7] as nat, |j: int| 0real)],
                seq![Seq::new(lens@[8] as nat, |j: int| 0real)],
            ];
            let ins = a + b;
            assert(one_each(ins, lens@)) by {
                reveal(one_each);
                assert forall|i: int| 0 <= i < 9 implies (#[trigger] ins[i]).len() == 1
                    && ins[i][0].len() == lens@[i] as nat by {
                    if i < 7 {
                        assert(ins[i] == a[i] && first@[i] == lens@[i]);
                    } else {
                        assert(ins[i] == b[i - 7]);
                    }
                }
            }
            assert(a.len() == 7) by {
                reveal(one_each);
            }
            assert(ins.subrange(0, 7) =~= a);
            assert(ins.subrange(7, 9) =~= b);
            assert(row_product(v[2], v[14], b) is Some);
            assert(Self::exact(v, ins) is Some);
        }
        Some(w[2])
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() != 15 || w[14] < 1 {
            return None;
        }
        let words = slice_subrange(w, 0, 14);
        RoundedExperts::check(words)?;
        assert(attr_words(words@) =~= attr_words(w@).subrange(0, 14));
        Some(OpKind::Continuous)
    }
}

} // verus!
