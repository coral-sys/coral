//! The split of `coral/attend-taken-blocks` by heads. The operator is `coral/attend-blocks` over
//! the same choice in another form (`names_for`), and all heads read one choice, so its split is
//! that operator's.
#[cfg(verus_keep_ghost)]
use crate::attend_blocks::{
    lemma_one_number, lemma_part_defined, lemma_part_reads, lemma_reads, same_kept,
};
use crate::cut::{Reads, Shared};
#[cfg(verus_keep_ghost)]
use crate::cut::{fit, runs_of, with_rows};
use coral_op_sparse_attention::attend::AttendBlocks;
use coral_op_sparse_attention::taken::AttendTakenBlocks;
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::taken::{names_for, with_names};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_nat_distrib;
use coral_op_shaped::shaped::ShapedOp;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The two operators have a value on the same inputs with the same words, but that this one wants a
/// truth for each entry; and both values have the same length.
proof fn lemma_defined_alike(w: Seq<nat>, ins: Seq<Seq<Tensor>>)
    ensures
        ShapedOp::<AttendTakenBlocks>::exact(w, ins) is Some == (ShapedOp::<AttendBlocks>::exact(
            w,
            ins,
        ) is Some && ins[5].len() <= 32 * w[6]),
        ShapedOp::<AttendTakenBlocks>::exact(w, ins) is Some ==> ShapedOp::<
            AttendTakenBlocks,
        >::exact(w, ins)->Some_0.len() == ShapedOp::<AttendBlocks>::exact(w, ins)->Some_0.len(),
{
}

/// Words after the first, which counts the heads: width, turned, group, window, block, words,
/// format. Each head reads its own query and its own sink, and whole all the others: the kept rows,
/// the entries and the truths.
impl Shared for ShapedOp<AttendTakenBlocks> {
    open spec fn takes(more: Seq<u64>) -> bool {
        more.len() == 7 && more[2] != 0 && more[4] != 0 && more[5] != 0
    }

    open spec fn reads(more: Seq<u64>) -> Seq<Reads> {
        <ShapedOp<AttendBlocks> as Shared>::reads(more)
    }

    open spec fn out(more: Seq<u64>) -> nat {
        more[0] as nat
    }

    proof fn lemma_fits(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        lemma_defined_alike(with_rows(rows, more), ins);
        <ShapedOp<AttendBlocks> as Shared>::lemma_fits(rows, more, ins);
    }

    proof fn lemma_run(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>, lo: nat, n: nat) {
        let (w, v, q, d) = (
            with_rows(rows, more),
            with_rows(n, more),
            runs_of(Self::reads(more), ins, lo, n),
            more[0] as nat,
        );
        lemma_part_defined(rows, more, ins, lo, n);
        lemma_defined_alike(w, ins);
        lemma_defined_alike(v, q);
        lemma_reads(rows, more);
        lemma_reads(n, more);
        lemma_part_reads(rows, more, ins, lo, n);
        lemma_nat_distrib(lo + n, lo, n, d);
        lemma_nat_distrib(rows, lo + n, (rows - (lo + n)) as nat, d);
        reveal(fit);
        assert(ins.len() == 9 && ins[5] == q[5] && ins[8] == q[8]);
        if Self::exact(w, ins) is Some {
            let (y, p) = (Self::exact(w, ins)->Some_0, Self::exact(v, q)->Some_0);
            let m = ins[5].len();
            let (a, b) = (with_names(w, m), with_names(v, m));
            let (of, part) = (names_for(ins), names_for(q));
            assert(same_kept(of, part)) by {
                assert forall|i: int| 2 <= i < of.len() implies #[trigger] of[i] == part[i] by {
                    assert(ins[i] == q[i]);
                }
            }
            assert forall|i: int| 0 <= i < n * d implies #[trigger] p[i] == y[lo * d + i] by {
                lemma_one_number(a, b, of, part, lo, i);
            }
            assert(p =~= y.subrange((lo * d) as int, ((lo + n) * d) as int));
        }
    }

    fn sizes(more: &[u64]) -> (r: Option<(Vec<Reads>, u64)>) {
        if more.len() != 7 || more[2] == 0 || more[4] == 0 || more[5] == 0 {
            return None;
        }
        <ShapedOp<AttendBlocks> as Shared>::sizes(more)
    }
}

} // verus!
