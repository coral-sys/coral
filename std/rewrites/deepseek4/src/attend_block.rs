//! The split of `coral/attend-block` by heads. The operator is `coral/attend-blocks` over the past
//! and the block as one window (`past_and_block`), so its split is that operator's.
#[cfg(verus_keep_ghost)]
use crate::cut::with_rows;
use crate::cut::{Reads, Shared};
use coral_op_sparse_attention::attend::AttendBlock;
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::attend::{past_and_block, scaled, AttendBlocks};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::Meaning;
use coral_op_shaped::shaped::ShapedOp;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The words after the first of the `coral/attend-blocks` that computes the same.
// verus-lint: allow(no-new-open-spec): names a piece of the statement; the lemmas of this file unfold it
spec fn as_one_window(more: Seq<u64>) -> Seq<u64> {
    seq![more[0], more[1], more[2], (more[3] + more[4]) as u64, 0, 0, more[5]]
}

/// The two operators have the same value, for any number of rows.
proof fn lemma_one_window(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>)
    requires
        <ShapedOp<AttendBlock> as Shared>::takes(more),
    ensures
        <ShapedOp<AttendBlocks> as Shared>::takes(as_one_window(more)),
        <ShapedOp<AttendBlock> as Shared>::reads(more) == <ShapedOp<AttendBlocks> as Shared>::reads(
            as_one_window(more),
        ),
        ShapedOp::<AttendBlock>::exact(with_rows(rows, more), ins) == ShapedOp::<
            AttendBlocks,
        >::exact(with_rows(rows, as_one_window(more)), ins),
{
    let (w, v) = (with_rows(rows, more), with_rows(rows, as_one_window(more)));
    assert(<ShapedOp<AttendBlock> as Shared>::reads(more) =~= <ShapedOp<
        AttendBlocks,
    > as Shared>::reads(as_one_window(more)));
    assert(w.len() == 7 && w[4] == more[3] && w[5] == more[4] && w[6] == more[5]);
    assert(v =~= past_and_block(w));
    assert(v[0] == w[0] && v[1] == w[1] && v[2] == w[2] && v[3] == w[3] && v[5] == 0 && scaled(v)
        == scaled(w));
    let (mine, theirs) = (AttendBlock::takes(w), AttendBlocks::takes(v));
    crate::attend_blocks::lemma_lengths(v);
    assert(theirs.len() == 5);
    assert(mine.len() == 5);
    assert(theirs[0] == mine[0] && theirs[1] == mine[1] && theirs[2] == mine[2] && theirs[3]
        == mine[3] && theirs[4] == mine[4]);
    assert(mine =~= theirs);
    assert(AttendBlock::counts(w, ins) == AttendBlocks::counts(v, ins));
    assert(Seq::new(AttendBlock::gives(w), |i: int| AttendBlock::at(w, ins, i)) =~= Seq::new(
        AttendBlocks::gives(v),
        |i: int| AttendBlocks::at(v, ins, i),
    ));
}

/// Words after the first, which counts the heads: width, turned, group, window, each, format. A
/// head reads its own query and its own sink. Each head reads whole the three parts of the kept
/// rows, which are those of the past and of the block.
impl Shared for ShapedOp<AttendBlock> {
    open spec fn takes(more: Seq<u64>) -> bool {
        more.len() == 6 && more[2] != 0 && more[3] + more[4] <= u64::MAX
    }

    open spec fn reads(more: Seq<u64>) -> Seq<Reads> {
        seq![Reads::Rows(more[0]), Reads::Rows(1), Reads::Whole, Reads::Whole, Reads::Whole]
    }

    open spec fn out(more: Seq<u64>) -> nat {
        more[0] as nat
    }

    proof fn lemma_fits(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        reveal(crate::cut::fit);
        lemma_one_window(rows, more, ins);
        <ShapedOp<AttendBlocks> as Shared>::lemma_fits(rows, as_one_window(more), ins);
    }

    proof fn lemma_run(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>, lo: nat, n: nat) {
        reveal(crate::cut::fit);
        lemma_one_window(rows, more, ins);
        lemma_one_window(n, more, crate::cut::runs_of(Self::reads(more), ins, lo, n));
        <ShapedOp<AttendBlocks> as Shared>::lemma_run(rows, as_one_window(more), ins, lo, n);
    }

    fn sizes(more: &[u64]) -> (r: Option<(Vec<Reads>, u64)>) {
        if more.len() != 6 || more[2] == 0 || more[3].checked_add(more[4]).is_none() {
            return None;
        }
        let reads =
            vec![Reads::Rows(more[0]), Reads::Rows(1), Reads::Whole, Reads::Whole, Reads::Whole];
        assert(reads@ =~= Self::reads(more@));
        Some((reads, more[0]))
    }
}

} // verus!
