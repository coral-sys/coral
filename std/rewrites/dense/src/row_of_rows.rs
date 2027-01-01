//! **A row put together from rows is the row of all pieces** ([`RowOfRows`]): the join of n pieces
//! is the join of g joins, each of a run of neighbouring pieces. The runs follow each other and
//! cover all n. Any widths, any number of places. A partition cannot say it, since no operator
//! computes one run of pieces out of all n inputs, so it is a law about a node: node 0 of the law
//! joins the runs, and node j + 1 joins run j.
//!
//! **A node that reads one input twice is refused.** The core finds an input of a law's node by the
//! first equal input of the replaced node, and the law is said for all values of the inputs, also
//! of two that are the same input. There it would be false.
use crate::partition::small_ops::{check_op_family, check_op_is};
#[cfg(verus_keep_ghost)]
use crate::partition::small_ops::{lemma_row_means, op_is};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{imap_of, lemma_find, NodeIdData};
use coral_graph_ir::data::{InputData, LawUseData, NodeData, PartUseData, PickData, RegisteredSpec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{operator_semantics_of, part_use_ok, rewrite_use_ok};
use coral_graph_ir::plugin::law::LawSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_graph_ir::plugin::op::{At, Holds, PlaceIn};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_row, row};
use coral_op_dense::copy::Concat;
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{concat_exact, pieces_at, width_upto};
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{by_row, lemma_by_row, lemma_by_row_ext, lemma_by_row_len, single};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{OperatorSemantics, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{GraphNode, GraphNodeId, Input, OpId};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::{
    ext_pos, is_cur, law_entry_ok, law_node_exact, law_node_exact_inputs, law_shape_ok,
};
use core::marker::PhantomData;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::seq_lib::lemma_flatten_concat;

verus! {

// ---------------------------------------------------------------- the words
/// The runs of `n` pieces: run j goes from `b[j]` up to `b[j + 1]`, none is empty, and together
/// they are all pieces.
// verus-lint: allow(no-new-open-spec): the words of the law's statement, which a reader has to see
#[verifier::opaque]
pub open spec fn runs_cover(b: Seq<nat>, n: nat) -> bool {
    &&& b.len() >= 2 && b[0] == 0 && b[b.len() - 1] == n
    &&& forall|j: int| 0 <= j < b.len() - 1 ==> #[trigger] b[j] < b[j + 1]
}

/// The words of the join of the pieces from `lo` up to `hi`. `w`: places, then a width for each
/// piece.
// verus-lint: allow(no-new-open-spec): the words of the law's statement, which a reader has to see
pub open spec fn words_between(w: Seq<nat>, lo: nat, hi: nat) -> Seq<nat> {
    seq![w[0]] + w.subrange(1 + lo as int, 1 + hi as int)
}

/// The words of the join of run j.
// verus-lint: allow(no-new-open-spec): the words of the law's statement, which a reader has to see
pub open spec fn run_words(w: Seq<nat>, b: Seq<nat>, j: int) -> Seq<nat> {
    words_between(w, b[j], b[j + 1])
}

/// The words of the join of all runs: places, then the width of each run.
// verus-lint: allow(no-new-open-spec): the words of the law's statement, which a reader has to see
pub open spec fn top_words(w: Seq<nat>, b: Seq<nat>) -> Seq<nat> {
    seq![w[0]] + Seq::new(
        (b.len() - 1) as nat,
        |j: int| (width_upto(w, b[j + 1]) - width_upto(w, b[j])) as nat,
    )
}

/// The value of the join of run j.
// verus-lint: allow(no-new-open-spec): the words of the law's statement, which a reader has to see
pub open spec fn run_value(w: Seq<nat>, b: Seq<nat>, ins: Seq<Seq<Tensor>>, j: int) -> Option<
    Tensor,
> {
    concat_exact(run_words(w, b, j), ins.subrange(b[j] as int, b[j + 1] as int))
}

/// The values of the first `g` runs, each as one input.
// verus-lint: allow(no-new-open-spec): the words of the law's statement, which a reader has to see
pub open spec fn runs_joined(w: Seq<nat>, b: Seq<nat>, ins: Seq<Seq<Tensor>>, g: nat) -> Seq<
    Seq<Tensor>,
> {
    Seq::new(g, |j: int| seq![run_value(w, b, ins, j)->Some_0])
}

// ---------------------------------------------------------------- the runs
/// A run ends at the last piece at most.
proof fn lemma_bound(b: Seq<nat>, n: nat, j: int)
    requires
        runs_cover(b, n),
        0 <= j < b.len(),
    ensures
        b[j] <= n,
    decreases b.len() - j,
{
    reveal(runs_cover);
    if j < b.len() - 1 {
        assert(b[j] < b[j + 1]);
        lemma_bound(b, n, j + 1);
    }
}

/// Where the runs begin and end.
proof fn lemma_ends(b: Seq<nat>, n: nat)
    requires
        runs_cover(b, n),
    ensures
        b.len() >= 2 && b[0] == 0 && b[b.len() - 1] == n,
{
    reveal(runs_cover);
}

/// The run among the first `i` that has piece `k`.
proof fn lemma_run_of(b: Seq<nat>, n: nat, k: nat, i: int) -> (j: int)
    requires
        runs_cover(b, n),
        0 < i < b.len(),
        k < b[i],
    ensures
        0 <= j < i,
        b[j] <= k < b[j + 1],
    decreases i,
{
    reveal(runs_cover);
    if b[i - 1] <= k {
        i - 1
    } else {
        lemma_run_of(b, n, k, i - 1)
    }
}

/// The first `k` widths of a run, beside those before the run.
proof fn lemma_width_between(w: Seq<nat>, lo: nat, hi: nat, k: nat)
    requires
        lo + k <= hi < w.len(),
    ensures
        width_upto(words_between(w, lo, hi), k) + width_upto(w, lo) == width_upto(w, lo + k),
    decreases k,
{
    if k > 0 {
        lemma_width_between(w, lo, hi, (k - 1) as nat);
        assert(words_between(w, lo, hi)[k as int] == w[(lo + k) as int]);
    }
}

/// The width of run j is what the join of all runs says of it.
proof fn lemma_run_width(w: Seq<nat>, b: Seq<nat>, j: int)
    requires
        w.len() >= 2 && runs_cover(b, (w.len() - 1) as nat),
        0 <= j < b.len() - 1,
    ensures
        b[j] < b[j + 1] < w.len(),
        run_words(w, b, j).len() == 1 + b[j + 1] - b[j],
        width_upto(run_words(w, b, j), (b[j + 1] - b[j]) as nat) == top_words(w, b)[j + 1],
{
    reveal(runs_cover);
    lemma_bound(b, (w.len() - 1) as nat, j + 1);
    lemma_width_between(w, b[j], b[j + 1], (b[j + 1] - b[j]) as nat);
}

/// The first `j` runs are as wide as their pieces.
proof fn lemma_top_width(w: Seq<nat>, b: Seq<nat>, j: nat)
    requires
        w.len() >= 2 && runs_cover(b, (w.len() - 1) as nat),
        j < b.len(),
    ensures
        width_upto(top_words(w, b), j) == width_upto(w, b[j as int]),
    decreases j,
{
    reveal(runs_cover);
    if j > 0 {
        lemma_top_width(w, b, (j - 1) as nat);
        lemma_run_width(w, b, j - 1);
        lemma_width_between(w, b[j - 1], b[j as int], (b[j as int] - b[j - 1]) as nat);
    }
}

// ---------------------------------------------------------------- one place
/// As many entries as the widths say.
proof fn lemma_flat_len(pieces: Seq<Tensor>, w: Seq<nat>, k: nat)
    requires
        k <= pieces.len(),
        k < w.len(),
        forall|i: int| 0 <= i < k ==> (#[trigger] pieces[i]).len() == w[i + 1],
    ensures
        pieces.take(k as int).flatten().len() == width_upto(w, k),
    decreases k,
{
    if k > 0 {
        lemma_flat_len(pieces, w, (k - 1) as nat);
        let front = pieces.take(k - 1);
        assert(pieces.take(k as int) =~= front.push(pieces[k - 1]));
        front.lemma_flatten_push(pieces[k - 1]);
    } else {
        assert(pieces.take(0) =~= Seq::empty());
    }
}

/// The first `j` runs of a list of pieces, each put together.
spec fn runs_flat(pieces: Seq<Tensor>, b: Seq<nat>, j: nat) -> Seq<Tensor> {
    Seq::new(j, |i: int| pieces.subrange(b[i] as int, b[i + 1] as int).flatten())
}

/// The pieces up to `hi`, put together, are those up to `lo` and the run behind them.
proof fn lemma_flat_step(pieces: Seq<Tensor>, lo: int, hi: int)
    requires
        0 <= lo <= hi <= pieces.len(),
    ensures
        pieces.take(hi).flatten() == pieces.take(lo).flatten() + pieces.subrange(lo, hi).flatten(),
{
    assert(pieces.take(hi) =~= pieces.take(lo) + pieces.subrange(lo, hi));
    lemma_flatten_concat(pieces.take(lo), pieces.subrange(lo, hi));
}

/// One run more is one put together more.
proof fn lemma_runs_step(pieces: Seq<Tensor>, b: Seq<nat>, i: int)
    requires
        i >= 0,
    ensures
        runs_flat(pieces, b, (i + 1) as nat).flatten() == runs_flat(pieces, b, i as nat).flatten()
            + pieces.subrange(b[i] as int, b[i + 1] as int).flatten(),
{
    let (front, run) = (
        runs_flat(pieces, b, i as nat),
        pieces.subrange(b[i] as int, b[i + 1] as int).flatten(),
    );
    assert(runs_flat(pieces, b, (i + 1) as nat) =~= front.push(run));
    front.lemma_flatten_push(run);
}

/// **Runs put together, and then put together again, are all pieces put together.**
proof fn lemma_flat_runs(pieces: Seq<Tensor>, b: Seq<nat>, j: nat)
    requires
        runs_cover(b, pieces.len()),
        j < b.len(),
    ensures
        runs_flat(pieces, b, j).flatten() == pieces.take(b[j as int] as int).flatten(),
    decreases j,
{
    reveal(runs_cover);
    if j > 0 {
        let i = j - 1;
        lemma_flat_runs(pieces, b, i as nat);
        lemma_bound(b, pieces.len(), i + 1);
        assert(b[i] < b[i + 1]);
        lemma_runs_step(pieces, b, i);
        lemma_flat_step(pieces, b[i] as int, b[i + 1] as int);
    } else {
        assert(runs_flat(pieces, b, 0) =~= pieces.take(0));
    }
}

// ---------------------------------------------------------------- the values
/// Each input is one tensor of `w[0]` rows of its width.
#[verifier::opaque]
spec fn shaped(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    &&& ins.len() == w.len() - 1
    &&& forall|k: int| 0 <= k < ins.len() ==> (#[trigger] ins[k]).len() == 1
    &&& forall|k: int| 0 <= k < ins.len() ==> (#[trigger] ins[k])[0].len() == w[0] * w[k + 1]
}

/// When a join has a value, and which.
proof fn lemma_join(w: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        w.len() >= 1,
    ensures
        concat_exact(w, ins) is Some <==> shaped(w, ins),
        concat_exact(w, ins) matches Some(t) ==> t == by_row(
            w[0],
            width_upto(w, (w.len() - 1) as nat),
            |p: nat| pieces_at(w, ins, p).flatten(),
        ),
{
    reveal(concat_exact);
    reveal(single);
    reveal(shaped);
}

/// The pieces of run j have their shapes.
spec fn run_shaped(w: Seq<nat>, b: Seq<nat>, ins: Seq<Seq<Tensor>>, j: int) -> bool {
    shaped(run_words(w, b, j), ins.subrange(b[j] as int, b[j + 1] as int))
}

/// Pieces of a row with their shapes have them in each run too.
proof fn lemma_run_shaped(w: Seq<nat>, b: Seq<nat>, ins: Seq<Seq<Tensor>>, j: int)
    requires
        w.len() >= 2 && runs_cover(b, (w.len() - 1) as nat),
        shaped(w, ins),
        0 <= j < b.len() - 1,
    ensures
        run_shaped(w, b, ins, j),
{
    reveal(runs_cover);
    reveal(shaped);
    lemma_run_width(w, b, j);
    let (own, words) = (ins.subrange(b[j] as int, b[j + 1] as int), run_words(w, b, j));
    assert forall|k: int| 0 <= k < own.len() implies (#[trigger] own[k]).len() == 1
        && own[k][0].len() == words[0] * words[k + 1] by {
        assert(own[k] == ins[b[j] + k]);
        assert(words[k + 1] == w[b[j] + k + 1]);
    }
}

/// A piece that has its shape in run j has it in the row.
proof fn lemma_piece_shaped(w: Seq<nat>, b: Seq<nat>, ins: Seq<Seq<Tensor>>, j: int, k: int)
    requires
        0 <= j < b.len() - 1,
        b[j] <= k < b[j + 1] < w.len(),
        ins.len() == w.len() - 1,
        run_shaped(w, b, ins, j),
    ensures
        ins[k].len() == 1 && ins[k][0].len() == w[0] * w[k + 1],
{
    reveal(shaped);
    let (own, words) = (ins.subrange(b[j] as int, b[j + 1] as int), run_words(w, b, j));
    let i = k - b[j];
    assert(own[i] == ins[k]);
    assert(words[i + 1] == w[k + 1]);
    assert(words[0] == w[0]);
}

/// Pieces that have their shapes in their runs have them in the row.
proof fn lemma_row_shaped(w: Seq<nat>, b: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        w.len() >= 2 && runs_cover(b, (w.len() - 1) as nat),
        ins.len() == w.len() - 1,
        forall|j: int| 0 <= j < b.len() - 1 ==> #[trigger] run_shaped(w, b, ins, j),
    ensures
        shaped(w, ins),
{
    lemma_ends(b, ins.len());
    assert forall|k: int| 0 <= k < ins.len() implies (#[trigger] ins[k]).len() == 1
        && ins[k][0].len() == w[0] * w[k + 1] by {
        let j = lemma_run_of(b, ins.len(), k as nat, b.len() - 1);
        lemma_bound(b, ins.len(), j + 1);
        lemma_piece_shaped(w, b, ins, j, k);
    }
    reveal(shaped);
}

/// The pieces of one place have the widths of the words.
proof fn lemma_pieces(w: Seq<nat>, ins: Seq<Seq<Tensor>>, p: nat)
    requires
        w.len() >= 1 && shaped(w, ins),
        p < w[0],
    ensures
        pieces_at(w, ins, p).len() == w.len() - 1,
        pieces_at(w, ins, p).flatten().len() == width_upto(w, (w.len() - 1) as nat),
{
    reveal(shaped);
    let (all, n) = (pieces_at(w, ins, p), (w.len() - 1) as nat);
    assert forall|k: int| 0 <= k < n implies (#[trigger] all[k]).len() == w[k + 1] by {
        assert(ins[k][0].len() == w[0] * w[k + 1]);
        lemma_row(ins[k][0], w[0], w[k + 1], p);
    }
    lemma_flat_len(all, w, n);
    assert(all.take(n as int) =~= all);
}

/// The pieces of a run at place `p` are those of the row that belong to it.
proof fn lemma_run_pieces(w: Seq<nat>, b: Seq<nat>, ins: Seq<Seq<Tensor>>, j: int, p: nat)
    requires
        w.len() >= 2 && runs_cover(b, (w.len() - 1) as nat),
        ins.len() == w.len() - 1,
        0 <= j < b.len() - 1,
    ensures
        pieces_at(run_words(w, b, j), ins.subrange(b[j] as int, b[j + 1] as int), p) == pieces_at(
            w,
            ins,
            p,
        ).subrange(b[j] as int, b[j + 1] as int),
{
    reveal(runs_cover);
    let (own, part) = (run_words(w, b, j), ins.subrange(b[j] as int, b[j + 1] as int));
    lemma_run_width(w, b, j);
    let run = pieces_at(w, ins, p).subrange(b[j] as int, b[j + 1] as int);
    assert forall|k: int| 0 <= k < b[j + 1] - b[j] implies #[trigger] pieces_at(own, part, p)[k]
        == run[k] by {
        assert(own[k + 1] == w[b[j] + k + 1]);
        assert(part[k] == ins[b[j] + k]);
    }
    assert(pieces_at(own, part, p) =~= run);
}

/// Place `p` of a join is its pieces there, put together.
proof fn lemma_join_place(w: Seq<nat>, ins: Seq<Seq<Tensor>>, p: nat)
    requires
        w.len() >= 1 && concat_exact(w, ins) is Some,
        p < w[0],
    ensures
        concat_exact(w, ins)->Some_0.len() == w[0] * width_upto(w, (w.len() - 1) as nat),
        row(concat_exact(w, ins)->Some_0, width_upto(w, (w.len() - 1) as nat), p) == pieces_at(
            w,
            ins,
            p,
        ).flatten(),
{
    let (wide, f) = (width_upto(w, (w.len() - 1) as nat), |q: nat| pieces_at(w, ins, q).flatten());
    lemma_join(w, ins);
    lemma_pieces(w, ins, p);
    lemma_by_row_len(w[0], wide, f);
    lemma_by_row(w[0], wide, f, p);
}

/// Place `p` of the join of run j is that run's pieces, put together.
proof fn lemma_run_place(w: Seq<nat>, b: Seq<nat>, ins: Seq<Seq<Tensor>>, j: int, p: nat)
    requires
        w.len() >= 2 && runs_cover(b, (w.len() - 1) as nat),
        ins.len() == w.len() - 1,
        0 <= j < b.len() - 1,
        run_value(w, b, ins, j) is Some,
        p < w[0],
    ensures
        run_value(w, b, ins, j)->Some_0.len() == w[0] * top_words(w, b)[j + 1],
        row(run_value(w, b, ins, j)->Some_0, top_words(w, b)[j + 1], p) == pieces_at(
            w,
            ins,
            p,
        ).subrange(b[j] as int, b[j + 1] as int).flatten(),
{
    reveal(runs_cover);
    lemma_run_width(w, b, j);
    lemma_run_pieces(w, b, ins, j, p);
    lemma_join_place(run_words(w, b, j), ins.subrange(b[j] as int, b[j + 1] as int), p);
}

/// **The mathematics.** The row of all pieces has a value on the same inputs as each run has, and
/// it is the join of the runs.
pub proof fn lemma_row_of_rows(w: Seq<nat>, b: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        w.len() >= 2 && runs_cover(b, (w.len() - 1) as nat),
        ins.len() == w.len() - 1,
    ensures
        concat_exact(w, ins) is Some <==> forall|j: int|
            0 <= j < b.len() - 1 ==> #[trigger] run_value(w, b, ins, j) is Some,
        concat_exact(w, ins) is Some ==> concat_exact(
            top_words(w, b),
            runs_joined(w, b, ins, (b.len() - 1) as nat),
        ) == concat_exact(w, ins),
{
    reveal(runs_cover);
    let g = (b.len() - 1) as nat;
    lemma_join(w, ins);
    assert forall|j: int| 0 <= j < g implies (#[trigger] run_value(w, b, ins, j) is Some
        <==> run_shaped(w, b, ins, j)) by {
        lemma_run_width(w, b, j);
        lemma_join(run_words(w, b, j), ins.subrange(b[j] as int, b[j + 1] as int));
    }
    if concat_exact(w, ins) is Some {
        assert forall|j: int| 0 <= j < g implies #[trigger] run_value(w, b, ins, j) is Some by {
            lemma_run_shaped(w, b, ins, j);
        }
        lemma_top_value(w, b, ins);
    } else if forall|j: int| 0 <= j < g ==> #[trigger] run_value(w, b, ins, j) is Some {
        assert forall|j: int| 0 <= j < g implies #[trigger] run_shaped(w, b, ins, j) by {
            assert(run_value(w, b, ins, j) is Some);
        }
        lemma_row_shaped(w, b, ins);
    }
}

/// The join of the runs, where each has a value.
proof fn lemma_top_value(w: Seq<nat>, b: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        w.len() >= 2 && runs_cover(b, (w.len() - 1) as nat),
        concat_exact(w, ins) is Some,
        forall|j: int| 0 <= j < b.len() - 1 ==> #[trigger] run_value(w, b, ins, j) is Some,
    ensures
        concat_exact(top_words(w, b), runs_joined(w, b, ins, (b.len() - 1) as nat)) == concat_exact(
            w,
            ins,
        ),
{
    reveal(runs_cover);
    let (g, n) = ((b.len() - 1) as nat, (w.len() - 1) as nat);
    let (top, joined) = (top_words(w, b), runs_joined(w, b, ins, g));
    lemma_join(w, ins);
    lemma_join(top, joined);
    lemma_top_width(w, b, g);
    assert(ins.len() == n) by {
        reveal(shaped);
    }
    assert(shaped(top, joined)) by {
        reveal(shaped);
        assert forall|j: int| 0 <= j < g implies (#[trigger] joined[j]).len() == 1
            && joined[j][0].len() == top[0] * top[j + 1] by {
            lemma_run_len(w, b, ins, j);
        }
    }
    let f = |p: nat| pieces_at(top, joined, p).flatten();
    let h = |p: nat| pieces_at(w, ins, p).flatten();
    assert forall|p: nat| p < w[0] implies #[trigger] f(p) == h(p) by {
        let all = pieces_at(w, ins, p);
        lemma_pieces(w, ins, p);
        assert(pieces_at(top, joined, p) =~= runs_flat(all, b, g)) by {
            assert forall|j: int| 0 <= j < g implies #[trigger] pieces_at(top, joined, p)[j]
                == runs_flat(all, b, g)[j] by {
                lemma_run_place(w, b, ins, j, p);
            }
        }
        lemma_flat_runs(all, b, g);
        assert(all.take(n as int) =~= all);
    }
    lemma_by_row_ext(w[0], width_upto(w, n), f, h);
}

/// The length of the join of run j, also where there is no place.
proof fn lemma_run_len(w: Seq<nat>, b: Seq<nat>, ins: Seq<Seq<Tensor>>, j: int)
    requires
        w.len() >= 2 && runs_cover(b, (w.len() - 1) as nat),
        0 <= j < b.len() - 1,
        run_value(w, b, ins, j) is Some,
    ensures
        run_value(w, b, ins, j)->Some_0.len() == w[0] * top_words(w, b)[j + 1],
{
    reveal(runs_cover);
    let (own, part) = (run_words(w, b, j), ins.subrange(b[j] as int, b[j + 1] as int));
    lemma_run_width(w, b, j);
    lemma_join(own, part);
    lemma_by_row_len(w[0], top_words(w, b)[j + 1], |q: nat| pieces_at(own, part, q).flatten());
}

// ---------------------------------------------------------------- the law's nodes
/// Node `sub` of those that replace node `base`.
// verus-lint: allow(no-new-open-spec): the words of the law's statement, which a reader has to see
pub open spec fn own_node(base: nat, sub: nat) -> GraphNodeId {
    GraphNodeId { base, sub }
}

/// Node `m` joins the pieces of `node` from `lo` up to `hi`.
#[verifier::opaque]
pub open spec fn joins_run(
    ops: Seq<RegisteredSpec>,
    node: GraphNode,
    m: GraphNode,
    w: Seq<nat>,
    lo: nat,
    hi: nat,
) -> bool {
    op_is::<Concat>(ops, m.op, words_between(w, lo, hi)) && m.inputs == node.inputs.subrange(
        lo as int,
        hi as int,
    )
}

/// Input j of node 0 is node j + 1 of this step, and no input of the replaced node is it.
// verus-lint: allow(no-new-open-spec): the words of the law's statement, which a reader has to see
pub open spec fn reads_run(node: GraphNode, top: GraphNode, base: nat, j: int) -> bool {
    &&& top.inputs[j].source == own_node(base, (j + 1) as nat)
    &&& is_cur(top.inputs[j].window) && !node.inputs.contains(top.inputs[j])
}

/// **The nodes `r` are a row of rows for `node`**, whose words are `w`, with the runs `b`.
#[verifier::opaque]
pub open spec fn is_row_of_rows(
    ops: Seq<RegisteredSpec>,
    node: GraphNode,
    base: nat,
    r: IMap<GraphNodeId, GraphNode>,
    w: Seq<nat>,
    b: Seq<nat>,
) -> bool {
    let g = b.len() - 1;
    let top = r[own_node(base, 0)];
    &&& w.len() >= 2 && runs_cover(b, (w.len() - 1) as nat)
    &&& op_is::<Concat>(ops, node.op, w) && node.inputs.len() == w.len() - 1
    &&& node.inputs.no_duplicates()
    &&& forall|m: GraphNodeId| #[trigger] r.contains_key(m) <==> m.base == base && m.sub <= g
    &&& op_is::<Concat>(ops, top.op, top_words(w, b)) && top.inputs.len() == g
    &&& forall|j: int| 0 <= j < g ==> #[trigger] reads_run(node, top, base, j)
    &&& forall|j: int|
        0 <= j < g ==> joins_run(
            ops,
            node,
            #[trigger] r[own_node(base, (j + 1) as nat)],
            w,
            b[j],
            b[j + 1],
        )
}

/// An input that the replaced node reads once is found where it stands.
pub(crate) proof fn lemma_found(node: GraphNode, k: int)
    requires
        node.inputs.no_duplicates(),
        0 <= k < node.inputs.len(),
    ensures
        ext_pos(node, node.inputs[k]) == Some(k),
{
    node.inputs.index_of_first_ensures(node.inputs[k]);
    assert(node.inputs.contains(node.inputs[k]));
}

/// The inputs of a node that reads a run of the replaced node's inputs are that run's values.
pub(crate) proof fn lemma_run_inputs(
    p: OperatorSemantics,
    node: GraphNode,
    r: IMap<GraphNodeId, GraphNode>,
    cs: Seq<Seq<Tensor>>,
    m: GraphNodeId,
    lo: int,
    i: int,
)
    requires
        node.inputs.no_duplicates() && cs.len() == node.inputs.len(),
        0 <= lo && 0 <= i <= r[m].inputs.len(),
        lo + r[m].inputs.len() <= node.inputs.len(),
        r[m].inputs == node.inputs.subrange(lo, lo + r[m].inputs.len()),
    ensures
        law_node_exact_inputs(p, node, r, cs, m, i) == Some(cs.subrange(lo, lo + i)),
    decreases i,
{
    if i > 0 {
        lemma_run_inputs(p, node, r, cs, m, lo, i - 1);
        assert(r[m].inputs[i - 1] == node.inputs[lo + i - 1]);
        lemma_found(node, lo + i - 1);
        assert(cs.subrange(lo, lo + i - 1).push(cs[lo + i - 1]) =~= cs.subrange(lo, lo + i));
    } else {
        assert(cs.subrange(lo, lo) =~= Seq::empty());
    }
}

/// The value of node j + 1 of the law is that of the join of run j. `runs`: the words of the whole
/// row, and where each run begins.
proof fn lemma_run_node<O: At<Concat, C>, C>(
    ops: Seq<RegisteredSpec>,
    node: GraphNode,
    base: nat,
    r: IMap<GraphNodeId, GraphNode>,
    runs: (Seq<nat>, Seq<nat>),
    cs: Seq<Seq<Tensor>>,
    j: int,
)
    requires
        ids_distinct::<O>(),
        is_row_of_rows(ops, node, base, r, runs.0, runs.1),
        cs.len() == node.inputs.len(),
        0 <= j < runs.1.len() - 1,
    ensures
        law_node_exact(operator_semantics_of::<O>(ops), node, r, cs, own_node(base, (j + 1) as nat))
            == run_value(runs.0, runs.1, cs, j),
{
    let (w, b) = runs;
    reveal(is_row_of_rows);
    reveal(runs_cover);
    let (p, m) = (operator_semantics_of::<O>(ops), own_node(base, (j + 1) as nat));
    assert(joins_run(ops, node, r[m], w, b[j], b[j + 1]));
    reveal(joins_run);
    assert(r.contains_key(m));
    lemma_run_width(w, b, j);
    lemma_bound(b, node.inputs.len(), j + 1);
    let many = r[m].inputs.len() as int;
    assert(many == b[j + 1] - b[j]);
    lemma_run_inputs(p, node, r, cs, m, b[j] as int, many);
    lemma_row_means::<O, Concat, C>(
        ops,
        r[m].op,
        run_words(w, b, j),
        cs.subrange(b[j] as int, b[j + 1] as int),
    );
}

/// The first `i` inputs of node 0 are the values of the first `i` runs, if each has one. `runs` as
/// in [`lemma_run_node`].
proof fn lemma_top_inputs<O: At<Concat, C>, C>(
    ops: Seq<RegisteredSpec>,
    node: GraphNode,
    base: nat,
    r: IMap<GraphNodeId, GraphNode>,
    runs: (Seq<nat>, Seq<nat>),
    cs: Seq<Seq<Tensor>>,
    i: nat,
)
    requires
        ids_distinct::<O>(),
        is_row_of_rows(ops, node, base, r, runs.0, runs.1),
        cs.len() == node.inputs.len(),
        i < runs.1.len(),
    ensures
        law_node_exact_inputs(
            operator_semantics_of::<O>(ops),
            node,
            r,
            cs,
            own_node(base, 0),
            i as int,
        ) == if forall|j: int| 0 <= j < i ==> #[trigger] run_value(runs.0, runs.1, cs, j) is Some {
            Some(runs_joined(runs.0, runs.1, cs, i))
        } else {
            None
        },
    decreases i,
{
    let (w, b) = runs;
    if i > 0 {
        let j = i - 1;
        lemma_top_inputs::<O, C>(ops, node, base, r, runs, cs, j as nat);
        lemma_run_node::<O, C>(ops, node, base, r, runs, cs, j);
        assert(reads_run(node, r[own_node(base, 0)], base, j)) by {
            reveal(is_row_of_rows);
            reveal(runs_cover);
        }
        node.inputs.index_of_first_ensures(r[own_node(base, 0)].inputs[j]);
        if forall|k: int| 0 <= k < i ==> #[trigger] run_value(w, b, cs, k) is Some {
            assert(run_value(w, b, cs, j) is Some);
            assert(runs_joined(w, b, cs, j as nat).push(seq![run_value(w, b, cs, j)->Some_0])
                =~= runs_joined(w, b, cs, i));
        }
    } else {
        assert(runs_joined(w, b, cs, 0) =~= Seq::empty());
    }
}

/// **The law's nodes have the replaced node's value**, or neither has one.
proof fn lemma_law_value<O: At<Concat, C>, C>(
    ops: Seq<RegisteredSpec>,
    node: GraphNode,
    base: nat,
    r: IMap<GraphNodeId, GraphNode>,
    w: Seq<nat>,
    b: Seq<nat>,
    cs: Seq<Seq<Tensor>>,
)
    requires
        ids_distinct::<O>(),
        is_row_of_rows(ops, node, base, r, w, b),
        cs.len() == node.inputs.len(),
    ensures
        law_node_exact(operator_semantics_of::<O>(ops), node, r, cs, own_node(base, 0)) == (
        operator_semantics_of::<O>(ops).exact)(node.op, cs),
{
    let g = (b.len() - 1) as nat;
    let top = r[own_node(base, 0)];
    assert(w.len() >= 2 && b.len() >= 2 && runs_cover(b, (w.len() - 1) as nat) && node.inputs.len()
        == w.len() - 1 && op_is::<Concat>(ops, node.op, w) && op_is::<Concat>(
        ops,
        top.op,
        top_words(w, b),
    ) && top.inputs.len() == g && r.contains_key(own_node(base, 0))) by {
        reveal(is_row_of_rows);
        reveal(runs_cover);
    }
    lemma_top_inputs::<O, C>(ops, node, base, r, (w, b), cs, g);
    lemma_row_of_rows(w, b, cs);
    lemma_row_means::<O, Concat, C>(ops, node.op, w, cs);
    lemma_row_means::<O, Concat, C>(ops, top.op, top_words(w, b), runs_joined(w, b, cs, g));
}

/// The nodes have the shape that the core asks for.
proof fn lemma_law_shape(
    ops: Seq<RegisteredSpec>,
    node: GraphNode,
    base: nat,
    r: IMap<GraphNodeId, GraphNode>,
    w: Seq<nat>,
    b: Seq<nat>,
)
    requires
        is_row_of_rows(ops, node, base, r, w, b),
    ensures
        law_shape_ok(own_node(base, 0), node, r),
{
    reveal(is_row_of_rows);
    reveal(runs_cover);
    let g = b.len() - 1;
    assert forall|m: GraphNodeId, i: int|
        #![trigger r[m].inputs[i]]
        r.contains_key(m) && 0 <= i < r[m].inputs.len() implies {
        ||| ext_pos(node, r[m].inputs[i]) is Some
        ||| {
            &&& coral_spec::optimization::preservation::law_internal_ok(m, r[m].inputs[i].source)
            &&& r.contains_key(r[m].inputs[i].source)
            &&& is_cur(r[m].inputs[i].window)
        }
    } by {
        if m.sub == 0 {
            assert(m == own_node(base, 0));
            assert(reads_run(node, r[m], base, i));
        } else {
            let j = m.sub - 1;
            assert(m == own_node(base, (j + 1) as nat));
            assert(joins_run(ops, node, r[m], w, b[j], b[j + 1]));
            reveal(joins_run);
            lemma_bound(b, node.inputs.len(), j + 1);
            assert(b[j] < b[j + 1]);
            assert(r[m].inputs[i] == node.inputs[b[j] + i]);
            lemma_found(node, b[j] + i);
        }
    }
}

/// **What the core asks of the law.**
proof fn lemma_law<O: At<Concat, C>, C>(
    ops: Seq<RegisteredSpec>,
    node: GraphNode,
    base: nat,
    r: IMap<GraphNodeId, GraphNode>,
    w: Seq<nat>,
    b: Seq<nat>,
)
    requires
        ids_distinct::<O>(),
        is_row_of_rows(ops, node, base, r, w, b),
    ensures
        law_entry_ok(operator_semantics_of::<O>(ops), own_node(base, 0), node, r),
{
    lemma_law_shape(ops, node, base, r, w, b);
    assert forall|cs: Seq<Seq<Tensor>>|
        cs.len() == node.inputs.len() implies #[trigger] law_node_exact(
        operator_semantics_of::<O>(ops),
        node,
        r,
        cs,
        own_node(base, 0),
    ) == (operator_semantics_of::<O>(ops).exact)(node.op, cs) by {
        lemma_law_value::<O, C>(ops, node, base, r, w, b, cs);
    }
    assert forall|cs: Seq<Seq<Tensor>>|
        cs.len() == node.inputs.len() && #[trigger] (operator_semantics_of::<O>(ops).exact)(
            node.op,
            cs,
        ) is Some implies law_node_exact(
        operator_semantics_of::<O>(ops),
        node,
        r,
        cs,
        own_node(base, 0),
    ) == (operator_semantics_of::<O>(ops).exact)(node.op, cs) by {
        lemma_law_value::<O, C>(ops, node, base, r, w, b, cs);
    }
}

/// [`lemma_law`] for the runs that a check has found, whichever they are.
proof fn lemma_law_checked<O: At<Concat, C>, C>(
    ops: Seq<RegisteredSpec>,
    node: GraphNode,
    base: nat,
    r: IMap<GraphNodeId, GraphNode>,
)
    requires
        ids_distinct::<O>(),
        exists|w: Seq<nat>, b: Seq<nat>| #[trigger] is_row_of_rows(ops, node, base, r, w, b),
    ensures
        law_entry_ok(operator_semantics_of::<O>(ops), own_node(base, 0), node, r),
{
    let (w, b) = choose|w: Seq<nat>, b: Seq<nat>| #[trigger]
        is_row_of_rows(ops, node, base, r, w, b);
    lemma_law::<O, C>(ops, node, base, r, w, b);
}

// ---------------------------------------------------------------- the check
/// Why nodes are not a row of rows for a node.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RowRefusal {
    /// The law's own words are not empty. It takes none: its nodes say everything.
    LawWords,
    /// The replaced node is no join of as many inputs as its words have widths.
    NotARow,
    /// The replaced node reads one input twice. The law would be false of it.
    ReadTwice,
    /// The replaced node reads a node of this law.
    ReadsOwn,
    /// The law's nodes are not node 0 and one for each run, in their order.
    NodeIds,
    /// Node 0 does not read the runs of this step, in their order.
    TopInputs,
    /// A run has no piece, or more than are left.
    RunLength,
    /// A run does not read the next pieces of the row, in their order.
    Pieces,
    /// A run is not joined with the places and the widths of its pieces.
    RunWords,
    /// The runs leave pieces of the row out.
    LeftOut,
    /// The runs are not joined with the row's places and the runs' widths.
    TopWords,
    /// The use names another length for a run than its places times its width.
    RunSize,
    /// A width does not fit in 64 bits.
    TooLarge,
}

impl RowRefusal {
    /// The phrase a refusal reports.
    pub fn cause(self) -> &'static str {
        match self {
            RowRefusal::LawWords => "row of rows: the law takes no words",
            RowRefusal::NotARow => "row of rows: the node is no join of its inputs",
            RowRefusal::ReadTwice => "row of rows: the node reads one input twice",
            RowRefusal::ReadsOwn => "row of rows: the node reads a node of the law",
            RowRefusal::NodeIds => "row of rows: the law's nodes are not one for each run and one for all",
            RowRefusal::TopInputs => "row of rows: the last join does not read the runs in order",
            RowRefusal::RunLength => "row of rows: a run has no piece, or more than are left",
            RowRefusal::Pieces => "row of rows: a run does not read the next pieces in order",
            RowRefusal::RunWords => "row of rows: a run is not joined by the widths of its pieces",
            RowRefusal::LeftOut => "row of rows: the runs leave a piece out",
            RowRefusal::TopWords => "row of rows: the runs are not joined by their widths",
            RowRefusal::RunSize => "row of rows: a run's length is not its places times its width",
            RowRefusal::TooLarge => "row of rows: a width does not fit in 64 bits",
        }
    }
}

/// Whether two inputs read the same node over the same steps.
pub(crate) fn same_input(a: &InputData, b: &InputData) -> (r: bool)
    ensures
        r == (a.den() == b.den()),
{
    let hi = match (a.hi, b.hi) {
        (Some(x), Some(y)) => x == y,
        (None, None) => true,
        _ => false,
    };
    let pick = match (a.pick, b.pick) {
        (PickData::Each, PickData::Each) => true,
        (PickData::Group, PickData::Group) => true,
        (PickData::Ends(x), PickData::Ends(y)) => x == y,
        _ => false,
    };
    a.source.base.0 == b.source.base.0 && a.source.sub == b.source.sub && a.edge == b.edge && a.lo
        == b.lo && hi && pick
}

/// **Whether the node reads each of its inputs once**, and none that is a node of this law.
pub(crate) fn check_reads(node: &NodeData, base: u64) -> (r: Result<(), RowRefusal>)
    ensures
        r is Ok ==> node.den().inputs.no_duplicates() && forall|k: int|
            0 <= k < node.inputs@.len() ==> !((#[trigger] node.den().inputs[k]).source.base == base
                && node.den().inputs[k].source.sub > 0),
{
    let ghost all = node.den().inputs;
    let mut i: usize = 0;
    while i < node.inputs.len()
        invariant
            all == node.den().inputs,
            i <= node.inputs@.len(),
            forall|x: int, y: int| 0 <= x < y < i ==> #[trigger] all[x] != #[trigger] all[y],
            forall|k: int|
                0 <= k < i ==> !((#[trigger] all[k]).source.base == base && all[k].source.sub > 0),
        decreases node.inputs@.len() - i,
    {
        let own = &node.inputs[i];
        assert(all[i as int] == own.den());
        if own.source.base.0 == base && own.source.sub > 0 {
            return Err(RowRefusal::ReadsOwn);
        }
        let mut j: usize = 0;
        while j < i
            invariant
                all == node.den().inputs,
                j <= i < node.inputs@.len(),
                own.den() == all[i as int],
                forall|x: int| 0 <= x < j ==> #[trigger] all[x] != all[i as int],
            decreases i - j,
        {
            assert(all[j as int] == node.inputs@[j as int].den());
            if same_input(&node.inputs[j], own) {
                return Err(RowRefusal::ReadTwice);
            }
            j += 1;
        }
        i += 1;
    }
    Ok(())
}

/// A join whose words and inputs are those of `node` from `lo` up to `hi` joins that run.
proof fn lemma_joins_run(
    ops: Seq<RegisteredSpec>,
    node: NodeData,
    own: NodeData,
    w: Seq<u64>,
    lo: int,
    hi: int,
)
    requires
        0 <= lo <= hi <= node.inputs@.len(),
        w.len() == node.inputs@.len() + 1,
        own.inputs@.len() == hi - lo,
        own.op < ops.len(),
        ops[own.op as int].id@ == Concat::id(),
        ops[own.op as int].attributes@.len() == hi - lo + 1,
        ops[own.op as int].attributes@[0] == w[0],
        forall|k: int|
            1 <= k <= hi - lo ==> #[trigger] ops[own.op as int].attributes@[k] == w[lo + k],
        forall|k: int|
            0 <= k < hi - lo ==> (#[trigger] own.inputs@[k]).den() == node.inputs@[lo + k].den(),
    ensures
        joins_run(ops, node.den(), own.den(), attr_words(w), lo as nat, hi as nat),
{
    reveal(joins_run);
    assert(attr_words(ops[own.op as int].attributes@) =~= words_between(
        attr_words(w),
        lo as nat,
        hi as nat,
    ));
    assert(own.den().inputs =~= node.den().inputs.subrange(lo, hi));
}

/// Checks that `own` joins the next pieces of `node`, from `lo` on. The result is where they end,
/// and how wide they are.
fn check_run(ops: &[RegisteredSpec], node: &NodeData, own: &NodeData, w: &[u64], lo: usize) -> (r:
    Result<(usize, u64), RowRefusal>)
    requires
        w@.len() == node.inputs@.len() + 1,
        lo <= node.inputs@.len(),
    ensures
        r matches Ok((hi, wide)) ==> lo < hi <= node.inputs@.len() && joins_run(
            ops@,
            node.den(),
            own.den(),
            attr_words(w@),
            lo as nat,
            hi as nat,
        ) && wide + width_upto(attr_words(w@), lo as nat) == width_upto(attr_words(w@), hi as nat),
{
    let many = own.inputs.len();
    // One word more than pieces, so what is left and that word fit a number.
    if many == 0 || many >= w.len() - lo {
        return Err(RowRefusal::RunLength);
    }
    if !check_op_family::<Concat>(ops, own.op) {
        return Err(RowRefusal::RunWords);
    }
    let have = ops[own.op as usize].attributes.as_slice();
    if have.len() != many + 1 || have[0] != w[0] {
        return Err(RowRefusal::RunWords);
    }
    let ghost words = attr_words(w@);
    let mut wide: u64 = 0;
    let mut i: usize = 0;
    while i < many
        invariant
            words == attr_words(w@),
            w@.len() == node.inputs@.len() + 1,
            many == own.inputs@.len() && lo + many <= node.inputs@.len() < usize::MAX,
            i <= many && have@.len() == many + 1,
            forall|k: int|
                0 <= k < i ==> (#[trigger] own.inputs@[k]).den() == node.inputs@[lo + k].den(),
            forall|k: int| 1 <= k <= i ==> #[trigger] have@[k] == w@[lo + k],
            wide + width_upto(words, lo as nat) == width_upto(words, (lo + i) as nat),
        decreases many - i,
    {
        if !same_input(&own.inputs[i], &node.inputs[lo + i]) {
            return Err(RowRefusal::Pieces);
        }
        let own_width = w[lo + i + 1];
        if have[i + 1] != own_width {
            return Err(RowRefusal::RunWords);
        }
        assert(words[lo + i + 1] == own_width);
        wide =
        match wide.checked_add(own_width) {
            Some(sum) => sum,
            None => return Err(RowRefusal::TooLarge),
        };
        i += 1;
    }
    let hi = lo + many;
    proof {
        lemma_joins_run(ops@, *node, *own, w@, lo as int, hi as int);
    }
    Ok((hi, wide))
}

/// An input that names a node behind node `base` is none of `inputs`, if none of these does.
pub(crate) proof fn lemma_not_from_outside(inputs: Seq<Input>, read: Input, base: u64)
    requires
        forall|k: int|
            0 <= k < inputs.len() ==> !((#[trigger] inputs[k]).source.base == base
                && inputs[k].source.sub > 0),
        read.source.base == base,
        read.source.sub > 0,
    ensures
        !inputs.contains(read),
{
    if inputs.contains(read) {
        let k = choose|k: int| 0 <= k < inputs.len() && #[trigger] inputs[k] == read;
        assert(inputs[k].source.sub > 0);
    }
}

/// Checks that node 0 reads the nodes behind it, in their order.
pub(crate) fn check_top_inputs(node: &NodeData, top: &NodeData, base: u64, runs: usize) -> (r: bool)
    requires
        forall|k: int|
            0 <= k < node.inputs@.len() ==> !((#[trigger] node.den().inputs[k]).source.base == base
                && node.den().inputs[k].source.sub > 0),
    ensures
        r ==> top.den().inputs.len() == runs && forall|j: int|
            0 <= j < runs ==> #[trigger] reads_run(node.den(), top.den(), base as nat, j),
{
    if top.inputs.len() != runs {
        return false;
    }
    let mut j: usize = 0;
    while j < runs
        invariant
            j <= runs == top.inputs@.len(),
            forall|k: int|
                0 <= k < node.inputs@.len() ==> !((#[trigger] node.den().inputs[k]).source.base
                    == base && node.den().inputs[k].source.sub > 0),
            forall|k: int|
                0 <= k < j ==> #[trigger] reads_run(node.den(), top.den(), base as nat, k),
        decreases runs - j,
    {
        let own = &top.inputs[j];
        let now = match own.hi {
            Some(hi) => hi == 1,
            None => false,
        };
        if own.source.base.0 != base || own.source.sub != j as u64 + 1 || own.lo != 0 || !now
            || !own.pick.is_each() {
            return false;
        }
        proof {
            let read = top.den().inputs[j as int];
            assert(read == own.den());
            lemma_not_from_outside(node.den().inputs, read, base);
            assert(reads_run(node.den(), top.den(), base as nat, j as int));
        }
        j += 1;
    }
    true
}

/// The nodes that a use names are those of its data, if their ids are 0, 1, 2, .. of the replaced
/// node.
pub(crate) proof fn lemma_use_nodes(u: LawUseData)
    requires
        forall|k: int|
            0 <= k < u.nodes@.len() ==> (#[trigger] u.nodes@[k]).0.den() == own_node(
                u.node as nat,
                k as nat,
            ),
    ensures
        forall|m: GraphNodeId| #[trigger]
            u.den().0.contains_key(m) <==> m.base == u.node && m.sub < u.nodes@.len(),
        forall|k: int|
            0 <= k < u.nodes@.len() ==> #[trigger] u.den().0[own_node(u.node as nat, k as nat)]
                == u.nodes@[k].1.den(),
{
    let s = u.nodes@.map_values(|p: (NodeIdData, NodeData)| (p.0.den(), p.1.den()));
    assert(u.den().0 == imap_of(s));
    assert forall|m: GraphNodeId| #[trigger]
        u.den().0.contains_key(m) <==> m.base == u.node && m.sub < u.nodes@.len() by {
        lemma_find(s, m, s.len());
        if m.base == u.node && m.sub < u.nodes@.len() {
            assert(u.nodes@[m.sub as int].0.den() == m);
            assert(s[m.sub as int].0 == m);
        }
    }
    assert forall|k: int| 0 <= k < u.nodes@.len() implies #[trigger] u.den().0[own_node(
        u.node as nat,
        k as nat,
    )] == u.nodes@[k].1.den() by {
        let m = own_node(u.node as nat, k as nat);
        lemma_find(s, m, s.len());
        assert(u.nodes@[k].0.den() == m);
        assert(s[k] == (m, u.nodes@[k].1.den()));
        assert(u.den().0.contains_key(m));
        let i = choose|i: int| 0 <= i < s.len() && #[trigger] s[i] == (m, u.den().0[m]);
        assert(u.nodes@[i].0.den() == own_node(u.node as nat, i as nat));
    }
}

/// The words of the last join, with one run more.
proof fn lemma_top_push(w: Seq<nat>, b: Seq<nat>, hi: nat, wide: nat)
    requires
        b.len() >= 1,
        wide + width_upto(w, b.last()) == width_upto(w, hi),
    ensures
        top_words(w, b.push(hi)) == top_words(w, b).push(wide),
{
    let more = b.push(hi);
    assert forall|j: int| 0 <= j < b.len() - 1 implies #[trigger] more[j] == b[j] && more[j + 1]
        == b[j + 1] by {}
    assert(top_words(w, more) =~= top_words(w, b).push(wide));
}

/// What was read of the law's nodes up to node `k`: their ids, and each run behind the one before
/// it.
#[verifier::opaque]
spec fn read_to(
    ops: Seq<RegisteredSpec>,
    u: LawUseData,
    node: GraphNode,
    w: Seq<nat>,
    b: Seq<nat>,
    k: int,
) -> bool {
    &&& 1 <= k <= u.nodes@.len() && b.len() == k && b[0] == 0
    &&& forall|j: int| 0 <= j < k - 1 ==> #[trigger] b[j] < b[j + 1]
    &&& forall|i: int|
        0 <= i < k ==> (#[trigger] u.nodes@[i]).0.den() == own_node(u.node as nat, i as nat)
    &&& forall|j: int|
        0 <= j < k - 1 ==> joins_run(
            ops,
            node,
            (#[trigger] u.nodes@[j + 1]).1.den(),
            w,
            b[j],
            b[j + 1],
        )
}

/// Run j of those read, with the next one behind them.
proof fn lemma_read_run(
    ops: Seq<RegisteredSpec>,
    u: LawUseData,
    node: GraphNode,
    w: Seq<nat>,
    b: Seq<nat>,
    j: int,
)
    requires
        read_to(ops, u, node, w, b, b.len() as int),
        0 <= j < b.len() - 1,
    ensures
        b[j] < b[j + 1],
        joins_run(ops, node, u.nodes@[j + 1].1.den(), w, b[j], b[j + 1]),
{
    reveal(read_to);
}

/// One run more.
proof fn lemma_read_next(
    ops: Seq<RegisteredSpec>,
    u: LawUseData,
    node: GraphNode,
    w: Seq<nat>,
    b: Seq<nat>,
    hi: nat,
)
    requires
        read_to(ops, u, node, w, b, b.len() as int),
        b.len() < u.nodes@.len(),
        b.last() < hi,
        u.nodes@[b.len() as int].0.den() == own_node(u.node as nat, b.len()),
        joins_run(ops, node, u.nodes@[b.len() as int].1.den(), w, b.last(), hi),
    ensures
        read_to(ops, u, node, w, b.push(hi), (b.len() + 1) as int),
{
    let more = b.push(hi);
    assert forall|j: int| 0 <= j < b.len() implies #[trigger] more[j] < more[j + 1] by {
        if j < b.len() - 1 {
            lemma_read_run(ops, u, node, w, b, j);
        }
    }
    assert forall|j: int| 0 <= j < b.len() implies joins_run(
        ops,
        node,
        (#[trigger] u.nodes@[j + 1]).1.den(),
        w,
        more[j],
        more[j + 1],
    ) by {
        if j < b.len() - 1 {
            lemma_read_run(ops, u, node, w, b, j);
        }
    }
    reveal(read_to);
}

/// What was read of the use's nodes, one after another, is a row of rows.
proof fn lemma_read_is_row(
    ops: Seq<RegisteredSpec>,
    u: LawUseData,
    node: GraphNode,
    w: Seq<nat>,
    b: Seq<nat>,
)
    requires
        w.len() >= 2 && b.last() == w.len() - 1 && b.len() == u.nodes@.len() && b.len() >= 2,
        read_to(ops, u, node, w, b, b.len() as int),
        op_is::<Concat>(ops, node.op, w) && node.inputs.len() == w.len() - 1,
        node.inputs.no_duplicates(),
        op_is::<Concat>(ops, u.nodes@[0].1.den().op, top_words(w, b)),
        u.nodes@[0].1.den().inputs.len() == b.len() - 1,
        forall|j: int|
            0 <= j < b.len() - 1 ==> #[trigger] reads_run(
                node,
                u.nodes@[0].1.den(),
                u.node as nat,
                j,
            ),
    ensures
        is_row_of_rows(ops, node, u.node as nat, u.den().0, w, b),
{
    reveal(read_to);
    let (base, r) = (u.node as nat, u.den().0);
    lemma_use_nodes(u);
    assert(r[own_node(base, 0)] == u.nodes@[0].1.den());
    assert forall|j: int| 0 <= j < b.len() - 1 implies joins_run(
        ops,
        node,
        #[trigger] r[own_node(base, (j + 1) as nat)],
        w,
        b[j],
        b[j + 1],
    ) by {
        assert(r[own_node(base, (j + 1) as nat)] == u.nodes@[j + 1].1.den());
    }
    reveal(is_row_of_rows);
    reveal(runs_cover);
}

/// Reads all runs, node after node. The result is the words that their join has to have, and where
/// each run begins.
fn check_all_runs(ops: &[RegisteredSpec], u: &LawUseData, node: &NodeData, w: &[u64]) -> (r: Result<
    (Vec<u64>, Ghost<Seq<nat>>),
    RowRefusal,
>)
    requires
        w@.len() == node.inputs@.len() + 1,
        w@.len() >= 2,
    ensures
        r matches Ok((top, b)) ==> {
            &&& u.nodes@.len() >= 2 && b@.len() == u.nodes@.len()
            &&& read_to(ops@, *u, node.den(), attr_words(w@), b@, u.nodes@.len() as int)
            &&& b@.last() == node.inputs@.len()
            &&& attr_words(top@) == top_words(attr_words(w@), b@)
        },
{
    let all = u.nodes.len();
    if all < 2 || u.nodes[0].0.base.0 != u.node || u.nodes[0].0.sub != 0 {
        return Err(RowRefusal::NodeIds);
    }
    let ghost words = attr_words(w@);
    let ghost mut b: Seq<nat> = seq![0nat];
    let mut top: Vec<u64> = Vec::new();
    top.push(w[0]);
    let mut lo: usize = 0;
    let mut k: usize = 1;
    proof {
        assert(attr_words(top@) =~= top_words(words, b));
        reveal(read_to);
    }
    while k < all
        invariant
            all == u.nodes@.len() && 1 <= k <= all,
            words == attr_words(w@) && w@.len() == node.inputs@.len() + 1,
            lo <= node.inputs@.len(),
            b.len() == k && b.last() == lo,
            read_to(ops@, *u, node.den(), words, b, k as int),
            attr_words(top@) == top_words(words, b),
        decreases all - k,
    {
        if u.nodes[k].0.base.0 != u.node || u.nodes[k].0.sub != k as u64 {
            return Err(RowRefusal::NodeIds);
        }
        let (hi, wide) = check_run(ops, node, &u.nodes[k].1, w, lo)?;
        proof {
            lemma_read_next(ops@, *u, node.den(), words, b, hi as nat);
            lemma_top_push(words, b, hi as nat, wide as nat);
            assert(attr_words(top@.push(wide)) =~= attr_words(top@).push(wide as nat));
            b = b.push(hi as nat);
        }
        top.push(wide);
        lo = hi;
        k += 1;
    }
    if lo != node.inputs.len() {
        return Err(RowRefusal::LeftOut);
    }
    Ok((top, Ghost(b)))
}

/// **Whether each length that the use names for a run is the run's own**: its places times its
/// width, whatever the replaced node's length is. `words`: the places, then the width of each run.
///
/// The graph's check asks a length rule for its form alone, and the derivation takes its numbers as
/// they are. A node's value has the length that the graph names and is what its operator gives, so
/// a wrong number makes a contract that nothing can meet, and the claim says nothing of a run that
/// has it. No theorem of this crate needs this check, so nothing is promised here: a test holds it.
fn sizes_right(u: &LawUseData, words: &[u64]) -> bool {
    let mut i: usize = 0;
    while i < u.lens.len()
        decreases u.lens@.len() - i,
    {
        let (id, rule) = &u.lens[i];
        if id.sub == 0 || id.sub >= words.len() as u64 {
            return false;
        }
        match words[0].checked_mul(words[id.sub as usize]) {
            Some(size) => if rule.konst != size || rule.coeff != 0 {
                return false;
            },
            None => return false,
        }
        i += 1;
    }
    true
}

/// **Checks that the law's nodes are a row of rows for the node.**
fn check_row(ops: &[RegisteredSpec], binds: &[u64], u: &LawUseData, node: &NodeData) -> (r: Result<
    (),
    RowRefusal,
>)
    ensures
        r is Ok ==> exists|w: Seq<nat>, b: Seq<nat>| #[trigger]
            is_row_of_rows(ops@, node.den(), u.node as nat, u.den().0, w, b),
{
    if !binds.is_empty() {
        return Err(RowRefusal::LawWords);
    }
    if !check_op_family::<Concat>(ops, node.op) {
        return Err(RowRefusal::NotARow);
    }
    let w = ops[node.op as usize].attributes.as_slice();
    if w.len() < 2 || w.len() - 1 != node.inputs.len() {
        return Err(RowRefusal::NotARow);
    }
    check_reads(node, u.node)?;
    let (top, b) = check_all_runs(ops, u, node, w)?;
    let first = &u.nodes[0].1;
    if !check_op_is::<Concat>(ops, first.op, top.as_slice()) {
        return Err(RowRefusal::TopWords);
    }
    if !check_top_inputs(node, first, u.node, u.nodes.len() - 1) {
        return Err(RowRefusal::TopInputs);
    }
    if !sizes_right(u, top.as_slice()) {
        return Err(RowRefusal::RunSize);
    }
    proof {
        lemma_read_is_row(ops@, *u, node.den(), attr_words(w@), b@);
    }
    Ok(())
}

/// The law over an op list. `H` stands for the list and finds the join by its type ([`Holds`]).
pub struct RowOfRows<H>(PhantomData<H>);

impl<H> Named for RowOfRows<H> {
    open spec fn id() -> Seq<char> {
        "coral/row-of-rows"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/row-of-rows"
    }
}

impl<O, H> LawSpec<O> for RowOfRows<H> where H: Holds<Concat>, O: At<Concat, PlaceIn<H, Concat>> {
    fn check_part(ops: &[RegisteredSpec], binds: &[u64], u: &PartUseData) -> (r: Result<
        (),
        &'static str,
    >) {
        Err("row of rows: this law splits nothing")
    }

    fn check_rewrite(ops: &[RegisteredSpec], binds: &[u64], u: &LawUseData, node: &NodeData) -> (r:
        Result<(), &'static str>) {
        match check_row(ops, binds, u, node) {
            Ok(()) => {
                proof {
                    let (base, r) = (u.node as nat, u.den().0);
                    if ids_distinct::<O>() {
                        lemma_law_checked::<O, PlaceIn<H, Concat>>(ops@, node.den(), base, r);
                    }
                }
                Ok(())
            },
            Err(e) => Err(e.cause()),
        }
    }
}

} // verus!
