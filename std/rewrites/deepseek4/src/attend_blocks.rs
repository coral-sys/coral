//! The split of `coral/attend-blocks` by heads: a head has its own query and its own sink, and all
//! heads read the same rows and entries.
use crate::cut::{Reads, Shared};
#[cfg(verus_keep_ghost)]
use crate::cut::{fit, runs_of, with_rows};
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::rotate::lemma_head_of_run;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_index_digits, lemma_nat_distrib, lemma_shift_digits, row};
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_ext, sum_range};
use coral_op_sparse_attention::attend::AttendBlocks;
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::attend::{kept_row, over_read, pull, scaled};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::Meaning;
use coral_op_shaped::shaped::ShapedOp;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_real_axioms::exp;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

/// The two lists of inputs have the same rows and entries: only the queries and the sinks may
/// differ.
// verus-lint: allow(no-new-open-spec): names a piece of the statement; the lemmas of this file unfold it
pub(crate) open spec fn same_kept(ins: Seq<Seq<Tensor>>, q: Seq<Seq<Tensor>>) -> bool {
    ins.len() == q.len() && forall|i: int| 2 <= i < ins.len() ==> #[trigger] ins[i] == q[i]
}

/// **What a head sums over the rows and the entries does not depend on how many heads there are**:
/// `w` and `v` may differ in their first word alone, and `f` and `g` are the same function.
proof fn lemma_over_read(
    w: Seq<nat>,
    v: Seq<nat>,
    ins: Seq<Seq<Tensor>>,
    q: Seq<Seq<Tensor>>,
    f: spec_fn(Tensor) -> real,
    g: spec_fn(Tensor) -> real,
)
    requires
        w.len() == 8 && v.len() == 8,
        forall|i: int| 1 <= i < 8 ==> #[trigger] w[i] == v[i],
        same_kept(ins, q),
        ins.len() >= 5 && (w[5] != 0 ==> ins.len() >= 8) && (w[5] != 0 && w[6] != 0 ==> ins.len()
            >= 9),
        forall|x: Tensor| #[trigger] f(x) == g(x),
    ensures
        over_read(w, ins, f) == over_read(v, q, g),
{
    reveal(over_read);
    assert(scaled(w) == scaled(v));
    assert(ins[2] == q[2] && ins[3] == q[3] && ins[4] == q[4]);
    assert forall|m: int| #[trigger] kept_row(w, ins, 2, m) == kept_row(v, q, 2, m) by {
        assert(kept_row(w, ins, 2, m) =~= kept_row(v, q, 2, m));
    }
    let (count, last) = (
        ins[2].len(),
        if ins[2].len() <= w[4] {
            ins[2].len()
        } else {
            w[4]
        },
    );
    lemma_sum_range_ext(
        |m: int| f(kept_row(w, ins, 2, m)),
        |m: int| g(kept_row(v, q, 2, m)),
        count - last,
        count as int,
    );
    if w[5] != 0 {
        assert(ins[5] == q[5] && ins[6] == q[6] && ins[7] == q[7]);
        assert forall|j: int| #[trigger] kept_row(w, ins, 5, j) == kept_row(v, q, 5, j) by {
            assert(kept_row(w, ins, 5, j) =~= kept_row(v, q, 5, j));
        }
        let (a, b) = (|j: int| f(kept_row(w, ins, 5, j)), |j: int| g(kept_row(v, q, 5, j)));
        assert forall|j: int| #[trigger] a(j) == b(j) by {}
        if w[6] == 0 {
            lemma_sum_range_ext(a, b, 0, ins[5].len() as int);
        } else {
            assert(ins[8] == q[8]);
            let chosen = |ins: Seq<Seq<Tensor>>, entry: spec_fn(int) -> real|
                |c: int|
                    if c < ins[5].len() && 0 <= ins[8][0][c].floor() < ins[5].len() {
                        entry(ins[8][0][c].floor())
                    } else {
                        0real
                    };
            lemma_sum_range_ext(chosen(ins, a), chosen(q, b), 0, w[6] as int);
        }
    }
}

/// Number `e` of head `h` of a part is number `e` of head `lo + h` of the whole.
pub(crate) proof fn lemma_one_number(
    w: Seq<nat>,
    v: Seq<nat>,
    ins: Seq<Seq<Tensor>>,
    q: Seq<Seq<Tensor>>,
    lo: nat,
    i: int,
)
    requires
        w.len() == 8 && v.len() == 8,
        forall|j: int| 1 <= j < 8 ==> #[trigger] w[j] == v[j],
        same_kept(ins, q),
        ins.len() >= 5 && (w[5] != 0 ==> ins.len() >= 8) && (w[5] != 0 && w[6] != 0 ==> ins.len()
            >= 9),
        ins[0].len() == 1 && ins[1].len() == 1 && ins[0][0].len() == w[0] * w[1] && ins[1][0].len()
            == w[0],
        lo + v[0] <= w[0],
        q[0] == seq![ins[0][0].subrange((lo * w[1]) as int, ((lo + v[0]) * w[1]) as int)],
        q[1] == seq![ins[1][0].subrange(lo as int, (lo + v[0]) as int)],
        0 <= i < v[0] * w[1],
    ensures
        AttendBlocks::at(v, q, i) == AttendBlocks::at(w, ins, lo * w[1] + i),
{
    let d = w[1];
    lemma_index_digits(i as nat, v[0], d);
    lemma_shift_digits(lo, i as nat, d);
    let (h, e) = ((i / d as int) as nat, i % d as int);
    lemma_head_of_run(ins[0][0], w[0], d, lo, v[0], h);
    let (whole, part) = (row(ins[0][0], d, lo + h), row(q[0][0], d, h));
    assert(whole == part);
    assert(q[1][0][h as int] == ins[1][0][(lo + h) as int]);
    let (f, g) = (|x: Tensor| pull(whole, x, w[1]) * x[e], |x: Tensor| pull(part, x, v[1]) * x[e]);
    let (a, b) = (|x: Tensor| pull(whole, x, w[1]), |x: Tensor| pull(part, x, v[1]));
    lemma_over_read(w, v, ins, q, f, g);
    lemma_over_read(w, v, ins, q, a, b);
    let j = lo * d + i;
    assert(j / d as int == lo + h && j % d as int == e);
    assert(AttendBlocks::at(w, ins, j) == over_read(w, ins, f) / (over_read(w, ins, a) + exp(
        ins[1][0][(lo + h) as int],
    )));
    assert(AttendBlocks::at(v, q, i) == over_read(v, q, g) / (over_read(v, q, b) + exp(
        q[1][0][h as int],
    )));
}

/// The length of each input, one by one: the first five, then those of the entries, then that of
/// the choice.
pub(crate) proof fn lemma_lengths(w: Seq<nat>)
    requires
        w[3] != 0,
    ensures
        ({
            let t = AttendBlocks::takes(w);
            &&& t.len() == if w[5] == 0 {
                5int
            } else if w[6] == 0 {
                8
            } else {
                9
            }
            &&& t[0] == w[0] * w[1] && t[1] == w[0] && t[2] == scaled(w) && t[3] == scaled(w) / w[3]
                && t[4] == w[2]
        }),
{
    let kept = seq![scaled(w), scaled(w) / w[3], w[2]];
    let first = seq![w[0] * w[1], w[0]];
    let near = first + kept;
    assert(kept.len() == 3 && first.len() == 2);
    assert(near.len() == 5);
    assert(near[2] == kept[0] && near[3] == kept[1] && near[4] == kept[2]);
    let far = near + kept;
    assert(far.len() == 8);
    assert(far[2] == near[2] && far[3] == near[3] && far[4] == near[4]);
    let t = AttendBlocks::takes(w);
    if w[5] == 0 {
        assert(t == near);
    } else if w[6] == 0 {
        assert(t == far);
    } else {
        assert(t == far.push(w[6]));
        assert(t.len() == 9);
    }
}

/// What the words say of the inputs: how many there are, that a head reads its own part of the
/// first two, and that it reads all of the others.
pub(crate) proof fn lemma_reads(rows: nat, more: Seq<u64>)
    requires
        <ShapedOp<AttendBlocks> as Shared>::takes(more),
    ensures
        ({
            let (w, reads, lens) = (
                with_rows(rows, more),
                <ShapedOp<AttendBlocks> as Shared>::reads(more),
                AttendBlocks::takes(with_rows(rows, more)),
            );
            &&& w.len() == 8 && w[0] == rows && forall|i: int|
                1 <= i < 8 ==> #[trigger] w[i] == more[i - 1]
            &&& reads.len() == lens.len() && reads.len() >= 5 && (more[4] != 0 ==> reads.len() >= 8)
                && (more[5] != 0 ==> reads.len() >= 9)
            &&& reads[0] == Reads::Rows(more[0]) && reads[1] == Reads::Rows(1)
            &&& forall|i: int| 2 <= i < reads.len() ==> #[trigger] reads[i] == Reads::Whole
            &&& lens[0] == rows * more[0] && lens[1] == rows
        }),
{
    let (w, reads, lens) = (
        with_rows(rows, more),
        <ShapedOp<AttendBlocks> as Shared>::reads(more),
        AttendBlocks::takes(with_rows(rows, more)),
    );
    assert(w.len() == 8 && w[0] == rows);
    assert forall|i: int| 1 <= i < 8 implies #[trigger] w[i] == more[i - 1] by {
        assert(attr_words(more)[i - 1] == more[i - 1] as nat);
    }
    assert(w[1] == more[0] && w[3] == more[2] && w[5] == more[4] && w[6] == more[5]);
    let whole = seq![Reads::Whole, Reads::Whole, Reads::Whole];
    let near = seq![Reads::Rows(more[0]), Reads::Rows(1)] + whole;
    assert(near.len() == 5 && near[0] == Reads::Rows(more[0]) && near[1] == Reads::Rows(1)
        && near[2] == Reads::Whole && near[3] == Reads::Whole && near[4] == Reads::Whole);
    lemma_lengths(w);
    assert(lens[0] == rows * more[0] && lens[1] == rows);
    if more[4] == 0 {
        assert(lens.len() == 5);
        assert(reads == near);
    } else {
        let far = near + whole;
        assert(far.len() == 8 && far[5] == Reads::Whole && far[6] == Reads::Whole && far[7]
            == Reads::Whole);
        assert(forall|i: int| 0 <= i < 5 ==> #[trigger] far[i] == near[i]);
        if more[5] == 0 {
            assert(lens.len() == 8);
            assert(reads == far);
        } else {
            assert(lens.len() == 9);
            assert(reads == far.push(Reads::Whole));
            assert(forall|i: int| 0 <= i < 8 ==> #[trigger] reads[i] == far[i]);
        }
    }
}

/// The part's inputs are the whole's: a run of the queries and of the sinks, and the same rows and
/// entries.
pub(crate) proof fn lemma_part_reads(
    rows: nat,
    more: Seq<u64>,
    ins: Seq<Seq<Tensor>>,
    lo: nat,
    n: nat,
)
    requires
        <ShapedOp<AttendBlocks> as Shared>::takes(more),
        fit(<ShapedOp<AttendBlocks> as Shared>::reads(more), rows, ins),
        lo + n <= rows,
    ensures
        ({
            let (q, d) = (
                runs_of(<ShapedOp<AttendBlocks> as Shared>::reads(more), ins, lo, n),
                more[0] as nat,
            );
            &&& same_kept(ins, q)
            &&& ins[0].len() == 1 && ins[1].len() == 1 && ins[0][0].len() == rows * d
                && ins[1][0].len() == rows
            &&& q[0] == seq![ins[0][0].subrange((lo * d) as int, ((lo + n) * d) as int)]
            &&& q[1] == seq![ins[1][0].subrange(lo as int, (lo + n) as int)]
            &&& q[0][0].len() == n * d && q[1][0].len() == n
        }),
{
    reveal(fit);
    let (reads, d) = (<ShapedOp<AttendBlocks> as Shared>::reads(more), more[0] as nat);
    lemma_reads(rows, more);
    assert(reads[0].fits(rows, ins[0]) && reads[1].fits(rows, ins[1]));
    lemma_mul_basics(rows as int);
    lemma_mul_basics(lo as int);
    lemma_mul_basics((lo + n) as int);
    lemma_nat_distrib(lo + n, lo, n, d);
    lemma_nat_distrib(rows, lo + n, (rows - (lo + n)) as nat, d);
}

/// Every tensor of an input has the length that `takes` says.
// verus-lint: allow(no-new-open-spec): a clause of the operator's value, by a name
spec fn long_as(ins: Seq<Seq<Tensor>>, takes: Seq<nat>) -> bool {
    forall|i: int, m: int|
        0 <= i < ins.len() && 0 <= m < ins[i].len() ==> (#[trigger] ins[i][m]).len() == takes[i]
}

/// If the lengths of `a` are right, so are those of `b`: its first two inputs have their own
/// lengths, and the others are the same.
proof fn lemma_long_as(a: Seq<Seq<Tensor>>, b: Seq<Seq<Tensor>>, x: Seq<nat>, y: Seq<nat>)
    requires
        same_kept(a, b) && long_as(a, x),
        x.len() == a.len() && y.len() == a.len() && a.len() >= 2,
        forall|i: int| 2 <= i < x.len() ==> #[trigger] x[i] == y[i],
        b[0].len() == 1 && b[1].len() == 1 && b[0][0].len() == y[0] && b[1][0].len() == y[1],
    ensures
        long_as(b, y),
{
    assert forall|i: int, m: int| 0 <= i < b.len() && 0 <= m < b[i].len() implies (
    #[trigger] b[i][m]).len() == y[i] by {
        if i >= 2 {
            assert(a[i] == b[i] && a[i][m].len() == x[i] && x[i] == y[i]);
        }
    }
}

/// The number of tensors is right for the part exactly where it is right for the whole.
proof fn lemma_counts(w: Seq<nat>, v: Seq<nat>, ins: Seq<Seq<Tensor>>, q: Seq<Seq<Tensor>>)
    requires
        same_kept(ins, q) && ins.len() >= 5,
        w[5] == v[5] && w[6] == v[6],
        (w[5] != 0 ==> ins.len() >= 8) && (w[6] != 0 ==> ins.len() >= 9),
        ins[0].len() == 1 && ins[1].len() == 1 && q[0].len() == 1 && q[1].len() == 1,
    ensures
        AttendBlocks::counts(w, ins) == AttendBlocks::counts(v, q),
{
    assert(ins[2] == q[2] && ins[3] == q[3] && ins[4] == q[4]);
    if w[5] != 0 {
        assert(ins[5] == q[5] && ins[6] == q[6] && ins[7] == q[7]);
    }
    if w[6] != 0 {
        assert(ins[8] == q[8]);
    }
}

/// The operator has a value exactly where there are as many inputs as its words say, each has a
/// right number of tensors (`counts`), and each tensor has the length that the words say.
proof fn lemma_defined(w: Seq<nat>, ins: Seq<Seq<Tensor>>)
    ensures
        ShapedOp::<AttendBlocks>::exact(w, ins) is Some == (ins.len() == AttendBlocks::takes(
            w,
        ).len() && AttendBlocks::counts(w, ins) && long_as(ins, AttendBlocks::takes(w))),
{
}

/// The part has a value exactly where the whole has one: only the queries and the sinks have
/// another length, each its own.
pub(crate) proof fn lemma_part_defined(
    rows: nat,
    more: Seq<u64>,
    ins: Seq<Seq<Tensor>>,
    lo: nat,
    n: nat,
)
    requires
        <ShapedOp<AttendBlocks> as Shared>::takes(more),
        fit(<ShapedOp<AttendBlocks> as Shared>::reads(more), rows, ins),
        lo + n <= rows,
    ensures
        ShapedOp::<AttendBlocks>::exact(with_rows(rows, more), ins) is Some <==> ShapedOp::<
            AttendBlocks,
        >::exact(
            with_rows(n, more),
            runs_of(<ShapedOp<AttendBlocks> as Shared>::reads(more), ins, lo, n),
        ) is Some,
{
    reveal(fit);
    let (w, v) = (with_rows(rows, more), with_rows(n, more));
    let q = runs_of(<ShapedOp<AttendBlocks> as Shared>::reads(more), ins, lo, n);
    let (tw, tv) = (AttendBlocks::takes(w), AttendBlocks::takes(v));
    lemma_reads(rows, more);
    lemma_reads(n, more);
    lemma_part_reads(rows, more, ins, lo, n);
    lemma_counts(w, v, ins, q);
    assert(forall|i: int| 1 <= i < 8 ==> #[trigger] w[i] == v[i]);
    assert forall|i: int| 2 <= i < tw.len() implies #[trigger] tw[i] == tv[i] by {}
    if long_as(ins, tw) {
        lemma_long_as(ins, q, tw, tv);
    }
    if long_as(q, tv) {
        lemma_long_as(q, ins, tv, tw);
    }
    lemma_defined(w, ins);
    lemma_defined(v, q);
}

/// Words after the first, which counts the heads: width, turned, group, window, block, chosen,
/// format. A group has at least one number: without that the number of scales is not defined. A
/// head reads its own query and its own sink. Each head reads whole the three parts of the kept
/// rows, with a `block` the three parts of the entries, and with `chosen` the numbers of the
/// entries that are read.
impl Shared for ShapedOp<AttendBlocks> {
    open spec fn takes(more: Seq<u64>) -> bool {
        more.len() == 7 && more[2] != 0 && (more[4] == 0 ==> more[5] == 0)
    }

    open spec fn reads(more: Seq<u64>) -> Seq<Reads> {
        let whole = seq![Reads::Whole, Reads::Whole, Reads::Whole];
        let near = seq![Reads::Rows(more[0]), Reads::Rows(1)] + whole;
        if more[4] == 0 {
            near
        } else if more[5] == 0 {
            near + whole
        } else {
            (near + whole).push(Reads::Whole)
        }
    }

    open spec fn out(more: Seq<u64>) -> nat {
        more[0] as nat
    }

    proof fn lemma_fits(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        reveal(fit);
        let (w, reads) = (with_rows(rows, more), Self::reads(more));
        lemma_reads(rows, more);
        lemma_mul_basics(rows as int);
        assert(AttendBlocks::counts(w, ins));
        assert(ins[0][0].len() == AttendBlocks::takes(w)[0] && ins[1][0].len()
            == AttendBlocks::takes(w)[1]);
        assert(reads[0].fits(rows, ins[0]) && reads[1].fits(rows, ins[1]));
        assert forall|i: int| 0 <= i < reads.len() implies (#[trigger] reads[i]).fits(
            rows,
            ins[i],
        ) by {
            if i >= 2 {
                assert(reads[i] == Reads::Whole);
            }
        }
    }

    proof fn lemma_run(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>, lo: nat, n: nat) {
        reveal(fit);
        let (w, v, q, d) = (
            with_rows(rows, more),
            with_rows(n, more),
            runs_of(Self::reads(more), ins, lo, n),
            more[0] as nat,
        );
        lemma_part_defined(rows, more, ins, lo, n);
        lemma_reads(rows, more);
        lemma_reads(n, more);
        lemma_part_reads(rows, more, ins, lo, n);
        lemma_nat_distrib(lo + n, lo, n, d);
        lemma_nat_distrib(rows, lo + n, (rows - (lo + n)) as nat, d);
        if Self::exact(w, ins) is Some {
            let (y, p) = (Self::exact(w, ins)->Some_0, Self::exact(v, q)->Some_0);
            assert forall|i: int| 0 <= i < n * d implies #[trigger] p[i] == y[lo * d + i] by {
                lemma_one_number(w, v, ins, q, lo, i);
            }
            assert(p =~= y.subrange((lo * d) as int, ((lo + n) * d) as int));
        }
    }

    fn sizes(more: &[u64]) -> (r: Option<(Vec<Reads>, u64)>) {
        if more.len() != 7 || more[2] == 0 || (more[4] == 0 && more[5] != 0) {
            return None;
        }
        let mut reads =
            vec![Reads::Rows(more[0]), Reads::Rows(1), Reads::Whole, Reads::Whole, Reads::Whole];
        if more[4] != 0 {
            reads.push(Reads::Whole);
            reads.push(Reads::Whole);
            reads.push(Reads::Whole);
        }
        if more[5] != 0 {
            reads.push(Reads::Whole);
        }
        assert(reads@ =~= Self::reads(more@));
        Some((reads, more[0]))
    }
}

} // verus!
