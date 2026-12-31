//! What a partition must prove, from facts about its ops. The split of an op family proves how its
//! parts' values give the whole value: each is a cut of it (`parts_are_cuts_of`), or they add up to
//! it (`parts_add_to`). It also proves that the op is defined wherever part 0 is
//! (`part_implies_whole`). The rest is the same for every op and is proved here once: the slices,
//! the combine, and core's three clauses (`partition_exact`, `partition_defined`,
//! `partition_zero`).
//!
//! A value has several rows, one per place ([`coral_op_dense::places`]); a cut takes the same run
//! of columns of each.
#[cfg(verus_keep_ghost)]
use crate::partition::division::*;
#[cfg(verus_keep_ghost)]
use coral_math::runs::{lemma_runs_scaled, lemma_scale_mono, scaled};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_digits, lemma_index_digits, lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_math::partition::{
    lemma_concat_runs, lemma_run_parts, lemma_runs_mono, parts_are_runs, run_parts, runs_wf,
};
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_ext, sum_range};
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{by_row, lemma_by_row, lemma_by_row_ext, lemma_by_row_len, single};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{OpId, PartitionOps};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::PartitionAxis;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Cuts
/// How a value is cut: `rows` rows, each of `b.last()` units of `w` entries; part `k` has units
/// `b[k] .. b[k + 1]` of every row. A unit is a column, or a head.
pub ghost struct Cuts {
    /// The rows.
    pub rows: nat,
    /// Entries per unit.
    pub w: nat,
    /// The bounds, in units.
    pub b: Seq<nat>,
}

impl Cuts {
    /// The number of parts.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn n(self) -> nat {
        (self.b.len() - 1) as nat
    }

    /// Units per row.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn extent(self) -> nat {
        self.b[self.b.len() - 1]
    }

    /// Entries per row.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn width(self) -> nat {
        self.extent() * self.w
    }

    /// Entries per row of part `k`.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn part_width(self, k: int) -> nat {
        ((self.b[k + 1] - self.b[k]) * self.w) as nat
    }

    /// The bounds are runs of an axis that is not empty, and there is a part.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn wf(self) -> bool {
        self.b.len() >= 2 && runs_wf(self.b, self.n()) && self.extent() > 0
    }

    /// Part `k`'s run of row `r` of `t`.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn piece(self, t: Tensor, k: int, r: nat) -> Tensor {
        row(t, self.width(), r).subrange(
            (self.b[k] * self.w) as int,
            (self.b[k + 1] * self.w) as int,
        )
    }

    /// Part `k` of `t`.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn cut(self, t: Tensor, k: int) -> Tensor {
        by_row(self.rows, self.part_width(k), |r: nat| self.piece(t, k, r))
    }

    /// The parts put back together: row `r` is row `r` of every part, in order.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn joined(self, ins: Seq<Seq<Tensor>>) -> Tensor {
        by_row(self.rows, self.width(), |r: nat| self.pieces(ins, r).flatten())
    }

    /// Row `r` of every part.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn pieces(self, ins: Seq<Seq<Tensor>>, r: nat) -> Seq<Tensor> {
        Seq::new(self.n(), |k: int| row(ins[k][0], self.part_width(k), r))
    }
}

/// The bounds of part `k`, in entries, are in order and inside the row.
pub proof fn lemma_cut_bounds(c: Cuts, k: int)
    requires
        c.wf(),
        0 <= k < c.n(),
    ensures
        c.b[k] <= c.b[k + 1] <= c.extent(),
        c.b[k] * c.w <= c.b[k + 1] * c.w <= c.width(),
        c.part_width(k) == c.b[k + 1] * c.w - c.b[k] * c.w,
{
    lemma_runs_mono(c.b, c.n(), k as nat, (k + 1) as nat);
    lemma_runs_mono(c.b, c.n(), (k + 1) as nat, c.n());
    let (lo, hi, e, w) = (c.b[k], c.b[k + 1], c.extent(), c.w);
    lemma_scale_mono(lo, hi, w);
    lemma_scale_mono(hi, e, w);
}

/// Row `r` of a cut is the piece of row `r` of the value.
pub proof fn lemma_cut_row(c: Cuts, t: Tensor, k: int, r: nat)
    requires
        c.wf(),
        0 <= k < c.n(),
        t.len() == c.rows * c.width(),
        r < c.rows,
    ensures
        c.cut(t, k).len() == c.rows * c.part_width(k),
        c.piece(t, k, r).len() == c.part_width(k),
        row(c.cut(t, k), c.part_width(k), r) == c.piece(t, k, r),
{
    lemma_cut_bounds(c, k);
    lemma_row(t, c.rows, c.width(), r);
    let f = |r: nat| c.piece(t, k, r);
    lemma_by_row_len(c.rows, c.part_width(k), f);
    lemma_by_row(c.rows, c.part_width(k), f, r);
}

/// A value that is one row is that row.
pub proof fn lemma_only_row(t: Tensor, cols: nat)
    requires
        t.len() == cols,
    ensures
        row(t, cols, 0) == t,
{
    lemma_mul_basics(cols as int);
    lemma_row(t, 1, cols, 0);
    assert forall|c: int| 0 <= c < cols implies row(t, cols, 0)[c] == t[c] by {
        assert(row(t, cols, 0)[c] == t[0 * cols + c]);
    }
    assert(row(t, cols, 0) =~= t);
}

/// A part of a value that is one row is one run of it.
pub proof fn lemma_one_row_cut(c: Cuts, t: Tensor, k: int)
    requires
        c.wf() && c.rows == 1,
        0 <= k < c.n(),
        t.len() == c.width(),
    ensures
        c.cut(t, k) == t.subrange((c.b[k] * c.w) as int, (c.b[k + 1] * c.w) as int),
        c.cut(t, k).len() == c.part_width(k),
{
    lemma_mul_basics(c.width() as int);
    lemma_mul_basics(c.part_width(k) as int);
    lemma_cut_row(c, t, k, 0);
    lemma_only_row(t, c.width());
    lemma_only_row(c.cut(t, k), c.part_width(k));
}

/// Entry `(r, j)` of a cut is entry `(r, b[k] * w + j)` of the value.
pub proof fn lemma_cut_entry(c: Cuts, t: Tensor, k: int, r: nat, j: nat)
    requires
        c.wf(),
        0 <= k < c.n(),
        t.len() == c.rows * c.width(),
        r < c.rows,
        j < c.part_width(k),
    ensures
        r * c.part_width(k) + j < c.cut(t, k).len(),
        r * c.width() + (c.b[k] * c.w + j) < t.len(),
        c.cut(t, k)[(r * c.part_width(k) + j) as int] == t[(r * c.width() + (c.b[k] * c.w
            + j)) as int],
{
    let (v, lo) = (c.part_width(k), c.b[k] * c.w);
    lemma_cut_bounds(c, k);
    lemma_cut_row(c, t, k, r);
    lemma_row(c.cut(t, k), c.rows, v, r);
    lemma_row(t, c.rows, c.width(), r);
    lemma_digits(r, c.rows, j, v);
    lemma_digits(r, c.rows, lo + j, c.width());
    assert(row(c.cut(t, k), v, r)[j as int] == c.cut(t, k)[(r * v + j) as int]);
    assert(row(t, c.width(), r)[(lo + j) as int] == t[(r * c.width() + (lo + j)) as int]);
}

/// The value of an op that works entry by entry on two inputs.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
pub open spec fn entrywise(g: spec_fn(real, real) -> real, a: Tensor, b: Tensor) -> Tensor {
    Seq::new(a.len(), |i: int| g(a[i], b[i]))
}

/// **An entry-by-entry op can be cut anywhere**: on the inputs' cuts it gives the cut of its
/// result.
pub proof fn lemma_entrywise_part(
    c: Cuts,
    g: spec_fn(real, real) -> real,
    a: Tensor,
    b: Tensor,
    k: int,
)
    requires
        c.wf(),
        0 <= k < c.n(),
        a.len() == c.rows * c.width(),
        b.len() == a.len(),
    ensures
        entrywise(g, c.cut(a, k), c.cut(b, k)) == c.cut(entrywise(g, a, b), k),
{
    let (y, v) = (entrywise(g, a, b), c.part_width(k));
    let (s, t) = (entrywise(g, c.cut(a, k), c.cut(b, k)), c.cut(y, k));
    lemma_by_row_len(c.rows, v, |r: nat| c.piece(a, k, r));
    lemma_by_row_len(c.rows, v, |r: nat| c.piece(b, k, r));
    lemma_by_row_len(c.rows, v, |r: nat| c.piece(y, k, r));
    assert forall|i: int| 0 <= i < c.rows * v implies s[i] == t[i] by {
        lemma_index_digits(i as nat, c.rows, v);
        let (r, j) = ((i / v as int) as nat, (i % v as int) as nat);
        lemma_cut_entry(c, a, k, r, j);
        lemma_cut_entry(c, b, k, r, j);
        lemma_cut_entry(c, y, k, r, j);
    }
    assert(s =~= t);
}

/// A tensor is built from its rows.
pub proof fn lemma_rows_rebuild(t: Tensor, rows: nat, width: nat)
    requires
        t.len() == rows * width,
    ensures
        by_row(rows, width, |r: nat| row(t, width, r)) == t,
{
    let f = |r: nat| row(t, width, r);
    reveal(by_row);
    let s = by_row(rows, width, f);
    assert forall|i: int| 0 <= i < t.len() implies s[i] == t[i] by {
        lemma_index_digits(i as nat, rows, width);
        lemma_row(t, rows, width, (i / width as int) as nat);
    }
    assert(s =~= t);
}

/// **The cuts put back together are the value.**
pub proof fn lemma_join_cuts(c: Cuts, t: Tensor, ins: Seq<Seq<Tensor>>)
    requires
        c.wf(),
        t.len() == c.rows * c.width(),
        forall|k: int| 0 <= k < c.n() ==> (#[trigger] ins[k])[0] == c.cut(t, k),
    ensures
        c.joined(ins) == t,
{
    let (f, g) = (|r: nat| c.pieces(ins, r).flatten(), |r: nat| row(t, c.width(), r));
    assert forall|r: nat| r < c.rows implies #[trigger] f(r) == g(r) by {
        lemma_join_row(c, t, ins, r);
    }
    lemma_by_row_ext(c.rows, c.width(), f, g);
    lemma_rows_rebuild(t, c.rows, c.width());
}

/// One row of the cuts put back together is that row of the value.
proof fn lemma_join_row(c: Cuts, t: Tensor, ins: Seq<Seq<Tensor>>, r: nat)
    requires
        c.wf(),
        t.len() == c.rows * c.width(),
        forall|k: int| 0 <= k < c.n() ==> (#[trigger] ins[k])[0] == c.cut(t, k),
        r < c.rows,
    ensures
        c.pieces(ins, r).flatten() == row(t, c.width(), r),
{
    let (y, b, n) = (row(t, c.width(), r), scaled(c.b, c.w), c.n());
    lemma_row(t, c.rows, c.width(), r);
    lemma_runs_scaled(c.b, n, c.w);
    lemma_run_parts(b, n);
    lemma_concat_runs(y, run_parts(b), b);
    let runs = Seq::new(n, |k: int| y.subrange(b[k] as int, b[k + 1] as int));
    assert forall|k: int| 0 <= k < n implies #[trigger] c.pieces(ins, r)[k] == runs[k] by {
        assert(ins[k][0] == c.cut(t, k));
        lemma_cut_row(c, t, k, r);
    }
    assert(c.pieces(ins, r) =~= runs);
}

/// A cut of zeros is zeros.
pub proof fn lemma_cut_zero(c: Cuts, k: int)
    requires
        c.wf(),
        0 <= k < c.n(),
    ensures
        c.cut(zero_tensor(c.rows * c.width()), k) == zero_tensor(c.rows * c.part_width(k)),
{
    let (t, v) = (zero_tensor(c.rows * c.width()), c.part_width(k));
    let f = |r: nat| c.piece(t, k, r);
    lemma_by_row_len(c.rows, v, f);
    assert forall|i: int| 0 <= i < c.rows * v implies #[trigger] c.cut(t, k)[i] == 0real by {
        lemma_index_digits(i as nat, c.rows, v);
        let r = (i / v as int) as nat;
        reveal(by_row);
        lemma_cut_bounds(c, k);
        lemma_row(t, c.rows, c.width(), r);
        assert(f(r)[i % v as int] == 0real);
    }
    assert(c.cut(t, k) =~= zero_tensor(c.rows * v));
}

// ---------------------------------------------------------------- What the small ops are
/// Op `o` takes cut `k` of a value of `c`'s shape, and has no value for another length.
#[verifier::opaque]
pub open spec fn takes_cut(p: OperatorSemantics, o: OpId, c: Cuts, k: int) -> bool {
    forall|t: Tensor| #[trigger]
        (p.exact)(o, seq![seq![t]]) == if t.len() == c.rows * c.width() {
            Some(c.cut(t, k))
        } else {
            None
        }
}

/// The ops take the cuts, in order.
#[verifier::opaque]
pub open spec fn takes_cuts(p: OperatorSemantics, ops: Seq<OpId>, c: Cuts) -> bool {
    ops.len() == c.n() && forall|k: int|
        0 <= k < ops.len() ==> takes_cut(p, #[trigger] ops[k], c, k)
}

/// What one of the ops of `takes_cuts` gives.
pub proof fn lemma_takes_cut(p: OperatorSemantics, ops: Seq<OpId>, c: Cuts, k: int, t: Tensor)
    requires
        takes_cuts(p, ops, c),
        0 <= k < c.n(),
    ensures
        ops.len() == c.n(),
        (p.exact)(ops[k], seq![seq![t]]) == if t.len() == c.rows * c.width() {
            Some(c.cut(t, k))
        } else {
            None
        },
{
    reveal(takes_cuts);
    reveal(takes_cut);
    assert(takes_cut(p, ops[k], c, k));
}

/// One tensor for each part, with the length of that part of a value of `c`'s shape.
#[verifier::opaque]
pub open spec fn shaped(ins: Seq<Seq<Tensor>>, c: Cuts) -> bool {
    single(ins, c.n()) && forall|k: int|
        0 <= k < c.n() ==> (#[trigger] ins[k])[0].len() == c.rows * c.part_width(k)
}

/// Op `o` puts the cuts back together.
#[verifier::opaque]
pub open spec fn joins(p: OperatorSemantics, o: OpId, c: Cuts) -> bool {
    forall|ins: Seq<Seq<Tensor>>| #[trigger]
        shaped(ins, c) ==> (p.exact)(o, ins) == Some(c.joined(ins))
}

/// `n` tensors, one each, of `len` entries.
#[verifier::opaque]
pub open spec fn alike(ins: Seq<Seq<Tensor>>, n: nat, len: nat) -> bool {
    single(ins, n) && forall|k: int| 0 <= k < n ==> (#[trigger] ins[k])[0].len() == len
}

/// `t` is the entrywise sum of the inputs, each of `len` entries.
#[verifier::opaque]
pub open spec fn is_sum_of(t: Tensor, ins: Seq<Seq<Tensor>>, len: nat) -> bool {
    &&& t.len() == len
    &&& forall|i: int|
        0 <= i < len ==> #[trigger] t[i] == sum_range(|k: int| ins[k][0][i], 0, ins.len() as int)
}

/// Op `o` adds `n` inputs of `len` entries.
#[verifier::opaque]
pub open spec fn adds(p: OperatorSemantics, o: OpId, n: nat, len: nat) -> bool {
    forall|ins: Seq<Seq<Tensor>>| #[trigger]
        alike(ins, n, len) ==> ((p.exact)(o, ins) matches Some(t) && is_sum_of(t, ins, len))
}

// ---------------------------------------------------------------- Core's zero clause
/// Every input that is read sliced is read through the cuts of its shape, `cs[i]`, and so is the
/// output. All of them split the same axis `b`.
#[verifier::opaque]
pub open spec fn slices_ok(
    p: OperatorSemantics,
    po: PartitionOps,
    cs: Seq<Cuts>,
    out: Cuts,
    b: Seq<nat>,
) -> bool {
    &&& cs.len() == po.in_slices.len()
    &&& forall|i: int|
        #![trigger cs[i]]
        0 <= i < cs.len() && po.in_slices[i] is Some ==> cs[i].b == b && takes_cuts(
            p,
            po.in_slices[i]->Some_0,
            cs[i],
        )
    &&& po.out_slices is Some ==> out.b == b && takes_cuts(p, po.out_slices->Some_0, out)
}

/// The cuts as a [`Division`]: part `k` is one run of each row.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
pub open spec fn one_run(c: Cuts) -> Division {
    Division { at: c, cut: |t: Tensor, k: int| c.cut(t, k) }
}

/// This division is well formed.
pub proof fn lemma_one_run(c: Cuts)
    requires
        c.wf(),
    ensures
        one_run(c).wf(),
{
    reveal(Division::keeps_zeros);
    let d = one_run(c);
    assert forall|k: int| 0 <= k < c.n() implies #[trigger] (d.cut)(zero_tensor(d.len()), k)
        == zero_tensor(d.part_len(k)) by {
        lemma_cut_zero(c, k);
    }
}

/// Ops that take the cuts take the parts of this division.
pub proof fn lemma_takes_one_run(p: OperatorSemantics, ops: Seq<OpId>, c: Cuts)
    requires
        takes_cuts(p, ops, c),
    ensures
        takes_parts(p, ops, one_run(c)),
{
    let d = one_run(c);
    assert(ops.len() == c.n()) by {
        reveal(takes_cuts);
    }
    assert forall|k: int, t: Tensor| 0 <= k < ops.len() implies #[trigger] (p.exact)(
        ops[k],
        seq![seq![t]],
    ) == if t.len() == d.len() {
        Some((d.cut)(t, k))
    } else {
        None
    } by {
        lemma_takes_cut(p, ops, c, k, t);
    }
    reveal(takes_parts);
}

/// An op that puts the cuts back together puts the parts of this division back.
pub proof fn lemma_joins_one_run(p: OperatorSemantics, o: OpId, c: Cuts)
    requires
        c.wf(),
        joins(p, o, c),
    ensures
        puts_back(p, o, one_run(c)),
{
    let d = one_run(c);
    assert(d.len() == c.rows * c.width());
    assert forall|t: Tensor, ins: Seq<Seq<Tensor>>|
        #![trigger (p.exact)(o, ins), t.len()]
        t.len() == d.len() && single(ins, c.n()) && (forall|k: int|
            0 <= k < c.n() ==> (#[trigger] ins[k])[0] == (d.cut)(t, k)) implies (p.exact)(o, ins)
        == Some(t) by {
        assert forall|k: int| 0 <= k < c.n() implies (#[trigger] ins[k])[0] == c.cut(t, k)
            && ins[k][0].len() == c.rows * c.part_width(k) by {
            assert(ins[k][0] == (d.cut)(t, k));
            lemma_by_row_len(c.rows, c.part_width(k), |r: nat| c.piece(t, k, r));
        }
        assert(shaped(ins, c)) by {
            reveal(shaped);
        }
        reveal(joins);
        assert(t.len() == d.len());
        lemma_join_cuts(c, t, ins);
    }
    reveal(puts_back);
}

/// **Core's zero clause** from the slices' facts.
pub proof fn lemma_row_zero(
    p: OperatorSemantics,
    po: PartitionOps,
    axis: PartitionAxis,
    cs: Seq<Cuts>,
    out: Cuts,
    parts: Seq<ISet<nat>>,
)
    requires
        slices_ok(p, po, cs, out, out.b),
        out.wf(),
        parts_are_runs(parts, out.b),
        parts.len() == out.n(),
        po.out_slices is Some ==> axis is Output,
    ensures
        partition_zero(p, po, axis, out.extent(), parts),
{
    let ds = Seq::new(cs.len(), |i: int| one_run(cs[i]));
    lemma_one_run(out);
    assert(divided(p, po, ds, one_run(out))) by {
        reveal(slices_ok);
        assert forall|i: int|
            #![trigger ds[i]]
            0 <= i < ds.len() && po.in_slices[i] is Some implies ds[i].wf() && ds[i].at.b == out.b
            && takes_parts(p, po.in_slices[i]->Some_0, ds[i]) by {
            assert(cs[i].b == out.b);
            lemma_one_run(cs[i]);
            lemma_takes_one_run(p, po.in_slices[i]->Some_0, cs[i]);
        }
        if po.out_slices is Some {
            lemma_takes_one_run(p, po.out_slices->Some_0, out);
        }
        reveal(divided);
    }
    lemma_division_zero(p, po, axis, ds, one_run(out), parts);
}

// ---------------------------------------------------------------- Core's exactness clause
/// Part `k`'s value and slices are defined at `cs`.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
pub open spec fn part_defined(
    p: OperatorSemantics,
    po: PartitionOps,
    cs: Seq<Seq<Tensor>>,
    k: int,
) -> bool {
    slices_defined(p, po, cs, k) && (p.exact)(po.parts[k], part_inputs(p, po, cs, k)) is Some
}

/// Part `k`'s value.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
pub open spec fn part_value(
    p: OperatorSemantics,
    po: PartitionOps,
    cs: Seq<Seq<Tensor>>,
    k: int,
) -> Tensor {
    (p.exact)(po.parts[k], part_inputs(p, po, cs, k))->Some_0
}

/// What the split of `op` must prove at inputs `cs` for an output split: part `k`'s value is cut
/// `k` of the whole value.
#[verifier::opaque]
pub open spec fn cuts_at(
    p: OperatorSemantics,
    op: OpId,
    po: PartitionOps,
    c: Cuts,
    cs: Seq<Seq<Tensor>>,
) -> bool {
    let y = (p.exact)(op, cs)->Some_0;
    &&& y.len() == c.rows * c.width()
    &&& forall|k: int|
        0 <= k < po.parts.len() ==> #[trigger] part_defined(p, po, cs, k) && part_value(
            p,
            po,
            cs,
            k,
        ) == c.cut(y, k)
}

/// `cuts_at`, for a whole value `y` that the caller names.
pub proof fn lemma_cuts_at(
    p: OperatorSemantics,
    op: OpId,
    po: PartitionOps,
    c: Cuts,
    cs: Seq<Seq<Tensor>>,
    y: Tensor,
)
    requires
        (p.exact)(op, cs) == Some(y),
        y.len() == c.rows * c.width(),
        forall|k: int|
            0 <= k < po.parts.len() ==> #[trigger] part_defined(p, po, cs, k) && part_value(
                p,
                po,
                cs,
                k,
            ) == c.cut(y, k),
    ensures
        cuts_at(p, op, po, c, cs),
{
    reveal(cuts_at);
}

/// What the split of `op` must prove at inputs `cs` for a reduction split: the parts' values add up
/// to the whole value, of `n` entries.
#[verifier::opaque]
pub open spec fn sums_at(
    p: OperatorSemantics,
    op: OpId,
    po: PartitionOps,
    n: nat,
    cs: Seq<Seq<Tensor>>,
) -> bool {
    let y = (p.exact)(op, cs)->Some_0;
    &&& y.len() == n
    &&& forall|k: int|
        0 <= k < po.parts.len() ==> #[trigger] part_defined(p, po, cs, k) && part_value(
            p,
            po,
            cs,
            k,
        ).len() == n
    &&& forall|r: int|
        0 <= r < n ==> #[trigger] y[r] == sum_range(
            |k: int| part_value(p, po, cs, k)[r],
            0,
            po.parts.len() as int,
        )
}

/// What a part reads of an input that is read sliced: its cut, where the input has the shape.
pub proof fn lemma_part_reads(
    p: OperatorSemantics,
    po: PartitionOps,
    cs: Seq<Seq<Tensor>>,
    k: int,
    i: int,
    c: Cuts,
)
    requires
        0 <= i < cs.len() && cs.len() == po.in_slices.len(),
        0 <= k < c.n(),
        po.in_slices[i] matches Some(ops) && takes_cuts(p, ops, c),
        cs[i].len() == 1,
    ensures
        cs[i][0].len() == c.rows * c.width() <==> (p.exact)(
            po.in_slices[i]->Some_0[k],
            seq![seq![cs[i][0]]],
        ) is Some,
        cs[i][0].len() == c.rows * c.width() ==> part_inputs(p, po, cs, k)[i] == seq![
            c.cut(cs[i][0], k),
        ],
{
    let ops = po.in_slices[i]->Some_0;
    lemma_takes_cut(p, ops, c, k, cs[i][0]);
    if cs[i][0].len() == c.rows * c.width() {
        assert(part_inputs(p, po, cs, k)[i] =~= seq![c.cut(cs[i][0], k)]);
    }
}

/// `cuts_at` wherever `op` is defined.
#[verifier::opaque]
pub open spec fn parts_are_cuts_of(
    p: OperatorSemantics,
    op: OpId,
    po: PartitionOps,
    c: Cuts,
) -> bool {
    forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some ==> cuts_at(p, op, po, c, cs)
}

/// `sums_at` wherever `op` is defined.
#[verifier::opaque]
pub open spec fn parts_add_to(p: OperatorSemantics, op: OpId, po: PartitionOps, n: nat) -> bool {
    forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some ==> sums_at(p, op, po, n, cs)
}

/// **Core's exactness clause for an output split.**
pub proof fn lemma_output_exact(p: OperatorSemantics, op: OpId, po: PartitionOps, c: Cuts)
    requires
        c.wf(),
        po.parts.len() == c.n(),
        parts_are_cuts_of(p, op, po, c),
        joins(p, po.combine, c),
        po.out_slices matches Some(outs) && takes_cuts(p, outs, c),
    ensures
        partition_exact(p, op, po),
{
    let d = one_run(c);
    lemma_joins_one_run(p, po.combine, c);
    assert(parts_are_of(p, op, po, d)) by {
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies parts_at(
            p,
            po,
            d,
            cs,
            (p.exact)(op, cs)->Some_0,
        ) by {
            reveal(parts_are_cuts_of);
            assert(cuts_at(p, op, po, c, cs));
            reveal(cuts_at);
            reveal(parts_at);
        }
        reveal(parts_are_of);
    }
    lemma_takes_one_run(p, po.out_slices->Some_0, c);
    lemma_division_exact(p, op, po, d);
}

/// The parts' values, added by `combine`, are the whole value.
proof fn lemma_combine_sums(
    p: OperatorSemantics,
    op: OpId,
    po: PartitionOps,
    n: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        sums_at(p, op, po, n, cs),
        adds(p, po.combine, po.parts.len(), n),
    ensures
        (p.exact)(po.combine, exact_part_results(p, po, cs)) == Some((p.exact)(op, cs)->Some_0),
{
    reveal(alike);
    reveal(is_sum_of);
    reveal(sums_at);
    reveal(single);
    let (m, y, pc) = (po.parts.len(), (p.exact)(op, cs)->Some_0, exact_part_results(p, po, cs));
    assert forall|k: int| 0 <= k < m implies (#[trigger] pc[k]).len() == 1 && pc[k][0]
        == part_value(p, po, cs, k) && pc[k][0].len() == n by {
        assert(part_defined(p, po, cs, k));
    }
    assert(alike(pc, m, n));
    reveal(adds);
    let t = (p.exact)(po.combine, pc)->Some_0;
    assert(is_sum_of(t, pc, n));
    assert forall|r: int| 0 <= r < n implies #[trigger] t[r] == y[r] by {
        let f = |k: int| pc[k][0][r];
        let g = |k: int| part_value(p, po, cs, k)[r];
        assert forall|k: int| 0 <= k < m implies #[trigger] f(k) == g(k) by {
            assert(pc[k][0] == part_value(p, po, cs, k));
        }
        lemma_sum_range_ext(f, g, 0, m as int);
    }
    assert(t =~= y);
}

/// **Core's exactness clause for a reduction split.** It has no out-slices: a part is a partial
/// sum, not a piece of the result.
pub proof fn lemma_reduction_exact(p: OperatorSemantics, op: OpId, po: PartitionOps, n: nat)
    requires
        parts_add_to(p, op, po, n),
        adds(p, po.combine, po.parts.len(), n),
        po.out_slices is None,
    ensures
        partition_exact(p, op, po),
{
    reveal(sums_at);
    reveal(partition_exact);
    assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies {
        &&& forall|k: int|
            0 <= k < po.parts.len() ==> slices_defined(p, po, cs, k) && (#[trigger] (p.exact)(
                po.parts[k],
                part_inputs(p, po, cs, k),
            )) is Some
        &&& (p.exact)(po.combine, exact_part_results(p, po, cs)) == (p.exact)(op, cs)
    } by {
        assert(sums_at(p, op, po, n, cs)) by {
            reveal(parts_add_to);
        }
        lemma_combine_sums(p, op, po, n, cs);
        assert forall|k: int| 0 <= k < po.parts.len() implies slices_defined(p, po, cs, k) && (
        #[trigger] (p.exact)(po.parts[k], part_inputs(p, po, cs, k))) is Some by {
            assert(part_defined(p, po, cs, k));
        }
    }
}

/// Wherever part 0 is defined, `op` is.
#[verifier::opaque]
pub open spec fn part_implies_whole(p: OperatorSemantics, op: OpId, po: PartitionOps) -> bool {
    forall|cs: Seq<Seq<Tensor>>|
        #![trigger (p.exact)(op, cs)]
        part_defined(p, po, cs, 0) ==> (p.exact)(op, cs) is Some
}

/// **Core's definedness clause**: one part's shape fixes the whole op's.
pub proof fn lemma_row_defined(p: OperatorSemantics, op: OpId, po: PartitionOps)
    requires
        po.parts.len() > 0,
        part_implies_whole(p, op, po),
    ensures
        partition_defined(p, op, po),
{
    reveal(partition_defined);
    reveal(part_implies_whole);
    assert forall|cs: Seq<Seq<Tensor>>|
        #![trigger (p.exact)(op, cs)]
        (forall|k: int|
            0 <= k < po.parts.len() ==> slices_defined(p, po, cs, k) && (#[trigger] (p.exact)(
                po.parts[k],
                part_inputs(p, po, cs, k),
            )) is Some) implies (p.exact)(op, cs) is Some by {
        assert((p.exact)(po.parts[0], part_inputs(p, po, cs, 0)) is Some);
        assert(part_defined(p, po, cs, 0));
    }
}

} // verus!
