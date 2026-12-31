//! The split of a look-up by the rows of its table. The whole is `coral/lookup`. A part is
//! `coral/lookup-rows`: it has a run of the table's rows, and gives zeros for an index whose row is
//! not in that run. So one part gives the row that an index names, the others give zeros, and the
//! **sum** of the parts is the row. An index outside the whole table gives zeros in the whole and
//! in every part.
#[cfg(verus_keep_ghost)]
use crate::partition::by_rows::{lemma_axis_rows, lemma_cut_reads, whole_row};
#[cfg(verus_keep_ghost)]
use crate::partition::cuts::*;
use crate::partition::law::PartitionRefusal;
use crate::partition::small_ops::*;
#[cfg(verus_keep_ghost)]
use crate::partition::runs::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{opt_ops, parts_den};
use coral_graph_ir::data::PartUseData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, At, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_index_digits, lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_math::partition::lemma_runs_mono;
#[cfg(verus_keep_ghost)]
use coral_math::runs::lemma_scale_mono;
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_one, lemma_sum_range_zero, sum_range};
use coral_op_dense::copy::Lookup;
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{is_whole, lookup_exact, table_row, Slice};
#[cfg(verus_keep_ghost)]
use coral_op_dense::linear::Add;
use coral_op_dense::lookup_rows::LookupRows;
#[cfg(verus_keep_ghost)]
use coral_op_dense::lookup_rows::lookup_rows_exact;
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{by_row, lemma_by_row_at, lemma_by_row_len, single};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

/// The words of a look-up.
#[derive(Clone, Copy)]
pub struct SplitLookup {
    /// How many rows are looked up.
    pub places: u64,
    /// How many rows the table has.
    pub rows: u64,
    /// How many numbers a row has.
    pub width: u64,
}

/// The words of the whole.
// verus-lint: allow(no-new-open-spec): what a table row must hold; the check ensures it and the row's lemma unfolds it
pub open spec fn lookup_words(z: SplitLookup) -> Seq<nat> {
    seq![z.places as nat, z.rows as nat, z.width as nat]
}

/// The words of a part that has `rows` rows of the table, from row `from` on.
// verus-lint: allow(no-new-open-spec): what a table row must hold; the check ensures it and the row's lemma unfolds it
pub open spec fn lookup_part_words(z: SplitLookup, rows: nat, from: nat) -> Seq<nat> {
    seq![z.places as nat, rows, z.width as nat, from]
}

/// The first row of part `k`, where a unit of the axis has `n` rows.
// verus-lint: allow(no-new-open-spec): what a table row must hold; the check ensures it and the row's lemma unfolds it
pub open spec fn first_row(x: SplitAxis, n: nat, k: int) -> nat {
    lo_of(x.parts@, k) * n
}

/// The ops of the split: the table has `n` rows for each unit of the axis, a part has its run of
/// them and knows where it begins, and only the table is cut.
#[verifier::opaque]
pub open spec fn lookup_ops(x: SplitAxis, u: PartUseData, z: SplitLookup, n: nat) -> bool {
    &&& z.rows == x.extent * n
    &&& op_is::<Lookup>(x.ops@, OpId(u.op as nat), lookup_words(z))
    &&& u.ops@.len() == x.parts@.len()
    &&& forall|k: int|
        0 <= k < u.ops@.len() ==> op_is::<LookupRows>(
            x.ops@,
            OpId(#[trigger] u.ops@[k] as nat),
            lookup_part_words(z, x.width(k, n), first_row(x, n, k)),
        )
    &&& u.in_slices@.len() == 2 && u.in_slices@[0] is None
    &&& u.in_slices@[1] matches Some(l) && slices_are(x, l.ops@, 1, n * z.width as nat)
}

/// Checks that every part is a look-up in its run of the rows.
fn check_lookup_parts(x: &SplitAxis, u: &PartUseData, z: SplitLookup, n: u64) -> (r: bool)
    requires
        x.wf(),
    ensures
        r ==> u.ops@.len() == x.parts@.len() && forall|k: int|
            0 <= k < u.ops@.len() ==> op_is::<LookupRows>(
                x.ops@,
                OpId(#[trigger] u.ops@[k] as nat),
                lookup_part_words(z, x.width(k, n as nat), first_row(*x, n as nat, k)),
            ),
{
    let m = x.parts.len();
    if u.ops.len() != m {
        return false;
    }
    let mut k: usize = 0;
    while k < m
        invariant
            x.wf(),
            m == x.parts@.len(),
            u.ops@.len() == m,
            k <= m,
            forall|i: int|
                0 <= i < k ==> op_is::<LookupRows>(
                    x.ops@,
                    OpId(#[trigger] u.ops@[i] as nat),
                    lookup_part_words(z, x.width(i, n as nat), first_row(*x, n as nat, i)),
                ),
        decreases m - k,
    {
        let (from, rows) = match x.run(k, n) {
            Some(v) => v,
            None => return false,
        };
        let words = [z.places, rows, z.width, from];
        if !check_op_is::<LookupRows>(x.ops, u.ops[k], &words) {
            return false;
        }
        assert(attr_words(words@) =~= lookup_part_words(
            z,
            x.width(k as int, n as nat),
            first_row(*x, n as nat, k as int),
        ));
        k += 1;
    }
    true
}

/// Checks the ops, what the parts read, and their sum. The result is the look-up, and the rows per
/// unit of the axis.
pub fn check_lookup(x: &SplitAxis, u: &PartUseData) -> (r: Result<
    (SplitLookup, u64),
    PartitionRefusal,
>)
    requires
        x.wf(),
        x.extent > 0,
    ensures
        r matches Ok(v) ==> {
            &&& lookup_ops(*x, *u, v.0, v.1 as nat)
            &&& u.out_slices is None
            &&& is_sum(*x, OpId(u.combine as nat), (v.0.places * v.0.width) as nat)
        },
{
    let at = |j: usize| -> (w: u64) { word_of(x.ops, u.op, j) };
    let z = SplitLookup { places: at(0), rows: at(1), width: at(2) };
    let words = [z.places, z.rows, z.width];
    if !check_op_is::<Lookup>(x.ops, u.op, &words) {
        return Err(PartitionRefusal::UnknownSplit);
    }
    assert(attr_words(words@) =~= lookup_words(z));
    let n = z.rows / x.extent;
    match product(x.extent, n) {
        Some(v) if v == z.rows => {},
        _ => return Err(PartitionRefusal::UnevenUnits),
    }
    if !check_lookup_parts(x, u, z, n) {
        return Err(PartitionRefusal::PartOp);
    }
    if u.in_slices.len() != 2 || u.in_slices[0].is_some() {
        return Err(PartitionRefusal::InputShape);
    }
    let (unit, len) = match (product(n, z.width), product(z.places, z.width)) {
        (Some(unit), Some(len)) => (unit, len),
        _ => return Err(PartitionRefusal::TooLarge),
    };
    match &u.in_slices[1] {
        None => return Err(PartitionRefusal::InputShape),
        Some(l) => if !check_slices(x, &l.ops, 1, unit) {
            return Err(PartitionRefusal::InputSlices);
        },
    }
    if u.out_slices.is_some() {
        return Err(PartitionRefusal::ReductionSlices);
    }
    if !check_sum(x, u.combine, len) {
        return Err(PartitionRefusal::ReductionCombine);
    }
    proof {
        reveal(lookup_ops);
    }
    Ok((z, n))
}

// ---------------------------------------------------------------- One number
/// The cuts of the table, taken as one row of all its numbers, where a unit has `n` rows of the
/// table.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; the lemmas of this file unfold it
pub open spec fn table_cuts(x: SplitAxis, z: SplitLookup, n: nat) -> Cuts {
    x.cuts(1, n * z.width as nat)
}

/// What part `k` gives for the index `a`.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; the lemmas of this file unfold it
pub open spec fn part_row(
    x: SplitAxis,
    z: SplitLookup,
    n: nat,
    t: Tensor,
    k: int,
    a: real,
) -> Tensor {
    table_row(
        table_cuts(x, z, n).cut(t, k),
        x.width(k, n),
        z.width as nat,
        a - first_row(x, n, k) as real,
    )
}

/// The sizes of the cuts, counted in rows.
proof fn lemma_table_cuts(x: SplitAxis, z: SplitLookup, n: nat, k: int)
    requires
        x.wf(),
        z.rows == x.extent * n,
        0 <= k < x.parts@.len(),
    ensures
        ({
            let c = table_cuts(x, z, n);
            &&& c.wf() && c.n() == x.parts@.len() && c.b == bounds_of(x.parts@, x.extent as nat)
            &&& c.rows * c.width() == z.rows as nat * z.width as nat
            &&& c.rows * c.part_width(k) == x.width(k, n) * z.width as nat
        }),
{
    let c = table_cuts(x, z, n);
    lemma_axis_rows(x, 1, n, z.width as nat, k);
    lemma_mul_basics(c.width() as int);
    lemma_mul_basics(c.part_width(k) as int);
    assert(c.width() == z.rows as nat * z.width as nat);
}

/// A part has the rows `first_row .. first_row + width` of the table. It ends no later than any
/// later part begins.
proof fn lemma_rows_in_order(x: SplitAxis, n: nat, j: int, k: int)
    requires
        x.wf(),
        0 <= j < k < x.parts@.len(),
    ensures
        first_row(x, n, j) + x.width(j, n) <= first_row(x, n, k),
{
    let b = bounds_of(x.parts@, x.extent as nat);
    lemma_checked_runs(x.parts@, x.extent as nat);
    lemma_run_at(x.parts@, x.extent as nat, j);
    lemma_run_at(x.parts@, x.extent as nat, k);
    lemma_runs_mono(b, x.parts@.len(), (j + 1) as nat, k as nat);
    lemma_scale_mono(lo_of(x.parts@, j), hi_of(x.parts@, j), n);
    lemma_scale_mono(hi_of(x.parts@, j), lo_of(x.parts@, k), n);
}

/// A row before the end of part `m - 1` is in one of the first `m` parts.
proof fn lemma_part_of_row(x: SplitAxis, n: nat, q: nat, m: nat) -> (k: int)
    requires
        x.wf(),
        0 < m <= x.parts@.len(),
        q < first_row(x, n, m - 1) + x.width(m - 1, n),
    ensures
        0 <= k < m,
        first_row(x, n, k) <= q < first_row(x, n, k) + x.width(k, n),
    decreases m,
{
    if first_row(x, n, m - 1) <= q {
        m - 1
    } else {
        lemma_run_at(x.parts@, x.extent as nat, m - 1);
        if m == 1 {
            assert(first_row(x, n, 0) == 0) by {
                lemma_mul_basics(n as int);
            }
            0
        } else {
            lemma_run_at(x.parts@, x.extent as nat, m - 2);
            lemma_scale_mono(lo_of(x.parts@, m - 2), hi_of(x.parts@, m - 2), n);
            assert(first_row(x, n, m - 2) + x.width(m - 2, n) == first_row(x, n, m - 1));
            lemma_part_of_row(x, n, q, (m - 1) as nat)
        }
    }
}

/// **The rows that the parts give for one index add up to the whole's row**: at most one of them is
/// not zeros.
proof fn lemma_number_adds(x: SplitAxis, z: SplitLookup, n: nat, t: Tensor, a: real, j: int)
    requires
        x.wf(),
        z.rows == x.extent * n,
        t.len() == z.rows as nat * z.width as nat,
        is_whole(a, a.floor()),
        0 <= j < z.width,
    ensures
        table_row(t, z.rows as nat, z.width as nat, a)[j] == sum_range(
            |k: int| part_row(x, z, n, t, k, a)[j],
            0,
            x.parts@.len() as int,
        ),
{
    let (f, m, q, v) = (
        |k: int| part_row(x, z, n, t, k, a)[j],
        x.parts@.len(),
        a.floor(),
        z.width as nat,
    );
    assert forall|k: int| 0 <= k < m implies (a - #[trigger] first_row(x, n, k) as real).floor()
        == q - first_row(x, n, k) by {
        assert(a - first_row(x, n, k) as real == (q - first_row(x, n, k)) as real);
    }
    if 0 <= q < z.rows {
        lemma_run_at(x.parts@, x.extent as nat, m - 1);
        lemma_scale_mono(lo_of(x.parts@, m - 1), hi_of(x.parts@, m - 1), n);
        assert(first_row(x, n, m - 1) + x.width(m - 1, n) == z.rows);
        let one = lemma_part_of_row(x, n, q as nat, m);
        assert forall|k: int| 0 <= k < m && k != one implies #[trigger] f(k) == 0real by {
            if k < one {
                lemma_rows_in_order(x, n, k, one);
            } else {
                lemma_rows_in_order(x, n, one, k);
            }
            assert((a - first_row(x, n, k) as real).floor() == q - first_row(x, n, k));
        }
        lemma_sum_range_one(f, 0, m as int, one);
        let (own, r) = (x.width(one, n), (q - first_row(x, n, one)) as nat);
        assert(1 * (x.extent as nat * n) == z.rows && 1 * own == own) by {
            lemma_mul_basics((x.extent as nat * n) as int);
            lemma_mul_basics(own as int);
        }
        lemma_cut_reads(x, 1, n, v, t, one, r);
        assert(whole_row(x, n, one, r) == q) by {
            vstd::arithmetic::div_mod::lemma_small_mod(r, own);
            vstd::arithmetic::div_mod::lemma_basic_div(r as int, own as int);
            lemma_mul_basics((x.extent as nat * n) as int);
        }
        assert((a - first_row(x, n, one) as real).floor() == r);
        assert(f(one) == row(t, v, q as nat)[j]);
    } else {
        assert forall|k: int| 0 <= k < m implies #[trigger] f(k) == 0real by {
            assert((a - first_row(x, n, k) as real).floor() == q - first_row(x, n, k));
            lemma_run_at(x.parts@, x.extent as nat, k);
            lemma_scale_mono(lo_of(x.parts@, k), hi_of(x.parts@, k), n);
            let b = bounds_of(x.parts@, x.extent as nat);
            lemma_checked_runs(x.parts@, x.extent as nat);
            lemma_runs_mono(b, m, (k + 1) as nat, m);
            lemma_scale_mono(hi_of(x.parts@, k), x.extent as nat, n);
        }
        lemma_sum_range_zero(f, 0, m as int);
    }
}

// ---------------------------------------------------------------- The row of the partition table
/// The look-up's inputs fit: indices that are whole numbers, and a table of `rows` rows.
closed spec fn lookup_fits(z: SplitLookup, rows: nat, ins: Seq<Seq<Tensor>>) -> bool {
    &&& ins.len() == 2 && ins[0].len() == 1 && ins[1].len() == 1
    &&& ins[0][0].len() == z.places && ins[1][0].len() == rows * z.width as nat
    &&& forall|p: int| 0 <= p < z.places ==> is_whole(#[trigger] ins[0][0][p], ins[0][0][p].floor())
}

/// Where a part has a value, and what it is.
proof fn lemma_part_value(z: SplitLookup, rows: nat, from: nat, ins: Seq<Seq<Tensor>>)
    ensures
        LookupRows::exact(lookup_part_words(z, rows, from), ins) == if lookup_fits(z, rows, ins) {
            Some(
                by_row(
                    z.places as nat,
                    z.width as nat,
                    |p: nat|
                        table_row(
                            ins[1][0],
                            rows,
                            z.width as nat,
                            ins[0][0][p as int] - from as real,
                        ),
                ),
            )
        } else {
            None
        },
{
    reveal(lookup_rows_exact);
    reveal(single);
}

/// Where the whole has a value, and what it is.
proof fn lemma_whole_value(z: SplitLookup, ins: Seq<Seq<Tensor>>)
    ensures
        Lookup::exact(lookup_words(z), ins) == if lookup_fits(z, z.rows as nat, ins) {
            Some(
                by_row(
                    z.places as nat,
                    z.width as nat,
                    |p: nat|
                        table_row(ins[1][0], z.rows as nat, z.width as nat, ins[0][0][p as int]),
                ),
            )
        } else {
            None
        },
{
    reveal(lookup_exact);
    reveal(single);
}

/// How the inputs are read: the indices whole, the table through its cuts.
proof fn lemma_table_slices<O: At<Slice, S>, S>(
    x: SplitAxis,
    u: PartUseData,
    z: SplitLookup,
    n: nat,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        lookup_ops(x, u, z, n),
    ensures
        ({
            let po = u.den();
            &&& po.in_slices.len() == 2 && po.in_slices[0] is None
            &&& po.in_slices[1] matches Some(ops) && takes_cuts(
                operator_semantics_of::<O>(x.ops@),
                ops,
                table_cuts(x, z, n),
            )
        }),
{
    reveal(lookup_ops);
    let po = u.den();
    assert(po.in_slices[0] == opt_ops(u.in_slices@[0]));
    assert(po.in_slices[1] == opt_ops(u.in_slices@[1]));
    lemma_slices_take::<O, S>(x, u.in_slices@[1]->Some_0.ops@, 1, n * z.width as nat);
}

/// What part `k` computes.
proof fn lemma_part_means<O: At<LookupRows, B>, B>(
    x: SplitAxis,
    u: PartUseData,
    z: SplitLookup,
    n: nat,
    k: int,
    ins: Seq<Seq<Tensor>>,
)
    requires
        ids_distinct::<O>(),
        lookup_ops(x, u, z, n),
        0 <= k < x.parts@.len(),
    ensures
        u.den().parts.len() == x.parts@.len(),
        (operator_semantics_of::<O>(x.ops@).exact)(u.den().parts[k], ins) == LookupRows::exact(
            lookup_part_words(z, x.width(k, n), first_row(x, n, k)),
            ins,
        ),
{
    reveal(lookup_ops);
    assert(u.den().parts[k] == OpId(u.ops@[k] as nat));
    lemma_row_means::<O, LookupRows, B>(
        x.ops@,
        u.den().parts[k],
        lookup_part_words(z, x.width(k, n), first_row(x, n, k)),
        ins,
    );
}

/// Part `k` at inputs that fit the whole: it is defined, and its value is the row that it gives for
/// each index.
proof fn lemma_part_at<O: At<LookupRows, B> + At<Slice, S>, B, S>(
    x: SplitAxis,
    u: PartUseData,
    z: SplitLookup,
    n: nat,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        lookup_ops(x, u, z, n),
        lookup_fits(z, z.rows as nat, cs),
        0 <= k < x.parts@.len(),
    ensures
        part_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, k),
        part_value(operator_semantics_of::<O>(x.ops@), u.den(), cs, k) == by_row(
            z.places as nat,
            z.width as nat,
            |p: nat| part_row(x, z, n, cs[1][0], k, cs[0][0][p as int]),
        ),
{
    let (p, po, c) = (operator_semantics_of::<O>(x.ops@), u.den(), table_cuts(x, z, n));
    assert(z.rows == x.extent * n) by {
        reveal(lookup_ops);
    }
    lemma_table_slices::<O, S>(x, u, z, n);
    lemma_table_cuts(x, z, n, k);
    lemma_part_reads(p, po, cs, k, 1, c);
    lemma_cut_row(c, cs[1][0], k, 0);
    assert(slices_defined(p, po, cs, k)) by {
        reveal(slices_defined);
        assert forall|i: int, j: int|
            #![trigger po.in_slices[i], cs[i][j]]
            0 <= i < cs.len() && po.in_slices[i] is Some && 0 <= j < cs[i].len() implies ((p.exact)(
            po.in_slices[i]->Some_0[k],
            seq![seq![cs[i][j]]],
        )) is Some by {
            assert(i == 1 && j == 0);
        }
    }
    let got = part_inputs(p, po, cs, k);
    assert(got[0] == cs[0]);
    assert(got =~= seq![cs[0], seq![c.cut(cs[1][0], k)]]);
    let (rows, from) = (x.width(k, n), first_row(x, n, k));
    lemma_part_means::<O, B>(x, u, z, n, k, got);
    lemma_part_value(z, rows, from, got);
    let f = |q: nat| table_row(got[1][0], rows, z.width as nat, got[0][0][q as int] - from as real);
    let g = |q: nat| part_row(x, z, n, cs[1][0], k, cs[0][0][q as int]);
    assert(f =~= g);
}

/// The split at one input: the parts' values add up to the whole's.
proof fn lemma_lookup_sums_at<O: At<Lookup, L> + At<LookupRows, B> + At<Slice, S>, L, B, S>(
    x: SplitAxis,
    u: PartUseData,
    z: SplitLookup,
    n: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        lookup_ops(x, u, z, n),
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
    ensures
        sums_at(
            operator_semantics_of::<O>(x.ops@),
            OpId(u.op as nat),
            u.den(),
            (z.places * z.width) as nat,
            cs,
        ),
{
    let (p, po, op, len, v) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        (z.places * z.width) as nat,
        z.width as nat,
    );
    assert(z.rows == x.extent * n && u.ops@.len() == x.parts@.len() && op_is::<Lookup>(
        x.ops@,
        op,
        lookup_words(z),
    )) by {
        reveal(lookup_ops);
    }
    lemma_row_means::<O, Lookup, L>(x.ops@, op, lookup_words(z), cs);
    lemma_whole_value(z, cs);
    let (ids, t, m) = (cs[0][0], cs[1][0], x.parts@.len() as int);
    let whole = |q: nat| table_row(t, z.rows as nat, v, ids[q as int]);
    let y = by_row(z.places as nat, v, whole);
    lemma_by_row_len(z.places as nat, v, whole);
    assert forall|k: int| 0 <= k < m implies #[trigger] part_defined(p, po, cs, k) && part_value(
        p,
        po,
        cs,
        k,
    ).len() == len by {
        lemma_part_at::<O, B, S>(x, u, z, n, cs, k);
        lemma_by_row_len(z.places as nat, v, |q: nat| part_row(x, z, n, t, k, ids[q as int]));
    }
    assert forall|i: int| 0 <= i < len implies #[trigger] y[i] == sum_range(
        |k: int| part_value(p, po, cs, k)[i],
        0,
        m,
    ) by {
        lemma_index_digits(i as nat, z.places as nat, v);
        let (q, j) = ((i / v as int) as nat, (i % v as int) as nat);
        lemma_by_row_at(z.places as nat, v, whole, q, j);
        lemma_number_adds(x, z, n, t, ids[q as int], j as int);
        let f = |k: int| part_row(x, z, n, t, k, ids[q as int])[j as int];
        let g = |k: int| part_value(p, po, cs, k)[i];
        assert forall|k: int| 0 <= k < m implies #[trigger] f(k) == g(k) by {
            lemma_part_at::<O, B, S>(x, u, z, n, cs, k);
            lemma_by_row_at(
                z.places as nat,
                v,
                |r: nat| part_row(x, z, n, t, k, ids[r as int]),
                q,
                j,
            );
        }
        coral_math::sum::lemma_sum_range_ext(f, g, 0, m);
    }
    reveal(sums_at);
}

/// Where part 0 is defined, the look-up is.
proof fn lemma_lookup_whole<O: At<Lookup, L> + At<LookupRows, B> + At<Slice, S>, L, B, S>(
    x: SplitAxis,
    u: PartUseData,
    z: SplitLookup,
    n: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        lookup_ops(x, u, z, n),
        part_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, 0),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
{
    let (p, po, c, op) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        table_cuts(x, z, n),
        OpId(u.op as nat),
    );
    let q = part_inputs(p, po, cs, 0);
    assert(z.rows == x.extent * n && op_is::<Lookup>(x.ops@, op, lookup_words(z))) by {
        reveal(lookup_ops);
    }
    lemma_table_slices::<O, S>(x, u, z, n);
    lemma_table_cuts(x, z, n, 0);
    lemma_part_means::<O, B>(x, u, z, n, 0, q);
    lemma_part_value(z, x.width(0, n), first_row(x, n, 0), q);
    assert(lookup_fits(z, z.rows as nat, cs)) by {
        assert(q.len() == cs.len() && q[1].len() == cs[1].len());
        assert(q[0] == cs[0]);
        lemma_part_reads(p, po, cs, 0, 1, c);
        reveal(slices_defined);
        assert((p.exact)(po.in_slices[1]->Some_0[0], seq![seq![cs[1][0]]]) is Some);
    }
    lemma_row_means::<O, Lookup, L>(x.ops@, op, lookup_words(z), cs);
    lemma_whole_value(z, cs);
}

/// **The split of a look-up by the rows of its table is exact**: core's statement for this
/// partition, whose combine is a sum.
pub proof fn lemma_lookup_split<
    O: At<Lookup, L> + At<LookupRows, B> + At<Slice, S> + At<Add, D>,
    L,
    B,
    S,
    D,
>(x: SplitAxis, u: PartUseData, z: SplitLookup, n: nat)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        lookup_ops(x, u, z, n),
        u.out_slices is None,
        is_sum(x, OpId(u.combine as nat), (z.places * z.width) as nat),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let (p, po, op, len) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        (z.places * z.width) as nat,
    );
    let c = table_cuts(x, z, n);
    assert(z.rows == x.extent * n && u.ops@.len() == x.parts@.len()) by {
        reveal(lookup_ops);
    }
    lemma_table_cuts(x, z, n, 0);
    lemma_sum_adds::<O, D>(x, po.combine, len);
    assert(parts_add_to(p, op, po, len)) by {
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies sums_at(
            p,
            op,
            po,
            len,
            cs,
        ) by {
            lemma_lookup_sums_at::<O, L, B, S>(x, u, z, n, cs);
        }
        reveal(parts_add_to);
    }
    lemma_reduction_exact(p, op, po, len);
    assert(part_implies_whole(p, op, po)) by {
        assert forall|cs: Seq<Seq<Tensor>>|
            #![trigger (p.exact)(op, cs)]
            part_defined(p, po, cs, 0) implies (p.exact)(op, cs) is Some by {
            lemma_lookup_whole::<O, L, B, S>(x, u, z, n, cs);
        }
        reveal(part_implies_whole);
    }
    lemma_row_defined(p, op, po);
    let ins = seq![c, c];
    assert(slices_ok(p, po, ins, c, c.b)) by {
        lemma_table_slices::<O, S>(x, u, z, n);
        assert forall|i: int|
            #![trigger ins[i]]
            0 <= i < ins.len() && po.in_slices[i] is Some implies ins[i].b == c.b && takes_cuts(
            p,
            po.in_slices[i]->Some_0,
            ins[i],
        ) by {
            assert(i == 1);
        }
        reveal(slices_ok);
    }
    lemma_checked_runs(x.parts@, x.extent as nat);
    lemma_row_zero(p, po, u.axis.den(), ins, c, parts_den(u.parts@));
}

} // verus!
