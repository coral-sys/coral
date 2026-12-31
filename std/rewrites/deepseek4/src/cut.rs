//! **An operator that makes its result row by row and reads several tensors whole.** Row `r` of its
//! result comes from row `r` of some inputs, which are one tensor each, and from other inputs that
//! every row reads whole, however many tensors they have ([`Reads`]). Its first word counts the
//! rows. A part has a run of the rows. It reads its own run of the first kind of input, and all of
//! the second.
//!
//! `by_rows` of `coral-rewrite-dense` proves the same for operators whose inputs are one tensor
//! each. Attention needs this module because it reads a tensor for each step.
use coral_rewrite_dense::partition::law::PartitionRefusal;
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::cuts::*;
use coral_rewrite_dense::partition::small_ops::*;
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::runs::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{Concat, Slice};
use coral_graph_ir::data::{AxisData, PartUseData};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{opt_ops, OpListData};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, At};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_is_associative, lemma_mul_is_distributive_sub_other_way, lemma_mul_strictly_positive,
};
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

// ---------------------------------------------------------------- What such an operator says
/// What the rows of a result read of one input.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reads {
    /// Row `r` reads row `r` of the input's one tensor. A row has this many numbers.
    Rows(u64),
    /// Every row reads all of the input's tensors.
    Whole,
}

impl Reads {
    /// The input's tensors fit a result of `rows` rows.
    // verus-lint: allow(no-new-open-spec): what an operator that works row by row reads; its statement and the operator's lemma unfold it
    pub open spec fn fits(self, rows: nat, m: Seq<Tensor>) -> bool {
        match self {
            Reads::Rows(v) => m.len() == 1 && m[0].len() == rows * v as nat,
            Reads::Whole => true,
        }
    }

    /// What the `n` rows from `lo` on read of the input's tensors.
    // verus-lint: allow(no-new-open-spec): what an operator that works row by row reads; its statement and the operator's lemma unfold it
    pub open spec fn run(self, m: Seq<Tensor>, lo: nat, n: nat) -> Seq<Tensor> {
        match self {
            Reads::Rows(v) => seq![
                m[0].subrange((lo * v as nat) as int, ((lo + n) * v as nat) as int),
            ],
            Reads::Whole => m,
        }
    }
}

/// The inputs fit a result of `rows` rows.
#[verifier::opaque]
pub open spec fn fit(reads: Seq<Reads>, rows: nat, ins: Seq<Seq<Tensor>>) -> bool {
    ins.len() == reads.len() && forall|i: int|
        0 <= i < reads.len() ==> (#[trigger] reads[i]).fits(rows, ins[i])
}

/// What the `n` rows from `lo` on read of each input.
// verus-lint: allow(no-new-open-spec): what an operator that works row by row reads; its statement and the operator's lemma unfold it
pub open spec fn runs_of(reads: Seq<Reads>, ins: Seq<Seq<Tensor>>, lo: nat, n: nat) -> Seq<
    Seq<Tensor>,
> {
    Seq::new(ins.len(), |i: int| reads[i].run(ins[i], lo, n))
}

/// The words of an operator of `rows` rows, whose other words are `more`.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; the law's lemma unfolds it
pub open spec fn with_rows(rows: nat, more: Seq<u64>) -> Seq<nat> {
    seq![rows] + attr_words(more)
}

/// An operator of this kind. `more` are its words after the first.
pub trait Shared: OpSpec {
    /// The words with which the operator is of this kind.
    spec fn takes(more: Seq<u64>) -> bool;

    /// What a row reads of each input.
    spec fn reads(more: Seq<u64>) -> Seq<Reads>;

    /// The numbers of a row of the result.
    spec fn out(more: Seq<u64>) -> nat;

    /// Where it has a value, its inputs have these lengths and its result has its rows.
    proof fn lemma_fits(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>)
        requires
            Self::takes(more),
            Self::exact(with_rows(rows, more), ins) is Some,
        ensures
            fit(Self::reads(more), rows, ins),
            Self::exact(with_rows(rows, more), ins)->Some_0.len() == rows * Self::out(more),
    ;

    /// **A run of the operator's rows is the operator of that many rows, applied to what that run
    /// reads.**
    proof fn lemma_run(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>, lo: nat, n: nat)
        requires
            Self::takes(more),
            fit(Self::reads(more), rows, ins),
            n >= 1,
            lo + n <= rows,
        ensures
            ({
                let (whole, part) = (
                    Self::exact(with_rows(rows, more), ins),
                    Self::exact(with_rows(n, more), runs_of(Self::reads(more), ins, lo, n)),
                );
                &&& whole is Some <==> part is Some
                &&& whole matches Some(y) ==> part == Some(
                    y.subrange((lo * Self::out(more)) as int, ((lo + n) * Self::out(more)) as int),
                )
            }),
    ;

    /// `reads` and `out` for the words `more`. `None` for words with which the operator is not of
    /// this kind.
    fn sizes(more: &[u64]) -> (r: Option<(Vec<Reads>, u64)>)
        ensures
            r matches Some(z) ==> Self::takes(more@) && z.0@ == Self::reads(more@) && z.1
                == Self::out(more@),
    ;
}

// ---------------------------------------------------------------- The check
/// What the parts read of an input: each its own run, with `unit` rows for a unit of the axis, or
/// all of it.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; the law's lemma unfolds it
pub open spec fn read_as(x: SplitAxis, l: Option<OpListData>, read: Reads, unit: nat) -> bool {
    match read {
        Reads::Rows(v) => l matches Some(s) && slices_are(x, s.ops@, 1, unit * v as nat),
        Reads::Whole => l is None,
    }
}

/// The split's operators: the whole is an `F`, and every part one with its share of the rows.
#[verifier::opaque]
pub open spec fn shared_ops<F: Shared>(
    x: SplitAxis,
    u: PartUseData,
    more: Seq<u64>,
    unit: nat,
) -> bool {
    &&& F::takes(more)
    &&& op_is::<F>(x.ops@, OpId(u.op as nat), with_rows(x.extent as nat * unit, more))
    &&& u.ops@.len() == x.parts@.len()
    &&& forall|k: int|
        0 <= k < u.ops@.len() ==> op_is::<F>(
            x.ops@,
            OpId(#[trigger] u.ops@[k] as nat),
            with_rows(x.width(k, unit), more),
        )
    &&& u.in_slices@.len() == F::reads(more).len()
    &&& forall|i: int|
        0 <= i < u.in_slices@.len() ==> read_as(
            x,
            #[trigger] u.in_slices@[i],
            F::reads(more)[i],
            unit,
        )
}

/// Operator `o` is an `F` of `rows` rows, with the words `more` after the first.
fn is_shared<F: Shared>(x: &SplitAxis, o: u64, rows: u64, more: &[u64]) -> (r: bool)
    ensures
        r ==> op_is::<F>(x.ops@, OpId(o as nat), with_rows(rows as nat, more@)),
{
    if !check_op_family::<F>(x.ops, o) {
        return false;
    }
    let words = x.ops[o as usize].attributes.as_slice();
    if words.is_empty() || words[0] != rows || !same_words(
        slice_subrange(words, 1, words.len()),
        more,
    ) {
        return false;
    }
    assert(attr_words(words@) =~= with_rows(rows as nat, more@)) by {
        assert forall|i: int| 1 <= i < words@.len() implies words@[i] == more@[i - 1] by {
            assert(words@.subrange(1, words@.len() as int)[i - 1] == words@[i]);
        }
    }
    true
}

/// Every part is an `F` with its share of the rows.
fn check_parts<F: Shared>(x: &SplitAxis, u: &PartUseData, more: &[u64], unit: u64) -> (r: Result<
    (),
    PartitionRefusal,
>)
    requires
        x.wf(),
    ensures
        r is Ok ==> u.ops@.len() == x.parts@.len() && forall|k: int|
            0 <= k < u.ops@.len() ==> op_is::<F>(
                x.ops@,
                OpId(#[trigger] u.ops@[k] as nat),
                with_rows(x.width(k, unit as nat), more@),
            ),
{
    if u.ops.len() != x.parts.len() {
        return Err(PartitionRefusal::PartOp);
    }
    let mut k: usize = 0;
    while k < x.parts.len()
        invariant
            x.wf(),
            k <= x.parts@.len(),
            u.ops@.len() == x.parts@.len(),
            forall|i: int|
                0 <= i < k ==> op_is::<F>(
                    x.ops@,
                    OpId(#[trigger] u.ops@[i] as nat),
                    with_rows(x.width(i, unit as nat), more@),
                ),
        decreases x.parts@.len() - k,
    {
        match x.run(k, unit) {
            None => return Err(PartitionRefusal::TooLarge),
            Some((_, rows)) => if !is_shared::<F>(x, u.ops[k], rows, more) {
                return Err(PartitionRefusal::PartOp);
            },
        }
        k += 1;
    }
    Ok(())
}

/// The parts read each input as the operator says.
fn check_reads(x: &SplitAxis, u: &PartUseData, reads: &[Reads], unit: u64) -> (r: Result<
    (),
    PartitionRefusal,
>)
    requires
        x.wf(),
    ensures
        r is Ok ==> u.in_slices@.len() == reads@.len() && forall|i: int|
            0 <= i < u.in_slices@.len() ==> read_as(
                *x,
                #[trigger] u.in_slices@[i],
                reads@[i],
                unit as nat,
            ),
{
    if u.in_slices.len() != reads.len() {
        return Err(PartitionRefusal::InputShape);
    }
    let mut i: usize = 0;
    while i < reads.len()
        invariant
            x.wf(),
            i <= reads@.len(),
            u.in_slices@.len() == reads@.len(),
            forall|j: int|
                0 <= j < i ==> read_as(*x, #[trigger] u.in_slices@[j], reads@[j], unit as nat),
        decreases reads@.len() - i,
    {
        match (reads[i], &u.in_slices[i]) {
            (Reads::Rows(v), Some(l)) => match product(unit, v) {
                None => return Err(PartitionRefusal::TooLarge),
                Some(w) => if !check_slices(x, &l.ops, 1, w) {
                    return Err(PartitionRefusal::InputSlices);
                },
            },
            (Reads::Whole, None) => {},
            _ => return Err(PartitionRefusal::InputShape),
        }
        i += 1;
    }
    Ok(())
}

/// The partition is the split of an `F`. The result is the operator's words after the first, the
/// rows in a unit of the axis, and the numbers in a unit.
pub fn check_shared<F: Shared>(x: &SplitAxis, u: &PartUseData) -> (r: Result<
    (Ghost<Seq<u64>>, u64, u64),
    PartitionRefusal,
>)
    requires
        x.wf(),
        x.extent > 0,
    ensures
        r matches Ok((more, unit, w)) ==> unit > 0 && w == unit * F::out(more@) && shared_ops::<F>(
            *x,
            *u,
            more@,
            unit as nat,
        ) && outputs_ok(*x, *u, 1, w as nat),
{
    if !matches!(u.axis, AxisData::Output) || !check_op_family::<F>(x.ops, u.op) {
        return Err(PartitionRefusal::UnknownSplit);
    }
    let words = x.ops[u.op as usize].attributes.as_slice();
    if words.is_empty() {
        return Err(PartitionRefusal::UnknownSplit);
    }
    let (rows, more) = (words[0], slice_subrange(words, 1, words.len()));
    let (reads, out) = match F::sizes(more) {
        Some(z) => z,
        None => return Err(PartitionRefusal::UnknownSplit),
    };
    let unit = rows / x.extent;
    if unit == 0 || product(x.extent, unit) != Some(rows) {
        return Err(PartitionRefusal::UnevenUnits);
    }
    check_parts::<F>(x, u, more, unit)?;
    check_reads(x, u, reads.as_slice(), unit)?;
    let w = match product(unit, out) {
        Some(w) => w,
        None => return Err(PartitionRefusal::TooLarge),
    };
    match &u.out_slices {
        None => return Err(PartitionRefusal::OutputSlices),
        Some(l) => if !check_slices(x, &l.ops, 1, w) {
            return Err(PartitionRefusal::OutputSlices);
        },
    }
    if !check_join(x, u.combine, 1, w) {
        return Err(PartitionRefusal::OutputCombine);
    }
    proof {
        assert(attr_words(words@) =~= with_rows(rows as nat, more@));
        reveal(shared_ops);
        reveal(outputs_ok);
    }
    Ok((Ghost(more@), unit, w))
}

// ---------------------------------------------------------------- The proof
/// The rows of part `k`: where they begin, and how many.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; the law's lemma unfolds it
pub open spec fn rows_of(x: SplitAxis, unit: nat, k: int) -> (nat, nat) {
    (lo_of(x.parts@, k) * unit, x.width(k, unit))
}

/// Part `k` has one row or more, and its rows are among the whole's. Its cut of a value of `v`
/// numbers a row begins and ends with these rows.
proof fn lemma_rows_of(x: SplitAxis, unit: nat, v: nat, k: int)
    requires
        x.wf(),
        unit > 0,
        0 <= k < x.parts@.len(),
    ensures
        ({
            let ((lo, n), c) = (rows_of(x, unit, k), x.cuts(1, unit * v));
            &&& n >= 1 && lo + n <= x.extent * unit
            &&& c.wf() && c.rows == 1 && c.n() == x.parts@.len() && c.width() == (x.extent * unit)
                * v
            &&& c.b[k] * c.w == lo * v && c.b[k + 1] * c.w == (lo + n) * v
        }),
{
    let (one, c, lo, hi) = (
        x.cuts(1, unit),
        x.cuts(1, unit * v),
        lo_of(x.parts@, k),
        hi_of(x.parts@, k),
    );
    lemma_run_at(x.parts@, x.extent as nat, k);
    lemma_axis_cuts(x, 1, unit);
    lemma_axis_cuts(x, 1, unit * v);
    lemma_cut_bounds(one, k);
    lemma_mul_is_distributive_sub_other_way(unit as int, hi as int, lo as int);
    lemma_mul_strictly_positive(hi - lo, unit as int);
    lemma_mul_is_associative(lo as int, unit as int, v as int);
    lemma_mul_is_associative(hi as int, unit as int, v as int);
    lemma_mul_is_associative(x.extent as int, unit as int, v as int);
    assert(one.b[k] == lo && one.b[k + 1] == hi && c.b == one.b);
}

/// What part `k` reads is its run of what the whole reads, and its slices have values there.
proof fn lemma_part_in<O: At<Slice, S>, F: Shared, S>(
    x: SplitAxis,
    u: PartUseData,
    more: Seq<u64>,
    unit: nat,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        unit > 0,
        shared_ops::<F>(x, u, more, unit),
        fit(F::reads(more), x.extent as nat * unit, cs),
        0 <= k < x.parts@.len(),
    ensures
        slices_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, k),
        part_inputs(operator_semantics_of::<O>(x.ops@), u.den(), cs, k) == runs_of(
            F::reads(more),
            cs,
            rows_of(x, unit, k).0,
            rows_of(x, unit, k).1,
        ),
{
    reveal(fit);
    let (p, po, reads, (lo, n)) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        F::reads(more),
        rows_of(x, unit, k),
    );
    let q = part_inputs(p, po, cs, k);
    reveal(shared_ops);
    assert forall|i: int| 0 <= i < cs.len() implies #[trigger] q[i] == reads[i].run(cs[i], lo, n)
        && (po.in_slices[i] matches Some(l) ==> cs[i].len() == 1 && (p.exact)(
        l[k],
        seq![seq![cs[i][0]]],
    ) is Some) by {
        assert(po.in_slices[i] == opt_ops(u.in_slices@[i]));
        assert(read_as(x, u.in_slices@[i], reads[i], unit));
        assert(reads[i].fits(x.extent as nat * unit, cs[i]));
        match reads[i] {
            Reads::Whole => {},
            Reads::Rows(v) => {
                let c = x.cuts(1, unit * v as nat);
                lemma_rows_of(x, unit, v as nat, k);
                lemma_slices_take::<O, S>(x, u.in_slices@[i]->Some_0.ops@, 1, unit * v as nat);
                coral_math::index::lemma_factor_one(c.rows as int, c.width() as int);
                assert(c.rows * c.width() == c.width());
                lemma_part_reads(p, po, cs, k, i, c);
                lemma_one_row_cut(c, cs[i][0], k);
            },
        }
    }
    assert(q =~= runs_of(reads, cs, lo, n));
    assert forall|i: int, j: int|
        #![trigger po.in_slices[i], cs[i][j]]
        0 <= i < cs.len() && po.in_slices[i] is Some && 0 <= j < cs[i].len() implies (p.exact)(
        po.in_slices[i]->Some_0[k],
        seq![seq![cs[i][j]]],
    ) is Some by {
        assert(q[i] == reads[i].run(cs[i], lo, n));
        assert(j == 0);
    }
}

/// Where the whole has a value, each part has that value's cut.
proof fn lemma_shared_at<O: At<F, I> + At<Slice, S>, F: Shared, I, S>(
    x: SplitAxis,
    u: PartUseData,
    more: Seq<u64>,
    unit: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        unit > 0,
        shared_ops::<F>(x, u, more, unit),
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
    ensures
        cuts_at(
            operator_semantics_of::<O>(x.ops@),
            OpId(u.op as nat),
            u.den(),
            x.cuts(1, unit * F::out(more)),
            cs,
        ),
{
    let (p, po, rows, out) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        x.extent as nat * unit,
        F::out(more),
    );
    let c = x.cuts(1, unit * out);
    assert(op_is::<F>(x.ops@, OpId(u.op as nat), with_rows(rows, more)) && F::takes(more)
        && po.parts.len() == x.parts@.len()) by {
        reveal(shared_ops);
    }
    lemma_row_means::<O, F, I>(x.ops@, OpId(u.op as nat), with_rows(rows, more), cs);
    F::lemma_fits(rows, more, cs);
    let y = F::exact(with_rows(rows, more), cs)->Some_0;
    lemma_rows_of(x, unit, out, 0);
    coral_math::index::lemma_factor_one(c.rows as int, c.width() as int);
    assert(c.rows * c.width() == c.width());
    assert forall|k: int| 0 <= k < po.parts.len() implies #[trigger] part_defined(p, po, cs, k)
        && part_value(p, po, cs, k) == c.cut(y, k) by {
        let (lo, n) = rows_of(x, unit, k);
        lemma_rows_of(x, unit, out, k);
        lemma_part_in::<O, F, S>(x, u, more, unit, cs, k);
        assert(po.parts[k] == OpId(u.ops@[k] as nat) && op_is::<F>(
            x.ops@,
            OpId(u.ops@[k] as nat),
            with_rows(n, more),
        )) by {
            reveal(shared_ops);
        }
        lemma_row_means::<O, F, I>(
            x.ops@,
            po.parts[k],
            with_rows(n, more),
            part_inputs(p, po, cs, k),
        );
        F::lemma_run(rows, more, cs, lo, n);
        lemma_one_row_cut(c, y, k);
    }
    lemma_cuts_at(p, OpId(u.op as nat), po, c, cs, y);
}

/// Where the first part has a value, the whole has one.
proof fn lemma_shared_defined<O: At<F, I> + At<Slice, S>, F: Shared, I, S>(
    x: SplitAxis,
    u: PartUseData,
    more: Seq<u64>,
    unit: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        unit > 0,
        shared_ops::<F>(x, u, more, unit),
        part_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, 0),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
{
    reveal(fit);
    let (p, po, rows, reads) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        x.extent as nat * unit,
        F::reads(more),
    );
    let (q, (lo, n)) = (part_inputs(p, po, cs, 0), rows_of(x, unit, 0));
    assert(op_is::<F>(x.ops@, OpId(u.op as nat), with_rows(rows, more)) && F::takes(more)
        && po.parts[0] == OpId(u.ops@[0] as nat) && op_is::<F>(
        x.ops@,
        OpId(u.ops@[0] as nat),
        with_rows(n, more),
    ) && u.in_slices@.len() == reads.len()) by {
        reveal(shared_ops);
        assert(x.width(0, unit) == n);
        assert(u.ops@[0] == u.ops@[0]);
    }
    lemma_row_means::<O, F, I>(x.ops@, po.parts[0], with_rows(n, more), q);
    F::lemma_fits(n, more, q);
    assert(fit(reads, rows, cs)) by {
        assert forall|i: int| 0 <= i < reads.len() implies (#[trigger] reads[i]).fits(
            rows,
            cs[i],
        ) by {
            assert(reads[i].fits(n, q[i]));
            assert(po.in_slices[i] == opt_ops(u.in_slices@[i]));
            assert(read_as(x, u.in_slices@[i], reads[i], unit)) by {
                reveal(shared_ops);
            }
            if let Reads::Rows(v) = reads[i] {
                let c = x.cuts(1, unit * v as nat);
                lemma_rows_of(x, unit, v as nat, 0);
                lemma_slices_take::<O, S>(x, u.in_slices@[i]->Some_0.ops@, 1, unit * v as nat);
                assert(q[i].len() == cs[i].len());
                assert((p.exact)(po.in_slices[i]->Some_0[0], seq![seq![cs[i][0]]]) is Some);
                coral_math::index::lemma_factor_one(c.rows as int, c.width() as int);
                assert(c.rows * c.width() == c.width());
                lemma_part_reads(p, po, cs, 0, i, c);
            }
        }
    }
    lemma_part_in::<O, F, S>(x, u, more, unit, cs, 0);
    lemma_rows_of(x, unit, 0, 0);
    F::lemma_run(rows, more, cs, lo, n);
    lemma_row_means::<O, F, I>(x.ops@, OpId(u.op as nat), with_rows(rows, more), cs);
}

/// **The split of such an operator by its rows is exact**: core's statement for the partition.
pub proof fn lemma_shared_split<O: At<F, I> + At<Slice, S> + At<Concat, C>, F: Shared, I, S, C>(
    x: SplitAxis,
    u: PartUseData,
    more: Seq<u64>,
    unit: nat,
    w: nat,
)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        unit > 0,
        w == unit * F::out(more),
        shared_ops::<F>(x, u, more, unit),
        outputs_ok(x, u, 1, w),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let (p, po, op, c, reads) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        x.cuts(1, w),
        F::reads(more),
    );
    assert(parts_are_cuts_of(p, op, po, c)) by {
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies cuts_at(
            p,
            op,
            po,
            c,
            cs,
        ) by {
            lemma_shared_at::<O, F, I, S>(x, u, more, unit, cs);
        }
        reveal(parts_are_cuts_of);
    }
    assert(part_implies_whole(p, op, po)) by {
        assert forall|cs: Seq<Seq<Tensor>>|
            #![trigger (p.exact)(op, cs)]
            part_defined(p, po, cs, 0) implies (p.exact)(op, cs) is Some by {
            lemma_shared_defined::<O, F, I, S>(x, u, more, unit, cs);
        }
        reveal(part_implies_whole);
    }
    let ins = Seq::new(
        reads.len(),
        |i: int|
            match reads[i] {
                Reads::Rows(v) => x.cuts(1, unit * v as nat),
                Reads::Whole => c,
            },
    );
    assert(u.ops@.len() == x.parts@.len() && u.in_slices@.len() == reads.len()) by {
        reveal(shared_ops);
    }
    assert(slices_ok(p, po, ins, c, c.b)) by {
        reveal(outputs_ok);
        lemma_slices_take::<O, S>(x, u.out_slices->Some_0.ops@, 1, w);
        assert forall|i: int|
            #![trigger ins[i]]
            0 <= i < ins.len() && po.in_slices[i] is Some implies ins[i].b == c.b && takes_cuts(
            p,
            po.in_slices[i]->Some_0,
            ins[i],
        ) by {
            assert(po.in_slices[i] == opt_ops(u.in_slices@[i]));
            assert(read_as(x, u.in_slices@[i], reads[i], unit)) by {
                reveal(shared_ops);
            }
            if let Reads::Rows(v) = reads[i] {
                lemma_slices_take::<O, S>(x, u.in_slices@[i]->Some_0.ops@, 1, unit * v as nat);
            }
        }
        reveal(slices_ok);
    }
    lemma_output_closes::<O, S, C>(x, u, 1, w, ins);
}

} // verus!
