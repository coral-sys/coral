//! **The split law for the experts plus one more product.** `coral/rounded-experts-and-product` is
//! a sum of two halves, and each half has a split law of its own: whole experts, some on each GPU
//! ([`crate::experts_law`]), and a product cut along the numbers that it sums over
//! (`check_column_sum` in `coral-rewrite-dense`). Each part computes its share of both halves and
//! adds them, so the parts' results are added only once.
//!
//! The law does not prove either half again. Its check copies the op table, appends the ops of the
//! halves, writes the two halves of the row as two rows of their own over that table, and asks the
//! law of each half. The proof uses only what those laws answer: the whole is A + B, part `k` is
//! A_k + B_k, and the sum of the parts is the same numbers in another order.
use crate::experts_law::{PartitionRoundedExperts, RoundedRefusal};
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::cuts::lemma_only_row;
use coral_rewrite_dense::partition::law::{check_column_sum, PartitionRefusal};
use coral_rewrite_dense::partition::small_ops::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::row;
#[cfg(verus_keep_ghost)]
use coral_math::linalg::xmv;
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_add, lemma_sum_range_one, sum_range};
use coral_op_dense::copy::{Concat, Slice};
#[cfg(verus_keep_ghost)]
use coral_op_dense::linear::{add_exact, added, matmul_exact};
use coral_op_dense::linear::{Add, Matmul};
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{by_row, lemma_by_row_at, lemma_by_row_len, single};
use coral_op_quant::humming::card_scales::Fp4Scales;
use coral_op_quant::experts::RoundedExperts;
use coral_op_quant::experts_and_product::ExpertsAndProduct;
#[cfg(verus_keep_ghost)]
use coral_op_quant::experts_and_product::{experts_and_product, row_product};
use coral_op_quant::humming::tiled::Fp4Tiles;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{opt_ops, parts_den};
use coral_graph_ir::data::{
    AxisData, IntervalsData, LawUseData, NodeData, OpListData, PartUseData, RegisteredSpec,
};
use coral_graph_ir::plugin::law::LawSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, OpSpec};
use coral_graph_ir::plugin::op::{At, Holds, PlaceIn};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::slice_len;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use core::marker::PhantomData;
use vstd::prelude::*;

verus! {

/// Why a partition is not a split this law proves.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BothRefusal {
    /// Something that the split of both halves together needs is missing.
    Partition(PartitionRefusal),
    /// The half with the experts is not a proved split.
    Experts(RoundedRefusal),
    /// The half with the product is not a proved split.
    Product(PartitionRefusal),
}

impl BothRefusal {
    /// The phrase a refusal reports.
    pub fn cause(self) -> &'static str {
        match self {
            BothRefusal::Partition(
                PartitionRefusal::ReductionSlices,
            ) => "partition-experts-and-product: the split gives slices of its result",
            BothRefusal::Partition(
                PartitionRefusal::ReductionCombine,
            ) => "partition-experts-and-product: the parts are not added up",
            BothRefusal::Partition(
                PartitionRefusal::PartOp,
            ) => "partition-experts-and-product: a part is another operator, or gives a row of another width or format",
            BothRefusal::Partition(e) => e.cause(),
            BothRefusal::Experts(e) => e.cause(),
            BothRefusal::Product(
                PartitionRefusal::InputSlices,
            ) => "partition-experts-and-product: a part does not read its own columns of the product",
            BothRefusal::Product(
                PartitionRefusal::PartOp,
            ) => "partition-experts-and-product: a part's product has not the width of its run",
            BothRefusal::Product(e) => e.cause(),
        }
    }
}

// ---------------------------------------------------------------- The two halves as rows of their
// own
/// The words of the product's op (`coral/matmul`), from the words `w` of the whole operator.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn product_words(w: Seq<nat>) -> Seq<nat> {
    seq![1, w[2], w[14], w[11]]
}

/// In the table `t`, op `o` is the experts' half of the operator with the words `w`, and op `p` is
/// the product's half.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn halves_of(t: Seq<RegisteredSpec>, w: Seq<nat>, o: u64, p: u64) -> bool {
    &&& w.len() == 15
    &&& op_is::<RoundedExperts>(t, OpId(o as nat), w.subrange(0, 14))
    &&& op_is::<Matmul>(t, OpId(p as nat), product_words(w))
}

/// The table `t` begins with the ops of `ops`, by id and words.
#[verifier::opaque]
pub open spec fn begins_with(t: Seq<RegisteredSpec>, ops: Seq<RegisteredSpec>) -> bool {
    ops.len() <= t.len() && forall|i: int|
        0 <= i < ops.len() ==> (#[trigger] t[i]).id@ == ops[i].id@ && t[i].attributes@
            == ops[i].attributes@
}

/// `a` has `n` inputs, and it reads input `i` as `u` reads input `i + at`.
#[verifier::opaque]
pub open spec fn reads_from(u: PartUseData, a: PartUseData, at: int, n: int) -> bool {
    a.in_slices@.len() == n && forall|i: int|
        0 <= i < n ==> opt_ops(#[trigger] a.in_slices@[i]) == opt_ops(u.in_slices@[i + at])
}

/// The list has one op for each of `n` parts, each of them an op of a table of `rows` ops.
#[verifier::opaque]
pub open spec fn listed(rows: int, n: int, list: Seq<u64>) -> bool {
    list.len() == n && forall|k: int| 0 <= k < n ==> #[trigger] list[k] < rows
}

/// Each sliced input has one op of the table for each part.
#[verifier::opaque]
pub open spec fn slices_listed(ops: Seq<RegisteredSpec>, u: PartUseData) -> bool {
    forall|i: int|
        0 <= i < u.in_slices@.len() ==> ((#[trigger] u.in_slices@[i]) matches Some(l) ==> listed(
            ops.len() as int,
            u.ops@.len() as int,
            l.ops@,
        ))
}

/// Every part `k` is this operator with a result of `width` numbers, and ops `a[k]` and `b[k]` of
/// the table `t` are its two halves.
#[verifier::opaque]
pub open spec fn parts_halved(
    ops: Seq<RegisteredSpec>,
    t: Seq<RegisteredSpec>,
    u: PartUseData,
    a: Seq<u64>,
    b: Seq<u64>,
    width: nat,
) -> bool {
    &&& a.len() == u.ops@.len() && b.len() == u.ops@.len()
    &&& forall|k: int|
        0 <= k < u.ops@.len() ==> {
            let v = attr_words(ops[#[trigger] u.ops@[k] as int].attributes@);
            op_is::<ExpertsAndProduct>(ops, OpId(u.ops@[k] as nat), v) && halves_of(
                t,
                v,
                a[k],
                b[k],
            ) && v[2] == width
        }
}

/// **`a` and `b` are the two halves of the row `u`**, the experts' and the product's: over the same
/// parts, with the row's own combine, in the table `t`.
#[verifier::opaque]
pub open spec fn halved(
    ops: Seq<RegisteredSpec>,
    u: PartUseData,
    t: Seq<RegisteredSpec>,
    a: PartUseData,
    b: PartUseData,
) -> bool {
    let w = attr_words(ops[u.op as int].attributes@);
    &&& begins_with(t, ops)
    &&& op_is::<ExpertsAndProduct>(ops, OpId(u.op as nat), w) && halves_of(t, w, a.op, b.op)
    &&& u.ops@.len() > 0 && u.ops@.len() == u.parts@.len() && parts_halved(
        ops,
        t,
        u,
        a.ops@,
        b.ops@,
        w[2],
    )
    &&& op_is::<Add>(ops, OpId(u.combine as nat), seq![w[2], u.ops@.len(), w[11]]) && a.combine
        == u.combine && b.combine == u.combine
    &&& u.in_slices@.len() == 9 && reads_from(u, a, 0, 7) && reads_from(u, b, 7, 2)
        && slices_listed(ops, u)
    &&& u.out_slices is None && a.out_slices is None && b.out_slices is None
    &&& u.extent == a.extent && u.extent == b.extent && parts_den(a.parts@) == parts_den(u.parts@)
        && parts_den(b.parts@) == parts_den(u.parts@)
}

// ---------------------------------------------------------------- The check
/// An op with this id and a copy of these words.
fn row_like(id: &str, words: &[u64]) -> (r: RegisteredSpec)
    ensures
        r.id@ == id@,
        r.attributes@ == words@,
{
    let mut w: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < words.len()
        invariant
            i <= words@.len(),
            w@ == words@.subrange(0, i as int),
        decreases words@.len() - i,
    {
        w.push(words[i]);
        assert(words@.subrange(0, i as int).push(words@[i as int]) =~= words@.subrange(0, i + 1));
        i += 1;
    }
    assert(words@.subrange(0, words@.len() as int) =~= words@);
    RegisteredSpec { id: id.to_owned(), attributes: w }
}

/// A copy of the table.
fn table_of(ops: &[RegisteredSpec]) -> (t: Vec<RegisteredSpec>)
    ensures
        t@.len() == ops@.len(),
        begins_with(t@, ops@),
{
    let mut t: Vec<RegisteredSpec> = Vec::new();
    let mut i: usize = 0;
    while i < ops.len()
        invariant
            i <= ops@.len(),
            t@.len() == i,
            forall|j: int|
                0 <= j < i ==> (#[trigger] t@[j]).id@ == ops@[j].id@ && t@[j].attributes@
                    == ops@[j].attributes@,
        decreases ops@.len() - i,
    {
        t.push(row_like(ops[i].id.as_str(), ops[i].attributes.as_slice()));
        i += 1;
    }
    proof {
        reveal(begins_with);
    }
    t
}

/// A copy of the parts.
fn parts_like(parts: &[IntervalsData]) -> (r: Vec<IntervalsData>)
    ensures
        parts_den(r@) == parts_den(parts@),
{
    let mut r: Vec<IntervalsData> = Vec::new();
    let mut i: usize = 0;
    while i < parts.len()
        invariant
            i <= parts@.len(),
            r@.len() == i,
            forall|j: int| 0 <= j < i ==> (#[trigger] r@[j]).ranges@ == parts@[j].ranges@,
        decreases parts@.len() - i,
    {
        let from = &parts[i].ranges;
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        let mut j: usize = 0;
        while j < from.len()
            invariant
                j <= from@.len(),
                ranges@ == from@.subrange(0, j as int),
            decreases from@.len() - j,
        {
            ranges.push(from[j]);
            assert(from@.subrange(0, j as int).push(from@[j as int]) =~= from@.subrange(0, j + 1));
            j += 1;
        }
        assert(from@.subrange(0, from@.len() as int) =~= from@);
        r.push(IntervalsData { ranges });
        i += 1;
    }
    assert(parts_den(r@) =~= parts_den(parts@));
    r
}

/// A copy of the list `from`. `None`: it does not have one op of a table of `rows` ops for each of
/// `n` parts.
fn list_like(from: &OpListData, n: usize, rows: usize) -> (r: Option<OpListData>)
    ensures
        r matches Some(l) ==> l.ops@ == from.ops@ && listed(rows as int, n as int, from.ops@),
{
    if from.ops.len() != n {
        return None;
    }
    let mut ops: Vec<u64> = Vec::new();
    let mut k: usize = 0;
    while k < n
        invariant
            k <= n,
            n == from.ops@.len(),
            ops@ == from.ops@.subrange(0, k as int),
            forall|q: int| 0 <= q < k ==> #[trigger] from.ops@[q] < rows,
        decreases n - k,
    {
        if from.ops[k] >= rows as u64 {
            return None;
        }
        ops.push(from.ops[k]);
        assert(from.ops@.subrange(0, k as int).push(from.ops@[k as int]) =~= from.ops@.subrange(
            0,
            k + 1,
        ));
        k += 1;
    }
    proof {
        reveal(listed);
        assert(from.ops@.subrange(0, n as int) =~= from.ops@);
    }
    Some(OpListData { ops })
}

/// A copy of how the inputs `at .. at + n` are read. `None`: the list of a sliced input does not
/// have one op of the table of `rows` ops for each part.
fn reads_like(u: &PartUseData, at: usize, n: usize, rows: usize) -> (r: Option<
    Vec<Option<OpListData>>,
>)
    requires
        at + n <= u.in_slices@.len(),
    ensures
        r matches Some(l) ==> {
            &&& l@.len() == n
            &&& forall|i: int|
                0 <= i < n ==> opt_ops(#[trigger] l@[i]) == opt_ops(u.in_slices@[i + at])
            &&& forall|i: int|
                at <= i < at + n ==> ((#[trigger] u.in_slices@[i]) matches Some(q) ==> listed(
                    rows as int,
                    u.ops@.len() as int,
                    q.ops@,
                ))
        },
{
    let end = u.in_slices.len();
    let mut l: Vec<Option<OpListData>> = Vec::new();
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            end == u.in_slices@.len(),
            at + n <= end,
            l@.len() == i,
            forall|j: int|
                0 <= j < i ==> opt_ops(#[trigger] l@[j]) == opt_ops(u.in_slices@[j + at]),
            forall|j: int|
                at <= j < at + i ==> ((#[trigger] u.in_slices@[j]) matches Some(q) ==> listed(
                    rows as int,
                    u.ops@.len() as int,
                    q.ops@,
                )),
        decreases n - i,
    {
        match &u.in_slices[at + i] {
            None => l.push(None),
            Some(from) => match list_like(from, u.ops.len(), rows) {
                Some(list) => l.push(Some(list)),
                None => return None,
            },
        }
        i += 1;
    }
    Some(l)
}

/// Appends the two halves of op `o` of `ops` to `t` and returns their indices. `None`: the op is
/// not this operator with fifteen words, or its result does not have the width `width` and the
/// format `format`.
fn push_halves(
    ops: &[RegisteredSpec],
    t: &mut Vec<RegisteredSpec>,
    o: u64,
    width: u64,
    format: u64,
) -> (r: Option<(u64, u64)>)
    requires
        begins_with(old(t)@, ops@),
    ensures
        begins_with(final(t)@, ops@),
        old(t)@.len() <= final(t)@.len(),
        forall|i: int| 0 <= i < old(t)@.len() ==> #[trigger] final(t)@[i] == old(t)@[i],
        r matches Some((a, b)) ==> {
            let w = attr_words(ops@[o as int].attributes@);
            &&& op_is::<ExpertsAndProduct>(ops@, OpId(o as nat), w) && halves_of(final(t)@, w, a, b)
            &&& w[2] == width && w[11] == format
        },
{
    if !check_op_family::<ExpertsAndProduct>(ops, o) {
        return None;
    }
    let words = ops[o as usize].attributes.as_slice();
    if words.len() != 15 || words[2] != width || words[11] != format {
        return None;
    }
    let experts = row_like(RoundedExperts::id_exec(), vstd::slice::slice_subrange(words, 0, 14));
    let four = [1u64, words[2], words[14], words[11]];
    let product = row_like(Matmul::id_exec(), &four);
    let at = t.len();
    t.push(experts);
    let next = t.len();
    t.push(product);
    proof {
        reveal(begins_with);
        let w = attr_words(words@);
        assert(attr_words(t@[at as int].attributes@) =~= w.subrange(0, 14));
        assert(attr_words(t@[at + 1].attributes@) =~= product_words(w));
    }
    Some((at as u64, next as u64))
}

/// Appends the two halves of every part to `t` and returns their indices. `None`: a part is another
/// operator, or its result has another width or format.
fn push_parts(
    ops: &[RegisteredSpec],
    t: &mut Vec<RegisteredSpec>,
    u: &PartUseData,
    width: u64,
    format: u64,
) -> (r: Option<(Vec<u64>, Vec<u64>)>)
    requires
        begins_with(old(t)@, ops@),
    ensures
        begins_with(final(t)@, ops@),
        old(t)@.len() <= final(t)@.len(),
        forall|i: int| 0 <= i < old(t)@.len() ==> #[trigger] final(t)@[i] == old(t)@[i],
        r matches Some((a, b)) ==> parts_halved(ops@, final(t)@, *u, a@, b@, width as nat),
{
    let mut a: Vec<u64> = Vec::new();
    let mut b: Vec<u64> = Vec::new();
    let mut k: usize = 0;
    while k < u.ops.len()
        invariant
            k <= u.ops@.len(),
            a@.len() == k,
            b@.len() == k,
            begins_with(t@, ops@),
            old(t)@.len() <= t@.len(),
            forall|i: int| 0 <= i < old(t)@.len() ==> #[trigger] t@[i] == old(t)@[i],
            forall|j: int|
                0 <= j < k ==> {
                    let v = attr_words(ops@[#[trigger] u.ops@[j] as int].attributes@);
                    op_is::<ExpertsAndProduct>(ops@, OpId(u.ops@[j] as nat), v) && halves_of(
                        t@,
                        v,
                        a@[j],
                        b@[j],
                    ) && v[2] == width
                },
        decreases u.ops@.len() - k,
    {
        match push_halves(ops, t, u.ops[k], width, format) {
            None => return None,
            Some((x, y)) => {
                a.push(x);
                b.push(y);
            },
        }
        k += 1;
    }
    proof {
        reveal(parts_halved);
    }
    Some((a, b))
}

/// Checks what the row states besides its halves: it splits this operator along the experts, it has
/// parts and nine inputs, the parts are added, and nothing slices the result. Returns the width and
/// the format of the result.
fn check_frame(ops: &[RegisteredSpec], u: &PartUseData) -> (r: Result<(u64, u64), PartitionRefusal>)
    ensures
        r matches Ok((width, format)) ==> {
            &&& u.ops@.len() > 0 && u.ops@.len() == u.parts@.len() && u.in_slices@.len() == 9
                && u.out_slices is None
            &&& op_is::<Add>(
                ops@,
                OpId(u.combine as nat),
                seq![width as nat, u.ops@.len(), format as nat],
            )
        },
{
    if !matches!(u.axis, AxisData::Expert) || !check_op_family::<ExpertsAndProduct>(ops, u.op)
        || ops[u.op as usize].attributes.len() != 15 {
        return Err(PartitionRefusal::UnknownSplit);
    }
    let n = u.ops.len();
    if n == 0 || n != u.parts.len() {
        return Err(PartitionRefusal::PartOp);
    }
    if u.out_slices.is_some() {
        return Err(PartitionRefusal::ReductionSlices);
    }
    if u.in_slices.len() != 9 {
        return Err(PartitionRefusal::InputShape);
    }
    let (width, format) = (ops[u.op as usize].attributes[2], ops[u.op as usize].attributes[11]);
    let sum = [width, n as u64, format];
    if !check_op_is::<Add>(ops, u.combine, &sum) {
        return Err(PartitionRefusal::ReductionCombine);
    }
    assert(attr_words(sum@) =~= seq![width as nat, u.ops@.len(), format as nat]);
    Ok((width, format))
}

/// The row of one half: `op` split along `axis` into the ops `parts`, with the extent, the parts'
/// ranges and the combine of `u`.
fn half_row(
    u: &PartUseData,
    axis: AxisData,
    op: u64,
    parts: Vec<u64>,
    reads: Vec<Option<OpListData>>,
) -> (r: PartUseData)
    ensures
        r.op == op && r.axis == axis && r.extent == u.extent && parts_den(r.parts@) == parts_den(
            u.parts@,
        ),
        r.ops == parts && r.combine == u.combine && r.in_slices == reads && r.out_slices is None,
{
    PartUseData {
        op,
        axis,
        extent: u.extent,
        parts: parts_like(&u.parts),
        ops: parts,
        combine: u.combine,
        in_axes: Vec::new(),
        in_slices: reads,
        out_slices: None,
    }
}

/// The table with the halves' ops appended, and the rows of the two halves over it.
fn split_halves(ops: &[RegisteredSpec], u: &PartUseData) -> (r: Result<
    (Vec<RegisteredSpec>, PartUseData, PartUseData),
    PartitionRefusal,
>)
    ensures
        r matches Ok((t, a, b)) ==> halved(ops@, *u, t@, a, b),
{
    let (width, format) = check_frame(ops, u)?;
    let mut t = table_of(ops);
    let (whole_a, whole_b) = match push_halves(ops, &mut t, u.op, width, format) {
        Some(at) => at,
        None => return Err(PartitionRefusal::UnknownSplit),
    };
    let (parts_a, parts_b) = match push_parts(ops, &mut t, u, width, format) {
        Some(parts) => parts,
        None => return Err(PartitionRefusal::PartOp),
    };
    let (reads_a, reads_b) = match (
        reads_like(u, 0, 7, ops.len()),
        reads_like(u, 7, 2, ops.len()),
    ) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err(PartitionRefusal::InputSlices),
    };
    let a = half_row(u, AxisData::Expert, whole_a, parts_a, reads_a);
    let b = half_row(u, AxisData::Reduction, whole_b, parts_b, reads_b);
    proof {
        assert(slices_listed(ops@, *u)) by {
            reveal(slices_listed);
        }
        reveal(halved);
        reveal(parts_halved);
        reveal(reads_from);
    }
    Ok((t, a, b))
}

// ---------------------------------------------------------------- The proof
/// An op of the table `ops` means the same in a table `t` that begins with `ops`.
proof fn lemma_same_op<O>(
    ops: Seq<RegisteredSpec>,
    t: Seq<RegisteredSpec>,
    o: OpId,
    ins: Seq<Seq<Tensor>>,
) where O: coral_graph_ir::plugin::op::OpList
    requires
        begins_with(t, ops),
        o.0 < ops.len(),
    ensures
        (operator_semantics_of::<O>(t).exact)(o, ins) == (operator_semantics_of::<O>(ops).exact)(
            o,
            ins,
        ),
{
    reveal(operator_semantics_of);
    reveal(begins_with);
    assert(t[o.0 as int].id@ == ops[o.0 as int].id@);
}

/// The operator's product with one row is what `coral/matmul` gives for one row, and it has `out`
/// numbers.
proof fn lemma_one_row(out: nat, inner: nat, f: nat, ins: Seq<Seq<Tensor>>)
    ensures
        Matmul::exact(seq![1, out, inner, f], ins) == row_product(out, inner, ins),
        row_product(out, inner, ins) matches Some(y) ==> y.len() == out,
{
    reveal(single);
    vstd::arithmetic::mul::lemma_mul_basics(inner as int);
    vstd::arithmetic::mul::lemma_mul_basics(out as int);
    if row_product(out, inner, ins) is Some {
        let (x, m) = (ins[0][0], ins[1][0]);
        let g = |p: nat| xmv(m, out, inner, row(x, inner, p));
        let y = xmv(m, out, inner, x);
        assert(y.len() == out) by {
            reveal(xmv);
        }
        lemma_only_row(x, inner);
        lemma_by_row_len(1, out, g);
        assert forall|i: int| 0 <= i < out implies by_row(1, out, g)[i] == y[i] by {
            lemma_by_row_at(1, out, g, 0, i as nat);
        }
        assert(by_row(1, out, g) =~= y);
        assert(matmul_exact(seq![1, out, inner, f], ins) == Some(by_row(1, out, g)));
    }
}

/// The inputs of the experts' half. Those of the product's half are `second`.
spec fn first(cs: Seq<Seq<Tensor>>) -> Seq<Seq<Tensor>> {
    cs.subrange(0, 7)
}

spec fn second(cs: Seq<Seq<Tensor>>) -> Seq<Seq<Tensor>> {
    cs.subrange(7, 9)
}

/// **The value of the operator with the words `w` is the sum of its two halves' values**, with the
/// halves as ops of the table `t`.
proof fn lemma_whole<O: At<ExpertsAndProduct, F> + At<RoundedExperts, E> + At<Matmul, M>, F, E, M>(
    ops: Seq<RegisteredSpec>,
    t: Seq<RegisteredSpec>,
    o: OpId,
    w: Seq<nat>,
    a: u64,
    b: u64,
    ins: Seq<Seq<Tensor>>,
)
    requires
        ids_distinct::<O>(),
        op_is::<ExpertsAndProduct>(ops, o, w),
        halves_of(t, w, a, b),
    ensures
        ({
            let (whole, p) = (
                (operator_semantics_of::<O>(ops).exact)(o, ins),
                operator_semantics_of::<O>(t),
            );
            let (x, y) = (
                (p.exact)(OpId(a as nat), first(ins)),
                (p.exact)(OpId(b as nat), second(ins)),
            );
            &&& whole is Some <==> ins.len() == 9 && x is Some && y is Some
            &&& whole matches Some(z) ==> z =~= Seq::new(w[2], |e: int| x->0[e] + y->0[e])
                && x->0.len() == w[2] && y->0.len() == w[2]
        }),
{
    lemma_row_means::<O, ExpertsAndProduct, F>(ops, o, w, ins);
    lemma_row_means::<O, RoundedExperts, E>(t, OpId(a as nat), w.subrange(0, 14), first(ins));
    lemma_row_means::<O, Matmul, M>(t, OpId(b as nat), product_words(w), second(ins));
    lemma_one_row(w[2], w[14], w[11], second(ins));
    reveal(experts_and_product);
}

/// What part `k` of one half reads is what the part of the whole row reads there, where the half
/// has the `run.1` inputs of the row from input `run.0` on. The slice ops mean the same in both
/// tables.
proof fn lemma_half_reads<O: coral_graph_ir::plugin::op::OpList>(
    ops: Seq<RegisteredSpec>,
    t: Seq<RegisteredSpec>,
    u: PartUseData,
    a: PartUseData,
    run: (int, int),
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        begins_with(t, ops),
        slices_listed(ops, u),
        reads_from(u, a, run.0, run.1),
        0 <= run.0 && 0 <= run.1 && run.0 + run.1 <= u.in_slices@.len(),
        cs.len() == u.in_slices@.len(),
        0 <= k < u.ops@.len(),
    ensures
        part_inputs(operator_semantics_of::<O>(ops), u.den(), cs, k).subrange(run.0, run.0 + run.1)
            == part_inputs(
            operator_semantics_of::<O>(t),
            a.den(),
            cs.subrange(run.0, run.0 + run.1),
            k,
        ),
        forall|i: int, j: int|
            #![trigger a.den().in_slices[i], cs.subrange(run.0, run.0 + run.1)[i][j]]
            0 <= i < run.1 && a.den().in_slices[i] is Some && 0 <= j < cs[i + run.0].len() ==> (
            operator_semantics_of::<O>(t).exact)(
                a.den().in_slices[i]->Some_0[k],
                seq![seq![cs[i + run.0][j]]],
            ) == (operator_semantics_of::<O>(ops).exact)(
                u.den().in_slices[i + run.0]->Some_0[k],
                seq![seq![cs[i + run.0][j]]],
            ),
{
    reveal(reads_from);
    reveal(listed);
    let (at, n) = run;
    let (p, q, du, da, ds) = (
        operator_semantics_of::<O>(ops),
        operator_semantics_of::<O>(t),
        u.den(),
        a.den(),
        cs.subrange(at, at + n),
    );
    let (x, y) = (part_inputs(p, du, cs, k).subrange(at, at + n), part_inputs(q, da, ds, k));
    assert forall|i: int| 0 <= i < n implies #[trigger] da.in_slices[i] == du.in_slices[i + at] && (
    da.in_slices[i] matches Some(l) ==> l[k].0 < ops.len()) by {
        let own = u.in_slices@[i + at];
        assert(da.in_slices[i] == opt_ops(a.in_slices@[i]));
        assert(du.in_slices[i + at] == opt_ops(own));
        reveal(slices_listed);
        if own is Some {
            assert(listed(ops.len() as int, u.ops@.len() as int, own->Some_0.ops@));
            assert(own->Some_0.ops@[k] < ops.len());
            assert(du.in_slices[i + at]->Some_0[k] == OpId(own->Some_0.ops@[k] as nat));
        }
    }
    assert forall|i: int, m: Tensor| 0 <= i < n && da.in_slices[i] is Some implies #[trigger] (
    q.exact)(da.in_slices[i]->Some_0[k], seq![seq![m]]) == (p.exact)(
        du.in_slices[i + at]->Some_0[k],
        seq![seq![m]],
    ) by {
        lemma_same_op::<O>(ops, t, da.in_slices[i]->Some_0[k], seq![seq![m]]);
    }
    assert forall|i: int| 0 <= i < n implies x[i] == y[i] by {
        assert(da.in_slices[i] == du.in_slices[i + at]);
        assert(ds[i] == cs[i + at]);
        assert(x[i] =~= y[i]);
    }
    assert(x =~= y);
}

/// At the inputs `cs`, part `k` of the row has a value exactly where both of its halves have one,
/// and then it is their sum. Its slices are defined exactly where those of both halves are.
proof fn lemma_part<O: At<ExpertsAndProduct, F> + At<RoundedExperts, E> + At<Matmul, M>, F, E, M>(
    ops: Seq<RegisteredSpec>,
    u: PartUseData,
    t: Seq<RegisteredSpec>,
    a: PartUseData,
    b: PartUseData,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        ids_distinct::<O>(),
        halved(ops, u, t, a, b),
        cs.len() == 9,
        0 <= k < u.ops@.len(),
    ensures
        ({
            let (p, q, width) = (
                operator_semantics_of::<O>(ops),
                operator_semantics_of::<O>(t),
                attr_words(ops[u.op as int].attributes@)[2],
            );
            let (z, x, y) = (
                (p.exact)(u.den().parts[k], part_inputs(p, u.den(), cs, k)),
                (q.exact)(a.den().parts[k], part_inputs(q, a.den(), first(cs), k)),
                (q.exact)(b.den().parts[k], part_inputs(q, b.den(), second(cs), k)),
            );
            &&& z is Some <==> x is Some && y is Some
            &&& z matches Some(s) ==> s =~= Seq::new(width, |e: int| x->0[e] + y->0[e])
                && x->0.len() == width && y->0.len() == width
            &&& slices_defined(p, u.den(), cs, k) <==> slices_defined(q, a.den(), first(cs), k)
                && slices_defined(q, b.den(), second(cs), k)
        }),
{
    let (p, q, du, da, db) = (
        operator_semantics_of::<O>(ops),
        operator_semantics_of::<O>(t),
        u.den(),
        a.den(),
        b.den(),
    );
    reveal(halved);
    reveal(parts_halved);
    reveal(reads_from);
    let ins = part_inputs(p, du, cs, k);
    lemma_half_reads::<O>(ops, t, u, a, (0, 7), cs, k);
    lemma_half_reads::<O>(ops, t, u, b, (7, 2), cs, k);
    let v = attr_words(ops[u.ops@[k] as int].attributes@);
    lemma_whole::<O, F, E, M>(ops, t, OpId(u.ops@[k] as nat), v, a.ops@[k], b.ops@[k], ins);
    assert(du.parts[k] == OpId(u.ops@[k] as nat) && da.parts[k] == OpId(a.ops@[k] as nat)
        && db.parts[k] == OpId(b.ops@[k] as nat));
    // The slices of an input are those of the half that reads it.
    assert forall|i: int| 0 <= i < 9 implies #[trigger] du.in_slices[i] == if i < 7 {
        da.in_slices[i]
    } else {
        db.in_slices[i - 7]
    } by {
        assert(du.in_slices[i] == opt_ops(u.in_slices@[i]));
        if i < 7 {
            assert(da.in_slices[i] == opt_ops(a.in_slices@[i]));
        } else {
            assert(db.in_slices[i - 7] == opt_ops(b.in_slices@[i - 7]));
        }
    }
    if slices_defined(p, du, cs, k) {
        assert forall|i: int, j: int|
            #![trigger da.in_slices[i], first(cs)[i][j]]
            0 <= i < 7 && da.in_slices[i] is Some && 0 <= j < first(cs)[i].len() implies (q.exact)(
            da.in_slices[i]->Some_0[k],
            seq![seq![first(cs)[i][j]]],
        ) is Some by {
            assert(first(cs)[i][j] == cs[i][j] && du.in_slices[i] == da.in_slices[i]);
        }
        assert forall|i: int, j: int|
            #![trigger db.in_slices[i], second(cs)[i][j]]
            0 <= i < 2 && db.in_slices[i] is Some && 0 <= j < second(cs)[i].len() implies (q.exact)(
            db.in_slices[i]->Some_0[k],
            seq![seq![second(cs)[i][j]]],
        ) is Some by {
            assert(second(cs)[i][j] == cs[i + 7][j] && du.in_slices[i + 7] == db.in_slices[i]);
        }
    }
    if slices_defined(q, da, first(cs), k) && slices_defined(q, db, second(cs), k) {
        assert forall|i: int, j: int|
            #![trigger du.in_slices[i], cs[i][j]]
            0 <= i < 9 && du.in_slices[i] is Some && 0 <= j < cs[i].len() implies (p.exact)(
            du.in_slices[i]->Some_0[k],
            seq![seq![cs[i][j]]],
        ) is Some by {
            if i < 7 {
                assert(first(cs)[i][j] == cs[i][j] && da.in_slices[i] is Some);
            } else {
                assert(second(cs)[i - 7][j] == cs[i][j] && db.in_slices[i - 7] is Some);
            }
        }
    }
}

/// **Two sums, added, are the sum of the pairs**: tensor `k` of `pc` is tensor `k` of `pa` plus
/// tensor `k` of `pb`.
proof fn lemma_sums_add(
    w: Seq<nat>,
    pa: Seq<Seq<Tensor>>,
    pb: Seq<Seq<Tensor>>,
    pc: Seq<Seq<Tensor>>,
    x: Tensor,
    y: Tensor,
)
    requires
        w.len() == 3,
        add_exact(w, pa) == Some(x),
        add_exact(w, pb) == Some(y),
        pc.len() == w[1],
        forall|k: int|
            0 <= k < w[1] ==> #[trigger] pc[k] == seq![
                Seq::new(w[0], |e: int| pa[k][0][e] + pb[k][0][e]),
            ],
    ensures
        add_exact(w, pc) == Some(Seq::new(w[0], |e: int| x[e] + y[e])),
{
    reveal(add_exact);
    reveal(single);
    let (n, z) = (w[1], Seq::new(w[0], |e: int| added(pc, w[1], e)));
    assert(add_exact(w, pc) == Some(z));
    assert forall|e: int| 0 <= e < w[0] implies z[e] == x[e] + y[e] by {
        let (f, g, h) = (|k: int| pa[k][0][e], |k: int| pb[k][0][e], |k: int| pc[k][0][e]);
        assert forall|k: int| 0 <= k < n implies #[trigger] h(k) == f(k) + g(k) by {
            assert(pc[k] == seq![Seq::new(w[0], |i: int| pa[k][0][i] + pb[k][0][i])]);
        }
        lemma_sum_range_add(f, g, h, 0, n as int);
        assert(x[e] == added(pa, n, e) && y[e] == added(pb, n, e));
    }
    assert(z =~= Seq::new(w[0], |e: int| x[e] + y[e]));
}

/// The sum of one tensor is that tensor.
proof fn lemma_sum_of_one(len: nat, f: nat, y: Tensor)
    requires
        y.len() == len,
    ensures
        add_exact(seq![len, 1, f], seq![seq![y]]) == Some(y),
{
    reveal(add_exact);
    reveal(single);
    let pc = seq![seq![y]];
    let z = Seq::new(len, |e: int| added(pc, 1, e));
    assert(add_exact(seq![len, 1, f], pc) == Some(z));
    assert forall|e: int| 0 <= e < len implies z[e] == y[e] by {
        let g = |k: int| pc[k][0][e];
        lemma_sum_range_one(g, 0, 1, 0);
        assert(added(pc, 1, e) == sum_range(g, 0, 1));
    }
    assert(z =~= y);
}

/// **The parts, added, are the whole**: `partition_exact` for the row, from `partition_exact` for
/// each half.
proof fn lemma_exact<
    O: At<ExpertsAndProduct, F> + At<RoundedExperts, E> + At<Matmul, M> + At<Add, A>,
    F,
    E,
    M,
    A,
>(ops: Seq<RegisteredSpec>, u: PartUseData, t: Seq<RegisteredSpec>, a: PartUseData, b: PartUseData)
    requires
        ids_distinct::<O>(),
        halved(ops, u, t, a, b),
        partition_exact(operator_semantics_of::<O>(t), OpId(a.op as nat), a.den()),
        partition_exact(operator_semantics_of::<O>(t), OpId(b.op as nat), b.den()),
    ensures
        partition_exact(operator_semantics_of::<O>(ops), OpId(u.op as nat), u.den()),
{
    let (p, q, op, du, da, db) = (
        operator_semantics_of::<O>(ops),
        operator_semantics_of::<O>(t),
        OpId(u.op as nat),
        u.den(),
        a.den(),
        b.den(),
    );
    let (w, n) = (attr_words(ops[u.op as int].attributes@), u.ops@.len());
    let sum = seq![w[2], n, w[11]];
    assert(du.out_slices is None && du.parts.len() == n && da.parts.len() == n && db.parts.len()
        == n) by {
        reveal(halved);
        reveal(parts_halved);
        reveal(reads_from);
    }
    assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies {
        &&& forall|k: int|
            0 <= k < n ==> slices_defined(p, du, cs, k) && (#[trigger] (p.exact)(
                du.parts[k],
                part_inputs(p, du, cs, k),
            )) is Some
        &&& (p.exact)(du.combine, exact_part_results(p, du, cs)) == (p.exact)(op, cs)
    } by {
        let (ca, cb) = (first(cs), second(cs));
        assert(op_is::<ExpertsAndProduct>(ops, op, w) && halves_of(t, w, a.op, b.op) && op_is::<
            Add,
        >(ops, du.combine, sum) && da.combine == du.combine && db.combine == du.combine
            && begins_with(t, ops)) by {
            reveal(halved);
            reveal(parts_halved);
            reveal(reads_from);
        }
        lemma_whole::<O, F, E, M>(ops, t, op, w, a.op, b.op, cs);
        let (x, y) = ((q.exact)(OpId(a.op as nat), ca)->0, (q.exact)(OpId(b.op as nat), cb)->0);
        assert forall|k: int| 0 <= k < n implies slices_defined(p, du, cs, k) && (#[trigger] (
        p.exact)(du.parts[k], part_inputs(p, du, cs, k))) is Some by {
            lemma_part::<O, F, E, M>(ops, u, t, a, b, cs, k);
            assert((q.exact)(da.parts[k], part_inputs(q, da, ca, k)) is Some);
            assert((q.exact)(db.parts[k], part_inputs(q, db, cb, k)) is Some);
        }
        let (pc, pa, pb) = (
            exact_part_results(p, du, cs),
            exact_part_results(q, da, ca),
            exact_part_results(q, db, cb),
        );
        lemma_same_op::<O>(ops, t, du.combine, pa);
        lemma_same_op::<O>(ops, t, du.combine, pb);
        lemma_row_means::<O, Add, A>(ops, du.combine, sum, pa);
        lemma_row_means::<O, Add, A>(ops, du.combine, sum, pb);
        lemma_row_means::<O, Add, A>(ops, du.combine, sum, pc);
        assert forall|k: int| 0 <= k < n implies #[trigger] pc[k] == seq![
            Seq::new(w[2], |e: int| pa[k][0][e] + pb[k][0][e]),
        ] by {
            lemma_part::<O, F, E, M>(ops, u, t, a, b, cs, k);
            assert((p.exact)(du.parts[k], part_inputs(p, du, cs, k)) is Some);
            assert(pc[k][0] =~= Seq::new(w[2], |e: int| pa[k][0][e] + pb[k][0][e]));
        }
        lemma_sums_add(sum, pa, pb, pc, x, y);
        let z = Seq::new(w[2], |e: int| x[e] + y[e]);
        assert(z =~= (p.exact)(op, cs)->0);
    }
    reveal(partition_exact);
}

/// **Where all parts have a value, the whole has one**: `partition_defined` for the row, from
/// `partition_defined` for each half.
proof fn lemma_defined<
    O: At<ExpertsAndProduct, F> + At<RoundedExperts, E> + At<Matmul, M>,
    F,
    E,
    M,
>(ops: Seq<RegisteredSpec>, u: PartUseData, t: Seq<RegisteredSpec>, a: PartUseData, b: PartUseData)
    requires
        ids_distinct::<O>(),
        halved(ops, u, t, a, b),
        partition_defined(operator_semantics_of::<O>(t), OpId(a.op as nat), a.den()),
        partition_defined(operator_semantics_of::<O>(t), OpId(b.op as nat), b.den()),
    ensures
        partition_defined(operator_semantics_of::<O>(ops), OpId(u.op as nat), u.den()),
{
    let (p, q, op, du, da, db) = (
        operator_semantics_of::<O>(ops),
        operator_semantics_of::<O>(t),
        OpId(u.op as nat),
        u.den(),
        a.den(),
        b.den(),
    );
    let (w, n) = (attr_words(ops[u.op as int].attributes@), u.ops@.len());
    assert(n > 0 && du.parts.len() == n && da.parts.len() == n && db.parts.len() == n) by {
        reveal(halved);
        reveal(parts_halved);
        reveal(reads_from);
    }
    assert forall|cs: Seq<Seq<Tensor>>|
        #![trigger (p.exact)(op, cs)]
        (forall|k: int|
            0 <= k < du.parts.len() ==> slices_defined(p, du, cs, k) && (#[trigger] (p.exact)(
                du.parts[k],
                part_inputs(p, du, cs, k),
            )) is Some) implies (p.exact)(op, cs) is Some by {
        let (ca, cb) = (first(cs), second(cs));
        assert((p.exact)(du.parts[0], part_inputs(p, du, cs, 0)) is Some);
        assert(cs.len() == 9) by {
            reveal(halved);
            reveal(parts_halved);
            reveal(reads_from);
            let v = attr_words(ops[u.ops@[0] as int].attributes@);
            lemma_whole::<O, F, E, M>(
                ops,
                t,
                OpId(u.ops@[0] as nat),
                v,
                a.ops@[0],
                b.ops@[0],
                part_inputs(p, du, cs, 0),
            );
        }
        assert forall|k: int| 0 <= k < n implies slices_defined(q, da, ca, k) && (#[trigger] (
        q.exact)(da.parts[k], part_inputs(q, da, ca, k))) is Some by {
            assert((p.exact)(du.parts[k], part_inputs(p, du, cs, k)) is Some);
            lemma_part::<O, F, E, M>(ops, u, t, a, b, cs, k);
        }
        assert forall|k: int| 0 <= k < n implies slices_defined(q, db, cb, k) && (#[trigger] (
        q.exact)(db.parts[k], part_inputs(q, db, cb, k))) is Some by {
            assert((p.exact)(du.parts[k], part_inputs(p, du, cs, k)) is Some);
            lemma_part::<O, F, E, M>(ops, u, t, a, b, cs, k);
        }
        assert((q.exact)(OpId(a.op as nat), ca) is Some && (q.exact)(
            OpId(b.op as nat),
            cb,
        ) is Some);
        assert(op_is::<ExpertsAndProduct>(ops, op, w) && halves_of(t, w, a.op, b.op)) by {
            reveal(halved);
            reveal(parts_halved);
            reveal(reads_from);
        }
        lemma_whole::<O, F, E, M>(ops, t, op, w, a.op, b.op, cs);
    }
    reveal(partition_defined);
}

/// **A part's slice of zeros is zeros**: `partition_zero` for the row, from `partition_zero` for
/// each half.
proof fn lemma_zero<O: coral_graph_ir::plugin::op::OpList>(
    ops: Seq<RegisteredSpec>,
    u: PartUseData,
    t: Seq<RegisteredSpec>,
    a: PartUseData,
    b: PartUseData,
)
    requires
        halved(ops, u, t, a, b),
        partition_zero(
            operator_semantics_of::<O>(t),
            a.den(),
            a.axis.den(),
            u.extent as nat,
            parts_den(u.parts@),
        ),
        partition_zero(
            operator_semantics_of::<O>(t),
            b.den(),
            b.axis.den(),
            u.extent as nat,
            parts_den(u.parts@),
        ),
    ensures
        partition_zero(
            operator_semantics_of::<O>(ops),
            u.den(),
            u.axis.den(),
            u.extent as nat,
            parts_den(u.parts@),
        ),
{
    let (p, q, du, da, db, extent, parts) = (
        operator_semantics_of::<O>(ops),
        operator_semantics_of::<O>(t),
        u.den(),
        a.den(),
        b.den(),
        u.extent as nat,
        parts_den(u.parts@),
    );
    reveal(halved);
    reveal(parts_halved);
    reveal(reads_from);
    assert forall|i: int, k: int, n: nat|
        #![trigger (p.exact)(du.in_slices[i]->Some_0[k], seq![seq![zero_tensor(n)]])]
        0 <= i < du.in_slices.len() && du.in_slices[i] is Some && 0 <= k
            < parts.len() implies slice_zero(
        p,
        du.in_slices[i]->Some_0[k],
        n,
        slice_len(n, extent, parts, k),
    ) by {
        let (o, z) = (du.in_slices[i]->Some_0[k], seq![seq![zero_tensor(n)]]);
        assert(du.in_slices[i] == opt_ops(u.in_slices@[i]));
        assert(o.0 < ops.len()) by {
            reveal(slices_listed);
            reveal(listed);
            let own = u.in_slices@[i];
            assert(own is Some && listed(ops.len() as int, u.ops@.len() as int, own->Some_0.ops@));
            assert(own->Some_0.ops@[k] < ops.len());
            assert(o == OpId(own->Some_0.ops@[k] as nat));
        }
        lemma_same_op::<O>(ops, t, o, z);
        if i < 7 {
            assert(da.in_slices[i] == opt_ops(a.in_slices@[i]));
            assert((q.exact)(da.in_slices[i]->Some_0[k], z) == (p.exact)(o, z));
        } else {
            assert(db.in_slices[i - 7] == opt_ops(b.in_slices@[i - 7]));
            assert((q.exact)(db.in_slices[i - 7]->Some_0[k], z) == (p.exact)(o, z));
        }
    }
}

/// **A product that one GPU computes whole**: its only part is the product itself, and the sum of
/// one tensor is that tensor.
proof fn lemma_one_gpu<O: At<Matmul, M> + At<Add, A>, M, A>(
    ops: Seq<RegisteredSpec>,
    u: PartUseData,
    t: Seq<RegisteredSpec>,
    a: PartUseData,
    b: PartUseData,
)
    requires
        ids_distinct::<O>(),
        halved(ops, u, t, a, b),
        b.ops@.len() == 1 && b.in_slices@.len() == 2 && b.in_slices@[0] is None
            && b.in_slices@[1] is None,
        op_is::<Matmul>(t, OpId(b.ops@[0] as nat), attr_words(t[b.op as int].attributes@)),
    ensures
        part_use_ok(operator_semantics_of::<O>(t), b),
{
    let (q, op, po, w) = (
        operator_semantics_of::<O>(t),
        OpId(b.op as nat),
        b.den(),
        attr_words(ops[u.op as int].attributes@),
    );
    let (v, sum) = (product_words(w), seq![w[2], 1nat, w[11]]);
    reveal(halved);
    reveal(parts_halved);
    reveal(reads_from);
    assert(op_is::<Add>(t, po.combine, sum)) by {
        reveal(begins_with);
        assert(t[b.combine as int].attributes@ == ops[b.combine as int].attributes@);
    }
    assert(po.parts.len() == 1 && po.parts[0] == OpId(b.ops@[0] as nat) && po.in_slices.len() == 2
        && po.out_slices is None);
    assert(po.in_slices[0] == opt_ops(b.in_slices@[0]) && po.in_slices[1] == opt_ops(
        b.in_slices@[1],
    ));
    // The part is the whole.
    assert forall|cs: Seq<Seq<Tensor>>|
        (#[trigger] (q.exact)(op, cs)) == (q.exact)(po.parts[0], part_inputs(q, po, cs, 0)) && ((
        q.exact)(op, cs) matches Some(y) ==> cs.len() == 2 && y.len() == w[2]) by {
        let ins = part_inputs(q, po, cs, 0);
        lemma_row_means::<O, Matmul, M>(t, op, v, cs);
        lemma_row_means::<O, Matmul, M>(t, po.parts[0], v, ins);
        lemma_one_row(w[2], w[14], w[11], cs);
        lemma_one_row(w[2], w[14], w[11], ins);
        if cs.len() == 2 {
            assert(ins =~= cs);
        }
    }
    assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (q.exact)(op, cs) is Some implies (q.exact)(
        po.combine,
        exact_part_results(q, po, cs),
    ) == (q.exact)(op, cs) by {
        let (y, pc) = ((q.exact)(op, cs)->0, exact_part_results(q, po, cs));
        lemma_row_means::<O, Add, A>(t, po.combine, sum, pc);
        assert(pc =~= seq![seq![y]]);
        lemma_sum_of_one(w[2], w[11], y);
    }
    assert(partition_exact(q, op, po)) by {
        reveal(partition_exact);
    }
    assert(partition_defined(q, op, po)) by {
        reveal(partition_defined);
        assert forall|cs: Seq<Seq<Tensor>>|
            #![trigger (q.exact)(op, cs)]
            (forall|k: int|
                0 <= k < po.parts.len() ==> slices_defined(q, po, cs, k) && (#[trigger] (q.exact)(
                    po.parts[k],
                    part_inputs(q, po, cs, k),
                )) is Some) implies (q.exact)(op, cs) is Some by {
            assert((q.exact)(po.parts[0], part_inputs(q, po, cs, 0)) is Some);
        }
    }
}

/// **The split of both halves is exact**: `part_use_ok` for the row, from `part_use_ok` for each
/// half.
pub proof fn lemma_both_split<
    O: At<ExpertsAndProduct, F> + At<RoundedExperts, E> + At<Matmul, M> + At<Add, A>,
    F,
    E,
    M,
    A,
>(ops: Seq<RegisteredSpec>, u: PartUseData, t: Seq<RegisteredSpec>, a: PartUseData, b: PartUseData)
    requires
        ids_distinct::<O>(),
        halved(ops, u, t, a, b),
        part_use_ok(operator_semantics_of::<O>(t), a),
        part_use_ok(operator_semantics_of::<O>(t), b),
    ensures
        part_use_ok(operator_semantics_of::<O>(ops), u),
{
    assert(u.extent == a.extent && u.extent == b.extent && parts_den(a.parts@) == parts_den(
        u.parts@,
    ) && parts_den(b.parts@) == parts_den(u.parts@)) by {
        reveal(halved);
        reveal(parts_halved);
        reveal(reads_from);
    }
    if parts_cover(u.extent as nat, parts_den(u.parts@)) {
        lemma_exact::<O, F, E, M, A>(ops, u, t, a, b);
        lemma_defined::<O, F, E, M>(ops, u, t, a, b);
        lemma_zero::<O>(ops, u, t, a, b);
    }
}

// ---------------------------------------------------------------- The law
/// The split law for the experts plus one more product, over an op list. `H` stands for the list
/// and finds the ops by their types ([`Holds`]): a list without one of them does not compile.
pub struct PartitionExpertsAndProduct<H>(PhantomData<H>);

impl<H> PartitionExpertsAndProduct<H> where
    H: Holds<ExpertsAndProduct> + Holds<RoundedExperts> + Holds<Matmul> + Holds<Slice> + Holds<
        Concat,
    > + Holds<Fp4Tiles> + Holds<Fp4Scales> + Holds<Add>,
 {
    /// Checks that the partition is a proved split. The error is the first reason why it is not.
    pub fn check_partition_use<O>(ops: &[RegisteredSpec], binds: &[u64], u: &PartUseData) -> (r:
        Result<(), BothRefusal>) where
        O: At<ExpertsAndProduct, PlaceIn<H, ExpertsAndProduct>> + At<
            RoundedExperts,
            PlaceIn<H, RoundedExperts>,
        > + At<Matmul, PlaceIn<H, Matmul>> + At<Slice, PlaceIn<H, Slice>> + At<
            Concat,
            PlaceIn<H, Concat>,
        > + At<Fp4Tiles, PlaceIn<H, Fp4Tiles>> + At<Fp4Scales, PlaceIn<H, Fp4Scales>> + At<
            Add,
            PlaceIn<H, Add>,
        >,

        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(ops@), *u),
    {
        if !binds.is_empty() {
            return Err(BothRefusal::Partition(PartitionRefusal::LawWords));
        }
        let (t, a, b) = match split_halves(ops, u) {
            Ok(halves) => halves,
            Err(e) => return Err(BothRefusal::Partition(e)),
        };
        assert((b.op as int) < t@.len()) by {
            reveal(halved);
            reveal(parts_halved);
            reveal(reads_from);
        }
        if let Err(e) = PartitionRoundedExperts::<H>::check_partition_use::<O>(
            t.as_slice(),
            &[],
            &a,
        ) {
            return Err(BothRefusal::Experts(e));
        }
        if b.ops.len() == 1 && b.in_slices.len() == 2 && b.in_slices[0].is_none()
            && b.in_slices[1].is_none() {
            // One GPU has the whole product.
            if !check_op_is::<Matmul>(
                t.as_slice(),
                b.ops[0],
                t[b.op as usize].attributes.as_slice(),
            ) {
                return Err(BothRefusal::Product(PartitionRefusal::PartOp));
            }
            proof {
                if ids_distinct::<O>() {
                    lemma_one_gpu::<O, PlaceIn<H, Matmul>, PlaceIn<H, Add>>(ops@, *u, t@, a, b);
                }
            }
        } else if let Err(e) = check_column_sum::<
            O,
            Matmul,
            PlaceIn<H, Matmul>,
            PlaceIn<H, Slice>,
            PlaceIn<H, Concat>,
            PlaceIn<H, Add>,
        >(t.as_slice(), &b) {
            return Err(BothRefusal::Product(e));
        }
        proof {
            if ids_distinct::<O>() {
                lemma_both_split::<
                    O,
                    PlaceIn<H, ExpertsAndProduct>,
                    PlaceIn<H, RoundedExperts>,
                    PlaceIn<H, Matmul>,
                    PlaceIn<H, Add>,
                >(ops@, *u, t@, a, b);
            }
        }
        Ok(())
    }
}

impl<H> Named for PartitionExpertsAndProduct<H> {
    open spec fn id() -> Seq<char> {
        "coral/partition-experts-and-product"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/partition-experts-and-product"
    }
}

impl<O, H> LawSpec<O> for PartitionExpertsAndProduct<H> where
    H: Holds<ExpertsAndProduct> + Holds<RoundedExperts> + Holds<Matmul> + Holds<Slice> + Holds<
        Concat,
    > + Holds<Fp4Tiles> + Holds<Fp4Scales> + Holds<Add>,
    O: At<ExpertsAndProduct, PlaceIn<H, ExpertsAndProduct>> + At<
        RoundedExperts,
        PlaceIn<H, RoundedExperts>,
    > + At<Matmul, PlaceIn<H, Matmul>> + At<Slice, PlaceIn<H, Slice>> + At<
        Concat,
        PlaceIn<H, Concat>,
    > + At<Fp4Tiles, PlaceIn<H, Fp4Tiles>> + At<Fp4Scales, PlaceIn<H, Fp4Scales>> + At<
        Add,
        PlaceIn<H, Add>,
    >,
 {
    fn check_part(ops: &[RegisteredSpec], binds: &[u64], u: &PartUseData) -> (r: Result<
        (),
        &'static str,
    >) {
        match Self::check_partition_use::<O>(ops, binds, u) {
            Ok(()) => Ok(()),
            Err(e) => Err(e.cause()),
        }
    }

    fn check_rewrite(ops: &[RegisteredSpec], binds: &[u64], u: &LawUseData, node: &NodeData) -> (r:
        Result<(), &'static str>) {
        Err("partition-experts-and-product: this law only splits")
    }
}

} // verus!
