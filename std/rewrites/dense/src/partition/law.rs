//! The partition law: it accepts one partition of the graph's partition table if it is one of the
//! splits that this crate proves, or refuses it with a fixed phrase.
use crate::partition::attention::*;
use crate::partition::attention_one_key::*;
use crate::partition::attention_rows::*;
use crate::partition::by_rows::*;
use crate::partition::columns::*;
use crate::partition::format::*;
use crate::partition::gated::*;
use crate::partition::lookup::*;
use crate::partition::products::*;
use crate::partition::reads::*;
use crate::partition::rotate::*;
use crate::partition::small_ops::*;
use crate::partition::runs::*;
use coral_op_dense::activation::GatedSilu;
use coral_op_dense::attention::Attend;
use coral_op_dense::attention_rows::AttendRows;
use coral_op_dense::attention_scaled::AttendScaled;
use coral_op_dense::copy::{Concat, Lookup, RepeatSlice, Slice};
use coral_op_dense::experts::product::ExpertProduct;
use coral_op_dense::gate::GatedSigmoid;
use coral_op_dense::gated::GatedGeluTanh;
use coral_op_dense::gelu::GeluTanh;
use coral_op_dense::layer_norm::LayerNorm;
use coral_op_dense::linear::{Add, Matmul};
use coral_op_dense::lookup_rows::LookupRows;
use coral_op_dense::norm::RmsNorm;
use coral_op_dense::norm_plus_one::RmsNormPlusOne;
use coral_op_dense::rotate::Rotate;
use coral_graph_ir::data::{AxisData, LawUseData, NodeData, OpListData, PartUseData, RegisteredSpec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of, rewrite_use_ok};
use coral_graph_ir::plugin::law::LawSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_graph_ir::plugin::op::{At, Holds, PlaceIn};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use core::marker::PhantomData;
use vstd::prelude::*;

verus! {

/// Why a partition is not a split that this law proves.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PartitionRefusal {
    /// The parts are not a split of the axis.
    Parts(SplitRefusal),
    /// The law's own words are not empty. The law takes none, because a partition names all its ops
    /// itself.
    LawWords,
    /// No split of this op along this axis is known.
    UnknownSplit,
    /// The extent does not divide the split dimension, or a unit of an attention would have no head
    /// or no row.
    UnevenUnits,
    /// A size does not fit in 64 bits.
    TooLarge,
    /// A unit of the axis cuts a group of query heads that share a key head.
    SharedKeyHead,
    /// A norm's rows have no entries, or its epsilon is not positive, so some rows may have no
    /// value.
    NormWords,
    /// A part's op is not the op at that part's size.
    PartOp,
    /// An input is read whole where a part needs a slice of it, or the reverse.
    InputShape,
    /// An input's slices are not the parts' runs.
    InputSlices,
    /// An output split does not list the slices of its result, or lists ones that are not the
    /// parts' runs.
    OutputSlices,
    /// A reduction split lists slices of its result, but a part is a partial sum, not a piece.
    ReductionSlices,
    /// An output split is not combined by the concatenation of its parts, in order.
    OutputCombine,
    /// A reduction split is not combined by the sum of its parts.
    ReductionCombine,
    /// A part, or the sum of the parts, has another number format than the whole op.
    Format,
}

impl PartitionRefusal {
    /// The phrase a refusal reports.
    pub fn cause(self) -> &'static str {
        match self {
            PartitionRefusal::Parts(SplitRefusal::NoParts) => "partition: there are no parts",
            PartitionRefusal::Parts(
                SplitRefusal::NotOneInterval(_),
            ) => "partition: a part is not one interval",
            PartitionRefusal::Parts(SplitRefusal::EmptyPart(_)) => "partition: a part is empty",
            PartitionRefusal::Parts(
                SplitRefusal::Overlap(_),
            ) => "partition: a part starts before the part ahead of it ends",
            PartitionRefusal::Parts(
                SplitRefusal::Gap(_),
            ) => "partition: a part starts after the part ahead of it ends",
            PartitionRefusal::Parts(
                SplitRefusal::WrongEnd,
            ) => "partition: the last part does not end at the extent",
            PartitionRefusal::LawWords => "partition: the law takes no words",
            PartitionRefusal::UnknownSplit => "partition: no split of this op along this axis is proved",
            PartitionRefusal::UnevenUnits => "partition: the extent does not divide the split dimension",
            PartitionRefusal::TooLarge => "partition: a size does not fit in 64 bits",
            PartitionRefusal::SharedKeyHead => "partition: a unit of heads cuts a group that shares a key head",
            PartitionRefusal::NormWords => "partition: a norm's width or epsilon is not positive",
            PartitionRefusal::PartOp => "partition: a part's op is not the split op at the part's size",
            PartitionRefusal::InputShape => "partition: the wrong inputs are read sliced",
            PartitionRefusal::InputSlices => "partition: an input's slices are not the parts' runs",
            PartitionRefusal::OutputSlices => "partition: the output's slices are not the parts' runs",
            PartitionRefusal::ReductionSlices => "partition: a reduction split gives slices of its result",
            PartitionRefusal::OutputCombine => "partition: an output split's combine is not the parts joined in order",
            PartitionRefusal::Format => "partition: a part or the sum has another number format than the op",
            PartitionRefusal::ReductionCombine => "partition: a reduction split's combine is not the sum of its parts",
        }
    }
}

/// The entries per unit, if `total` is `extent` units of one whole size.
pub fn unit_of(total: u64, extent: u64) -> (r: Option<u64>)
    requires
        extent > 0,
    ensures
        r matches Some(w) ==> total == extent * w,
{
    let w = total / extent;
    match product(extent, w) {
        Some(v) => if v == total {
            Some(w)
        } else {
            None
        },
        None => None,
    }
}

/// Checks what every output split has besides its parts: the slices of its result, and the
/// concatenation.
pub fn check_outputs(x: &SplitAxis, u: &PartUseData, places: u64, w: u64) -> (r: Result<
    (),
    PartitionRefusal,
>)
    requires
        x.wf(),
        u.axis is Output,
    ensures
        r is Ok ==> outputs_ok(*x, *u, places as nat, w as nat),
{
    match &u.out_slices {
        None => return Err(PartitionRefusal::OutputSlices),
        Some(l) => if !check_slices(x, &l.ops, places, w) {
            return Err(PartitionRefusal::OutputSlices);
        },
    }
    if !check_join(x, u.combine, places, w) {
        return Err(PartitionRefusal::OutputCombine);
    }
    proof {
        reveal(outputs_ok);
    }
    Ok(())
}

/// How the parts read the inputs of an op whose rows are products. `None`: a size does not fit in
/// 64 bits.
fn reads_of(operands: &[ProductInput], by_out: bool, z: &ProductWords, w: u64) -> (r: Option<
    Vec<Option<(u64, u64)>>,
>)
    ensures
        r matches Some(l) ==> reads_den(l@) == operand_reads(
            operands@,
            by_out,
            z.out as nat,
            z.inner as nat,
            w as nat,
        ),
{
    let mut l: Vec<Option<(u64, u64)>> = Vec::new();
    let mut i: usize = 0;
    let ghost all = operand_reads(operands@, by_out, z.out as nat, z.inner as nat, w as nat);
    assert(reads_den(l@) =~= all.take(0));
    while i < operands.len()
        invariant
            i <= operands@.len(),
            all == operand_reads(operands@, by_out, z.out as nat, z.inner as nat, w as nat),
            reads_den(l@) == all.take(i as int),
        decreases operands@.len() - i,
    {
        let read = operands[i].read_exec(by_out, z.out, z.inner, w)?;
        proof {
            lemma_reads_push(l@, read);
            assert(all.take(i as int).push(all[i as int]) =~= all.take(i + 1));
        }
        l.push(read);
        i += 1;
    }
    assert(all.take(i as int) =~= all);
    Some(l)
}

/// Checks the split of an op whose rows are products: by the matrices' rows on an output axis, by
/// their columns on a reduction axis. The result is the op's words, taken apart, and the entries
/// per unit.
pub fn check_products<A: ProductOp>(x: &SplitAxis, u: &PartUseData) -> (r: Result<
    (ProductWords, u64),
    PartitionRefusal,
>)
    requires
        x.wf(),
        x.extent > 0,
        u.op < x.ops@.len() && x.ops@[u.op as int].id@ == A::id(),
        u.axis is Output || u.axis is Reduction,
    ensures
        r matches Ok(z) ==> products_ops::<A>(
            *x,
            *u,
            z.0.rest@,
            z.0.out as nat,
            z.0.inner as nat,
            z.1 as nat,
        ),
{
    let by_out = matches!(u.axis, AxisData::Output);
    let z = match A::sizes(x.ops[u.op as usize].attributes.as_slice()) {
        Some(z) => z,
        None => return Err(PartitionRefusal::UnknownSplit),
    };
    let w = match unit_of(
        if by_out {
            z.out
        } else {
            z.inner
        },
        x.extent,
    ) {
        Some(w) => w,
        None => return Err(PartitionRefusal::UnevenUnits),
    };
    let (rows, operands) = match A::operands(&z.rest, u.in_slices.len()) {
        Some(v) => v,
        None => return Err(PartitionRefusal::InputShape),
    };
    let (reads, len) = match (reads_of(&operands, by_out, &z, w), product(rows, z.out)) {
        (Some(reads), Some(len)) => (reads, len),
        _ => return Err(PartitionRefusal::TooLarge),
    };
    let ghost split = products_split::<A>(by_out, z.rest@, z.out as nat, z.inner as nat, w as nat);
    let fits = |o: u64, m: u64| -> (r: bool)
        ensures
            r ==> op_is::<A>(x.ops@, OpId(o as nat), (split.part)(m as nat)),
        {
            if by_out {
                product_row::<A>(x.ops, o, &z.rest, m, z.inner)
            } else {
                product_row::<A>(x.ops, o, &z.rest, z.out, m)
            }
        };
    if !check_parts::<A, _>(x, u, w, fits, Ghost(split.part)) {
        // The format is one of the words that a part shares with the whole, so a part with another
        // format gets here. The refusal then names the format.
        return Err(
            if check_format(x.ops, u) {
                PartitionRefusal::PartOp
            } else {
                PartitionRefusal::Format
            },
        );
    }
    check_reads(x, u, &reads)?;
    if by_out {
        check_outputs(x, u, rows, w)?;
    } else if u.out_slices.is_some() {
        return Err(PartitionRefusal::ReductionSlices);
    } else if !check_sum(x, u.combine, len) {
        return Err(PartitionRefusal::ReductionCombine);
    }
    proof {
        reveal(split_ops);
    }
    Ok((z, w))
}

/// **Checks the split of one product by the numbers that it sums over**, for a law whose operator
/// has a product as one of its parts: the partition is a proved split in the op's own number
/// format, or the result is the first reason that it is not.
#[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
pub fn check_column_sum<O, A: ProductOp, G, S, C, D>(ops: &[RegisteredSpec], u: &PartUseData) -> (r:
    Result<(), PartitionRefusal>) where O: At<A, G> + At<Slice, S> + At<Concat, C> + At<Add, D>
    ensures
        r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(ops@), *u),
{
    if let Err(e) = check_runs(&u.parts, u.extent) {
        return Err(PartitionRefusal::Parts(e));
    }
    let x = SplitAxis { ops, parts: &u.parts, extent: u.extent };
    proof {
        lemma_run_at(u.parts@, u.extent as nat, u.parts@.len() - 1);
    }
    if !matches!(u.axis, AxisData::Reduction) || !check_op_family::<A>(ops, u.op) {
        return Err(PartitionRefusal::UnknownSplit);
    }
    let (z, w) = check_products::<A>(&x, u)?;
    if !check_format(ops, u) {
        return Err(PartitionRefusal::Format);
    }
    proof {
        if ids_distinct::<O>() {
            lemma_products_split::<O, A, G, S, C, D>(
                x,
                *u,
                z.rest@,
                z.out as nat,
                z.inner as nat,
                w as nat,
            );
        }
    }
    Ok(())
}

/// Checks the split of a slice by its columns. The result is the block that it takes of each row,
/// and the entries per unit.
pub fn check_columns(x: &SplitAxis, u: &PartUseData) -> (r: Result<
    (RowBlock, u64),
    PartitionRefusal,
>)
    requires
        x.wf(),
        x.extent > 0,
        u.axis is Output,
        u.op < x.ops@.len() && x.ops@[u.op as int].id@ == Slice::id(),
    ensures
        r matches Ok(z) ==> columns_ops(*x, *u, z.0, z.1 as nat),
{
    let words = x.ops[u.op as usize].attributes.as_slice();
    if words.len() != 4 || words[3] == 0 {
        return Err(PartitionRefusal::UnknownSplit);
    }
    let width = words[3];
    // The slice must take one of several equal blocks of its row. Otherwise no part could take the
    // same block of its own runs.
    let b = match (unit_of(words[1], width), unit_of(words[2], width)) {
        (Some(blocks), Some(at)) => RowBlock { rows: words[0], blocks, at, width },
        _ => return Err(PartitionRefusal::UnknownSplit),
    };
    if b.at >= b.blocks {
        return Err(PartitionRefusal::UnknownSplit);
    }
    let w = match unit_of(width, x.extent) {
        Some(w) => w,
        None => return Err(PartitionRefusal::UnevenUnits),
    };
    let lines = match product(b.rows, b.blocks) {
        Some(v) => v,
        None => return Err(PartitionRefusal::TooLarge),
    };
    let ghost split = b.split(w as nat);
    let fits = |o: u64, m: u64| -> (r: bool)
        ensures
            r ==> op_is::<Slice>(x.ops@, OpId(o as nat), (split.part)(m as nat)),
        {
            match (product(b.blocks, m), product(b.at, m)) {
                (Some(cols), Some(first)) => {
                    let part = [b.rows, cols, first, m];
                    assert(attr_words(part@) =~= b.words(m as nat));
                    check_op_is::<Slice>(x.ops, o, &part)
                },
                _ => false,
            }
        };
    if !check_parts::<Slice, _>(x, u, w, fits, Ghost(split.part)) {
        return Err(PartitionRefusal::PartOp);
    }
    let reads = [Some((lines, w))];
    check_reads(x, u, &reads)?;
    check_outputs(x, u, b.rows, w)?;
    proof {
        assert(reads_den(reads@) =~= split.reads);
        lemma_block_words(b, words@);
        reveal(split_ops);
        reveal(columns_ops);
    }
    Ok((b, w))
}

/// The format of a scaled attention is its eighth word, not the divisor after it.
proof fn example_scaled_format(ops: Seq<RegisteredSpec>)
    requires
        ops.len() == 1,
        ops[0].id@ == AttendScaled::id(),
        ops[0].attributes@.len() == 9 && ops[0].attributes@[7] == 0 && ops[0].attributes@[8] == 168,
    ensures
        format_of(ops, 0) == Some(RowFormat::In(0)),
{
    reveal(format_rule);
    reveal(format_of);
}

/// The format of a sigmoid gate is its third word. Its second word, where a gated product by
/// columns has the format, says how many numbers a gate scales.
proof fn example_sigmoid_format(ops: Seq<RegisteredSpec>)
    requires
        ops.len() == 1,
        ops[0].id@ == GatedSigmoid::id(),
        ops[0].attributes@.len() == 3 && ops[0].attributes@[1] == 1 && ops[0].attributes@[2] == 0,
    ensures
        format_of(ops, 0) == Some(RowFormat::In(0)),
{
    reveal(format_rule);
    reveal(format_of);
    reveal_strlit("coral/attention-scaled");
    reveal_strlit("coral/gated-sigmoid");
    assert(AttendScaled::id().len() != GatedSigmoid::id().len());
}

/// Checks that the parts read an input by the slices `l`, which are their runs of it.
pub fn check_input(x: &SplitAxis, l: &Option<OpListData>, rows: u64, w: u64) -> (r: Result<
    (),
    PartitionRefusal,
>)
    requires
        x.wf(),
    ensures
        r is Ok ==> (l matches Some(s) && slices_are(*x, s.ops@, rows as nat, w as nat)),
{
    match l {
        None => Err(PartitionRefusal::InputShape),
        Some(s) => if check_slices(x, &s.ops, rows, w) {
            Ok(())
        } else {
            Err(PartitionRefusal::InputSlices)
        },
    }
}

/// Checks the split of a rotation by heads. The result is the heads per unit.
pub fn check_heads<F: Named>(x: &SplitAxis, u: &PartUseData, z: (u64, u64, u64)) -> (r: Result<
    u64,
    PartitionRefusal,
>)
    requires
        x.wf(),
        x.extent > 0,
        u.axis is Output,
        is_rotate::<F>(
            *x,
            coral_spec::model::graph::OpId(u.op as nat),
            z.0 as nat,
            z.1 as nat,
            z.2 as nat,
        ),
    ensures
        r matches Ok(n) ==> rotate_ops::<F>(*x, *u, (z.0 as nat, z.1 as nat, z.2 as nat), n as nat)
            && outputs_ok(*x, *u, z.0 as nat, n as nat * z.2 as nat),
{
    let n = match unit_of(z.1, x.extent) {
        Some(n) => n,
        None => return Err(PartitionRefusal::UnevenUnits),
    };
    let w = match product(n, z.2) {
        Some(v) => v,
        None => return Err(PartitionRefusal::TooLarge),
    };
    if !check_rotate_parts::<F>(x, u, z.0, z.2, n) {
        return Err(PartitionRefusal::PartOp);
    }
    if u.in_slices.len() != 3 || u.in_slices[1].is_some() || u.in_slices[2].is_some() {
        return Err(PartitionRefusal::InputShape);
    }
    check_input(x, &u.in_slices[0], z.0, w)?;
    check_outputs(x, u, z.0, w)?;
    proof {
        reveal(rotate_ops);
    }
    Ok(n)
}

/// How many places the result has, as the slices of the result say, because the words of some ops
/// do not say it. 0 if there are no slices. Nothing is proved of the answer: the caller checks it.
fn places_of(x: &SplitAxis, u: &PartUseData) -> (r: u64) {
    match &u.out_slices {
        Some(l) => if l.ops.is_empty() {
            0
        } else {
            word_of(x.ops, l.ops[0], 0)
        },
        None => 0,
    }
}

/// The units of a result of `total` entries: how many places it has, and how many entries one unit
/// has at one place.
pub fn units_per_position(x: &SplitAxis, u: &PartUseData, total: u64) -> (r: Result<
    (u64, u64),
    PartitionRefusal,
>)
    requires
        x.extent > 0,
    ensures
        r matches Ok(z) ==> total == z.0 * (x.extent * z.1),
{
    let places = places_of(x, u);
    if places == 0 {
        return Err(PartitionRefusal::OutputSlices);
    }
    let width = match unit_of(total, places) {
        Some(v) => v,
        None => return Err(PartitionRefusal::OutputSlices),
    };
    match unit_of(width, x.extent) {
        Some(w) => Ok((places, w)),
        None => Err(PartitionRefusal::UnevenUnits),
    }
}

/// Checks the split of a gated product by columns. The result is the places, and the entries per
/// unit.
fn check_product<A: Pairwise>(x: &SplitAxis, u: &PartUseData, len: u64) -> (r: Result<
    (u64, u64),
    PartitionRefusal,
>)
    requires
        x.wf(),
        x.extent > 0,
        u.axis is Output,
        is_gated::<A>(*x, coral_spec::model::graph::OpId(u.op as nat), len as nat),
    ensures
        r matches Ok(z) ==> gated_ops::<A>(*x, *u, z.0 as nat, z.1 as nat) && outputs_ok(
            *x,
            *u,
            z.0 as nat,
            z.1 as nat,
        ),
{
    let (places, w) = units_per_position(x, u, len)?;
    if !check_gated_parts::<A>(x, u, places, w) {
        return Err(PartitionRefusal::PartOp);
    }
    if u.in_slices.len() != 2 {
        return Err(PartitionRefusal::InputShape);
    }
    check_input(x, &u.in_slices[0], places, w)?;
    check_input(x, &u.in_slices[1], places, w)?;
    check_outputs(x, u, places, w)?;
    proof {
        reveal(gated_ops);
    }
    Ok((places, w))
}

/// Checks that every part is the same op, at its run of the rows.
fn check_row_parts<A: RowOp<M>, M>(
    x: &SplitAxis,
    u: &PartUseData,
    more: &[u64],
    places: u64,
    n: u64,
) -> (r: bool)
    requires
        x.wf(),
    ensures
        r ==> u.ops@.len() == x.parts@.len() && forall|k: int|
            0 <= k < u.ops@.len() ==> has_rows::<A, M>(
                *x,
                OpId(#[trigger] u.ops@[k] as nat),
                places as nat * x.width(k, n as nat),
                more@,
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
                0 <= i < k ==> has_rows::<A, M>(
                    *x,
                    OpId(#[trigger] u.ops@[i] as nat),
                    places as nat * x.width(i, n as nat),
                    more@,
                ),
        decreases m - k,
    {
        let rows = match x.run(k, n) {
            Some((_, v)) => v,
            None => return false,
        };
        let o = u.ops[k];
        if !check_op_family::<A>(x.ops, o) {
            return false;
        }
        match (product(places, rows), A::rows_of(x.ops[o as usize].attributes.as_slice())) {
            (Some(want), Some((have, rest))) => if have != want || !same_words(
                rest.as_slice(),
                more,
            ) {
                return false;
            },
            _ => return false,
        }
        k += 1;
    }
    true
}

/// Checks the split by rows of an op that makes its result row by row. The result is the places,
/// the rows per unit, and the words that no part changes.
pub fn check_rows<W: Whole<A, M>, A: RowOp<M>, M>(x: &SplitAxis, u: &PartUseData) -> (r: Result<
    (u64, u64, Ghost<Seq<u64>>),
    PartitionRefusal,
>)
    requires
        x.wf(),
        x.extent > 0,
        u.axis is Output,
        u.op < x.ops@.len() && x.ops@[u.op as int].id@ == W::id(),
    ensures
        r matches Ok(z) ==> rows_ops::<W, A, M>(*x, *u, z.2@, z.0 as nat, z.1 as nat) && outputs_ok(
            *x,
            *u,
            z.0 as nat,
            z.1 as nat * A::form(z.2@).out,
        ),
{
    let (rows, more) = match W::whole_rows(x.ops[u.op as usize].attributes.as_slice()) {
        Some(w) => w,
        None => return Err(PartitionRefusal::UnknownSplit),
    };
    let more = more.as_slice();
    let (reads, out) = A::sizes(more)?;
    let (places, n) = units_per_position(x, u, rows)?;
    let w = match product(n, out) {
        Some(v) => v,
        None => return Err(PartitionRefusal::TooLarge),
    };
    if !check_row_parts::<A, M>(x, u, more, places, n) {
        return Err(PartitionRefusal::PartOp);
    }
    if u.in_slices.len() != reads.len() {
        return Err(PartitionRefusal::InputShape);
    }
    let mut i: usize = 0;
    while i < reads.len()
        invariant
            x.wf(),
            i <= reads@.len() == u.in_slices@.len(),
            forall|j: int|
                0 <= j < i ==> read_as(
                    *x,
                    #[trigger] u.in_slices@[j],
                    reads@[j],
                    places as nat,
                    n as nat,
                ),
        decreases reads@.len() - i,
    {
        match reads[i] {
            Read::Rows(v) => match product(n, v) {
                Some(unit) => check_input(x, &u.in_slices[i], places, unit)?,
                None => return Err(PartitionRefusal::TooLarge),
            },
            Read::Whole(_) => if u.in_slices[i].is_some() {
                return Err(PartitionRefusal::InputShape);
            },
        }
        i += 1;
    }
    check_outputs(x, u, places, w)?;
    proof {
        reveal(rows_ops);
    }
    Ok((places, n, Ghost(more@)))
}

/// Checks the split of attention by heads, where the whole and every part are an `A`. The marks, if
/// it has them, are read whole.
fn check_attended<A: Attends>(x: &SplitAxis, u: &PartUseData, divisor: u64) -> (r: Result<
    Reading,
    PartitionRefusal,
>)
    requires
        x.wf(),
        x.extent > 0,
        u.axis is Output,
    ensures
        r matches Ok(z) ==> attention_ops::<A>(*x, *u, z) && outputs_ok(
            *x,
            *u,
            z.places as nat,
            z.heads() * z.dim as nat,
        ),
{
    let at = |j: usize| -> (v: u64) { word_of(x.ops, u.op, j) };
    let (unit, keys) = match (unit_of(at(1), x.extent), unit_of(at(2), x.extent)) {
        (Some(n), Some(k)) => (n, k),
        _ => return Err(PartitionRefusal::UnevenUnits),
    };
    if unit == 0 || keys == 0 {
        return Err(PartitionRefusal::UnevenUnits);
    }
    let share = match unit_of(unit, keys) {
        Some(s) => s,
        None => return Err(PartitionRefusal::SharedKeyHead),
    };
    let z = Reading {
        places: at(0),
        dim: at(3),
        mask: at(4),
        window: at(5),
        skip: at(6),
        keys,
        share,
        divisor,
    };
    proof {
        vstd::arithmetic::mul::lemma_mul_is_commutative(share as int, keys as int);
    }
    if share == 0 {
        return Err(PartitionRefusal::SharedKeyHead);
    }
    if z.skip > 1 || !check_attention_whole::<A>(x, u.op, z, unit) {
        return Err(PartitionRefusal::UnknownSplit);
    }
    let (w, wk) = match (product(unit, z.dim), product(keys, z.dim)) {
        (Some(w), Some(wk)) => (w, wk),
        _ => return Err(PartitionRefusal::TooLarge),
    };
    if !check_attention_parts::<A>(x, u, z, unit) {
        return Err(PartitionRefusal::PartOp);
    }
    if u.in_slices.len() != 3 + z.skip as usize || (z.skip == 1 && u.in_slices[3].is_some()) {
        return Err(PartitionRefusal::InputShape);
    }
    check_input(x, &u.in_slices[0], z.places, w)?;
    check_input(x, &u.in_slices[1], z.places, wk)?;
    check_input(x, &u.in_slices[2], z.places, wk)?;
    check_outputs(x, u, z.places, w)?;
    proof {
        reveal(attention_ops);
    }
    Ok(z)
}

/// Whether part 0 of a product has another number of rows than the whole: then the split is checked
/// as one by the product's rows, not by those of its matrix.
fn fewer_rows(x: &SplitAxis, u: &PartUseData) -> bool {
    matches!(u.axis, AxisData::Output) && !u.ops.is_empty() && word_of(x.ops, u.ops[0], 0)
        != word_of(x.ops, u.op, 0)
}

/// The partition law over an op list. `H` stands for the list and finds by their types the ops that
/// the law splits, or needs for a split ([`Holds`]). A list without one of them does not compile.
pub struct Partition<H>(PhantomData<H>);

impl<H> Partition<H> where
    H: Holds<Matmul> + Holds<Add> + Holds<Slice> + Holds<Concat> + Holds<Rotate> + Holds<
        GatedSilu,
    > + Holds<Attend> + Holds<RmsNormPlusOne> + Holds<GatedGeluTanh> + Holds<AttendScaled> + Holds<
        RmsNorm,
    > + Holds<GatedSigmoid> + Holds<ExpertProduct> + Holds<LayerNorm> + Holds<GeluTanh> + Holds<
        RepeatSlice,
    > + Holds<AttendRows> + Holds<Lookup> + Holds<LookupRows>,
 {
    /// Checks that the partition is a proved split in the op's own number format, or returns the
    /// first reason that it is not. A format changes no exact value, so the split is exact without
    /// the format check. But a result has its op's format, and a plan may not choose another.
    pub fn check_partition_use<O>(ops: &[RegisteredSpec], binds: &[u64], u: &PartUseData) -> (r:
        Result<(), PartitionRefusal>) where
        O: At<Matmul, PlaceIn<H, Matmul>> + At<Add, PlaceIn<H, Add>> + At<
            Slice,
            PlaceIn<H, Slice>,
        > + At<Concat, PlaceIn<H, Concat>> + At<Rotate, PlaceIn<H, Rotate>> + At<
            GatedSilu,
            PlaceIn<H, GatedSilu>,
        > + At<Attend, PlaceIn<H, Attend>> + At<RmsNormPlusOne, PlaceIn<H, RmsNormPlusOne>> + At<
            GatedGeluTanh,
            PlaceIn<H, GatedGeluTanh>,
        > + At<AttendScaled, PlaceIn<H, AttendScaled>> + At<RmsNorm, PlaceIn<H, RmsNorm>> + At<
            GatedSigmoid,
            PlaceIn<H, GatedSigmoid>,
        > + At<ExpertProduct, PlaceIn<H, ExpertProduct>> + At<
            LayerNorm,
            PlaceIn<H, LayerNorm>,
        > + At<GeluTanh, PlaceIn<H, GeluTanh>> + At<RepeatSlice, PlaceIn<H, RepeatSlice>> + At<
            AttendRows,
            PlaceIn<H, AttendRows>,
        > + At<Lookup, PlaceIn<H, Lookup>> + At<LookupRows, PlaceIn<H, LookupRows>>,

        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(ops@), *u),
            r is Ok ==> one_format(ops@, *u),
    {
        Self::check_split::<O>(ops, binds, u)?;
        if check_format(ops, u) {
            Ok(())
        } else {
            Err(PartitionRefusal::Format)
        }
    }

    /// The split of an attention by heads.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn split_attention<O, F: Attends, I>(x: &SplitAxis, u: &PartUseData, divisor: u64) -> (r:
        Result<(), PartitionRefusal>) where
        O: At<F, I> + At<Slice, PlaceIn<H, Slice>> + At<Concat, PlaceIn<H, Concat>>,

        requires
            x.wf(),
            x.extent > 0,
            x.parts@ == u.parts@ && x.extent == u.extent,
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(x.ops@), *u),
    {
        if !matches!(u.axis, AxisData::Output) {
            return Err(PartitionRefusal::UnknownSplit);
        }
        if cuts_one_key(x, u) {
            let y = check_one_key::<F>(x, u, divisor)?;
            proof {
                if ids_distinct::<O>() {
                    lemma_one_key_split::<O, F, I, PlaceIn<H, Slice>, PlaceIn<H, Concat>>(
                        *x,
                        *u,
                        y,
                    );
                }
            }
            return Ok(());
        }
        let y = check_attended::<F>(x, u, divisor)?;
        proof {
            if ids_distinct::<O>() {
                lemma_attention_split::<O, F, I, PlaceIn<H, Slice>, PlaceIn<H, Concat>>(*x, *u, y);
            }
        }
        Ok(())
    }

    /// The split of an attention by the rows of its queries.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn split_attention_rows<O>(x: &SplitAxis, u: &PartUseData) -> (r: Result<
        (),
        PartitionRefusal,
    >) where
        O: At<Attend, PlaceIn<H, Attend>> + At<AttendRows, PlaceIn<H, AttendRows>> + At<
            Slice,
            PlaceIn<H, Slice>,
        > + At<Concat, PlaceIn<H, Concat>>,

        requires
            x.wf(),
            x.extent > 0,
            x.parts@ == u.parts@ && x.extent == u.extent,
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(x.ops@), *u),
    {
        if !matches!(u.axis, AxisData::Output) {
            return Err(PartitionRefusal::UnknownSplit);
        }
        let (z, n, unit) = check_attention_rows(x, u)?;
        check_outputs(x, u, 1, unit)?;
        proof {
            if ids_distinct::<O>() {
                lemma_attention_rows_split::<
                    O,
                    PlaceIn<H, Attend>,
                    PlaceIn<H, AttendRows>,
                    PlaceIn<H, Slice>,
                    PlaceIn<H, Concat>,
                >(*x, *u, z, n as nat);
            }
        }
        Ok(())
    }

    /// The split of a look-up by the rows of its table.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn split_lookup<O>(x: &SplitAxis, u: &PartUseData) -> (r: Result<(), PartitionRefusal>) where
        O: At<Lookup, PlaceIn<H, Lookup>> + At<LookupRows, PlaceIn<H, LookupRows>> + At<
            Slice,
            PlaceIn<H, Slice>,
        > + At<Add, PlaceIn<H, Add>>,

        requires
            x.wf(),
            x.extent > 0,
            x.parts@ == u.parts@ && x.extent == u.extent,
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(x.ops@), *u),
    {
        if !matches!(u.axis, AxisData::Reduction) {
            return Err(PartitionRefusal::UnknownSplit);
        }
        let (z, n) = check_lookup(x, u)?;
        proof {
            if ids_distinct::<O>() {
                lemma_lookup_split::<
                    O,
                    PlaceIn<H, Lookup>,
                    PlaceIn<H, LookupRows>,
                    PlaceIn<H, Slice>,
                    PlaceIn<H, Add>,
                >(*x, *u, z, n as nat);
            }
        }
        Ok(())
    }

    /// The split of a gated product by columns.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn split_product<O, F: Pairwise, I>(x: &SplitAxis, u: &PartUseData) -> (r: Result<
        (),
        PartitionRefusal,
    >) where O: At<F, I> + At<Slice, PlaceIn<H, Slice>> + At<Concat, PlaceIn<H, Concat>>
        requires
            x.wf(),
            x.extent > 0,
            x.parts@ == u.parts@ && x.extent == u.extent,
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(x.ops@), *u),
    {
        if !matches!(u.axis, AxisData::Output) {
            return Err(PartitionRefusal::UnknownSplit);
        }
        let len = word_of(x.ops, u.op, 0);
        if !check_gated::<F>(x, u.op, len) {
            return Err(PartitionRefusal::UnknownSplit);
        }
        let (places, w) = check_product::<F>(x, u, len)?;
        proof {
            if ids_distinct::<O>() {
                lemma_gated_split::<O, F, I, PlaceIn<H, Slice>, PlaceIn<H, Concat>>(
                    *x,
                    *u,
                    places as nat,
                    w as nat,
                );
            }
        }
        Ok(())
    }

    /// The split by rows of an op that makes its result row by row.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn split_rows<O, W: Whole<F, Dense>, F: RowOp<Dense>, J, I>(
        x: &SplitAxis,
        u: &PartUseData,
    ) -> (r: Result<(), PartitionRefusal>) where
        O: At<W, J> + At<F, I> + At<Slice, PlaceIn<H, Slice>> + At<Concat, PlaceIn<H, Concat>>,

        requires
            x.wf(),
            x.extent > 0,
            x.parts@ == u.parts@ && x.extent == u.extent,
            u.op < x.ops@.len() && x.ops@[u.op as int].id@ == W::id(),
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(x.ops@), *u),
    {
        if !matches!(u.axis, AxisData::Output) {
            return Err(PartitionRefusal::UnknownSplit);
        }
        let (places, n, more) = match check_rows::<W, F, Dense>(x, u) {
            Ok(z) => z,
            // The format is one of the words that a part shares with the whole, so a part with
            // another format gets here. The refusal then names the format.
            Err(PartitionRefusal::PartOp) => return Err(
                if check_format(x.ops, u) {
                    PartitionRefusal::PartOp
                } else {
                    PartitionRefusal::Format
                },
            ),
            Err(e) => return Err(e),
        };
        proof {
            if ids_distinct::<O>() {
                lemma_rows_split::<O, W, F, Dense, J, I, PlaceIn<H, Slice>, PlaceIn<H, Concat>>(
                    *x,
                    *u,
                    more@,
                    places as nat,
                    n as nat,
                );
            }
        }
        Ok(())
    }

    /// The split of a slice by its columns.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn split_columns<O>(x: &SplitAxis, u: &PartUseData) -> (r: Result<(), PartitionRefusal>) where
        O: At<Slice, PlaceIn<H, Slice>> + At<Concat, PlaceIn<H, Concat>>,

        requires
            x.wf(),
            x.extent > 0,
            x.parts@ == u.parts@ && x.extent == u.extent,
            u.op < x.ops@.len() && x.ops@[u.op as int].id@ == Slice::id(),
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(x.ops@), *u),
    {
        if !matches!(u.axis, AxisData::Output) {
            return Err(PartitionRefusal::UnknownSplit);
        }
        let (b, w) = check_columns(x, u)?;
        proof {
            if ids_distinct::<O>() {
                lemma_columns_split::<O, PlaceIn<H, Slice>, PlaceIn<H, Concat>>(
                    *x,
                    *u,
                    b,
                    w as nat,
                );
            }
        }
        Ok(())
    }

    /// The splits of an op whose rows are products.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn split_products<O, F: ProductOp, I>(x: &SplitAxis, u: &PartUseData) -> (r: Result<
        (),
        PartitionRefusal,
    >) where
        O: At<F, I> + At<Slice, PlaceIn<H, Slice>> + At<Concat, PlaceIn<H, Concat>> + At<
            Add,
            PlaceIn<H, Add>,
        >,

        requires
            x.wf(),
            x.extent > 0,
            x.parts@ == u.parts@ && x.extent == u.extent,
            u.op < x.ops@.len() && x.ops@[u.op as int].id@ == F::id(),
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(x.ops@), *u),
    {
        if matches!(u.axis, AxisData::Expert) {
            return Err(PartitionRefusal::UnknownSplit);
        }
        let (z, w) = check_products::<F>(x, u)?;
        proof {
            if ids_distinct::<O>() {
                lemma_products_split::<
                    O,
                    F,
                    I,
                    PlaceIn<H, Slice>,
                    PlaceIn<H, Concat>,
                    PlaceIn<H, Add>,
                >(*x, *u, z.rest@, z.out as nat, z.inner as nat, w as nat);
            }
        }
        Ok(())
    }

    /// Checks that the partition is a proved split, whatever the formats are.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn check_split<O>(ops: &[RegisteredSpec], binds: &[u64], u: &PartUseData) -> (r: Result<
        (),
        PartitionRefusal,
    >) where
        O: At<Matmul, PlaceIn<H, Matmul>> + At<Add, PlaceIn<H, Add>> + At<
            Slice,
            PlaceIn<H, Slice>,
        > + At<Concat, PlaceIn<H, Concat>> + At<Rotate, PlaceIn<H, Rotate>> + At<
            GatedSilu,
            PlaceIn<H, GatedSilu>,
        > + At<Attend, PlaceIn<H, Attend>> + At<RmsNormPlusOne, PlaceIn<H, RmsNormPlusOne>> + At<
            GatedGeluTanh,
            PlaceIn<H, GatedGeluTanh>,
        > + At<AttendScaled, PlaceIn<H, AttendScaled>> + At<RmsNorm, PlaceIn<H, RmsNorm>> + At<
            GatedSigmoid,
            PlaceIn<H, GatedSigmoid>,
        > + At<ExpertProduct, PlaceIn<H, ExpertProduct>> + At<
            LayerNorm,
            PlaceIn<H, LayerNorm>,
        > + At<GeluTanh, PlaceIn<H, GeluTanh>> + At<RepeatSlice, PlaceIn<H, RepeatSlice>> + At<
            AttendRows,
            PlaceIn<H, AttendRows>,
        > + At<Lookup, PlaceIn<H, Lookup>> + At<LookupRows, PlaceIn<H, LookupRows>>,

        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(ops@), *u),
    {
        if !binds.is_empty() {
            return Err(PartitionRefusal::LawWords);
        }
        if let Err(e) = check_runs(&u.parts, u.extent) {
            return Err(PartitionRefusal::Parts(e));
        }
        let x = SplitAxis { ops, parts: &u.parts, extent: u.extent };
        proof {
            lemma_run_at(u.parts@, u.extent as nat, u.parts@.len() - 1);
        }
        if check_op_family::<Attend>(ops, u.op) && by_query_rows(&x, u) {
            return Self::split_attention_rows::<O>(&x, u);
        }
        if check_op_family::<Attend>(ops, u.op) {
            return Self::split_attention::<O, Attend, PlaceIn<H, Attend>>(&x, u, 0);
        }
        if check_op_family::<AttendScaled>(ops, u.op) {
            return Self::split_attention::<O, AttendScaled, PlaceIn<H, AttendScaled>>(
                &x,
                u,
                word_of(ops, u.op, 8),
            );
        }
        if check_op_family::<GatedSilu>(ops, u.op) {
            return Self::split_product::<O, GatedSilu, PlaceIn<H, GatedSilu>>(&x, u);
        }
        if check_op_family::<GatedGeluTanh>(ops, u.op) {
            return Self::split_product::<O, GatedGeluTanh, PlaceIn<H, GatedGeluTanh>>(&x, u);
        }
        if check_op_family::<RmsNormPlusOne>(ops, u.op) {
            return Self::split_rows::<
                O,
                RmsNormPlusOne,
                RmsNormPlusOne,
                PlaceIn<H, RmsNormPlusOne>,
                PlaceIn<H, RmsNormPlusOne>,
            >(&x, u);
        }
        if check_op_family::<RmsNorm>(ops, u.op) {
            return Self::split_rows::<
                O,
                RmsNorm,
                RmsNorm,
                PlaceIn<H, RmsNorm>,
                PlaceIn<H, RmsNorm>,
            >(&x, u);
        }
        if check_op_family::<GatedSigmoid>(ops, u.op) {
            return Self::split_rows::<
                O,
                GatedSigmoid,
                GatedSigmoid,
                PlaceIn<H, GatedSigmoid>,
                PlaceIn<H, GatedSigmoid>,
            >(&x, u);
        }
        if check_op_family::<Slice>(ops, u.op) {
            if by_columns(&x, u) {
                return Self::split_columns::<O>(&x, u);
            }
            return Self::split_rows::<O, Slice, Slice, PlaceIn<H, Slice>, PlaceIn<H, Slice>>(&x, u);
        }
        if check_op_family::<Concat>(ops, u.op) {
            return Self::split_rows::<O, Concat, Concat, PlaceIn<H, Concat>, PlaceIn<H, Concat>>(
                &x,
                u,
            );
        }
        let t = (word_of(ops, u.op, 0), word_of(ops, u.op, 1), word_of(ops, u.op, 2));
        if check_rotate::<Rotate>(&x, u.op, t.0, t.1, t.2) {
            if !matches!(u.axis, AxisData::Output) {
                return Err(PartitionRefusal::UnknownSplit);
            }
            let n = check_heads::<Rotate>(&x, u, t)?;
            proof {
                if ids_distinct::<O>() {
                    lemma_rotate_split::<
                        O,
                        Rotate,
                        PlaceIn<H, Rotate>,
                        PlaceIn<H, Slice>,
                        PlaceIn<H, Concat>,
                    >(x, *u, (t.0 as nat, t.1 as nat, t.2 as nat), n as nat);
                }
            }
            return Ok(());
        }
        if check_op_family::<LayerNorm>(ops, u.op) {
            return Self::split_rows::<
                O,
                LayerNorm,
                LayerNorm,
                PlaceIn<H, LayerNorm>,
                PlaceIn<H, LayerNorm>,
            >(&x, u);
        }
        if check_op_family::<GeluTanh>(ops, u.op) {
            return Self::split_rows::<
                O,
                GeluTanh,
                GeluTanh,
                PlaceIn<H, GeluTanh>,
                PlaceIn<H, GeluTanh>,
            >(&x, u);
        }
        if check_op_family::<Add>(ops, u.op) {
            return Self::split_rows::<O, Add, Add, PlaceIn<H, Add>, PlaceIn<H, Add>>(&x, u);
        }
        if check_op_family::<RepeatSlice>(ops, u.op) {
            return Self::split_rows::<
                O,
                RepeatSlice,
                RepeatSlice,
                PlaceIn<H, RepeatSlice>,
                PlaceIn<H, RepeatSlice>,
            >(&x, u);
        }
        if check_op_family::<Matmul>(ops, u.op) && fewer_rows(&x, u) {
            return Self::split_rows::<O, Matmul, Matmul, PlaceIn<H, Matmul>, PlaceIn<H, Matmul>>(
                &x,
                u,
            );
        }
        if check_op_family::<Matmul>(ops, u.op) {
            return Self::split_products::<O, Matmul, PlaceIn<H, Matmul>>(&x, u);
        }
        if check_op_family::<Lookup>(ops, u.op) {
            return Self::split_lookup::<O>(&x, u);
        }
        if check_op_family::<ExpertProduct>(ops, u.op) {
            return Self::split_products::<O, ExpertProduct, PlaceIn<H, ExpertProduct>>(&x, u);
        }
        Err(PartitionRefusal::UnknownSplit)
    }
}

impl<H> Named for Partition<H> {
    open spec fn id() -> Seq<char> {
        "coral/partition"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/partition"
    }
}

impl<O, H> LawSpec<O> for Partition<H> where
    H: Holds<Matmul> + Holds<Add> + Holds<Slice> + Holds<Concat> + Holds<Rotate> + Holds<
        GatedSilu,
    > + Holds<Attend> + Holds<RmsNormPlusOne> + Holds<GatedGeluTanh> + Holds<AttendScaled> + Holds<
        RmsNorm,
    > + Holds<GatedSigmoid> + Holds<ExpertProduct> + Holds<LayerNorm> + Holds<GeluTanh> + Holds<
        RepeatSlice,
    > + Holds<AttendRows> + Holds<Lookup> + Holds<LookupRows>,
    O: At<Matmul, PlaceIn<H, Matmul>> + At<Add, PlaceIn<H, Add>> + At<
        Slice,
        PlaceIn<H, Slice>,
    > + At<Concat, PlaceIn<H, Concat>> + At<Rotate, PlaceIn<H, Rotate>> + At<
        GatedSilu,
        PlaceIn<H, GatedSilu>,
    > + At<Attend, PlaceIn<H, Attend>> + At<RmsNormPlusOne, PlaceIn<H, RmsNormPlusOne>> + At<
        GatedGeluTanh,
        PlaceIn<H, GatedGeluTanh>,
    > + At<AttendScaled, PlaceIn<H, AttendScaled>> + At<RmsNorm, PlaceIn<H, RmsNorm>> + At<
        GatedSigmoid,
        PlaceIn<H, GatedSigmoid>,
    > + At<ExpertProduct, PlaceIn<H, ExpertProduct>> + At<LayerNorm, PlaceIn<H, LayerNorm>> + At<
        GeluTanh,
        PlaceIn<H, GeluTanh>,
    > + At<RepeatSlice, PlaceIn<H, RepeatSlice>> + At<AttendRows, PlaceIn<H, AttendRows>> + At<
        Lookup,
        PlaceIn<H, Lookup>,
    > + At<LookupRows, PlaceIn<H, LookupRows>>,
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
        Err("partition: this law only splits")
    }
}

} // verus!
