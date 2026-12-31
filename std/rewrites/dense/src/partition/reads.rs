//! Splits whose parts read each input either whole or as one run of each of its rows. What counts
//! as a row is chosen for each input: a stack of matrices is cut by the rows of every matrix, or by
//! the columns of every row.
//!
//! An op's own file proves what the op computes on such runs (`gives_cuts` or `gives_sums`, and
//! `part_fixes_shape`). From these facts this file proves core's statement for the partition
//! (`part_use_ok`), once for all such ops.
#[cfg(verus_keep_ghost)]
use crate::partition::cuts::*;
use crate::partition::law::PartitionRefusal;
use crate::partition::small_ops::*;
#[cfg(verus_keep_ghost)]
use crate::partition::runs::*;
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_ext, sum_range};
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{Concat, Slice};
#[cfg(verus_keep_ghost)]
use coral_op_dense::linear::Add;
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::single;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{opt_ops, parts_den, OpListData};
use coral_graph_ir::data::PartUseData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{At, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{OpId, PartitionOps};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What is split
/// A split of an op: its words, its parts' words, and how the parts read its inputs.
pub ghost struct OpSplit {
    /// The op's words.
    pub whole: Seq<nat>,
    /// The words of a part that has this many entries of the split dimension.
    pub part: spec_fn(nat) -> Seq<nat>,
    /// Entries of the split dimension in one unit of the axis.
    pub w: nat,
    /// How the parts read each input. `None`: whole. `Some((rows, n))`: a part's run of each of
    /// `rows` rows, where one unit of the axis has `n` entries.
    pub reads: Seq<Option<(nat, nat)>>,
}

/// The slices `s` of an input make the parts read it as `read` says.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn read_right(x: SplitAxis, s: Option<OpListData>, read: Option<(nat, nat)>) -> bool {
    match read {
        Some(l) => s matches Some(list) && slices_are(x, list.ops@, l.0, l.1),
        None => s is None,
    }
}

/// The split's ops: the whole, each part with its run of the axis, and the slices of the inputs
/// that the parts do not read whole.
#[verifier::opaque]
pub open spec fn split_ops<A: Named>(x: SplitAxis, u: PartUseData, z: OpSplit) -> bool {
    &&& op_is::<A>(x.ops@, OpId(u.op as nat), z.whole)
    &&& u.ops@.len() == x.parts@.len()
    &&& forall|k: int|
        0 <= k < u.ops@.len() ==> op_is::<A>(
            x.ops@,
            OpId(#[trigger] u.ops@[k] as nat),
            (z.part)(x.width(k, z.w)),
        )
    &&& u.in_slices@.len() == z.reads.len()
    &&& forall|i: int|
        0 <= i < u.in_slices@.len() ==> read_right(x, #[trigger] u.in_slices@[i], z.reads[i])
}

/// The spec form of executable reads.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn reads_den(reads: Seq<Option<(u64, u64)>>) -> Seq<Option<(nat, nat)>> {
    reads.map_values(
        |r: Option<(u64, u64)>|
            match r {
                Some(l) => Some((l.0 as nat, l.1 as nat)),
                None => None,
            },
    )
}

/// `reads_den` of a list with one more read.
pub proof fn lemma_reads_push(reads: Seq<Option<(u64, u64)>>, r: Option<(u64, u64)>)
    ensures
        reads_den(reads.push(r)) == reads_den(reads).push(reads_den(seq![r])[0]),
{
    assert(reads_den(reads.push(r)) =~= reads_den(reads).push(reads_den(seq![r])[0]));
}

/// Every part is an op that `fits` accepts for the length of its run of the axis. `fits(o, m)`
/// checks that op `o` is a part of `m` entries, whose words are `part(m)`.
pub fn check_parts<A: Named, F: Fn(u64, u64) -> bool>(
    x: &SplitAxis,
    u: &PartUseData,
    w: u64,
    fits: F,
    part: Ghost<spec_fn(nat) -> Seq<nat>>,
) -> (r: bool)
    requires
        x.wf(),
        forall|o: u64, m: u64| fits.requires((o, m)),
        forall|o: u64, m: u64| #[trigger]
            fits.ensures((o, m), true) ==> op_is::<A>(x.ops@, OpId(o as nat), (part@)(m as nat)),
    ensures
        r ==> u.ops@.len() == x.parts@.len() && forall|k: int|
            0 <= k < u.ops@.len() ==> op_is::<A>(
                x.ops@,
                OpId(#[trigger] u.ops@[k] as nat),
                (part@)(x.width(k, w as nat)),
            ),
{
    let n = x.parts.len();
    if u.ops.len() != n {
        return false;
    }
    let mut k: usize = 0;
    while k < n
        invariant
            x.wf(),
            n == x.parts@.len(),
            u.ops@.len() == n,
            k <= n,
            forall|o: u64, m: u64| fits.requires((o, m)),
            forall|o: u64, m: u64| #[trigger]
                fits.ensures((o, m), true) ==> op_is::<A>(
                    x.ops@,
                    OpId(o as nat),
                    (part@)(m as nat),
                ),
            forall|i: int|
                0 <= i < k ==> op_is::<A>(
                    x.ops@,
                    OpId(#[trigger] u.ops@[i] as nat),
                    (part@)(x.width(i, w as nat)),
                ),
        decreases n - k,
    {
        let m = match x.run(k, w) {
            Some((_, m)) => m,
            None => return false,
        };
        if !fits(u.ops[k], m) {
            return false;
        }
        assert(op_is::<A>(x.ops@, OpId(u.ops@[k as int] as nat), (part@)(m as nat)));
        k += 1;
    }
    true
}

/// The parts read every input as `reads` says.
pub fn check_reads(x: &SplitAxis, u: &PartUseData, reads: &[Option<(u64, u64)>]) -> (r: Result<
    (),
    PartitionRefusal,
>)
    requires
        x.wf(),
    ensures
        r is Ok ==> u.in_slices@.len() == reads@.len() && forall|i: int|
            0 <= i < u.in_slices@.len() ==> read_right(
                *x,
                #[trigger] u.in_slices@[i],
                reads_den(reads@)[i],
            ),
{
    if u.in_slices.len() != reads.len() {
        return Err(PartitionRefusal::InputShape);
    }
    let mut i: usize = 0;
    while i < reads.len()
        invariant
            x.wf(),
            i <= reads@.len() == u.in_slices@.len(),
            forall|j: int|
                0 <= j < i ==> read_right(*x, #[trigger] u.in_slices@[j], reads_den(reads@)[j]),
        decreases reads@.len() - i,
    {
        match (&u.in_slices[i], reads[i]) {
            (None, None) => {},
            (Some(l), Some((rows, w))) => if !check_slices(x, &l.ops, rows, w) {
                return Err(PartitionRefusal::InputSlices);
            },
            _ => return Err(PartitionRefusal::InputShape),
        }
        i += 1;
    }
    Ok(())
}

// ---------------------------------------------------------------- What the op's own file proves
/// Every input is one tensor, and each that the parts read sliced has the length that its rows add
/// up to.
#[verifier::opaque]
pub open spec fn fits_reads(
    x: SplitAxis,
    reads: Seq<Option<(nat, nat)>>,
    cs: Seq<Seq<Tensor>>,
) -> bool {
    &&& single(cs, reads.len())
    &&& forall|i: int|
        0 <= i < reads.len() && reads[i] is Some ==> (#[trigger] cs[i])[0].len()
            == reads[i]->Some_0.0 * (x.extent as nat * reads[i]->Some_0.1)
}

/// What part `k` reads.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; every op's lemma unfolds it
pub open spec fn read_ins(
    x: SplitAxis,
    reads: Seq<Option<(nat, nat)>>,
    cs: Seq<Seq<Tensor>>,
    k: int,
) -> Seq<Seq<Tensor>> {
    Seq::new(
        cs.len(),
        |i: int|
            match reads[i] {
                Some(l) => seq![x.cuts(l.0, l.1).cut(cs[i][0], k)],
                None => cs[i],
            },
    )
}

/// Part `k`'s value on what it reads.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; every op's lemma unfolds it
pub open spec fn value_of_part<A: OpSpec>(
    x: SplitAxis,
    z: OpSplit,
    cs: Seq<Seq<Tensor>>,
    k: int,
) -> Option<Tensor> {
    A::exact((z.part)(x.width(k, z.w)), read_ins(x, z.reads, cs, k))
}

/// **Wherever the op has a value, of `places` rows, each part has one: its run of the units of
/// every row.**
#[verifier::opaque]
pub open spec fn gives_cuts<A: OpSpec>(x: SplitAxis, z: OpSplit, places: nat) -> bool {
    forall|cs: Seq<Seq<Tensor>>| #[trigger]
        A::exact(z.whole, cs) is Some ==> {
            &&& fits_reads(x, z.reads, cs)
            &&& A::exact(z.whole, cs)->0.len() == places * (x.extent as nat * z.w)
            &&& forall|k: int|
                0 <= k < x.parts@.len() ==> #[trigger] value_of_part::<A>(x, z, cs, k) == Some(
                    x.cuts(places, z.w).cut(A::exact(z.whole, cs)->0, k),
                )
        }
}

/// **Wherever the op has a value, of `len` entries, each part has one of that length, and they add
/// up to it, entry by entry.**
#[verifier::opaque]
pub open spec fn gives_sums<A: OpSpec>(x: SplitAxis, z: OpSplit, len: nat) -> bool {
    forall|cs: Seq<Seq<Tensor>>| #[trigger]
        A::exact(z.whole, cs) is Some ==> {
            &&& fits_reads(x, z.reads, cs)
            &&& A::exact(z.whole, cs)->0.len() == len
            &&& forall|k: int|
                0 <= k < x.parts@.len() ==> (#[trigger] value_of_part::<A>(
                    x,
                    z,
                    cs,
                    k,
                ) matches Some(t) && t.len() == len)
            &&& forall|i: int|
                0 <= i < len ==> #[trigger] A::exact(z.whole, cs)->0[i] == sum_range(
                    |k: int| value_of_part::<A>(x, z, cs, k)->0[i],
                    0,
                    x.parts@.len() as int,
                )
        }
}

/// **If the first part has a value, so has the op.** The first clause says that a part takes one
/// tensor for each input. The second is for inputs that have the lengths of `fits_reads`.
#[verifier::opaque]
pub open spec fn part_fixes_shape<A: OpSpec>(x: SplitAxis, z: OpSplit) -> bool {
    &&& forall|ins: Seq<Seq<Tensor>>| #[trigger]
        A::exact((z.part)(x.width(0, z.w)), ins) is Some ==> single(ins, z.reads.len())
    &&& forall|cs: Seq<Seq<Tensor>>|
        fits_reads(x, z.reads, cs) && #[trigger] value_of_part::<A>(x, z, cs, 0) is Some
            ==> A::exact(z.whole, cs) is Some
}

// ---------------------------------------------------------------- What the parts read, in core's
// terms
/// The slices of each input take the cuts that `reads` gives. An input that is read whole has no
/// slices.
#[verifier::opaque]
pub open spec fn slices_take(
    p: OperatorSemantics,
    x: SplitAxis,
    po: PartitionOps,
    reads: Seq<Option<(nat, nat)>>,
) -> bool {
    &&& po.in_slices.len() == reads.len()
    &&& forall|i: int|
        0 <= i < reads.len() ==> match #[trigger] reads[i] {
            Some(l) => po.in_slices[i] matches Some(ops) && takes_cuts(p, ops, x.cuts(l.0, l.1)),
            None => po.in_slices[i] is None,
        }
}

/// The slices that `split_ops` checks satisfy `slices_take`.
proof fn lemma_split_slices<O: At<Slice, S>, A: Named, S>(x: SplitAxis, u: PartUseData, z: OpSplit)
    requires
        x.wf(),
        ids_distinct::<O>(),
        split_ops::<A>(x, u, z),
    ensures
        slices_take(operator_semantics_of::<O>(x.ops@), x, u.den(), z.reads),
{
    reveal(split_ops);
    reveal(slices_take);
    let (p, po) = (operator_semantics_of::<O>(x.ops@), u.den());
    assert forall|i: int| 0 <= i < z.reads.len() implies match #[trigger] z.reads[i] {
        Some(l) => po.in_slices[i] matches Some(ops) && takes_cuts(p, ops, x.cuts(l.0, l.1)),
        None => po.in_slices[i] is None,
    } by {
        assert(read_right(x, u.in_slices@[i], z.reads[i]));
        assert(po.in_slices[i] == opt_ops(u.in_slices@[i]));
        if let Some(l) = z.reads[i] {
            lemma_slices_take::<O, S>(x, u.in_slices@[i]->Some_0.ops@, l.0, l.1);
        }
    }
}

/// What part `k` reads of one input, and that its slice is defined exactly if the input has the
/// length of its rows.
proof fn lemma_read_at(
    p: OperatorSemantics,
    x: SplitAxis,
    po: PartitionOps,
    reads: Seq<Option<(nat, nat)>>,
    cs: Seq<Seq<Tensor>>,
    k: int,
    i: int,
)
    requires
        x.wf(),
        0 <= k < x.parts@.len(),
        slices_take(p, x, po, reads),
        0 <= i < cs.len() == reads.len(),
        cs[i].len() == 1,
    ensures
        reads[i] matches Some(l) ==> po.in_slices[i] is Some && (cs[i][0].len() == l.0 * (
        x.extent as nat * l.1) <==> (p.exact)(
            po.in_slices[i]->Some_0[k],
            seq![seq![cs[i][0]]],
        ) is Some),
        reads[i] is None ==> po.in_slices[i] is None,
        (reads[i] matches Some(l) ==> cs[i][0].len() == l.0 * (x.extent as nat * l.1))
            ==> part_inputs(p, po, cs, k)[i] == read_ins(x, reads, cs, k)[i],
{
    reveal(slices_take);
    if let Some(l) = reads[i] {
        lemma_axis_cuts(x, l.0, l.1);
        lemma_part_reads(p, po, cs, k, i, x.cuts(l.0, l.1));
    }
}

/// What part `k` reads, and that its slices are defined.
proof fn lemma_reads_at(
    p: OperatorSemantics,
    x: SplitAxis,
    po: PartitionOps,
    reads: Seq<Option<(nat, nat)>>,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        x.wf(),
        0 <= k < x.parts@.len(),
        slices_take(p, x, po, reads),
        fits_reads(x, reads, cs),
    ensures
        slices_defined(p, po, cs, k),
        part_inputs(p, po, cs, k) == read_ins(x, reads, cs, k),
{
    reveal(fits_reads);
    reveal(single);
    assert forall|i: int| 0 <= i < cs.len() implies (#[trigger] cs[i]).len() == 1 && (
    reads[i] matches Some(l) ==> cs[i][0].len() == l.0 * (x.extent as nat * l.1)) by {}
    assert(slices_defined(p, po, cs, k)) by {
        reveal(slices_defined);
        assert forall|i: int, j: int|
            #![trigger po.in_slices[i], cs[i][j]]
            0 <= i < cs.len() && po.in_slices[i] is Some && 0 <= j < cs[i].len() implies ((p.exact)(
            po.in_slices[i]->Some_0[k],
            seq![seq![cs[i][j]]],
        )) is Some by {
            lemma_read_at(p, x, po, reads, cs, k, i);
        }
    }
    let (a, b) = (part_inputs(p, po, cs, k), read_ins(x, reads, cs, k));
    assert forall|i: int| 0 <= i < cs.len() implies a[i] == b[i] by {
        lemma_read_at(p, x, po, reads, cs, k, i);
    }
    assert(a =~= b);
}

/// If the first part has a value, so has the op, in core's terms.
proof fn lemma_first_part<O: At<A, G> + At<Slice, S>, A: OpSpec, G, S>(
    x: SplitAxis,
    u: PartUseData,
    z: OpSplit,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        split_ops::<A>(x, u, z),
        part_fixes_shape::<A>(x, z),
    ensures
        part_implies_whole(operator_semantics_of::<O>(x.ops@), OpId(u.op as nat), u.den()),
{
    let (p, po, op) = (operator_semantics_of::<O>(x.ops@), u.den(), OpId(u.op as nat));
    lemma_split_slices::<O, A, S>(x, u, z);
    assert forall|cs: Seq<Seq<Tensor>>|
        #![trigger (p.exact)(op, cs)]
        part_defined(p, po, cs, 0) implies (p.exact)(op, cs) is Some by {
        let q = part_inputs(p, po, cs, 0);
        reveal(split_ops);
        assert(po.parts[0] == OpId(u.ops@[0] as nat));
        lemma_row_means::<O, A, G>(x.ops@, po.parts[0], (z.part)(x.width(0, z.w)), q);
        reveal(part_fixes_shape);
        assert(fits_reads(x, z.reads, cs)) by {
            reveal(fits_reads);
            reveal(single);
            assert forall|i: int| 0 <= i < z.reads.len() implies (#[trigger] cs[i]).len() == 1 && (
            z.reads[i] is Some ==> cs[i][0].len() == z.reads[i]->Some_0.0 * (x.extent as nat
                * z.reads[i]->Some_0.1)) by {
                assert(q[i].len() == 1);
                assert(q[i].len() == cs[i].len());
                lemma_read_at(p, x, po, z.reads, cs, 0, i);
                if z.reads[i] is Some {
                    reveal(slices_defined);
                    assert((p.exact)(po.in_slices[i]->Some_0[0], seq![seq![cs[i][0]]]) is Some);
                }
            }
        }
        lemma_reads_at(p, x, po, z.reads, cs, 0);
        assert(value_of_part::<A>(x, z, cs, 0) is Some);
        lemma_row_means::<O, A, G>(x.ops@, op, z.whole, cs);
    }
    reveal(part_implies_whole);
}

/// Part `k` is defined, and its value is `value_of_part`, in core's terms.
proof fn lemma_part_at<O: At<A, G> + At<Slice, S>, A: OpSpec, G, S>(
    x: SplitAxis,
    u: PartUseData,
    z: OpSplit,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        split_ops::<A>(x, u, z),
        fits_reads(x, z.reads, cs),
        0 <= k < x.parts@.len(),
        value_of_part::<A>(x, z, cs, k) is Some,
    ensures
        part_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, k),
        part_value(operator_semantics_of::<O>(x.ops@), u.den(), cs, k) == value_of_part::<A>(
            x,
            z,
            cs,
            k,
        )->0,
{
    let (p, po) = (operator_semantics_of::<O>(x.ops@), u.den());
    lemma_split_slices::<O, A, S>(x, u, z);
    lemma_reads_at(p, x, po, z.reads, cs, k);
    reveal(split_ops);
    assert(po.parts[k] == OpId(u.ops@[k] as nat));
    lemma_row_means::<O, A, G>(
        x.ops@,
        po.parts[k],
        (z.part)(x.width(k, z.w)),
        part_inputs(p, po, cs, k),
    );
}

/// The cuts by which the inputs are read all split the same axis, that of `out`.
proof fn lemma_split_axis<O: At<Slice, S>, A: Named, S>(
    x: SplitAxis,
    u: PartUseData,
    z: OpSplit,
    out: Cuts,
) -> (ins: Seq<Cuts>)
    requires
        x.wf(),
        ids_distinct::<O>(),
        split_ops::<A>(x, u, z),
        out.b == x.cuts(1, 1).b,
        u.den().out_slices is Some ==> takes_cuts(
            operator_semantics_of::<O>(x.ops@),
            u.den().out_slices->Some_0,
            out,
        ),
    ensures
        slices_ok(operator_semantics_of::<O>(x.ops@), u.den(), ins, out, out.b),
{
    let ins = Seq::new(
        z.reads.len(),
        |i: int|
            match z.reads[i] {
                Some(l) => x.cuts(l.0, l.1),
                None => out,
            },
    );
    lemma_split_slices::<O, A, S>(x, u, z);
    let (p, po) = (operator_semantics_of::<O>(x.ops@), u.den());
    assert(slices_ok(p, po, ins, out, out.b)) by {
        reveal(slices_take);
        assert forall|i: int|
            #![trigger ins[i]]
            0 <= i < ins.len() && po.in_slices[i] is Some implies ins[i].b == out.b && takes_cuts(
            p,
            po.in_slices[i]->Some_0,
            ins[i],
        ) by {
            assert(z.reads[i] is Some);
        }
        reveal(slices_ok);
    }
    ins
}

// ---------------------------------------------------------------- The rows of the partition table
/// **A split into runs of the result is exact**: core's statement for the partition.
pub proof fn lemma_cut_split<O: At<A, G> + At<Slice, S> + At<Concat, C>, A: OpSpec, G, S, C>(
    x: SplitAxis,
    u: PartUseData,
    z: OpSplit,
    places: nat,
)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        split_ops::<A>(x, u, z),
        outputs_ok(x, u, places, z.w),
        gives_cuts::<A>(x, z, places),
        part_fixes_shape::<A>(x, z),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let (p, po, op, c) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        x.cuts(places, z.w),
    );
    lemma_axis_cuts(x, places, z.w);
    assert(u.ops@.len() == x.parts@.len()) by {
        reveal(split_ops);
    }
    assert(parts_are_cuts_of(p, op, po, c)) by {
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies cuts_at(
            p,
            op,
            po,
            c,
            cs,
        ) by {
            assert(op_is::<A>(x.ops@, op, z.whole)) by {
                reveal(split_ops);
            }
            lemma_row_means::<O, A, G>(x.ops@, op, z.whole, cs);
            let y = A::exact(z.whole, cs)->0;
            reveal(gives_cuts);
            assert forall|k: int| 0 <= k < po.parts.len() implies #[trigger] part_defined(
                p,
                po,
                cs,
                k,
            ) && part_value(p, po, cs, k) == c.cut(y, k) by {
                assert(value_of_part::<A>(x, z, cs, k) == Some(c.cut(y, k)));
                lemma_part_at::<O, A, G, S>(x, u, z, cs, k);
            }
            lemma_cuts_at(p, op, po, c, cs, y);
        }
        reveal(parts_are_cuts_of);
    }
    lemma_first_part::<O, A, G, S>(x, u, z);
    assert(takes_cuts(p, po.out_slices->Some_0, c) && po.out_slices is Some) by {
        reveal(outputs_ok);
        lemma_slices_take::<O, S>(x, u.out_slices->Some_0.ops@, places, z.w);
    }
    let ins = lemma_split_axis::<O, A, S>(x, u, z, c);
    lemma_output_closes::<O, S, C>(x, u, places, z.w, ins);
}

/// The parts' values add up to the op's value, in core's terms.
proof fn lemma_sums_at<O: At<A, G> + At<Slice, S>, A: OpSpec, G, S>(
    x: SplitAxis,
    u: PartUseData,
    z: OpSplit,
    len: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        split_ops::<A>(x, u, z),
        gives_sums::<A>(x, z, len),
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
    ensures
        sums_at(operator_semantics_of::<O>(x.ops@), OpId(u.op as nat), u.den(), len, cs),
{
    let (p, po, op) = (operator_semantics_of::<O>(x.ops@), u.den(), OpId(u.op as nat));
    assert(u.ops@.len() == x.parts@.len() && op_is::<A>(x.ops@, op, z.whole)) by {
        reveal(split_ops);
    }
    lemma_row_means::<O, A, G>(x.ops@, op, z.whole, cs);
    reveal(gives_sums);
    let (y, n) = (A::exact(z.whole, cs)->0, x.parts@.len() as int);
    assert forall|k: int| 0 <= k < n implies #[trigger] part_defined(p, po, cs, k) && part_value(
        p,
        po,
        cs,
        k,
    ) == value_of_part::<A>(x, z, cs, k)->0 && part_value(p, po, cs, k).len() == len by {
        assert(value_of_part::<A>(x, z, cs, k) is Some);
        lemma_part_at::<O, A, G, S>(x, u, z, cs, k);
    }
    assert forall|i: int| 0 <= i < len implies #[trigger] y[i] == sum_range(
        |k: int| part_value(p, po, cs, k)[i],
        0,
        n,
    ) by {
        let f = |k: int| value_of_part::<A>(x, z, cs, k)->0[i];
        let g = |k: int| part_value(p, po, cs, k)[i];
        assert forall|k: int| 0 <= k < n implies #[trigger] f(k) == g(k) by {
            assert(part_defined(p, po, cs, k));
        }
        lemma_sum_range_ext(f, g, 0, n);
    }
    reveal(sums_at);
}

/// **A split into partial sums is exact**: core's statement for the partition. Its combine is a
/// sum, never a concatenation.
pub proof fn lemma_sum_split<O: At<A, G> + At<Slice, S> + At<Add, D>, A: OpSpec, G, S, D>(
    x: SplitAxis,
    u: PartUseData,
    z: OpSplit,
    len: nat,
)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        split_ops::<A>(x, u, z),
        u.out_slices is None,
        is_sum(x, OpId(u.combine as nat), len),
        gives_sums::<A>(x, z, len),
        part_fixes_shape::<A>(x, z),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let (p, po, op, any) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        x.cuts(1, 1),
    );
    lemma_axis_cuts(x, 1, 1);
    assert(u.ops@.len() == x.parts@.len() && op_is::<A>(x.ops@, op, z.whole)) by {
        reveal(split_ops);
    }
    lemma_sum_adds::<O, D>(x, po.combine, len);
    assert(parts_add_to(p, op, po, len)) by {
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies sums_at(
            p,
            op,
            po,
            len,
            cs,
        ) by {
            lemma_sums_at::<O, A, G, S>(x, u, z, len, cs);
        }
        reveal(parts_add_to);
    }
    lemma_reduction_exact(p, op, po, len);
    lemma_first_part::<O, A, G, S>(x, u, z);
    lemma_row_defined(p, op, po);
    let ins = lemma_split_axis::<O, A, S>(x, u, z, any);
    lemma_checked_runs(x.parts@, x.extent as nat);
    lemma_row_zero(p, po, u.axis.den(), ins, any, parts_den(u.parts@));
}

} // verus!
