//! The split of `coral/quant-mx` by groups. The numbers of a group share a scale, which comes from
//! the largest of them. A part that has whole groups finds the same scales. One that began inside a
//! group would find another, so every cut is between two groups.
use crate::refusal::V4Refusal;
#[cfg(verus_keep_ghost)]
use coral_rewrite_quant::blocks::{between_blocks, lemma_same_block};
use coral_rewrite_quant::law::{check_starts, QuantPartitionRefusal};
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::cuts::*;
use coral_rewrite_dense::partition::law::{check_outputs, units_per_position, PartitionRefusal};
use coral_rewrite_dense::partition::reads::*;
use coral_rewrite_dense::partition::small_ops::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_index_digits;
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{Concat, Slice};
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{lemma_by_row_len, single};
use coral_op_quant::mx::QuantMx;
#[cfg(verus_keep_ghost)]
use coral_op_quant::mx::{mx_row, mx_shaped};
use coral_graph_ir::data::PartUseData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::{ids_distinct, Named};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, At, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use vstd::prelude::*;

verus! {

/// What every part shares with the whole operator.
#[derive(Clone, Copy)]
pub struct Rounding {
    /// Numbers in a group.
    pub group: u64,
    /// The format's bits.
    pub bits: u64,
    /// The least scale, as the exponent below 0: no scale is less than `2^-least`.
    pub least: u64,
}

impl Rounding {
    /// The operator's words for `len` numbers.
    // verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
    pub open spec fn words(self, len: nat) -> Seq<nat> {
        seq![len, self.group as nat, self.bits as nat, self.least as nat]
    }

    /// The operator's split over `places` rows, with `w` numbers of a row in a unit of the axis. A
    /// part reads its run of every row.
    // verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
    pub open spec fn split(self, x: SplitAxis, places: nat, w: nat) -> OpSplit {
        OpSplit {
            whole: self.words(places * (x.extent as nat * w)),
            part: |m: nat| self.words(places * m),
            w,
            reads: seq![Some((places, w))],
        }
    }
}

/// The split's ops: the whole and every part round with the same words, each part reads its run of
/// every row, and every cut is between two groups.
#[verifier::opaque]
pub open spec fn rounding_ops(
    x: SplitAxis,
    u: PartUseData,
    z: Rounding,
    places: nat,
    w: nat,
) -> bool {
    &&& between_blocks(x.cuts(places, w), z.group as nat)
    &&& split_ops::<QuantMx>(x, u, z.split(x, places, w))
    &&& outputs_ok(x, u, places, w)
}

/// The partition is the split of a rounding. The result is what every part shares with the whole,
/// the number of rows, and the numbers of a row in a unit.
pub fn check_rounding(x: &SplitAxis, u: &PartUseData) -> (r: Result<
    (Rounding, u64, u64),
    V4Refusal,
>)
    requires
        x.wf(),
        x.extent > 0,
        u.axis is Output,
        u.op < x.ops@.len() && x.ops@[u.op as int].id@ == QuantMx::id(),
    ensures
        r matches Ok(z) ==> rounding_ops(*x, *u, z.0, z.1 as nat, z.2 as nat),
{
    let words = x.ops[u.op as usize].attributes.as_slice();
    if words.len() != 4 || words[1] == 0 {
        return Err(V4Refusal::Partition(PartitionRefusal::UnknownSplit));
    }
    let z = Rounding { group: words[1], bits: words[2], least: words[3] };
    let (places, w) = match units_per_position(x, u, words[0]) {
        Ok(v) => v,
        Err(e) => return Err(V4Refusal::Partition(e)),
    };
    let width = match product(x.extent, w) {
        Some(v) => v,
        None => return Err(V4Refusal::Partition(PartitionRefusal::TooLarge)),
    };
    // A row of the whole ends inside a group, so its last part would too.
    if width % z.group != 0 {
        return Err(V4Refusal::Together);
    }
    match check_starts(x, w, z.group) {
        Ok(()) => {},
        Err(QuantPartitionRefusal::CutsBlock(_)) => return Err(V4Refusal::Together),
        Err(_) => return Err(V4Refusal::Partition(PartitionRefusal::TooLarge)),
    }
    let ghost split = z.split(*x, places as nat, w as nat);
    let fits = |o: u64, m: u64| -> (r: bool)
        ensures
            r ==> op_is::<QuantMx>(x.ops@, OpId(o as nat), (split.part)(m as nat)),
        {
            match product(places, m) {
                Some(len) => {
                    let part = [len, z.group, z.bits, z.least];
                    assert(attr_words(part@) =~= z.words(places as nat * m as nat));
                    check_op_is::<QuantMx>(x.ops, o, &part)
                },
                None => false,
            }
        };
    if !check_parts::<QuantMx, _>(x, u, w, fits, Ghost(split.part)) {
        return Err(V4Refusal::Partition(PartitionRefusal::PartOp));
    }
    let reads = [Some((places, w))];
    if let Err(e) = check_reads(x, u, &reads) {
        return Err(V4Refusal::Partition(e));
    }
    if let Err(e) = check_outputs(x, u, places, w) {
        return Err(V4Refusal::Partition(e));
    }
    proof {
        assert(reads_den(reads@) =~= split.reads);
        assert(attr_words(words@) =~= z.words(words@[0] as nat));
        assert(between_blocks(x.cuts(places as nat, w as nat), z.group as nat));
        reveal(split_ops);
        reveal(rounding_ops);
    }
    Ok((z, places, w))
}

/// The operator's value for one tensor.
proof fn lemma_rounded(z: Rounding, t: Tensor)
    ensures
        QuantMx::exact(z.words(t.len()), seq![seq![t]]) == Some(
            mx_row(t, z.group as nat, z.bits as nat, z.least as nat),
        ),
{
    reveal(mx_shaped);
}

/// **Each part, rounded by itself, is the same cut of the rows rounded whole**, number for number.
proof fn lemma_rounded_part(c: Cuts, z: Rounding, t: Tensor, k: int)
    requires
        c.wf(),
        0 <= k < c.n(),
        t.len() == c.rows * c.width(),
        between_blocks(c, z.group as nat),
    ensures
        c.cut(t, k).len() == c.rows * c.part_width(k),
        mx_row(c.cut(t, k), z.group as nat, z.bits as nat, z.least as nat) == c.cut(
            mx_row(t, z.group as nat, z.bits as nat, z.least as nat),
            k,
        ),
{
    let (v, part, g) = (c.part_width(k), c.cut(t, k), z.group as nat);
    let (y, s) = (
        mx_row(t, g, z.bits as nat, z.least as nat),
        mx_row(part, g, z.bits as nat, z.least as nat),
    );
    lemma_by_row_len(c.rows, v, |r: nat| c.piece(t, k, r));
    lemma_by_row_len(c.rows, v, |r: nat| c.piece(y, k, r));
    assert(g > 0) by {
        reveal(between_blocks);
    }
    assert forall|i: int| 0 <= i < s.len() implies s[i] == c.cut(y, k)[i] by {
        lemma_index_digits(i as nat, c.rows, v);
        let (r, j) = (i as nat / v, i as nat % v);
        lemma_cut_entry(c, t, k, r, j);
        lemma_cut_entry(c, y, k, r, j);
        lemma_same_block(c, t, k, r, j, g);
    }
    assert(s =~= c.cut(y, k));
}

/// **A part, given its run of every row, gives that run of the rows rounded whole.**
proof fn lemma_rounding_cuts(x: SplitAxis, z: Rounding, places: nat, w: nat)
    requires
        x.wf(),
        between_blocks(x.cuts(places, w), z.group as nat),
    ensures
        gives_cuts::<QuantMx>(x, z.split(x, places, w), places),
        part_fixes_shape::<QuantMx>(x, z.split(x, places, w)),
{
    let (s, c, len) = (z.split(x, places, w), x.cuts(places, w), places * (x.extent as nat * w));
    lemma_axis_cuts(x, places, w);
    assert forall|cs: Seq<Seq<Tensor>>|
        fits_reads(x, s.reads, cs) == (single(cs, 1) && cs[0][0].len() == len) by {
        reveal(fits_reads);
        if single(cs, 1) && cs[0][0].len() == len {
            assert forall|i: int| 0 <= i < s.reads.len() && s.reads[i] is Some implies (
            #[trigger] cs[i])[0].len() == s.reads[i]->Some_0.0 * (x.extent as nat
                * s.reads[i]->Some_0.1) by {}
        } else if fits_reads(x, s.reads, cs) {
            assert(cs[0][0].len() == s.reads[0]->Some_0.0 * (x.extent as nat
                * s.reads[0]->Some_0.1));
        }
    }
    assert forall|n: nat, cs: Seq<Seq<Tensor>>|
        (#[trigger] QuantMx::exact(z.words(n), cs) is Some) == (single(cs, 1) && cs[0][0].len()
            == n) by {
        reveal(mx_shaped);
        reveal(single);
    }
    assert(gives_cuts::<QuantMx>(x, s, places)) by {
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger] QuantMx::exact(s.whole, cs) is Some implies {
            &&& fits_reads(x, s.reads, cs)
            &&& QuantMx::exact(s.whole, cs)->0.len() == places * (x.extent as nat * s.w)
            &&& forall|k: int|
                0 <= k < x.parts@.len() ==> #[trigger] value_of_part::<QuantMx>(x, s, cs, k)
                    == Some(x.cuts(places, s.w).cut(QuantMx::exact(s.whole, cs)->0, k))
        } by {
            assert(QuantMx::exact(z.words(len), cs) is Some);
            let t = cs[0][0];
            assert(cs =~= seq![seq![t]]) by {
                reveal(single);
                assert(cs[0] =~= seq![t]);
            }
            lemma_rounded(z, t);
            assert forall|k: int| 0 <= k < x.parts@.len() implies #[trigger] value_of_part::<
                QuantMx,
            >(x, s, cs, k) == Some(x.cuts(places, s.w).cut(QuantMx::exact(s.whole, cs)->0, k)) by {
                assert(read_ins(x, s.reads, cs, k) =~= seq![seq![c.cut(t, k)]]);
                assert(c.part_width(k) == x.width(k, w));
                lemma_rounded_part(c, z, t, k);
                lemma_rounded(z, c.cut(t, k));
            }
        }
        reveal(gives_cuts);
    }
    assert(part_fixes_shape::<QuantMx>(x, s)) by {
        assert forall|ins: Seq<Seq<Tensor>>| #[trigger]
            QuantMx::exact((s.part)(x.width(0, s.w)), ins) is Some implies single(
            ins,
            s.reads.len(),
        ) by {
            assert(QuantMx::exact(z.words(places * x.width(0, w)), ins) is Some);
        }
        assert forall|cs: Seq<Seq<Tensor>>|
            fits_reads(x, s.reads, cs) && #[trigger] value_of_part::<QuantMx>(
                x,
                s,
                cs,
                0,
            ) is Some implies QuantMx::exact(s.whole, cs) is Some by {
            assert((QuantMx::exact(z.words(len), cs) is Some) == (single(cs, 1) && cs[0][0].len()
                == len));
        }
        reveal(part_fixes_shape);
    }
}

/// **The split of a rounding between groups is exact**: core's statement for the partition.
pub proof fn lemma_rounding_split<O: At<QuantMx, Q> + At<Slice, S> + At<Concat, C>, Q, S, C>(
    x: SplitAxis,
    u: PartUseData,
    z: Rounding,
    places: nat,
    w: nat,
)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        rounding_ops(x, u, z, places, w),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    reveal(rounding_ops);
    lemma_rounding_cuts(x, z, places, w);
    lemma_cut_split::<O, QuantMx, Q, S, C>(x, u, z.split(x, places, w), places);
}

} // verus!
