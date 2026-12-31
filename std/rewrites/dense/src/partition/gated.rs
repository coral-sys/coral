//! The split of a gated product by columns. Such an op works entry by entry on a gate and a value
//! ([`Pairwise`]), so a part reads its run of both inputs. Which activation the gate goes through
//! plays no part in the proof.
#[cfg(verus_keep_ghost)]
use crate::partition::cuts::*;
use crate::partition::small_ops::*;
#[cfg(verus_keep_ghost)]
use crate::partition::runs::*;
use coral_op_dense::activation::GatedSilu;
#[cfg(verus_keep_ghost)]
use coral_op_dense::activation::{gated, gated_silu_exact};
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{Concat, Slice};
#[cfg(verus_keep_ghost)]
use coral_op_dense::gated::{gated_gelu_tanh_exact, gelu_tanh};
use coral_op_dense::gated::GatedGeluTanh;
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{lemma_by_row_len, single};
use coral_graph_ir::data::PartUseData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{opt_ops, ops_den};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::At;
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use vstd::prelude::*;

verus! {

/// An op that works element by element on a gate and a value of the same length. Its words are the
/// length and the number format.
pub trait Pairwise: OpSpec {
    /// One element of the result, from the same element of the gate and of the value.
    spec fn entry() -> spec_fn(real, real) -> real;

    /// The op's value is that function of its two inputs, element by element.
    proof fn lemma_entries(len: nat, f: nat, ins: Seq<Seq<Tensor>>)
        ensures
            Self::exact(seq![len, f], ins) == if single(ins, 2) && ins[0][0].len() == len
                && ins[1][0].len() == len {
                Some(entrywise(Self::entry(), ins[0][0], ins[1][0]))
            } else {
                None
            },
    ;
}

impl Pairwise for GatedSilu {
    open spec fn entry() -> spec_fn(real, real) -> real {
        |g: real, u: real| gated(g, u)
    }

    proof fn lemma_entries(len: nat, f: nat, ins: Seq<Seq<Tensor>>) {
        if gated_silu_exact(seq![len, f], ins) is Some {
            assert(gated_silu_exact(seq![len, f], ins)->Some_0 =~= entrywise(
                Self::entry(),
                ins[0][0],
                ins[1][0],
            ));
        }
    }
}

impl Pairwise for GatedGeluTanh {
    open spec fn entry() -> spec_fn(real, real) -> real {
        |g: real, u: real| gelu_tanh(g) * u
    }

    proof fn lemma_entries(len: nat, f: nat, ins: Seq<Seq<Tensor>>) {
        if gated_gelu_tanh_exact(seq![len, f], ins) is Some {
            assert(gated_gelu_tanh_exact(seq![len, f], ins)->Some_0 =~= entrywise(
                Self::entry(),
                ins[0][0],
                ins[1][0],
            ));
        }
    }
}

/// Op `o` is a gated product of `len` entries, in some number format.
#[verifier::opaque]
pub open spec fn is_gated<A: Pairwise>(x: SplitAxis, o: OpId, len: nat) -> bool {
    exists|f: nat| op_is::<A>(x.ops@, o, #[trigger] seq![len, f])
}

/// Checks that op `o` is a gated product of `len` entries.
pub fn check_gated<A: Pairwise>(x: &SplitAxis, o: u64, len: u64) -> (r: bool)
    ensures
        r ==> is_gated::<A>(*x, OpId(o as nat), len as nat),
{
    proof {
        reveal(is_gated);
    }
    let f = word_of(x.ops, o, 1);
    let words = [len, f];
    let r = check_op_is::<A>(x.ops, o, &words);
    assert(attr_words(words@) =~= seq![len as nat, f as nat]);
    r
}

/// What an op that `is_gated` computes.
proof fn lemma_gated_means<O: At<A, G>, A: Pairwise, G>(
    x: SplitAxis,
    o: OpId,
    len: nat,
    ins: Seq<Seq<Tensor>>,
)
    requires
        ids_distinct::<O>(),
        is_gated::<A>(x, o, len),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(o, ins) == if single(ins, 2) && ins[0][0].len()
            == len && ins[1][0].len() == len {
            Some(entrywise(A::entry(), ins[0][0], ins[1][0]))
        } else {
            None
        },
{
    reveal(is_gated);
    let f = choose|f: nat| op_is::<A>(x.ops@, o, #[trigger] seq![len, f]);
    lemma_row_means::<O, A, G>(x.ops@, o, seq![len, f], ins);
    A::lemma_entries(len, f, ins);
}

/// The ops of the split: each part is a gated product of its run of both inputs. The values have
/// `places` rows, in units of `w` entries.
#[verifier::opaque]
pub open spec fn gated_ops<A: Pairwise>(x: SplitAxis, u: PartUseData, places: nat, w: nat) -> bool {
    &&& is_gated::<A>(x, OpId(u.op as nat), places * (x.extent as nat * w))
    &&& u.ops@.len() == x.parts@.len()
    &&& forall|k: int|
        0 <= k < u.ops@.len() ==> is_gated::<A>(
            x,
            OpId(#[trigger] u.ops@[k] as nat),
            places * x.width(k, w),
        )
    &&& u.in_slices@.len() == 2
    &&& u.in_slices@[0] matches Some(l) && slices_are(x, l.ops@, places, w)
    &&& u.in_slices@[1] matches Some(l) && slices_are(x, l.ops@, places, w)
}

/// Checks that every part is a gated product of its own run.
pub fn check_gated_parts<A: Pairwise>(x: &SplitAxis, u: &PartUseData, places: u64, w: u64) -> (r:
    bool)
    requires
        x.wf(),
    ensures
        r ==> u.ops@.len() == x.parts@.len() && forall|k: int|
            0 <= k < u.ops@.len() ==> is_gated::<A>(
                *x,
                OpId(#[trigger] u.ops@[k] as nat),
                places as nat * x.width(k, w as nat),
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
                0 <= i < k ==> is_gated::<A>(
                    *x,
                    OpId(#[trigger] u.ops@[i] as nat),
                    places as nat * x.width(i, w as nat),
                ),
        decreases m - k,
    {
        let n = match x.run(k, w) {
            Some((_, n)) => n,
            None => return false,
        };
        let len = match product(places, n) {
            Some(v) => v,
            None => return false,
        };
        if !check_gated::<A>(x, u.ops[k], len) {
            return false;
        }
        k += 1;
    }
    true
}

/// What part `k` reads, and that its slices are defined.
proof fn lemma_gated_reads(
    p: OperatorSemantics,
    u: PartUseData,
    c: Cuts,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        single(cs, 2) && cs[0][0].len() == c.rows * c.width() && cs[1][0].len() == c.rows
            * c.width(),
        0 <= k < c.n(),
        u.in_slices@.len() == 2,
        u.in_slices@[0] matches Some(l) && takes_cuts(p, ops_den(l.ops@), c),
        u.in_slices@[1] matches Some(l) && takes_cuts(p, ops_den(l.ops@), c),
    ensures
        slices_defined(p, u.den(), cs, k),
        part_inputs(p, u.den(), cs, k) == seq![seq![c.cut(cs[0][0], k)], seq![c.cut(cs[1][0], k)]],
        single(part_inputs(p, u.den(), cs, k), 2),
{
    reveal(slices_defined);
    let po = u.den();
    reveal(single);
    assert(po.in_slices[0] == opt_ops(u.in_slices@[0]) && po.in_slices[1] == opt_ops(
        u.in_slices@[1],
    ));
    lemma_part_reads(p, po, cs, k, 0, c);
    lemma_part_reads(p, po, cs, k, 1, c);
    assert(cs[0] =~= seq![cs[0][0]] && cs[1] =~= seq![cs[1][0]]);
    assert(part_inputs(p, po, cs, k) =~= seq![seq![c.cut(cs[0][0], k)], seq![c.cut(cs[1][0], k)]]);
}

/// The split at one input: every part's value is its cut of the whole's.
proof fn lemma_gated_at<O: At<A, G> + At<Slice, S>, A: Pairwise, G, S>(
    x: SplitAxis,
    u: PartUseData,
    places: nat,
    w: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        gated_ops::<A>(x, u, places, w),
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
    ensures
        cuts_at(
            operator_semantics_of::<O>(x.ops@),
            OpId(u.op as nat),
            u.den(),
            x.cuts(places, w),
            cs,
        ),
{
    reveal(cuts_at);
    let (p, po, c) = (operator_semantics_of::<O>(x.ops@), u.den(), x.cuts(places, w));
    reveal(gated_ops);
    lemma_axis_cuts(x, places, w);
    lemma_gated_means::<O, A, G>(x, OpId(u.op as nat), places * c.width(), cs);
    let (a, b) = (cs[0][0], cs[1][0]);
    lemma_slices_take::<O, S>(x, u.in_slices@[0]->Some_0.ops@, places, w);
    lemma_slices_take::<O, S>(x, u.in_slices@[1]->Some_0.ops@, places, w);
    assert forall|k: int| 0 <= k < po.parts.len() implies #[trigger] part_defined(p, po, cs, k)
        && part_value(p, po, cs, k) == c.cut(entrywise(A::entry(), a, b), k) by {
        lemma_gated_reads(p, u, c, cs, k);
        assert(po.parts[k] == OpId(u.ops@[k] as nat));
        assert(c.part_width(k) == x.width(k, w));
        lemma_by_row_len(places, c.part_width(k), |r: nat| c.piece(a, k, r));
        lemma_by_row_len(places, c.part_width(k), |r: nat| c.piece(b, k, r));
        lemma_gated_means::<O, A, G>(
            x,
            po.parts[k],
            places * x.width(k, w),
            part_inputs(p, po, cs, k),
        );
        lemma_entrywise_part(c, A::entry(), a, b, k);
    }
}

/// Wherever part 0 is defined, the whole product is.
proof fn lemma_gated_whole<O: At<A, G> + At<Slice, S>, A: Pairwise, G, S>(
    x: SplitAxis,
    u: PartUseData,
    places: nat,
    w: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        gated_ops::<A>(x, u, places, w),
        part_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, 0),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
{
    reveal(slices_defined);
    let (p, po, c) = (operator_semantics_of::<O>(x.ops@), u.den(), x.cuts(places, w));
    reveal(single);
    reveal(gated_ops);
    lemma_axis_cuts(x, places, w);
    lemma_slices_take::<O, S>(x, u.in_slices@[0]->Some_0.ops@, places, w);
    lemma_slices_take::<O, S>(x, u.in_slices@[1]->Some_0.ops@, places, w);
    assert(po.in_slices[0] == opt_ops(u.in_slices@[0]) && po.in_slices[1] == opt_ops(
        u.in_slices@[1],
    ));
    let q = part_inputs(p, po, cs, 0);
    assert(po.parts[0] == OpId(u.ops@[0] as nat));
    lemma_gated_means::<O, A, G>(x, po.parts[0], places * x.width(0, w), q);
    assert(q[0].len() == cs[0].len() && q[1].len() == cs[1].len());
    assert(cs[0].len() == 1 && cs[1].len() == 1) by {
        assert(q[0].len() == 1 && q[1].len() == 1);
    }
    lemma_part_reads(p, po, cs, 0, 0, c);
    lemma_part_reads(p, po, cs, 0, 1, c);
    assert((p.exact)(po.in_slices[0]->Some_0[0], seq![seq![cs[0][0]]]) is Some);
    assert((p.exact)(po.in_slices[1]->Some_0[0], seq![seq![cs[1][0]]]) is Some);
    lemma_gated_means::<O, A, G>(x, OpId(u.op as nat), places * c.width(), cs);
}

/// **The split of a gated product is exact**: core's statement for the partition.
pub proof fn lemma_gated_split<O: At<A, G> + At<Slice, S> + At<Concat, C>, A: Pairwise, G, S, C>(
    x: SplitAxis,
    u: PartUseData,
    places: nat,
    w: nat,
)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        gated_ops::<A>(x, u, places, w),
        outputs_ok(x, u, places, w),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let (p, po, op, c) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        x.cuts(places, w),
    );
    assert(u.ops@.len() == x.parts@.len()) by {
        reveal(gated_ops);
    }
    assert(parts_are_cuts_of(p, op, po, c)) by {
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies cuts_at(
            p,
            op,
            po,
            c,
            cs,
        ) by {
            lemma_gated_at::<O, A, G, S>(x, u, places, w, cs);
        }
        reveal(parts_are_cuts_of);
    }
    assert(part_implies_whole(p, op, po)) by {
        assert forall|cs: Seq<Seq<Tensor>>|
            #![trigger (p.exact)(op, cs)]
            part_defined(p, po, cs, 0) implies (p.exact)(op, cs) is Some by {
            lemma_gated_whole::<O, A, G, S>(x, u, places, w, cs);
        }
        reveal(part_implies_whole);
    }
    assert(slices_ok(p, po, seq![c, c], c, c.b)) by {
        reveal(gated_ops);
        reveal(outputs_ok);
        lemma_slices_take::<O, S>(x, u.in_slices@[0]->Some_0.ops@, places, w);
        lemma_slices_take::<O, S>(x, u.in_slices@[1]->Some_0.ops@, places, w);
        lemma_slices_take::<O, S>(x, u.out_slices->Some_0.ops@, places, w);
        assert(po.in_slices[0] == opt_ops(u.in_slices@[0]) && po.in_slices[1] == opt_ops(
            u.in_slices@[1],
        ));
        reveal(slices_ok);
    }
    lemma_output_closes::<O, S, C>(x, u, places, w, seq![c, c]);
}

} // verus!
