//! `coral/attention-scaled`: attention whose scores are divided by the root of a number from the
//! model's configuration, not by the root of the head's size.
use crate::attention::Attend;
#[cfg(verus_keep_ghost)]
use crate::attention::{
    all_see, attention_exact, attention_fits, attention_wf, examples::*, members, scores,
};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::unlimited;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, members_have, one_each};
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::{lemma_real_mul_assoc, lemma_real_mul_comm, lemma_real_mul_left_comm},
    linalg::{lemma_xdot, xdot},
    real::{lemma_root, lemma_root_exists, lemma_square, root},
    sum::lemma_sum_range_scale,
    vector::{lemma_quotient_multiple, lemma_quotient_times},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// `coral/attention-scaled`. The words and inputs of `coral/attention`, and one more word, the
/// divisor `d`: each score is the dot product over the root of `d` (Gemma 3 27B: 168, with heads of
/// 128). A divisor equal to the head's size is refused, since that is `coral/attention`.
///
/// It is defined as `coral/attention` of the queries times `sqrt(dim) / sqrt(d)`.
/// `lemma_scores_divided` proves that each score is then the dot product over `sqrt(d)`.
pub struct AttendScaled;

/// The queries times `sqrt(dim) / sqrt(divisor)`.
// verus-lint: allow(no-new-open-spec): the one difference between `attention-scaled` and `attention`
pub open spec fn rescaled(q: Tensor, dim: nat, divisor: nat) -> Tensor {
    Seq::new(
        q.len(),
        |i: int| q[i] * (root(2, dim as real)->Some_0 / root(2, divisor as real)->Some_0),
    )
}

/// The inputs with their queries rescaled.
// verus-lint: allow(no-new-open-spec): the meaning of `attention-scaled`
pub open spec fn rescaled_inputs(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Seq<Seq<Tensor>> {
    Seq::new(
        ins.len(),
        |i: int|
            if i == 0 {
                ins[0].map_values(|q: Tensor| rescaled(q, w[3], w[8]))
            } else {
                ins[i]
            },
    )
}

/// The value of `attention-scaled`.
// verus-lint: allow(no-new-open-spec): the meaning of `attention-scaled`
pub open spec fn attention_scaled_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    attention_exact(w.subrange(0, 8), rescaled_inputs(w, ins))
}

/// The square root of a whole number that is not 0 exists and is positive.
proof fn lemma_positive_root(n: nat)
    requires
        n >= 1,
    ensures
        root(2, n as real) is Some,
        root(2, n as real)->Some_0 > 0real,
{
    lemma_root_exists(n as real);
    let r = root(2, n as real)->Some_0;
    lemma_root(2, n as real, r);
    lemma_square(r);
    assert(0real * 0real == 0real);
}

/// **Each score is the dot product over the root of the divisor**, whatever the head's size is.
pub proof fn lemma_scores_divided(q: Tensor, keys: Seq<Tensor>, divisor: nat, j: int)
    requires
        q.len() >= 1,
        divisor >= 1,
        0 <= j < keys.len(),
    ensures
        scores(rescaled(q, q.len(), divisor), keys)[j] == xdot(q, keys[j]) / root(
            2,
            divisor as real,
        )->Some_0,
{
    lemma_positive_root(q.len());
    lemma_positive_root(divisor);
    let (a, b) = (root(2, q.len() as real)->Some_0, root(2, divisor as real)->Some_0);
    let (r, k, c) = (rescaled(q, q.len(), divisor), keys[j], a / b);
    let (f, g) = (|i: int| q[i] * k[i], |i: int| r[i] * k[i]);
    lemma_xdot(q, k);
    lemma_xdot(r, k);
    assert forall|i: int| 0 <= i < q.len() implies #[trigger] g(i) == c * f(i) by {
        let (x, y) = (q[i], k[i]);
        lemma_real_mul_comm(x, c);
        lemma_real_mul_assoc(c, x, y);
    }
    lemma_sum_range_scale(f, g, c, 0, q.len() as int);
    let (s, u) = (xdot(q, k), xdot(q, k) / b);
    lemma_quotient_times(a, b);
    lemma_quotient_times(s, b);
    lemma_real_mul_left_comm(c, u, b);
    assert(c * s == u * a);
    lemma_quotient_multiple(u, a);
}

/// Rescaling the queries does not take the value away: whether attention has one does not depend on
/// the queries' elements.
proof fn lemma_any_queries(w: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        w.len() == 9,
        attention_exact(w.subrange(0, 8), ins) is Some,
    ensures
        attention_scaled_exact(w, ins) is Some,
{
    reveal(attention_exact);
    reveal(attention_fits);
    reveal(members);
    let other = rescaled_inputs(w, ins);
    assert(other.len() == ins.len() && other[0].len() == ins[0].len());
    assert(forall|i: int| 1 <= i < ins.len() ==> other[i] == ins[i]);
}

/// Rescaled inputs have the lengths of the inputs.
proof fn lemma_same_lengths(w: Seq<nat>, ins: Seq<Seq<Tensor>>, lens: Seq<u64>)
    requires
        members_have(ins, lens),
    ensures
        members_have(rescaled_inputs(w, ins), lens),
{
    reveal(members_have);
}

/// What `attention` promises of the length of its results holds for `attention-scaled` too: every
/// result has `k` elements, and some inputs of the lengths `lens` have a result.
proof fn lemma_scaled_length(w: Seq<nat>, lens: Seq<u64>, k: u64)
    requires
        w.len() == 9,
        forall|ins: Seq<Seq<Tensor>>|
            members_have(ins, lens) && #[trigger] Attend::exact(w.subrange(0, 8), ins) is Some
                ==> Attend::exact(w.subrange(0, 8), ins)->0.len() == k,
        exists|ins: Seq<Seq<Tensor>>| #[trigger]
            one_each(ins, lens) && (Attend::exact(w.subrange(0, 8), ins) matches Some(t) && t.len()
                == k),
    ensures
        forall|ins: Seq<Seq<Tensor>>|
            members_have(ins, lens) && #[trigger] AttendScaled::exact(w, ins) is Some
                ==> AttendScaled::exact(w, ins)->0.len() == k,
        exists|ins: Seq<Seq<Tensor>>| #[trigger]
            one_each(ins, lens) && (AttendScaled::exact(w, ins) matches Some(t) && t.len() == k),
{
    assert forall|ins: Seq<Seq<Tensor>>|
        members_have(ins, lens) && #[trigger] AttendScaled::exact(
            w,
            ins,
        ) is Some implies AttendScaled::exact(w, ins)->0.len() == k by {
        lemma_same_lengths(w, ins, lens);
        assert(Attend::exact(w.subrange(0, 8), rescaled_inputs(w, ins)) is Some);
    }
    let ins = choose|ins: Seq<Seq<Tensor>>| #[trigger]
        one_each(ins, lens) && (Attend::exact(w.subrange(0, 8), ins) matches Some(t) && t.len()
            == k);
    lemma_any_queries(w, ins);
    assert(members_have(ins, lens)) by {
        reveal(members_have);
        reveal(one_each);
    }
    assert(AttendScaled::exact(w, ins) is Some);
}

/// The first eight words, those of `coral/attention`, are the same before and after the conversion
/// by `attr_words`.
proof fn lemma_head_words(w: Seq<u64>)
    requires
        w.len() == 9,
    ensures
        attr_words(w.subrange(0, 8)) == attr_words(w).subrange(0, 8),
{
    assert(attr_words(w.subrange(0, 8)) =~= attr_words(w).subrange(0, 8));
}

impl Named for AttendScaled {
    open spec fn id() -> Seq<char> {
        "coral/attention-scaled"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/attention-scaled"
    }
}

impl OpSpec for AttendScaled {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(3), Some(PortBound::Unlimited))
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(3), Some(PortBound::Unlimited))
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Rounded
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Rounded)
    }

    fn may_hand_on(_w: &[u64]) -> (r: bool) {
        false
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xb9,
            0xb1,
            0x46,
            0x7b,
            0x34,
            0x06,
            0xc4,
            0x2e,
            0xb2,
            0x22,
            0x0a,
            0xc6,
            0x97,
            0x28,
            0x7d,
            0x06,
            0xaa,
            0xfe,
            0xa7,
            0xc1,
            0xd6,
            0x05,
            0x70,
            0xd3,
            0x9a,
            0x62,
            0x21,
            0x11,
            0x93,
            0x1d,
            0x26,
            0x59,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 9 && attention_wf(w.subrange(0, 8)) && w[8] >= 1 && w[8] != w[3]
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        attention_scaled_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if w.len() != 9 {
            return None;
        }
        let head = slice_subrange(w, 0, 8);
        let n = Attend::out_len(head, lens);
        proof {
            lemma_head_words(w@);
            if let Some(k) = n {
                lemma_scaled_length(attr_words(w@), lens@, k);
            }
        }
        n
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() != 9 || w[8] < 1 || w[8] == w[3] {
            return None;
        }
        proof {
            lemma_head_words(w@);
        }
        Attend::check(slice_subrange(w, 0, 8))
    }
}

/// With no inputs at all there is no value, as in `attention`.
pub proof fn example_no_inputs(w: Seq<nat>)
    ensures
        AttendScaled::exact(w, Seq::empty()) is None,
{
    reveal(attention_exact);
    reveal(attention_fits);
    assert(rescaled_inputs(w, Seq::empty()).len() == 0);
}

/// **The divisor is used, not the head's size**: in `example_attention_scale` the query is
/// `[1, 0, 0, 0]` and the root of the head's size is 2. Here the divisor is 1, so a query of
/// `[1/2, 0, 0, 0]` gives the same scores, and the same result.
pub proof fn example_attention_scaled()
    ensures
        AttendScaled::exact(
            seq![1, 1, 1, 4, 0, 0, 0, 0, 1],
            seq![
                seq![seq![1real / 2real, 0real, 0real, 0real]],
                seq![seq![2real, 0real, 0real, 0real], seq![0real, 0real, 0real, 0real]],
                seq![seq![1real, 1real, 1real, 1real], seq![0real, 0real, 0real, 0real]],
            ],
        ) == Some(Seq::new(4, |e: int| share_of_one())),
{
    let w = seq![1nat, 1nat, 1nat, 4nat, 0nat, 0nat, 0nat, 0nat, 1nat];
    let (q, a, o) = (
        seq![1real / 2real, 0real, 0real, 0real],
        seq![2real, 0real, 0real, 0real],
        seq![0real, 0real, 0real, 0real],
    );
    let (keys, values) = (seq![a, o], seq![seq![1real, 1real, 1real, 1real], o]);
    let ins = seq![seq![q], keys, values];
    lemma_square(2real);
    lemma_square(1real);
    assert(2real * 2real == 4real && 1real * 1real == 1real && 1real / 2real * (2real / 1real)
        == 1real && 0real * (2real / 1real) == 0real) by (compute);
    lemma_root(2, 4real, 2real);
    lemma_root(2, 1real, 1real);
    assert(rescaled(q, 4, 1) =~= seq![1real, 0real, 0real, 0real]);
    assert(rescaled_inputs(w, ins)[0] =~= seq![seq![1real, 0real, 0real, 0real]]);
    assert(rescaled_inputs(w, ins)[1] == keys && rescaled_inputs(w, ins)[2] == values);
    assert(rescaled_inputs(w, ins) =~= seq![seq![seq![1real, 0real, 0real, 0real]], keys, values]);
    assert(w.subrange(0, 8) =~= seq![1nat, 1nat, 1nat, 4nat, 0nat, 0nat, 0nat, 0nat]);
    example_attention_scale();
}

} // verus!
