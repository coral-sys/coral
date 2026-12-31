//! Latent attention: the KV cache holds one short vector per token, the latent, and one weight
//! computes every head's key and value from it.
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::attention::members;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::row,
    linalg::{xdot, xmv},
    real::{lemma_root_exists, root},
    sum::sum_range,
    vector::softmax,
};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::unlimited;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

pub mod examples;

verus! {

/// `coral/mla-attend-latent`. Words: places, heads, nope, rope, latent, value, gain as numerator
/// and denominator, format. Inputs, in order:
/// - the queries' part without position, `places` rows of `heads` heads of `nope`;
/// - their part with position, `places` rows of `heads` heads of `rope`, already rotated;
/// - the weight as checkpoints store it, `heads * (nope + value)` rows of `latent`: each head's
///   `nope` key rows, then its `value` value rows;
/// - the latents, one member per step, each `places` rows of `latent`, normalized;
/// - the keys' part with position, one member per step, each `places` rows of `rope`, already
///   rotated: all heads share it.
///
/// The key places are the places of all members in order. The queries are the last member's places,
/// and each sees the key places up to and including its own. The result has `places` rows of
/// `heads` heads of `value`. The meaning follows the order of the authors' code: the weight
/// computes the keys and values, then the heads attend. A kernel that applies the weight to the
/// query instead gives the same real numbers, so it is held to this operator as well.
///
/// The gain is a fraction of two words because the authors' code computes it with a logarithm: the
/// words hold the number that this code computes, so its rounding is part of the meaning.
pub struct AttendLatent;

/// The words, read by name.
pub ghost struct LatentHeads {
    /// Rows per member.
    pub places: nat,
    /// Heads.
    pub heads: nat,
    /// Entries of a head's query and key without position.
    pub nope: nat,
    /// Entries of a head's query and key with position.
    pub rope: nat,
    /// Entries of a latent.
    pub latent: nat,
    /// Entries of a head's value.
    pub value: nat,
    /// The gain: the scores are multiplied by its square.
    pub gain: real,
}

/// The sizes and the gain that the words give.
// verus-lint: allow(no-new-open-spec): the words by name
pub open spec fn latent_heads_of(w: Seq<nat>) -> LatentHeads {
    LatentHeads {
        places: w[0],
        heads: w[1],
        nope: w[2],
        rope: w[3],
        latent: w[4],
        value: w[5],
        gain: w[6] as real / w[7] as real,
    }
}

/// The row of key place `t`, `width` long, from members of `places` rows each.
// verus-lint: allow(no-new-open-spec): an input by its key places
pub open spec fn place_row(x: Seq<Tensor>, places: nat, width: nat, t: nat) -> Tensor {
    row(x[t as int / places as int], width, (t as int % places as int) as nat)
}

/// What the weight computes from the latent `c` for head `h`: the `nope` entries of its key without
/// position, then the `value` entries of its value.
#[verifier::opaque]
pub open spec fn key_value(z: LatentHeads, weight: Tensor, c: Tensor, h: nat) -> Tensor {
    row(xmv(weight, z.heads * (z.nope + z.value), z.latent, c), z.nope + z.value, h)
}

/// One head's score of one key place: the sum of the dot products of both parts, times the square
/// of the gain, over the square root of the size of both parts together. `kv` is the head's key
/// without position and its value there, `k` the key's part with position.
// verus-lint: allow(no-new-open-spec): the meaning of `mla-attend-latent` at one key place
pub open spec fn latent_score(
    z: LatentHeads,
    qn: Tensor,
    qr: Tensor,
    kv: Tensor,
    k: Tensor,
) -> real {
    (xdot(qn, kv.take(z.nope as int)) + xdot(qr, k)) * (z.gain * z.gain) / root(
        2,
        (z.nope + z.rope) as real,
    )->Some_0
}

/// **One head**: the values, weighted by the softmax of the scores.
#[verifier::opaque]
pub open spec fn attend_latent_head(
    z: LatentHeads,
    qn: Tensor,
    qr: Tensor,
    kvs: Seq<Tensor>,
    ks: Seq<Tensor>,
) -> Tensor {
    let p = softmax(Seq::new(kvs.len(), |j: int| latent_score(z, qn, qr, kvs[j], ks[j])));
    Seq::new(z.value, |e: int| sum_range(|j: int| p[j] * kvs[j][z.nope + e], 0, kvs.len() as int))
}

/// How many key places the query at place `p` of the last of `m` members sees: all up to and
/// including its own.
// verus-lint: allow(no-new-open-spec): the causal mask of `mla-attend-latent`
pub open spec fn seen_places(places: nat, m: nat, p: nat) -> nat {
    ((m - 1) * places + p + 1) as nat
}

/// One place: every head over the first `n` key places.
#[verifier::opaque]
pub open spec fn latent_attended(z: LatentHeads, ins: Seq<Seq<Tensor>>, p: nat, n: nat) -> Tensor {
    by_row(
        z.heads,
        z.value,
        |h: nat|
            attend_latent_head(
                z,
                row(row(ins[0][0], z.heads * z.nope, p), z.nope, h),
                row(row(ins[1][0], z.heads * z.rope, p), z.rope, h),
                Seq::new(
                    n,
                    |t: int|
                        key_value(z, ins[2][0], place_row(ins[3], z.places, z.latent, t as nat), h),
                ),
                Seq::new(n, |t: int| place_row(ins[4], z.places, z.rope, t as nat)),
            ),
    )
}

/// The inputs have the lengths the words give, and there are as many latents as keys.
#[verifier::opaque]
pub open spec fn latent_fits(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    let (z, m) = (latent_heads_of(w), ins[3].len());
    &&& ins.len() == 5 && m >= 1
    &&& members(ins[0], 1, z.places * (z.heads * z.nope))
    &&& members(ins[1], 1, z.places * (z.heads * z.rope))
    &&& members(ins[2], 1, z.heads * (z.nope + z.value) * z.latent)
    &&& members(ins[3], m, z.places * z.latent)
    &&& members(ins[4], m, z.places * z.rope)
}

/// The value of `mla-attend-latent`. Every query sees at least its own place, and the root of a
/// size exists, so inputs of the right lengths always have a value.
#[verifier::opaque]
pub open spec fn attend_latent_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let (z, m) = (latent_heads_of(w), ins[3].len());
    if latent_fits(w, ins) && root(2, (z.nope + z.rope) as real) is Some {
        Some(
            by_row(
                z.places,
                z.heads * z.value,
                |p: nat| latent_attended(z, ins, p, seen_places(z.places, m, p)),
            ),
        )
    } else {
        None
    }
}

/// The lengths of one member of each input, or `None` if one of them overflows a `u64`.
fn member_lens(w: &[u64]) -> (r: Option<[u64; 5]>)
    requires
        w@.len() == 9,
    ensures
        r matches Some(l) ==> {
            &&& l@[0] == w@[0] * (w@[1] * w@[2])
            &&& l@[1] == w@[0] * (w@[1] * w@[3])
            &&& l@[2] == w@[1] * (w@[2] + w@[5]) * w@[4]
            &&& l@[3] == w@[0] * w@[4]
            &&& l@[4] == w@[0] * w@[3]
        },
{
    Some(
        [
            product(w[0], product(w[1], w[2])?)?,
            product(w[0], product(w[1], w[3])?)?,
            product(product(w[1], w[2].checked_add(w[5])?)?, w[4])?,
            product(w[0], w[4])?,
            product(w[0], w[3])?,
        ],
    )
}

/// **`mla-attend-latent` has a value** on inputs of these lengths, one member each: the inputs that
/// are all 0.
proof fn lemma_attend_latent_has_value(w: Seq<nat>, lens: Seq<u64>)
    requires
        w.len() == 9 && lens.len() == 5,
        lens[0] == w[0] * (w[1] * w[2]),
        lens[1] == w[0] * (w[1] * w[3]),
        lens[2] == w[1] * (w[2] + w[5]) * w[4],
        lens[3] == w[0] * w[4],
        lens[4] == w[0] * w[3],
    ensures
        attend_latent_exact(w, inputs(lens, 0real)) is Some,
{
    reveal(attend_latent_exact);
    reveal(latent_fits);
    reveal(members);
    lemma_inputs(lens, 0real);
    lemma_root_exists((w[2] + w[3]) as real);
}

impl Named for AttendLatent {
    open spec fn id() -> Seq<char> {
        "coral/mla-attend-latent"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/mla-attend-latent"
    }
}

impl OpSpec for AttendLatent {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(5), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(5), None)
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
            0x46,
            0x0a,
            0x87,
            0x1c,
            0x93,
            0xd3,
            0x60,
            0xce,
            0x3e,
            0x2f,
            0x9a,
            0xc9,
            0xf3,
            0x57,
            0x20,
            0xc3,
            0xf8,
            0x95,
            0xcc,
            0x30,
            0x31,
            0xf5,
            0x64,
            0xd8,
            0x88,
            0x15,
            0xe8,
            0x48,
            0xc1,
            0xae,
            0x46,
            0xd9,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        &&& w.len() == 9
        &&& forall|i: int| 0 <= i < 8 ==> #[trigger] w[i] >= 1
        &&& w[8] == 0 || w[8] == 1
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        attend_latent_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            lemma_by_row_lens();
            reveal(attend_latent_exact);
        }
        Self::check(w)?;
        let l = member_lens(w)?;
        if lens_are(lens, &[Some(l[0]), Some(l[1]), Some(l[2]), Some(l[3]), Some(l[4])]) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(lens@ =~= l@);
                lemma_attend_latent_has_value(attr_words(w@), lens@);
            }
            product(w[0], product(w[1], w[5])?)
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() != 9 || !check_number_format(w[8]) {
            return None;
        }
        if w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[3] >= 1 && w[4] >= 1 && w[5] >= 1 && w[6] >= 1
            && w[7] >= 1 {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

} // verus!
