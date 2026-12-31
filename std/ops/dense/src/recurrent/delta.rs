//! The gated delta rule: each value head has a matrix that decays a little at every token, moves
//! toward the token's value along the token's key, and is read with the token's query.
use super::*;
use crate::places::{check_number_format, lens_are, product};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::row,
    linalg::xdot,
    real::{root, softplus},
};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::unlimited;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_real_axioms::exp;
use coral_spec::model::graph::OpKind;

verus! {

/// The words both operators share, read by name.
pub ghost struct DeltaHeads {
    /// Query and key heads.
    pub heads: nat,
    /// Value heads: each has a matrix. `v_heads / heads` neighbouring ones share a query and key
    /// head.
    pub v_heads: nat,
    /// Entries of a query or key head.
    pub key: nat,
    /// Entries of a value head.
    pub value: nat,
    /// Added under the root by which a query or key is divided (`unit_length`).
    pub epsilon: real,
}

/// The sizes and the epsilon that the words give.
// verus-lint: allow(no-new-open-spec): the words by name
pub open spec fn delta_heads_of(w: Seq<nat>) -> DeltaHeads {
    DeltaHeads {
        heads: w[0],
        v_heads: w[1],
        key: w[2],
        value: w[3],
        epsilon: w[4] as real / w[5] as real,
    }
}

/// The first six words are sizes and a positive epsilon, and the number of key heads divides that
/// of the value heads.
// verus-lint: allow(no-new-open-spec): the shape test of the words
pub open spec fn delta_words(w: Seq<nat>) -> bool {
    &&& w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[3] >= 1 && w[4] >= 1 && w[5] >= 1
    &&& w[1] == (w[1] as int / w[0] as int) * w[0]
}

/// Checks `delta_words`.
fn delta_words_ok(w: &[u64]) -> (r: bool)
    requires
        w@.len() >= 6,
    ensures
        r ==> delta_words(attr_words(w@)),
{
    if w[0] < 1 || w[1] < 1 || w[2] < 1 || w[3] < 1 || w[4] < 1 || w[5] < 1 {
        return false;
    }
    match product(w[1] / w[0], w[0]) {
        Some(n) => n == w[1],
        None => false,
    }
}

impl DeltaHeads {
    /// Entries of one value head's matrix.
    // verus-lint: allow(no-new-open-spec): a size by name
    pub open spec fn matrix(self) -> nat {
        self.value * self.key
    }

    /// Entries of a step's row: the queries, the keys, then the values.
    // verus-lint: allow(no-new-open-spec): a size by name
    pub open spec fn row_len(self) -> nat {
        self.heads * self.key + self.heads * self.key + self.v_heads * self.value
    }

    /// The query and key head that value head `h` uses.
    // verus-lint: allow(no-new-open-spec): which key head a value head uses
    pub open spec fn key_head(self, h: nat) -> nat {
        (h as int / (self.v_heads as int / self.heads as int)) as nat
    }

    /// Value head `h`'s query, normalized by `unit_length`.
    // verus-lint: allow(no-new-open-spec): a part of the token's row by name
    pub open spec fn query(self, x: Tensor, h: nat) -> Tensor {
        unit_length(
            row(x.subrange(0, (self.heads * self.key) as int), self.key, self.key_head(h)),
            self.epsilon,
        )
    }

    /// Value head `h`'s key, normalized by `unit_length`.
    // verus-lint: allow(no-new-open-spec): a part of the token's row by name
    pub open spec fn key_of(self, x: Tensor, h: nat) -> Tensor {
        let n = self.heads * self.key;
        unit_length(
            row(x.subrange(n as int, (n + n) as int), self.key, self.key_head(h)),
            self.epsilon,
        )
    }

    /// Value head `h`'s value.
    // verus-lint: allow(no-new-open-spec): a part of the token's row by name
    pub open spec fn value_of(self, x: Tensor, h: nat) -> Tensor {
        row(x.skip((self.heads * self.key + self.heads * self.key) as int), self.value, h)
    }
}

/// `x` divided by its length, taken as the root of the sum of its squares plus `epsilon`.
#[verifier::opaque]
pub open spec fn unit_length(x: Tensor, epsilon: real) -> Tensor {
    let n = root(2, xdot(x, x) + epsilon)->Some_0;
    Seq::new(x.len(), |i: int| x[i] / n)
}

/// **The sigmoid.**
// verus-lint: allow(no-new-open-spec): a real function by its formula
pub open spec fn sigmoid(x: real) -> real {
    1real / (1real + exp(-x))
}

/// The fraction of itself that a matrix keeps at a token: `a` is the token's number for the head,
/// `a_log` and `bias` are weights.
// verus-lint: allow(no-new-open-spec): the forget gate
pub open spec fn decay(a: real, a_log: real, bias: real) -> real {
    exp(-(exp(a_log) * softplus(a + bias)))
}

/// **One row of the matrix**, for one entry `v` of the value. The row decays to `keep` times
/// itself. The decayed row, read with the key `k`, differs from `v` by some amount; `beta` times
/// that difference, times `k`, is added to it.
// verus-lint: allow(no-new-open-spec): the meaning of `gated-delta` at one row
pub open spec fn delta_row(s: Tensor, v: real, k: Tensor, keep: real, beta: real) -> Tensor {
    Seq::new(k.len(), |i: int| keep * s[i] + beta * (v - keep * xdot(s, k)) * k[i])
}

// ---------------------------------------------------------------- gated-delta
/// `coral/gated-delta`. Words: heads, v_heads, key, value, epsilon as numerator and denominator.
/// Inputs, in order:
/// - the state of the step before, or none: `v_heads` matrices, each `value` rows of `key` (by
///   value, then key, as the kernels store it);
/// - the token's row: `heads` queries of `key`, `heads` keys of `key`, `v_heads` values of `value`;
/// - `v_heads` numbers for the write gate, whose sigmoid is `beta`;
/// - `v_heads` numbers for the forget gate;
/// - the forget gate's two weights, each of `v_heads`: the logarithm of its rate, then its bias.
///
/// The result is the state after the token, stored in f32.
pub struct GatedDelta;

/// The state's format word: f32.
pub const STATE_FORMAT: u64 = 1;

/// The inputs have the lengths the words give.
// verus-lint: allow(no-new-open-spec): the shape test of `gated-delta`
pub open spec fn gated_delta_fits(z: DeltaHeads, ins: Seq<Seq<Tensor>>) -> bool {
    &&& ins.len() == 6 && state_fits(ins[0], z.v_heads * z.matrix()) && holds(ins[1], z.row_len())
    &&& holds(ins[2], z.v_heads) && holds(ins[3], z.v_heads) && holds(ins[4], z.v_heads) && holds(
        ins[5],
        z.v_heads,
    )
}

/// One value head's matrix after the token: `s` is its matrix before, `v` its value, `k` its key,
/// `keep` and `beta` the two gates.
#[verifier::opaque]
pub open spec fn delta_matrix(
    z: DeltaHeads,
    s: Tensor,
    v: Tensor,
    k: Tensor,
    keep: real,
    beta: real,
) -> Tensor {
    by_row(z.value, z.key, |e: nat| delta_row(row(s, z.key, e), v[e as int], k, keep, beta))
}

/// The value of `gated-delta`.
#[verifier::opaque]
pub open spec fn gated_delta_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let z = delta_heads_of(w);
    if gated_delta_fits(z, ins) {
        let old = state_or_zeros(ins[0], z.v_heads * z.matrix());
        let (x, b, a, a_log, bias) = (ins[1][0], ins[2][0], ins[3][0], ins[4][0], ins[5][0]);
        Some(
            by_row(
                z.v_heads,
                z.matrix(),
                |h: nat|
                    delta_matrix(
                        z,
                        row(old, z.matrix(), h),
                        z.value_of(x, h),
                        z.key_of(x, h),
                        decay(a[h as int], a_log[h as int], bias[h as int]),
                        sigmoid(b[h as int]),
                    ),
            ),
        )
    } else {
        None
    }
}

/// The lengths of the state and of the token's row, or `None` if one of them overflows a `u64`.
fn state_and_row(w: &[u64]) -> (r: Option<(u64, u64)>)
    requires
        w@.len() >= 6,
    ensures
        r matches Some(l) ==> ({
            let z = delta_heads_of(attr_words(w@));
            l.0 == z.v_heads * z.matrix() && l.1 == z.row_len()
        }),
{
    let keys = product(w[0], w[2])?;
    let state = product(w[1], product(w[3], w[2])?)?;
    Some((state, keys.checked_add(keys)?.checked_add(product(w[1], w[3])?)?))
}

impl Named for GatedDelta {
    open spec fn id() -> Seq<char> {
        "coral/gated-delta"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/gated-delta"
    }
}

impl OpSpec for GatedDelta {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(6), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(6), None)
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
            0xf9,
            0x6a,
            0x92,
            0x36,
            0x50,
            0x5a,
            0xec,
            0x4a,
            0x9c,
            0xe9,
            0xd4,
            0x83,
            0xb7,
            0xc5,
            0x9a,
            0xbe,
            0x2c,
            0xb2,
            0x0b,
            0x31,
            0x27,
            0xf1,
            0x96,
            0x76,
            0x2b,
            0x3b,
            0xa1,
            0xbd,
            0x5a,
            0xda,
            0xaa,
            0xc2,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 6 && delta_words(w)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        gated_delta_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            reveal(gated_delta_exact);
            lemma_by_row_lens();
        }
        if w.len() != 6 {
            return None;
        }
        let (state, row_len) = state_and_row(w)?;
        if lens_are(
            lens,
            &[Some(state), Some(row_len), Some(w[1]), Some(w[1]), Some(w[1]), Some(w[1])],
        ) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(lens@ =~= seq![state, row_len, w@[1], w@[1], w@[1], w@[1]]);
                assert(gated_delta_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            Some(state)
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 6 && delta_words_ok(w) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------- gated-delta-read
/// `coral/gated-delta-read`. Words: those of [`GatedDelta`], then format. Inputs: the state
/// **after** the token; the token's row. Entry `e` of a value head's result is the dot product of
/// row `e` of its matrix and its query, over the square root of `key`.
pub struct GatedDeltaRead;

/// What one value head reads from its matrix `s` with its query `q`.
#[verifier::opaque]
pub open spec fn delta_read(z: DeltaHeads, s: Tensor, q: Tensor) -> Tensor {
    Seq::new(z.value, |e: int| xdot(row(s, z.key, e as nat), q) / root(2, z.key as real)->Some_0)
}

/// The value of `gated-delta-read`.
#[verifier::opaque]
pub open spec fn gated_delta_read_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let z = delta_heads_of(w);
    if ins.len() == 2 && holds(ins[0], z.v_heads * z.matrix()) && holds(ins[1], z.row_len()) {
        Some(
            by_row(
                z.v_heads,
                z.value,
                |h: nat| delta_read(z, row(ins[0][0], z.matrix(), h), z.query(ins[1][0], h)),
            ),
        )
    } else {
        None
    }
}

impl Named for GatedDeltaRead {
    open spec fn id() -> Seq<char> {
        "coral/gated-delta-read"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/gated-delta-read"
    }
}

impl OpSpec for GatedDeltaRead {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(2), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(2), None)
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
            0x91,
            0xa1,
            0xa6,
            0x3b,
            0x91,
            0x07,
            0xb7,
            0x76,
            0x0c,
            0x54,
            0x5d,
            0x8b,
            0x47,
            0x3e,
            0xc4,
            0x13,
            0x87,
            0x09,
            0x90,
            0xa5,
            0x31,
            0x58,
            0xb7,
            0x98,
            0x53,
            0x85,
            0x9f,
            0x06,
            0x33,
            0xa5,
            0x52,
            0x58,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 7 && delta_words(w) && (w[6] == 0 || w[6] == 1)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        gated_delta_read_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            reveal(gated_delta_read_exact);
            lemma_by_row_lens();
        }
        if w.len() != 7 {
            return None;
        }
        let (state, row_len) = state_and_row(w)?;
        if lens_are(lens, &[Some(state), Some(row_len)]) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(lens@ =~= seq![state, row_len]);
                assert(gated_delta_read_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            product(w[1], w[3])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 7 && delta_words_ok(w) && check_number_format(w[6]) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

} // verus!
