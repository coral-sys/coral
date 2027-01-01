//! **One concrete run of the two-GPU deployment**: the data of `theorem_serve`'s witness.
//!
//! Three records. Record 0 runs the load plan: for each weight, the host cuts the ranks' two shards
//! into pinned host buffers (70-73) and two copies move them to the ranks. Records 1 and 2 run the
//! 27-unit serving plan, one request each: for the request's row, words and position in turn, two
//! host copies move the value from its inbox into each rank's staging and two device copies land it
//! on the ranks; then the body and head (norms, parts, the all-reduce, the final norms, the shares,
//! the gather, both permutes), the sampler (one unit of two events, one per rank) and the token's
//! copy to the host (unit 25, buffer 86) and the host's read of it (unit 26). The run starts from
//! one memory and runs its 64 events back to back in submission order.
//!
//! **Where the buffers lie.** This example chose these places; nothing holds them against those
//! that a session gives. One slot is 256 bytes. Memory of the whole run is at slots 0 to 86, a
//! buffer at the slot of its number. What a host unit reads, a weight or an inbox, is no such
//! memory: each record gives its buffer a slot of its own, a name, above all of them (`named`): 114
//! to 128 in record 0, 129 to 140 in record 1, 141 to 152 in record 2. Slots 87 to 113 are left
//! free. A record names every host buffer that its plan does not write, used or not.
//!
//! The values are real BF16 cells, but for the input rows, the words, the positions and the tokens,
//! which are integers. By slot:
//!
//! | value | where |
//! |---|---|
//! | request s: row s, words 0, position s - 1 | inbox 135-137 (s = 1), 147-149 (s = 2); staging 74-79; rows 20, 21 |
//! | W = [1.0, 2.0], Wh = [1.0, 2.0]; shards; slices | host 114, 115; 70-73; 24, 25, 30, 31 |
//! | norm weight 1.0; error word 0; new residual s | 62, 63; 66, 67; 64, 65 |
//! | norm 1.0; parts 1.0, 2.0, then the sum 3.0 in place | 22, 23; 10, 11 |
//! | final norms 1.0; shares 1.0, 2.0; logits [1.0, 2.0] | 50, 51; 34, 35; 36, 37 and 40, 41 |
//! | token 1 (the larger logit) | 42, 43 |
//!
//! A swapped permute or a swapped gather picks token 0, so the token tests the head's order. Every
//! byte not in a buffer is 0, and a buffer holds 0 until its unit writes it. The policy
//! (`wit_policy`) is exact: each op's relation is the function the reference graph means, on these
//! shapes.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use crate::bf16::{lemma_bf16_normal, lemma_bf16_zero};
use crate::deploy::*;
use crate::full::WeightCuts;
#[cfg(verus_keep_ghost)]
use crate::full::{op_head, op_vslice};
use crate::head_model::*;
use crate::head_units::*;
use crate::ingress_copy::*;
use crate::model::*;
use crate::ranks::*;
pub use crate::run_log::*;
use crate::sampler::*;
use crate::token::*;
use crate::units::*;
use crate::uploads::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::Sample;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{acceptable, OpSpec};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_commutative, lemma_mul_nonnegative, lemma_mul_upper_bound};
#[cfg(verus_keep_ghost)]
use coral_format_tensor::numeric::{lemma_two_bytes, Bf16, I64, U32};
#[cfg(verus_keep_ghost)]
use coral_math::real::root;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::CodecSpec;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The codec: BF16
/// The run's one codec id.
pub open spec fn wit_codec() -> CodecId {
    CodecId(0)
}

/// One decoded element of the run's codecs: BF16 (`wit_codec()`), the sampler's words (`u32`) and
/// its position and tokens (`i64`), as `sample_codecs(wit_codec())` names them. Each is the served
/// format; another codec decodes to non-finite.
// verus-lint: allow(bytes): repeats the signature of the core's CodecEnv.decode, whose function this is
pub open spec fn wit_decode(c: CodecId, lane: int, bs: Seq<Seq<u8>>) -> Scalar {
    if c == wit_codec() {
        Bf16::decode(Seq::empty(), lane, bs)
    } else if c == CodecId(1) {
        U32::decode(Seq::empty(), lane, bs)
    } else if c == CodecId(2) {
        I64::decode(Seq::empty(), lane, bs)
    } else {
        Scalar::NonFinite
    }
}

/// The codec environment. Opaque: read through `lemma_witness_decode`.
#[verifier::opaque]
pub open spec fn wit_codecs() -> CodecEnv {
    CodecEnv {
        decode: |c: CodecId, lane: int, bs: Seq<Seq<u8>>| wit_decode(c, lane, bs),
        float: ISet::empty().insert(CodecId(0)),
    }
}

pub proof fn lemma_witness_decode(c: CodecId, lane: int, bs: Seq<Seq<u8>>)
    ensures
        (wit_codecs().decode)(c, lane, bs) == wit_decode(c, lane, bs),
{
    reveal(wit_codecs);
}

/// The sampler's integer formats decode as the contract says.
pub proof fn lemma_witness_sample_codecs()
    ensures
        sample_codecs(wit_codec()) == (SampleCodecs {
            real: CodecId(0),
            word: CodecId(1),
            long: CodecId(2),
        }),
        sample_codecs_ok(wit_codecs(), sample_codecs(wit_codec())),
{
    reveal(wit_codecs);
}

/// The low byte of the BF16 cell of 0, 1, 2, 3 or 6 (`hi_byte` is the other). The run stores 0
/// to 3.
pub open spec fn lo_byte(v: nat) -> u8 {
    if v == 1 {
        0x80u8
    } else if v == 3 {
        0x40u8
    } else if v == 6 {
        0xC0u8
    } else {
        0u8
    }
}

pub open spec fn hi_byte(v: nat) -> u8 {
    if v == 1 {
        0x3Fu8
    } else if v == 2 || v == 3 || v == 6 {
        0x40u8
    } else {
        0u8
    }
}

/// Every value the run stores decodes to itself.
pub proof fn lemma_bf16_value(v: nat)
    requires
        v == 0 || v == 1 || v == 2 || v == 3 || v == 6,
    ensures
        Bf16::decode(Seq::empty(), 0, seq![seq![lo_byte(v), hi_byte(v)]]) == Scalar::Finite(
            v as real,
        ),
{
    let b = seq![lo_byte(v), hi_byte(v)];
    assert(seq![b][0] == b);
    lemma_two_bytes(b);
    if v == 0 {
        lemma_bf16_zero();
    } else if v == 1 {
        lemma_bf16_normal(16256, 127, 0, 1real);
    } else if v == 2 {
        lemma_bf16_normal(16384, 128, 0, 2real);
    } else if v == 3 {
        lemma_bf16_normal(16448, 128, 64, 3real);
    } else {
        lemma_bf16_normal(16576, 129, 64, 6real);
    }
}

pub proof fn lemma_witness_decode_value(v: nat)
    requires
        v == 0 || v == 1 || v == 2 || v == 3 || v == 6,
    ensures
        (wit_codecs().decode)(wit_codec(), 0, seq![seq![lo_byte(v), hi_byte(v)]]) == Scalar::Finite(
            v as real,
        ),
{
    lemma_witness_decode(wit_codec(), 0, seq![seq![lo_byte(v), hi_byte(v)]]);
    lemma_bf16_value(v);
}

// ---------------------------------------------------------------- The policy (exact)
pub open spec fn dot(a: Tensor, b: Tensor) -> real
    decreases a.len(),
{
    if a.len() == 0 || b.len() == 0 {
        0real
    } else {
        a[0] * b[0] + dot(a.drop_first(), b.drop_first())
    }
}

pub open spec fn sum_sq(a: Tensor) -> real
    decreases a.len(),
{
    if a.len() == 0 {
        0real
    } else {
        a[0] * a[0] + sum_sq(a.drop_first())
    }
}

/// Slice `r` of two equal halves of the one input (the uploads).
pub open spec fn slice_ok(r: nat, ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
    &&& ins.len() == 1 && ins[0].len() == 1
    &&& ins[0][0].len() == 2 * out.len()
    &&& out == ins[0][0].subrange((r * out.len()) as int, ((r + 1) * out.len()) as int)
}

/// `s` is the root mean square of `x`, and `out * s == x`.
pub open spec fn scale_ok(x: Tensor, out: Tensor, s: real) -> bool {
    &&& s > 0real
    &&& s * s * (out.len() as real) == sum_sq(x)
    &&& forall|e: int| 0 <= e < out.len() ==> #[trigger] out[e] * s == x[e]
}

/// RMS norm without a weight.
pub open spec fn rms_ok(ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
    &&& ins.len() == 1 && ins[0].len() == 1
    &&& ins[0][0].len() == out.len() && out.len() > 0
    &&& exists|s: real| #[trigger] scale_ok(ins[0][0], out, s)
}

/// A matrix (row-major, `out.len()` rows) times a vector that is not empty (the parts and the
/// shares).
pub open spec fn matvec_ok(ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
    &&& ins.len() == 2 && ins[0].len() == 1 && ins[1].len() == 1
    &&& ins[1][0].len() > 0 && ins[0][0].len() == out.len() * ins[1][0].len()
    &&& forall|i: int|
        0 <= i < out.len() ==> #[trigger] out[i] == dot(
            ins[0][0].subrange(i * ins[1][0].len() as int, (i + 1) * ins[1][0].len() as int),
            ins[1][0],
        )
}

/// Half `r` of `w`, cut in two equal halves.
pub open spec fn half_of(w: Tensor, r: nat) -> Tensor {
    w.subrange((r * (w.len() / 2)) as int, ((r + 1) * (w.len() / 2)) as int)
}

/// The inputs of the two whole operators: a weight of even length and a vector.
pub open spec fn are_whole_inputs(ins: Seq<Seq<Tensor>>) -> bool {
    ins.len() == 2 && ins[0].len() == 1 && ins[1].len() == 1 && ins[0][0].len() % 2 == 0
}

/// `a` is the product of the weight's half `r` with the vector.
pub open spec fn half_product(ins: Seq<Seq<Tensor>>, r: nat, a: Tensor) -> bool {
    matvec_ok(seq![seq![half_of(ins[0][0], r)], ins[1]], a)
}

/// The reference graph's sum: the weight holds two matrices, one after the other, and the result is
/// the sum of their products with the vector. The two parts compute one product each.
pub open spec fn sum_ok(ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
    &&& are_whole_inputs(ins)
    &&& exists|a: Tensor, b: Tensor| #[trigger]
        half_product(ins, 0, a) && #[trigger] half_product(ins, 1, b) && add_ok(
            seq![seq![a], seq![b]],
            out,
        )
}

/// The reference graph's logits: the weight times the vector, whose rows are the first half's and
/// then the second half's.
pub open spec fn logits_ok(ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
    &&& are_whole_inputs(ins)
    &&& exists|a: Tensor, b: Tensor| #[trigger]
        half_product(ins, 0, a) && #[trigger] half_product(ins, 1, b) && concat_ok(
            seq![seq![a], seq![b]],
            out,
        )
}

/// The sampler's words: a vocabulary of two tokens.
pub open spec fn sample_words() -> Seq<nat> {
    seq![2]
}

/// `out` is the one right result of the run's op `op`. The sampler is the served op `coral/sample`;
/// the others are stated above.
pub open spec fn wit_right(op: OpId, ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
    if op == op_slice(0) || op == op_hslice(0) {
        slice_ok(0, ins, out)
    } else if op == op_slice(1) || op == op_hslice(1) {
        slice_ok(1, ins, out)
    } else if op == op_norm() || op == op_fnorm() {
        rms_ok(ins, out)
    } else if op == op_part(0) || op == op_part(1) || op == op_hpart(0) || op == op_hpart(1) {
        matvec_ok(ins, out)
    } else if op == op_add() {
        add_ok(ins, out)
    } else if op == op_concat() {
        concat_ok(ins, out)
    } else if op == op_sample() {
        Sample::exact(sample_words(), ins) == Some(out)
    } else if op == op_sum() {
        sum_ok(ins, out)
    } else if op == op_head() {
        logits_ok(ins, out)
    } else if op == op_vslice(0) {
        slice_ok(0, ins, out)
    } else if op == op_vslice(1) {
        slice_ok(1, ins, out)
    } else {
        false
    }
}

/// The matrix `w` (rows of `v.len()` elements) times `v`.
pub open spec fn product_of(w: Tensor, v: Tensor) -> Tensor {
    Seq::new(
        w.len() / v.len(),
        |i: int| dot(w.subrange(i * v.len() as int, (i + 1) * v.len() as int), v),
    )
}

/// `x` over its root mean square.
pub open spec fn rms_of(x: Tensor) -> Tensor {
    match root(2, sum_sq(x) / (x.len() as real)) {
        Some(s) => Seq::new(x.len(), |e: int| x[e] / s),
        None => x,
    }
}

pub open spec fn added(a: Tensor, b: Tensor) -> Tensor {
    Seq::new(a.len(), |e: int| a[e] + b[e])
}

/// The one result operator `op`, not the sampler, can have on `ins`. Where it has none, some tensor
/// that is no right one.
pub open spec fn result_of(op: OpId, ins: Seq<Seq<Tensor>>) -> Tensor {
    let (x, y) = (ins[0][0], ins[1][0]);
    if op == op_slice(0) || op == op_hslice(0) || op == op_vslice(0) {
        half_of(x, 0)
    } else if op == op_slice(1) || op == op_hslice(1) || op == op_vslice(1) {
        half_of(x, 1)
    } else if op == op_norm() || op == op_fnorm() {
        rms_of(x)
    } else if op == op_part(0) || op == op_part(1) || op == op_hpart(0) || op == op_hpart(1) {
        product_of(x, y)
    } else if op == op_add() {
        added(x, y)
    } else if op == op_concat() {
        x + y
    } else if op == op_sum() {
        added(product_of(half_of(x, 0), y), product_of(half_of(x, 1), y))
    } else if op == op_head() {
        product_of(half_of(x, 0), y) + product_of(half_of(x, 1), y)
    } else {
        x
    }
}

/// The exact value of the run's op `op`, where it has one.
pub open spec fn wit_exact(op: OpId, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if op == op_sample() {
        Sample::exact(sample_words(), ins)
    } else if wit_right(op, ins, result_of(op, ins)) {
        Some(result_of(op, ins))
    } else {
        None
    }
}

/// What the run's op `op` accepts. The sampler chooses, and accepts what the served op does. Every
/// other op computes, so it accepts any result of the right length where it has a value; how near a
/// kernel comes to the right one is no statement here.
pub open spec fn wit_rel(op: OpId, ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
    if op == op_sample() {
        acceptable::<Sample>(sample_words(), ins, out)
    } else {
        wit_exact(op, ins) matches Some(t) && out.len() == t.len()
    }
}

/// The exact policy: what the op list gives for this deployment's op rows (`rule_from_list`).
/// Opaque: read through `lemma_witness_policy`.
#[verifier::opaque]
pub open spec fn wit_policy() -> OperatorSemantics {
    OperatorSemantics {
        rel: |op: OpId, ins: Seq<Seq<Tensor>>, out: Tensor| wit_rel(op, ins, out),
        exact: |op: OpId, ins: Seq<Seq<Tensor>>| wit_exact(op, ins),
    }
}

pub open spec fn wit_sem() -> Sem {
    Sem { policy: wit_policy(), codecs: wit_codecs() }
}

pub proof fn lemma_witness_policy()
    ensures
        forall|op: OpId, ins: Seq<Seq<Tensor>>, out: Tensor| #[trigger]
            (wit_policy().rel)(op, ins, out) == wit_rel(op, ins, out),
{
    reveal(wit_policy);
}

// ---------------------------------------------------------------- Arguments, step graph, names
/// The buffer that slot `k` holds: its own number for memory, and for a name (slot 114 or above)
/// the buffer that a record named there.
pub open spec fn named(k: nat) -> nat {
    if k < 114 {
        k
    } else if k == 114 || k == 129 || k == 141 {
        26
    } else if k == 115 || k == 130 || k == 142 {
        32
    } else if k < 129 {
        (k - 42) as nat
    } else if k < 135 {
        (k - 61) as nat
    } else if k < 141 {
        (k - 55) as nat
    } else if k < 147 {
        (k - 73) as nat
    } else {
        (k - 67) as nat
    }
}

/// Buffer `b` is a source in every plan: the host's weights and the inboxes, 83 to 85 (which
/// nothing reads) too.
pub open spec fn is_source_buf(b: nat) -> bool {
    b == 26 || b == 32 || (80 <= b && b < 86)
}

/// The run's slots: memory made at open, and the names.
pub open spec fn is_witness_buffer(k: nat) -> bool {
    (k < 87 && !is_source_buf(k)) || (114 <= k && k < 153)
}

/// Each slot's device: the one of its buffer.
pub open spec fn run_device(k: nat) -> DeviceId {
    crate::deploy::buffer_device(named(k))
}

/// Slot `k` is at `256 k` on its device, so every buffer starts at a multiple of 256
/// (`bases_aligned`), and no two slots of one machine share an address.
pub open spec fn run_addr(k: nat) -> Addr {
    Addr { device: run_device(k), offset: (256 * k) as int }
}

/// The `i`-th buffer that GPU 0 gave memory: the even numbers up to 68 without the host's weights
/// (26, 32).
pub open spec fn gpu0_buffer(i: nat) -> nat {
    if i < 13 {
        2 * i
    } else if i < 15 {
        2 * i + 2
    } else {
        2 * i + 4
    }
}

/// The memory of slot `k`, as a backend gave it: exactly as long as its buffer.
pub open spec fn given_at(k: nat) -> (DeviceId, int, nat) {
    (run_device(k), 256 * k as int, run_size(k) as nat)
}

/// The memory the backend gave the run: GPU 0's list, then GPU 1's (the odd numbers up to 69), one
/// entry a buffer. Host memory does not come from a backend.
pub open spec fn run_given() -> Seq<(DeviceId, int, nat)> {
    Seq::new(33, |i: int| given_at(gpu0_buffer(i as nat))) + Seq::new(
        35,
        |i: int| given_at((2 * i + 1) as nat),
    )
}

/// Where a GPU's slot `k` is in `run_given`.
pub open spec fn given_index(k: nat) -> int {
    if k % 2 == 1 {
        33 + k as int / 2
    } else if k < 26 {
        k as int / 2
    } else if k < 32 {
        k as int / 2 - 1
    } else {
        k as int / 2 - 2
    }
}

/// The input row's buffers: the ranks', their staging and the inboxes.
pub open spec fn is_row_buf(k: nat) -> bool {
    let k0 = named(k);
    k0 == 20 || k0 == 21 || k0 == 74 || k0 == 75 || k0 == 80 || k0 == 83
}

/// Each slot's bytes, those of its buffer: input rows 4 (one word), weights, gather buffers and
/// row-major logits 4, error words 4, words 28, positions and tokens 8, every other buffer 2 (one
/// BF16 element).
pub open spec fn run_size(k: nat) -> int {
    let k0 = named(k);
    if k0 == 26 || k0 == 32 || (36 <= k0 && k0 < 42) || k0 == 66 || k0 == 67 || is_row_buf(k) {
        4
    } else if k0 == 42 || k0 == 43 || k0 == 46 || k0 == 47 || k0 == 78 || k0 == 79 || k0 == 82 || k0
        == 85 || k0 == 86 {
        8
    } else if k0 == 44 || k0 == 45 || k0 == 76 || k0 == 77 || k0 == 81 || k0 == 84 {
        28
    } else {
        2
    }
}

/// The parameters: one item, one element per row and sum, rows `elem_bytes()` bytes apart, slices
/// read at stride zero, and the buffers' byte sizes. A parameter that no event reads is
/// `elem_bytes()`.
pub open spec fn run_ints() -> IMap<ParamId, int> {
    IMap::new(|p: ParamId| p.0 < 100, |p: ParamId| elem_bytes() as int).insert(p_b(), 1int).insert(
        p_n(),
        1int,
    ).insert(p_row(), elem_bytes() as int).insert(p_h(), 1int).insert(
        p_hrow(),
        elem_bytes() as int,
    ).insert(p_xrow(), row_elem_bytes() as int).insert(p_rowb(), row_elem_bytes() as int).insert(
        p_s(),
        1int,
    ).insert(p_w(), 2int).insert(p_same(), 0int).insert(p_xb(), 2int).insert(p_sb(), 2int).insert(
        p_ab(),
        2int,
    ).insert(p_wb(), 4int).insert(p_share(), 1int).insert(p_shrow(), elem_bytes() as int).insert(
        p_v(),
        2int,
    ).insert(p_vrow(), 2 * elem_bytes() as int).insert(p_hs(), 1int).insert(p_hw(), 2int).insert(
        p_nshare(),
        -1int,
    ).insert(p_qstride(), 0int).insert(p_hsb(), 2int).insert(p_hwb(), 4int).insert(
        p_shb(),
        2int,
    ).insert(p_gb(), 4int).insert(p_lb(), 4int).insert(p_tb(), 8int).insert(p_nwb(), 2int).insert(
        p_errb(),
        4int,
    ).insert(p_errn(), 2int).insert(p_world(), 2int).insert(p_wdb(), 28int).insert(p_posb(), 8int)
}

/// The slot record `k` places buffer `b` at: its own, except that a host buffer which the record's
/// plan does not write has a name that the record gave it. The names go up by the buffers' numbers,
/// record after record.
pub open spec fn rec_slot(k: nat, b: nat) -> nat {
    if k == 0 {
        if b == 26 {
            114
        } else if b == 32 {
            115
        } else if 74 <= b && b < 87 {
            b + 42
        } else {
            b
        }
    } else {
        // Where the record's names start, less those of record 1.
        let up: nat = if k == 1 {
            0
        } else {
            12
        };
        if b == 26 {
            129 + up
        } else if b == 32 {
            130 + up
        } else if 70 <= b && b < 74 {
            b + 61 + up
        } else if 80 <= b && b < 86 {
            b + 55 + up
        } else {
            b
        }
    }
}

/// **A record's slot for a buffer holds that buffer**, and is one of the run's.
pub proof fn lemma_rec_slot(k: nat, b: nat)
    requires
        b < 87,
    ensures
        named(rec_slot(k, b)) == b,
        is_witness_buffer(rec_slot(k, b)),
{
}

/// A GPU's slot is an entry of the memory given.
pub proof fn lemma_run_given_at(k: nat)
    requires
        is_witness_buffer(k),
        run_device(k).0 < 2,
    ensures
        0 <= given_index(k) < run_given().len(),
        run_given()[given_index(k)] == given_at(k),
{
    assert(k < 70);
    if k % 2 == 1 {
        assert(2 * (k as int / 2) + 1 == k);
    } else {
        assert(gpu0_buffer(given_index(k) as nat) == k);
    }
}

/// Record `k`'s arguments: every buffer at its slot (`rec_slot`). The ints are the same in every
/// record. Opaque: `lemma_run_args`.
#[verifier::opaque]
pub open spec fn run_args(k: nat) -> Args {
    Args {
        ints: run_ints(),
        base: IMap::new(|b: BufferId| rec_buffer(k, b), |b: BufferId| run_addr(rec_slot(k, b.0))),
    }
}

/// The step graph: the load step, then two serving steps, each loading from the load step. Step 2
/// follows step 1 on edge 0: it takes in the second token of a prompt whose first token step 1 took
/// in (`claim.rs`). No node looks back along edge 0. Opaque: `lemma_run_step_graph`.
#[verifier::opaque]
pub open spec fn run_step_graph() -> StepGraph {
    StepGraph {
        steps: seq![
            Step { stage: load_stage(), parents: IMap::empty(), last: StepId(0) },
            Step {
                stage: split_stage(),
                parents: IMap::empty().insert(load_edge(), StepId(0)),
                last: StepId(1),
            },
            Step {
                stage: split_stage(),
                parents: IMap::empty().insert(load_edge(), StepId(0)).insert(EdgeId(0), StepId(1)),
                last: StepId(2),
            },
        ],
        group: EdgeId(0),
    }
}

/// The model's shape at the run: one element a row, weights of two, one item.
pub open spec fn run_shape() -> RunShape {
    RunShape { h: 1, s: 1, n: 1, w: 2, share: 1, hs: 1, hw: 2, cap: 1 }
}

/// Record `k`'s names, this example's choice, held against no session's (`frame_names`): the load
/// key names the load step; a serving record's one token row, group -2, is its own step; and group
/// 0 has the steps of its request in order, which start at step 1.
pub open spec fn run_names(k: nat) -> Names {
    let load = IMap::empty().insert(load_key(), StepId(0));
    let row = load.insert(ItemKey { group: -2, index: 0 }, StepId(k)).insert(
        ItemKey { group: 0, index: 0 },
        StepId(1),
    );
    if k == 0 {
        load
    } else if k == 1 {
        row
    } else {
        row.insert(ItemKey { group: 0, index: 1 }, StepId(k))
    }
}

// ---------------------------------------------------------------- Events
/// The 64 events in submission order: events 0-7 are the load record's units; serving record `s` (1
/// or 2) starts at `rec_base(s)` with its 24 one-event units (twelve copies, then the body and
/// head), the sampler's two events, the token's readback to the host (unit 25) and the reading host
/// thread's read of it (unit 26).
pub open spec fn rec_base(s: nat) -> nat {
    if s <= 1 {
        8
    } else {
        36
    }
}

pub open spec fn op_record(j: nat) -> nat {
    if j < 8 {
        0
    } else if j < 36 {
        1
    } else {
        2
    }
}

/// Event `j`'s place in its serving record (0 to 27).
pub open spec fn op_place(j: nat) -> nat {
    (j - rec_base(op_record(j))) as nat
}

pub open spec fn op_unit(j: nat) -> nat {
    if j < 8 {
        j
    } else if op_place(j) < 24 {
        op_place(j)
    } else if op_place(j) < 26 {
        24
    } else if op_place(j) == 26 {
        25
    } else {
        26
    }
}

pub open spec fn op_local(j: nat) -> nat {
    if j >= 8 && op_place(j) == 25 {
        1
    } else {
        0
    }
}

pub open spec fn op_index(k: nat, u: nat, l: nat) -> nat {
    if k == 0 {
        u
    } else if u == 25 {
        rec_base(k) + 26
    } else if u == 26 {
        rec_base(k) + 27
    } else {
        rec_base(k) + u + l
    }
}

pub open spec fn wit_n_events(k: nat, u: nat) -> nat {
    if k >= 1 && u == 24 {
        2
    } else {
        1
    }
}

pub open spec fn wit_n_units(k: nat) -> nat {
    if k == 0 {
        8
    } else {
        27
    }
}

/// Load event `j` writes buffer `k`: a host's cut its staging (70-73), a copy its rank's slice.
pub open spec fn load_writes(j: nat, k: nat) -> bool {
    ||| (j < 8 && host_place(j as int) && k == 70 + lane(j as int))
    ||| (j == 2 && k == 24) || (j == 3 && k == 25) || (j == 6 && k == 30) || (j == 7 && k == 31)
}

pub open spec fn load_reads(j: nat, k: nat) -> bool {
    ((j == 0 || j == 1) && k == 114) || ((j == 4 || j == 5) && k == 115)
}

/// The device buffer client value `v` lands in on rank `r`: the row, the words, the position.
pub open spec fn landing(v: nat, r: nat) -> nat {
    if v == 0 {
        20 + r
    } else if v == 1 {
        44 + r
    } else {
        46 + r
    }
}

/// Place `l` of a serving record writes buffer `k`: host copies of value `v` into rank `r`'s
/// staging (`l = 4 v + r`), device copies into the rank (`l = 4 v + 2 + r`), then the body and head
/// (place `12 + w`) and the sampler (24, 25).
pub open spec fn serve_writes(l: nat, k: nat) -> bool {
    ||| (l < 12 && host_place(l as int) && k == 74 + lane(l as int))
    ||| (l < 12 && !host_place(l as int) && k == landing(l / 4, l % 2))
    ||| (l == 12 && (k == 22 || k == 64 || k == 66)) || (l == 13 && (k == 23 || k == 65 || k == 67))
    ||| (l == 14 && k == 10) || (l == 15 && k == 11)
    ||| (l == 16 && (k == 10 || k == 11))
    ||| (l == 17 && k == 50) || (l == 18 && k == 51)
    ||| (l == 19 && k == 34) || (l == 20 && k == 35)
    ||| (l == 21 && (k == 36 || k == 37))
    ||| (l == 22 && k == 40) || (l == 23 && k == 41)
    ||| (l == 24 && k == 42) || (l == 25 && k == 43)
    ||| (l == 26 && k == 86)
}

/// Place `l` of serving record `s` reads buffer `k` (besides what it writes): host copies read the
/// record's inbox; device copies load nothing (the host staged their bytes); the all-reduce reads
/// its rows in place, the norm its error word.
pub open spec fn serve_reads(s: nat, l: nat, k: nat) -> bool {
    ||| (l < 12 && host_place(l as int) && k == (if s == 2 {
        147nat
    } else {
        135nat
    }) + l / 4)
    ||| (l == 12 && (k == 20 || k == 60 || k == 62 || k == 66)) || (l == 13 && (k == 21 || k == 61
        || k == 63 || k == 67))
    ||| (l == 14 && (k == 24 || k == 22)) || (l == 15 && (k == 25 || k == 23))
    ||| (l == 16 && (k == 10 || k == 11))
    ||| (l == 17 && k == 10) || (l == 18 && k == 11)
    ||| (l == 19 && (k == 30 || k == 50)) || (l == 20 && (k == 31 || k == 51))
    ||| (l == 21 && (k == 34 || k == 35))
    ||| (l == 22 && k == 36) || (l == 23 && k == 37)
    ||| (l == 24 && (k == 40 || k == 44 || k == 46)) || (l == 25 && (k == 41 || k == 45 || k == 47))
    ||| (l == 26 && k == 42)
    ||| (l == 27 && k == 86)
}

pub open spec fn writes_at(j: nat, k: nat) -> bool {
    if j < 8 {
        load_writes(j, k)
    } else {
        serve_writes(op_place(j), k)
    }
}

pub open spec fn reads_at(j: nat, k: nat) -> bool {
    if j < 8 {
        load_reads(j, k)
    } else {
        serve_reads(op_record(j), op_place(j), k)
    }
}

// ---------------------------------------------------------------- Values
/// Element `e` of slot `k` as given before any event: the inboxes (request 1: row 1, words 0,
/// position 0; request 2: row 2, words 0, position 1), the host's weights [1, 2] as record 0 names
/// them, the norm weights 1; every other byte 0.
pub open spec fn given_val(k: nat, e: nat) -> nat {
    if k == 135 || k == 62 || k == 63 {
        1
    } else if k == 147 {
        2
    } else if k == 149 {
        1
    } else if k == 114 || k == 115 {
        if e == 0 {
            1
        } else {
            2
        }
    } else {
        0
    }
}

/// What serving record `s` writes into element `e` of buffer `k` (its last write in the record):
/// request `s`'s row (`s`) and position (`s - 1`) through staging and landing, the new residual
/// (`s`), and the same body and head values in both records.
pub open spec fn serve_val(s: nat, k: nat, e: nat) -> nat {
    if k == 74 || k == 75 || k == 20 || k == 21 || k == 64 || k == 65 {
        s
    } else if k == 78 || k == 79 || k == 46 || k == 47 {
        (s - 1) as nat
    } else if (36 <= k && k < 42) {
        if e == 0 {
            1
        } else {
            2
        }
    } else if k == 35 {
        2
    } else if k == 10 || k == 11 {
        3
    } else if (76 <= k && k < 78) || k == 44 || k == 45 || k == 66 || k == 67 {
        0
    } else {
        1
    }
}

/// The place in a serving record of the write that leaves buffer `k`'s final value (the all-reduce,
/// 16, for the accumulators); 99 for a buffer no serving unit writes.
pub open spec fn serve_place(k: nat) -> nat {
    if k == 74 || k == 75 {
        (k - 74) as nat
    } else if k == 76 || k == 77 {
        (4 + (k - 76)) as nat
    } else if k == 78 || k == 79 {
        (8 + (k - 78)) as nat
    } else if k == 20 || k == 21 {
        (2 + (k - 20)) as nat
    } else if k == 44 || k == 45 {
        (6 + (k - 44)) as nat
    } else if k == 46 || k == 47 {
        (10 + (k - 46)) as nat
    } else if k == 22 || k == 64 || k == 66 {
        12
    } else if k == 23 || k == 65 || k == 67 {
        13
    } else if k == 10 || k == 11 {
        16
    } else if k == 50 || k == 51 {
        (17 + (k - 50)) as nat
    } else if k == 34 || k == 35 {
        (19 + (k - 34)) as nat
    } else if k == 36 || k == 37 {
        21
    } else if k == 40 || k == 41 {
        (22 + (k - 40)) as nat
    } else if k == 42 || k == 43 {
        (24 + (k - 42)) as nat
    } else if k == 86 {
        26
    } else {
        99
    }
}

/// Element `e` of buffer `k` before event `i` (state `i`, 0 to 64).
pub open spec fn wit_val(i: nat, k: nat, e: nat) -> nat {
    if 70 <= k && k < 74 {
        let j = if k < 72 {
            (k - 70) as nat
        } else {
            (k - 68) as nat
        };
        if i <= j {
            0
        } else if k == 71 || k == 73 {
            2
        } else {
            1
        }
    } else if k == 24 || k == 25 || k == 30 || k == 31 {
        let j = if k == 24 {
            2nat
        } else if k == 25 {
            3nat
        } else if k == 30 {
            6nat
        } else {
            7nat
        };
        if i <= j {
            0
        } else if k == 25 || k == 31 {
            2
        } else {
            1
        }
    } else if k == 10 || k == 11 {
        let r = (k - 10) as nat;
        if i <= 8 + 14 + r {
            0
        } else if i <= 8 + 16 {
            r + 1
        } else if i <= 36 + 14 + r {
            3
        } else if i <= 36 + 16 {
            r + 1
        } else {
            3
        }
    } else if serve_place(k) < 99 {
        if i <= 8 + serve_place(k) {
            0
        } else if i <= 36 + serve_place(k) {
            serve_val(1, k, e)
        } else {
            serve_val(2, k, e)
        }
    } else {
        given_val(k, e)
    }
}

/// The elements of buffer `k`: weights, gather buffers and logits 2, error words 2, words 7, the
/// rest 1.
pub open spec fn wit_elems(k: nat) -> nat {
    let k0 = named(k);
    if k0 == 44 || k0 == 45 || k0 == 76 || k0 == 77 || k0 == 81 || k0 == 84 {
        7
    } else if k0 == 26 || k0 == 32 || (36 <= k0 && k0 < 42) || k0 == 66 || k0 == 67 {
        2
    } else {
        1
    }
}

/// Every value the run stores is 0, 1, 2 or 3.
pub proof fn lemma_witness_val_range(i: nat, k: nat, e: nat)
    ensures
        wit_val(i, k, e) <= 3,
{
}

// ---------------------------------------------------------------- Bytes
/// The integer tables: input rows, tokens, words, positions on the ranks, their staging and the
/// inboxes'.
pub open spec fn is_int_buf(k: nat) -> bool {
    let k0 = named(k);
    is_row_buf(k) || (42 <= k0 && k0 < 48) || (76 <= k0 && k0 < 80) || k0 == 81 || k0 == 82 || k0
        == 84 || k0 == 85 || k0 == 86
}

/// The cells of the input rows and the words are 4 bytes; positions and tokens 8; BF16 cells 2.
pub open spec fn cell_width(k: nat) -> nat {
    let k0 = named(k);
    if k0 == 44 || k0 == 45 || k0 == 76 || k0 == 77 || k0 == 81 || k0 == 84 || is_row_buf(k) {
        4
    } else if is_int_buf(k) {
        8
    } else {
        2
    }
}

/// Address `x` is a byte of buffer `k`.
pub open spec fn in_buf(x: Addr, k: nat) -> bool {
    &&& is_witness_buffer(k)
    &&& x.device == run_device(k)
    &&& 256 * k <= x.offset < 256 * k + run_size(k)
}

pub open spec fn buf_bytes(k: nat) -> ISet<Addr> {
    ISet::new(|x: Addr| in_buf(x, k))
}

/// Byte `b` of the cell that holds value `v` in buffer `k`: BF16 bytes, or the little-endian bytes
/// of a small integer.
pub open spec fn cell_byte(k: nat, v: nat, b: nat) -> u8 {
    if is_int_buf(k) {
        if b == 0 {
            v as u8
        } else {
            0u8
        }
    } else if b == 0 {
        lo_byte(v)
    } else {
        hi_byte(v)
    }
}

/// The byte at `x` in state `i`.
pub open spec fn wit_byte(i: nat, x: Addr) -> u8 {
    let k = (x.offset / 256) as nat;
    let o = (x.offset % 256) as nat;
    if x.offset >= 0 && in_buf(x, k) {
        cell_byte(k, wit_val(i, k, o / cell_width(k)), o % cell_width(k))
    } else {
        0u8
    }
}

/// State `i`: every byte initialized. Opaque: read through `lemma_witness_mem`.
#[verifier::opaque]
pub open spec fn wit_mem(i: nat) -> Mem {
    Mem { bytes: IMap::new(|x: Addr| true, |x: Addr| wit_byte(i, x)) }
}

pub proof fn lemma_witness_mem(i: nat, x: Addr)
    ensures
        wit_mem(i).bytes.contains_key(x),
        wit_mem(i).bytes[x] == wit_byte(i, x),
{
    reveal(wit_mem);
}

/// The two bytes of element `e` of a BF16 buffer `k` in state `i`.
pub proof fn lemma_witness_cell(i: nat, k: nat, e: nat)
    requires
        is_witness_buffer(k),
        !is_int_buf(k),
        e < wit_elems(k),
    ensures
        wit_mem(i).bytes.contains_key(
            Addr { device: run_device(k), offset: (256 * k + 2 * e) as int },
        ),
        wit_mem(i).bytes.contains_key(
            Addr { device: run_device(k), offset: (256 * k + 2 * e + 1) as int },
        ),
        wit_mem(i).bytes[(Addr { device: run_device(k), offset: (256 * k + 2 * e) as int })]
            == lo_byte(wit_val(i, k, e)),
        wit_mem(i).bytes[(Addr { device: run_device(k), offset: (256 * k + 2 * e + 1) as int })]
            == hi_byte(wit_val(i, k, e)),
{
    let x0 = Addr { device: run_device(k), offset: (256 * k + 2 * e) as int };
    let x1 = Addr { device: run_device(k), offset: (256 * k + 2 * e + 1) as int };
    lemma_witness_mem(i, x0);
    lemma_witness_mem(i, x1);
    lemma_fundamental_div_mod_converse(x0.offset, 256, k as int, (2 * e) as int);
    lemma_fundamental_div_mod_converse(x1.offset, 256, k as int, (2 * e + 1) as int);
    lemma_fundamental_div_mod_converse((2 * e) as int, 2, e as int, 0);
    lemma_fundamental_div_mod_converse((2 * e + 1) as int, 2, e as int, 1);
}

/// Byte `b` of element `e` of an integer table `k` in state `i`: the value's low byte, then zeros.
pub proof fn lemma_witness_int_cell(i: nat, k: nat, e: nat, b: nat)
    requires
        is_witness_buffer(k),
        is_int_buf(k),
        e < wit_elems(k),
        b < cell_width(k),
    ensures
        wit_mem(i).bytes.contains_key(
            Addr { device: run_device(k), offset: (256 * k + cell_width(k) * e + b) as int },
        ),
        wit_mem(i).bytes[(Addr {
            device: run_device(k),
            offset: (256 * k + cell_width(k) * e + b) as int,
        })] == (if b == 0 {
            wit_val(i, k, e) as u8
        } else {
            0u8
        }),
{
    let w = cell_width(k);
    let x = Addr { device: run_device(k), offset: (256 * k + w * e + b) as int };
    lemma_witness_mem(i, x);
    if w == 4 {
        lemma_mul_upper_bound(w as int, 4, e as int, 6);
    } else {
        lemma_mul_upper_bound(w as int, 8, e as int, 0);
    }
    lemma_mul_nonnegative(w as int, e as int);
    assert(w * e + b < 29);
    lemma_fundamental_div_mod_converse(x.offset, 256, k as int, (w * e + b) as int);
    lemma_mul_is_commutative(w as int, e as int);
    lemma_fundamental_div_mod_converse((w * e + b) as int, w as int, e as int, b as int);
}

/// Record `k`'s arguments: the run's ints, and each buffer at its slot.
pub proof fn lemma_run_args(k: nat, b: BufferId)
    ensures
        run_args(k).ints == run_ints(),
        run_args(k).base.contains_key(b) <==> rec_buffer(k, b),
        rec_buffer(k, b) ==> run_args(k).base[b] == run_addr(rec_slot(k, b.0)),
{
    reveal(run_args);
}

/// A buffer of the plans' frames: a serving or a load buffer.
pub open spec fn run_buffer(b: BufferId) -> bool {
    is_serve_buffer(b) || is_load_buffer(b)
}

/// The buffers record `k` places: its plan's (the load plan's for record 0, the serving plan's
/// otherwise).
pub open spec fn rec_buffer(k: nat, b: BufferId) -> bool {
    if k == 0 {
        is_load_buffer(b)
    } else {
        is_serve_buffer(b)
    }
}

/// Record `k`'s integer arguments, first half.
pub proof fn lemma_run_ints_first_half(k: nat)
    ensures
        run_args(k).ints.contains_key(p_b()) && run_args(k).ints[p_b()] == 1,
        run_args(k).ints.contains_key(p_n()) && run_args(k).ints[p_n()] == 1,
        run_args(k).ints.contains_key(p_row()) && run_args(k).ints[p_row()] == elem_bytes(),
        run_args(k).ints.contains_key(p_h()) && run_args(k).ints[p_h()] == 1,
        run_args(k).ints.contains_key(p_hrow()) && run_args(k).ints[p_hrow()] == elem_bytes(),
        run_args(k).ints.contains_key(p_xrow()) && run_args(k).ints[p_xrow()] == row_elem_bytes(),
        run_args(k).ints.contains_key(p_rowb()) && run_args(k).ints[p_rowb()] == row_elem_bytes(),
        run_args(k).ints.contains_key(p_s()) && run_args(k).ints[p_s()] == 1,
        run_args(k).ints.contains_key(p_w()) && run_args(k).ints[p_w()] == 2,
        run_args(k).ints.contains_key(p_same()) && run_args(k).ints[p_same()] == 0,
        run_args(k).ints.contains_key(p_xb()) && run_args(k).ints[p_xb()] == 2,
        run_args(k).ints.contains_key(p_sb()) && run_args(k).ints[p_sb()] == 2,
        run_args(k).ints.contains_key(p_ab()) && run_args(k).ints[p_ab()] == 2,
        run_args(k).ints.contains_key(p_wb()) && run_args(k).ints[p_wb()] == 4,
        run_args(k).ints.contains_key(p_share()) && run_args(k).ints[p_share()] == 1,
        run_args(k).ints.contains_key(p_shrow()) && run_args(k).ints[p_shrow()] == elem_bytes(),
        run_args(k).ints.contains_key(p_v()) && run_args(k).ints[p_v()] == 2,
        run_args(k).ints.contains_key(p_vrow()) && run_args(k).ints[p_vrow()] == 2 * elem_bytes(),
{
    reveal(run_args);
}

/// Record `k`'s integer arguments, second half.
pub proof fn lemma_run_ints_second_half(k: nat)
    ensures
        run_args(k).ints.contains_key(p_hs()) && run_args(k).ints[p_hs()] == 1,
        run_args(k).ints.contains_key(p_hw()) && run_args(k).ints[p_hw()] == 2,
        run_args(k).ints.contains_key(p_nshare()) && run_args(k).ints[p_nshare()] == -1,
        run_args(k).ints.contains_key(p_qstride()) && run_args(k).ints[p_qstride()] == 0,
        run_args(k).ints.contains_key(p_hsb()) && run_args(k).ints[p_hsb()] == 2,
        run_args(k).ints.contains_key(p_hwb()) && run_args(k).ints[p_hwb()] == 4,
        run_args(k).ints.contains_key(p_shb()) && run_args(k).ints[p_shb()] == 2,
        run_args(k).ints.contains_key(p_gb()) && run_args(k).ints[p_gb()] == 4,
        run_args(k).ints.contains_key(p_lb()) && run_args(k).ints[p_lb()] == 4,
        run_args(k).ints.contains_key(p_tb()) && run_args(k).ints[p_tb()] == 8,
        run_args(k).ints.contains_key(p_nwb()) && run_args(k).ints[p_nwb()] == 2,
        run_args(k).ints.contains_key(p_errb()) && run_args(k).ints[p_errb()] == 4,
        run_args(k).ints.contains_key(p_errn()) && run_args(k).ints[p_errn()] == 2,
        run_args(k).ints.contains_key(p_world()) && run_args(k).ints[p_world()] == 2,
        run_args(k).ints.contains_key(p_wdb()) && run_args(k).ints[p_wdb()] == 28,
        run_args(k).ints.contains_key(p_posb()) && run_args(k).ints[p_posb()] == 8,
{
    reveal(run_args);
}

/// Record `k`'s integer arguments.
pub proof fn lemma_run_ints(k: nat)
    ensures
        run_args(k).ints.contains_key(p_b()) && run_args(k).ints[p_b()] == 1,
        run_args(k).ints.contains_key(p_n()) && run_args(k).ints[p_n()] == 1,
        run_args(k).ints.contains_key(p_row()) && run_args(k).ints[p_row()] == elem_bytes(),
        run_args(k).ints.contains_key(p_h()) && run_args(k).ints[p_h()] == 1,
        run_args(k).ints.contains_key(p_hrow()) && run_args(k).ints[p_hrow()] == elem_bytes(),
        run_args(k).ints.contains_key(p_xrow()) && run_args(k).ints[p_xrow()] == row_elem_bytes(),
        run_args(k).ints.contains_key(p_rowb()) && run_args(k).ints[p_rowb()] == row_elem_bytes(),
        run_args(k).ints.contains_key(p_s()) && run_args(k).ints[p_s()] == 1,
        run_args(k).ints.contains_key(p_w()) && run_args(k).ints[p_w()] == 2,
        run_args(k).ints.contains_key(p_same()) && run_args(k).ints[p_same()] == 0,
        run_args(k).ints.contains_key(p_xb()) && run_args(k).ints[p_xb()] == 2,
        run_args(k).ints.contains_key(p_sb()) && run_args(k).ints[p_sb()] == 2,
        run_args(k).ints.contains_key(p_ab()) && run_args(k).ints[p_ab()] == 2,
        run_args(k).ints.contains_key(p_wb()) && run_args(k).ints[p_wb()] == 4,
        run_args(k).ints.contains_key(p_share()) && run_args(k).ints[p_share()] == 1,
        run_args(k).ints.contains_key(p_shrow()) && run_args(k).ints[p_shrow()] == elem_bytes(),
        run_args(k).ints.contains_key(p_v()) && run_args(k).ints[p_v()] == 2,
        run_args(k).ints.contains_key(p_vrow()) && run_args(k).ints[p_vrow()] == 2 * elem_bytes(),
        run_args(k).ints.contains_key(p_hs()) && run_args(k).ints[p_hs()] == 1,
        run_args(k).ints.contains_key(p_hw()) && run_args(k).ints[p_hw()] == 2,
        run_args(k).ints.contains_key(p_nshare()) && run_args(k).ints[p_nshare()] == -1,
        run_args(k).ints.contains_key(p_qstride()) && run_args(k).ints[p_qstride()] == 0,
        run_args(k).ints.contains_key(p_hsb()) && run_args(k).ints[p_hsb()] == 2,
        run_args(k).ints.contains_key(p_hwb()) && run_args(k).ints[p_hwb()] == 4,
        run_args(k).ints.contains_key(p_shb()) && run_args(k).ints[p_shb()] == 2,
        run_args(k).ints.contains_key(p_gb()) && run_args(k).ints[p_gb()] == 4,
        run_args(k).ints.contains_key(p_lb()) && run_args(k).ints[p_lb()] == 4,
        run_args(k).ints.contains_key(p_tb()) && run_args(k).ints[p_tb()] == 8,
        run_args(k).ints.contains_key(p_nwb()) && run_args(k).ints[p_nwb()] == 2,
        run_args(k).ints.contains_key(p_errb()) && run_args(k).ints[p_errb()] == 4,
        run_args(k).ints.contains_key(p_errn()) && run_args(k).ints[p_errn()] == 2,
        run_args(k).ints.contains_key(p_world()) && run_args(k).ints[p_world()] == 2,
        run_args(k).ints.contains_key(p_wdb()) && run_args(k).ints[p_wdb()] == 28,
        run_args(k).ints.contains_key(p_posb()) && run_args(k).ints[p_posb()] == 8,
{
    lemma_run_ints_first_half(k);
    lemma_run_ints_second_half(k);
}

/// Record `k`'s buffer bases: every frame buffer has one, at its slot.
pub proof fn lemma_run_base(k: nat)
    ensures
        forall|b: BufferId| #[trigger] run_args(k).base.contains_key(b) <==> rec_buffer(k, b),
        forall|b: BufferId|
            rec_buffer(k, b) ==> #[trigger] run_args(k).base[b] == run_addr(rec_slot(k, b.0)),
{
    reveal(run_args);
}

/// The step graph's three steps.
pub proof fn lemma_run_step_graph()
    ensures
        run_step_graph().steps.len() == 3,
        run_step_graph().steps[0] == (Step {
            stage: load_stage(),
            parents: IMap::empty(),
            last: StepId(0),
        }),
        run_step_graph().steps[1] == (Step {
            stage: split_stage(),
            parents: IMap::empty().insert(load_edge(), StepId(0)),
            last: StepId(1),
        }),
        run_step_graph().steps[2] == (Step {
            stage: split_stage(),
            parents: IMap::empty().insert(load_edge(), StepId(0)).insert(EdgeId(0), StepId(1)),
            last: StepId(2),
        }),
{
    reveal(run_step_graph);
}

// ---------------------------------------------------------------- Events, units, records
pub open spec fn wit_stores(j: nat) -> ISet<Addr> {
    ISet::new(|x: Addr| exists|k: nat| writes_at(j, k) && #[trigger] in_buf(x, k))
}

pub open spec fn wit_loads(j: nat) -> ISet<Addr> {
    ISet::new(|x: Addr| exists|k: nat| reads_at(j, k) && #[trigger] in_buf(x, k))
}

/// Event `j`: state `j` to state `j + 1`, loading and storing whole buffers.
pub open spec fn wit_event(j: nat) -> EventExecution {
    EventExecution {
        m0: wit_mem(j),
        m1: wit_mem(j + 1),
        loads: wit_loads(j),
        stores: wit_stores(j),
    }
}

/// The one body value of the unit event `j` starts (item 0, body node 0): the cuts' slices, the
/// norms, parts, sum, final norms, shares, the gather's logits and the token. Copies and permutes
/// have none.
pub open spec fn wit_body(j: nat) -> Tensor {
    if j < 8 {
        if j == 1 || j == 5 {
            seq![2real]
        } else {
            seq![1real]
        }
    } else {
        let l = op_place(j);
        if l == 15 || l == 20 {
            seq![2real]
        } else if l == 16 {
            seq![3real]
        } else if l == 21 {
            seq![1real, 2real]
        } else {
            seq![1real]
        }
    }
}

pub open spec fn has_body(j: nat) -> bool {
    if j < 8 {
        host_place(j as int)
    } else {
        let l = op_place(j);
        12 <= l && l != 22 && l != 23 && l != 26 && l != 27
    }
}

pub open spec fn wit_body_values(j: nat) -> IMap<(int, int), Tensor> {
    IMap::new(|q: (int, int)| has_body(j) && q == (0int, 0int), |q: (int, int)| wit_body(j))
}

/// Unit `u` of record `k`. Opaque: read through `lemma_witness_unit`.
#[verifier::opaque]
pub open spec fn wit_unit(k: nat, u: nat) -> UnitEvent {
    UnitEvent {
        args: run_args(k),
        events: Seq::new(wit_n_events(k, u), |l: int| wit_event(op_index(k, u, l as nat))),
        body_values: wit_body_values(op_index(k, u, 0)),
    }
}

pub proof fn lemma_witness_unit(k: nat, u: nat)
    ensures
        wit_unit(k, u).args == run_args(k),
        wit_unit(k, u).events.len() == wit_n_events(k, u),
        forall|l: int|
            0 <= l < wit_n_events(k, u) ==> #[trigger] wit_unit(k, u).events[l] == wit_event(
                op_index(k, u, l as nat),
            ),
        wit_unit(k, u).body_values == wit_body_values(op_index(k, u, 0)),
{
    reveal(wit_unit);
}

/// Record `k`: step `k`; the load plan for record 0, the serving plan for records 1 and 2.
pub open spec fn wit_invocation(k: nat) -> PlanInvocation {
    PlanInvocation {
        steps: seq![StepId(k)],
        plan: if k == 0 {
            0
        } else {
            1
        },
        args: run_args(k),
        names: run_names(k),
        units: Seq::new(wit_n_units(k), |u: int| wit_unit(k, u as nat)),
    }
}

/// Plan `q` of the deployment (its units do not depend on the reference graph or the cut).
pub open spec fn wit_plan(q: nat) -> ExecutionPlan {
    if q == 0 {
        with_frame(load_plan(wit_codec()), load_frame(run_shape()))
    } else {
        with_frame(serve_plan(wit_codec()), serve_frame(run_shape()))
    }
}

/// The contract of unit `u` of plan `q`.
pub open spec fn wit_contract(q: nat, u: nat) -> KernelContract {
    split_contracts(wit_codec())[wit_plan(q).units[u as int].contract]
}

/// Event `j`'s launch records: its contract event's.
pub open spec fn op_launches(j: nat) -> Seq<Launch> {
    wit_contract(
        if j < 8 {
            0
        } else {
            1
        },
        op_unit(j),
    ).events[op_local(j) as int].launches
}

/// Event `j` has a launch on device `x`, one of the four (a part of it runs there).
pub open spec fn on_dev(j: nat, x: DeviceId) -> bool {
    x.0 < 4 && exists|l: int|
        0 <= l < op_launches(j).len() && #[trigger] op_launches(j)[l].device == x
}

/// Affine terms evaluated at memory `m` and arguments `a` (0 where a term does not evaluate).
pub open spec fn run_dims(m: Mem, a: Args, terms: Seq<Affine>) -> Seq<int> {
    Seq::new(
        terms.len(),
        |g: int|
            match eval_affine(m, a, Seq::empty(), terms[g]) {
                Some(v) => v,
                None => 0,
            },
    )
}

/// What launch `l` of event `j` received: its code, its slots' words at its record's arguments and
/// its start memory, its grid and block there.
pub open spec fn launch_sent(j: nat, l: int) -> Sent {
    let (launch, args, m) = (op_launches(j)[l], run_args(op_record(j)), wit_mem(j));
    Sent {
        code: launch.digest,
        words: received(launch, args, m),
        grid: run_dims(m, args, launch.grid),
        block: run_dims(m, args, launch.block),
        comm: comm_at(op_launches(j), l),
    }
}

/// What each launch of event `j` received, by its index in the event.
pub open spec fn op_sent(j: nat) -> IMap<nat, Sent> {
    IMap::new(|l: nat| l < op_launches(j).len(), |l: nat| launch_sent(j, l as int))
}

/// What the calls of event `j`'s part on device `x` received: one per launch on `x`, in contract
/// order.
pub open spec fn part_sent(j: nat, x: DeviceId) -> Seq<Sent> {
    let idx = launches_on(op_launches(j), x);
    Seq::new(idx.len(), |t: int| launch_sent(j, idx[t]))
}

/// Trace position `j`: event `j`, as the device ran it.
pub open spec fn wit_op(j: nat) -> DeviceOp {
    DeviceOp {
        step: op_record(j),
        plan: if j < 8 {
            0
        } else {
            1
        },
        unit: op_unit(j),
        local: op_local(j),
        sent: op_sent(j),
        staged: staged_of(j),
        unfinished: ISet::empty(),
        event: wit_event(j),
    }
}

// ---------------------------------------------------------------- The run
/// The clients' inputs: request `s` at step `s` (row `s`, words 0, position `s - 1`).
pub open spec fn wit_ingress() -> IMap<ValueId, Tensor> {
    IMap::new(
        |id: ValueId|
            (id.step == StepId(1) || id.step == StepId(2)) && (id.node == n_x() || id.node
                == n_words() || id.node == n_pos()),
        |id: ValueId|
            if id.node == n_x() {
                seq![id.step.0 as real]
            } else if id.node == n_words() {
                Seq::new(7, |e: int| 0real)
            } else {
                seq![(id.step.0 - 1) as real]
            },
    )
}

pub open spec fn wit_weights() -> IMap<GraphNodeId, Tensor> {
    IMap::empty().insert(n_w(), seq![1real, 2real]).insert(n_hw(), seq![1real, 2real])
}

/// The two emissions: each serving step's token, which the record's readback (unit 25) copies to
/// the host, read through the serving plan's exit `readback_stored` (exit index 4) by the host's
/// read (unit 26).
pub open spec fn wit_emitted() -> Seq<Emission> {
    seq![
        Emission {
            value: ValueId { step: StepId(1), node: n_token() },
            out: seq![1real],
            invocation: 1,
            via: 4,
            read: EventRef { step: 1, unit: 26, local: 0 },
        },
        Emission {
            value: ValueId { step: StepId(2), node: n_token() },
            out: seq![1real],
            invocation: 2,
            via: 4,
            read: EventRef { step: 2, unit: 26, local: 0 },
        },
    ]
}

/// The run. Opaque: read through `lemma_wit_run`.
#[verifier::opaque]
pub open spec fn wit_run() -> Run {
    Run {
        step_graph: run_step_graph(),
        invocations: seq![wit_invocation(0), wit_invocation(1), wit_invocation(2)],
        ingress: wit_ingress(),
        weights: wit_weights(),
        engine_fed: ISet::empty(),
        emitted: wit_emitted(),
        trace: DeviceTrace { mem0: wit_mem(0), ops: Seq::new(64, |j: int| wit_op(j as nat)) },
        logs: run_logs(),
        sid: 0,
        captured: IMap::empty(),
        given: run_given(),
    }
}

pub proof fn lemma_wit_run()
    ensures
        wit_run().step_graph == run_step_graph(),
        wit_run().invocations.len() == 3,
        wit_run().invocations[0] == wit_invocation(0),
        wit_run().invocations[1] == wit_invocation(1),
        wit_run().invocations[2] == wit_invocation(2),
        wit_run().ingress == wit_ingress(),
        wit_run().weights == wit_weights(),
        wit_run().emitted == wit_emitted(),
        wit_run().trace.mem0 == wit_mem(0),
        wit_run().trace.ops.len() == 64,
        forall|j: int| 0 <= j < 64 ==> #[trigger] wit_run().trace.ops[j] == wit_op(j as nat),
        wit_run().logs == run_logs(),
        wit_run().sid == 0,
        wit_run().captured == IMap::<(DeviceId, nat), RecordedGraph>::empty(),
        wit_run().given == run_given(),
{
    reveal(wit_run);
}

/// The deployment the run is of, at the run's shape and codec.
pub open spec fn wit_d(g1: OperatorGraph, p: WeightCuts) -> Deployment {
    d_split(g1, p, run_shape(), wit_codec())
}

pub proof fn lemma_witness_contract_of(g1: OperatorGraph, p: WeightCuts, q: nat, u: nat)
    requires
        q < 2,
    ensures
        wit_d(g1, p).plans.len() == 2,
        wit_d(g1, p).plans[q as int] == wit_plan(q),
        contract_of(wit_d(g1, p), q, u as int) == wit_contract(q, u),
{
}

} // verus!
