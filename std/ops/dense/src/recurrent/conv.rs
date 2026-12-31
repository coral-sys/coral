//! The short causal convolution: each channel by itself, over its last inputs. The state holds the
//! past inputs that the next step needs.
use super::*;
use crate::places::{check_number_format, lens_are, product};
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::{index::row, linalg::xdot, vector::silu};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::unlimited;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_spec::model::graph::OpKind;

verus! {

// ---------------------------------------------------------------- conv-step
/// `coral/conv-step`. Words: channels, taps, format. Inputs, in order:
/// - the state of the step before, or none: the last `taps` rows of `channels` inputs, oldest
///   first;
/// - the step's own `channels` inputs;
/// - the weight as checkpoints store it: `channels` rows of `taps + 1`, each with the oldest
///   input's weight first.
///
/// Each channel's result is the activation (`silu`) of the weighted sum of its last `taps + 1`
/// inputs.
pub struct ConvStep;

/// The last `taps + 1` inputs of channel `c`, oldest first.
// verus-lint: allow(no-new-open-spec): what one channel of the convolution reads
pub open spec fn last_inputs(old: Tensor, x: Tensor, taps: nat, c: nat) -> Tensor {
    Seq::new(taps, |k: int| old[k * x.len() + c]).push(x[c as int])
}

/// The value of `conv-step`.
#[verifier::opaque]
pub open spec fn conv_step_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let (channels, taps) = (w[0], w[1]);
    if ins.len() == 3 && state_fits(ins[0], taps * channels) && holds(ins[1], channels) && holds(
        ins[2],
        channels * (taps + 1),
    ) {
        let old = state_or_zeros(ins[0], taps * channels);
        Some(
            Seq::new(
                channels,
                |c: int|
                    silu(
                        xdot(
                            last_inputs(old, ins[1][0], taps, c as nat),
                            row(ins[2][0], taps + 1, c as nat),
                        ),
                    ),
            ),
        )
    } else {
        None
    }
}

/// The lengths of one member of each input of `conv-step`, or `None` if one of them overflows a
/// `u64`.
fn conv_lens(w: &[u64]) -> (r: Option<[u64; 3]>)
    requires
        w@.len() == 3,
    ensures
        r matches Some(l) ==> l@[0] == w@[1] * w@[0] && l@[1] == w@[0] && l@[2] == w@[0] * (w@[1]
            + 1),
{
    Some([product(w[1], w[0])?, w[0], product(w[0], w[1].checked_add(1)?)?])
}

impl Named for ConvStep {
    open spec fn id() -> Seq<char> {
        "coral/conv-step"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/conv-step"
    }
}

impl OpSpec for ConvStep {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(3), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(3), None)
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
            0xef,
            0x52,
            0xe2,
            0x29,
            0xfd,
            0x4e,
            0x5e,
            0x0a,
            0xd5,
            0x86,
            0x4f,
            0x9e,
            0x75,
            0x55,
            0x52,
            0xc6,
            0x16,
            0x9e,
            0x64,
            0x84,
            0x38,
            0x6d,
            0x80,
            0x3c,
            0xc3,
            0x26,
            0xe0,
            0x27,
            0x45,
            0x0b,
            0xf6,
            0x5c,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 3 && w[0] >= 1 && w[1] >= 1 && (w[2] == 0 || w[2] == 1)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        conv_step_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            reveal(conv_step_exact);
        }
        if w.len() != 3 {
            return None;
        }
        let l = conv_lens(w)?;
        if lens_are(lens, &[Some(l[0]), Some(l[1]), Some(l[2])]) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(lens@ =~= l@);
                assert(conv_step_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            Some(w[0])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 3 && w[0] >= 1 && w[1] >= 1 && check_number_format(w[2]) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------- conv-shift
/// `coral/conv-shift`. Words: channels, taps. Inputs: the state and the step's own inputs, as in
/// [`ConvStep`]. The result is the state that the next step starts from: the oldest row is dropped
/// and the step's own row comes last. It is a copy, so a kernel must keep the bits.
pub struct ConvShift;

/// The value of `conv-shift`.
#[verifier::opaque]
pub open spec fn conv_shift_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let (channels, taps) = (w[0], w[1]);
    if taps >= 1 && ins.len() == 2 && state_fits(ins[0], taps * channels) && holds(
        ins[1],
        channels,
    ) {
        let old = state_or_zeros(ins[0], taps * channels);
        Some(old.skip(channels as int) + ins[1][0])
    } else {
        None
    }
}

impl Named for ConvShift {
    open spec fn id() -> Seq<char> {
        "coral/conv-shift"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/conv-shift"
    }
}

impl OpSpec for ConvShift {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(2), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(2), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Exact
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xcb,
            0x57,
            0xb3,
            0x39,
            0x9a,
            0xf1,
            0xc1,
            0x9c,
            0x32,
            0x12,
            0xf3,
            0xa9,
            0x9c,
            0xd0,
            0x0c,
            0x58,
            0xc1,
            0x6d,
            0xd7,
            0xa4,
            0x31,
            0x8f,
            0x10,
            0xf7,
            0xc5,
            0xaa,
            0x6b,
            0x00,
            0x84,
            0x66,
            0xfa,
            0x11,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 2 && w[0] >= 1 && w[1] >= 1
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        conv_shift_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            reveal(conv_shift_exact);
        }
        if w.len() != 2 || w[1] < 1 {
            return None;
        }
        proof {
            let (channels, taps) = (w@[0] as int, w@[1] as int);
            vstd::arithmetic::mul::lemma_mul_inequality(1, taps, channels);
        }
        let want = [product(w[1], w[0]), Some(w[0])];
        if lens_are(lens, &want) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]));
                assert(want@[1] == Some(lens@[1]));
                assert(conv_shift_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            product(w[1], w[0])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 2 && w[0] >= 1 && w[1] >= 1 {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

} // verus!
