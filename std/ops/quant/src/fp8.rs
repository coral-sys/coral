//! FP8's activation quantizer. Each row of `width` numbers is cut into groups of `group`. For a
//! group `x`:
//!
//! ```text
//! a      = max(10^-10, largest |x_i| of the group)          scale_form 0 and 1
//! a      = max(1 / 512, largest |x_i| of the group)         scale_form 2
//! S(a)   = a / 448                                          scale_form 0 and 2
//! S(a)   = least power of two >= max(10^-10, a / 448)       scale_form 1
//! Q(x)_i = E4M3(x_i / S(a)) S(a)
//! ```
//!
//! `E4M3` is the only rounding in the meaning; how a kernel computes the scale is not part of it.
//! Neither is the rounding of the weights: a stored weight is a number format.
//!
//! **The words from a checkpoint.** `width` is the input width of the linear that reads the result.
//! `group` is `quantization_config.weight_block_size[1]`. `scale_form` follows
//! `quantization_config.scale_fmt`: 0 if it is absent, 1 if it is `"ue8m0"`.
//! Form 2 is no word of a checkpoint. vLLM rounds the numbers between the two products of an expert
//! by a kernel of its own (`silu_and_mul_per_block_quant`), whose least scale is `1 / (448 * 512)`
//! where the rounding of a row has a least magnitude of `10^-10`:
//! `max(a / 448, 1 / (448 * 512)) = max(a, 1 / 512) / 448`.
//!
//! **Edge cases.** A group of zeros gives zeros. In forms 0 and 2 the largest magnitude of a group
//! always gets the code of 448 if it is at least the least magnitude of the form. Infinity and NaN
//! are not real numbers, so nothing is said about them.
//!
//! **What a test of the group size must avoid.** Two scales that differ by a power of two give the
//! same numbers, except for the smallest values. So a wrong group size goes unnoticed on such
//! inputs (`448, 100, 7, 1.5625` in groups of 2 and of 4), and often in form 1. Such a test should
//! use form 0 and groups whose magnitudes do not differ by a power of two.
#[cfg(verus_keep_ghost)]
use crate::grid::e4m3;
#[cfg(verus_keep_ghost)]
use crate::scale::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::row;
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::unlimited;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, one_each};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/quant-fp8-e4m3`. Words: places, width, group, scale_form. Input: `places` rows of
/// `width`. The result has the input's shape, each element rounded with its group's scale.
pub struct QuantFp8;

/// Why attribute words are refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum QuantRefused {
    /// There are not exactly four.
    Count,
    /// `places` is 0.
    NoPlaces,
    /// `width` is 0.
    NoWidth,
    /// `group` is 0.
    NoGroup,
    /// `group` does not divide `width`.
    UnevenGroup,
    /// `scale_form` is above 2.
    ScaleForm,
}

/// Checks that the words describe an instance, and returns the first reason if they do not.
pub fn read_words(w: &[u64]) -> (r: Result<(), QuantRefused>)
    ensures
        r is Ok <==> QuantFp8::wf(attr_words(w@)),
{
    if w.len() != 4 {
        Err(QuantRefused::Count)
    } else if w[0] == 0 {
        Err(QuantRefused::NoPlaces)
    } else if w[1] == 0 {
        Err(QuantRefused::NoWidth)
    } else if w[2] == 0 {
        Err(QuantRefused::NoGroup)
    } else if !w[1].is_multiple_of(w[2]) {
        Err(QuantRefused::UnevenGroup)
    } else if w[3] > 2 {
        Err(QuantRefused::ScaleForm)
    } else {
        Ok(())
    }
}

/// There is one input, of `places * width` numbers.
#[verifier::opaque]
pub open spec fn quant_shaped(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    ins.len() == 1 && ins[0].len() == 1 && ins[0][0].len() == w[0] * w[1]
}

/// `x` rounded with the scale `t`: `E4M3(x / t) t`.
// verus-lint: allow(no-new-open-spec): the meaning at one element
pub open spec fn rounded_with(t: real, x: real) -> real {
    e4m3(x / t) * t
}

/// The numbers from which a result is computed: the input, and the magnitude of each of its groups.
/// `group` divides `width`, so no group extends into another row.
// verus-lint: allow(no-new-open-spec): the values of the formula
pub open spec fn quant_seen(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Seq<Seq<Tensor>> {
    seq![
        ins[0],
        seq![
            Seq::new(
                w[0] * w[1] / w[2],
                |g: int| group_magnitude(w[3], row(ins[0][0], w[2], g as nat)),
            ),
        ],
    ]
}

/// The result for an input and the magnitudes of its groups: element `i`, which is in group
/// `i / group`, rounded with that group's scale.
// verus-lint: allow(no-new-open-spec): the formula
pub open spec fn rounded_groups(w: Seq<nat>, seen: Seq<Seq<Tensor>>) -> Option<Tensor> {
    Some(
        Seq::new(
            w[0] * w[1],
            |i: int| rounded_with(scale_of(w[3], seen[1][0][i / w[2] as int]), seen[0][0][i]),
        ),
    )
}

/// The value of the quantizer. `None`: the input does not have the shape that the words give.
#[verifier::opaque]
pub open spec fn quant_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if quant_shaped(w, ins) {
        rounded_groups(w, quant_seen(w, ins))
    } else {
        None
    }
}

impl Named for QuantFp8 {
    open spec fn id() -> Seq<char> {
        "coral/quant-fp8-e4m3"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/quant-fp8-e4m3"
    }
}

impl OpSpec for QuantFp8 {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(1), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(1), None)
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
            0xb3,
            0xac,
            0x3b,
            0x7e,
            0x52,
            0x49,
            0xf5,
            0xcb,
            0x0d,
            0xb0,
            0x92,
            0xed,
            0xcc,
            0xfd,
            0x63,
            0x3e,
            0xa2,
            0xf5,
            0x28,
            0xa2,
            0x49,
            0xb7,
            0x29,
            0x4b,
            0x36,
            0x1f,
            0x5a,
            0x17,
            0xb1,
            0x0d,
            0x84,
            0x10,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[1] % w[2] == 0 && w[3] <= 2
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        quant_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if read_words(w).is_err() || lens.len() != 1 {
            return None;
        }
        let n = w[0].checked_mul(w[1])?;
        if lens[0] != n {
            return None;
        }
        proof {
            reveal(quant_exact);
            reveal(quant_shaped);
            reveal(one_each);
            let ghost ins = seq![seq![Seq::new(n as nat, |i: int| 0real)]];
            assert(one_each(ins, lens@));
            assert(Self::exact(attr_words(w@), ins) is Some);
        }
        Some(n)
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        match read_words(w) {
            Ok(()) => Some(OpKind::Continuous),
            Err(_) => None,
        }
    }
}

} // verus!
