//! Numbers rounded to FP8 (E4M3) or FP4 (E2M1), with a power of two as the scale of each group. For
//! a group `x`, with `T` the format's largest number:
//!
//! ```text
//! S      = least power of two, no less than 2^-least, with S T >= largest |x_i| of the group
//! Q(x)_i = E(x_i / S) S
//! ```
//!
//! A kernel may allow scales below `2^-least`. For FP8 with `least` 22, that changes no number of
//! `2^-28` or more, and a smaller one by at most `2^-32`: another power of two as the scale gives
//! the same number, except where the format is at its smallest exponent. vLLM's kernel goes down to
//! `2^-33`. How far a kernel's result may be from the exact one is set by the kernel tests.
//!
//! It differs from [`crate::fp8`] in two ways: the least scale is a word, and FP4 is supported too.
//! `E` is the only rounding in the meaning.
#[cfg(verus_keep_ghost)]
use crate::grid::e4m3;
#[cfg(verus_keep_ghost)]
use crate::scale::{doubled_to, largest_size};
#[cfg(verus_keep_ghost)]
use coral_math::{field::pow2_real, index::row};
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, one_each, unlimited};
use coral_graph_ir::plugin::op::{unlimited_exec, OpClass, OpSpec, PortBound};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/quant-mx`. Words: length, group, bits, least. Input: `length` numbers, in groups of
/// `group`. `bits` is 8 for FP8 E4M3 and 4 for FP4 E2M1. The result is each number rounded with its
/// group's scale.
pub struct QuantMx;

/// The numbers of the FP4 codes 0 to 7, in order; the fourth bit is the sign.
// verus-lint: allow(no-new-open-spec): the format's eight numbers
pub open spec fn e2m1_size(code: nat) -> real {
    seq![0real, 0.5real, 1real, 1.5real, 2real, 3real, 4real, 6real][code as int]
}

/// The code of the FP4 number nearest to `v`, for `v` of at least 0. A `v` halfway between two
/// neighbours gets the even code. Above 6, the code is that of 6.
#[verifier::opaque]
pub open spec fn e2m1_code(v: real) -> nat {
    if v <= 0.25real {
        0
    } else if v < 0.75real {
        1
    } else if v <= 1.25real {
        2
    } else if v < 1.75real {
        3
    } else if v <= 2.5real {
        4
    } else if v < 3.5real {
        5
    } else if v <= 5real {
        6
    } else {
        7
    }
}

/// **`E2M1(v)`**: the nearest FP4 number.
// verus-lint: allow(no-new-open-spec): the rounding, read by the claim
pub open spec fn e2m1(v: real) -> real {
    if v >= 0real {
        e2m1_size(e2m1_code(v))
    } else {
        -e2m1_size(e2m1_code(-v))
    }
}

/// The largest number of the format `bits`.
// verus-lint: allow(no-new-open-spec): one number a format
pub open spec fn top_of(bits: nat) -> real {
    if bits == 8 {
        448real
    } else {
        6real
    }
}

/// The scale of a group whose largest magnitude is `a`: `2^-least`, doubled until `a` divided by it
/// is at most the format's largest number.
// verus-lint: allow(no-new-open-spec): the scale by its rule
pub open spec fn mx_scale(a: real, bits: nat, least: nat) -> real {
    let low = pow2_real(-least);
    low * doubled_to(1real, a / (low * top_of(bits)))
}

/// The number of the format `bits` that represents `x` with the scale `s`.
// verus-lint: allow(no-new-open-spec): the meaning at one number
pub open spec fn mx_code(x: real, s: real, bits: nat) -> real {
    if bits == 8 {
        e4m3(x / s)
    } else {
        e2m1(x / s)
    }
}

/// `x` rounded to the format `bits` with the scale `s`.
// verus-lint: allow(no-new-open-spec): the meaning at one number
pub open spec fn mx_rounded(x: real, s: real, bits: nat) -> real {
    mx_code(x, s, bits) * s
}

/// Number `i` of `x`, rounded with the scale of its group.
// verus-lint: allow(no-new-open-spec): the formula, which the experts use too
pub open spec fn mx_at(x: Tensor, group: nat, bits: nat, least: nat, i: int) -> real {
    mx_rounded(
        x[i],
        mx_scale(largest_size(row(x, group, (i / group as int) as nat)), bits, least),
        bits,
    )
}

/// Every number of `x`, rounded with the scale of its group.
// verus-lint: allow(no-new-open-spec): the formula for all numbers
pub open spec fn mx_row(x: Tensor, group: nat, bits: nat, least: nat) -> Tensor {
    Seq::new(x.len(), |i: int| mx_at(x, group, bits, least, i))
}

/// There is one input, of `length` numbers.
#[verifier::opaque]
pub open spec fn mx_shaped(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    ins.len() == 1 && ins[0].len() == 1 && ins[0][0].len() == w[0]
}

impl Named for QuantMx {
    open spec fn id() -> Seq<char> {
        "coral/quant-mx"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/quant-mx"
    }
}

impl OpSpec for QuantMx {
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
            0x95,
            0x0d,
            0x12,
            0xbd,
            0x38,
            0x18,
            0x4c,
            0x2f,
            0x34,
            0x12,
            0x95,
            0x89,
            0xbf,
            0x9b,
            0xf3,
            0xb2,
            0x4a,
            0x12,
            0xcd,
            0xd5,
            0xc2,
            0x71,
            0x09,
            0x66,
            0x2d,
            0x81,
            0x4f,
            0xca,
            0x8e,
            0xa7,
            0x51,
            0xc9,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[0] % w[1] == 0 && (w[2] == 4 || w[2] == 8)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if mx_shaped(w, ins) {
            Some(mx_row(ins[0][0], w[1], w[2], w[3]))
        } else {
            None
        }
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        Self::check(w)?;
        if lens.len() != 1 || lens[0] != w[0] {
            return None;
        }
        proof {
            reveal(mx_shaped);
            reveal(one_each);
            let ghost ins = seq![seq![Seq::new(w@[0] as nat, |i: int| 0real)]];
            assert(one_each(ins, lens@));
            assert(Self::exact(attr_words(w@), ins) is Some);
        }
        Some(w[0])
    }

    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[0] % w[1] == 0 && (w[2] == 4 || w[2] == 8) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

} // verus!
