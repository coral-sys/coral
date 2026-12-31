//! **Experts whose products round their input**, as one operator: the sum of the outputs of a
//! token's chosen experts, each multiplied by its share. So a plan that spreads the experts over
//! several GPUs needs only one addition of their results.
#[cfg(verus_keep_ghost)]
use crate::humming::tiled::tiled_at;
#[cfg(verus_keep_ghost)]
use crate::mx::{e2m1_size, mx_code, mx_row};
#[cfg(verus_keep_ghost)]
use crate::scale::largest_size;
#[cfg(verus_keep_ghost)]
use coral_math::{field::pow2_real, index::row, linalg::xdot, sum::sum_range, vector::silu};
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, one_each, unlimited};
use coral_graph_ir::plugin::op::{unlimited_exec, OpClass, OpSpec, PortBound};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/rounded-experts`. Words: experts, chosen, width, inner, a limit as numerator and
/// denominator, group, least, block, from, count, format, form, shift.
///
/// `form` says how the bytes of the weights are read. Form 0 is that of the checkpoint, as
/// described for the inputs below. In form 1 the codes of each expert's two weights are laid out in
/// tiles ([`crate::humming::tiled`]), each weight as one matrix, and its scales are in the order of
/// [`crate::humming::card_scales`]; everything else is as in form 0.
///
/// Inputs, in order:
/// - a row of `width`;
/// - the numbers of `chosen` experts, and one share for each;
/// - the gate and up weights of `count` experts, the first of them number `from`: for each expert
///   the gate matrix of `inner` rows of `width`, then the up matrix of the same shape. They are
///   bytes of two FP4 codes each, the low half first;
/// - their scales, one byte for each `block` codes of a row: in form 0 the E8M0 byte `e` of the
///   checkpoint, which stands for `2^(e - 127)`, and in form 1 `e - shift`. The operator has a
///   value only if each `e` is one of the [`SCALES`] values directly above the shift, which are
///   those that the kernel can represent. So both forms accept the same checkpoints;
/// - the down weight of each of these experts, `width` rows of `inner`, as bytes of the same kind,
///   and its scales.
///
/// An expert gives `share * down(P(silu(gate(Q(x))) up(Q(x))))`. `Q` rounds to FP8 in groups of
/// `group` ([`crate::mx`], with `least` for its least scale). The gate is limited from above, and
/// the up on both sides. `P` rounds in the same groups by `exact_row`, whose scale is the group's
/// largest magnitude divided by 448 and need not be a power of two.
///
/// The result is the sum over the chosen experts. A chosen expert that is not among the `count`
/// adds nothing: another part of the experts has it. If the choice names none of all `experts`,
/// there is no value (`names_some`).
pub struct RoundedExperts;

/// Code `e` of codes that are stored two in a byte, the low half first.
// verus-lint: allow(no-new-open-spec): one half of a byte
pub open spec fn fp4_code(bytes: Tensor, e: int) -> int {
    let byte = bytes[e / 2].floor();
    if e % 2 == 0 {
        byte % 16
    } else {
        byte / 16 % 16
    }
}

/// The number of an FP4 code: its lower three bits are the size, the fourth is the sign.
// verus-lint: allow(no-new-open-spec): the meaning of a code
pub open spec fn fp4_value(code: int) -> real {
    if code >= 8 {
        -e2m1_size((code - 8) as nat)
    } else {
        e2m1_size(code as nat)
    }
}

/// How many different powers of two the scales of an FP4 matrix can have in a product. The H100's
/// product makes an FP8 number from a code and its scale: it adds the stored scale to the exponent
/// of the code's number. From 13 on, the exponent no longer fits its four bits.
pub const SCALES: u64 = 12;

/// The E8M0 byte `e` of a checkpoint is a scale of a matrix with the shift `shift`: it is one of
/// the [`SCALES`] values directly above the shift. No other byte is a scale. 255, which stands for
/// no number, is not one either, because every form requires `shift + SCALES` to be less than 255.
// verus-lint: allow(no-new-open-spec): which bytes are scales, said once
pub open spec fn is_scale(e: int, shift: nat) -> bool {
    shift < e <= shift + SCALES
}

/// The number of the stored scale `b`, from which `less` was subtracted: `2^(e - 127)` for the
/// checkpoint's byte `e = b + less`. A byte that is no scale has no number.
// verus-lint: allow(no-new-open-spec): the meaning of a stored scale
pub open spec fn scale_number(b: int, less: nat, shift: nat) -> Option<real> {
    if is_scale(b + less, shift) {
        Some(pow2_real(b + less - 127))
    } else {
        None
    }
}

/// The numbers of the scales in `bytes` (`scale_number`). The number at a byte that is no scale is
/// unspecified; users of this function require that all are scales.
// verus-lint: allow(no-new-open-spec): the meaning of a stored scale
pub open spec fn scale_powers(bytes: Tensor, less: nat, shift: nat) -> Tensor {
    Seq::new(bytes.len(), |i: int| scale_number(bytes[i].floor(), less, shift)->0)
}

/// Every one of the bytes is a scale (`is_scale`).
#[verifier::opaque]
pub open spec fn scales_ok(bytes: Tensor, less: nat, shift: nat) -> bool {
    forall|i: int| 0 <= i < bytes.len() ==> is_scale((#[trigger] bytes[i]).floor() + less, shift)
}

/// Number `(r, c)` of a matrix of `columns` FP4 numbers a row: the number of its code, times its
/// scale.
// verus-lint: allow(no-new-open-spec): the meaning of a stored FP4 number inside a product
pub open spec fn fp4_at(
    bytes: Tensor,
    scales: Tensor,
    columns: nat,
    block: nat,
    r: int,
    c: int,
) -> real {
    let e = r * columns + c;
    fp4_value(fp4_code(bytes, e)) * scales[e / block as int]
}

/// The same number for bytes in the form `kept.0`, where one matrix has `kept.1` rows.
// verus-lint: allow(no-new-open-spec): the meaning of a stored FP4 number inside a product, by the form of its bytes
pub open spec fn fp4_in(
    kept: (nat, nat),
    bytes: Tensor,
    scales: Tensor,
    columns: nat,
    block: nat,
    r: int,
    c: int,
) -> real {
    if kept.0 == 0 {
        fp4_at(bytes, scales, columns, block, r, c)
    } else {
        tiled_at(bytes, scales, kept.1, columns, block, r, c)
    }
}

/// The dot product of row `r` of such a matrix with `x`.
// verus-lint: allow(no-new-open-spec): a product with an FP4 matrix
pub open spec fn fp4_dot(
    kept: (nat, nat),
    bytes: Tensor,
    scales: Tensor,
    block: nat,
    r: int,
    x: Tensor,
) -> real {
    xdot(Seq::new(x.len(), |c: int| fp4_in(kept, bytes, scales, x.len(), block, r, c)), x)
}

/// The smaller of `x` and `limit`.
// verus-lint: allow(no-new-open-spec): the cut of a gate
pub open spec fn below(x: real, limit: real) -> real {
    if x <= limit {
        x
    } else {
        limit
    }
}

/// The number that was subtracted from the scale bytes: the shift in form 1, and 0 in the
/// checkpoint's own form.
// verus-lint: allow(no-new-open-spec): one word of the operator by the form
pub open spec fn taken_off(w: Seq<nat>) -> nat {
    if w[12] == 1 {
        w[13]
    } else {
        0
    }
}

/// The activation of the expert at `place` among the weights: what goes into the down product.
#[verifier::opaque]
pub open spec fn expert_inside(w: Seq<nat>, ins: Seq<Seq<Tensor>>, place: int) -> Tensor {
    let (inner, limit, x) = (w[3], w[4] as real / w[5] as real, mx_row(ins[0][0], w[6], 8, w[7]));
    Seq::new(
        inner,
        |i: int|
            {
                let gate = fp4_dot(
                    (w[12], 2 * inner),
                    ins[3][0],
                    scale_powers(ins[4][0], taken_off(w), w[13]),
                    w[8],
                    2 * place * inner + i,
                    x,
                );
                let up = fp4_dot(
                    (w[12], 2 * inner),
                    ins[3][0],
                    scale_powers(ins[4][0], taken_off(w), w[13]),
                    w[8],
                    (2 * place + 1) * inner + i,
                    x,
                );
                silu(below(gate, limit)) * -below(-below(up, limit), limit)
            },
    )
}

/// The scale of a group whose largest magnitude is `a`: `a / 448`, which maps `a` to the format's
/// largest number, but at least `10^-30`.
// verus-lint: allow(no-new-open-spec): the scale by its rule
pub open spec fn exact_scale(a: real) -> real {
    if a / 448real >= 1real / 1000000000000000000000000000000real {
        a / 448real
    } else {
        1real / 1000000000000000000000000000000real
    }
}

/// `x` rounded to FP8 in groups of `group`, each with its `exact_scale`.
// verus-lint: allow(no-new-open-spec): the formula for all numbers
pub open spec fn exact_row(x: Tensor, group: nat) -> Tensor {
    Seq::new(
        x.len(),
        |i: int|
            {
                let s = exact_scale(largest_size(row(x, group, (i / group as int) as nat)));
                mx_code(x[i], s, 8) * s
            },
    )
}

/// Number `e` of the output of the `j`-th chosen expert, times its share. 0 if the weights do not
/// include that expert.
// verus-lint: allow(no-new-open-spec): one expert's part of the sum
pub open spec fn expert_part(w: Seq<nat>, ins: Seq<Seq<Tensor>>, j: int, e: int) -> real {
    let place = ins[1][0][j].floor() - w[9];
    if 0 <= place < w[10] {
        ins[2][0][j] * fp4_dot(
            (w[12], w[2]),
            ins[5][0],
            scale_powers(ins[6][0], taken_off(w), w[13]),
            w[8],
            place * w[2] + e,
            exact_row(expert_inside(w, ins, place), w[6]),
        )
    } else {
        0real
    }
}

/// The length of each input.
// verus-lint: allow(no-new-open-spec): the shapes that the words give
pub open spec fn expert_lens(w: Seq<nat>) -> Seq<nat> {
    let codes = w[10] * (w[3] * w[2]);
    seq![w[2], w[1], w[1], codes, 2 * codes / w[8], codes / 2, codes / w[8]]
}

/// At least one of the numbers `ids` is that of an expert. All `experts` count, not only those
/// whose weights an operator has.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): which choices the operator has a value for, said once
pub open spec fn names_some(ids: Tensor, experts: nat) -> bool {
    exists|j: int| 0 <= j < ids.len() && 0 <= (#[trigger] ids[j]).floor() < experts
}

/// Each input is one tensor of the right length, each scale is one that the operator takes, and the
/// choice names an expert. A kernel need not be right for a row in use whose choices all name none:
/// it may take such a row for one that is not in use.
#[verifier::opaque]
pub open spec fn experts_fit(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    &&& ins.len() == 7
    &&& forall|i: int|
        0 <= i < 7 ==> (#[trigger] ins[i]).len() == 1 && ins[i][0].len() == expert_lens(w)[i]
    &&& scales_ok(ins[4][0], taken_off(w), w[13]) && scales_ok(ins[6][0], taken_off(w), w[13])
    &&& names_some(ins[1][0], w[0])
}

impl Named for RoundedExperts {
    open spec fn id() -> Seq<char> {
        "coral/rounded-experts"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/rounded-experts"
    }
}

impl OpSpec for RoundedExperts {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(7), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(7), None)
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
            0x80,
            0x19,
            0xbb,
            0x61,
            0x7a,
            0xec,
            0xc1,
            0x87,
            0x46,
            0xfa,
            0xd1,
            0xb1,
            0x66,
            0xce,
            0xa9,
            0xad,
            0xe4,
            0x4d,
            0x4a,
            0x52,
            0x5d,
            0xe0,
            0x6d,
            0x75,
            0x0e,
            0xc1,
            0x0f,
            0x2b,
            0xdc,
            0xa2,
            0xa8,
            0x28,
        ]
    }

    /// Each row of both matrices consists of whole bytes, blocks and groups, and the experts that
    /// the weights are for are among `experts`.
    open spec fn wf(w: Seq<nat>) -> bool {
        &&& w.len() == 14 && w[11] <= 1 && w[12] <= 1 && w[13] + SCALES < 255 && (w[12] == 1
            ==> w[2] % 64 == 0 && w[3] % 64 == 0)
        &&& w[2] >= 1 && w[3] >= 1 && w[4] >= 1 && w[5] >= 1 && w[6] >= 1 && w[8] >= 2 && w[8] % 2
            == 0
        &&& 1 <= w[1] <= w[0] && w[10] >= 1 && w[9] + w[10] <= w[0]
        &&& w[2] % w[6] == 0 && w[3] % w[6] == 0 && w[2] % w[8] == 0 && w[3] % w[8] == 0
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if experts_fit(w, ins) {
            Some(
                Seq::new(
                    w[2],
                    |e: int| sum_range(|j: int| expert_part(w, ins, j, e), 0, w[1] as int),
                ),
            )
        } else {
            None
        }
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        Self::check(w)?;
        let codes = w[10].checked_mul(w[3].checked_mul(w[2])?)?;
        let twice = codes.checked_mul(2)?;
        if lens.len() != 7 || lens[0] != w[2] || lens[1] != w[1] || lens[2] != w[1] || lens[3]
            != codes || lens[4] != twice / w[8] || lens[5] != codes / 2 || lens[6] != codes / w[8] {
            return None;
        }
        proof {
            let v = attr_words(w@);
            // The least scale that the operator takes, as the form stores it.
            let one = (v[13] + 1 - taken_off(v)) as int;
            // The input also needs a choice that names an expert: here all name the first.
            let ins = Seq::new(
                7,
                |i: int|
                    seq![
                        Seq::new(
                            lens@[i] as nat,
                            |j: int|
                                if i == 1 {
                                    0real
                                } else {
                                    one as real
                                },
                        ),
                    ],
            );
            assert(one_each(ins, lens@)) by {
                reveal(one_each);
            }
            assert(experts_fit(v, ins)) by {
                reveal(experts_fit);
                reveal(scales_ok);
                assert((one as real).floor() == one);
                assert(names_some(ins[1][0], v[0])) by {
                    reveal(names_some);
                    assert(0real.floor() == 0);
                    assert(ins[1][0][0] == 0real);
                }
                assert(lens@.map_values(|x: u64| x as nat) =~= expert_lens(v));
                assert forall|i: int| 0 <= i < 7 implies (#[trigger] ins[i]).len() == 1
                    && ins[i][0].len() == expert_lens(v)[i] by {
                    assert(lens@.map_values(|x: u64| x as nat)[i] == lens@[i] as nat);
                }
            }
            assert(Self::exact(v, ins) is Some);
        }
        Some(w[2])
    }

    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() != 14 || w[11] > 1 || w[12] > 1 || w[13] >= 255 - SCALES || w[12] == 1 && (w[2]
            % 64 != 0 || w[3] % 64 != 0) || w[2] < 1 || w[3] < 1 || w[4] < 1 || w[5] < 1 || w[6] < 1
            || w[8] < 2 || w[1] < 1 || w[10] < 1 {
            return None;
        }
        let last = w[9].checked_add(w[10])?;
        if w[1] <= w[0] && last <= w[0] && w[8] % 2 == 0 && w[2] % w[6] == 0 && w[3] % w[6] == 0
            && w[2] % w[8] == 0 && w[3] % w[8] == 0 {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

} // verus!
