//! Scaled formats: an element is a small code times a scale that a block of codes shares.
//!
//! - The codes are FP8 E4M3, FP8 E5M2 and FP4 E2M1. The scales are f32, bf16, E8M0 (a power of two)
//!   and E4M3.
//! - An element is the exact product of its code and its scales, and no number when one of them is
//!   none. This is said once, in `scalar_mul` of the codec trait's module.
//! - FP8 E4M3 codes alone are a plain format too (`Fp8E4m3`): a checkpoint stores them in one
//!   tensor and their scales in another.
//! - A file may hold the scales of FP8 codes in bf16 (kind 2) or as E8M0 bytes (kind 1). A plan has
//!   them in f32: that is the loaded form of both kinds, in which each element has the same value
//!   (`loaded_scales`).
//! - Which scale belongs to which code is not said here: a view gives an element's cells. So the
//!   size of a block is not among a format's words.
//! - `all_finite` does not judge a stored array of a scaled format (it answers `Unsupported`): the
//!   codes and the scales lie in different arrays, and a check must read all of them.
//!
//! Public texts, named below as OFP8 and MX: the OCP 8-bit Floating Point Specification, revision
//! 1.0, and the OCP Microscaling Formats (MX) Specification, version 1.0.
#[cfg(verus_keep_ghost)]
use crate::finite::lemma_bad_cell;
use crate::numeric::one_cell;
#[cfg(verus_keep_ghost)]
use crate::numeric::{bf16_layout, f32_layout, float_in, lemma_four_bytes, lemma_two_bytes};
#[cfg(verus_keep_ghost)]
use crate::numeric_edges::lemma_scale_le;
use crate::widened::{powers, push_widened};
#[cfg(verus_keep_ghost)]
use crate::widened::{lemma_powered_in, lemma_widened_in, powered, widened};
use coral_math::field::FieldLayout;
#[cfg(verus_keep_ghost)]
use coral_math::field::{
    exp_field, field_val, lemma_field_digits, magnitude, man_field, pow2_real, sign_field, Special,
};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_real_mul_within;
use coral_plan_ir::data::RealData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::{
    below_f32_end, cell_at, cells_finite, cells_within, no_scales, one_code, pairs_finite,
    scalar_mul, scales_same, within,
};
use coral_plan_ir::plugin::codec::{as_stored, CodecSpec, Finite, NumberFormat, Pairs, Within};
#[cfg(verus_keep_ghost)]
use crate::within::lemma_pow2_real_grows;
use crate::within::magnitudes_within;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::{lemma2_to64, lemma_pow2_adds, lemma_pow2_pos, pow2};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What a code means
/// FP8 E4M3 (OFP8 section 5.1, tables 1 and 2): no infinity, and one NaN pattern for each sign.
/// Trust assumption `number-formats`.
// verus-lint: allow(no-new-open-spec): the layout is the meaning of an E4M3 code
pub open spec fn e4m3_layout() -> FieldLayout {
    FieldLayout { exp_bits: 4, man_bits: 3, bias: 7, special: Special::FiniteOnly }
}

/// FP8 E5M2 (OFP8 section 5.1, tables 1 and 2): infinities and NaNs as in IEEE 754. Trust assumption `number-formats`.
// verus-lint: allow(no-new-open-spec): the layout is the meaning of an E5M2 code
pub open spec fn e5m2_layout() -> FieldLayout {
    FieldLayout { exp_bits: 5, man_bits: 2, bias: 15, special: Special::Ieee }
}

/// The magnitude that the low 3 bits of an FP4 E2M1 code name (MX section 5.3.3, table 5, by the
/// rule of section 5.3).
/// Trust assumption `number-formats`.
// verus-lint: allow(no-new-open-spec): the table is the meaning of an FP4 code
pub open spec fn e2m1_magnitude(low: nat) -> real {
    seq![0real, 0.5real, 1real, 1.5real, 2real, 3real, 4real, 6real][low as int]
}

/// The number of an FP4 E2M1 code (4 bits, the highest the sign). Every code is one: the format has
/// no infinity and no NaN (MX section 5.3.3).
// verus-lint: allow(no-new-open-spec): the meaning of an FP4 code; examples and readers unfold it
pub open spec fn e2m1_val(code: nat) -> Scalar {
    let size = e2m1_magnitude(code % 8);
    Scalar::Finite(
        if code / 8 % 2 == 1 {
            -size
        } else {
            size
        },
    )
}

/// The power of two that an E8M0 scale names (MX section 5.4.1, table 7): `2^(b - 127)`, and 255 is
/// NaN. It has no sign, no
/// zero and no infinity. Trust assumption `number-formats`.
// verus-lint: allow(no-new-open-spec): the meaning of an E8M0 scale; examples and readers unfold it
pub open spec fn ue8m0_val(b: u8) -> Scalar {
    if b == 255 {
        Scalar::NonFinite
    } else {
        Scalar::Finite(pow2_real(b - 127))
    }
}

// ---------------------------------------------------------------- What a scaled element means
/// The number of elements in one cell of codes of an FP8 format. An element's lane is below it.
pub const FP8_LANES: u64 = 1;

/// The number of elements in one cell of codes of an FP4 format. An element's lane is below it.
pub const FP4_LANES: u64 = 2;

/// The FP4 number at `lane` of a cell that holds two: lane 0 is the low half of the byte, lane 1
/// the high half.
/// Trust assumption `number-formats`.
// verus-lint: allow(no-new-open-spec): the order of two codes in a byte; examples and readers unfold it
// verus-lint: allow(bytes): a number format says what stored bytes mean
pub open spec fn e2m1_in(lane: int, b: Seq<u8>) -> Scalar {
    if b.len() != 1 || !(0 <= lane < FP4_LANES) {
        Scalar::NonFinite
    } else if lane == 0 {
        e2m1_val(b[0] as nat % 16)
    } else {
        e2m1_val(b[0] as nat / 16)
    }
}

/// The E8M0 scale in a cell of one byte.
// verus-lint: allow(no-new-open-spec): the meaning of a stored scale; examples and readers unfold it
// verus-lint: allow(bytes): a number format says what stored bytes mean
pub open spec fn ue8m0_in(b: Seq<u8>) -> Scalar {
    if b.len() == 1 {
        ue8m0_val(b[0])
    } else {
        Scalar::NonFinite
    }
}

/// The scale of an FP8 format in a cell that holds it as a float: `kind` 0 is an f32, and 2 a bf16,
/// which only a file has.
// verus-lint: allow(no-new-open-spec): the meaning of a stored scale; examples and readers unfold it
// verus-lint: allow(bytes): a number format says what stored bytes mean
pub open spec fn fp8_float_scale(kind: nat, b: Seq<u8>) -> Scalar {
    if kind == 0 {
        float_in(f32_layout(), 4, b)
    } else if kind == 2 {
        float_in(bf16_layout(), 2, b)
    } else {
        Scalar::NonFinite
    }
}

/// The scale of an FP8 format in a cell: `kind` 1 is an E8M0 byte, the others are floats.
// verus-lint: allow(no-new-open-spec): the meaning of a stored scale; examples and readers unfold it
// verus-lint: allow(bytes): a number format says what stored bytes mean
pub open spec fn fp8_scale_in(kind: nat, b: Seq<u8>) -> Scalar {
    if kind == 1 {
        ue8m0_in(b)
    } else {
        fp8_float_scale(kind, b)
    }
}

/// The kind of scale that an FP8 format's words name.
// verus-lint: allow(no-new-open-spec): the words of a format
pub open spec fn fp8_kind(w: Seq<nat>) -> nat {
    if w.len() == 1 {
        w[0]
    } else {
        0
    }
}

/// An FP8 format has one word, the kind of its scale.
// verus-lint: allow(no-new-open-spec): the words of a format
pub open spec fn fp8_words(w: Seq<nat>) -> bool {
    w.len() == 1 && w[0] < 3
}

/// The words of an FP8 format in a device's memory: f32 scales, whatever the file has.
// verus-lint: allow(no-new-open-spec): the words of a format
pub open spec fn fp8_loaded(w: Seq<nat>) -> Seq<nat> {
    if fp8_kind(w) == 1 || fp8_kind(w) == 2 {
        seq![0]
    } else {
        w
    }
}

/// The cells of an FP8 format: the code, then its scale.
// verus-lint: allow(no-new-open-spec): the widths of a format's cells
pub open spec fn fp8_cells(w: Seq<nat>) -> Seq<nat> {
    if fp8_kind(w) == 1 {
        seq![1, 1]
    } else if fp8_kind(w) == 2 {
        seq![1, 2]
    } else {
        seq![1, 4]
    }
}

/// The largest number of an FP8 format whose largest code is `7 2^exp`: that code times the largest
/// scale, which is `2^127`, the largest bf16, `255 2^120`, or the largest f32, `(2^24 - 1) 2^104`.
// verus-lint: allow(no-new-open-spec): the largest value of a format, which its edge proof unfolds
pub open spec fn fp8_largest(w: Seq<nat>, exp: u32) -> RealData {
    if fp8_kind(w) == 1 {
        RealData { num: 7, den: 1, exp2: (exp + 127) as u32 }
    } else if fp8_kind(w) == 2 {
        RealData { num: 1785, den: 1, exp2: (exp + 120) as u32 }
    } else {
        RealData { num: 117_440_505, den: 1, exp2: (exp + 104) as u32 }
    }
}

// ---------------------------------------------------------------- Shared proofs
/// `fp8_words`, decided.
fn fp8_words_ok(w: &[u64]) -> (ok: bool)
    ensures
        ok == fp8_words(attr_words(w@)),
{
    w.len() == 1 && w[0] < 3
}

/// `fp8_kind`, executable.
fn fp8_kind_exec(w: &[u64]) -> (kind: u64)
    ensures
        kind == fp8_kind(attr_words(w@)),
{
    if w.len() == 1 {
        w[0]
    } else {
        0
    }
}

/// `fp8_cells`, executable.
fn fp8_cells_exec(w: &[u64]) -> (c: Vec<u64>)
    ensures
        attr_words(c@) == fp8_cells(attr_words(w@)),
{
    let scale = match fp8_kind_exec(w) {
        1 => 1,
        2 => 2,
        _ => 4,
    };
    let c = vec![1, scale];
    assert(attr_words(c@) =~= fp8_cells(attr_words(w@)));
    c
}

/// `fp8_largest`, executable.
fn fp8_largest_exec(w: &[u64], exp: u32) -> (r: RealData)
    requires
        exp < 100,
    ensures
        r == fp8_largest(attr_words(w@), exp),
{
    match fp8_kind_exec(w) {
        1 => RealData { num: 7, den: 1, exp2: exp + 127 },
        2 => RealData { num: 1785, den: 1, exp2: exp + 120 },
        _ => RealData { num: 117_440_505, den: 1, exp2: exp + 104 },
    }
}

/// `fp8_loaded`, executable.
fn fp8_loaded_exec(w: &[u64]) -> (r: Vec<u64>)
    ensures
        attr_words(r@) == fp8_loaded(attr_words(w@)),
        fp8_loaded(fp8_loaded(attr_words(w@))) == fp8_loaded(attr_words(w@)),
{
    let kind = fp8_kind_exec(w);
    if kind == 1 || kind == 2 {
        let r = vec![0];
        assert(attr_words(r@) =~= seq![0nat]);
        r
    } else {
        as_stored(w)
    }
}

/// The scales `v` are the scales `bytes`, each widened from bf16 to f32.
// verus-lint: allow(bytes): scales as a file has them, and as a device does
spec fn wider_scales(bytes: Seq<u8>, v: Seq<u8>) -> bool {
    &&& bytes.len() % 2 == 0 && v.len() == 2 * bytes.len()
    &&& forall|k: int|
        0 <= k < bytes.len() / 2 ==> #[trigger] v.subrange(4 * k, 4 * k + 4) == widened(
            bytes.subrange(2 * k, 2 * k + 2),
        )
}

/// The f32 scales of an array that has them in bf16. `None`: the scales are of another kind,
/// `bytes` does not hold whole scales, or there are too many of them.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
fn fp8_wider_scales(w: &[u64], bytes: &[u8]) -> (r: Option<Vec<u8>>)
    requires
        fp8_kind(attr_words(w@)) != 1,
    ensures
        r matches Some(v) ==> {
            let (w0, w1) = (attr_words(w@), fp8_loaded(attr_words(w@)));
            &&& w0 == seq![2nat] && w1 == seq![0nat] && wider_scales(bytes@, v@)
            &&& one_code(fp8_cells(w0), fp8_cells(w1), 2, 4)
        },
        r is None ==> fp8_loaded(attr_words(w@)) == attr_words(w@) || no_scales(
            bytes@.len(),
            fp8_cells(attr_words(w@))[1],
            fp8_cells(fp8_loaded(attr_words(w@)))[1],
        ),
{
    if fp8_kind_exec(w) != 2 {
        return None;
    }
    assert(attr_words(w@) =~= seq![2nat]);
    assert(fp8_cells(seq![2nat])[1] == 2 && fp8_cells(seq![0nat])[1] == 4);
    if bytes.len() % 2 != 0 || bytes.len() > usize::MAX / 2 {
        return None;
    }
    let mut v: Vec<u8> = Vec::with_capacity(2 * bytes.len());
    push_widened(&mut v, bytes);
    proof {
        assert(fp8_cells(seq![0nat]) =~= seq![1nat, 4nat]);
        assert(seq![2nat] != seq![0nat]) by {
            assert(seq![2nat][0] != seq![0nat][0]);
        }
        assert forall|k: int| 0 <= k < bytes@.len() / 2 implies #[trigger] v@.subrange(
            4 * k,
            4 * k + 4,
        ) == widened(bytes@.subrange(2 * k, 2 * k + 2)) by {
            assert(v@.subrange(0 + 4 * k, 0 + 4 * k + 4) == widened(
                bytes@.subrange(2 * k, 2 * k + 2),
            ));
        }
    }
    Some(v)
}

/// With every code, a widened scale gives the same element as the stored one, where `a` reads the
/// scale as a bf16 and `b` as an f32.
proof fn lemma_wider_scales(
    from: Seq<u8>,
    to: Seq<u8>,
    a: spec_fn(Seq<u8>, Seq<u8>) -> Scalar,
    b: spec_fn(Seq<u8>, Seq<u8>) -> Scalar,
)
    requires
        wider_scales(from, to),
        forall|c: Seq<u8>, s: Seq<u8>, t: Seq<u8>|
            float_in(bf16_layout(), 2, s) == float_in(f32_layout(), 4, t) ==> #[trigger] a(c, s)
                == #[trigger] b(c, t),
    ensures
        scales_same(from, to, 2, 4, a, b),
{
    reveal(scales_same);
    let count = from.len() as int / 2;
    assert forall|c: Seq<u8>, e: int| 0 <= e < count implies #[trigger] b(c, cell_at(to, 4, e))
        == a(c, cell_at(from, 2, e)) by {
        let s = cell_at(from, 2, e);
        assert(cell_at(to, 4, e) == to.subrange(4 * e, 4 * e + 4));
        assert(cell_at(to, 4, e) == widened(s));
        lemma_widened_in(s);
        assert(a(c, s) == b(c, cell_at(to, 4, e)));
    }
}

/// The scales `v` are the E8M0 bytes `bytes`, each as an f32.
// verus-lint: allow(bytes): scales as a file has them, and as a device does
spec fn power_scales(bytes: Seq<u8>, v: Seq<u8>) -> bool {
    &&& v.len() == 4 * bytes.len()
    &&& forall|k: int|
        0 <= k < bytes.len() ==> #[trigger] v.subrange(4 * k, 4 * k + 4) == powered(bytes[k])
}

/// The f32 scales of an array that has them as E8M0 bytes. `None`: there are too many of them.
fn fp8_power_scales(w: &[u64], bytes: &[u8]) -> (r: Option<Vec<u8>>)
    requires
        fp8_kind(attr_words(w@)) == 1,
    ensures
        r matches Some(v) ==> {
            let (w0, w1) = (attr_words(w@), fp8_loaded(attr_words(w@)));
            &&& w0 == seq![1nat] && w1 == seq![0nat] && w1 != w0 && power_scales(bytes@, v@)
            &&& one_code(fp8_cells(w0), fp8_cells(w1), 1, 4)
        },
        r is None ==> no_scales(
            bytes@.len(),
            fp8_cells(attr_words(w@))[1],
            fp8_cells(fp8_loaded(attr_words(w@)))[1],
        ),
{
    proof {
        assert(attr_words(w@) =~= seq![1nat]);
        assert(fp8_cells(seq![1nat]) =~= seq![1nat, 1nat]);
        assert(fp8_cells(seq![0nat]) =~= seq![1nat, 4nat]);
        assert(seq![1nat] != seq![0nat]) by {
            assert(seq![1nat][0] != seq![0nat][0]);
        }
        assert(bytes@.len() as int / 1 == bytes@.len());
    }
    powers(bytes)
}

/// With every code, the f32 of an E8M0 scale gives the same element as the byte, where `a` reads
/// the scale as an E8M0 and `b` as an f32.
proof fn lemma_power_scales(
    from: Seq<u8>,
    to: Seq<u8>,
    a: spec_fn(Seq<u8>, Seq<u8>) -> Scalar,
    b: spec_fn(Seq<u8>, Seq<u8>) -> Scalar,
)
    requires
        power_scales(from, to),
        forall|c: Seq<u8>, s: Seq<u8>, t: Seq<u8>|
            ue8m0_in(s) == float_in(f32_layout(), 4, t) ==> #[trigger] a(c, s) == #[trigger] b(
                c,
                t,
            ),
    ensures
        scales_same(from, to, 1, 4, a, b),
{
    reveal(scales_same);
    assert(from.len() as int / 1 == from.len());
    assert forall|c: Seq<u8>, e: int| 0 <= e < from.len() implies #[trigger] b(c, cell_at(to, 4, e))
        == a(c, cell_at(from, 1, e)) by {
        let s = cell_at(from, 1, e);
        assert(s.len() == 1 && s[0] == from[e]);
        assert(cell_at(to, 4, e) == to.subrange(4 * e, 4 * e + 4));
        assert(cell_at(to, 4, e) == powered(from[e]));
        lemma_powered_in(from[e]);
        assert(a(c, s) == b(c, cell_at(to, 4, e)));
    }
}

/// The element that the bytes of a code and the bytes of its scale give.
type BesideScale = spec_fn(Seq<u8>, Seq<u8>) -> Scalar;

/// The f32 scales of an array that has them in another form. With every code, each gives the same
/// element as the stored scale: `a` reads a code with a stored scale, and `b` one with an f32.
/// `None`: the scales already are in the loaded form, `bytes` does not hold whole scales, or there
/// are too many of them.
fn fp8_f32_scales(w: &[u64], bytes: &[u8], a: Ghost<BesideScale>, b: Ghost<BesideScale>) -> (r:
    Option<Vec<u8>>)
    requires
        fp8_loaded(attr_words(w@)) != attr_words(w@) ==> forall|c: Seq<u8>, s: Seq<u8>, t: Seq<u8>|
            fp8_scale_in(fp8_kind(attr_words(w@)), s) == fp8_scale_in(0, t) ==> #[trigger] (a@)(
                c,
                s,
            ) == #[trigger] (b@)(c, t),
    ensures
        r matches Some(v) ==> {
            let (w0, w1) = (attr_words(w@), fp8_loaded(attr_words(w@)));
            let (n, m) = (fp8_cells(w0)[1], fp8_cells(w1)[1]);
            &&& w1 != w0 && one_code(fp8_cells(w0), fp8_cells(w1), n, m)
            &&& scales_same(bytes@, v@, n, m, a@, b@)
        },
        r is None ==> fp8_loaded(attr_words(w@)) == attr_words(w@) || no_scales(
            bytes@.len(),
            fp8_cells(attr_words(w@))[1],
            fp8_cells(fp8_loaded(attr_words(w@)))[1],
        ),
{
    if fp8_kind_exec(w) == 1 {
        let v = fp8_power_scales(w, bytes)?;
        proof {
            lemma_power_scales(bytes@, v@, a@, b@);
        }
        return Some(v);
    }
    let v = fp8_wider_scales(w, bytes)?;
    proof {
        assert(attr_words(w@)[0] != fp8_loaded(attr_words(w@))[0]);
        lemma_wider_scales(bytes@, v@, a@, b@);
    }
    Some(v)
}

/// The bits of a number of 1 byte.
pub(crate) proof fn lemma_one_byte(b: Seq<u8>)
    requires
        b.len() == 1,
    ensures
        crate::numeric::bits_of(b) == b[0],
{
    reveal_with_fuel(crate::numeric::bits_of, 2);
}

/// Two cells as a list, and their widths.
proof fn lemma_two_cells(a: Seq<u8>, b: Seq<u8>)
    ensures
        seq![a, b].len() == 2,
        seq![a, b][0] == a,
        seq![a, b][1] == b,
        seq![a, b].map_values(|c: Seq<u8>| c.len()) == seq![a.len(), b.len()],
{
    assert(seq![a, b].map_values(|c: Seq<u8>| c.len()) =~= seq![a.len(), b.len()]);
}

/// Three cells as a list, and their widths.
proof fn lemma_three_cells(a: Seq<u8>, b: Seq<u8>, c: Seq<u8>)
    ensures
        seq![a, b, c].len() == 3,
        seq![a, b, c][0] == a,
        seq![a, b, c][1] == b,
        seq![a, b, c][2] == c,
        seq![a, b, c].map_values(|c: Seq<u8>| c.len()) == seq![a.len(), b.len(), c.len()],
{
    assert(seq![a, b, c].map_values(|c: Seq<u8>| c.len()) =~= seq![a.len(), b.len(), c.len()]);
}

/// `lemma_field_digits` with the two powers of two given as numbers, so that a caller's digits are
/// arithmetic on constants.
proof fn lemma_code_digits(l: FieldLayout, bits: nat, s: nat, e: nat, m: nat, exps: nat, top: nat)
    requires
        exps == pow2(l.exp_bits),
        top == pow2(l.man_bits),
        s < 2,
        e < exps,
        m < top,
        bits == (s * exps + e) * top + m,
    ensures
        sign_field(l, bits) == s,
        exp_field(l, bits) == e,
        man_field(l, bits) == m,
{
    lemma_field_digits(l, bits, s, e, m);
}

/// The E4M3 code 0x7F is no number, and the code 0 is one.
proof fn lemma_e4m3_ends()
    ensures
        float_in(e4m3_layout(), 1, seq![0x7Fu8]) is NonFinite,
        float_in(e4m3_layout(), 1, seq![0u8]) is Finite,
{
    lemma2_to64();
    lemma_one_byte(seq![0x7Fu8]);
    lemma_one_byte(seq![0u8]);
    lemma_code_digits(e4m3_layout(), 0x7F, 0, 15, 7, 16, 8);
    lemma_code_digits(e4m3_layout(), 0, 0, 0, 0, 16, 8);
}

/// The E5M2 code 0x7C is no number, and the code 0 is one.
proof fn lemma_e5m2_ends()
    ensures
        float_in(e5m2_layout(), 1, seq![0x7Cu8]) is NonFinite,
        float_in(e5m2_layout(), 1, seq![0u8]) is Finite,
{
    lemma2_to64();
    lemma_one_byte(seq![0x7Cu8]);
    lemma_one_byte(seq![0u8]);
    lemma_code_digits(e5m2_layout(), 0x7C, 0, 31, 0, 32, 4);
    lemma_code_digits(e5m2_layout(), 0, 0, 0, 0, 32, 4);
}

/// An f32 of zero bytes is a number.
proof fn lemma_f32_zero()
    ensures
        float_in(f32_layout(), 4, seq![0u8, 0, 0, 0]) is Finite,
{
    lemma_four_bytes(seq![0u8, 0, 0, 0]);
    lemma2_to64();
    lemma_code_digits(f32_layout(), 0, 0, 0, 0, 256, 0x80_0000);
}

/// A bf16 of zero bytes is a number.
proof fn lemma_bf16_zero()
    ensures
        float_in(bf16_layout(), 2, seq![0u8, 0]) is Finite,
{
    lemma_two_bytes(seq![0u8, 0]);
    lemma2_to64();
    lemma_code_digits(bf16_layout(), 0, 0, 0, 0, 256, 128);
}

/// An FP8 scale of zero bytes is a number.
proof fn lemma_zero_scale(w: Seq<nat>) -> (b: Seq<u8>)
    requires
        fp8_words(w),
    ensures
        seq![1, b.len()] == fp8_cells(w),
        fp8_scale_in(w[0], b) is Finite,
{
    if w[0] == 1 {
        seq![0u8]
    } else if w[0] == 2 {
        lemma_bf16_zero();
        seq![0u8, 0]
    } else {
        lemma_f32_zero();
        seq![0u8, 0, 0, 0]
    }
}

/// Whether every byte is an E4M3 code that is a number: not 0x7F and not 0xFF.
fn e4m3_codes_finite(bytes: &[u8], read: Ghost<spec_fn(Seq<u8>) -> Scalar>) -> (r: Finite)
    requires
        forall|c: Seq<u8>| c.len() == 1 ==> #[trigger] (read@)(c) == float_in(e4m3_layout(), 1, c),
    ensures
        r is Yes ==> cells_finite(bytes@, 1, read@),
        r is No ==> !cells_finite(bytes@, 1, read@),
{
    let mut ok = true;
    // The index of a code that is no number, once one was found.
    let ghost mut bad: int = 0;
    let mut i: usize = 0;
    while i < bytes.len()
        invariant
            i <= bytes@.len(),
            ok ==> forall|k: int| 0 <= k < i ==> (#[trigger] bytes@[k]) % 128 != 127,
            !ok ==> 0 <= bad < i && bytes@[bad] % 128 == 127,
        decreases bytes@.len() - i,
    {
        if bytes[i] % 128 == 127 {
            ok = false;
            proof {
                bad = i as int;
            }
        }
        i += 1;
    }
    if !ok {
        proof {
            let c = cell_at(bytes@, 1, bad);
            assert(c.len() == 1 && c[0] == bytes@[bad]);
            lemma_e4m3_finite(c);
            lemma_bad_cell(bytes@, 1, bytes@.len() as int, read@, bad);
        }
        return Finite::No;
    }
    proof {
        reveal(cells_finite);
        assert forall|e: int| 0 <= e < bytes@.len() implies (read@)(
            #[trigger] cell_at(bytes@, 1, e),
        ) is Finite by {
            let c = cell_at(bytes@, 1, e);
            assert(c.len() == 1 && c[0] == bytes@[e]);
            lemma_e4m3_finite(c);
        }
    }
    Finite::Yes
}

/// An E4M3 code is a number exactly when its lower 7 bits are not all ones.
proof fn lemma_e4m3_finite(c: Seq<u8>)
    requires
        c.len() == 1,
    ensures
        c[0] % 128 != 127 <==> float_in(e4m3_layout(), 1, c) is Finite,
{
    lemma2_to64();
    lemma_one_byte(c);
    let code = c[0] as nat;
    assert(man_field(e4m3_layout(), code) == code % 8);
    assert(exp_field(e4m3_layout(), code) == code / 8 % 16);
}

/// **No E4M3 code is above the largest number that the format names** (`Fp8E4m3::format`, 448), by
/// the meaning of every code.
proof fn lemma_e4m3_largest(c: Seq<u8>)
    requires
        float_in(e4m3_layout(), 1, c) is Finite,
    ensures
        Fp8E4m3::format(seq![])->largest.val() == 448real,
        float_in(e4m3_layout(), 1, c) matches Scalar::Finite(v) && -448real <= v <= 448real,
{
    lemma2_to64();
    lemma_one_byte(c);
    let l = e4m3_layout();
    let code = c[0] as nat;
    let (e, m) = (code / 8 % 16, code % 8);
    assert(man_field(l, code) == m && exp_field(l, code) == e);
    let a = if e == 0 {
        m as real
    } else {
        (8 + m) as real
    };
    let j = if e == 0 {
        -9
    } else {
        e - 10
    };
    assert(magnitude(l, code) == a * pow2_real(j));
    assert(pow2_real(5) == 32real && pow2_real(4) == 16real);
    if e == 15 {
        assert(m <= 6);
        lemma_pow2_real_grows(5, 0);
        lemma_scale_le(a, pow2_real(j), 14real, 32real);
    } else {
        lemma_pow2_real_grows(j, (4 - j) as nat);
        lemma_scale_le(a, pow2_real(j), 15real, 16real);
    }
    assert(14real * 32real == 448real && 15real * 16real == 240real);
    let named = RealData { num: 448, den: 1, exp2: 0 };
    assert(named.val() == 448real / 1real * pow2(0) as real);
}

/// The largest exponent of a scale beside E4M3 codes: **a scale above `2^119` is refused.** The
/// largest code is 448, so a code times an accepted scale stays below `2^128`, where f32 ends
/// (`lemma_e4m3_pair`). Beyond that the format still says what the product is, but nothing says
/// what a kernel makes of it.
const MAX_SCALE_EXPONENT: u32 = 119;

/// Whether every E8M0 scale is at most `2^exp`. The byte 255, the only one that is no number, is
/// above the byte of every power that `exp` can name, so one comparison covers both. The first pass
/// only finds the largest byte, so it reads a file's scales at about the speed of memory. `Above`
/// gives the index of the first larger scale.
fn powers_within(scales: &[u8], exp: u32, read: Ghost<spec_fn(Seq<u8>) -> Scalar>) -> (r: Within)
    requires
        exp <= 127,
        forall|c: Seq<u8>| c.len() == 1 ==> #[trigger] (read@)(c) == ue8m0_in(c),
    ensures
        r is Yes ==> cells_within(scales@, 1, read@, exp as nat),
        r matches Within::Above(e) ==> e < scales@.len() && scales@[e as int] > 127 + exp,
        !(r is Unsupported),
{
    let most = 127 + exp as u8;
    let mut top: u8 = 0;
    // The index at which the largest byte was found.
    let ghost mut at: int = 0;
    let mut i: usize = 0;
    while i < scales.len()
        invariant
            i <= scales@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] scales@[k] <= top,
            top > 0 ==> 0 <= at < i && scales@[at] == top,
        decreases scales@.len() - i,
    {
        if scales[i] > top {
            top = scales[i];
            proof {
                at = i as int;
            }
        }
        i += 1;
    }
    if top > most {
        let mut first: usize = 0;
        while first < scales.len()
            invariant
                first <= scales@.len(),
                most == 127 + exp,
                forall|k: int| 0 <= k < first ==> #[trigger] scales@[k] <= most,
            decreases scales@.len() - first,
        {
            if scales[first] > most {
                return Within::Above(first);
            }
            first += 1;
        }
        // Not reached: the largest byte is above `most`, so the loop has returned.
        assert(scales@[at] > most);
        return Within::Above(first);
    }
    proof {
        reveal(cells_within);
        assert forall|e: int| 0 <= e < scales@.len() implies within(
            (read@)(#[trigger] cell_at(scales@, 1, e)),
            exp as nat,
        ) by {
            let c = cell_at(scales@, 1, e);
            assert(c.len() == 1 && c[0] == scales@[e]);
            lemma_power_within(c[0], exp as nat);
        }
    }
    Within::Yes
}

/// The byte `127 + exp` is the scale `2^exp`, and no byte below it is a larger one.
proof fn lemma_power_within(b: u8, exp: nat)
    requires
        exp <= 127,
        b <= 127 + exp,
    ensures
        within(ue8m0_val(b), exp),
{
    lemma_pow2_real_grows(b - 127, (127 + exp - b) as nat);
    assert(pow2_real(exp as int) == pow2(exp) as real);
}

/// If every code is a number and every scale is a number of at most `2^119`, the product of every
/// pair is a number below the end of f32.
proof fn lemma_e4m3_pairs(v: Seq<nat>, codes: Seq<u8>, scales: Seq<u8>)
    requires
        fp8_words(v),
        cells_finite(codes, 1, |c: Seq<u8>| float_in(e4m3_layout(), 1, c)),
        cells_within(
            scales,
            fp8_cells(v)[1],
            |x: Seq<u8>| fp8_scale_in(v[0], x),
            MAX_SCALE_EXPONENT as nat,
        ),
    ensures
        pairs_finite(
            codes,
            scales,
            fp8_cells(v)[0],
            fp8_cells(v)[1],
            |c: Seq<u8>, s: Seq<u8>| Fp8E4m3Blk::decode(v, 0, seq![c, s]),
        ),
{
    reveal(cells_finite);
    reveal(cells_within);
    reveal(pairs_finite);
    let m = fp8_cells(v)[1];
    let read = |c: Seq<u8>, s: Seq<u8>| Fp8E4m3Blk::decode(v, 0, seq![c, s]);
    assert forall|i: int, e: int|
        0 <= i < codes.len() as int / 1 && 0 <= e < scales.len() as int
            / m as int implies below_f32_end(
        #[trigger] read(cell_at(codes, 1, i), cell_at(scales, m, e)),
    ) by {
        lemma_e4m3_pair(v, cell_at(codes, 1, i), cell_at(scales, m, e));
    }
}

/// The same for one code and one scale.
proof fn lemma_e4m3_pair(v: Seq<nat>, c: Seq<u8>, x: Seq<u8>)
    requires
        v.len() == 1,
        float_in(e4m3_layout(), 1, c) is Finite,
        within(fp8_scale_in(v[0], x), MAX_SCALE_EXPONENT as nat),
    ensures
        below_f32_end(Fp8E4m3Blk::decode(v, 0, seq![c, x])),
{
    assert(seq![c, x][0] == c && seq![c, x][1] == x);
    let (a, b) = (float_in(e4m3_layout(), 1, c)->Finite_0, fp8_scale_in(v[0], x)->Finite_0);
    let most = pow2(MAX_SCALE_EXPONENT as nat) as real;
    assert(Fp8E4m3Blk::decode(v, 0, seq![c, x]) == Scalar::Finite(a * b));
    lemma_e4m3_largest(c);
    lemma_real_mul_within(a, b, 448real, most);
    lemma2_to64();
    lemma_pow2_pos(119);
    lemma_pow2_adds(9, 119);
    assert(pow2(128) == 512 * pow2(119));
    assert(pow2(128) as real == 512real * most);
}

/// Whether every E4M3 code times every scale is a number within the range of f32. Refused: a code
/// that is no number, and a scale that is none or is above `2^119`.
fn e4m3_pairs(w: &[u64], codes: &[u8], scales: &[u8]) -> (r: Pairs)
    ensures
        r is Yes ==> pairs_finite(
            codes@,
            scales@,
            fp8_cells(attr_words(w@))[0],
            fp8_cells(attr_words(w@))[1],
            |c: Seq<u8>, s: Seq<u8>| Fp8E4m3Blk::decode(attr_words(w@), 0, seq![c, s]),
        ),
{
    if w.len() != 1 {
        return Pairs::Unsupported;
    }
    let kind = fp8_kind_exec(w);
    let ghost code = |c: Seq<u8>| float_in(e4m3_layout(), 1, c);
    let ghost scale = |x: Seq<u8>| fp8_scale_in(kind as nat, x);
    match e4m3_codes_finite(codes, Ghost(code)) {
        Finite::Yes => {},
        Finite::No | Finite::Unsupported => return Pairs::Code,
    }
    let held = match kind {
        0 => magnitudes_within(scales, 4, MAX_SCALE_EXPONENT, Ghost(f32_layout()), Ghost(scale)),
        1 => powers_within(scales, MAX_SCALE_EXPONENT, Ghost(scale)),
        2 => magnitudes_within(scales, 2, MAX_SCALE_EXPONENT, Ghost(bf16_layout()), Ghost(scale)),
        _ => return Pairs::Unsupported,
    };
    match held {
        Within::Yes => {},
        Within::Above(e) => return Pairs::Scale(e),
        Within::Unsupported => return Pairs::Unsupported,
    }
    proof {
        let v = attr_words(w@);
        assert(v.len() == 1 && v[0] == kind as nat);
        lemma_e4m3_pairs(v, codes@, scales@);
    }
    Pairs::Yes
}

// ---------------------------------------------------------------- The formats
/// FP8 E4M3 codes alone, one in each cell: what a checkpoint's tensor of codes holds. The scales
/// are in a tensor of their own.
pub struct Fp8E4m3;

impl Named for Fp8E4m3 {
    open spec fn id() -> Seq<char> {
        "coral/fp8-e4m3"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/fp8-e4m3"
    }
}

impl CodecSpec for Fp8E4m3 {
    fn meaning_exec() -> [u8; 32] {
        [
            0xd7,
            0x0a,
            0x12,
            0x4d,
            0xfc,
            0xe5,
            0x5d,
            0x78,
            0xfc,
            0x3e,
            0x6e,
            0x0d,
            0xe3,
            0x83,
            0x99,
            0x7b,
            0x80,
            0xcd,
            0x38,
            0x9a,
            0x84,
            0x2c,
            0xc8,
            0x3e,
            0x88,
            0x9f,
            0x82,
            0xde,
            0xde,
            0x63,
            0x32,
            0x0d,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 0
    }

    /// Trust assumption `number-formats`.
    open spec fn format(w: Seq<nat>) -> NumberFormat {
        NumberFormat::Float { bits: 8, largest: RealData { num: 448, den: 1, exp2: 0 } }
    }

    fn format_exec(w: &[u64]) -> (f: NumberFormat) {
        NumberFormat::Float { bits: 8, largest: RealData { num: 448, den: 1, exp2: 0 } }
    }

    open spec fn cells(w: Seq<nat>) -> Seq<nat> {
        seq![1]
    }

    fn cells_exec(w: &[u64]) -> (c: Vec<u64>) {
        one_cell(1)
    }

    // verus-lint: allow(bytes): a number format says what stored bytes mean
    open spec fn decode(w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar {
        if 0 <= lane < FP8_LANES && cells.len() == 1 {
            float_in(e4m3_layout(), 1, cells[0])
        } else {
            Scalar::NonFinite
        }
    }

    proof fn lemma_word(w: Seq<nat>) {
    }

    proof fn lemma_float(w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>)) {
        lemma_e4m3_ends();
        let (bad, good) = (seq![seq![0x7Fu8]], seq![seq![0u8]]);
        assert(bad[0] == seq![0x7Fu8] && good[0] == seq![0u8]);
        assert(bad.map_values(|c: Seq<u8>| c.len()) =~= seq![1nat]);
        assert(good.map_values(|c: Seq<u8>| c.len()) =~= seq![1nat]);
        (bad, good)
    }

    open spec fn loaded(w: Seq<nat>) -> Seq<nat> {
        w
    }

    fn loaded_exec(w: &[u64]) -> (r: Vec<u64>) {
        as_stored(w)
    }

    fn loaded_scales(w: &[u64], bytes: &[u8]) -> (r: Option<Vec<u8>>) {
        None
    }

    fn check(w: &[u64]) -> (ok: bool) {
        w.is_empty()
    }

    fn all_finite(w: &[u64], bytes: &[u8]) -> (r: Finite) {
        proof {
            assert forall|c: Seq<u8>| c.len() == 1 implies #[trigger] Self::decode(
                attr_words(w@),
                0,
                seq![c],
            ) == float_in(e4m3_layout(), 1, c) by {
                assert(seq![c][0] == c);
            }
        }
        e4m3_codes_finite(bytes, Ghost(|c: Seq<u8>| Self::decode(attr_words(w@), 0, seq![c])))
    }
}

/// FP8 E4M3 codes with a scale for each block of them.
pub struct Fp8E4m3Blk;

impl Named for Fp8E4m3Blk {
    open spec fn id() -> Seq<char> {
        "coral/fp8-e4m3-blk"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/fp8-e4m3-blk"
    }
}

impl CodecSpec for Fp8E4m3Blk {
    fn meaning_exec() -> [u8; 32] {
        [
            0x24,
            0x12,
            0x41,
            0x69,
            0x9a,
            0xad,
            0x2d,
            0x5c,
            0x5e,
            0xb4,
            0x67,
            0x47,
            0x64,
            0x89,
            0xdf,
            0x3f,
            0x17,
            0xe2,
            0x62,
            0x5e,
            0x7f,
            0x73,
            0xfe,
            0x92,
            0x78,
            0xbe,
            0x9a,
            0xe0,
            0x02,
            0xea,
            0xef,
            0x04,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        fp8_words(w)
    }

    /// 448 times the largest scale. Trust assumption `number-formats`.
    open spec fn format(w: Seq<nat>) -> NumberFormat {
        NumberFormat::Float { bits: 8, largest: fp8_largest(w, 6) }
    }

    fn format_exec(w: &[u64]) -> (f: NumberFormat) {
        NumberFormat::Float { bits: 8, largest: fp8_largest_exec(w, 6) }
    }

    open spec fn cells(w: Seq<nat>) -> Seq<nat> {
        fp8_cells(w)
    }

    fn cells_exec(w: &[u64]) -> (c: Vec<u64>) {
        fp8_cells_exec(w)
    }

    // verus-lint: allow(bytes): a number format says what stored bytes mean
    open spec fn decode(w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar {
        if 0 <= lane < FP8_LANES && w.len() == 1 && cells.len() == 2 {
            scalar_mul(float_in(e4m3_layout(), 1, cells[0]), fp8_scale_in(w[0], cells[1]))
        } else {
            Scalar::NonFinite
        }
    }

    proof fn lemma_word(w: Seq<nat>) {
    }

    proof fn lemma_float(w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>)) {
        let scale = lemma_zero_scale(w);
        lemma_e4m3_blk_reads(w, scale);
        lemma_two_cells(seq![0x7Fu8], scale);
        lemma_two_cells(seq![0u8], scale);
        (seq![seq![0x7Fu8], scale], seq![seq![0u8], scale])
    }

    open spec fn loaded(w: Seq<nat>) -> Seq<nat> {
        fp8_loaded(w)
    }

    fn loaded_exec(w: &[u64]) -> (r: Vec<u64>) {
        fp8_loaded_exec(w)
    }

    fn loaded_scales(w: &[u64], bytes: &[u8]) -> (r: Option<Vec<u8>>) {
        let ghost (w0, w1) = (attr_words(w@), fp8_loaded(attr_words(w@)));
        fp8_f32_scales(
            w,
            bytes,
            Ghost(|c: Seq<u8>, s: Seq<u8>| Self::decode(w0, 0, seq![c, s])),
            Ghost(|c: Seq<u8>, s: Seq<u8>| Self::decode(w1, 0, seq![c, s])),
        )
    }

    fn check(w: &[u64]) -> (ok: bool) {
        fp8_words_ok(w)
    }

    fn pairs(w: &[u64], codes: &[u8], scales: &[u8]) -> (r: Pairs) {
        e4m3_pairs(w, codes, scales)
    }

    fn all_finite(w: &[u64], bytes: &[u8]) -> (r: Finite) {
        Finite::Unsupported
    }
}

/// FP8 E5M2 codes with a scale for each block of them.
pub struct Fp8E5m2Blk;

impl Named for Fp8E5m2Blk {
    open spec fn id() -> Seq<char> {
        "coral/fp8-e5m2-blk"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/fp8-e5m2-blk"
    }
}

impl CodecSpec for Fp8E5m2Blk {
    fn meaning_exec() -> [u8; 32] {
        [
            0xd2,
            0x9c,
            0x83,
            0x0d,
            0x34,
            0xa2,
            0x61,
            0xdb,
            0x9a,
            0x88,
            0xca,
            0x33,
            0x4b,
            0x01,
            0x73,
            0x69,
            0xbb,
            0x89,
            0x8c,
            0x74,
            0xa7,
            0xdc,
            0x62,
            0xff,
            0xf6,
            0x3f,
            0x8a,
            0x55,
            0x97,
            0xc4,
            0x77,
            0x19,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        fp8_words(w)
    }

    /// 57,344 times the largest scale. Trust assumption `number-formats`.
    open spec fn format(w: Seq<nat>) -> NumberFormat {
        NumberFormat::Float { bits: 8, largest: fp8_largest(w, 13) }
    }

    fn format_exec(w: &[u64]) -> (f: NumberFormat) {
        NumberFormat::Float { bits: 8, largest: fp8_largest_exec(w, 13) }
    }

    open spec fn cells(w: Seq<nat>) -> Seq<nat> {
        fp8_cells(w)
    }

    fn cells_exec(w: &[u64]) -> (c: Vec<u64>) {
        fp8_cells_exec(w)
    }

    // verus-lint: allow(bytes): a number format says what stored bytes mean
    open spec fn decode(w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar {
        if 0 <= lane < FP8_LANES && w.len() == 1 && cells.len() == 2 {
            scalar_mul(float_in(e5m2_layout(), 1, cells[0]), fp8_scale_in(w[0], cells[1]))
        } else {
            Scalar::NonFinite
        }
    }

    proof fn lemma_word(w: Seq<nat>) {
    }

    proof fn lemma_float(w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>)) {
        let scale = lemma_zero_scale(w);
        lemma_e5m2_blk_reads(w, scale);
        lemma_two_cells(seq![0x7Cu8], scale);
        lemma_two_cells(seq![0u8], scale);
        (seq![seq![0x7Cu8], scale], seq![seq![0u8], scale])
    }

    open spec fn loaded(w: Seq<nat>) -> Seq<nat> {
        fp8_loaded(w)
    }

    fn loaded_exec(w: &[u64]) -> (r: Vec<u64>) {
        fp8_loaded_exec(w)
    }

    fn loaded_scales(w: &[u64], bytes: &[u8]) -> (r: Option<Vec<u8>>) {
        let ghost (w0, w1) = (attr_words(w@), fp8_loaded(attr_words(w@)));
        fp8_f32_scales(
            w,
            bytes,
            Ghost(|c: Seq<u8>, s: Seq<u8>| Self::decode(w0, 0, seq![c, s])),
            Ghost(|c: Seq<u8>, s: Seq<u8>| Self::decode(w1, 0, seq![c, s])),
        )
    }

    fn check(w: &[u64]) -> (ok: bool) {
        fp8_words_ok(w)
    }

    fn all_finite(w: &[u64], bytes: &[u8]) -> (r: Finite) {
        Finite::Unsupported
    }
}

/// MXFP4 (MX section 5.2, table 1): FP4 E2M1 codes, two a byte, with an E8M0 scale for each block
/// of them.
pub struct MxFp4;

impl Named for MxFp4 {
    open spec fn id() -> Seq<char> {
        "coral/mxfp4"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/mxfp4"
    }
}

impl CodecSpec for MxFp4 {
    fn meaning_exec() -> [u8; 32] {
        [
            0x39,
            0x19,
            0x5f,
            0x7c,
            0x8a,
            0xf1,
            0x22,
            0xfa,
            0xfb,
            0xf0,
            0xa0,
            0x8d,
            0xf9,
            0x79,
            0x80,
            0x92,
            0x30,
            0x9c,
            0x8e,
            0xc6,
            0xdd,
            0x9b,
            0x0d,
            0x00,
            0x0a,
            0x75,
            0x87,
            0x47,
            0x7a,
            0x68,
            0x99,
            0xc7,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 0
    }

    /// 6 times the largest scale, `2^127`. Trust assumption `number-formats`.
    open spec fn format(w: Seq<nat>) -> NumberFormat {
        NumberFormat::Float { bits: 4, largest: RealData { num: 3, den: 1, exp2: 128 } }
    }

    fn format_exec(w: &[u64]) -> (f: NumberFormat) {
        NumberFormat::Float { bits: 4, largest: RealData { num: 3, den: 1, exp2: 128 } }
    }

    open spec fn cells(w: Seq<nat>) -> Seq<nat> {
        seq![1, 1]
    }

    fn cells_exec(w: &[u64]) -> (c: Vec<u64>) {
        let c = vec![1, 1];
        assert(attr_words(c@) =~= seq![1nat, 1]);
        c
    }

    // verus-lint: allow(bytes): a number format says what stored bytes mean
    open spec fn decode(w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar {
        if cells.len() == 2 {
            scalar_mul(e2m1_in(lane, cells[0]), ue8m0_in(cells[1]))
        } else {
            Scalar::NonFinite
        }
    }

    proof fn lemma_word(w: Seq<nat>) {
    }

    proof fn lemma_float(w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>)) {
        let (bad, good) = (seq![seq![0u8], seq![255u8]], seq![seq![0u8], seq![0u8]]);
        assert(bad[1][0] == 255 && good[1][0] == 0 && good[0].len() == 1);
        assert(bad.map_values(|c: Seq<u8>| c.len()) =~= seq![1nat, 1]);
        assert(good.map_values(|c: Seq<u8>| c.len()) =~= seq![1nat, 1]);
        (bad, good)
    }

    open spec fn loaded(w: Seq<nat>) -> Seq<nat> {
        w
    }

    fn loaded_exec(w: &[u64]) -> (r: Vec<u64>) {
        as_stored(w)
    }

    fn loaded_scales(w: &[u64], bytes: &[u8]) -> (r: Option<Vec<u8>>) {
        None
    }

    fn check(w: &[u64]) -> (ok: bool) {
        w.is_empty()
    }

    fn all_finite(w: &[u64], bytes: &[u8]) -> (r: Finite) {
        Finite::Unsupported
    }
}

/// NVFP4 (NVIDIA, "Introducing NVFP4 for Efficient and Accurate Low-Precision Inference"): FP4 E2M1
/// codes, two a byte, with an E4M3 scale for each block of them and one f32 scale for the tensor.
/// Both scales are factors. A file that stores the tensor's scale as a divisor holds another
/// format.
pub struct NvFp4;

impl Named for NvFp4 {
    open spec fn id() -> Seq<char> {
        "coral/nvfp4"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/nvfp4"
    }
}

impl CodecSpec for NvFp4 {
    fn meaning_exec() -> [u8; 32] {
        [
            0xde,
            0xbc,
            0x87,
            0x4f,
            0x0b,
            0x3c,
            0x79,
            0xbc,
            0xb8,
            0x4c,
            0x78,
            0x3d,
            0x54,
            0x4d,
            0x09,
            0x6b,
            0x5a,
            0xd6,
            0xa7,
            0x1b,
            0x5c,
            0x98,
            0x84,
            0x1a,
            0x06,
            0x42,
            0x02,
            0xe0,
            0x04,
            0x94,
            0x36,
            0x97,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 0
    }

    /// 6 times 448 times the largest f32: `21 (2^24 - 1) 2^111`. Trust assumption `number-formats`.
    open spec fn format(w: Seq<nat>) -> NumberFormat {
        NumberFormat::Float { bits: 4, largest: RealData { num: 352_321_515, den: 1, exp2: 111 } }
    }

    fn format_exec(w: &[u64]) -> (f: NumberFormat) {
        NumberFormat::Float { bits: 4, largest: RealData { num: 352_321_515, den: 1, exp2: 111 } }
    }

    open spec fn cells(w: Seq<nat>) -> Seq<nat> {
        seq![1, 1, 4]
    }

    fn cells_exec(w: &[u64]) -> (c: Vec<u64>) {
        let c = vec![1, 1, 4];
        assert(attr_words(c@) =~= seq![1nat, 1, 4]);
        c
    }

    // verus-lint: allow(bytes): a number format says what stored bytes mean
    open spec fn decode(w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar {
        if cells.len() == 3 {
            scalar_mul(
                scalar_mul(e2m1_in(lane, cells[0]), float_in(e4m3_layout(), 1, cells[1])),
                float_in(f32_layout(), 4, cells[2]),
            )
        } else {
            Scalar::NonFinite
        }
    }

    proof fn lemma_word(w: Seq<nat>) {
    }

    proof fn lemma_float(w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>)) {
        let whole = seq![0u8, 0, 0, 0];
        lemma_f32_zero();
        lemma_nvfp4_reads(w, whole);
        lemma_three_cells(seq![0u8], seq![0x7Fu8], whole);
        lemma_three_cells(seq![0u8], seq![0u8], whole);
        (seq![seq![0u8], seq![0x7Fu8], whole], seq![seq![0u8], seq![0u8], whole])
    }

    open spec fn loaded(w: Seq<nat>) -> Seq<nat> {
        w
    }

    fn loaded_exec(w: &[u64]) -> (r: Vec<u64>) {
        as_stored(w)
    }

    fn loaded_scales(w: &[u64], bytes: &[u8]) -> (r: Option<Vec<u8>>) {
        None
    }

    fn check(w: &[u64]) -> (ok: bool) {
        w.is_empty()
    }

    fn all_finite(w: &[u64], bytes: &[u8]) -> (r: Finite) {
        Finite::Unsupported
    }
}

/// `Fp8E4m3Blk` reads no number in the code 0x7F and a number in the code 0, each beside a scale
/// that is a number.
proof fn lemma_e4m3_blk_reads(w: Seq<nat>, scale: Seq<u8>)
    requires
        fp8_words(w),
        fp8_scale_in(w[0], scale) is Finite,
    ensures
        Fp8E4m3Blk::decode(w, 0, seq![seq![0x7Fu8], scale]) is NonFinite,
        Fp8E4m3Blk::decode(w, 0, seq![seq![0u8], scale]) is Finite,
{
    lemma_e4m3_ends();
    lemma_two_cells(seq![0x7Fu8], scale);
    lemma_two_cells(seq![0u8], scale);
}

/// `Fp8E5m2Blk` reads no number in the code 0x7C and a number in the code 0, each beside a scale
/// that is a number.
proof fn lemma_e5m2_blk_reads(w: Seq<nat>, scale: Seq<u8>)
    requires
        fp8_words(w),
        fp8_scale_in(w[0], scale) is Finite,
    ensures
        Fp8E5m2Blk::decode(w, 0, seq![seq![0x7Cu8], scale]) is NonFinite,
        Fp8E5m2Blk::decode(w, 0, seq![seq![0u8], scale]) is Finite,
{
    lemma_e5m2_ends();
    lemma_two_cells(seq![0x7Cu8], scale);
    lemma_two_cells(seq![0u8], scale);
}

/// In the code 0, `NvFp4` reads no number beside a block scale that is none, and a number beside a
/// block scale of 0.
proof fn lemma_nvfp4_reads(w: Seq<nat>, whole: Seq<u8>)
    requires
        float_in(f32_layout(), 4, whole) is Finite,
    ensures
        NvFp4::decode(w, 0, seq![seq![0u8], seq![0x7Fu8], whole]) is NonFinite,
        NvFp4::decode(w, 0, seq![seq![0u8], seq![0u8], whole]) is Finite,
{
    lemma_e4m3_ends();
    lemma_three_cells(seq![0u8], seq![0x7Fu8], whole);
    lemma_three_cells(seq![0u8], seq![0u8], whole);
}

// ---------------------------------------------------------------- Reading a code
/// `x`, or `-x` when `neg`.
// verus-lint: allow(no-new-open-spec): the sign of a read code, which a caller unfolds
pub open spec fn signed(neg: bool, x: real) -> Scalar {
    Scalar::Finite(
        if neg {
            -x
        } else {
            x
        },
    )
}

/// The three fields of an 8-bit code, by its own arithmetic.
proof fn lemma_code_fields(l: FieldLayout, code: u8, top: nat, exps: nat)
    requires
        (l == e4m3_layout() && top == 8 && exps == 16) || (l == e5m2_layout() && top == 4 && exps
            == 32),
    ensures
        pow2(l.man_bits) == top,
        pow2(l.exp_bits) == exps,
        man_field(l, code as nat) == code as nat % top,
        exp_field(l, code as nat) == code as nat / top % exps,
        sign_field(l, code as nat) == 1 <==> code >= 128,
{
    lemma2_to64();
    assert(l.man_bits + l.exp_bits == 7 && pow2(7) == 128);
    assert(sign_field(l, code as nat) == code as nat / 128 % 2);
}

/// The number of an FP8 code of layout `l`: its sign, and its magnitude `n 2^e`. `None`: it is no
/// number. The other arguments state the layout in executable form: `top` and `exps` are how many
/// fractions and exponents there are, `low` is the exponent `e` of the subnormal numbers, and
/// `one_nan` says that at the largest exponent only the largest fraction is no number, and not
/// every fraction.
fn fp8_number(code: u8, top: u8, exps: u8, low: i32, one_nan: bool, l: Ghost<FieldLayout>) -> (r:
    Option<(bool, u8, i32)>)
    requires
        (l@ == e4m3_layout() && top == 8 && exps == 16 && low == -9 && one_nan) || (l@
            == e5m2_layout() && top == 4 && exps == 32 && low == -16 && !one_nan),
    ensures
        match r {
            Some((neg, n, e)) => field_val(l@, code as nat) == signed(
                neg,
                n as real * pow2_real(e as int),
            ),
            None => field_val(l@, code as nat) is NonFinite,
        },
{
    proof {
        lemma_code_fields(l@, code, top as nat, exps as nat);
    }
    let (m, e, neg) = (code % top, code / top % exps, code >= 128);
    if e == exps - 1 && (!one_nan || m == top - 1) {
        None
    } else if e == 0 {
        Some((neg, m, low))
    } else {
        Some((neg, top + m, low + (e as i32 - 1)))
    }
}

/// The number of an E4M3 code: its sign, and its magnitude `n 2^e`. `None`: it is no number.
pub fn e4m3_number(code: u8) -> (r: Option<(bool, u8, i32)>)
    ensures
        match r {
            Some((neg, n, e)) => field_val(e4m3_layout(), code as nat) == signed(
                neg,
                n as real * pow2_real(e as int),
            ),
            None => field_val(e4m3_layout(), code as nat) is NonFinite,
        },
{
    fp8_number(code, 8, 16, -9, true, Ghost(e4m3_layout()))
}

/// The number of an E5M2 code: its sign, and its magnitude `n 2^e`. `None`: it is no number.
pub fn e5m2_number(code: u8) -> (r: Option<(bool, u8, i32)>)
    ensures
        match r {
            Some((neg, n, e)) => field_val(e5m2_layout(), code as nat) == signed(
                neg,
                n as real * pow2_real(e as int),
            ),
            None => field_val(e5m2_layout(), code as nat) is NonFinite,
        },
{
    fp8_number(code, 4, 32, -16, false, Ghost(e5m2_layout()))
}

/// The number of an FP4 code: its sign, and its magnitude in halves.
pub fn e2m1_halves(code: u8) -> (r: (bool, u8))
    requires
        code < 16,
    ensures
        e2m1_val(code as nat) == signed(r.0, r.1 as real * 0.5real),
{
    let n = match code % 8 {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5 => 6,
        6 => 8,
        _ => 12,
    };
    (code >= 8, n)
}

/// The power of two of an E8M0 scale. `None`: it is no number.
pub fn ue8m0_exponent(b: u8) -> (r: Option<i32>)
    ensures
        match r {
            Some(e) => ue8m0_val(b) == Scalar::Finite(pow2_real(e as int)),
            None => ue8m0_val(b) is NonFinite,
        },
{
    if b == 255 {
        None
    } else {
        Some(b as i32 - 127)
    }
}

/// An example: the two halves of one byte are two elements. 0x71 beside the scale `2^1` is 1 at
/// lane 0 and 12 at lane 1, and there is no third.
pub proof fn example_two_lanes()
    ensures
        MxFp4::decode(Seq::empty(), 0, seq![seq![0x71u8], seq![128u8]]) == Scalar::Finite(1real),
        MxFp4::decode(Seq::empty(), 1, seq![seq![0x71u8], seq![128u8]]) == Scalar::Finite(12real),
        MxFp4::decode(Seq::empty(), 2, seq![seq![0x71u8], seq![128u8]]) is NonFinite,
{
    lemma2_to64();
}

/// An example: the cells of an FP8 format hold one element, so none of them is a number at lane 1.
pub proof fn example_fp8_one_lane(w: Seq<nat>, code: Seq<u8>, scale: Seq<u8>)
    ensures
        Fp8E4m3Blk::decode(w, 1, seq![code, scale]) is NonFinite,
        Fp8E5m2Blk::decode(w, 1, seq![code, scale]) is NonFinite,
{
}

/// An example: every FP4 code is a number, so an FP4 format is a floating-point one by its scale
/// alone.
pub proof fn example_fp4_codes_are_numbers()
    ensures
        forall|code: nat| #[trigger] e2m1_val(code) is Finite,
{
}

/// An example: a code of 0 beside the scale `2^0` is a number, and beside a NaN scale it is none.
pub proof fn example_nan_scale_of_zero()
    ensures
        MxFp4::decode(Seq::empty(), 0, seq![seq![0u8], seq![127u8]]) is Finite,
        MxFp4::decode(Seq::empty(), 0, seq![seq![0u8], seq![255u8]]) is NonFinite,
{
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{
        e2m1_halves, e4m3_number, e5m2_number, ue8m0_exponent, Fp8E4m3, Fp8E4m3Blk, Fp8E5m2Blk,
        MxFp4, NvFp4,
    };
    use coral_plan_ir::plugin::codec::{CodecSpec, Finite, NumberFormat, Pairs, Within};

    /// `2^e`, from the machine's own exponent bits.
    fn two(e: i32) -> f64 {
        f64::from_bits(u64::try_from(1023 + e).expect("a normal f64") << 52)
    }

    /// The value that the machine's f32 arithmetic finds for a code: its exponent and fraction are
    /// put at the top of an f32's fields (`shift`), and the result is scaled by the difference of
    /// the two biases. The f32 unit also normalizes the subnormals, so this shares no decoding with
    /// the code under test.
    fn by_f32(low_bits: u8, shift: u32, bias: i32, neg: bool) -> f64 {
        let size = f64::from(f32::from_bits(u32::from(low_bits) << shift)) * two(127 - bias);
        if neg {
            -size
        } else {
            size
        }
    }

    fn value((neg, n, e): (bool, u8, i32)) -> f64 {
        let size = f64::from(n) * two(e);
        if neg {
            -size
        } else {
            size
        }
    }

    /// Compares bits, so that -0 and 0 differ.
    fn same(got: f64, want: f64, code: u8) {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{code:#04x}: {got} and not {want}"
        );
    }

    #[test]
    fn every_e4m3_code_is_the_number_that_f32_finds() {
        for code in 0..=u8::MAX {
            match e4m3_number(code) {
                Some(n) => same(value(n), by_f32(code & 0x7f, 20, 7, code & 0x80 != 0), code),
                None => assert!([0x7f, 0xff].contains(&code), "{code:#04x}"),
            }
        }
        assert!(e4m3_number(0x7f).is_none() && e4m3_number(0xff).is_none());
    }

    #[test]
    fn every_e5m2_code_is_the_number_that_f32_finds() {
        let none = [0x7c, 0x7d, 0x7e, 0x7f, 0xfc, 0xfd, 0xfe, 0xff];
        for code in 0..=u8::MAX {
            match e5m2_number(code) {
                Some(n) => same(
                    value(n),
                    by_f32(code & 0x7f, 21, 15, code & 0x80 != 0),
                    code,
                ),
                None => assert!(none.contains(&code), "{code:#04x}"),
            }
        }
        assert!(none.iter().all(|c| e5m2_number(*c).is_none()));
    }

    /// OFP8 table 2, for E4M3 and E5M2: largest, smallest normal, largest and smallest subnormal.
    #[test]
    fn the_rows_of_the_fp8_table_hold() {
        let e4m3 = [
            (0b0111_1110, 448.0),
            (0b0000_1000, two(-6)),
            (0b0000_0111, 0.875 * two(-6)),
            (0b0000_0001, two(-9)),
        ];
        let e5m2 = [
            (0b0111_1011, 57344.0),
            (0b0000_0100, two(-14)),
            (0b0000_0011, 0.75 * two(-14)),
            (0b0000_0001, two(-16)),
        ];
        for (code, want) in e4m3 {
            same(value(e4m3_number(code).expect("a number")), want, code);
        }
        for (code, want) in e5m2 {
            same(value(e5m2_number(code).expect("a number")), want, code);
        }
    }

    #[test]
    fn every_fp4_code_is_the_number_that_f32_finds() {
        for code in 0..16 {
            let (neg, n) = e2m1_halves(code);
            same(
                value((neg, n, -1)),
                by_f32(code & 7, 22, 1, code & 8 != 0),
                code,
            );
        }
    }

    /// An E8M0 scale is an f32's exponent field (MX section 5.4.1), for the bytes 1 to 254, whose
    /// f32 numbers are normal. The byte 0 continues the sequence with `2^-127`.
    #[test]
    fn every_e8m0_scale_is_an_f32_exponent() {
        for b in 1..=254u8 {
            let e = ue8m0_exponent(b).expect("a number");
            same(two(e), f64::from(f32::from_bits(u32::from(b) << 23)), b);
        }
        assert_eq!((ue8m0_exponent(0), ue8m0_exponent(255)), (Some(-127), None));
    }

    /// A format's `largest` is its largest code times its largest scale. All of them are exact in
    /// f64.
    #[test]
    fn largest_is_the_largest_code_times_the_largest_scale() {
        fn largest<F: CodecSpec>(w: &[u64]) -> f64 {
            let NumberFormat::Float { largest, .. } = F::format_exec(w) else {
                panic!("a floating-point format")
            };
            assert_eq!(largest.den, 1);
            let num = f64::from(i32::try_from(largest.num).expect("a small number"));
            num * two(i32::try_from(largest.exp2).expect("a small power"))
        }
        let (f32_most, power_most) = (f64::from(f32::MAX), two(127));
        assert_eq!(largest::<Fp8E4m3>(&[]).to_bits(), 448f64.to_bits());
        assert_eq!(
            largest::<Fp8E4m3Blk>(&[0]).to_bits(),
            (448.0 * f32_most).to_bits()
        );
        assert_eq!(
            largest::<Fp8E4m3Blk>(&[1]).to_bits(),
            (448.0 * power_most).to_bits()
        );
        let bf16_most = f64::from(f32::from_bits(0x7f7f_0000));
        assert_eq!(
            largest::<Fp8E4m3Blk>(&[2]).to_bits(),
            (448.0 * bf16_most).to_bits()
        );
        assert_eq!(
            largest::<Fp8E5m2Blk>(&[2]).to_bits(),
            (57344.0 * bf16_most).to_bits()
        );
        assert_eq!(
            largest::<Fp8E5m2Blk>(&[0]).to_bits(),
            (57344.0 * f32_most).to_bits()
        );
        assert_eq!(
            largest::<Fp8E5m2Blk>(&[1]).to_bits(),
            (57344.0 * power_most).to_bits()
        );
        assert_eq!(
            largest::<MxFp4>(&[]).to_bits(),
            (6.0 * power_most).to_bits()
        );
        assert_eq!(
            largest::<NvFp4>(&[]).to_bits(),
            (6.0 * 448.0 * f32_most).to_bits()
        );
    }

    /// Beside E4M3 codes an E8M0 scale is accepted up to `2^119`, the byte 246. The first larger
    /// one is named, also when it is the byte 255, which is no number.
    #[test]
    fn a_power_of_two_beside_fp8_codes_is_judged_as_its_number() {
        for b in 0..=u8::MAX {
            let want = if ue8m0_exponent(b).is_some_and(|e| e <= 119) {
                Pairs::Yes
            } else {
                Pairs::Scale(2)
            };
            assert_eq!(
                Fp8E4m3Blk::pairs(&[1], &[0x7e, 0xfe], &[0, 246, b, 255][..3]),
                want,
                "{b:#04x}"
            );
        }
        assert_eq!(Fp8E4m3Blk::pairs(&[1], &[0x7e, 0x7f], &[246]), Pairs::Code);
        assert_eq!(Fp8E4m3Blk::pairs(&[1], &[], &[]), Pairs::Yes);
        assert_eq!(Fp8E4m3Blk::pairs(&[3], &[0], &[0]), Pairs::Unsupported);
    }

    #[test]
    fn an_array_of_codes_is_judged_code_by_code() {
        for code in 0..=u8::MAX {
            let want = if e4m3_number(code).is_some() {
                Finite::Yes
            } else {
                Finite::No
            };
            assert_eq!(
                Fp8E4m3::all_finite(&[], &[0, code, 0x7e]),
                want,
                "{code:#04x}"
            );
        }
        assert_eq!(Fp8E4m3::all_finite(&[], &[]), Finite::Yes);
        assert!(Fp8E4m3::check(&[]) && !Fp8E4m3::check(&[0]));
    }

    /// The bf16 scales of a file become f32 scales of the same numbers, for every bit pattern, and
    /// E8M0 scales the f32 of their powers. Scales that are f32 already, and codes alone, are not
    /// converted.
    #[test]
    fn stored_scales_become_those_of_the_loaded_form() {
        fn scales<F: CodecSpec>() {
            let all: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
            assert_eq!(
                (
                    F::loaded_exec(&[2]),
                    F::loaded_exec(&[0]),
                    F::loaded_exec(&[1])
                ),
                (vec![0], vec![0], vec![0])
            );
            let wide = F::loaded_scales(&[2], &all).expect("a step");
            assert_eq!(wide.len(), 2 * all.len());
            for (code, w) in (0..=u16::MAX).zip(wide.chunks_exact(4)) {
                assert_eq!(w, (u32::from(code) << 16).to_le_bytes(), "{code:#06x}");
            }
            assert_eq!(F::loaded_scales(&[2], &[]), Some(vec![]));
            assert_eq!(F::loaded_scales(&[2], &all[..3]), None);
            assert_eq!(
                (
                    F::loaded_scales(&[0], &all),
                    F::loaded_scales(&[1], &[0, 127, 128])
                ),
                (
                    None,
                    Some([2f32.powi(-127), 1.0, 2.0].map(f32::to_le_bytes).concat())
                )
            );
        }
        scales::<Fp8E4m3Blk>();
        scales::<Fp8E5m2Blk>();
        assert_eq!(
            (
                Fp8E4m3::loaded_exec(&[]),
                Fp8E4m3::loaded_scales(&[], &[0, 0])
            ),
            (vec![], None)
        );
    }

    /// The loader takes a weight only when its format answers `Yes`, so none of these arrays is
    /// read by itself.
    #[test]
    fn an_array_of_scaled_codes_is_not_accepted_alone() {
        fn refused<F: CodecSpec>(w: &[u64]) {
            assert!(F::check(w));
            assert!(F::cells_exec(w).len() > 1);
            for bytes in [&[][..], &[0; 8], &[0x7f; 8], &[0xff; 8]] {
                assert_eq!(F::all_finite(w, bytes), Finite::Unsupported);
                assert_eq!(F::first_above(w, bytes, 127), Within::Unsupported);
            }
        }
        for kind in [0, 1, 2] {
            refused::<Fp8E4m3Blk>(&[kind]);
            refused::<Fp8E5m2Blk>(&[kind]);
        }
        refused::<MxFp4>(&[]);
        refused::<NvFp4>(&[]);
        assert!(!Fp8E4m3Blk::check(&[3]) && !Fp8E4m3Blk::check(&[]) && !Fp8E5m2Blk::check(&[0, 0]));
        assert!(!MxFp4::check(&[32]) && !NvFp4::check(&[16]));
    }
}
