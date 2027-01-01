//! **An integer that stands in the order of a logit** ([`Operation::RankKey`]), made of the bits
//! that the logit has in f32: so of any two one can be compared with the other, and equal logits
//! have one. The text has it as the lines of [`key_lines`], and the printer writes them from here,
//! so there is no second list of them. What they make of bits is proved here ([`lines_key`]): the
//! place of the bits in the order of the numbers. That these places stand as the numbers do is
//! `proofs::rank_lines`.
use super::numbers::lines_on;
use super::{refuse, ModuleBuilder};
use crate::ir::{BinaryOperation, Element, Instruction, Number, Operation, Order, Type, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, values, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::module::specs;
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::{lemma2_to64, pow2};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// The place of the pattern `p` of `bits` bits in the order of the numbers: the middle and its
/// size, up where the sign is 0 and down where it is 1.
pub(crate) open spec fn place(bits: nat, p: int) -> int {
    let middle = pow2((bits - 1) as nat) as int;
    if p < middle {
        middle + p
    } else {
        middle - (p - middle)
    }
}

/// The upper `bits` bits of the 32 bits `n`: 16 or all.
pub(crate) open spec fn upper(bits: nat, n: int) -> int {
    if bits == 16 {
        n / 0x1_0000
    } else {
        n
    }
}

/// The f32 bits `n` are of no number: what is left without the sign is above that of an infinity.
pub(crate) open spec fn is_none_of(n: int) -> bool {
    (n as u64 & 0x7FFF_FFFFu64) > 0x7F80_0000
}

/// **The integer that a key's lines make of the f32 bits `n`**: their place in the order of the
/// numbers. With `none_first` bits of no number have the largest one of `bits` bits.
pub(crate) open spec fn key_of(n: int, bits: nat, none_first: bool) -> int {
    if none_first && is_none_of(n) {
        pow2(bits) - 1
    } else {
        place(bits, upper(bits, n))
    }
}

/// An integer of 32 bits that is known.
pub(crate) open spec fn is_word(n: HloNum) -> bool {
    n matches HloNum::Int(p) && 0 <= p < 0x1_0000_0000
}

/// `out` is at each index the place of the pattern that `own` has there, where that is known: the
/// upper `bits` bits of 32.
#[verifier::opaque]
pub(crate) open spec fn ranks(out: HloMeaning, own: HloMeaning, bits: nat) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        is_word((own(w).at)(c, i)) ==> (#[trigger] (out(w).at)(c, i)) == HloNum::Int(
            place(bits, upper(bits, (own(w).at)(c, i)->Int_0)),
        )
}

/// `out` is at each index the key of the bits that `own` has there, where these are known.
#[verifier::opaque]
pub(crate) open spec fn keys_of(
    out: HloMeaning,
    own: HloMeaning,
    bits: nat,
    none_first: bool,
) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        is_word((own(w).at)(c, i)) ==> (#[trigger] (out(w).at)(c, i)) == HloNum::Int(
            key_of((own(w).at)(c, i)->Int_0, bits, none_first),
        )
}

/// The integer `n` at every place.
spec fn said(n: int, to: Ty) -> HloMeaning {
    means::constant(Number::Int(n as i64), to)
}

/// The bits without the sign.
spec fn unsigned_by(own: HloMeaning, to: Ty) -> HloMeaning {
    means::binary(BinaryOperation::And, own, said(0x7FFF_FFFF, to), to)
}

/// The calls of [`rank_size`].
spec fn size_by(own: HloMeaning, bits: nat, to: Ty) -> HloMeaning {
    means::binary(BinaryOperation::ShiftRightLogical, unsigned_by(own, to), said(32 - bits, to), to)
}

/// The calls of [`rank_key`].
spec fn ranked_by(own: HloMeaning, bits: nat, to: Ty) -> HloMeaning {
    let (middle, size) = (said(pow2((bits - 1) as nat) as int, to), size_by(own, bits, to));
    let negative = means::compare(
        Order::Ge,
        own,
        said(0x8000_0000, to),
        Ty { element: Element::Bool, shape: to.shape },
    );
    means::select(
        negative,
        means::binary(BinaryOperation::Subtract, middle, size, to),
        means::binary(BinaryOperation::Add, middle, size, to),
        to,
    )
}

/// One element of a constant.
proof fn lemma_said(n: int, to: Ty, w: RunStart, c: int, i: HloIndex)
    requires
        to.element is U32,
        0 <= n < 0x1_0000_0000,
    ensures
        (said(n, to)(w).at)(c, i) == HloNum::Int(n),
{
    reveal(number);
}

/// One element of what two words of 32 bits make: each operation of the key's lines.
proof fn lemma_of_words(
    op: BinaryOperation,
    of: (HloMeaning, HloMeaning),
    to: Ty,
    w: RunStart,
    c: int,
    i: HloIndex,
)
    requires
        to.element is U32,
        is_word((of.0(w).at)(c, i)) && is_word((of.1(w).at)(c, i)),
    ensures
        ({
            let (a, b) = ((of.0(w).at)(c, i)->Int_0, (of.1(w).at)(c, i)->Int_0);
            let made = (means::binary(op, of.0, of.1, to)(w).at)(c, i);
            &&& op is And ==> made == HloNum::Int((a as u64 & b as u64) as int)
            &&& op is ShiftRightLogical && b == 16 ==> made == HloNum::Int(a / 0x1_0000)
            &&& op is ShiftRightLogical && b == 0 ==> made == HloNum::Int(a)
            &&& op is Add && a + b < 0x1_0000_0000 ==> made == HloNum::Int(a + b)
            &&& op is Subtract && a >= b ==> made == HloNum::Int(a - b)
        }),
{
    let (a, b) = ((of.0(w).at)(c, i)->Int_0, (of.1(w).at)(c, i)->Int_0);
    lemma_words_made(op, a, b);
    reveal(two);
}

/// The same of two integers.
proof fn lemma_words_made(op: BinaryOperation, a: int, b: int)
    requires
        0 <= a < 0x1_0000_0000 && 0 <= b < 0x1_0000_0000,
    ensures
        ({
            let made = two_integers(op, Element::U32, a, b);
            &&& op is And ==> made == HloNum::Int((a as u64 & b as u64) as int)
            &&& op is ShiftRightLogical && b == 16 ==> made == HloNum::Int(a / 0x1_0000)
            &&& op is ShiftRightLogical && b == 0 ==> made == HloNum::Int(a)
            &&& op is Add && a + b < 0x1_0000_0000 ==> made == HloNum::Int(a + b)
            &&& op is Subtract && a >= b ==> made == HloNum::Int(a - b)
        }),
{
    let (x, y) = (a as u64, b as u64);
    assert(x & y <= x) by (bit_vector);
    lemma2_to64();
    reveal(two_integers);
    assert(pattern(Element::U32, a) == a && pattern(Element::U32, b) == b);
    assert(pow2(16) == 0x1_0000 && pow2(0) == 1);
    if op is ShiftRightLogical && b == 16 {
        assert(pow2(b as nat) == 0x1_0000);
        assert(0 <= a / 0x1_0000 <= a);
    }
    if op is ShiftRightLogical && b == 0 {
        assert(pow2(b as nat) == 1);
        assert(a / 1 == a);
    }
}

/// The size, where the bits are known.
proof fn lemma_size_by(own: HloMeaning, bits: nat, to: Ty, w: RunStart, c: int, i: HloIndex)
    requires
        to.element is U32,
        bits == 16 || bits == 32,
        is_word((own(w).at)(c, i)),
    ensures
        ({
            let n = (own(w).at)(c, i)->Int_0;
            (size_by(own, bits, to)(w).at)(c, i) == HloNum::Int(
                upper(bits, (n as u64 & 0x7FFF_FFFFu64) as int),
            )
        }),
{
    let n = (own(w).at)(c, i)->Int_0;
    lemma_size(n, bits);
    lemma_said(0x7FFF_FFFF, to, w, c, i);
    lemma_said(32 - bits, to, w, c, i);
    lemma_of_words(BinaryOperation::And, (own, said(0x7FFF_FFFF, to)), to, w, c, i);
    lemma_of_words(
        BinaryOperation::ShiftRightLogical,
        (unsigned_by(own, to), said(32 - bits, to)),
        to,
        w,
        c,
        i,
    );
}

/// The upper bits of 32 without the sign: what the first calls make.
proof fn lemma_size(n: int, bits: nat)
    requires
        0 <= n < 0x1_0000_0000,
        bits == 16 || bits == 32,
    ensures
        ({
            let middle = pow2((bits - 1) as nat) as int;
            let size = upper(bits, (n as u64 & 0x7FFF_FFFFu64) as int);
            &&& middle == if bits == 16 {
                0x8000int
            } else {
                0x8000_0000
            }
            &&& 0 <= (n as u64 & 0x7FFF_FFFFu64) < 0x8000_0000
            &&& 0 <= size < middle && upper(bits, n) == if n >= 0x8000_0000 {
                middle + size
            } else {
                size
            }
        }),
{
    lemma2_to64();
    let x = n as u64;
    assert(x & 0x7FFF_FFFFu64 == x % 0x8000_0000u64) by (bit_vector);
}

/// The key, where the bits are known, is their place.
proof fn lemma_ranked_at(own: HloMeaning, bits: nat, to: Ty, w: RunStart, c: int, i: HloIndex)
    requires
        to.element is U32,
        bits == 16 || bits == 32,
        is_word((own(w).at)(c, i)),
    ensures
        (ranked_by(own, bits, to)(w).at)(c, i) == HloNum::Int(
            place(bits, upper(bits, (own(w).at)(c, i)->Int_0)),
        ),
{
    let n = (own(w).at)(c, i)->Int_0;
    let half = pow2((bits - 1) as nat) as int;
    let (middle, size) = (said(half, to), size_by(own, bits, to));
    lemma_size(n, bits);
    lemma_size_by(own, bits, to, w, c, i);
    lemma_said(half, to, w, c, i);
    lemma_said(0x8000_0000, to, w, c, i);
    lemma_of_words(BinaryOperation::Subtract, (middle, size), to, w, c, i);
    lemma_of_words(BinaryOperation::Add, (middle, size), to, w, c, i);
    reveal(compared);
    reveal(select);
}

/// They give the place.
proof fn lemma_ranked(own: HloMeaning, bits: nat, to: Ty)
    requires
        to.element is U32,
        bits == 16 || bits == 32,
    ensures
        ranks(ranked_by(own, bits, to), own, bits),
{
    reveal(ranks);
    let out = ranked_by(own, bits, to);
    assert forall|w: RunStart, c: int, i: HloIndex| is_word((own(w).at)(c, i)) implies (#[trigger] (
    out(w).at)(c, i)) == HloNum::Int(place(bits, upper(bits, (own(w).at)(c, i)->Int_0))) by {
        lemma_ranked_at(own, bits, to, w, c, i);
    }
}

/// The upper `bits` bits of 32 without the sign: the first four lines of [`rank_key`].
fn rank_size(b: &mut ModuleBuilder, own: Val, bits: u32) -> (r: Result<Val, EmitError>)
    requires
        bits <= 32,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(own) && old(b).type_of(own).element is U32 ==> (r matches Ok(v)
            ==> {
            let to = old(b).type_of(own);
            &&& final(b).has(v) && final(b).type_of(v) == to
            &&& final(b).m(v) == size_by(old(b).m(own), bits as nat, to)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = slice_to_vec(b.shape(own));
    let up_to_sign = b.constant(Number::Int(0x7FFF_FFFF), Element::U32, &shape)?;
    let size = b.binary(BinaryOperation::And, own, up_to_sign)?;
    let below = b.constant(Number::Int((32 - bits) as i64), Element::U32, &shape)?;
    b.binary(BinaryOperation::ShiftRightLogical, size, below)
}

/// The middle and so much, and the middle less so much: the next three lines of [`rank_key`]. `own`
/// has the type of both.
fn rank_ends(b: &mut ModuleBuilder, own: Val, size: Val, half: i64) -> (r: Result<
    (Val, Val),
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(own) && old(b).has(size) && old(b).type_of(own).element is U32
            && old(b).type_of(size) == old(b).type_of(own) ==> (r matches Ok(v) ==> {
            let to = old(b).type_of(own);
            let (middle, m) = (said(half as int, to), old(b).m(size));
            &&& final(b).has_as(v.0, to, means::binary(BinaryOperation::Add, middle, m, to))
            &&& final(b).has_as(v.1, to, means::binary(BinaryOperation::Subtract, middle, m, to))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = slice_to_vec(b.shape(own));
    let middle = b.constant(Number::Int(half), Element::U32, &shape)?;
    let up = b.binary(BinaryOperation::Add, middle, size)?;
    let down = b.binary(BinaryOperation::Subtract, middle, size)?;
    Ok((up, down))
}

/// For the f32 bits of logits: u32 numbers of `bits` bits in the logits' order, equal where the
/// logits are, none 0. With 16 the logits are bf16 numbers. An infinity stands at its end; a NaN is
/// some number of `bits` bits too.
pub(crate) fn rank_key(b: &mut ModuleBuilder, logit_bits: Val, bits: u32) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(logit_bits) && old(b).type_of(logit_bits).element is U32 ==> (
        r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == old(b).type_of(logit_bits)
            &&& ranks(final(b).m(v), old(b).m(logit_bits), bits as nat)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if bits != 16 && bits != 32 {
        return refuse("order key", "numbers of neither 16 nor 32 bits");
    }
    let ghost was = *b;
    let shape = slice_to_vec(b.shape(logit_bits));
    let size = rank_size(b, logit_bits, bits)?;
    let half: i64 = if bits == 16 {
        0x8000
    } else {
        0x8000_0000
    };
    let (up, down) = rank_ends(b, logit_bits, size, half)?;
    let sign = b.constant(Number::Int(0x8000_0000), Element::U32, &shape)?;
    let negative = b.compare(Order::Ge, logit_bits, sign)?;
    let r = b.select(negative, down, up);
    proof {
        let to = was.type_of(logit_bits);
        if r is Ok && was.wf() && was.has(logit_bits) && to.element is U32 {
            lemma2_to64();
            assert(b.m(r->Ok_0) == ranked_by(was.m(logit_bits), bits as nat, to));
            lemma_ranked(was.m(logit_bits), bits as nat, to);
        }
    }
    r
}

/// Whether the bits are of no number, by the calls.
spec fn is_none_by(own: HloMeaning, to: Ty) -> HloMeaning {
    means::compare(
        Order::Gt,
        unsigned_by(own, to),
        said(0x7F80_0000, to),
        Ty { element: Element::Bool, shape: to.shape },
    )
}

/// The largest key there, and `key` elsewhere.
spec fn none_first_by(own: HloMeaning, key: HloMeaning, bits: nat, to: Ty) -> HloMeaning {
    means::select(is_none_by(own, to), said(pow2(bits) - 1, to), key, to)
}

/// They give the largest key where the bits are of no number, and leave the others.
proof fn lemma_none_first(own: HloMeaning, key: HloMeaning, bits: nat, to: Ty)
    requires
        to.element is U32,
        bits == 16 || bits == 32,
        ranks(key, own, bits),
    ensures
        keys_of(none_first_by(own, key, bits, to), own, bits, true),
{
    let out = none_first_by(own, key, bits, to);
    reveal(keys_of);
    assert forall|w: RunStart, c: int, i: HloIndex| is_word((own(w).at)(c, i)) implies (#[trigger] (
    out(w).at)(c, i)) == HloNum::Int(key_of((own(w).at)(c, i)->Int_0, bits, true)) by {
        let n = (own(w).at)(c, i)->Int_0;
        let x = n as u64;
        assert(x & 0x7FFF_FFFFu64 <= 0x7FFF_FFFFu64) by (bit_vector);
        lemma2_to64();
        lemma_said(0x7FFF_FFFF, to, w, c, i);
        lemma_said(0x7F80_0000, to, w, c, i);
        lemma_said(pow2(bits) - 1, to, w, c, i);
        lemma_of_words(BinaryOperation::And, (own, said(0x7FFF_FFFF, to)), to, w, c, i);
        assert((key(w).at)(c, i) == HloNum::Int(place(bits, upper(bits, n)))) by {
            reveal(ranks);
        }
        reveal(compared);
        reveal(select);
    }
}

/// Whether the bits `own` are of no number, whatever their sign, and the largest key.
fn none_and_largest(b: &mut ModuleBuilder, own: Val, bits: u32) -> (r: Result<
    (Val, Val),
    EmitError,
>)
    requires
        bits == 16 || bits == 32,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(own) && old(b).type_of(own).element is U32 ==> (r matches Ok(vs)
            ==> {
            let to = old(b).type_of(own);
            let truths = Ty { element: Element::Bool, shape: to.shape };
            &&& final(b).has_as(vs.0, truths, is_none_by(old(b).m(own), to))
            &&& final(b).has_as(vs.1, to, said(pow2(bits as nat) - 1, to))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = slice_to_vec(b.shape(own));
    let most: i64 = if bits == 16 {
        0xFFFF
    } else {
        0xFFFF_FFFF
    };
    proof {
        lemma2_to64();
        assert(most == pow2(bits as nat) - 1);
    }
    let but_sign = b.constant(Number::Int(0x7FFF_FFFF), Element::U32, &shape)?;
    let infinity = b.constant(Number::Int(0x7F80_0000), Element::U32, &shape)?;
    let largest = b.constant(Number::Int(most), Element::U32, &shape)?;
    let size = b.binary(BinaryOperation::And, own, but_sign)?;
    let is_none = b.compare(Order::Gt, size, infinity)?;
    Ok((is_none, largest))
}

/// [`rank_key`], and with `none_first` what is no number in front of all others.
fn key_by(b: &mut ModuleBuilder, own: Val, bits: u32, none_first: bool) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(own) && old(b).type_of(own).element is U32 ==> (r matches Ok(v)
            ==> {
            &&& final(b).has(v) && final(b).type_of(v) == old(b).type_of(own)
            &&& keys_of(final(b).m(v), old(b).m(own), bits as nat, none_first)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let ghost good = was.wf() && was.has(own) && was.type_of(own).element is U32;
    if !none_first {
        let key = rank_key(b, own, bits)?;
        proof {
            if good {
                reveal(ranks);
                reveal(keys_of);
            }
        }
        return Ok(key);
    }
    if bits != 16 && bits != 32 {
        return refuse("order key", "numbers of neither 16 nor 32 bits");
    }
    let (is_none, largest) = none_and_largest(b, own, bits)?;
    let key = rank_key(b, own, bits)?;
    let ghost m_key = b.m(key);
    let r = b.select(is_none, largest, key);
    proof {
        if r is Ok && good {
            lemma_none_first(was.m(own), m_key, bits as nat, was.type_of(own));
        }
    }
    r
}

/// How many bits a key has for logits that came in this format.
pub(crate) open spec fn key_width(from: Element) -> nat {
    if from is Bf16 {
        16
    } else {
        32
    }
}

/// The lines, as steps of a module whose one input is the bits, of type `of`: `v` is their key.
#[verifier::opaque]
pub(crate) open spec fn lines_key(
    steps: Seq<Instruction>,
    v: Val,
    of: Ty,
    bits: nat,
    none_first: bool,
) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.inputs.len() == 1 && is_word(#[trigger] (w.inputs[0])(c, i)) ==> (values(
            w,
            seq![of],
            Seq::empty(),
            steps,
        )[v.0 as int].at)(c, i) == HloNum::Int(key_of((w.inputs[0])(c, i)->Int_0, bits, none_first))
}

/// **The lines of a key**, which read the bits alone, the second of values of the types `of`: a row
/// in the table of abbreviations ([`crate::meaning::lines`]). For each pattern of 32 bits they give
/// the place of its upper bits in the order of the numbers, of as many as the logits' own format
/// has. That these places stand as the numbers do is `proofs::rank_lines::theorem_lines_rank`. With
/// `none_first` a pattern that is no number has the largest integer of so many bits instead.
pub closed spec fn are_key_lines(
    steps: Seq<Instruction>,
    v: Val,
    of: Seq<Ty>,
    none_first: bool,
) -> bool {
    &&& of[0].element is Bf16 || of[0].element is F32
    &&& of[1] == (Ty { element: Element::U32, shape: of[0].shape })
    &&& lines_key(steps, v, of[1], key_width(of[0].element), none_first)
}

/// What it says of the lines, for whoever holds them against other bits.
pub(crate) proof fn lemma_key_lines_say(
    steps: Seq<Instruction>,
    v: Val,
    of: Seq<Ty>,
    none_first: bool,
)
    requires
        are_key_lines(steps, v, of, none_first),
    ensures
        lines_key(steps, v, of[1], key_width(of[0].element), none_first),
{
}

/// The lines of a key for logits of the first of these types; the second is that of their bits in
/// f32, and the lines read these alone. **The width of the key is that of the logits' format**, so
/// a module whose logits are f32 never has the lines that drop the lower half.
///
/// # Errors
/// Logits in a format that has no key, and bits in no u32.
pub(crate) fn key_lines(of: &[Type], none_first: bool) -> (r: Result<
    (Vec<Instruction>, Val),
    EmitError,
>)
    ensures
        r matches Ok((steps, v)) ==> of@.len() == 2 && are_key_lines(
            steps@,
            v,
            specs(of@),
            none_first,
        ),
{
    if of.len() != 2 || !super::same_element(of[1].element, Element::U32) || !super::same_shape(
        &of[0].shape,
        &of[1].shape,
    ) {
        return refuse("rank key", "no 32 bits for each logit");
    }
    let bits: u32 = match of[0].element {
        Element::Bf16 => 16,
        Element::F32 => 32,
        _ => return refuse("rank key", "logits that are no bf16 or f32"),
    };
    let read = vec![super::copied(&of[1])];
    let mut b = lines_on(&read);
    let x = Val(0);
    let ghost (was, to, wide) = (b, of@[1].spec(), key_width(of@[0].element));
    proof {
        reveal(ModuleBuilder::is_empty);
        assert(was.input_types() =~= seq![to]);
        assert(was.types_kept().len() == 1 && was.has(x));
    }
    let v = key_by(&mut b, x, bits, none_first)?;
    if !b.calls.is_empty() {
        return refuse("rank key", "a call of a kernel");
    }
    proof {
        reveal(lines_key);
        assert forall|w: RunStart, c: int, i: HloIndex|
            w.inputs.len() == 1 && is_word(#[trigger] (w.inputs[0])(c, i)) implies (values(
            w,
            seq![to],
            Seq::empty(),
            b.steps@,
        )[v.0 as int].at)(c, i) == HloNum::Int(
            key_of((w.inputs[0])(c, i)->Int_0, wide, none_first),
        ) by {
            assert((was.m(x)(w).at)(c, i) == (w.inputs[0])(c, i));
            reveal(keys_of);
            assert(b.input_types() =~= seq![to] && b.calls@ =~= Seq::empty());
            assert((b.m(v)(w).at)(c, i) == HloNum::Int(
                key_of((w.inputs[0])(c, i)->Int_0, bits as nat, none_first),
            ));
        }
        assert(specs(of@)[0] == of@[0].spec() && specs(of@)[1] == to);
    }
    Ok((b.steps, v))
}

impl ModuleBuilder {
    /// A key for each of the logits `x`, made of `bits`, the bits of the same numbers in f32. No
    /// line of the text names `x`; its meaning is `meaning::drawn::rank_key`.
    /// With `none_first` bits that are no number get the largest key.
    pub(crate) fn rank_key(&mut self, x: Val, bits: Val, none_first: bool) -> (r: Result<
        Val,
        EmitError,
    >)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x) && old(self).has(bits),
            old(self).wf() ==> (r matches Ok(v) ==> {
                let to = Ty { element: Element::U32, shape: old(self).type_of(x).shape };
                final(self).has_as(v, to, means::rank_key(old(self).m(x), old(self).m(bits), to))
            }),
    {
        proof {
            reveal(crate::meaning::result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(x) || !self.knows(bits) {
            return refuse("value", "the module has no such value");
        }
        let of = vec![super::copied(self.ty(x)), super::copied(self.ty(bits))];
        // The printer asks for these lines again, and they are there then too.
        key_lines(&of, none_first)?;
        let shape = slice_to_vec(self.shape(x));
        let r = self.push(Operation::RankKey { none_first }, vec![x, bits], Element::U32, shape);
        proof {
            if r is Ok && old(self).wf() {
                let to = Ty { element: Element::U32, shape: old(self).type_of(x).shape };
                assert(self.m(r->Ok_0) =~= means::rank_key(old(self).m(x), old(self).m(bits), to));
            }
        }
        r
    }
}

} // verus!
