//! **The random number of each token** ([`Operation::Luck`]), by its counter alone. The text has it
//! as the lines of [`luck_lines`], and the printer writes them from here, so there is no second
//! list of them. Their meaning is any real number: a random word is a product that runs over its
//! type, of which nothing is said. That the lines behind the word give a number, whichever word it
//! is, is proved here (`theorem_wait_is_a_number`).
use super::numbers::{is, lines_on, with, MOST_TOKENS};
use super::{refuse, ModuleBuilder};
use crate::ir::{
    BinaryOperation, Element, Instruction, Number, Operation, Order, Type, UnaryOperation, Val,
};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{lines::*, means, num::*, ops::*, values, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::module::{input, specs};
#[cfg(verus_keep_ghost)]
use crate::text::written_out::numbers_of;
use crate::text::written_out::{makes, own_renumbered};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::drawn::lemma_exp_of_none;
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{axiom_exp_does_not_fall, axiom_exp_reaches, exp};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

// ---------------------------------------------------------------- The lines behind the random word
/// The type of a value with this one's shape.
pub(crate) open spec fn as_type(of: Ty, e: Element) -> Ty {
    Ty { element: e, shape: of.shape }
}

/// The calls of `fraction`, of words of type `of`.
pub(crate) open spec fn fraction_by(words: HloMeaning, of: Ty) -> HloMeaning {
    let to = as_type(of, Element::F32);
    let half = means::constant(Number::Ratio(1, 2), to);
    let unit = means::constant(Number::Ratio(1, 0x1_0000_0000), to);
    let x = means::binary(BinaryOperation::Add, means::convert(words, to), half, to);
    means::binary(BinaryOperation::Multiply, x, unit, to)
}

/// The logarithm of what is left behind a word, by its lower half or by its upper one.
pub(crate) open spec fn log_by(words: HloMeaning, of: Ty) -> HloMeaning {
    let to = as_type(of, Element::F32);
    let v = means::unary(UnaryOperation::Negate, fraction_by(words, of), to);
    let rest = fraction_by(means::unary(UnaryOperation::Not, words, of), of);
    means::select(
        means::compare(
            Order::Lt,
            words,
            means::constant(Number::Int(0x8000_0000), of),
            as_type(of, Element::Bool),
        ),
        means::unary(UnaryOperation::LogPlusOne, v, to),
        means::unary(UnaryOperation::Log, rest, to),
        to,
    )
}

/// The calls of `log_of_wait`.
pub(crate) open spec fn wait_by(words: HloMeaning, of: Ty) -> HloMeaning {
    let to = as_type(of, Element::F32);
    let wait = means::unary(UnaryOperation::Negate, log_by(words, of), to);
    means::unary(UnaryOperation::Negate, means::unary(UnaryOperation::Log, wait, to), to)
}

/// A number between 0 and 1 has a logarithm, and it is below 0. The fact of the exponential says
/// only that there is one; the meaning of a logarithm, `ln`, chooses it, and what is used of the
/// choice here is its exponential alone.
proof fn lemma_log_below_one(x: real)
    requires
        0real < x < 1real,
    ensures
        ln(x) is Real && ln(x)->Real_0 < 0real,
{
    lemma_exp_of_none();
    axiom_exp_reaches(x);
    reveal(ln);
    let r = ln(x)->Real_0;
    assert(exp(r) == x);
    if r >= 0real {
        axiom_exp_does_not_fall(0real, r);
    }
}

/// A sum of two real numbers, times a third.
proof fn lemma_sum_and_product(a: real, b: real, d: real)
    ensures
        two(BinaryOperation::Add, Element::F32, HloNum::Real(a), HloNum::Real(b)) == HloNum::Real(
            a + b,
        ),
        two(BinaryOperation::Multiply, Element::F32, HloNum::Real(a + b), HloNum::Real(d))
            == HloNum::Real((a + b) * d),
{
    reveal(two);
    reveal(two_reals);
}

/// The fraction of word `n`: above 0, and at most a half where the word is in the lower half.
proof fn lemma_fraction(words: HloMeaning, of: Ty, w: RunStart, c: int, i: HloIndex, n: int)
    requires
        w.exact,
        0 <= n < 0x1_0000_0000 && (words(w).at)(c, i) == HloNum::Int(n),
    ensures
        ({
            let x = (n as real + 1real / 2real) * (1real / 4294967296real);
            &&& (fraction_by(words, of)(w).at)(c, i) == HloNum::Real(x)
            &&& 0real < x < 1real && (n < 0x8000_0000 ==> x <= 1real / 2real)
        }),
{
    let to = as_type(of, Element::F32);
    let half = means::constant(Number::Ratio(1, 2), to);
    let unit = means::constant(Number::Ratio(1, 0x1_0000_0000), to);
    assert((half(w).at)(c, i) == HloNum::Real(1real / 2real)) by {
        reveal(number);
    }
    assert((unit(w).at)(c, i) == HloNum::Real(1real / 4294967296real)) by {
        reveal(number);
    }
    assert((means::convert(words, to)(w).at)(c, i) == HloNum::Real(n as real)) by {
        reveal(converted);
    }
    lemma_sum_and_product(n as real, 1real / 2real, 1real / 4294967296real);
}

/// The logarithm behind a word is a number below 0.
proof fn lemma_log(words: HloMeaning, of: Ty, w: RunStart, c: int, i: HloIndex)
    requires
        w.exact && of.element is U32,
        (words(w).at)(c, i) matches HloNum::Int(n) && 0 <= n < 0x1_0000_0000,
    ensures
        (log_by(words, of)(w).at)(c, i) matches HloNum::Real(x) && x < 0real,
{
    let n = (words(w).at)(c, i)->Int_0;
    let to = as_type(of, Element::F32);
    let others = means::unary(UnaryOperation::Not, words, of);
    assert((others(w).at)(c, i) == HloNum::Int(0xFFFF_FFFF - n)) by {
        reveal(one);
    }
    lemma_fraction(words, of, w, c, i, n);
    lemma_fraction(others, of, w, c, i, 0xFFFF_FFFF - n);
    let (v, rest) = (
        (fraction_by(words, of)(w).at)(c, i)->Real_0,
        (fraction_by(others, of)(w).at)(c, i)->Real_0,
    );
    let low = means::constant(Number::Int(0x8000_0000), of);
    assert((low(w).at)(c, i) == HloNum::Int(0x8000_0000)) by {
        reveal(number);
    }
    if n < 0x8000_0000 {
        lemma_log_below_one(1real - v);
        assert(1real + -v == 1real - v);
    } else {
        lemma_log_below_one(rest);
    }
    reveal(one);
    reveal(compared);
    reveal(select);
}

/// **Whichever word it is, its luck is a number**, over the exact reals: no logarithm is taken of 0
/// or of less. An integer element always has bits, so the word that Philox's lines make is one of
/// these. That a chip's own two logarithms are finite there too, and not 0 where the true one is
/// not, is believed of the chip.
pub(crate) proof fn theorem_wait_is_a_number(
    words: HloMeaning,
    of: Ty,
    w: RunStart,
    c: int,
    i: HloIndex,
)
    requires
        w.exact && of.element is U32,
        (words(w).at)(c, i) matches HloNum::Int(n) && 0 <= n < 0x1_0000_0000,
    ensures
        (wait_by(words, of)(w).at)(c, i) is Real,
{
    lemma_log(words, of, w, c, i);
    let x = (log_by(words, of)(w).at)(c, i)->Real_0;
    assert(ln(-x) is Real) by {
        axiom_exp_reaches(-x);
        reveal(ln);
    }
    reveal(one);
}

/// The lines, which read one value of the type `of[0]`, make the wait of it. **It is said of every
/// value**: whichever word a chip finds in an element, they make that word's wait.
#[verifier::opaque]
spec fn are_wait_lines(steps: Seq<Instruction>, v: Val, of: Seq<Ty>) -> bool {
    forall|w: RunStart| #[trigger]
        values(w, of, Seq::empty(), steps)[v.0 as int] == wait_by(input(0, of[0]), of[0])(w)
}

/// The first `k` of the steps, which read four values, make `u`, words of 32 bits, and behind them
/// stand the lines `tail`, which read `u` and nothing else and make its wait, `t` there and `v`
/// here.
spec fn waits_behind(
    steps: Seq<Instruction>,
    (v, to): (Val, Ty),
    (k, u): (int, Val),
    (tail, t): (Seq<Instruction>, Val),
) -> bool {
    let words = as_type(to, Element::U32);
    let place = inner_place(seq![u.0 as int], 4 + k);
    &&& 0 <= k && steps.len() == k + tail.len() && is_made(steps.take(k), 4, u, words)
    &&& forall|j: int| 0 <= j < tail.len() ==> is_own_line(#[trigger] steps[k + j], tail[j], place)
    &&& are_wait_lines(tail, t, seq![words]) && v.0 == place(t.0 as int)
}

/// **The lines of a draw**, which read values of the types `of`: a row in the table of
/// abbreviations ([`crate::meaning::lines`]). Some lines make a word of 32 bits for each token, and
/// those behind them make its wait, of which `theorem_wait_is_a_number` says that it is a number
/// for every word. Which words they are is left open.
pub closed spec fn are_luck_lines(steps: Seq<Instruction>, v: Val, of: Seq<Ty>, to: Ty) -> bool {
    &&& of.len() == 4 && to.element is F32
    &&& exists|head: (int, Val), tail: (Seq<Instruction>, Val)| #[trigger]
        waits_behind(steps, (v, to), head, tail)
}

/// What they give is an f32.
pub(crate) proof fn lemma_luck_row(steps: Seq<Instruction>, v: Val, of: Seq<Ty>, to: Ty)
    requires
        are_luck_lines(steps, v, of, to),
    ensures
        of.len() == 4 && to.element is F32,
{
}

/// A random word of 32 bits for each of a row's `vocab` tokens. `stream` are the low and high half
/// of the stream's number and the seeded flag, `[rows]` each in u32; `position` is `[rows, 1]`.
pub(crate) fn drawn_words(b: &mut ModuleBuilder, stream: [Val; 3], position: Val, vocab: u64) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    match b.element(position) {
        Element::I32 | Element::I64 | Element::U32 => {},
        _ => return refuse("sample", "a position of another form"),
    }
    let shape = b.shape(position);
    if shape.len() != 2 || vocab > MOST_TOKENS {
        return refuse("sample", "a position of another form, or too many tokens");
    }
    let rows = shape[0];
    let (near, far) = halves(b, position, rows)?;
    // One block of four words for four tokens in a row.
    let blocks = if vocab.is_multiple_of(4) {
        vocab / 4
    } else {
        vocab / 4 + 1
    };
    let words = blocks_of_words(b, stream, (near, far), (rows, blocks))?;
    in_a_row(b, words, (rows, blocks), vocab)
}

/// The low and the high 32 bits of each row's position, `[rows]` in u32.
fn halves(b: &mut ModuleBuilder, position: Val, rows: u64) -> (r: Result<(Val, Val), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let position = b.reshape(position, &[rows])?;
    let position = b.convert(position, Element::I64)?;
    let near = with(b, BinaryOperation::And, position, 0xFFFF_FFFF)?;
    let near = b.convert(near, Element::U32)?;
    let far = with(b, BinaryOperation::ShiftRightLogical, position, 32)?;
    let far = b.convert(far, Element::U32)?;
    Ok((near, far))
}

/// The four words of each block of each row, `[rows, blocks]`: the counter is made of the block,
/// the two halves of the position and the seeded flag, the key of the stream's number.
fn blocks_of_words(
    b: &mut ModuleBuilder,
    stream: [Val; 3],
    position: (Val, Val),
    size: (u64, u64),
) -> (r: Result<[Val; 4], EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (rows, blocks) = size;
    let (low, high, seeded) = (stream[0], stream[1], stream[2]);
    let counter = b.iota(Element::U32, &[rows, blocks], 1)?;
    let near = b.broadcast(position.0, &[rows, blocks], &[0])?;
    let far = b.broadcast(position.1, &[rows, blocks], &[0])?;
    let seeded = b.broadcast(seeded, &[rows, blocks], &[0])?;
    let low = b.broadcast(low, &[rows, blocks], &[0])?;
    let high = b.broadcast(high, &[rows, blocks], &[0])?;
    philox(b, [counter, near, far, seeded], [low, high])
}

/// The words of the blocks one behind the other, `[rows, vocab]`.
fn in_a_row(b: &mut ModuleBuilder, words: [Val; 4], size: (u64, u64), vocab: u64) -> (r: Result<
    Val,
    EmitError,
>)
    requires
        size.1 <= MOST_TOKENS,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (rows, blocks) = size;
    let first = b.reshape(words[0], &[rows, blocks, 1])?;
    let second = b.reshape(words[1], &[rows, blocks, 1])?;
    let third = b.reshape(words[2], &[rows, blocks, 1])?;
    let fourth = b.reshape(words[3], &[rows, blocks, 1])?;
    let words = b.concatenate(&[first, second, third, fourth], 2)?;
    let words = b.reshape(words, &[rows, blocks * 4])?;
    b.slice(words, 1, 0, vocab)
}

/// The luck of a word, `-ln(-ln(1 - V))` in f32 for a `V` even between 0 and 1, by
/// `V = (word + 1/2) / 2^32`. In the lower half `ln(1 - V)` is taken by `V`, whose digits `1 - V`
/// would lose; in the upper half `1 - V` is the same of the word's complement.
pub(crate) fn log_of_wait(b: &mut ModuleBuilder, words: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let of = old(b).type_of(words);
            old(b).has(words) && final(b).has_as(
                v,
                as_type(of, Element::F32),
                wait_by(old(b).m(words), of),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let is_low = is(b, words, Order::Lt, 0x8000_0000)?;
    let v = fraction(b, words)?;
    let v = b.unary(UnaryOperation::Negate, v)?;
    let by_v = b.unary(UnaryOperation::LogPlusOne, v)?;
    let others = b.unary(UnaryOperation::Not, words)?;
    let rest = fraction(b, others)?;
    let by_rest = b.unary(UnaryOperation::Log, rest)?;
    let log = b.select(is_low, by_v, by_rest)?;
    let wait = b.unary(UnaryOperation::Negate, log)?;
    let log = b.unary(UnaryOperation::Log, wait)?;
    b.unary(UnaryOperation::Negate, log)
}

/// `(word + 1/2) / 2^32` in f32.
fn fraction(b: &mut ModuleBuilder, words: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let of = old(b).type_of(words);
            old(b).has(words) && !(of.element is F32) && final(b).has_as(
                v,
                as_type(of, Element::F32),
                fraction_by(old(b).m(words), of),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if super::same_element(b.element(words), Element::F32) || !b.knows(words) {
        return refuse("sample", "words that are no integers");
    }
    let shape = slice_to_vec(b.shape(words));
    let x = b.convert(words, Element::F32)?;
    let half = b.constant(Number::Ratio(1, 2), Element::F32, &shape)?;
    let x = b.binary(BinaryOperation::Add, x, half)?;
    let unit = b.constant(Number::Ratio(1, 0x1_0000_0000), Element::F32, &shape)?;
    b.binary(BinaryOperation::Multiply, x, unit)
}

/// Philox4x32-10 (Salmon and others, 2011): four random words for each counter under each key.
fn philox(b: &mut ModuleBuilder, counter: [Val; 4], keys: [Val; 2]) -> (r: Result<
    [Val; 4],
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let mut c = counter;
    let mut k = keys;
    let mut round: u32 = 0;
    while round < 10
        invariant
            old(b).wf() ==> b.grows(*old(b)),
        decreases 10 - round,
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };
        // By the factors 0xD251_1F53 and 0xCD9E_8D57.

        let (high_0, low_0) = wide_product(b, c[0], (0xD251, 0x1F53))?;
        let (high_2, low_2) = wide_product(b, c[2], (0xCD9E, 0x8D57))?;
        let first = b.binary(BinaryOperation::Xor, high_2, c[1])?;
        let first = b.binary(BinaryOperation::Xor, first, k[0])?;
        let third = b.binary(BinaryOperation::Xor, high_0, c[3])?;
        let third = b.binary(BinaryOperation::Xor, third, k[1])?;
        c = [first, low_2, third, low_0];
        let next_0 = with(b, BinaryOperation::Add, k[0], 0x9E37_79B9)?;
        let next_1 = with(b, BinaryOperation::Add, k[1], 0xBB67_AE85)?;
        k = [next_0, next_1];
        round += 1;
    }
    Ok(c)
}

/// The high and the low 32 bits of `x` times the factor with these two halves, by halves of 16
/// bits: no sum on the way is over 32 bits.
fn wide_product(b: &mut ModuleBuilder, x: Val, factor: (u16, u16)) -> (r: Result<
    (Val, Val),
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (factor_high, factor_low) = (factor.0 as i64, factor.1 as i64);
    let low = with(b, BinaryOperation::Multiply, x, factor_high * 0x1_0000 + factor_low)?;
    let x_low = with(b, BinaryOperation::And, x, 0xFFFF)?;
    let x_high = with(b, BinaryOperation::ShiftRightLogical, x, 16)?;
    let ends = with(b, BinaryOperation::Multiply, x_low, factor_low)?;
    let carry = with(b, BinaryOperation::ShiftRightLogical, ends, 16)?;
    let middle = with(b, BinaryOperation::Multiply, x_high, factor_low)?;
    let middle = b.binary(BinaryOperation::Add, middle, carry)?;
    let middle_low = with(b, BinaryOperation::And, middle, 0xFFFF)?;
    let middle_high = with(b, BinaryOperation::ShiftRightLogical, middle, 16)?;
    let other = with(b, BinaryOperation::Multiply, x_low, factor_high)?;
    let other = b.binary(BinaryOperation::Add, other, middle_low)?;
    let other_high = with(b, BinaryOperation::ShiftRightLogical, other, 16)?;
    let high = with(b, BinaryOperation::Multiply, x_high, factor_high)?;
    let high = b.binary(BinaryOperation::Add, high, middle_high)?;
    let high = b.binary(BinaryOperation::Add, high, other_high)?;
    Ok((high, low))
}

/// The lines that make the wait of words of this type.
fn wait_lines(words: &Type) -> (r: Result<(Vec<Instruction>, Val), EmitError>)
    ensures
        r matches Ok((steps, v)) ==> are_wait_lines(steps@, v, seq![words.spec()]),
{
    let read = vec![super::copied(words)];
    let mut b = lines_on(&read);
    let x = Val(0);
    let ghost (was, of) = (b, seq![words.spec()]);
    proof {
        reveal(ModuleBuilder::is_empty);
        assert(was.input_types() =~= of);
        assert(was.types_kept() =~= of && was.has(x) && was.type_of(x) == of[0]);
        assert(was.m(x) == input(0, of[0]));
    }
    let v = log_of_wait(&mut b, x)?;
    if !b.calls.is_empty() {
        return refuse("luck", "a call of a kernel");
    }
    proof {
        let m = b.m(v);
        assert(m == wait_by(input(0, of[0]), of[0]));
        assert(b.calls@ =~= Seq::empty() && b.input_types() =~= of);
        assert forall|w: RunStart| #[trigger]
            values(w, of, Seq::empty(), b.steps@)[v.0 as int] == m(w) by {}
        reveal(are_wait_lines);
    }
    Ok((b.steps, v))
}

/// The lines of a draw for numbers of type `to`, one for each token of each row: `of` are the types
/// of the low and the high half of the stream's number, of the seeded flag and of the position.
///
/// # Errors
/// Operands that no draw has.
pub(crate) fn luck_lines(of: &[Type], to: &Type) -> (r: Result<(Vec<Instruction>, Val), EmitError>)
    ensures
        r matches Ok((steps, v)) ==> are_luck_lines(steps@, v, specs(of@), to.spec()),
{
    if of.len() != 4 || !super::same_element(to.element, Element::F32) || to.shape.len() != 2 {
        return refuse("luck", "not four operands, or no number in f32 for each token");
    }
    let words = Type { element: Element::U32, shape: slice_to_vec(&to.shape) };
    let mut b = lines_on(of);
    let u = drawn_words(&mut b, [Val(0), Val(1), Val(2)], Val(3), to.shape[1])?;
    let (tail, t) = wait_lines(&words)?;
    let mut steps = b.steps;
    let k = steps.len();
    if !b.calls.is_empty() || k as u64 > (u32::MAX - 4) as u64 {
        return refuse("luck", "a call of a kernel, or too many lines");
    }
    let next = 4 + k as u32;
    if !makes(steps.as_slice(), 4, u, &words) || tail.len() as u64 > (u32::MAX - next) as u64 {
        return refuse("luck", "no word for each token, or too many lines");
    }
    let read = vec![u];
    let ghost read_at = numbers_of(read@);
    let (mut behind, inner) = own_renumbered(tail.as_slice(), read, next)?;
    if t.0 as usize >= inner.len() {
        return refuse("luck", "a wait that no line makes");
    }
    let v = inner[t.0 as usize];
    let ghost (first, last) = (steps@, behind@);
    steps.append(&mut behind);
    proof {
        let (all, ty) = (steps@, as_type(to.spec(), Element::U32));
        assert(ty == words.spec());
        assert(all =~= first + last && all.take(k as int) =~= first);
        let place = inner_place(seq![u.0 as int], 4 + k);
        assert(read_at =~= seq![u.0 as int]);
        assert(place == inner_place(read_at, next as int));
        assert forall|j: int| 0 <= j < tail@.len() implies is_own_line(
            #[trigger] all[k + j],
            tail@[j],
            place,
        ) by {
            assert(all[k + j] == last[j]);
            assert(is_own_line(last[j], tail@[j], place));
        }
        assert(waits_behind(all, (v, to.spec()), (k as int, u), (tail@, t)));
        assert(specs(of@).len() == 4);
    }
    Ok((steps, v))
}

impl ModuleBuilder {
    /// A number at each of a row's `vocab` tokens, f32, drawn by `stream`, the low and the high
    /// half of its number and the seeded flag, `[rows]` each in u32, and by `position`,
    /// `[rows, 1]`. Its meaning is `meaning::drawn::luck`.
    pub(crate) fn luck(&mut self, stream: [Val; 3], position: Val, vocab: u64) -> (r: Result<
        Val,
        EmitError,
    >)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(position),
            old(self).wf() ==> (r matches Ok(v) ==> {
                let rows = old(self).type_of(position).shape[0];
                let to = Ty { element: Element::F32, shape: seq![rows, vocab] };
                final(self).has_as(v, to, means::luck(v.0 as int, to))
            }),
    {
        proof {
            reveal(ModuleBuilder::keeps);
        }
        let (low, high, seeded) = (stream[0], stream[1], stream[2]);
        if !self.knows(low) || !self.knows(high) || !self.knows(seeded) || !self.knows(position) {
            return refuse("value", "the module has no such value");
        }
        let of =
            vec![
            super::copied(self.ty(low)),
            super::copied(self.ty(high)),
            super::copied(self.ty(seeded)),
            super::copied(self.ty(position)),
        ];
        if self.shape(position).len() != 2 {
            return refuse("luck", "no position for each row");
        }
        let rows = self.shape(position)[0];
        let to = Type { element: Element::F32, shape: vec![rows, vocab] };
        // The printer asks for these lines again, and they are there then too.
        luck_lines(&of, &to)?;
        let operands = vec![low, high, seeded, position];
        let shape = to.shape;
        proof {
            assert(shape@ =~= seq![rows, vocab]);
            reveal(crate::meaning::result);
        }
        let r = self.push(Operation::Luck, operands, Element::F32, shape);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                let to = Ty { element: Element::F32, shape: seq![rows, vocab] };
                assert(self.m(v) =~= means::luck(v.0 as int, to));
            }
        }
        r
    }
}

} // verus!
