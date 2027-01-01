//! **A drawn token is one that the request's cuts allow** ([`crate::emit::dense`]'s `sample`),
//! whatever the random numbers are. The calls of the program are written down here as they stand in
//! `emit::dense::sample`, and each cut is shown to be the operator's crate's own
//! (`coral_op_dense::sample::drawn`): the weights and min-p, then top-k, then top-p, then the race.
//!
//! What is asked of a row stands in one place, `stands`: its logits are numbers, its settings
//! integers that ask for no greedy decoding and leave a candidate, and its temperature is no number
//! between 0 and 2^-126. A temperature below 0, infinite or no number is greedy, by the operator
//! and by the program alike, so it is no row of these (`a_strange_temperature_is_greedy`).
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Fold, Number, Order, Ty, UnaryOperation};
#[cfg(verus_keep_ghost)]
use crate::meaning::{drawn::*, means, num::*, ops::*};
use crate::meaning::{HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::{lemma_row_is, same_numbers},
    compose::*,
    floats::{decodes_float, layout_of_float, lemma_run_reads_floats, number_of_bits},
    fronts::*,
    greedy::*,
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::{drawn::*, first_max, lemma_first_max_range, Sample};
use coral_op_dense::sample::drawn::CutNumbers;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::pow2;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The calls
/// One number a row.
pub(crate) open spec fn line_of(e: Element, size: (u64, u64)) -> Ty {
    Ty { element: e, shape: seq![size.0] }
}

/// One a token.
pub(crate) open spec fn grid_of(e: Element, size: (u64, u64)) -> Ty {
    Ty { element: e, shape: seq![size.0, size.1] }
}

/// The calls of `each`.
pub(crate) open spec fn each_by(x: HloMeaning, e: Element, size: (u64, u64)) -> HloMeaning {
    means::broadcast(seq![0usize], x, grid_of(e, size))
}

/// What the cuts take: the logits as they came and in f32, their bits, the largest of each row, and
/// the first four of the settings' words.
pub ghost struct CutValues {
    /// The logits as they came.
    pub given: HloMeaning,
    /// In f32.
    pub logits: HloMeaning,
    /// Their bits.
    pub bits: HloMeaning,
    /// The largest of each row.
    pub largest: HloMeaning,
    /// The bits of the temperature.
    pub temperature: HloMeaning,
    /// Top-k.
    pub top_k: HloMeaning,
    /// The bits of top-p.
    pub top_p: HloMeaning,
    /// The bits of min-p.
    pub min_p: HloMeaning,
}

/// The logarithm of each weight.
pub(crate) open spec fn log_weight_by(v: CutValues, size: (u64, u64)) -> HloMeaning {
    let (word, of) = (line_of(Element::U32, size), grid_of(Element::F32, size));
    let least = means::binary(BinaryOperation::Maximum, v.temperature, all(0x80_0000, word), word);
    let divisor = means::bits_as(least, line_of(Element::F32, size));
    means::binary(
        BinaryOperation::Divide,
        means::binary(
            BinaryOperation::Subtract,
            v.logits,
            each_by(v.largest, Element::F32, size),
            of,
        ),
        each_by(divisor, Element::F32, size),
        of,
    )
}

/// The weights.
pub(crate) open spec fn weight_by(v: CutValues, size: (u64, u64)) -> HloMeaning {
    means::unary(UnaryOperation::Exponential, log_weight_by(v, size), grid_of(Element::F32, size))
}

/// The least weight of a row.
pub(crate) open spec fn least_by(v: CutValues, size: (u64, u64)) -> HloMeaning {
    let word = line_of(Element::U32, size);
    let off = means::compare(
        Order::Ge,
        v.min_p,
        all(0x7F80_0000, word),
        line_of(Element::Bool, size),
    );
    means::bits_as(means::select(off, all(0, word), v.min_p, word), line_of(Element::F32, size))
}

/// Min-p.
pub(crate) open spec fn heavy_by(v: CutValues, size: (u64, u64)) -> HloMeaning {
    let on = grid_of(Element::Bool, size);
    means::binary(
        BinaryOperation::Or,
        means::compare(
            Order::Ge,
            weight_by(v, size),
            each_by(least_by(v, size), Element::F32, size),
            on,
        ),
        means::compare(Order::Eq, v.logits, each_by(v.largest, Element::F32, size), on),
        on,
    )
}

/// The keys.
pub(crate) open spec fn key_by(v: CutValues, size: (u64, u64)) -> HloMeaning {
    means::rank_key(v.given, v.bits, grid_of(Element::U32, size))
}

/// Fewer than so many tokens stand before one that top-k keeps.
pub(crate) open spec fn most_by(v: CutValues, size: (u64, u64)) -> HloMeaning {
    let to = line_of(Element::I32, size);
    let k = means::bits_as(v.top_k, to);
    means::select(
        means::compare(Order::Lt, k, all(1, to), line_of(Element::Bool, size)),
        all(i32::MAX as int, to),
        k,
        to,
    )
}

/// Top-k behind min-p.
pub(crate) open spec fn counted_by(v: CutValues, size: (u64, u64), bits: int) -> HloMeaning {
    means::front(
        bits,
        (key_by(v, size), heavy_by(v, size), all(1, grid_of(Element::I32, size)), most_by(v, size)),
        grid_of(Element::Bool, size),
    )
}

/// The weights in units.
pub(crate) open spec fn units_by(v: CutValues, size: (u64, u64)) -> HloMeaning {
    let of = grid_of(Element::F32, size);
    means::convert(
        means::binary(BinaryOperation::Multiply, weight_by(v, size), all(0x100_0000_0000, of), of),
        grid_of(Element::I64, size),
    )
}

/// The units of the tokens `kept`, added up.
pub(crate) open spec fn total_by(
    kept: HloMeaning,
    units: HloMeaning,
    size: (u64, u64),
) -> HloMeaning {
    let to = grid_of(Element::I64, size);
    means::reduce(
        Fold::Add,
        seq![1usize],
        means::select(kept, units, all(0, to), to),
        line_of(Element::I64, size),
    )
}

/// The units that stand before a token that top-p keeps are fewer than these.
pub(crate) open spec fn share_by(
    total: HloMeaning,
    top_p: HloMeaning,
    size: (u64, u64),
) -> HloMeaning {
    let (long, float) = (line_of(Element::I64, size), line_of(Element::F32, size));
    let some = means::binary(
        BinaryOperation::Multiply,
        means::bits_as(top_p, float),
        means::convert(total, float),
        float,
    );
    let some = means::binary(
        BinaryOperation::Maximum,
        means::convert(some, long),
        all(1, long),
        long,
    );
    let off = means::compare(
        Order::Ge,
        top_p,
        all(0x3F80_0000, line_of(Element::U32, size)),
        line_of(Element::Bool, size),
    );
    means::select(off, all(i64::MAX as int, long), some, long)
}

/// **The three cuts**: what `kept_by_cuts` returns first.
pub(crate) open spec fn kept_by(v: CutValues, size: (u64, u64), bits: int) -> HloMeaning {
    let (kept, units) = (counted_by(v, size, bits), units_by(v, size));
    means::front(
        bits,
        (key_by(v, size), kept, units, share_by(total_by(kept, units, size), v.top_p, size)),
        grid_of(Element::Bool, size),
    )
}

/// The score of each token in the race: of one that was cut minus infinity.
pub(crate) open spec fn score_by(
    kept: HloMeaning,
    log_weight: HloMeaning,
    luck: HloMeaning,
    size: (u64, u64),
) -> HloMeaning {
    let of = grid_of(Element::F32, size);
    means::select(
        kept,
        means::binary(BinaryOperation::Add, log_weight, luck, of),
        means::constant(Number::MinusInfinity, of),
        of,
    )
}

/// Whether the settings leave no token.
pub(crate) open spec fn nothing_by(
    top_p: HloMeaning,
    min_p: HloMeaning,
    size: (u64, u64),
) -> HloMeaning {
    let (word, on) = (line_of(Element::U32, size), line_of(Element::Bool, size));
    means::binary(
        BinaryOperation::Or,
        zero_by(top_p, word),
        means::binary(
            BinaryOperation::And,
            means::compare(Order::Gt, min_p, all(0x3F80_0000, word), on),
            means::compare(Order::Lt, min_p, all(0x7F80_0000, word), on),
            on,
        ),
        on,
    )
}

/// **The race**: what `drawn_token` returns, by the numbers of draw `at`, for the bits of top-p and
/// of min-p.
pub(crate) open spec fn drawn_by(
    settings: (HloMeaning, HloMeaning),
    kept: HloMeaning,
    log_weight: HloMeaning,
    at: int,
    size: (u64, u64),
) -> HloMeaning {
    let to = line_of(Element::I32, size);
    let luck = means::luck(at, grid_of(Element::F32, size));
    means::select(
        nothing_by(settings.0, settings.1, size),
        all(-1, to),
        first_by(score_by(kept, log_weight, luck, size), size.0, size.1),
        to,
    )
}

// ---------------------------------------------------------------- What a row is
/// `decode` reads the bits of an f32 number as the format says. **A named condition**, which the
/// plan's table of codecs gives.
#[verifier::opaque]
pub(crate) open spec fn reads_f32(decode: spec_fn(Element, int) -> HloNum) -> bool {
    forall|p: int, x: real|
        0 <= p < 0x1_0000_0000 && #[trigger] is_f32(p, x) ==> decode(Element::F32, p)
            == HloNum::Real(x)
}

/// It is so where a run knows each pattern of an f32 as `proofs::floats` says, which holds of every
/// run of a unit whose plan reads f32 by the linked codec (`lemma_run_reads_floats`).
pub(crate) proof fn lemma_reads_f32(decode: spec_fn(Element, int) -> HloNum)
    requires
        forall|p: nat|
            p < patterns(Element::F32) ==> #[trigger] decode(Element::F32, p as int)
                == number_of_bits(Element::F32, p),
    ensures
        reads_f32(decode),
{
    reveal(reads_f32);
    assert forall|p: int, x: real| 0 <= p < 0x1_0000_0000 && #[trigger] is_f32(p, x) implies decode(
        Element::F32,
        p,
    ) == HloNum::Real(x) by {
        let n = p as nat;
        assert(decode(Element::F32, n as int) == number_of_bits(Element::F32, n));
        assert(layout_of_float(Element::F32) == f32_layout());
    }
}

/// One row of a run: its place, its numbers, and the cuts that its settings ask for.
pub ghost struct RowAt {
    /// The run.
    pub w: RunStart,
    /// The chip.
    pub c: int,
    /// The row.
    pub r: int,
    /// Its logits.
    pub l: Tensor,
    /// The words of its settings.
    pub b: Seq<int>,
    /// Its cuts, in numbers.
    pub cut: CutNumbers,
}

/// **The row is one of which the sentence speaks, and the values are its own.**
#[verifier::opaque]
pub(crate) open spec fn stands(v: CutValues, size: (u64, u64), bits: int, a: RowAt) -> bool {
    let (w, c, at) = (a.w, a.c, seq![a.r]);
    &&& w.exact && reads_f32(w.decode) && 0 <= a.r < size.0
    &&& a.l.len() == size.1 && 1 <= size.1 <= 0x10_0000 && a.b.len() == 7
    &&& a.cut.top == a.l[first_max(a.l, a.l.len()) as int] && asks_cuts(a.b, a.cut)
    &&& forall|j: int| 0 <= j < 7 ==> 0 <= #[trigger] a.b[j] < 0x1_0000_0000
    &&& (v.logits)(w).ty == grid_of(Element::F32, size)
    &&& (v.given)(w).ty.element is Bf16 && bits == 16 || (v.given)(w).ty.element is F32 && bits
        == 32
    &&& forall|t: int|
        0 <= t < size.1 ==> #[trigger] cell((v.logits)(w), c, a.r, t) == HloNum::Real(a.l[t])
    &&& forall|t: int|
        0 <= t < size.1 ==> #[trigger] cell((v.given)(w), c, a.r, t) == HloNum::Real(a.l[t])
    &&& forall|t: int|
        0 <= t < size.1 ==> #[trigger] cell((v.bits)(w), c, a.r, t) == HloNum::Held(
            Element::F32,
            a.l[t],
        )
    &&& ((v.largest)(w).at)(c, at) == HloNum::Real(a.cut.top)
    &&& ((v.temperature)(w).at)(c, at) == HloNum::Int(a.b[0])
    &&& ((v.top_k)(w).at)(c, at) == HloNum::Int(a.b[1]) && (v.top_k)(w).ty.element is U32
    &&& ((v.top_p)(w).at)(c, at) == HloNum::Int(a.b[2]) && (v.top_p)(w).ty.element is U32
    &&& ((v.min_p)(w).at)(c, at) == HloNum::Int(a.b[3])
}

// ---------------------------------------------------------------- Single elements
/// A row's number at each of its tokens.
proof fn lemma_each(x: HloMeaning, e: Element, size: (u64, u64), w: RunStart, at: (int, int, int))
    requires
        w.exact,
    ensures
        cell(each_by(x, e, size)(w), at.0, at.1, at.2) == (x(w).at)(at.0, seq![at.1]),
{
    let i = seq![at.1, at.2];
    assert(Seq::new(1, |d: int| i[seq![0usize][d] as int]) =~= seq![at.1]);
}

/// A constant.
proof fn lemma_all(n: int, to: Ty, w: RunStart, c: int, i: HloIndex)
    requires
        w.exact,
        i64::MIN <= n <= i64::MAX,
    ensures
        float_format(to.element) ==> (all(n, to)(w).at)(c, i) == HloNum::Real(n as real),
        !float_format(to.element) && range(to.element).0 <= n <= range(to.element).1 ==> (all(
            n,
            to,
        )(w).at)(c, i) == HloNum::Int(n),
{
    reveal(number);
}

/// The larger of two integers.
proof fn lemma_larger(e: Element, a: int, b: int)
    ensures
        two(BinaryOperation::Maximum, e, HloNum::Int(a), HloNum::Int(b)) == HloNum::Int(
            if a >= b {
                a
            } else {
                b
            },
        ),
{
    reveal(two);
    reveal(two_integers);
}

/// What two real numbers make.
proof fn lemma_of_reals(e: Element, a: real, b: real)
    ensures
        two(BinaryOperation::Add, e, HloNum::Real(a), HloNum::Real(b)) == HloNum::Real(a + b),
        two(BinaryOperation::Subtract, e, HloNum::Real(a), HloNum::Real(b)) == HloNum::Real(a - b),
        two(BinaryOperation::Multiply, e, HloNum::Real(a), HloNum::Real(b)) == HloNum::Real(a * b),
        b != 0real ==> two(BinaryOperation::Divide, e, HloNum::Real(a), HloNum::Real(b))
            == HloNum::Real(a / b),
{
    reveal(two);
    reveal(two_reals);
}

/// One truth value or the other, and both.
pub(crate) proof fn lemma_truths(p: bool, q: bool)
    ensures
        two(BinaryOperation::Or, Element::Bool, truth(p), truth(q)) == truth(p || q),
        two(BinaryOperation::And, Element::Bool, truth(p), truth(q)) == truth(p && q),
{
    assert(0u64 | 0u64 == 0u64 && 1u64 | 0u64 == 1u64 && 0u64 | 1u64 == 1u64 && 1u64 | 1u64 == 1u64)
        by (bit_vector);
    assert(0u64 & 0u64 == 0u64 && 1u64 & 0u64 == 0u64 && 0u64 & 1u64 == 0u64 && 1u64 & 1u64 == 1u64)
        by (bit_vector);
    reveal(two);
    reveal(two_integers);
}

/// The bits of an f32 number, read.
proof fn lemma_bits_read(decode: spec_fn(Element, int) -> HloNum, p: int, x: real)
    requires
        reads_f32(decode),
        0 <= p < 0x1_0000_0000 && is_f32(p, x),
    ensures
        rebitten(decode, HloNum::Int(p), Element::U32, Element::F32) == HloNum::Real(x),
{
    reveal(reads_f32);
    reveal(rebitten);
    assert(pattern(Element::U32, p) == p);
}

/// The bits of 0 are 0.
proof fn lemma_bits_of_zero()
    ensures
        is_f32(0, 0real),
{
    vstd::arithmetic::power2::lemma2_to64();
    let l = f32_layout();
    assert(pow2(l.man_bits) == 0x80_0000 && pow2(l.exp_bits) == 0x100);
    assert(pow2(l.man_bits + l.exp_bits) == 0x8000_0000);
    assert(coral_math::field::man_field(l, 0) == 0 && coral_math::field::exp_field(l, 0) == 0
        && coral_math::field::sign_field(l, 0) == 0);
    assert(0real * coral_math::field::pow2_real(1 - l.bias - l.man_bits) == 0real) by {
        coral_math::index::lemma_real_mul_comm(
            0real,
            coral_math::field::pow2_real(1 - l.bias - l.man_bits),
        );
    }
}

// ---------------------------------------------------------------- The weights and min-p
/// The divisor is the temperature.
proof fn lemma_divisor(v: CutValues, size: (u64, u64), bits: int, a: RowAt)
    requires
        stands(v, size, bits, a),
    ensures
        ({
            let word = line_of(Element::U32, size);
            let least = means::binary(
                BinaryOperation::Maximum,
                v.temperature,
                all(0x80_0000, word),
                word,
            );
            (means::bits_as(least, line_of(Element::F32, size))(a.w).at)(a.c, seq![a.r])
                == HloNum::Real(a.cut.temp)
        }),
{
    reveal(asks_cuts);
    reveal(stands);
    lemma_all(0x80_0000, line_of(Element::U32, size), a.w, a.c, seq![a.r]);
    lemma_larger(Element::U32, a.b[0], 0x80_0000);
    lemma_bits_read(a.w.decode, a.b[0], a.cut.temp);
}

/// **Each token's weight, and its logarithm.**
proof fn lemma_weight(v: CutValues, size: (u64, u64), bits: int, a: RowAt, t: int)
    requires
        stands(v, size, bits, a),
        0 <= t < size.1,
    ensures
        cell(log_weight_by(v, size)(a.w), a.c, a.r, t) is Real,
        cell(weight_by(v, size)(a.w), a.c, a.r, t) == HloNum::Real(weight_at(a.l, a.cut, t)),
{
    reveal(asks_cuts);
    let (w, c, r) = (a.w, a.c, a.r);
    lemma_divisor(v, size, bits, a);
    let word = line_of(Element::U32, size);
    let least = means::binary(BinaryOperation::Maximum, v.temperature, all(0x80_0000, word), word);
    let divisor = means::bits_as(least, line_of(Element::F32, size));
    lemma_each(v.largest, Element::F32, size, w, (c, r, t));
    lemma_each(divisor, Element::F32, size, w, (c, r, t));
    assert(cell((v.logits)(w), c, r, t) == HloNum::Real(a.l[t]) && ((v.largest)(w).at)(c, seq![r])
        == HloNum::Real(a.cut.top) && w.exact && asks_cuts(a.b, a.cut)) by {
        reveal(stands);
    }
    lemma_cut_numbers(a.b, a.cut);
    lemma_of_reals(Element::F32, a.l[t], a.cut.top);
    lemma_of_reals(Element::F32, a.l[t] - a.cut.top, a.cut.temp);
    assert(cell(log_weight_by(v, size)(w), c, r, t) == HloNum::Real(
        (a.l[t] - a.cut.top) / a.cut.temp,
    ));
    reveal(one);
}

/// The least weight is the cuts'.
proof fn lemma_least(v: CutValues, size: (u64, u64), bits: int, a: RowAt)
    requires
        stands(v, size, bits, a),
    ensures
        (least_by(v, size)(a.w).at)(a.c, seq![a.r]) == HloNum::Real(a.cut.least),
{
    reveal(asks_cuts);
    reveal(stands);
    let (w, c, at) = (a.w, a.c, seq![a.r]);
    let word = line_of(Element::U32, size);
    lemma_all(0x7F80_0000, word, w, c, at);
    lemma_all(0, word, w, c, at);
    let off = a.b[3] >= 0x7F80_0000;
    if off {
        lemma_bits_of_zero();
        lemma_bits_read(w.decode, 0, 0real);
    } else {
        lemma_bits_read(w.decode, a.b[3], a.cut.least);
    }
    reveal(compared);
    reveal(select);
}

/// **Min-p keeps what `by_weight` keeps.**
proof fn lemma_heavy(v: CutValues, size: (u64, u64), bits: int, a: RowAt, t: int)
    requires
        stands(v, size, bits, a),
        0 <= t < size.1,
    ensures
        cell(heavy_by(v, size)(a.w), a.c, a.r, t) == truth(by_weight(a.l, a.cut)(t)),
{
    reveal(asks_cuts);
    let (w, c, r) = (a.w, a.c, a.r);
    lemma_weight(v, size, bits, a, t);
    lemma_least(v, size, bits, a);
    lemma_each(v.largest, Element::F32, size, w, (c, r, t));
    lemma_each(least_by(v, size), Element::F32, size, w, (c, r, t));
    assert(cell((v.logits)(w), c, r, t) == HloNum::Real(a.l[t]) && ((v.largest)(w).at)(c, seq![r])
        == HloNum::Real(a.cut.top) && w.exact) by {
        reveal(stands);
    }
    let on = grid_of(Element::Bool, size);
    let first = means::compare(
        Order::Ge,
        weight_by(v, size),
        each_by(least_by(v, size), Element::F32, size),
        on,
    );
    let second = means::compare(Order::Eq, v.logits, each_by(v.largest, Element::F32, size), on);
    let (p, q) = (weight_at(a.l, a.cut, t) >= a.cut.least, a.l[t] == a.cut.top);
    assert(cell(first(w), c, r, t) == truth(p) && cell(second(w), c, r, t) == truth(q)) by {
        reveal(compared);
    }
    lemma_truths(p, q);
}

// ---------------------------------------------------------------- Top-k
/// A key stands in the order of its logit.
proof fn lemma_key(v: CutValues, size: (u64, u64), bits: int, a: RowAt, t: int)
    requires
        stands(v, size, bits, a),
        0 <= t < size.1,
    ensures
        cell(key_by(v, size)(a.w), a.c, a.r, t) == HloNum::Ranked(
            (v.given)(a.w).ty.element,
            a.l[t],
        ),
{
    reveal(asks_cuts);
    reveal(stands);
    reveal(ranked_by_bits);
    assert(cell((v.given)(a.w), a.c, a.r, t) == HloNum::Real(a.l[t]));
    assert(cell((v.bits)(a.w), a.c, a.r, t) == HloNum::Held(Element::F32, a.l[t]));
}

/// The limit of top-k is the cuts'.
proof fn lemma_most(v: CutValues, size: (u64, u64), bits: int, a: RowAt)
    requires
        stands(v, size, bits, a),
    ensures
        (most_by(v, size)(a.w).at)(a.c, seq![a.r]) == HloNum::Int(a.cut.most),
{
    reveal(asks_cuts);
    reveal(stands);
    let (w, c, at) = (a.w, a.c, seq![a.r]);
    let to = line_of(Element::I32, size);
    lemma_all(1, to, w, c, at);
    lemma_all(i32::MAX as int, to, w, c, at);
    let k = means::bits_as(v.top_k, to);
    let b = a.b[1];
    assert(0 <= b < 0x1_0000_0000);
    let n = if b < 0x8000_0000 {
        b
    } else {
        b - 0x1_0000_0000
    };
    assert((k(w).at)(c, at) == HloNum::Int(n)) by {
        reveal(rebitten);
        assert(pattern(Element::U32, b) == b);
    }
    reveal(compared);
    reveal(select);
}

/// The row as top-k ranks it.
spec fn counted_row(v: CutValues, bits: int, a: RowAt) -> RankedRow {
    RankedRow {
        l: a.l,
        among: by_weight(a.l, a.cut),
        measure: one_each_token(),
        of: (v.given)(a.w).ty.element,
        bits,
    }
}

/// **Top-k keeps what `by_count` keeps.**
proof fn lemma_counted(v: CutValues, size: (u64, u64), bits: int, a: RowAt, t: int)
    requires
        stands(v, size, bits, a),
        0 <= t < size.1,
    ensures
        cell(counted_by(v, size, bits)(a.w), a.c, a.r, t) == truth(by_count(a.l, a.cut)(t)),
{
    reveal(asks_cuts);
    let (w, c, r) = (a.w, a.c, a.r);
    let row = counted_row(v, bits, a);
    let ones = all(1, grid_of(Element::I32, size));
    let of = (key_by(v, size), heavy_by(v, size), ones, most_by(v, size));
    let n = size.1 as int;
    assert(w.exact && a.l.len() == n && n <= 0x10_0000 && ((row.of is Bf16 && bits == 16) || (
    row.of is F32 && bits == 32))) by {
        reveal(stands);
    }
    lemma_most(v, size, bits, a);
    assert(holds_row(row, (of.0(w), of.1(w), of.2(w), of.3(w)), c, r, a.cut.most)) by {
        assert forall|k: int| 0 <= k < n implies #[trigger] cell(of.0(w), c, r, k)
            == HloNum::Ranked(row.of, row.l[k]) by {
            lemma_key(v, size, bits, a, k);
        }
        assert forall|k: int| 0 <= k < n implies #[trigger] cell(of.1(w), c, r, k) == truth(
            (row.among)(k),
        ) by {
            lemma_heavy(v, size, bits, a, k);
        }
        assert forall|k: int| 0 <= k < n && (row.among)(k) implies #[trigger] cell(of.2(w), c, r, k)
            == HloNum::Int((row.measure)(k)) by {
            lemma_all(1, grid_of(Element::I32, size), w, c, seq![r, k]);
        }
    }
    assert(can_be_cut(row, range(Element::I32).1)) by {
        reveal(can_be_cut);
        assert forall|k: int| 0 <= k < n implies #[trigger] (row.measure)(k) * row.l.len() <= range(
            Element::I32,
        ).1 by {
            assert((row.measure)(k) == 1);
            vstd::arithmetic::mul::lemma_mul_basics(n);
        }
    }
    lemma_front_is(row, of, grid_of(Element::Bool, size), w, (c, r, t), a.cut.most);
}

// ---------------------------------------------------------------- Top-p
/// Each token's units.
proof fn lemma_units_cell(v: CutValues, size: (u64, u64), bits: int, a: RowAt, t: int)
    requires
        stands(v, size, bits, a),
        0 <= t < size.1,
        0 <= units_at(a.l, a.cut)(t) <= 0x100_0000_0000,
        weight_at(a.l, a.cut, t) >= 0real,
    ensures
        cell(units_by(v, size)(a.w), a.c, a.r, t) == HloNum::Int(units_at(a.l, a.cut)(t)),
{
    reveal(asks_cuts);
    let (w, c, r) = (a.w, a.c, a.r);
    let of = grid_of(Element::F32, size);
    assert(w.exact) by {
        reveal(stands);
    }
    lemma_weight(v, size, bits, a, t);
    lemma_all(0x100_0000_0000, of, w, c, seq![r, t]);
    let x = weight_at(a.l, a.cut, t);
    lemma_of_reals(Element::F32, x, 1099511627776real);
    assert(0x100_0000_0000int as real == 1099511627776real);
    reveal(converted);
}

/// The sum of the units is theirs, as a fold in i64.
proof fn lemma_total_folded(
    g: spec_fn(int) -> HloNum,
    among: spec_fn(int) -> bool,
    measure: spec_fn(int) -> int,
    n: int,
)
    requires
        0 <= n <= 0x10_0000,
        forall|k: int| 0 <= k < n ==> 0 <= #[trigger] measure(k) <= 0x100_0000_0000,
        forall|k: int|
            0 <= k < n ==> #[trigger] g(k) == HloNum::Int(
                if among(k) {
                    measure(k)
                } else {
                    0
                },
            ),
    ensures
        folded(Fold::Add, Element::I64, g, n) == HloNum::Int(sum_among(among, measure, n)),
        0 <= sum_among(among, measure, n) <= n * 0x100_0000_0000,
    decreases n,
{
    if n == 0 {
        reveal(neutral);
    } else {
        lemma_total_folded(g, among, measure, n - 1);
        assert(0 <= measure(n - 1) <= 0x100_0000_0000);
        assert(g(n - 1) == HloNum::Int(
            if among(n - 1) {
                measure(n - 1)
            } else {
                0
            },
        ));
        reveal_with_fuel(sum_among, 2);
        reveal(two);
        reveal(two_integers);
    }
}

/// The row as top-p ranks it.
spec fn shared_row(v: CutValues, bits: int, a: RowAt) -> RankedRow {
    RankedRow {
        l: a.l,
        among: by_count(a.l, a.cut),
        measure: units_at(a.l, a.cut),
        of: (v.given)(a.w).ty.element,
        bits,
    }
}

/// The numbers of the units fit.
proof fn lemma_fits(v: CutValues, size: (u64, u64), bits: int, a: RowAt)
    requires
        stands(v, size, bits, a),
    ensures
        forall|t: int|
            0 <= t < size.1 ==> 0 <= #[trigger] units_at(a.l, a.cut)(t) <= 0x100_0000_0000,
        forall|t: int| 0 <= t < size.1 ==> #[trigger] weight_at(a.l, a.cut, t) >= 0real,
        0 <= units_in_all(a.l, a.cut) <= 0x1000_0000_0000_0000,
{
    reveal(asks_cuts);
    reveal(stands);
    lemma_units_fit(a.l, settings_of(a.b), a.b, a.cut);
    assert forall|t: int| 0 <= t < size.1 implies 0 <= #[trigger] units_at(a.l, a.cut)(t)
        <= 0x100_0000_0000 by {
        assert(weight_at(a.l, a.cut, t) > 0real);
    }
}

/// All units of what top-k left.
proof fn lemma_total(v: CutValues, size: (u64, u64), bits: int, a: RowAt)
    requires
        stands(v, size, bits, a),
    ensures
        (total_by(counted_by(v, size, bits), units_by(v, size), size)(a.w).at)(a.c, seq![a.r])
            == HloNum::Int(units_in_all(a.l, a.cut)),
{
    reveal(asks_cuts);
    let (w, c, r) = (a.w, a.c, a.r);
    let to = grid_of(Element::I64, size);
    let (kept, units) = (counted_by(v, size, bits), units_by(v, size));
    let some = means::select(kept, units, all(0, to), to);
    let g = |k: int| cell(some(w), c, r, k);
    let n = size.1 as int;
    assert(w.exact && a.l.len() == n && n <= 0x10_0000) by {
        reveal(stands);
    }
    lemma_fits(v, size, bits, a);
    let (among, measure) = (by_count(a.l, a.cut), units_at(a.l, a.cut));
    assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == HloNum::Int(
        if among(k) {
            measure(k)
        } else {
            0
        },
    ) by {
        lemma_counted(v, size, bits, a, k);
        assert(0 <= measure(k));
        assert(weight_at(a.l, a.cut, k) >= 0real);
        lemma_units_cell(v, size, bits, a, k);
        lemma_all(0, to, w, c, seq![r, k]);
        reveal(select);
    }
    lemma_total_folded(g, among, measure, n);
    assert(some(w).ty == to) by {
        reveal(select);
    }
    lemma_row_folded(Fold::Add, some, line_of(Element::I64, size), size, w, (c, r));
}

/// A share of the units in whole numbers, at least 1, as the program makes it.
proof fn lemma_share_of(p: real, total: int)
    requires
        0real < p <= 1real,
        0 <= total <= 0x1000_0000_0000_0000,
    ensures
        ({
            let n = (p * (total as real)).floor();
            &&& 0 <= n <= total
            &&& converted(HloNum::Real(p * (total as real)), Element::I64) == HloNum::Int(n)
        }),
{
    coral_math::index::lemma_real_mul_nonneg(p, total as real);
    coral_math::index::lemma_real_mul_shrinks(p, total as real);
    reveal(converted);
}

/// The limit of top-p is the cuts'.
proof fn lemma_share(v: CutValues, size: (u64, u64), bits: int, a: RowAt, total: HloMeaning)
    requires
        stands(v, size, bits, a),
        (total(a.w).at)(a.c, seq![a.r]) == HloNum::Int(units_in_all(a.l, a.cut)),
    ensures
        (share_by(total, v.top_p, size)(a.w).at)(a.c, seq![a.r]) == HloNum::Int(
            units_let(a.l, a.cut),
        ),
{
    reveal(asks_cuts);
    let (w, c, at) = (a.w, a.c, seq![a.r]);
    let (long, float) = (line_of(Element::I64, size), line_of(Element::F32, size));
    lemma_fits(v, size, bits, a);
    assert(w.exact && reads_f32(w.decode) && ((v.top_p)(w).at)(c, at) == HloNum::Int(a.b[2]) && (
    v.top_p)(w).ty.element is U32 && asks_cuts(a.b, a.cut) && 0 <= a.b[2] < 0x1_0000_0000) by {
        reveal(stands);
    }
    let sum = units_in_all(a.l, a.cut);
    lemma_all(1, long, w, c, at);
    lemma_all(i64::MAX as int, long, w, c, at);
    lemma_all(0x3F80_0000, line_of(Element::U32, size), w, c, at);
    if a.cut.whole {
        reveal(compared);
        reveal(select);
    } else {
        lemma_bits_read(w.decode, a.b[2], a.cut.share);
        lemma_cut_numbers(a.b, a.cut);
        assert((means::convert(total, float)(w).at)(c, at) == HloNum::Real(sum as real)) by {
            reveal(converted);
        }
        lemma_of_reals(Element::F32, a.cut.share, sum as real);
        lemma_share_of(a.cut.share, sum);
        let n = (a.cut.share * (sum as real)).floor();
        lemma_larger(Element::I64, n, 1);
        reveal(compared);
        reveal(select);
    }
}

/// **All three cuts keep what `is_kept` keeps.**
proof fn lemma_kept(v: CutValues, size: (u64, u64), bits: int, a: RowAt, t: int)
    requires
        stands(v, size, bits, a),
        0 <= t < size.1,
    ensures
        cell(kept_by(v, size, bits)(a.w), a.c, a.r, t) == truth(is_kept(a.l, a.cut, t)),
{
    reveal(asks_cuts);
    let (w, c, r) = (a.w, a.c, a.r);
    let row = shared_row(v, bits, a);
    let (kept, units) = (counted_by(v, size, bits), units_by(v, size));
    let total = total_by(kept, units, size);
    let of = (key_by(v, size), kept, units, share_by(total, v.top_p, size));
    let (n, limit) = (size.1 as int, units_let(a.l, a.cut));
    assert(w.exact && a.l.len() == n && n <= 0x10_0000 && ((row.of is Bf16 && bits == 16) || (
    row.of is F32 && bits == 32))) by {
        reveal(stands);
    }
    lemma_fits(v, size, bits, a);
    lemma_total(v, size, bits, a);
    lemma_share(v, size, bits, a, total);
    assert(holds_row(row, (of.0(w), of.1(w), of.2(w), of.3(w)), c, r, limit)) by {
        assert forall|k: int| 0 <= k < n implies #[trigger] cell(of.0(w), c, r, k)
            == HloNum::Ranked(row.of, row.l[k]) by {
            lemma_key(v, size, bits, a, k);
        }
        assert forall|k: int| 0 <= k < n implies #[trigger] cell(of.1(w), c, r, k) == truth(
            (row.among)(k),
        ) by {
            lemma_counted(v, size, bits, a, k);
        }
        assert forall|k: int| 0 <= k < n && (row.among)(k) implies #[trigger] cell(of.2(w), c, r, k)
            == HloNum::Int((row.measure)(k)) by {
            assert(0 <= units_at(a.l, a.cut)(k));
            assert(weight_at(a.l, a.cut, k) >= 0real);
            lemma_units_cell(v, size, bits, a, k);
        }
    }
    assert(can_be_cut(row, range(Element::I64).1)) by {
        reveal(can_be_cut);
        assert forall|k: int| 0 <= k < n implies #[trigger] (row.measure)(k) * row.l.len() <= range(
            Element::I64,
        ).1 by {
            let m = (row.measure)(k);
            assert(0 <= units_at(a.l, a.cut)(k) <= 0x100_0000_0000);
            vstd::arithmetic::mul::lemma_mul_inequality(m, 0x100_0000_0000, n);
        }
    }
    lemma_front_is(row, of, grid_of(Element::Bool, size), w, (c, r, t), limit);
}

// ---------------------------------------------------------------- The race
/// A score is a real number where the token is kept, and else minus infinity.
spec fn is_score(x: HloNum, kept: bool) -> bool {
    if kept {
        x is Real
    } else {
        x is Low
    }
}

/// The largest of such scores is a real one where one is kept, and it is the score of a kept
/// token.
proof fn lemma_best(g: spec_fn(int) -> HloNum, kept: spec_fn(int) -> bool, n: int) -> (t: int)
    requires
        1 <= n,
        forall|k: int| 0 <= k < n ==> is_score(#[trigger] g(k), kept(k)),
    ensures
        0 <= t < n && folded(Fold::Maximum, Element::F32, g, n) == g(t),
        kept(t) || forall|k: int| 0 <= k < n ==> !#[trigger] kept(k),
    decreases n,
{
    if n == 1 {
        assert(is_score(g(0), kept(0)));
        0
    } else {
        let t = lemma_best(g, kept, n - 1);
        assert(is_score(g(n - 1), kept(n - 1)) && is_score(g(t), kept(t)));
        reveal(two);
        reveal(two_reals);
        if two(BinaryOperation::Maximum, Element::F32, g(t), g(n - 1)) == g(t) && (kept(t) || !kept(
            n - 1,
        )) {
            t
        } else {
            n - 1
        }
    }
}

/// The smallest of the places marked, where `n` stands for one that is not: a marked one, if there
/// is any.
proof fn lemma_smallest(
    h: spec_fn(int) -> HloNum,
    marked: spec_fn(int) -> bool,
    n: int,
    m: int,
) -> (t: int)
    requires
        1 <= m <= n,
        forall|k: int|
            0 <= k < n ==> #[trigger] h(k) == HloNum::Int(
                if marked(k) {
                    k
                } else {
                    n
                },
            ),
    ensures
        folded(Fold::Minimum, Element::I32, h, m) == HloNum::Int(t),
        t == n && (forall|k: int| 0 <= k < m ==> !#[trigger] marked(k)) || 0 <= t < m && marked(t),
    decreases m,
{
    assert(h(m - 1) == HloNum::Int(
        if marked(m - 1) {
            m - 1
        } else {
            n
        },
    ));
    if m == 1 {
        if marked(0) {
            0
        } else {
            n
        }
    } else {
        let t = lemma_smallest(h, marked, n, m - 1);
        reveal(two);
        reveal(two_integers);
        if marked(m - 1) && t == n {
            m - 1
        } else {
            t
        }
    }
}

/// **The winner of the race is a token that was kept**, if there is one, whatever the scores are.
proof fn lemma_winner(
    x: HloMeaning,
    kept: spec_fn(int) -> bool,
    size: (u64, u64),
    w: RunStart,
    at: (int, int),
) -> (t: int)
    requires
        x(w).ty == grid_of(Element::F32, size),
        1 <= size.1 <= 0x10_0000 && w.exact,
        forall|k: int| 0 <= k < size.1 ==> is_score(#[trigger] cell(x(w), at.0, at.1, k), kept(k)),
        exists|k: int| 0 <= k < size.1 && #[trigger] kept(k),
    ensures
        0 <= t < size.1 && kept(t),
        (first_by(x, size.0, size.1)(w).at)(at.0, seq![at.1]) == HloNum::Int(t),
{
    let (rows, n) = size;
    let (c, r) = at;
    let (of, ints) = (grid_of(Element::F32, size), grid_of(Element::I32, size));
    let largest = means::reduce(Fold::Maximum, seq![1usize], x, line_of(Element::F32, size));
    let each = each_by(largest, Element::F32, size);
    let is_largest = means::compare(Order::Eq, x, each, grid_of(Element::Bool, size));
    let index = means::select(is_largest, means::iota(1, ints), all(n as int, ints), ints);
    let g = |k: int| cell(x(w), c, r, k);
    assert forall|k: int| 0 <= k < n implies is_score(#[trigger] g(k), kept(k)) by {
        assert(is_score(cell(x(w), c, r, k), kept(k)));
    }
    let best = lemma_best(g, kept, n as int);
    lemma_row_folded(Fold::Maximum, x, line_of(Element::F32, size), size, w, at);
    assert((largest(w).at)(c, seq![r]) == g(best));
    let marked = |k: int| g(k) == g(best);
    let h = |k: int| cell(index(w), c, r, k);
    assert forall|k: int| 0 <= k < n implies #[trigger] h(k) == HloNum::Int(
        if marked(k) {
            k
        } else {
            n as int
        },
    ) by {
        lemma_each(largest, Element::F32, size, w, (c, r, k));
        lemma_all(n as int, ints, w, c, seq![r, k]);
        assert(is_score(g(k), kept(k)) && is_score(g(best), kept(best)));
        assert(cell(is_largest(w), c, r, k) == truth(marked(k))) by {
            reveal(compared);
        }
        reveal(select);
        reveal(converted);
    }
    assert(marked(best));
    let t = lemma_smallest(h, marked, n as int, n as int);
    assert(index(w).ty == ints) by {
        reveal(select);
    }
    lemma_row_folded(Fold::Minimum, index, line_of(Element::I32, size), size, w, at);
    assert(first_by(x, rows, n) == means::reduce(
        Fold::Minimum,
        seq![1usize],
        index,
        line_of(Element::I32, size),
    ));
    assert(is_score(g(t), kept(t)) && is_score(g(best), kept(best)));
    t
}

/// The row has a candidate.
proof fn lemma_something(v: CutValues, size: (u64, u64), bits: int, a: RowAt)
    requires
        stands(v, size, bits, a),
    ensures
        (nothing_by(v.top_p, v.min_p, size)(a.w).at)(a.c, seq![a.r]) == HloNum::Int(0),
{
    reveal(asks_cuts);
    reveal(stands);
    let (w, c, at) = (a.w, a.c, seq![a.r]);
    let word = line_of(Element::U32, size);
    lemma_all(0, word, w, c, at);
    lemma_all(0x7F80_0000, word, w, c, at);
    lemma_all(0x3F80_0000, word, w, c, at);
    let (p, m) = (a.b[2], a.b[3]);
    lemma_truths(p == 0, p >= 0x7F80_0000);
    lemma_truths(m > 0x3F80_0000, m < 0x7F80_0000);
    lemma_truths(false, false);
    reveal(compared);
}

/// **A drawn token is one that the operator accepts**, whatever the numbers of the draw are.
pub(crate) proof fn theorem_drawn(
    v: CutValues,
    size: (u64, u64),
    bits: int,
    a: RowAt,
    at: int,
    p: Tensor,
) -> (t: int)
    requires
        stands(v, size, bits, a),
        p.len() == 1,
    ensures
        0 <= t < size.1,
        (drawn_by((v.top_p, v.min_p), kept_by(v, size, bits), log_weight_by(v, size), at, size)(
            a.w,
        ).at)(a.c, seq![a.r]) == HloNum::Int(t),
        Sample::decides(
            seq![size.1 as nat],
            seq![seq![a.l], seq![settings_of(a.b)], seq![p]],
            seq![t as real],
        ),
{
    reveal(asks_cuts);
    let (w, c, r) = (a.w, a.c, a.r);
    let (kept, log_weight) = (kept_by(v, size, bits), log_weight_by(v, size));
    let of = grid_of(Element::F32, size);
    let luck = means::luck(at, of);
    let score = score_by(kept, log_weight, luck, size);
    let stays = |k: int| is_kept(a.l, a.cut, k);
    assert forall|k: int| 0 <= k < size.1 implies is_score(
        #[trigger] cell(score(w), c, r, k),
        stays(k),
    ) by {
        lemma_kept(v, size, bits, a, k);
        lemma_weight(v, size, bits, a, k);
        assert(w.exact) by {
            reveal(stands);
        }
        let x = cell(log_weight(w), c, r, k)->Real_0;
        lemma_of_reals(Element::F32, x, (w.own.numbers)(at, c, seq![r, k]));
        reveal(select);
        reveal(number);
    }
    let first = first_max(a.l, a.l.len()) as int;
    assert(1 <= size.1 <= 0x10_0000 && w.exact && a.l.len() == size.1 && stays(first) && 0 <= first
        < size.1) by {
        reveal(stands);
        lemma_first_max_range(a.l, a.l.len());
        theorem_one_is_kept(a.l, settings_of(a.b), a.b, a.cut);
    }
    assert(score(w).ty == of) by {
        reveal(select);
    }
    let t = lemma_winner(score, stays, size, w, (c, r));
    lemma_something(v, size, bits, a);
    assert((drawn_by((v.top_p, v.min_p), kept, log_weight, at, size)(w).at)(c, seq![r])
        == HloNum::Int(t)) by {
        reveal(select);
    }
    assert(is_kept(a.l, a.cut, t));
    assert(Sample::decides(
        seq![size.1 as nat],
        seq![seq![a.l], seq![settings_of(a.b)], seq![p]],
        seq![t as real],
    )) by {
        reveal(stands);
        theorem_kept_is_allowed(a.l, settings_of(a.b), p, a.b, a.cut, t);
    }
    t
}

// ---------------------------------------------------------------- The sentence
/// The words of a row's settings.
pub(crate) open spec fn words_of(settings: HloValue, c: int, r: int) -> Seq<int> {
    Seq::new(7, |j: int| cell(settings, c, r, j)->Int_0)
}

/// **The row draws, and the sentence speaks of it.** Its logits are numbers. Its settings are words
/// of 32 bits that ask for no greedy decoding and leave a candidate: top-p is above 0, and min-p at
/// most 1. Its temperature is no number between 0 and 2^-126, which this program takes for 2^-126.
/// One with its sign set, an infinite one and one that is no number are greedy, by the operator and
/// by the program, so the greedy sentence speaks of them.
///
/// One thing is asked by name that is no matter of the row: that the run reads the bits of an f32
/// as the format says. That the printed lines of a key, a front and a draw do what is said of them
/// here is asked of nobody: it is proved (`proofs::rank_lines`, `proofs::fronts::whole`,
/// `builder::luck`).
#[verifier::opaque]
pub(crate) open spec fn draws_here(
    given: (HloValue, HloValue, HloValue),
    w: RunStart,
    c: int,
    r: int,
) -> bool {
    w.exact && reads_f32(w.decode) && is_a_draw(given, c, r)
}

/// What of that is a matter of the row.
#[verifier::opaque]
pub(crate) open spec fn is_a_draw(given: (HloValue, HloValue, HloValue), c: int, r: int) -> bool {
    let b = words_of(given.1, c, r);
    &&& is_row(given.0, c, r) && is_row(given.1, c, r) && is_row(given.2, c, r)
    &&& forall|j: int| 0 <= j < 7 ==> 0 <= #[trigger] b[j] < 0x1_0000_0000
    &&& 0x80_0000 <= b[0] < 0x7F80_0000 && b[1] != 1
    &&& 0 < b[2] < 0x7F80_0000 && (b[3] <= 0x3F80_0000 || b[3] >= 0x7F80_0000)
}

/// **The token of each row that draws is one that the operator accepts**, for every run, so
/// whatever its random numbers are. `given` are the logits, the settings and the position.
#[verifier::opaque]
pub(crate) open spec fn draws(
    size: (u64, u64),
    given: (HloMeaning, HloMeaning, HloMeaning),
    out: HloMeaning,
) -> bool {
    forall|w: RunStart, c: int, r: int|
        0 <= r < size.0 && #[trigger] draws_here((given.0(w), given.1(w), given.2(w)), w, c, r)
            ==> is_drawn(size, (given.0(w), given.1(w), given.2(w)), out(w), c, r)
}

/// One row of it.
#[verifier::opaque]
pub(crate) open spec fn is_drawn(
    size: (u64, u64),
    given: (HloValue, HloValue, HloValue),
    out: HloValue,
    c: int,
    r: int,
) -> bool {
    cell(out, c, r, 0) matches HloNum::Int(t) && Sample::decides(
        seq![size.1 as nat],
        seq![seq![row_of(given.0, c, r)], seq![row_of(given.1, c, r)], seq![row_of(given.2, c, r)]],
        seq![t as real],
    )
}

/// The values are the calls of the sampler: what the cuts take of what the program is given.
#[verifier::opaque]
pub(crate) open spec fn is_sampler(
    size: (u64, u64),
    given: (HloMeaning, HloMeaning, HloMeaning),
    of: (Element, Element),
    v: CutValues,
) -> bool {
    &&& 1 <= size.1 <= 0x10_0000 && (of.0 is Bf16 || of.0 is F32)
    &&& typed_as(given.0, grid_of(of.0, size))
    &&& typed_as(given.1, Ty { element: Element::U32, shape: seq![size.0, 7] })
    &&& typed_as(given.2, Ty { element: of.1, shape: seq![size.0, 1] })
    &&& v.given == given.0 && same_numbers(v.logits, given.0)
    &&& typed_as(v.logits, grid_of(Element::F32, size))
    &&& v.bits == means::bits_as(v.logits, grid_of(Element::U32, size))
    &&& has_largest(v.largest, v.logits)
    &&& is_setting(v.temperature, given.1, 0) && is_setting(v.top_k, given.1, 1)
    &&& is_setting(v.top_p, given.1, 2) && is_setting(v.min_p, given.1, 3)
    &&& typed_as(v.top_k, line_of(Element::U32, size))
    &&& typed_as(v.top_p, line_of(Element::U32, size))
}

/// The width of a key of such logits.
pub(crate) open spec fn width_of(of: Element) -> int {
    if of is Bf16 {
        16
    } else {
        32
    }
}

/// The logits in f32, their bits and the largest of them.
proof fn lemma_logits_are(
    size: (u64, u64),
    given: (HloMeaning, HloMeaning, HloMeaning),
    of: (Element, Element),
    v: CutValues,
    at: (RunStart, int, int),
)
    requires
        is_sampler(size, given, of, v),
        at.0.exact && is_row(given.0(at.0), at.1, at.2),
    ensures
        ({
            let (w, c, r) = at;
            let l = row_of(given.0(w), c, r);
            &&& l.len() == size.1
            &&& (v.logits)(w).ty == grid_of(Element::F32, size) && (v.given)(w).ty == grid_of(
                of.0,
                size,
            )
            &&& forall|t: int|
                0 <= t < size.1 ==> #[trigger] cell((v.logits)(w), c, r, t) == HloNum::Real(l[t])
            &&& forall|t: int|
                0 <= t < size.1 ==> #[trigger] cell((v.given)(w), c, r, t) == HloNum::Real(l[t])
            &&& forall|t: int|
                0 <= t < size.1 ==> #[trigger] cell((v.bits)(w), c, r, t) == HloNum::Held(
                    Element::F32,
                    l[t],
                )
            &&& is_row((v.logits)(w), c, r)
            &&& ((v.largest)(w).at)(c, seq![r]) == HloNum::Real(l[first_max(l, l.len()) as int])
        }),
{
    let (w, c, r) = at;
    let l = row_of(given.0(w), c, r);
    reveal(is_sampler);
    assert(given.0(w).ty == grid_of(of.0, size) && (v.logits)(w).ty == grid_of(Element::F32, size))
        by {
        reveal(typed_as);
    }
    assert(l.len() == size.1) by {
        reveal(row_of);
    }
    assert forall|t: int| 0 <= t < size.1 implies #[trigger] cell((v.given)(w), c, r, t)
        == HloNum::Real(l[t]) by {
        reveal(is_row);
        reveal(row_of);
        assert(is_known(of.0, cell(given.0(w), c, r, t)));
    }
    assert forall|t: int| 0 <= t < size.1 implies #[trigger] cell((v.logits)(w), c, r, t)
        == HloNum::Real(l[t]) by {
        reveal(same_numbers);
        assert(cell((v.given)(w), c, r, t) == HloNum::Real(l[t]));
        assert(((v.logits)(w).at)(c, seq![r, t]) == HloNum::Real(l[t]));
    }
    assert forall|t: int| 0 <= t < size.1 implies #[trigger] cell((v.bits)(w), c, r, t)
        == HloNum::Held(Element::F32, l[t]) by {
        assert(cell((v.logits)(w), c, r, t) == HloNum::Real(l[t]));
        reveal(rebitten);
    }
    lemma_row_is((v.logits)(w), c, r, l);
    assert(((v.largest)(w).at)(c, seq![r]) == HloNum::Real(l[first_max(l, l.len()) as int])) by {
        reveal(has_largest);
    }
}

/// A row has one position and at most 2^20 tokens, and its logits came in a format that has a key.
proof fn lemma_row_sizes(
    size: (u64, u64),
    given: (HloMeaning, HloMeaning, HloMeaning),
    of: (Element, Element),
    v: CutValues,
    (w, c, r): (RunStart, int, int),
)
    requires
        is_sampler(size, given, of, v),
    ensures
        1 <= size.1 <= 0x10_0000 && (of.0 is Bf16 || of.0 is F32),
        row_of(given.2(w), c, r).len() == 1,
{
    reveal(is_sampler);
    reveal(typed_as);
    reveal(row_of);
    assert(given.2(w).ty.shape == seq![size.0, 1u64]);
}

/// The words of the settings are integers, and the row of them is these as numbers.
proof fn lemma_words_are(
    size: (u64, u64),
    given: (HloMeaning, HloMeaning, HloMeaning),
    of: (Element, Element),
    v: CutValues,
    at: (RunStart, int, int),
)
    requires
        is_sampler(size, given, of, v),
        0 <= at.2 < size.0 && is_row(given.1(at.0), at.1, at.2),
    ensures
        ({
            let (w, c, r) = at;
            let b = words_of(given.1(w), c, r);
            &&& row_of(given.1(w), c, r) == settings_of(b)
            &&& ((v.temperature)(w).at)(c, seq![r]) == HloNum::Int(b[0])
            &&& ((v.top_k)(w).at)(c, seq![r]) == HloNum::Int(b[1]) && (v.top_k)(w).ty.element is U32
            &&& ((v.top_p)(w).at)(c, seq![r]) == HloNum::Int(b[2]) && (v.top_p)(w).ty.element is U32
            &&& ((v.min_p)(w).at)(c, seq![r]) == HloNum::Int(b[3])
        }),
{
    let (w, c, r) = at;
    let b = words_of(given.1(w), c, r);
    reveal(is_sampler);
    assert(given.1(w).ty == (Ty { element: Element::U32, shape: seq![size.0, 7] }) && (v.top_k)(
        w,
    ).ty.element is U32 && (v.top_p)(w).ty.element is U32) by {
        reveal(typed_as);
    }
    assert forall|j: int| 0 <= j < 7 implies #[trigger] cell(given.1(w), c, r, j) == HloNum::Int(
        b[j],
    ) by {
        reveal(is_row);
        assert(is_known(Element::U32, cell(given.1(w), c, r, j)));
    }
    assert(row_of(given.1(w), c, r) =~= settings_of(b)) by {
        reveal(row_of);
        assert forall|j: int| 0 <= j < 7 implies #[trigger] row_of(given.1(w), c, r)[j]
            == b[j] as real by {
            assert(cell(given.1(w), c, r, j) == HloNum::Int(b[j]));
        }
    }
    assert(cell(given.1(w), c, r, 0) == HloNum::Int(b[0]));
    assert(cell(given.1(w), c, r, 1) == HloNum::Int(b[1]));
    assert(cell(given.1(w), c, r, 2) == HloNum::Int(b[2]));
    assert(cell(given.1(w), c, r, 3) == HloNum::Int(b[3]));
    reveal(is_setting);
}

/// A row that asks for no greedy decoding is told so.
proof fn lemma_not_greedy(
    temperature: HloMeaning,
    top_k: HloMeaning,
    size: (u64, u64),
    w: RunStart,
    at: (int, int),
    b: (int, int),
)
    requires
        w.exact && top_k(w).ty.element is U32,
        (temperature(w).at)(at.0, seq![at.1]) == HloNum::Int(b.0),
        (top_k(w).at)(at.0, seq![at.1]) == HloNum::Int(b.1),
        0 < b.0 < 0x7F80_0000 && b.1 != 1 && 0 <= b.1 < 0x1_0000_0000,
    ensures
        (greedy_by(temperature, top_k, line_of(Element::U32, size))(w).at)(at.0, seq![at.1])
            == HloNum::Int(0),
{
    let (word, signed, i) = (line_of(Element::U32, size), line_of(Element::I32, size), seq![at.1]);
    lemma_all(0, word, w, at.0, i);
    lemma_all(0x7F80_0000, word, w, at.0, i);
    lemma_all(1, signed, w, at.0, i);
    let bits = means::bits_as(top_k, signed);
    assert((bits(w).at)(at.0, i) == HloNum::Int(
        if b.1 < 0x8000_0000 {
            b.1
        } else {
            b.1 - 0x1_0000_0000
        },
    )) by {
        reveal(rebitten);
        assert(pattern(Element::U32, b.1) == b.1);
    }
    lemma_truths(false, false);
    reveal(compared);
}

/// The last lines give the token that was drawn.
proof fn lemma_token_drawn(v: LastValues, size: (u64, u64), w: RunStart, at: (int, int), t: int)
    requires
        0 <= at.1 < size.0,
        0 <= t < size.1 <= i32::MAX,
        ((v.greedy)(w).at)(at.0, seq![at.1]) == HloNum::Int(0),
        ((v.broken)(w).at)(at.0, seq![at.1]) == HloNum::Int(0),
        ((v.drawn)(w).at)(at.0, seq![at.1]) == HloNum::Int(t),
    ensures
        cell(token_by(v, size.0, size.1)(w), at.0, at.1, 0) == HloNum::Int(t),
{
    let ints = Ty { element: Element::I32, shape: seq![size.0] };
    let token = means::select(v.greedy, v.first, v.drawn, ints);
    assert((token(w).at)(at.0, seq![at.1]) == HloNum::Int(t)) by {
        reveal(select);
    }
    lemma_given_lines(token, v.broken, v.at, size, w, at, t);
}

/// **The sampler draws only what the cuts allow.**
pub(crate) proof fn theorem_draws(
    size: (u64, u64),
    given: (HloMeaning, HloMeaning, HloMeaning),
    of: (Element, Element),
    v: CutValues,
    last: LastValues,
    draw: int,
)
    requires
        is_sampler(size, given, of, v),
        last.greedy == greedy_by(v.temperature, v.top_k, line_of(Element::U32, size)),
        tells_none(last.broken, v.logits),
        last.drawn == drawn_by(
            (v.top_p, v.min_p),
            kept_by(v, size, width_of(of.0)),
            log_weight_by(v, size),
            draw,
            size,
        ),
    ensures
        draws(size, given, token_by(last, size.0, size.1)),
{
    reveal(asks_cuts);
    let out = token_by(last, size.0, size.1);
    reveal(draws);
    assert forall|w: RunStart, c: int, r: int|
        0 <= r < size.0 && #[trigger] draws_here(
            (given.0(w), given.1(w), given.2(w)),
            w,
            c,
            r,
        ) implies is_drawn(size, (given.0(w), given.1(w), given.2(w)), out(w), c, r) by {
        let (l, b) = (row_of(given.0(w), c, r), words_of(given.1(w), c, r));
        let p = row_of(given.2(w), c, r);
        reveal(draws_here);
        reveal(is_a_draw);
        lemma_row_sizes(size, given, of, v, (w, c, r));
        lemma_logits_are(size, given, of, v, (w, c, r));
        lemma_words_are(size, given, of, v, (w, c, r));
        let cut = lemma_cuts_of(b, l[first_max(l, l.len()) as int]);
        let a = RowAt { w, c, r, l, b, cut };
        assert(stands(v, size, width_of(of.0), a)) by {
            reveal(stands);
        }
        let t = theorem_drawn(v, size, width_of(of.0), a, draw, p);
        lemma_not_greedy(v.temperature, v.top_k, size, w, (c, r), (b[0], b[1]));
        assert(((last.broken)(w).at)(c, seq![r]) == HloNum::Int(0)) by {
            reveal(tells_none);
        }
        lemma_token_drawn(last, size, w, (c, r), t);
        reveal(is_drawn);
    }
}

/// **In each run of a unit whose plan reads f32 by a codec that reads the bits as they are**, which
/// the linked library shows of its own (`proofs::floats`), nothing is asked but the row: that the
/// run reads the bits so is no condition there.
pub(crate) proof fn lemma_drawn_in_a_run(
    u: Lowered,
    launch: ProgramLaunch,
    size: (u64, u64),
    given: (HloMeaning, HloMeaning, HloMeaning),
    out: HloMeaning,
    at: (int, int),
)
    requires
        draws(size, given, out),
        decodes_float(
            u.rd.codecs,
            (u.rd.codec)(Element::F32),
            layout_of_float(Element::F32),
            width(Element::F32),
        ),
        0 <= at.1 < size.0 && u.start(launch).exact,
        ({
            let w = u.start(launch);
            is_a_draw((given.0(w), given.1(w), given.2(w)), at.0, at.1)
        }),
    ensures
        ({
            let w = u.start(launch);
            is_drawn(size, (given.0(w), given.1(w), given.2(w)), out(w), at.0, at.1)
        }),
{
    let w = u.start(launch);
    lemma_run_reads_floats(u, launch, Element::F32);
    lemma_reads_f32(w.decode);
    reveal(draws);
    assert(draws_here((given.0(w), given.1(w), given.2(w)), w, at.0, at.1)) by {
        reveal(draws_here);
    }
}

/// **A temperature with its sign set, an infinite one and one that is no number are greedy**, by
/// the program's own look at the bits: 0x7F800000, 0x80000000 and 0xFFFFFFFF. The operator says the
/// same (`lemma_exact_is_greedy`), so the greedy sentence speaks of them and this one does not.
proof fn a_strange_temperature_is_greedy(top_k: HloNum)
    requires
        top_k is Int,
    ensures
        asks_greedy(HloNum::Int(0x7F80_0000), top_k),
        asks_greedy(HloNum::Int(0x8000_0000), top_k),
        asks_greedy(HloNum::Int(0xFFFF_FFFF), top_k),
        forall|b: Seq<int>, cut: CutNumbers| #[trigger]
            asks_cuts(b, cut) ==> !asks_greedy(HloNum::Int(b[0]), HloNum::Int(b[1])),
{
    reveal(asks_cuts);
}

} // verus!
